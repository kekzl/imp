// GraphExecutor attention helpers split from executor_attention.cpp (file-size gate): the separate
// QK RMSNorm, the n == 1 dp4a QKV route, the wo Q8_1 input, the MLA q_lora Q projection, and the
// Cohere2 parallel-block residual pair, the I8B32 q|k|v decode launch.
#include "core/logging.h"
#include "exec/executor.h"
#include "exec/executor_kernels.h"
#include "exec/gemm_context.h"
#include "memory/engine_arena.h"
#include "compute/attention_paged.h"
#include "compute/gemm.h"
#include "compute/gemv_i8b32.h"
#include "core/log_once.h"
#include "compute/layernorm.h"
#include "compute/mla_kv_assemble.h"
#include "lora/lora_adapter.h"

namespace imp {

void GraphExecutor::qk_norm_separate_(const TransformerLayer& ly, Tensor& qv, Tensor& kk, int n, int nh,
                                      int nkv, int hd, float eps, cudaStream_t stream) {
    // Norm width from the weight's element count: heads*hd, a divisor of hd, else hd.
    auto norm_dim = [hd](const Tensor& w, int heads) -> int {
        const int wd = static_cast<int>(w.shape[0]);
        if (wd == heads * hd)
            return wd;
        return (wd > 0 && wd < hd && hd % wd == 0) ? wd : hd;
    };
    auto apply = [&](Tensor& x, const Tensor& w, int heads) {
        if (w.data == nullptr)
            return;
        const int d = norm_dim(w, heads);
        int64_t flat[2] = {static_cast<int64_t>(n) * heads * hd / d, d};
        Tensor view = x.reshape(2, flat);
        rmsnorm(view, w, view, eps, stream, norm_w_off_);
    };
    apply(qv, ly.attn_q_norm, nh);
    apply(kk, ly.attn_k_norm, nkv);
}

// Head-wise output gate logits [n, n_heads] from the attention input, into the SSM z buffer the
// Qwen3.5 output gate also borrows (carved by run_gdn, which runs before the first MLA layer of a
// KDA hybrid). Applied by mla_apply_head_gate_ once the attention output is compact.
void GraphExecutor::mla_head_gate_logits_(const TransformerLayer& ly, const Tensor& no, int n,
                                          cudaStream_t stream) {
    if (ly.attn_head_gate.data == nullptr)
        return;
    if (ssm_z_buf_.data == nullptr)
        throw std::runtime_error(
            "MLA head gate: no SSM z buffer (no recurrent layer ran before this attention layer)");
    const int64_t shape[2] = {n, ly.attn_head_gate.shape[0]};
    Tensor g(ssm_z_buf_.data, compute_dtype_, 2, shape, true);
    gemm(no, ly.attn_head_gate, g, 1.0f, 0.0f, stream);
}

void GraphExecutor::mla_apply_head_gate_(const TransformerLayer& ly, const Tensor& ao, int n, int nh,
                                         cudaStream_t stream) {
    if (ly.attn_head_gate.data == nullptr)
        return;
    head_gate_sigmoid_mul(static_cast<half*>(ao.data), static_cast<const half*>(ssm_z_buf_.data), n, nh,
                          static_cast<int>(ao.shape[1]) / nh, stream);
}

void GraphExecutor::mla_q_projection_(const TransformerLayer& ly, const Tensor& no, Tensor& qv, int n,
                                      float eps, const GemmContext& ctx) {
    mla_head_gate_logits_(ly, no, n, ctx.stream);
    if (ly.q_a_proj.data == nullptr) {
        gemm_.gemm_via_handle_(ly.wq_id, no, qv, ctx);
        return;
    }
    const int64_t shape[2] = {n, model_->config().q_lora_rank};
    Tensor q_a(mla_q_a_buf_.data(), QType::F16, 2, shape, true);
    gemm_.gemm_via_handle_(ly.q_a_proj_id, no, q_a, ctx);
    rmsnorm(q_a, ly.q_a_layernorm, q_a, eps, ctx.stream, 0.0f);  // plain gamma, like kv_a_layernorm
    gemm_.gemm_via_handle_(ly.wq_id, q_a, qv, ctx);
}

void GraphExecutor::quantize_attn_out_q8_(const Tensor& ao, int K, bool epilogue_written,
                                          cudaStream_t stream) {
    if (epilogue_written)
        return;
    quantize_fp16_to_q8_1(static_cast<const half*>(ao.data), qscratch_.q8_1_buf.data(),
                          qscratch_.d8_buf.data(), K, stream);
}

bool GraphExecutor::dp4a_qkv_route_(const TransformerLayer& ly, int n, const Tensor& no) const {
    return n == 1 && qscratch_.q8_1_buf.data() != nullptr && qscratch_.d8_buf.data() != nullptr &&
           no.qtype == QType::F16 && ly.wq.qtype == ly.wk.qtype && is_dp4a_qtype(ly.wq.qtype) &&
           ly.wv.data != nullptr && is_dp4a_qtype(ly.wv.qtype);
}

// Cohere2 parallel block: two [max_tokens, d_model] FP16 residual copies, charged as
// ExecT2Demand::parallel_block. Dereferenced unconditionally: a short arena refuses the load.
bool GraphExecutor::take_parallel_block_buffers_() {
    const auto& cfg = model_->config();
    if (!cfg.parallel_block || par_in_buf_)
        return true;
    if (compute_dtype_ != QType::F16) {
        IMP_LOG_ERROR("parallel_block needs an FP16 residual stream");
        return false;
    }
    const size_t bytes = static_cast<size_t>(max_tokens_) * static_cast<size_t>(cfg.d_model) * sizeof(half);
    StableSpan<std::byte> in = engine_arena().take_bytes(bytes);
    StableSpan<std::byte> attn = engine_arena().take_bytes(bytes);
    if (in.empty() || attn.empty()) {
        IMP_LOG_ERROR("parallel-block residual scratch (2 x %.1f MiB) unavailable from the T2 arena",
                      bytes / (1024.0 * 1024.0));
        return false;
    }
    par_in_buf_ = in.as<half>();
    par_attn_buf_ = attn.as<half>();
    return true;
}

void GraphExecutor::parallel_block_step_(int stage, int n, cudaStream_t stream) {
    if (!model_->config().parallel_block)
        return;
    const int64_t count = static_cast<int64_t>(n) * model_->config().d_model;
    const size_t bytes = static_cast<size_t>(count) * sizeof(half);
    auto* h = static_cast<half*>(hidden_.data);
    if (stage == 0) {
        device_copy_async(par_in_buf_.data(), h, bytes, stream);
    } else if (stage == 1) {
        // FFN reads norm(layer input): park input + attn, restore the input.
        device_copy_async(par_attn_buf_.data(), h, bytes, stream);
        device_copy_async(h, par_in_buf_.data(), bytes, stream);
    } else {
        parallel_residual_merge(h, par_attn_buf_.data(), par_in_buf_.data(), count, stream);
    }
}

// The i8b32_decode rows of q, k and v in one launch (each row's bits as in three); declines launch nothing.
bool GraphExecutor::try_i8b32_qkv_(const TransformerLayer& ly, const Tensor& input, Tensor& q_out,
                                   Tensor& k_out, Tensor& v_out, const GemmContext& ctx) {
    const int rows = static_cast<int>(input.shape[0]);
    if (calib_ || ctx.beta != 0.0f || input.qtype != QType::F16 || ly.wq_id == kInvalidTensorID ||
        ly.wk_id == kInvalidTensorID || ly.wk.data == nullptr ||
        !(rows == 1 || (rows <= 16 && ctx.mode.decode_rows)))
        return false;
    const bool has_v = ly.wv.data != nullptr && ly.wv_id != kInvalidTensorID;
    const TensorID ids[3] = {ly.wq_id, ly.wk_id, ly.wv_id};
    Tensor* const outs[3] = {&q_out, &k_out, &v_out};
    const int K = static_cast<int>(input.shape[1]);
    const int n = has_v ? 3 : 2;
    I8B32Proj p[3];
    for (int i = 0; i < n; ++i) {
        const WeightHandle& h = registry_.handle(ids[i]);
        const I8B32CacheEntry* e = h.entries.i8b32;
        if (e == nullptr || h.shape[1] != K || outs[i]->qtype != QType::F16)
            return false;
        p[i] = {e->q, e->scales, static_cast<half*>(outs[i]->data), static_cast<int>(h.shape[0])};
    }
    if (!gemv_i8b32_multi_f16(p, n, static_cast<const half*>(input.data), K, rows, ctx.stream))
        return false;
    static LogOnce logged;  // activity proof, once
    if (logged.first()) {
        IMP_LOG_INFO("attention decode q|k|v I8B32 GEMV as one launch ACTIVE (K=%d, rows %d + %d + %d)", K,
                     p[0].M, p[1].M, has_v ? p[2].M : 0);
    }
    return gemm_.record_dense_if_(true, ids, n, DensePath::GEMV_I8B32);
}

}  // namespace imp
