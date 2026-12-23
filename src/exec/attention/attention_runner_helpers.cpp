// AttentionRunner helpers split from attention_runner.cpp (file-size gate): the separate QK RMSNorm, the
// n == 1 dp4a QKV route, the wo Q8_1 input, the MLA q_lora Q projection, the Cohere2 parallel-block
// residual pair, the I8B32 q|k|v decode launch, the attention workspace views, the chunk-capture K/V scratch,
// the chunked-prefill KV dtype check.
#include "core/logging.h"
#include "exec/attention/attention_runner.h"
#include "exec/attention/attention_runner_pass.h"
#include "exec/activation_calibrator.h"
#include "exec/gemm/gemm_router.h"
#include "exec/inference_state.h"
#include "exec/quant_scratch.h"
#include "exec/weight_caches.h"
#include "exec/weight_handle.h"
#include "exec/executor_helpers.h"
#include "exec/weight_caches.h"
#include "exec/weight_handle.h"
#include "exec/workspace.h"
#include "model/model.h"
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

void AttentionRunner::qk_norm_separate_(const TransformerLayer& ly, Tensor& qv, Tensor& kk, int n, int nh,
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
        rmsnorm(view, w, view, eps, stream, svc_.norm_w_off);
    };
    apply(qv, ly.attn_q_norm, nh);
    apply(kk, ly.attn_k_norm, nkv);
}

// Head-wise output gate logits [n, n_heads] from the attention input, into the SSM z buffer the
// Qwen3.5 output gate also borrows (carved by run_gdn, which runs before the first MLA layer of a
// KDA hybrid). Applied by mla_apply_head_gate_ once the attention output is compact.
void AttentionRunner::mla_head_gate_logits_(const TransformerLayer& ly, const Tensor& no, int n,
                                            cudaStream_t stream) {
    if (ly.attn_head_gate.data == nullptr)
        return;
    if (svc_.ssm_z_buf.data == nullptr)
        throw std::runtime_error(
            "MLA head gate: no SSM z buffer (no recurrent layer ran before this attention layer)");
    const int64_t shape[2] = {n, ly.attn_head_gate.shape[0]};
    Tensor g(svc_.ssm_z_buf.data, svc_.compute_dtype, 2, shape, true);
    gemm(no, ly.attn_head_gate, g, 1.0f, 0.0f, stream);
}

void AttentionRunner::mla_apply_head_gate_(const TransformerLayer& ly, const Tensor& ao, int n, int nh,
                                           cudaStream_t stream) {
    if (ly.attn_head_gate.data == nullptr)
        return;
    head_gate_sigmoid_mul(static_cast<half*>(ao.data), static_cast<const half*>(svc_.ssm_z_buf.data), n, nh,
                          static_cast<int>(ao.shape[1]) / nh, stream);
}

void AttentionRunner::mla_q_projection_(const TransformerLayer& ly, const Tensor& no, Tensor& qv, int n,
                                        float eps, const GemmContext& ctx) {
    mla_head_gate_logits_(ly, no, n, ctx.stream);
    if (ly.q_a_proj.data == nullptr) {
        gemm_.gemm_via_handle_(ly.wq_id, no, qv, ctx);
        return;
    }
    const int64_t shape[2] = {n, svc_.model->config().q_lora_rank};
    Tensor q_a(mla_q_a_buf_.data(), QType::F16, 2, shape, true);
    gemm_.gemm_via_handle_(ly.q_a_proj_id, no, q_a, ctx);
    rmsnorm(q_a, ly.q_a_layernorm, q_a, eps, ctx.stream, 0.0f);  // plain gamma, like kv_a_layernorm
    gemm_.gemm_via_handle_(ly.wq_id, q_a, qv, ctx);
}

void AttentionRunner::quantize_attn_out_q8_(const Tensor& ao, int K, bool epilogue_written,
                                            cudaStream_t stream) {
    if (epilogue_written)
        return;
    quantize_fp16_to_q8_1(static_cast<const half*>(ao.data), svc_.qscratch.q8_1_buf.data(),
                          svc_.qscratch.d8_buf.data(), K, stream);
}

bool AttentionRunner::dp4a_qkv_route_(const TransformerLayer& ly, int n, const Tensor& no) const {
    return n == 1 && svc_.qscratch.q8_1_buf.data() != nullptr && svc_.qscratch.d8_buf.data() != nullptr &&
           no.qtype == QType::F16 && ly.wq.qtype == ly.wk.qtype && is_dp4a_qtype(ly.wq.qtype) &&
           ly.wv.data != nullptr && is_dp4a_qtype(ly.wv.qtype);
}

// Cohere2 parallel block: two [max_tokens, d_model] FP16 residual copies, charged as
// ExecT2Demand::parallel_block. Dereferenced unconditionally: a short arena refuses the load.
bool AttentionRunner::take_parallel_block_buffers_() {
    const auto& cfg = svc_.model->config();
    if (!cfg.parallel_block || par_in_buf_)
        return true;
    if (svc_.compute_dtype != QType::F16) {
        IMP_LOG_ERROR("parallel_block needs an FP16 residual stream");
        return false;
    }
    const size_t bytes = static_cast<size_t>(svc_.max_tokens) * static_cast<size_t>(cfg.d_model) *
                         sizeof(half);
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

void AttentionRunner::parallel_block_step_(int stage, int n, cudaStream_t stream) {
    if (!svc_.model->config().parallel_block)
        return;
    const int64_t count = static_cast<int64_t>(n) * svc_.model->config().d_model;
    const size_t bytes = static_cast<size_t>(count) * sizeof(half);
    auto* h = static_cast<half*>(svc_.hidden.data);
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
bool AttentionRunner::try_i8b32_qkv_(const TransformerLayer& ly, const Tensor& input, Tensor& q_out,
                                     Tensor& k_out, Tensor& v_out, const GemmContext& ctx) {
    const int rows = static_cast<int>(input.shape[0]);
    if (svc_.calib || ctx.beta != 0.0f || input.qtype != QType::F16 || ly.wq_id == kInvalidTensorID ||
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
        const WeightHandle& h = svc_.registry.handle(ids[i]);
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

void AttentionRunner::configure_attn_workspace(int max_tokens) {
    const auto& cfg = svc_.model->config();
    int d = cfg.d_model;
    int nh = cfg.n_heads;
    int nkv = cfg.n_kv_heads;
    int hd = cfg.head_dim > 0 ? cfg.head_dim : (d / nh);
    size_t es = dtype_size(svc_.compute_dtype);

    char* ptr = static_cast<char*>(svc_.ws.shared());

    q_ = make_workspace_tensor(ptr, svc_.compute_dtype, max_tokens, static_cast<int64_t>(nh) * hd,
                               align256(static_cast<size_t>(max_tokens) * nh * hd * es));
    // K and V are contiguous (no alignment gap) for strided batched GEMM: v_.data == k_.data
    // + kv_raw exactly, so output_stride = kv_raw / es.
    // MLA: mla_assemble_kv materializes K/V for all n_heads (not just n_kv_heads=1); size the
    // workspace to n_heads * head_dim to avoid overflow.
    {
        int kv_cols = cfg.is_mla() ? (nh * hd) : (nkv * hd);
        size_t kv_raw = static_cast<size_t>(max_tokens) * kv_cols * es;
        int64_t kv_shape[2] = {static_cast<int64_t>(max_tokens), static_cast<int64_t>(kv_cols)};
        k_ = Tensor(ptr, svc_.compute_dtype, 2, kv_shape, true);
        v_ = Tensor(ptr + kv_raw, svc_.compute_dtype, 2, kv_shape, true);
        ptr += align256(2 * kv_raw);
    }
    attn_out_ = make_workspace_tensor(ptr, svc_.compute_dtype, max_tokens, static_cast<int64_t>(nh) * hd,
                                      align256(static_cast<size_t>(max_tokens) * nh * hd * es));
    proj_out_ = make_workspace_tensor(ptr, svc_.compute_dtype, max_tokens, d,
                                      align256(static_cast<size_t>(max_tokens) * d * es));
    svc_.ws.check_shared_carve(ptr, "attention");
}

bool AttentionRunner::ensure_chunk_capture_scratch(int ctx_capacity) {
    if (ctx_capacity <= 0)
        return false;
    if (chunk_capture_k_ && chunk_capture_ctx_ >= ctx_capacity)
        return true;
    const auto& cfg = svc_.model->config();
    // Size for the largest per-layer shape (uniform under the eligibility
    // gate, but the max keeps the scratch safe regardless).
    int nkv_u = 0;
    for (int x : cfg.n_kv_heads_per_layer)
        nkv_u = std::max(nkv_u, x);
    if (nkv_u <= 0)
        nkv_u = cfg.n_kv_heads;
    int hd_u = 0;
    for (int x : cfg.head_dim_per_layer)
        hd_u = std::max(hd_u, x);
    if (hd_u <= 0)
        hd_u = cfg.head_dim > 0 ? cfg.head_dim : (cfg.n_heads > 0 ? cfg.d_model / cfg.n_heads : 0);
    if (nkv_u <= 0 || hd_u <= 0)
        return false;
    const size_t bytes = static_cast<size_t>(ctx_capacity) * nkv_u * hd_u * sizeof(half);
    // T2 (A7 step 4b.2, the last exec/ holdout): charges 2 x capture_ctx_cap x nkv x hd
    // halves once (not a growing staircase of takes), matching what the caller asks for
    // (spec/spec_verify_capture.cpp clamps the cap to max_seq_len). Both pointers are baked into
    // the captured verify graph, so cudaFree here would hand a replay a freed address (AUDIT B13).
    chunk_capture_ctx_ = 0;
    chunk_capture_k_ = {};
    chunk_capture_v_ = {};
    chunk_capture_bytes_ = bytes;
    if (engine_arena().lazy() && engine_arena().remaining() >= 2 * bytes + 512) {
        // Taken at the first captured chunk (take_chunk_capture_scratch_): the lazy arena backs
        // the pair only then (Qwen3.8-27B: 128 MiB held, 0 written without a captured chunk).
        chunk_capture_ctx_ = ctx_capacity;
        IMP_LOG_INFO(
            "chunk-capture K/V scratch: 2x %.1f MiB reserved, taken at the first captured chunk "
            "(ctx_capacity=%d, nkv=%d, hd=%d)",
            bytes / (1024.0 * 1024.0), ctx_capacity, nkv_u, hd_u);
        return true;
    }
    if (!take_chunk_capture_scratch_())
        return false;
    chunk_capture_ctx_ = ctx_capacity;
    IMP_LOG_INFO("chunk-capture K/V scratch: 2x %.1f MiB (ctx_capacity=%d, nkv=%d, hd=%d)",
                 bytes / (1024.0 * 1024.0), ctx_capacity, nkv_u, hd_u);
    return true;
}

bool AttentionRunner::take_chunk_capture_scratch_() {
    if (chunk_capture_k_)
        return true;
    StableSpan<std::byte> k_slab = engine_arena().take_bytes(chunk_capture_bytes_);
    StableSpan<std::byte> v_slab = engine_arena().take_bytes(chunk_capture_bytes_);
    if (k_slab.empty() || v_slab.empty()) {
        IMP_LOG_WARN(
            "chunk-capture scratch unavailable from the T2 arena (2x %.1f MiB, %.1f MiB "
            "free) — captured verify disabled",
            chunk_capture_bytes_ / (1024.0 * 1024.0), engine_arena().remaining() / (1024.0 * 1024.0));
        chunk_capture_ctx_ = 0;
        return false;
    }
    chunk_capture_k_ = k_slab.as<half>();
    chunk_capture_v_ = v_slab.as<half>();
    IMP_LOG_INFO("chunk-capture K/V scratch: 2x %.1f MiB taken from the engine arena",
                 chunk_capture_bytes_ / (1024.0 * 1024.0));
    return true;
}

void AttnLayerPass::check_chunk_kv_dtype() const {
    KVCache* cache = state.kv_cache;
    QType kvt = cache->qtype();
    // Defense-in-depth: engine resolves out-of-scope models to chunk_size=0,
    // so this code only runs for FP16 / FP8 / NVFP4 / MXFP4_KV KV.
    const bool kvt_ok = (kvt == QType::F16 || kvt == QType::FP8_E4M3 || kvt == QType::NVFP4 ||
                         kvt == QType::MXFP4_KV || kvt == QType::INT4 || kvt == QType::INT8);
    // sliding_active and attn_shapes_vary are both supported: cuBLAS softmax
    // accepts a sliding_window arg, the rectangular cuBLAS path dispatches
    // per-layer with nh/nkv/hd. KV dtype remains the only hard gate (gather kernels wired for
    // FP16/FP8/NVFP4 only).
    if (!kvt_ok) {
        IMP_LOG_ERROR("chunked_prefill: unsupported KV dtype %d at L%d — engine should have prevented this",
                      (int)kvt, layer);
        std::abort();
    }
}

}  // namespace imp
