#include "core/dispatch_policy_fwd.h"
#include "core/config/attention.h"
#include "memory/device_alloc_all.h"
#include "exec/attention/attention_runner.h"
#include <stdexcept>
#include "lora/lora_adapter.h"
#include "exec/executor_kernels.h"
#include "exec/executor_helpers.h"
#include "exec/executor_gemv_helpers.h"
#include "exec/executor_debug.h"
#include "exec/gemm_context.h"
#include "exec/weight_tier_entries.h"
#include "compute/layernorm.h"
#include "compute/rope.h"
#include "compute/gemm.h"
#include "compute/gemm_q6k.h"
#include "compute/nvfp4_sfatom_quant.h"
#include "compute/activation.h"
#include "compute/ssm.h"
#include "compute/dispatch_record.h"  // resolved-path recording (#1205)
#include "compute/mmq_q8_imma.h"
#include "quant/quant_gemm.h"
#include "quant/dequant_gpu.h"
#include "quant/fp8_quant.h"
#include "quant/nvfp4_gemm.h"
#include "quant/mxfp4_gemm.h"
#include "compute/hadamard.h"
#include "compute/mla_kv_assemble.h"
#include "core/cuda_errors.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "core/pdl.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <utility>

#include "exec/attention/attention_runner_pass.h"

namespace imp {

// Fused QKV GEMV dispatch by quant type (all share identical signatures).
// Arguments in the old parameter order (audit D-11).
struct GemvQkvFusedArgs {
    QType qtype{};
    const void* W_q = nullptr;
    const void* W_k = nullptr;
    const void* W_v = nullptr;
    const block_q8_1* q8_1 = nullptr;
    const float* d8 = nullptr;
    half* y_q = nullptr;
    half* y_k = nullptr;
    half* y_v = nullptr;
    int q_rows = 0;
    int k_rows = 0;
    int v_rows = 0;
    int K = 0;
    cudaStream_t stream = nullptr;
};
static void dispatch_gemv_qkv_fused(const GemvQkvFusedArgs& a) {
    const auto& [qtype, W_q, W_k, W_v, q8_1, d8, y_q, y_k, y_v, q_rows, k_rows, v_rows, K, stream] = a;
    switch (qtype) {
        case QType::Q6_K:
            gemv_qkv_fused_q6k_q8_1(W_q, W_k, W_v, q8_1, d8, y_q, y_k, y_v, q_rows, k_rows, v_rows, K,
                                    stream);
            break;
        case QType::Q4_0:
            gemv_qkv_fused_q4_0_q8_1(W_q, W_k, W_v, q8_1, d8, y_q, y_k, y_v, q_rows, k_rows, v_rows, K,
                                     stream);
            break;
        case QType::Q4_K:
            gemv_qkv_fused_q4_k_q8_1(W_q, W_k, W_v, q8_1, d8, y_q, y_k, y_v, q_rows, k_rows, v_rows, K,
                                     stream);
            break;
        case QType::Q5_K:
            gemv_qkv_fused_q5_k_q8_1(W_q, W_k, W_v, q8_1, d8, y_q, y_k, y_v, q_rows, k_rows, v_rows, K,
                                     stream);
            break;
        case QType::Q2_K:
            gemv_qkv_fused_q2_k_q8_1(W_q, W_k, W_v, q8_1, d8, y_q, y_k, y_v, q_rows, k_rows, v_rows, K,
                                     stream);
            break;
        case QType::Q3_K:
            gemv_qkv_fused_q3_k_q8_1(W_q, W_k, W_v, q8_1, d8, y_q, y_k, y_v, q_rows, k_rows, v_rows, K,
                                     stream);
            break;
        case QType::IQ4_NL:
            gemv_qkv_fused_iq4_nl_q8_1(W_q, W_k, W_v, q8_1, d8, y_q, y_k, y_v, q_rows, k_rows, v_rows, K,
                                       stream);
            break;
        case QType::IQ4_XS:
            gemv_qkv_fused_iq4_xs_q8_1(W_q, W_k, W_v, q8_1, d8, y_q, y_k, y_v, q_rows, k_rows, v_rows, K,
                                       stream);
            break;
        case QType::IQ3_S:
            gemv_qkv_fused_iq3_s_q8_1(W_q, W_k, W_v, q8_1, d8, y_q, y_k, y_v, q_rows, k_rows, v_rows, K,
                                      stream);
            break;
        default:
            gemv_qkv_fused_q8_0_q8_1(W_q, W_k, W_v, q8_1, d8, y_q, y_k, y_v, q_rows, k_rows, v_rows, K,
                                     stream);
            break;
    }
}

void AttentionRunner::dp4a_qkv_(const TransformerLayer& ly, int layer, const Tensor& h, Tensor& no,
                                Tensor& qv, Tensor& kk, Tensor& vv, float eps, cudaStream_t stream) {
    auto* q8 = svc_.qscratch.q8_1_buf.data();
    const int K = static_cast<int>(ly.wq.shape[1]);
    // LoRA reads the normed input: side-write norm_out.
    half* lora_no = (svc_.lora && svc_.lora->has_qkv(layer)) ? static_cast<half*>(no.data) : nullptr;
    rmsnorm_quantize_q8_1(static_cast<const half*>(h.data), static_cast<const half*>(ly.attn_norm.data), q8,
                          svc_.qscratch.d8_buf.data(), lora_no, K, eps, stream, svc_.norm_w_off);
    const int q_rows = static_cast<int>(ly.wq.shape[0]);
    const int k_rows = static_cast<int>(ly.wk.shape[0]);
    const int v_rows = static_cast<int>(ly.wv.shape[0]);
    const bool v_same = ly.wv.qtype == ly.wq.qtype;
    dispatch_gemv_qkv_fused({.qtype = ly.wq.qtype,
                             .W_q = ly.wq.data,
                             .W_k = ly.wk.data,
                             .W_v = v_same ? ly.wv.data : nullptr,
                             .q8_1 = q8,
                             .d8 = svc_.qscratch.d8_buf.data(),
                             .y_q = static_cast<half*>(qv.data),
                             .y_k = static_cast<half*>(kk.data),
                             .y_v = v_same ? static_cast<half*>(vv.data) : nullptr,
                             .q_rows = q_rows,
                             .k_rows = k_rows,
                             .v_rows = v_same ? v_rows : 0,
                             .K = K,
                             .stream = stream});
    if (!v_same)
        dispatch_dp4a_gemv(ly.wv.qtype, ly.wv.data, q8, svc_.qscratch.d8_buf.data(),
                           static_cast<half*>(vv.data), v_rows, K, stream);
    gemm_.record_dense_({ly.wq_id, ly.wk_id, ly.wv_id}, DensePath::QKV_DP4A);
}

// ---------------------------------------------------------------------------
// Attention sub-pass for one layer
// ---------------------------------------------------------------------------

void AttentionRunner::run_attention(int layer, const InferenceState& state, cudaStream_t stream) {
    // Configure shared workspace for attention phase
    configure_attn_workspace(svc_.ws.shared_max_tokens());
    AttnLayerPass pass{*this, layer, state, stream};
    pass.run();
}

// Phases in the historical statement order: geometry -> views -> O plan -> QKV -> RoPE -> attention -> O.
void AttnLayerPass::run() {
    resolve_geometry();
    bind_views();
    resolve_post_norm();
    plan_o_fusion_m1();
    plan_o_fusion_beta1();
    save_residual_if_unfused();

    // For Qwen3.5: Q projection writes to larger buffer (includes gate), then split
    q_target = has_attn_output_gate ? qv_full : qv;

    // GemmContext for all weight GEMM dispatches in this function.
    ctx = ex.gemm_.gemm_ctx_(stream);

    // QKV projections [n,d]@W^T -> [n,proj_dim]. Decode (n=1) with matching
    // quant types: fused RMSNorm->Q8_1->QKV GEMV, skipping the intermediate
    // norm_out FP16 buffer. Otherwise separate RMSNorm + 3 dp4a/cuBLAS dispatches.
    project_qkv();

    finish_kv_inputs();
    resolve_rope_window();
    resolve_tables_and_freqs();
    split_output_gate();
    qk_norm_rope();
    kv_share_and_temperature();
    prepare_attention();
    attend();

    if (debug_attn_steps) {
        debug_tensor_stats("L0_step3_after_paged_attn", ao, stream);
        debug_tensor_stats("L0_step3_h_before_oproj", h, stream);
    }

    mla_compact_output();
    output_projection();
    epilogue();
}

void AttnLayerPass::resolve_geometry() {
    n = state.n_tokens;
    nh = cfg.n_heads;
    // Per-layer head_dim / n_kv_heads (Gemma 4 dual geometry + Nemotron-H hybrid)
    nkv = (!cfg.n_kv_heads_per_layer.empty() && layer < (int)cfg.n_kv_heads_per_layer.size() &&
           cfg.n_kv_heads_per_layer[layer] > 0)
              ? cfg.n_kv_heads_per_layer[layer]
              : cfg.n_kv_heads;
    hd = (!cfg.head_dim_per_layer.empty() && layer < (int)cfg.head_dim_per_layer.size() &&
          cfg.head_dim_per_layer[layer] > 0)
             ? cfg.head_dim_per_layer[layer]
             : (cfg.head_dim > 0 ? cfg.head_dim : (cfg.d_model / nh));
    narrow_heads_from_tensors();
    eps = cfg.rms_norm_eps;
}

// Gemma 4: derive per-layer n_heads/n_kv_heads from actual tensor shapes
// (layer 0 SWA: 16Q/8KV hd=256; layer 5 global: 16Q/2KV hd=512).
// Authoritative source is the loaded tensor shapes; per-layer config can lag.
void AttnLayerPass::narrow_heads_from_tensors() {
    if (prof.per_layer_head_shapes && hd > 0 && ly.wq.data != nullptr) {
        int wq_out = static_cast<int>(ly.wq.shape[0]);
        if (wq_out > 0 && (wq_out % hd) == 0) {
            int nh_layer = wq_out / hd;
            if (nh_layer > 0 && nh_layer != nh)
                nh = nh_layer;
        }
        if (ly.wk.data != nullptr) {
            int wk_out = static_cast<int>(ly.wk.shape[0]);
            if (wk_out > 0 && (wk_out % hd) == 0) {
                int nkv_layer = wk_out / hd;
                if (nkv_layer > 0 && nkv_layer != nkv)
                    nkv = nkv_layer;
            }
        }
    }
}

void AttnLayerPass::bind_views() {
    // Sized views for this call (never mutates member tensors).
    h = ex.svc_.view_tokens(ex.svc_.hidden, n);
    r = ex.svc_.view_tokens(ex.svc_.residual, n);
    no = ex.svc_.block_norm_view(n);

    // Qwen3.5 attention: Q projection has ×2 output (Q + output_gate fused).
    // Detect by checking if wq output dim > n_heads * head_dim.
    q_out_dim = static_cast<int>(ly.wq.shape[0]);
    has_attn_output_gate = (q_out_dim > nh * hd);
    q_actual_dim = nh * hd;  // actual Q dimension (without gate)

    qv = ex.svc_.view_tokens(ex.q_, n);
    kk = ex.svc_.view_tokens(ex.k_, n);
    vv = ex.svc_.view_tokens(ex.v_, n);
    ao = ex.svc_.view_tokens(ex.attn_out_, n);
    po = ex.svc_.view_tokens(ex.proj_out_, n);

    per_layer_shapes = (!cfg.head_dim_per_layer.empty() || !cfg.n_kv_heads_per_layer.empty());
    // Gemma-4 KV-shared layer: Q only, K/V are the source layer's (kv_share_bind below).
    kv_shared = cfg.layer_kv_shared(layer);

    // Per-layer shape narrowing: Q/K/V/ao workspace tensors are allocated with
    // max shapes (for worst-case layer). For layers with smaller head_dim (Gemma 4
    // SWA), narrow the view so cuBLAS gemm writes with the correct leading dim.
    if (per_layer_shapes) {
        auto narrow_cols = [](Tensor& t, int64_t new_cols) {
            if (t.shape[1] != new_cols) {
                t.shape[1] = new_cols;
                t.compute_strides();
            }
        };
        narrow_cols(qv, static_cast<int64_t>(nh) * hd);
        narrow_cols(kk, static_cast<int64_t>(nkv) * hd);
        narrow_cols(vv, static_cast<int64_t>(nkv) * hd);
        narrow_cols(ao, static_cast<int64_t>(nh) * hd);
    }

    // For Qwen3.5 attention output gate: allocate larger Q buffer AFTER all
    // standard attention buffers to avoid overlap (q_/k_/v_/attn_out_/proj_out_
    // all share the same ws_.shared() memory).
    if (has_attn_output_gate) {
        auto align256 = [](size_t x) -> size_t { return (x + 255) & ~size_t(255); };
        size_t es_a = dtype_size(ex.svc_.compute_dtype);
        // Place after proj_out_ (last standard buffer)
        char* after_proj = static_cast<char*>(po.data) +
                           align256(static_cast<size_t>(n) * cfg.d_model * es_a);
        int64_t qfull_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(q_out_dim)};
        qv_full = Tensor(after_proj, ex.svc_.compute_dtype, 2, qfull_shape, true);
    }

    // Per-step diagnostics for n>1 decode debugging (layer 0 only)
    debug_attn_steps = (layer == 0 && n > 1 && debug_forward_enabled());
    if (debug_attn_steps) {
        debug_tensor_stats("L0_step0_h_input", h, stream);
    }
}

void AttnLayerPass::resolve_post_norm() {
    // Residual save: decode (n=1, dp4a) fuses residual into the GEMV; prefill
    // (n>1, FP16 cache) fuses via cuBLAS beta=1 into wo; FP32-accumulator path
    // keeps the residual in fp32_hidden_, skipping the FP16 copy.
    // True sandwich norm (Gemma-3): post_attn_norm inside run_attention AND a
    // separate ffn_norm in run_ffn. When ffn_norm is absent (Qwen3.5),
    // post_attn_norm serves as the FFN input norm instead, not a sandwich norm;
    // without this check it would apply twice.
    has_post_attn_norm = attn_post_norm(ly);
    // FP32 residual accumulator (Gemma-3 dense + Gemma-4 MoE post-norm architecture).
    // Kernel semantics: fp32_h += rmsnorm(po) * w. llama's build_norm(attn) + residual
    // is mathematically identical for both Gemma-3 and Gemma-4 (normalize-then-add).
    using_fp32_accum = (ex.svc_.fp32_accum_buf.get() != nullptr && has_post_attn_norm);
    if (debug_forward_enabled() && layer <= 1) {
        IMP_LOG_DEBUG(
            "[DEBUG_FWD] L%d attn: has_post_attn_norm=%d using_fp32_accum=%d "
            "post_attn_norm=%p ffn_norm=%p",
            layer, (int)has_post_attn_norm, (int)using_fp32_accum, ly.post_attn_norm.data, ly.ffn_norm.data);
    }
}

void AttnLayerPass::plan_o_fusion_m1() {
    wo_tier = (ly.wo_id != kInvalidTensorID) ? ex.svc_.registry.handle(ly.wo_id).primary_tier
                                             : StorageTier::Undefined;
    // NVFP4 wo: primary tier OR Phase-3 secondary NVFP4 decode cache
    // (Q8_0/Q6_K/Q5_K models). c8763ad refactor dropped the secondary check.
    wo_nv_e = (ly.wo_id != kInvalidTensorID) ? ex.svc_.registry.handle(ly.wo_id).entries.nvfp4 : nullptr;
    wo_nvfp4_secondary = (wo_nv_e != nullptr);
    will_fuse_o_nvfp4 = (!has_post_attn_norm && n == 1 && h.qtype == QType::F16 &&
                         (wo_tier == StorageTier::NVFP4_LINEAR || wo_nvfp4_secondary));
    will_fuse_o_residual = (!has_post_attn_norm && !will_fuse_o_nvfp4 && n == 1 &&
                            ex.svc_.qscratch.q8_1_buf.data() != nullptr &&
                            ex.svc_.qscratch.d8_buf.data() != nullptr && h.qtype == QType::F16 &&
                            is_dp4a_qtype(ly.wo.qtype));
    // The split-K reduce writes ao as Q8_1 too; quantize_attn_out_q8_ skips the quantize then.
    // Local to this layer call (audit D-9): a path without a reduce leaves nothing armed.
    if (ex.attn_out_q8_epilogue_ok_(will_fuse_o_residual, has_attn_output_gate, cfg.is_mla())) {
        q8_epi.q8 = ex.svc_.qscratch.q8_1_buf.data();
        q8_epi.d8 = ex.svc_.qscratch.d8_buf.data();
    }
}

void AttnLayerPass::plan_o_fusion_beta1() {
    // Released wo at n <= 32: the beta = 0 FP8 row GEMV plus the residual add, not a per-call F16 rebuild.
    const bool wo_released_small = n <= 32 && ly.wo_id != kInvalidTensorID &&
                                   ex.svc_.registry.handle(ly.wo_id).source_released;
    will_fuse_o_beta1 = (!has_post_attn_norm && !will_fuse_o_residual && !will_fuse_o_nvfp4 &&
                         fp8_beta1_rows(n, ex.svc_.fp8x8_min_rows, wo_tier) && !wo_released_small &&
                         (wo_tier == StorageTier::FP16 || wo_tier == StorageTier::FP8));
    // Dequant beta=1 path: when force_fp16_gemm bypasses FP8, dequant weights on-the-fly
    will_fuse_o_dequant_beta1 = (!has_post_attn_norm && !will_fuse_o_residual && !will_fuse_o_nvfp4 &&
                                 !will_fuse_o_beta1 && n > 1 && ex.svc_.qscratch.dequant.get() != nullptr &&
                                 dequant_gpu_supported(ly.wo.qtype));
}

void AttnLayerPass::save_residual_if_unfused() {
    if (ex.svc_.residual_holds_input)
        return;  // gated residual: hc_read_ already left h in r
    if (!will_fuse_o_residual && !will_fuse_o_beta1 && !will_fuse_o_dequant_beta1 && !will_fuse_o_nvfp4 &&
        !using_fp32_accum) {
        // Kernel copy, not cudaMemcpyAsync: a memcpy node has no programmatic
        // edge, so it cut the PDL chain add -> copy -> norm -> q GEMM once per
        // layer (the GEMM's weight prefetch overlaps the whole chain). Skipped when the producer saved it
        // (#2414).
        ex.gemm_.save_residual_(r, h, ly.attn_norm, no, n, stream);
    }
}

const WeightHandle* AttnLayerPass::handle_of(TensorID id) const {
    return (id != kInvalidTensorID) ? &ex.svc_.registry.handle(id) : nullptr;
}

// MLA: V head dim (vhd) is narrower than QK head dim (hd); o_proj expects
// [n, nh*vhd]. Decode (paged kernel) writes ao COMPACTLY already (shape
// fixup only). Prefill (cuBLAS/FA2/FMHA) leaves ao as [n,nh,hd] (V
// zero-padded to hd): needs a per-head [n,nh,hd]->[n,nh,vhd] compaction; a
// naive narrow would mix head boundaries.
void AttnLayerPass::mla_compact_output() {
    if (cfg.is_mla() && cfg.v_head_dim > 0 && cfg.v_head_dim != hd) {
        const int vhd = cfg.v_head_dim;
        const int64_t mla_ao_cols = static_cast<int64_t>(nh) * vhd;
        if (state.is_prefill) {
            // Compacts hd-strided -> vhd-compact via a scratch buffer (src/dst must
            // not alias). Prefill isn't CUDA-graph-captured, so the stream-ordered
            // alloc is amortised in the pool.
            void* compact_raw = nullptr;
            const size_t bytes = static_cast<size_t>(n) * mla_ao_cols * sizeof(half);
            cuda_alloc_or_throw(device_alloc_all_async(stream, dev_req(compact_raw, bytes)),
                                "MLA prefill output compaction");
            // I5: released on `stream`; an exception past here frees behind the kernels already enqueued.
            DeviceOwned<void> compact_buf;
            compact_buf.adopt_async(compact_raw, bytes, stream);
            mla_compact_attn_output(static_cast<const half*>(ao.data), static_cast<half*>(compact_buf.get()),
                                    n, nh, hd, vhd, stream);
            // Copy compacted result back into attn_out_ (dst pitch < src pitch,
            // separate-buffer source — no in-place hazard) and narrow the view.
            IMP_CUDA_CHECK_LOG(
                cudaMemcpyAsync(ao.data, compact_buf.get(), bytes, cudaMemcpyDeviceToDevice, stream));
            compact_buf.reset();  // stream-ordered, behind the copy above
        }
        // Both paths: narrow the view so o_proj sees nh*vhd. (Decode already
        // wrote compact data; prefill just copied compact data into ao.)
        if (ao.shape[1] != mla_ao_cols) {
            ao.shape[1] = mla_ao_cols;
            ao.compute_strides();
        }
        ex.mla_apply_head_gate_(ly, ao, n, nh, stream);
    }
}

// O projection + residual: decode (n=1, dp4a) fuses the residual add into
// the GEMV, writing straight to hidden. When will_fuse_o_residual is set,
// the initial h->r memcpy is skipped and h.data itself is the residual
// source (safe: h.data is only read, never written, in this span).
void AttnLayerPass::output_projection() {
    // Qwen3.5 attention output gate: ao[i] *= sigmoid(gate[i])
    if (has_attn_output_gate) {
        sigmoid_mul(ao, attn_gate_buf, ao, stream);
    }

    if (will_fuse_o_nvfp4) {
        wo_nvfp4_residual();
    } else if (will_fuse_o_residual) {
        wo_dp4a_residual();
    } else if (will_fuse_o_beta1 && !ctx.mode.force_fp16 && wo_tier == StorageTier::FP8 &&
               ex.svc_.qscratch.fp8_act.get() != nullptr && ex.svc_.qscratch.d_act_scale.data() != nullptr) {
        wo_fp8_beta1();
    } else if (will_fuse_o_beta1 && wo_tier == StorageTier::FP16) {
        // Fused: hidden = attn_out @ wo^T + hidden (cuBLAS beta=1).
        // Safe: hidden is only READ (never written) between attn_norm and here.
        ex.gemm_.gemm_via_handle_(ly.wo_id, ao, h, ctx.with_beta(1.0f));
    } else if ((will_fuse_o_beta1 || will_fuse_o_dequant_beta1) &&
               ex.svc_.qscratch.dequant.get() != nullptr && dequant_gpu_supported(ly.wo.qtype) &&
               !per_layer_shapes) {  // Gemma 4: workspace stride mismatch with narrow ao
        // Dequant beta=1: dequant weights on-the-fly, then FP16 GEMM + residual
        ex.gemm_.gemm_via_handle_(ly.wo_id, ao, h, ctx.with_beta(1.0f));
    } else {
        wo_unfused();
    }
}

void AttnLayerPass::wo_nvfp4_residual() {
    // NVFP4 Wo + residual: attn_out (FP16) @ wo_nvfp4^T + residual → hidden
    // Source: secondary cache (Q8_0/Q6_K/Q5_K) is already a populated struct;
    // primary-tier handle needs reconstruction.
    NvFP4QuantResult wo_nvfp4;
    if (wo_nvfp4_secondary) {
        // NOLINTNEXTLINE(cppcoreguidelines-slicing): the base is the view (weight_cache_entries.h)
        wo_nvfp4 = *wo_nv_e;
    } else {
        const WeightHandle& wo_h = ex.svc_.registry.handle(ly.wo_id);
        wo_nvfp4.packed_data = wo_h.payload.nvfp4.data;
        wo_nvfp4.micro_scales = wo_h.payload.nvfp4.block_scales;
        wo_nvfp4.tensor_scale = (wo_h.payload.nvfp4.tensor_scale != nullptr)
                                    ? *wo_h.payload.nvfp4.tensor_scale
                                    : 1.0f;
        wo_nvfp4.N = static_cast<int>(wo_h.shape[0]);
        wo_nvfp4.K = static_cast<int64_t>(static_cast<int>(wo_h.shape[1])) * 2;  // packed → logical K
    }
    int M_o = static_cast<int>(wo_nvfp4.N);
    int K_o = static_cast<int>(wo_nvfp4.K);
    gemv_nvfp4_residual(wo_nvfp4, static_cast<const half*>(ao.data), static_cast<half*>(h.data),
                        static_cast<const half*>(h.data), M_o, K_o, stream,
                        ex.fold_.norm_fold_arm_(layer, /*after_ffn=*/false,
                                                ex.svc_.view_tokens(ex.svc_.norm_out, 1)));
    ex.gemm_.record_dense_({ly.wo_id}, DensePath::GEMV_NVFP4_RESIDUAL);
}

void AttnLayerPass::wo_dp4a_residual() {
    int K_o = static_cast<int>(ly.wo.shape[1]);
    int M_o = static_cast<int>(ly.wo.shape[0]);
    // Q8_1 of ao (reduce epilogue or a separate quantize), then the K-parallel GEMV + residual.
    const half* residual_ptr = static_cast<const half*>(h.data);
    ex.quantize_attn_out_q8_(ao, K_o, q8_epi.written, stream);
    dispatch_gemv_residual(ly.wo.qtype, ly.wo.data, ex.svc_.qscratch.q8_1_buf.data(),
                           ex.svc_.qscratch.d8_buf.data(), static_cast<half*>(h.data), residual_ptr, M_o, K_o,
                           stream);
    ex.gemm_.record_dense_({ly.wo_id}, DensePath::DP4A_RESIDUAL);
}

void AttnLayerPass::wo_fp8_beta1() {
    // FP8 beta=1: hidden = fp8(attn_out) @ fp8(wo)^T + hidden. The checkpoint's input scale or per-token
    // scales, as q/k/v and the FFN: a batch-wide absmax made a row depend on its neighbours.
    const WeightHandle& wo_h = ex.svc_.registry.handle(ly.wo_id);
    if (const Fp8ActScale a = ex.gemm_.quantize_act_fp8_(wo_h, ao, stream)) {
        int64_t wshape[2] = {wo_h.shape[0], wo_h.shape[1]};
        Tensor fp8_wo(wo_h.payload.fp8.data, QType::FP8_E4M3, 2, wshape, true);
        Tensor fp8_ao(ex.svc_.qscratch.fp8_act.get(), QType::FP8_E4M3, ao.ndim, ao.shape, true);
        ex.gemm_.record_dense_({ly.wo_id}, ex.gemm_.gemm_fp8x8_(fp8_ao, fp8_wo, h, 1.0f, a,
                                                                wo_h.payload.fp8.d_scale, ctx.mode, stream));
    } else {
        ex.gemm_.gemm_via_handle_(ly.wo_id, ao, h, ctx.with_beta(1.0f));
    }
}

void AttnLayerPass::wo_unfused() {
    // Fallback: separate O-projection + optional post-norm + residual add.
    ex.gemm_.gemm_via_handle_(ly.wo_id, ao, po, ctx);
    if (debug_attn_steps) {
        debug_tensor_stats_all("L0_ao_pre_wo", ex.svc_.view_tokens(ao, n), stream);
        debug_tensor_stats_all("L0_po_after_wo", ex.svc_.view_tokens(po, n), stream);
        debug_tensor_rows("po_wo-0", ex.svc_.view_tokens(po, n), stream);
        debug_tensor_rows("ao_pre_wo-0", ex.svc_.view_tokens(ao, n), stream);
        // dump wo weight shape info
        IMP_LOG_DEBUG("[DEBUG_FWD] wo_shape: ndim=%d shape=[%ld,%ld] qtype=%d", ly.wo.ndim,
                      (long)ly.wo.shape[0], (long)ly.wo.shape[1], std::to_underlying(ly.wo.qtype));
    }
    if (has_post_attn_norm && using_fp32_accum) {
        post_attn_fp32_accum();
    } else if (ex.attn_norm_then_add_(ly, prof.sandwich_norms)) {
        // Gemma 4 sandwich norm, Olmo-3 post-norm: h = r + post_attn_norm(po).
        // Normalize attention output first, THEN add residual (HF reference order).
        rmsnorm(po, ly.post_attn_norm, po, ex.svc_.model->config().rms_norm_eps, stream, ex.svc_.norm_w_off);
        elementwise_add_store(po, r, h, stream);
    } else if (has_post_attn_norm) {
        // Sandwich norm without FP32 accumulator: h = rmsnorm(po + r)
        // Fused: 3 ops (add_store + rmsnorm + memcpy) → 1 kernel
        add_rmsnorm_inplace(po, r, h, ly.post_attn_norm, ex.svc_.model->config().rms_norm_eps, stream,
                            ex.svc_.norm_w_off);
    } else {
        // Standard pre-norm: h = attn_out + residual. Batched decode with a dense FFN: the
        // add, the FFN residual save and the FFN norm run as one launch (#2414).
        const bool fuse_ffn_norm = layer_is_dense_ffn(ly) && !layer_is_moe(ly) && ly.o_bias.data == nullptr &&
                                   !debug_attn_steps;
        if (!(fuse_ffn_norm &&
              ex.gemm_.add_norm_for_smallm_(po, r, h, ffn_norm_weight(ly), no, ly.w_gate_id, n,
                                            ex.svc_.model->config().rms_norm_eps, ctx.mode, stream)))
            elementwise_add_store(po, r, h, stream);
    }
}

// Sandwich norm with FP32 accumulator (Gemma-3):
// FP32 residual += attn_out, then post_attn_norm → FP16 hidden.
void AttnLayerPass::post_attn_fp32_accum() {
    Tensor fp32_h = ex.svc_.view_tokens(ex.svc_.fp32_hidden, n);
    float post_eps = ex.svc_.model->config().rms_norm_eps;
    if (layer == 0 && debug_attn_steps) {
        IMP_LOG_DEBUG("[DEBUG_FWD] L0 fp32_accum_kernel: po=%p h=%p fp32_h=%p d=%d n=%d", po.data, h.data,
                      fp32_h.data, ex.svc_.model->config().d_model, n);
    }
    // Add attn output to FP32 accumulator, apply post_attn_norm, write FP16
    // 256 threads: d_model_v = d_model/8 (e.g. 480 for Gemma-3 3840),
    // so 2 iterations/thread. 512 wastes half the threads on idle lanes.
    if (layer == 0 && debug_attn_steps) {
        debug_fp32_accum_pre(fp32_h);
    }
    // Fused with the residual save and the MoE pre-norm where it can be (gemm/gemm_router_fp32_residual.cpp).
    ex.gemm_.fp32_post_attn_(layer, po, h, fp32_h, n, post_eps, ctx.mode, stream);
    if (layer == 0 && debug_attn_steps) {
        debug_tensor_stats_all("L0_post_fp32accum_h", ex.svc_.view_tokens(h, n), stream);
    }
}

void AttnLayerPass::debug_fp32_accum_pre(const Tensor& fp32_h) {
    debug_tensor_stats_all("L0_pre_fp32accum_h", ex.svc_.view_tokens(h, n), stream);
    debug_tensor_stats_all("L0_pre_fp32accum_po", ex.svc_.view_tokens(po, n), stream);
    debug_tensor_rows("pre_fp32accum_po_rows", ex.svc_.view_tokens(po, n), stream);
    debug_tensor_rows("pre_fp32accum_h_rows", ex.svc_.view_tokens(h, n), stream);
    // Dump FP32 accumulator state
    std::vector<float> fp32_tmp(static_cast<int64_t>(n) * ex.svc_.model->config().d_model);
    if (const cudaError_t cp_err = cudaMemcpy(fp32_tmp.data(), fp32_h.data, fp32_tmp.size() * sizeof(float),
                                              cudaMemcpyDeviceToHost);
        cp_err != cudaSuccess) {
        IMP_LOG_ERROR("[DEBUG_FWD] L0_fp32_accum_pre: D2H failed: %s", cudaGetErrorString(cp_err));
    } else {
        double fs = 0, fss = 0;
        for (auto v : fp32_tmp) {
            fs += v;
            fss += static_cast<double>(v) * v;
        }
        IMP_LOG_DEBUG("[DEBUG_FWD] L0_fp32_accum_pre: sum=%.4f L2=%.4f [0..2]=%.6f %.6f %.6f", fs,
                      std::sqrt(fss), fp32_tmp[0], fp32_tmp[1], fp32_tmp[2]);
        // Last row (row n-1)
        int off = (n - 1) * ex.svc_.model->config().d_model;
        double rs = 0, rss = 0;
        for (int i = 0; i < ex.svc_.model->config().d_model; i++) {
            rs += fp32_tmp[off + i];
            rss += static_cast<double>(fp32_tmp[off + i]) * fp32_tmp[off + i];
        }
        IMP_LOG_DEBUG("[DEBUG_FWD] L0_fp32_accum_pre[%d]: sum=%.4f L2=%.4f [0..2]=%.6f %.6f %.6f", n - 1, rs,
                      std::sqrt(rss), fp32_tmp[off], fp32_tmp[off + 1], fp32_tmp[off + 2]);
    }
}

void AttnLayerPass::epilogue() {
    // gpt-oss o_proj bias (#547): h holds residual + Wo·ao from whichever arm
    // ran — broadcast-add the bias per token here, after all fused variants.
    if (ly.o_bias.data != nullptr) {
        Tensor hv = ex.svc_.view_tokens(h, n);
        add_bias(hv, ly.o_bias, stream);
    }

    // LoRA delta on o_proj: h already holds residual + Wo.ao from whichever
    // arm ran (all fused arms require !has_post_attn_norm), so accumulating
    // s.(ao.A^T).B^T afterwards matches PEFT's wrapped-Linear semantics.
    // Sandwich-norm archs would need the delta INSIDE the norm; declined in v1 (logged).
    if (ex.svc_.lora) {
        if (ex.svc_.lora->get(layer, LoraProj::O) != nullptr) {
            if (!has_post_attn_norm) {
                ex.steering_.lora_on_(layer, LoraProj::O, ao.data, h.data, n, stream);
            } else {
                static LogOnce warned;
                if (warned.first()) {
                    IMP_LOG_WARN(
                        "LoRA: o_proj adapter on a post-attn-norm arch is unsupported (v1) — "
                        "delta skipped");
                }
            }
        }
    }
    if (debug_attn_steps) {
        debug_tensor_stats("L0_step4_after_oproj_residual", h, stream);
        debug_tensor_rows("step4_h-0", ex.svc_.view_tokens(h, n), stream);
        debug_tensor_stats_all("L0_step4_post_attn_all", ex.svc_.view_tokens(h, n), stream);
    }
}

}  // namespace imp

// Phase bodies kept in their historical files (one TU: see the file-size note in filesize_thresholds.toml).
#include "exec/attention/attention_runner_qkv.cpp"  // NOLINT(bugprone-suspicious-include): AttnLayerPass QKV phases
