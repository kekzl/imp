#include "core/dispatch_policy_fwd.h"
#include "core/config/attention.h"
#include "memory/device_alloc_all.h"
#include "exec/attention/attention_runner.h"
#include <stdexcept>
#include "lora/lora_adapter.h"
#include "exec/executor_kernels.h"
#include "exec/executor_helpers.h"
#include "memory/kv_cache_manager.h"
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
#include "compute/attention.h"
#include "compute/attention_cublas.h"
#include "compute/attention_fmha_sm120.h"
#include "compute/attention_paged.h"
#include "compute/dispatch_record.h"  // resolved-path recording (#1205)
#include "compute/kv_gather.h"
#include "compute/mmq_q8_imma.h"
#include "quant/quant_gemm.h"
#include "quant/dequant_gpu.h"
#include "quant/fp8_quant.h"
#include "quant/nvfp4_gemm.h"
#include "quant/mxfp4_gemm.h"
#include "compute/hadamard.h"
#include "compute/mla_kv_assemble.h"
#include "compute/mla_absorb.h"
#include "exec/sparse_attn_select.h"
#include "core/cuda_errors.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "memory/kv_cache.h"
#include "core/pdl.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <utility>

#include "exec/attention/attention_runner_internal.h"
#include "exec/attention/attention_runner_pass.h"
namespace imp {

// File-local attention helpers moved to attention_runner_internal.h
// (try_fa2_fp16qk_prefill, dispatch_gemv_qkv_fused, set_l2_persist_kv,
//  clear_l2_persist) to keep this TU under the file-size gate.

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

void AttnLayerPass::finish_kv_inputs() {
    // Gemma 4: K=V sharing for global attention layers (wv==null): no V
    // projection exists, V is aliased from K. Copy K->V here so downstream
    // code (QK-norm, V-norm, KV-write, attention) sees a valid V tensor.
    if (prof.k_as_v_without_wv && !kv_shared && ly.wv.data == nullptr && kk.data != nullptr &&
        vv.data != nullptr) {
        size_t kv_bytes = static_cast<size_t>(n) * nkv * hd * dtype_size(kk.qtype);
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(vv.data, kk.data, kv_bytes, cudaMemcpyDeviceToDevice, stream));
    }

    // V-normalization (Gemma 4): per-head RMSNorm with NO learned weight.
    // Matches llama.cpp's `Vcur = ggml_rms_norm(Vcur, eps)` (gemma4-iswa.cpp:82).
    // Required for both K=V-shared global layers and standard SWA layers.
    if (prof.v_rmsnorm && !kv_shared && ex.svc_.v_norm_ones != nullptr) {
        int64_t vflat_shape[4] = {static_cast<int64_t>(n) * nkv, hd, 0, 0};
        Tensor v_flat(vv.data, vv.qtype, 2, vflat_shape, true);
        int64_t ones_shape[4] = {hd, 0, 0, 0};
        Tensor ones_w(ex.svc_.v_norm_ones, QType::F16, 1, ones_shape, true);
        rmsnorm(v_flat, ones_w, v_flat, eps, stream, 0.0f);
    }

    if (debug_attn_steps) {
        debug_tensor_stats("L0_step1_after_qkv_q", qv, stream);
        debug_tensor_stats("L0_step1_after_qkv_k", kk, stream);
    }
}

// Per-layer RoPE theta and sliding window (Gemma-3: alternating local/global layers).
// The window decision itself is centralized in layer_swa_window() (shared with
// the SWA-aware KV sizing); this block only resolves the per-layer RoPE params.
void AttnLayerPass::resolve_rope_window() {
    layer_rope_theta = cfg.rope_theta;
    layer_rope_freq_scale = cfg.rope_freq_scale;
    layer_sliding_window = layer_swa_window(cfg, prof, layer);
    // StreamingLLM: only meaningful when this layer also has a sliding window
    // (otherwise full attention covers the full context anyway). Resolved
    // again per-layer below in case Gemma-3 disables SWA on this layer.
    layer_n_sinks = ex.streaming_n_sinks_;
    if (prof.attn_variant == AttnVariant::GEMMA4_SWA) {
        // Gemma 4: per-layer SWA pattern stored in cfg.swa_layers (1=SWA, 0=global).
        bool is_swa = (layer < (int)cfg.swa_layers.size() && cfg.swa_layers[layer]);
        if (is_swa) {
            layer_rope_theta = (cfg.rope_theta_swa > 0.0f) ? cfg.rope_theta_swa : cfg.rope_local_theta;
            layer_rope_freq_scale = 1.0f;
        }
        // Global layer: full attention, model rope_theta, with freq scaling.
    } else if (prof.attn_variant == AttnVariant::GPTOSS_SWA) {
        // gpt-oss (#547): even layers sliding_attention (window 128), odd
        // layers full attention. Same RoPE (YaRN) on both layer types —
        // only the window toggles.
    } else if (cfg.sliding_window_pattern > 0) {
        bool is_global = (layer % cfg.sliding_window_pattern) == (cfg.sliding_window_pattern - 1);
        if (!is_global) {
            // Local layer: sliding window, local rope_theta, no freq scaling
            if (cfg.rope_local_theta > 0.0f)
                layer_rope_theta = cfg.rope_local_theta;
            layer_rope_freq_scale = 1.0f;  // no scaling for local layers
        }
    }
    // StreamingLLM: the eviction window applies to full-attention layers and to layers whose own
    // window is wider. A layer with a narrower window keeps it (its tokens are inside the kept
    // tail) and attends no sinks, so a sliding-attention layer stays the model's.
    if (ex.streaming_window_ > 0 &&
        (layer_sliding_window <= 0 || layer_sliding_window > ex.streaming_window_))
        layer_sliding_window = ex.streaming_window_;
    else
        layer_n_sinks = 0;
}

void AttnLayerPass::resolve_tables_and_freqs() {
    // SWA-aware KV sizing (kv_cache.swa_sizing): windowed layers read/write
    // the small SWA block group through the parallel table (-1 holes outside
    // the trailing window). nullptr table = feature off, every layer shares state.block_tables.
    layer_block_tables = (state.block_tables_swa != nullptr && layer_sliding_window > 0)
                             ? state.block_tables_swa
                             : state.block_tables;

    // Select LongRoPE frequency table based on context length (nullptr if not longrope)
    longrope_freqs = nullptr;
    if (ex.svc_.longrope_short_freqs.get()) {
        longrope_freqs = (state.max_context_len <= ex.svc_.longrope_orig_max_pos)
                             ? ex.svc_.longrope_short_freqs.get()
                             : ex.svc_.longrope_long_freqs.get();
    }
    // Gemma 4: per-layer rope_freqs (pre-computed effective frequencies for
    // global layers, gguf_loader.cpp:1160), matching llama.cpp's
    // gemma4-iswa.cpp passing them as freq_factors to ggml_rope_ext on
    // full_attention layers (n_rot=hd, proportional-rope schema ccss000000000000).
    if (prof.attn_variant == AttnVariant::GEMMA4_SWA) {
        bool layer_is_swa = (layer < (int)cfg.swa_layers.size() && cfg.swa_layers[layer]);
        if (!layer_is_swa && ly.rope_freqs.data && ly.rope_freqs.on_device) {
            longrope_freqs = static_cast<const float*>(ly.rope_freqs.data);
        }
    }
}

// Attention output gate (fused Q+gate): per-head interleaved
// [Q_h0(hd),Gate_h0(hd),...] is the only layout: correct for every checkpoint
// tested (Qwen3.5, Qwen3.6), matches HF's per-head chunk split, and NVFP4
// block-scale periodicity on disk confirms it.
void AttnLayerPass::split_output_gate() {
    if (has_attn_output_gate) {
        // The gate borrows the SSM z buffer (carved only by
        // configure_ssm_workspace(), which forward_logits runs only before a GDN or SSM layer).
        // Every gated checkpoint today is recurrent with a recurrent layer before
        // its first attention layer, so the buffer is live here, but this is not
        // guaranteed by construction: getting it wrong writes through a null/stale pointer silently, prefill
        // only.
        if (ex.svc_.ssm_z_buf.data == nullptr) {
            throw std::runtime_error(
                "attention output gate has no buffer: it borrows the SSM z buffer, which this "
                "model never carved (no recurrent layer ran before the first attention layer). "
                "See exec_ssm_z_cols() — the gate needs its own allocation on such a model.");
        }
        size_t es_q = dtype_size(ex.svc_.compute_dtype);
        int64_t gate_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(q_actual_dim)};
        attn_gate_buf = Tensor(ex.svc_.ssm_z_buf.data, ex.svc_.compute_dtype, 2, gate_shape, true);

        // Per-head interleaved (Qwen 3.5 layout): Q[t,h*hd:(h+1)*hd] =
        // src[t,h*2*hd:h*2*hd+hd], Gate = src[t,h*2*hd+hd:(h+1)*2*hd]. One fused
        // kernel replaces an nh x 2 cudaMemcpy2DAsync loop.
        attn_gate_split_interleaved(q_target.data, qv.data, attn_gate_buf.data, n, nh, hd, q_out_dim,
                                    static_cast<int>(es_q), stream);
    }
}

// Fused K-RoPE-into-KV-write is declined for: YaRN (#547, gpt-oss) - the
// fused kernels know only theta+1/scale, no ramp/attn_factor, so decode-
// written K would go plain-RoPE and degenerate from token 2; MLA - fused
// kernel doesn't support asymmetric K/V head dims (hd=192, vhd=128);
// M-RoPE active - the fused kernels take one position array per axis-blind rotation, which would
// silently misrotate image tokens.
bool AttnLayerPass::can_fuse_rope_kv(bool layer_rope) const {
    const bool mrope_active = state.mrope.positions != nullptr || state.mrope.pos_delta != nullptr;
    return (!state.is_prefill && n == 1 && qv.qtype == QType::F16 && state.kv_cache &&
            state.kv_cache->qtype() == QType::F16 && layer_rope && cfg.yarn_ext_factor <= 0.0f &&
            !cfg.is_mla() && !mrope_active);
}

// Per-layer rope_dim. Gemma 4: both SWA and global layers rotate the full
// head_dim; global layers' freq_factors (loaded as longrope_freqs) zero
// out most pairs to realize the GGUF's partial-rotary schedule (ccss000000000000).
int AttnLayerPass::rope_dim_for_layer() const {
    int layer_rope_dim = cfg.rope_dim;
    if (prof.rope_full_head_dim) {
        layer_rope_dim = hd;
    } else if (layer_rope_dim > hd || layer_rope_dim <= 0) {
        layer_rope_dim = hd;  // safety clamp
    }
    return layer_rope_dim;
}

// Fused QK-norm+RoPE: one CTA per head x token, replacing three separate launches per layer.
// No row-count cap: a prompt row must take the same QK-norm arithmetic in a 14-row
// tail chunk as in the full prefill (#2152). grid.y = n <= 65535.
void AttnLayerPass::qknorm_rope_launch(half* K, const Tensor& k_norm, int n_kv, int fused_rope_dim) {
    qknorm_rope_fused({.Q = static_cast<half*>(qv.data),
                       .K = K,
                       .q_norm_weight = static_cast<const half*>(ly.attn_q_norm.data),
                       .k_norm_weight = static_cast<const half*>(k_norm.data),
                       .n_heads = nh,
                       .n_kv_heads = n_kv,
                       .head_dim = hd,
                       .eps = eps,
                       .positions = state.positions,
                       .theta = layer_rope_theta,
                       .scaling = layer_rope_freq_scale,
                       .rope_dim = fused_rope_dim,
                       .neox = cfg.rope_neox,
                       .stream = stream,
                       .weight_offset = ex.svc_.norm_w_off,
                       .ext_factor = cfg.yarn_ext_factor,
                       .attn_factor = cfg.yarn_attn_factor,
                       .corr_dims = cfg.yarn_ext_factor > 0.0f ? ex.svc_.yarn_corr_dims : nullptr,
                       .longrope_inv_freqs = longrope_freqs,
                       .mrope = state.mrope,
                       .n_tokens = n});
}

// 4+5+6. QK-norm + RoPE: one fused kernel at every row count (full-head norms);
//    sub-head norms and models without QK-norm use separate kernels.
//    For decode with FP16 cache: fuse K-RoPE into KV write (saves 1 launch).
void AttnLayerPass::qk_norm_rope() {
    rope_k_deferred = false;  // true when K-RoPE will be fused into KV write
    bool has_qk_norm = (ly.attn_q_norm.data != nullptr && ly.attn_k_norm.data != nullptr);
    // NoPE: the whole arch (Nemotron-H) or this layer (Cohere2 full-attention layers).
    const bool layer_rope = prof.attn_variant != AttnVariant::NOPE && !cfg.layer_nope(layer);
    bool can_fuse = can_fuse_rope_kv(layer_rope);
    int fused_rope_dim = rope_dim_for_layer();
    if (kv_shared && ly.attn_q_norm.data != nullptr && n <= 65535 && qv.qtype == QType::F16) {
        // q_norm + RoPE on Q only (n_kv_heads 0); the shared K/V are normed and rotated.
        qknorm_rope_launch(static_cast<half*>(qv.data), ly.attn_q_norm, 0, fused_rope_dim);
    } else if (kv_shared) {
        throw std::runtime_error("Gemma 4 KV-shared layer needs q_norm and FP16 Q");
    } else if (has_qk_norm && n <= 65535 && ex.qk_norm_fusable_(ly, hd, n) && qv.qtype == QType::F16 &&
               layer_rope) {
        // Fused: QK-norm + RoPE in one kernel launch. Keeps norm
        // intermediate values in FP32 shared memory.
        qknorm_rope_launch(static_cast<half*>(kk.data), ly.attn_k_norm, nkv, fused_rope_dim);
    } else if (can_fuse && !has_qk_norm) {
        // Fused path: Q-only RoPE here, K-RoPE deferred to KV write
        const int effective_rope_dim = fused_rope_dim;
        const int pairs = effective_rope_dim / 2;
        const float inv_scaling = 1.0f / layer_rope_freq_scale;
        rope_q_only_fp16(static_cast<half*>(qv.data), state.positions, nh, hd, layer_rope_theta, inv_scaling,
                         pairs, cfg.rope_neox, longrope_freqs, stream);
        rope_k_deferred = true;
    } else {
        rope_separate(layer_rope);
    }
}

void AttnLayerPass::rope_separate(bool layer_rope) {
    ex.qk_norm_separate_(ly, qv, kk, n, nh, nkv, hd, eps, stream);
    int64_t q4r[4] = {1, n, nh, hd};
    int64_t k4r[4] = {1, n, nkv, hd};
    Tensor q4r_t = qv.reshape(4, q4r);
    Tensor k4r_t = kk.reshape(4, k4r);
    // Per-layer rope_dim. Gemma 4: full hd for both SWA and global;
    // global layers' freq_factors (longrope_freqs) realize the
    // partial-rotary schedule from the GGUF.
    int layer_rope_dim = rope_dim_for_layer();
    // NoPE attention (Nemotron-H): position lives in the Mamba layers,
    // rotating Q/K here scrambles positional binding (bag-of-words
    // prompts). QK-norm above still applies; only the rotation is skipped.
    if (layer_rope) {
        rope_forward({.Q = &q4r_t,
                      .K = &k4r_t,
                      .positions = state.positions,
                      .head_dim = hd,
                      .theta = layer_rope_theta,
                      .scaling = layer_rope_freq_scale,
                      .rope_dim = layer_rope_dim,
                      .neox = cfg.rope_neox,
                      .ext_factor = cfg.yarn_ext_factor,
                      .attn_factor = cfg.yarn_attn_factor,
                      .corr_dims = cfg.yarn_ext_factor > 0.0f ? ex.svc_.yarn_corr_dims : nullptr,
                      .stream = stream,
                      .longrope_inv_freqs = longrope_freqs,
                      .mrope = state.mrope});
    }
}

void AttnLayerPass::kv_share_and_temperature() {
    // Llama-4 query temperature past attn_temp_floor (Ministral 3, #2411); no-op when off.
    q_position_temperature(static_cast<half*>(qv.data), state.positions, n, nh, hd, cfg.attn_temp_scale,
                           cfg.attn_temp_floor, stream);
    // Gemma-4 KV sharing: a source layer keeps this chunk's K/V rows (no-op on other layers); a
    // shared layer attends to them plus the source's paged past (kv_layer_map_ -> source slot).
    if (kv_shared) {
        if (rope_k_deferred || !kv_share_bind(ex.svc_.gpli, cfg, layer, kk, vv, n))
            throw std::runtime_error("Gemma 4 KV-shared layer has no source K/V rows");
    } else {
        kv_share_save(ex.svc_.gpli, layer, kk, vv, n, stream);
    }

    if (debug_attn_steps) {
        debug_tensor_stats("L0_step2_after_rope_q", qv, stream);
        debug_tensor_stats("L0_step2_after_rope_k", kk, stream);
    }
}

void AttnLayerPass::prepare_attention() {
    // Attention scale per arch (model_config.h attention_softmax_scale): Granite override,
    // 1/sqrt(head_dim), Gemma 4 1.0, MLA times YaRN mscale_adj^2.
    scale = attention_softmax_scale(cfg, prof.unit_softmax_scale, hd);

    // gpt-oss learned attention sinks (#547): per-head logits acting as a
    // virtual extra softmax column. Only the cuBLAS prefill softmax and the
    // FP16 paged decode kernel understand them; prefill forces cuBLAS when sinks are present.
    attn_sinks = prof.learned_attn_sinks ? ly.attn_sinks.data : nullptr;

    // MLA absorbed-decode (opt-in): populates the per-layer latent cache with
    // this step's RMSNorm'd latent + post-RoPE decoupled key for BOTH prefill
    // and decode, so the cache is warm before the first decode step. Single-sequence only.
    mla_absorb_active = attention_section(ex.svc_.dispatch_policy()).mla_absorb && cfg.is_mla() &&
                        ex.mla_absorb_cache_.data() != nullptr && state.n_sequences == 1;
    if (mla_absorb_active) {
        half* cache_layer = ex.mla_absorb_cache_.data() +
                            (static_cast<size_t>(layer) * ex.mla_absorb_layer_stride_);
        mla_latent_cache_write(ex.mla_latent_buf_.data(), static_cast<const half*>(kk.data), cache_layer,
                               state.positions, n, nh, hd, cfg.qk_rope_head_dim, cfg.kv_lora_rank,
                               ex.svc_.mla_absorb_max_seq, stream);
    }
}

// Decode attention for `sub_n` one-token rows (decode_attend, executor_attention_decode.cpp): ragged
// prefill hands its riders (mixed prefill+decode step) to it as ONE batched launch per layer.
// Prefill attention for ONE sequence's rows (prefill_attend_seq, executor_attention_prefill.cpp):
// non-ragged callers pass bt_flat=nullptr, keeping write_kv_cache on its historical default path.
void AttnLayerPass::attend() {
    if (state.is_prefill && !state.chunk_decode_attn) {
        if (state.ragged_prefill())
            attend_ragged();
        else
            attend_prefill_single();
    } else {
        attend_decode();
    }
}

// Ragged cross-sequence prefill: loop the per-seq dispatch over
// row sub-ranges. QKV projection / QK-norm / RoPE above already
// ran row-wise over the concatenation.
void AttnLayerPass::attend_ragged() {
    const size_t es_r = dtype_size(ex.svc_.compute_dtype);
    auto rows_view = [&](const Tensor& t, int64_t cols, int row0, int nrows) -> Tensor {
        int64_t shape[2] = {static_cast<int64_t>(nrows), cols};
        char* p = static_cast<char*>(t.data) + (static_cast<size_t>(row0) * cols * es_r);
        return Tensor(p, t.qtype, 2, shape, true);
    };
    const int n_pf = state.n_sequences - state.n_riders;
    for (int s = 0; s < n_pf; ++s) {
        const int rb = state.h_seq_offsets[s];
        const int ns = state.h_seq_offsets[s + 1] - rb;
        if (ns <= 0)
            continue;
        const int* bt_s = state.block_tables + (static_cast<size_t>(s) * state.max_blocks_per_seq);
        prefill_attend_seq(ns, state.h_seq_q_offsets[s], rb,
                           rows_view(qv, static_cast<int64_t>(nh) * hd, rb, ns),
                           rows_view(kk, static_cast<int64_t>(nkv) * hd, rb, ns),
                           rows_view(vv, static_cast<int64_t>(nkv) * hd, rb, ns),
                           rows_view(ao, static_cast<int64_t>(nh) * hd, rb, ns), bt_s, bt_s,
                           /*bt_swa_flat=*/nullptr, state.positions + rb);
    }
    // Riders: trailing one-row members decode as one paged batch. Their
    // sub-state starts at sequence n_pf/row rb; ragged geometry is cleared so
    // the decode block sees a plain n_riders-sequence decode step.
    if (state.n_riders > 0) {
        const int rb = state.h_seq_offsets[n_pf];
        const int nr = state.h_seq_offsets[state.n_sequences] - rb;
        InferenceState rst = state;
        rst.is_prefill = false;
        rst.n_tokens = nr;
        rst.n_sequences = state.n_riders;
        rst.block_tables = state.block_tables + (static_cast<size_t>(n_pf) * state.max_blocks_per_seq);
        rst.block_tables_swa = nullptr;
        rst.context_lens = state.context_lens + n_pf;
        rst.positions = state.positions + rb;
        rst.max_context_len = state.rider_max_context_len;
        rst.seq_offsets = nullptr;
        rst.h_seq_offsets = nullptr;
        rst.h_seq_q_offsets = nullptr;
        rst.h_ssm_slots = nullptr;
        rst.n_riders = 0;
        decode_attend(rst, nr, rb, rows_view(qv, static_cast<int64_t>(nh) * hd, rb, nr),
                      rows_view(kk, static_cast<int64_t>(nkv) * hd, rb, nr),
                      rows_view(vv, static_cast<int64_t>(nkv) * hd, rb, nr),
                      rows_view(ao, static_cast<int64_t>(nh) * hd, rb, nr), rst.block_tables);
    }
}

void AttnLayerPass::attend_prefill_single() {
    prefill_attend_seq(n, state.prefill_offset, 0, qv, kk, vv, ao, layer_block_tables,
                       /*bt_flat=*/nullptr, /*bt_swa_flat=*/nullptr, /*seq_positions=*/nullptr);
    // Qwen4Exp QSA: the rows past 2050 tokens get the learned block selection
    // (the KV of this chunk is in the paged cache by now). A prefill this path
    // does NOT serve leaves no indexer keys behind, so the decode must stay dense
    // until the next pos0 == 0 prefill rebuilds them: qsa_seq_ok_ defaults to true
    // and nothing else clears it.
    if (ex.qsa_layer_(layer)) {
        if (state.n_sequences == 1 && state.kv_cache && state.kv_cache->qtype() == QType::F16)
            ex.qsa_prefill_(layer, state, n, no, qv, ao, layer_block_tables, scale, stream);
        else
            ex.qsa_seq_ok_ = false;
    }
}

void AttnLayerPass::attend_decode() {
    // Qwen4Exp QSA decode: selection + gather + paged kernel on the device, in place of
    // the dense kernel (identical bytes below 2051 tokens). One sequence only: the
    // indexer key caches belong to one sequence, like the PLE context.
    const bool qsa_dec = ex.qsa_layer_(layer) && n == 1 && state.n_sequences == 1 &&
                         !state.chunk_decode_attn && state.kv_cache && state.kv_cache->qtype() == QType::F16;
    if (!qsa_dec || !ex.qsa_decode_(layer, state, no, qv, ao, layer_block_tables, scale, stream))
        decode_attend(state, n, /*row_begin=*/0, qv, kk, vv, ao, layer_block_tables);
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
#include "exec/attention/attention_runner_decode.cpp"  // NOLINT(bugprone-suspicious-include): AttnLayerPass decode phases
#include "exec/attention/attention_runner_prefill.cpp"  // NOLINT(bugprone-suspicious-include): AttnLayerPass prefill phases
