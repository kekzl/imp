#include "exec/executor.h"
#include "exec/forward_rows.h"
#include "core/dispatch_policy_fwd.h"
#include "core/config/diagnostics.h"
#include "memory/device_alloc_all.h"
#include "exec/workspace.h"
#include "exec/workspace_sizes.h"
#include "exec/executor_kernels.h"
#include "exec/executor_helpers.h"
#include "memory/mem_account.h"
#include "compute/embedding.h"
#include "compute/layernorm.h"
#include "compute/rope.h"
#include "compute/gemm.h"
#include "compute/nvfp4_sfatom_quant.h"
#include "compute/activation.h"
#include "compute/moe_routing.h"
#include "compute/sampling.h"
#include "quant/quant_gemm.h"
#include "quant/dequant_gpu.h"
#include "quant/nvfp4_gemm.h"
#include "quant/mxfp4_gemm.h"
#include "core/logging.h"
#include "memory/kv_cache.h"
#include "memory/vram_allocator.h"
#include "core/pdl.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <algorithm>

namespace imp {

// Shared helpers (align256, make_workspace_tensor, vram_alloc, vram_free)
// are defined in executor_helpers.h

// ---------------------------------------------------------------------------
// GraphExecutor lifetime
// ---------------------------------------------------------------------------

GraphExecutor::~GraphExecutor() {
    moe_runner_.dump_moe_expert_diagnostics();  // histogram, then trace (moe_runner_diagnostics.cpp)
    free_buffers();
}

namespace {
// Gemma 4 V-norm weight (no learned weight): FP16 ones, max head_dim long (512 for the 26B model).
// false only on a failed upload (ERROR logged, init fails); a failed cudaMalloc leaves *buf null
// and V-norm off, as before.
bool alloc_v_norm_ones(const Model& model, void** buf) {
    int hd_max = 0;
    for (int v : model.config().head_dim_per_layer)
        hd_max = std::max(hd_max, v);
    if (hd_max == 0)
        hd_max = model.config().head_dim;
    size_t buf_bytes = static_cast<size_t>(hd_max) * sizeof(half);
    if (device_alloc_all(dev_req(*buf, buf_bytes)) != cudaSuccess)
        return true;
    // Fill with FP16 1.0 via memset is not possible (FP16 1.0 is 0x3C00).
    // Use a small host buffer + memcpy.
    std::vector<uint16_t> ones(hd_max, 0x3C00);  // FP16 1.0
    if (const cudaError_t err = cudaMemcpy(*buf, ones.data(), buf_bytes, cudaMemcpyHostToDevice);
        err != cudaSuccess) {
        IMP_LOG_ERROR("Gemma 4: V-norm ones upload failed: %s", cudaGetErrorString(err));
        return false;
    }
    IMP_LOG_INFO("Gemma 4: allocated V-norm ones buffer (%d halfs)", hd_max);
    return true;
}

// Widest packed expert FFN width (MoE except Gemma-4), moved verbatim out of init().
void init_expert_dims(const Model& model, const ModelConfig& cfg, LayerFacts& facts) {
    int& max_expert_eff = facts.max_expert_eff;
    max_expert_eff = cfg.expert_d_ff;
    if (facts.has_moe && cfg.arch != ModelArch::GEMMA4) {
        for (int li = 0; li < cfg.n_layers; li++) {
            const auto& L = model.layer(li);
            // gate/up packed: shape [n_experts, expert_d_ff, d_model]
            for (const auto* p : {&L.expert_gate_packed, &L.expert_up_packed}) {
                if (p->data && p->ndim >= 3)
                    max_expert_eff = std::max(max_expert_eff, static_cast<int>(p->shape[1]));
            }
            // down packed: shape [n_experts, d_model, expert_d_ff]
            if (L.expert_down_packed.data && L.expert_down_packed.ndim >= 3)
                max_expert_eff = std::max(max_expert_eff, static_cast<int>(L.expert_down_packed.shape[2]));
        }
        if (max_expert_eff != cfg.expert_d_ff) {
            IMP_LOG_WARN("expert_d_ff mismatch: config=%d, actual packed tensors=%d — using %d",
                         cfg.expert_d_ff, max_expert_eff, max_expert_eff);
        }
    }
}

// The RoPE tables init() fills (GraphExecutor members, read by attention/ through ExecServices).
struct RopeTables {
    float (&yarn_corr_dims)[2];
    DeviceOwned<float>& longrope_short_freqs;
    DeviceOwned<float>& longrope_long_freqs;
    int& longrope_orig_max_pos;
    int& longrope_n_pairs;
};

// YaRN correction dims and LongRoPE inverse frequencies (Phi-4), moved verbatim out of init().
bool init_rope_tables(const ModelConfig& cfg, const RopeTables& rt) {
    // Precompute YaRN correction dimensions if enabled
    if (cfg.yarn_ext_factor > 0.0f) {
        int hd = cfg.head_dim > 0 ? cfg.head_dim : (cfg.d_model / cfg.n_heads);
        int n_dims = (cfg.rope_dim > 0) ? cfg.rope_dim : hd;
        int n_ctx_orig = cfg.rope_n_ctx_orig > 0 ? cfg.rope_n_ctx_orig : cfg.max_seq_len;
        rope_yarn_corr_dims(n_dims, n_ctx_orig, cfg.rope_theta, cfg.yarn_beta_fast, cfg.yarn_beta_slow,
                            rt.yarn_corr_dims);
        IMP_LOG_INFO("YaRN corr_dims: [%.1f, %.1f] (n_dims=%d, n_ctx_orig=%d)", rt.yarn_corr_dims[0],
                     rt.yarn_corr_dims[1], n_dims, n_ctx_orig);
    }

    // Pre-compute LongRoPE inverse frequencies if enabled (Phi-4)
    if (!cfg.rope_short_factor.empty() && !cfg.rope_long_factor.empty()) {
        int hd = cfg.head_dim > 0 ? cfg.head_dim : (cfg.d_model / cfg.n_heads);
        int rd = (cfg.rope_dim > 0) ? cfg.rope_dim : hd;
        int pairs = rd / 2;
        rt.longrope_n_pairs = pairs;
        rt.longrope_orig_max_pos = cfg.rope_scaling_orig_max_pos;

        // inv_freq[i] = 1.0 / (factor[i] * theta^(2i/rd))
        std::vector<float> short_freqs(pairs), long_freqs(pairs);
        for (int i = 0; i < pairs; i++) {
            float base_freq = 1.0f / std::pow(cfg.rope_theta, (2.0f * i) / static_cast<float>(rd));
            short_freqs[i] = base_freq / cfg.rope_short_factor[i];
            long_freqs[i] = base_freq / cfg.rope_long_factor[i];
        }

        float *short_raw = nullptr, *long_raw = nullptr;
        const cudaError_t e = device_alloc_all(dev_req(short_raw, pairs * sizeof(float)),
                                               dev_req(long_raw, pairs * sizeof(float)));
        rt.longrope_short_freqs.adopt(short_raw, pairs * sizeof(float),
                                      nullptr);  // all-or-none: both or null
        rt.longrope_long_freqs.adopt(long_raw, pairs * sizeof(float), nullptr);
        if (e != cudaSuccess) {
            IMP_LOG_ERROR("Failed to allocate LongRoPE frequency buffers: %s", cudaGetErrorString(e));
            return false;
        }
        IMP_CUDA_CHECK_LOG(cudaMemcpy(rt.longrope_short_freqs.get(), short_freqs.data(),
                                      pairs * sizeof(float), cudaMemcpyHostToDevice));
        IMP_CUDA_CHECK_LOG(cudaMemcpy(rt.longrope_long_freqs.get(), long_freqs.data(), pairs * sizeof(float),
                                      cudaMemcpyHostToDevice));

        IMP_LOG_INFO("LongRoPE: %d freq pairs, orig_max_pos=%d", pairs, rt.longrope_orig_max_pos);
    }
    return true;
}

}  // namespace

bool GraphExecutor::init(const Model& model, QType compute_dtype, bool use_pdl, int max_batch_size,
                         int max_seq_len, bool use_fp8_prefill, int use_nvfp4_decode) {
    if (initialized_) {
        free_buffers();
    }

    model_ = &model;
    compute_dtype_ = compute_dtype;
    norm_w_off_ = model.config().norm_weight_offset;

    // Gemma 4: allocate a ones buffer for V-normalization (no learned weight).
    if (model.profile().v_rmsnorm && !alloc_v_norm_ones(model, &v_norm_ones_buf_))
        return false;
    use_pdl_ = use_pdl;
    wcache_.use_fp8 = use_fp8_prefill;
    wcache_.nvfp4_decode_mode = use_nvfp4_decode;
    // dual_path_quant is set separately by the engine after init
    hints_.prefer_nvfp4_decode = (use_nvfp4_decode > 0);

    const auto& cfg = model.config();

    // Detect model features for workspace sizing
    facts_.has_moe = (cfg.n_experts > 0 && cfg.n_experts_active > 0);
    facts_.has_ssm = (cfg.ssm_inner_size > 0);
    facts_.has_gdn = false;  // detected from tensor presence below
    facts_.has_dense_ffn = (cfg.d_ff > 0);
    // Scans all layers, so it is taken once here rather than per recurrent layer
    // in configure_ssm_workspace().
    facts_.ssm_z_cols = exec_ssm_z_cols(model);

    // Computes max expert FFN hidden dim from actual packed tensor shapes:
    // cfg.expert_d_ff may not match the tensors (e.g. Nemotron-H). Gemma 4's
    // ffn_gate_up_exps is fused (shape[1]=2*expert_d_ff) but splits at
    // weight_upload time; trust cfg.expert_d_ff over the pre-split shape.
    init_expert_dims(model, cfg, facts_);

    // Use engine-provided max_seq_len if given, otherwise fall back to model config.
    int effective_seq_len = (max_seq_len > 0) ? max_seq_len : cfg.max_seq_len;
    max_tokens_ = forward_rows(effective_seq_len, prefill_chunk_);
    // Full sequence-length capacity for the MLA absorbed latent KV cache
    // (Phase 3). Unlike max_tokens_ (per-forward, capped at 4096), this is the
    // max cached context the latent cache must hold.
    mla_absorb_max_seq_ = (effective_seq_len > 0) ? effective_seq_len : 4096;

    // Caps max_tokens for hybrid MoE+SSM/GDN models to bound workspace VRAM:
    // SSM state + cuBLAS S-matrix + workspace can exhaust 32 GB at
    // max_seq_len. Chunked-prefill on hybrids is supported (uniform attention
    // shapes across layers), but the cap keeps single-chunk prefills cheap;
    // longer prompts fall into the chunked path via effective_chunk. Default 2048; a larger
    // prefill chunk (8192 with host-resident experts) lifts it.
    hybrid_rows_cap_ = facts_.has_ssm && (facts_.has_moe || facts_.has_gdn);
    if (hybrid_rows_cap_) {
        const int capped = hybrid_forward_rows_cap(prefill_chunk_);
        if (max_tokens_ > capped) {
            IMP_LOG_INFO("executor_workspace.cu:%d: Capping max_tokens %d → %d for SSM/GDN hybrid", __LINE__,
                         max_tokens_, capped);
            max_tokens_ = capped;
        }
    }

    // Logits buffer holds only tokens needing an LM head projection: prefill 1
    // (last token), decode n_sequences, eval/verify processed in batches of
    // max_logit_tokens_. Floor 8: at batch=1 the buffer was [1,vocab],
    // serializing the verify LM head into one full-weight GEMV per row; >=4
    // rows lets the batched-M GEMV reuse each weight read across MR=4 rows.
    max_logit_tokens_ = std::max({max_batch_size, 8, 1});
    kv_ctx_tokens_ = effective_seq_len;
    kv_ctx_batch_ = std::max(max_batch_size, 0);

    // Wires the scratch-arena component with the live context it sizes
    // against (pointers to GraphExecutor members, e.g. facts_.has_gdn read live:
    // still false here, set true below); activation/phase tensors stay GraphExecutor-owned.
    ws_.init({.model = &model,
              .alloc = vram_alloc_,
              .compute_dtype = compute_dtype_,
              .max_tokens = &max_tokens_,
              .moe = &moe_,
              .has_moe = &facts_.has_moe,
              .has_ssm = &facts_.has_ssm,
              .has_gdn = &facts_.has_gdn,
              .has_dense_ffn = &facts_.has_dense_ffn,
              .max_expert_eff = &facts_.max_expert_eff,
              .max_logit_tokens = &max_logit_tokens_,
              .hidden = &hidden_,
              .residual = &residual_,
              .norm_out = &norm_out_,
              .logits = &logits_,
              .fp32_accum_buf = &fp32_accum_buf_,
              .fp32_hidden = &fp32_hidden_});

    // Computes shared workspace sizes before allocation; GDN detection must
    // run BEFORE these sizes are computed, since compute_shared_sizes() charges
    // 4 bytes/elem for GDN's FP32 input projection only if facts_.has_gdn is already
    // true. Reading it while still false under-reserved by 2x and corrupted
    // every token past the halfway point on a GDN+dense model (NaN from the
    // first recurrent layer that exceeded it, prefill-only, #1282); a GDN+MoE
    // model hid this because the MoE phase dominates the arena. Deliberately
    // placed AFTER the max_tokens cap above (which reads facts_.has_gdn while still
    // false) - that is the AS-BUILT behavior the T2 reservation replicates on purpose (AUDIT B18).
    {
        int gdn_idx = 0;
        for (int i = 0; i < cfg.n_layers; i++) {
            if (model_->layer(i).gdn_gate.data != nullptr) {
                gdn_idx++;
            }
        }
        if (gdn_idx > 0) {
            facts_.has_gdn = true;
            IMP_LOG_INFO("GDN layers: %d out of %d total", gdn_idx, cfg.n_layers);
        }
    }

    // Deferring GPU allocation maximizes VRAM available for expert weight upload.
    ws_.compute_shared_sizes(max_tokens_);

    // Build SSM layer index mapping
    if (facts_.has_ssm) {
        ssm_layer_map_.resize(cfg.n_layers, -1);
        int ssm_idx = 0;
        for (int i = 0; i < cfg.n_layers; i++) {
            if (model_->layer(i).ssm_in.data != nullptr) {
                ssm_layer_map_[i] = ssm_idx++;
            }
        }
        IMP_LOG_INFO("SSM layers: %d out of %d total", ssm_idx, cfg.n_layers);
    }

    // Registration promises the kernel calls pdl_wait() before its first global access
    // (core/pdl_device.cuh); a registered kernel may run while its producer still executes.
    // Only instrumented kernels register here; others register next to their pdl::launch.
    if (use_pdl_ && pdl::is_available()) {
        elementwise_add_pdl_register();
        nvfp4_gemv_pdl_register();
        layernorm_pdl_register();  // fp16 block / warp / residual variants (instrumented)
        rope_pdl_register();       // fused qk-norm + rope (instrumented)
        IMP_LOG_INFO("PDL registered on the instrumented decode kernels (elementwise add + NVFP4 GEMV family)");
    } else if (use_pdl_) {
        IMP_LOG_WARN("PDL requested but not available on this device/CUDA version");
        use_pdl_ = false;
    }

    // SMEM carveout maximizes L1 for bandwidth-bound GEMV kernels, independent of PDL.
    // Launch attribute, not a wait promise, so it applies here regardless of registration (#1833).
    mxfp4_gemv_set_l1_carveout();
    gemv_dp4a_set_l1_carveout();

    if (!init_rope_tables(cfg, {yarn_corr_dims_, longrope_short_freqs_, longrope_long_freqs_,
                                longrope_orig_max_pos_, longrope_n_pairs_}))
        return false;

    initialized_ = true;

    IMP_LOG_INFO(
        "GraphExecutor initialized: max_tokens=%d, d_model=%d, "
        "n_layers=%d, dtype=%s, pdl=%s",
        max_tokens_, cfg.d_model, cfg.n_layers, dtype_name(compute_dtype_), use_pdl_ ? "on" : "off");
    return true;
}

void GraphExecutor::raise_prefill_chunk(int n) {
    if (!initialized_ || n <= prefill_chunk_)
        return;
    prefill_chunk_ = n;
    int rows = forward_rows(kv_ctx_tokens_, prefill_chunk_);
    if (hybrid_rows_cap_)
        rows = std::min(rows, hybrid_forward_rows_cap(prefill_chunk_));
    if (rows <= max_tokens_)
        return;
    IMP_LOG_INFO("GraphExecutor: prefill chunk %d, max_tokens %d -> %d (workspaces not allocated yet)", n,
                 max_tokens_, rows);
    max_tokens_ = rows;
    ws_.compute_shared_sizes(max_tokens_);
}

// ---------------------------------------------------------------------------
// Phase 2: allocate all GPU workspace buffers (called after weight upload)
// ---------------------------------------------------------------------------

bool GraphExecutor::allocate_workspaces(bool experts_on_host) {
    if (!initialized_ || !model_)
        return false;
    inkling_ = make_inkling_runtime(*model_, vram_alloc_, max_tokens_, kv_ctx_tokens_, kv_ctx_batch_,
                                    layer_extras_.inkling_slab(), layer_extras_.inkling_lookahead());

    if (!ws_.allocate_persistent_workspace(max_tokens_)) {
        IMP_LOG_ERROR("Persistent workspace allocation failed — cannot run inference");
        return false;
    }
    if (!hc_alloc_(max_tokens_)) {
        IMP_LOG_ERROR("Gated residual workspace allocation failed — cannot run inference");
        return false;
    }
    if (!layer_extras_.ple_alloc_(max_tokens_)) {
        IMP_LOG_ERROR("PLE workspace allocation failed, cannot run inference");
        return false;
    }
    if (!layer_extras_.gemma_pli_alloc_(max_tokens_)) {
        IMP_LOG_ERROR("Gemma 4 per-layer input / KV-share workspace allocation failed, cannot run inference");
        return false;
    }
    if (!attention_.qsa_alloc_(max_tokens_)) {
        IMP_LOG_ERROR("QSA indexer workspace allocation failed, cannot run inference");
        return false;
    }
    if (!ws_.allocate_shared_workspace(max_tokens_)) {
        IMP_LOG_ERROR("Shared workspace allocation failed — cannot run inference");
        return false;
    }
    // Always allocate: GPU-resident layers need it even if other layers are host-resident.
    // Without it, all layers fall to the serial path (major perf regression).
    allocate_auxiliary_buffers(/*skip_batch_dequant=*/false);
    if (mla_scratch_unservable_) {
        // The only auxiliary buffer whose absence is not a slower path. Refusing
        // here turns a device fault inside the first KV projection into a load
        // failure that names the tenant (A7 step 4b.2, I6).
        IMP_LOG_ERROR("MLA QKV scratch could not be served from the engine arena — refusing to "
                      "load rather than running with a null KV projection buffer");
        return false;
    }
    if (!attention_.take_parallel_block_buffers_())
        return false;
    (void)experts_on_host;

    // Attribution is per-allocation in VRAMAllocator now. This used to note
    // workspace_estimate() — an ESTIMATE of persistent + shared — which both
    // double-counts the real allocations and misses every auxiliary buffer.

    return true;
}

size_t Workspace::workspace_estimate(bool include_attn_scores) const {
    if (!model_)
        return 0;
    const auto& cfg = model_->config();
    int d = cfg.d_model;
    size_t es = dtype_size(compute_dtype_);

    // Persistent: hidden + residual + norm_out + logits
    size_t persistent = (3 * align256(static_cast<size_t>(*max_tokens_) * d * es)) +
                        align256(static_cast<size_t>(*max_logit_tokens_) * cfg.vocab_size * sizeof(float));

    // Shared: max of phases (already computed in compute_shared_sizes)
    size_t shared = std::max({attn_shared_size_, ffn_shared_size_, moe_shared_size_, ssm_shared_size_});


    // FP32 accumulator for post-norm models (Gemma-3): 1 × max_tokens × d_model × 4
    bool has_post_norms = (cfg.norm_placement == NormPlacement::POST_NORM);
    size_t fp32_accum = has_post_norms ? align256(static_cast<size_t>(*max_tokens_) * d * sizeof(float)) : 0;

    // Auxiliary: compute real estimate from individual buffer sizes
    size_t auxiliary = 0;

    // Dequant scratch: max weight matrix elements × sizeof(half)
    {
        size_t max_elems = 0;
        for (int i = 0; i < cfg.n_layers; i++) {
            const auto& L = model_->layer(i);
            for (const auto* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.w_gate, &L.w_up, &L.w_down, &L.w_gate_shared,
                                  &L.w_up_shared, &L.w_down_shared, &L.ssm_in, &L.ssm_out}) {
                if (w->data)
                    max_elems = std::max(max_elems, static_cast<size_t>(w->numel()));
            }
        }
        auxiliary += max_elems * sizeof(uint16_t);
    }

    // Sampling result (SAMPLE_SCRATCH_BYTES ~65 KiB, multi-block top-k/top-p
    // partials) + MMVQ scratch + split-K scratch
    int nh_est = cfg.n_heads;
    int hd_est = cfg.head_dim > 0 ? cfg.head_dim : (d / nh_est);
    auxiliary += static_cast<int64_t>(128) * 1024;  // sampling (covers SAMPLE_SCRATCH_BYTES)
    auxiliary += static_cast<int64_t>(256) * 1024;  // MMVQ scratch (conservative)
    auxiliary += static_cast<size_t>(*max_logit_tokens_) * nh_est * 32 * (2 + hd_est) *
                 sizeof(float);  // split-K

    // Skip for MoE-heavy models (VRAM tight, FMHA family doesn't need it) and when the
    // allocator won't build one; FA2-served configs skip it entirely (#932), avoiding up to
    // 256 MiB of phantom headroom (#943).
    bool is_moe = (cfg.n_experts > 0 && cfg.n_experts_active > 0);
    if (include_attn_scores && !is_moe) {
        auxiliary += std::min(static_cast<size_t>(nh_est) * *max_tokens_ * *max_tokens_ * sizeof(half),
                              static_cast<size_t>(256) << 20);
    }

    // Safety margin for FP8 act buffers, misc (reduced for MoE to save VRAM)
    auxiliary += is_moe ? (8ULL << 20) : (32ULL << 20);

    return persistent + shared + fp32_accum + auxiliary;
}

// ---------------------------------------------------------------------------
// Unified workspace allocation
// ---------------------------------------------------------------------------

void Workspace::compute_shared_sizes(int max_tokens) {
    const auto& cfg = model_->config();
    int d = cfg.d_model;
    int ff = cfg.d_ff;
    int nh = cfg.n_heads;
    int nkv = cfg.n_kv_heads;
    int hd = cfg.head_dim > 0 ? cfg.head_dim : (d / nh);
    size_t es = dtype_size(compute_dtype_);

    // Attention phase: q, k+v (contiguous for batched GEMM), attn_out, proj_out
    // Check for Q+Gate interleaving (Qwen3.5): Q projection output is 2x larger
    // than standard Q when an attention output gate is present.
    int max_q_out = nh * hd;
    for (int i = 0; i < cfg.n_layers; i++) {
        const auto& ly = model_->layer(i);
        if (ly.wq.data) {
            int q_dim = static_cast<int>(ly.wq.shape[0]);
            max_q_out = std::max(max_q_out, q_dim);
        }
    }
    // MLA: mla_assemble_kv materialises K/V for all n_heads (not n_kv_heads=1).
    int kv_cols = (cfg.is_mla() ? nh : nkv) * hd;
    size_t kv_raw = static_cast<size_t>(max_tokens) * kv_cols * es;
    attn_shared_size_ = align256(static_cast<size_t>(max_tokens) * nh * hd * es)    // q (de-interleaved)
                        + align256(2 * kv_raw)                                      // k+v contiguous
                        + align256(static_cast<size_t>(max_tokens) * nh * hd * es)  // attn_out
                        + align256(static_cast<size_t>(max_tokens) * d * es)        // proj_out
                        +
                        (max_q_out > nh * hd
                             ? align256(static_cast<size_t>(max_tokens) * max_q_out * es)  // qv_full (Q+Gate)
                             : 0);
    // Attention output gate rows of a model without recurrent layers (split_output_gate).
    if (max_q_out > nh * hd && !*has_ssm_)
        attn_shared_size_ += align256(static_cast<size_t>(max_tokens) * nh * hd * es);

    // Dense FFN phase: gate, up, swiglu, ffn_out
    if (*has_dense_ffn_ && ff > 0) {
        ffn_shared_size_ = align256(static_cast<size_t>(max_tokens) * ff * es)    // gate_out
                           + align256(static_cast<size_t>(max_tokens) * ff * es)  // up_out
                           + align256(static_cast<size_t>(max_tokens) * ff * es)  // swiglu_out
                           + align256(static_cast<size_t>(max_tokens) * d * es);  // ffn_out
    }

    // MoE phase
    if (*has_moe_) {
        int ne = cfg.n_experts;
        int top_k = cfg.n_experts_active;
        int eff = *max_expert_eff_;
        int expanded = max_tokens * top_k;

        moe_shared_size_ = align256(static_cast<size_t>(max_tokens) * ne * sizeof(float))    // gate_logits
                           + align256(static_cast<size_t>(expanded) * d * es)                // gathered
                           + align256(static_cast<size_t>(expanded) * eff * es)              // expert_gate
                           + align256(static_cast<size_t>(expanded) * eff * es)              // expert_up
                           + align256(static_cast<size_t>(expanded) * eff * es)              // expert_swiglu
                           + align256(static_cast<size_t>(expanded) * d * es)                // expert_down
                           + align256(static_cast<size_t>(max_tokens) * d * sizeof(float));  // scatter_out
    }

    // SSM phase
    if (*has_ssm_) {
        int inner = cfg.ssm_inner_size;
        int n_heads = cfg.ssm_dt_rank;
        int conv_channels = cfg.ssm_conv_channels();
        int ssm_in_dim = cfg.ssm_proj_dim();

        size_t proj_elem_size = *has_gdn_ ? sizeof(float) : es;
        int fused_total_out = conv_channels + inner + (2 * n_heads);
        // z serves two tenants: the recurrent gate and the attention output
        // gate, which borrows it. Charge the wider one, or the borrow overruns
        // the neighbouring buffer on any model where the gate is wider.
        int z_cols = exec_ssm_z_cols(*model_);
        ssm_shared_size_ = align256(static_cast<size_t>(max_tokens) * ssm_in_dim *
                                    proj_elem_size)  // proj (FP32 for GDN)
                           + align256(static_cast<size_t>(max_tokens) * conv_channels * es)  // xBC
                           + align256(static_cast<size_t>(max_tokens) * inner * es)          // y
                           + align256(static_cast<size_t>(max_tokens) * z_cols * es)         // z
                           + align256(static_cast<size_t>(max_tokens) * d * es)              // out
                           + (*has_gdn_ ? exec_gdn_dt_bytes(max_tokens, n_heads, es)  // alpha | beta
                                        : align256(static_cast<size_t>(max_tokens) * n_heads * es))  // dt
                           + (*has_gdn_ ? align256(static_cast<size_t>(max_tokens) * fused_total_out * es)
                                       : 0);  // gdn_fused_proj (only on GDN models)
    }
}

bool Workspace::allocate_persistent_workspace(int max_tokens) {
    const auto& cfg = model_->config();
    int d = cfg.d_model;
    int v = cfg.vocab_size;
    size_t es = dtype_size(compute_dtype_);

    size_t hidden_sz = align256(static_cast<size_t>(max_tokens) * d * es);
    size_t residual_sz = align256(static_cast<size_t>(max_tokens) * d * es);
    size_t norm_out_sz = align256(static_cast<size_t>(max_tokens) * d * es);
    size_t logits_sz = align256(static_cast<size_t>(*max_logit_tokens_) * v * sizeof(float));

    size_t total = hidden_sz + residual_sz + norm_out_sz + logits_sz;

    persistent_workspace_ = DeviceOwned<void>::allocate(vram_alloc_, total, "persistent_workspace");
    if (!persistent_workspace_.get()) {
        IMP_LOG_ERROR("Failed to allocate persistent workspace (%.1f MiB)", total / (1024.0 * 1024.0));
        return false;
    }
    persistent_workspace_size_ = total;

    char* ptr = static_cast<char*>(persistent_workspace_.get());

    (*hidden_) = make_workspace_tensor(ptr, compute_dtype_, max_tokens, d, hidden_sz);
    (*residual_) = make_workspace_tensor(ptr, compute_dtype_, max_tokens, d, residual_sz);
    (*norm_out_) = make_workspace_tensor(ptr, compute_dtype_, max_tokens, d, norm_out_sz);

    {
        int64_t shape[2] = {static_cast<int64_t>(*max_logit_tokens_), static_cast<int64_t>(v)};
        (*logits_) = Tensor(ptr, QType::F32, 2, shape, true);
        ptr += logits_sz;
    }

    IMP_LOG_INFO("Persistent workspace: %.2f MiB (hidden+residual+norm+logits)", total / (1024.0 * 1024.0));

    // FP32 residual accumulator for post-norm architectures (Gemma-3).
    if (cfg.norm_placement == NormPlacement::POST_NORM) {
        size_t fp32_sz = align256(static_cast<size_t>(max_tokens) * d * sizeof(float));
        void* fp32_raw = nullptr;
        cudaError_t e2 = device_alloc_all(dev_req(fp32_raw, fp32_sz));
        fp32_accum_buf_->adopt(fp32_raw, fp32_sz, nullptr);
        if (e2 == cudaSuccess) {
            int64_t shape[2] = {static_cast<int64_t>(max_tokens), static_cast<int64_t>(d)};
            (*fp32_hidden_) = Tensor(fp32_accum_buf_->get(), QType::F32, 2, shape, true);
            IMP_LOG_INFO("FP32 residual accumulator: %.2f MiB (post-norm architecture)",
                         fp32_sz / (1024.0 * 1024.0));
        } else {
            IMP_LOG_WARN("Failed to allocate FP32 accumulator (%zu bytes): %s — falling back to FP16",
                         fp32_sz, cudaGetErrorString(e2));
        }
    }
    return true;
}

bool Workspace::allocate_shared_workspace(int max_tokens) {
    size_t max_shared = std::max({attn_shared_size_, ffn_shared_size_, moe_shared_size_, ssm_shared_size_});
    if (max_shared == 0)
        return true;  // no workspace needed

    bump_generation();  // fresh arena: any prior baked pointers are dead
    shared_workspace_ = DeviceOwned<void>::allocate(vram_alloc_, max_shared, "shared_workspace");
    if (!shared_workspace_.get()) {
        // Shared workspace is critical for GEMV scratch buffers. Retry past the headroom
        // (Nemotron-30B leaves <headroom free), still through the allocator so free_buffers()
        // and the accounting see the bytes.
        IMP_LOG_WARN("Shared workspace: allocator rejected (%.1f MiB), retrying past the headroom",
                     max_shared / (1024.0 * 1024.0));
        shared_workspace_ = DeviceOwned<void>::allocate(vram_alloc_, max_shared, "shared_workspace",
                                                        /*force=*/true);
        if (!shared_workspace_.get()) {
            IMP_LOG_ERROR("Failed to allocate shared workspace (%.1f MiB)", max_shared / (1024.0 * 1024.0));
            return false;
        }
    }
    shared_workspace_size_ = max_shared;
    shared_workspace_max_tokens_ = max_tokens;

    IMP_LOG_INFO(
        "Shared workspace: %.2f MiB = max(attn=%.1f, ffn=%.1f, moe=%.1f, ssm=%.1f MiB) "
        "— saved %.2f MiB vs separate allocation",
        max_shared / (1024.0 * 1024.0), attn_shared_size_ / (1024.0 * 1024.0),
        ffn_shared_size_ / (1024.0 * 1024.0), moe_shared_size_ / (1024.0 * 1024.0),
        ssm_shared_size_ / (1024.0 * 1024.0),
        (attn_shared_size_ + ffn_shared_size_ + moe_shared_size_ + ssm_shared_size_ - max_shared) /
            (1024.0 * 1024.0));

    // MoE routing pool (separate from shared workspace). Without it every MoE layer would
    // cudaMalloc + cudaFree 4 routing arrays (device-wide sync), so a failed pool fails init.
    if (*has_moe_) {
        const auto& cfg = model_->config();
        if (!moe_->routing_buffers.allocate(max_tokens, cfg.n_experts, cfg.n_experts_active, vram_alloc_))
            return false;
    }
    return true;
}

void Workspace::free_buffers() {
    if (shared_workspace_.get()) {
        shared_workspace_.reset();
        bump_generation();
    }
    shared_workspace_size_ = 0;
    if (persistent_workspace_.get()) {
        persistent_workspace_.reset();
    }
    persistent_workspace_size_ = 0;
}

// GraphExecutor::allocate_auxiliary_buffers(), free_buffers() are in
// executor_workspace_buffers.cpp

// pre_dequant_weights() is in executor_pre_dequant.cpp
// configure_*_workspace() are in workspace/workspace_planner.cpp; resize_workspace() and
// ExecServices::view_tokens() in executor_workspace_config.cpp

}  // namespace imp
