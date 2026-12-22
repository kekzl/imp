// NOT a standalone TU: textually #include'd at the end of attention_runner.cpp (one TU, see
// filesize_thresholds.toml). Omitted from CMake; must not be compiled alone. QKV projection
// phases of AttnLayerPass (attention_runner_pass.h); the includes come from the includer.

namespace imp {

void AttnLayerPass::project_qkv() {
    if (prof.attn_variant == AttnVariant::MLA)
        project_qkv_mla();
    else
        project_qkv_dense();
    if (n == 1 || (n <= 32 && ctx.mode.decode_rows))
        ex.dense_l2pf_.fork_attention(ex.svc_, layer, stream);
}

// MLA (DeepSeek-V2/V3) materialized two-step KV projection.
// kv_a = norm_out @ kv_a_proj^T [n, kv_lora_rank+rope_dim]; latent =
// rmsnorm(kv_a[:,:kv_lora_rank]); k_rope = kv_a[:,kv_lora_rank:] (MQA-style
// shared); kv_b = latent @ kv_b_proj^T [n, n_heads*(nope_dim+v_head_dim)];
// K[h] = [pe(rope_dim)|nope(nope_dim)], V[h] = kv_b's last v_head_dim dims.
// RoPE layout: pe FIRST so rope_forward's leading-dims rotation applies
// unchanged; Q is reordered from HF [nope|pe] to [pe|nope] to match K.
// LIMITATION: LoRA deltas are NOT applied on the MLA path (Q-proj delta and
// the latent kv_a/kv_b projections have no LoRA wiring); a LoRA adapter on
// a DeepSeek MLA model is silently ignored except for a one-time warning.
void AttnLayerPass::project_qkv_mla() {
    if (ex.svc_.lora && ex.svc_.lora->has_any()) {
        static LogOnce mla_lora_warned;
        if (mla_lora_warned.first()) {
            IMP_LOG_WARN(
                "LoRA: adapter is loaded but the MLA attention path "
                "(DeepSeek-V2/V3) does not apply Q/kv_a/kv_b LoRA deltas "
                "— adapter ignored for attention projections");
        }
    }

    // 1. Attention RMSNorm: norm_out = rmsnorm(hidden, attn_norm).
    // Helper (with no small-M consumer named) keeps the producer-
    // quantize tag honest when this arm rewrites a tagged buffer.
    ex.gemm_.rmsnorm_for_smallm_(h, ly.attn_norm, no, kInvalidTensorID, n, eps, ctx.mode, stream,
                                 ex.svc_.norm_w_off);

    const int kv_lora_rank = cfg.kv_lora_rank;
    const int rope_dim = cfg.qk_rope_head_dim;
    const int nope_dim = cfg.qk_nope_head_dim;
    const int v_head_dim_mla = cfg.v_head_dim;
    const int kva_out = kv_lora_rank + rope_dim;
    const int kvb_out = nh * (nope_dim + v_head_dim_mla);

    // 2. Q projection + reorder [nope|pe] -> [pe|nope] in-place.
    ex.mla_q_projection_(ly, no, qv, n, eps, ctx);
    mla_reorder_q(static_cast<half*>(qv.data), n, nh, nope_dim, rope_dim, stream);

    const bool latent_rows = mla_rows_read_latents(cfg, state);
    // kv_a scratch is pre-allocated (mla_*_buf_), NOT cudaMallocAsync'd here:
    // stream-ordered alloc/free is rejected inside CUDA-graph capture (decode loop), silently falling
    // back to eager and degenerating.
    void* kv_a_buf = ex.mla_kv_a_buf_.data();
    {
        int64_t kva_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(kva_out)};
        Tensor kv_a(kv_a_buf, QType::F16, 2, kva_shape, true);
        ex.gemm_.gemm_via_handle_(ly.kv_a_proj_id, no, kv_a, ctx);

        // 4.-6. latent = rmsnorm(first kv_lora_rank cols of kv_a), k_rope = last rope_dim cols. One row
        // (decode): both are contiguous in kv_a, so the norm reads kv_a and writes latent_buf and the
        // assembly reads k_rope in place; n > 1 extracts both with strided copies first (two memcpy
        // nodes per layer, which also cut the decode graph's PDL chain).
        void* latent_buf = ex.mla_latent_buf_.data();
        void* k_rope_buf = static_cast<char*>(kv_a_buf) + (static_cast<size_t>(kv_lora_rank) * sizeof(half));
        int64_t lat_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(kv_lora_rank)};
        Tensor lat(latent_buf, QType::F16, 2, lat_shape, true);
        if (n == 1) {
            Tensor kv_lat(kv_a_buf, QType::F16, 2, lat_shape, true);
            rmsnorm(kv_lat, ly.kv_a_layernorm, lat, eps, stream);
        } else {
            IMP_CUDA_CHECK_LOG(cudaMemcpy2DAsync(latent_buf, static_cast<size_t>(kv_lora_rank) * sizeof(half),
                                                 kv_a_buf, static_cast<size_t>(kva_out) * sizeof(half),
                                                 static_cast<size_t>(kv_lora_rank) * sizeof(half),
                                                 static_cast<size_t>(n), cudaMemcpyDeviceToDevice, stream));
            // Latent rows: RoPE strides K by the head width.
            void* k_rope_dst = latent_rows ? kk.data : static_cast<void*>(ex.mla_k_rope_buf_.data());
            const size_t k_rope_cols = latent_rows ? hd : rope_dim;
            IMP_CUDA_CHECK_LOG(cudaMemcpy2DAsync(k_rope_dst, k_rope_cols * sizeof(half),
                                                 static_cast<const char*>(kv_a_buf) +
                                                     static_cast<size_t>(kv_lora_rank) * sizeof(half),
                                                 static_cast<size_t>(kva_out) * sizeof(half),
                                                 static_cast<size_t>(rope_dim) * sizeof(half),
                                                 static_cast<size_t>(n), cudaMemcpyDeviceToDevice, stream));
            k_rope_buf = k_rope_dst;
            rmsnorm(lat, ly.kv_a_layernorm, lat, eps, stream);
        }

        if (latent_rows) {
            nkv = 1;
            int64_t key_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(hd)};
            kk = Tensor(k_rope_buf, QType::F16, 2, key_shape, true);
            ex.mla_rope_key_ = static_cast<const half*>(kk.data);
            ex.mla_rope_stride_ = hd;
            return;
        }

        // 7. kv_b = latent @ kv_b_proj^T   [n, kvb_out]
        void* kv_b_buf = ex.mla_kv_b_buf_.data();
        {
            int64_t kvb_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(kvb_out)};
            Tensor kvb(kv_b_buf, QType::F16, 2, kvb_shape, true);
            ex.gemm_.gemm_via_handle_(ly.kv_b_proj_id, lat, kvb, ctx);
        }

        // Scatter into K [pe|nope] and V. V is [n,n_heads,hd], over-allocated to
        // K's head_dim (hd=rope_dim+nope_dim): real v_head_dim values first, tail
        // zeroed. This lets prefill kernels (which assume V shares K's head_dim)
        // and the paged-decode KV write see a uniform hd-wide V layout; the zero tail contributes
        // nothing to P.V.
        const int v_dst_hd = rope_dim + nope_dim;  // == hd
        mla_assemble_kv(static_cast<const half*>(kv_b_buf), static_cast<const half*>(k_rope_buf),
                        static_cast<half*>(kk.data), static_cast<half*>(vv.data), n, nh, nope_dim,
                        v_head_dim_mla, rope_dim, stream, v_dst_hd);
        ex.mla_rope_key_ = static_cast<const half*>(kk.data);  // head 0, rotated by qk_norm_rope
        ex.mla_rope_stride_ = nh * hd;
    }
    // No cudaFree: mla_*_buf_ are persistent workspace (graph-safe).
}

void AttnLayerPass::project_qkv_dense() {
    // MXFP4 decode path: native MXFP4 GEMV with UE8M0 scales
    const WeightHandle* mxfp4_hwq = handle_of(ly.wq_id);
    const WeightHandle* mxfp4_hwk = handle_of(ly.wk_id);
    const WeightHandle* mxfp4_hwv = handle_of(ly.wv_id);
    bool mxfp4_qkv = (!has_attn_output_gate && n == 1 && mxfp4_linear_tier(mxfp4_hwq) &&
                      mxfp4_linear_tier(mxfp4_hwk) && mxfp4_linear_tier(mxfp4_hwv));
    // NVFP4 decode path uses FP16 input (no Q8_1 quantization). Two sources:
    // primary NVFP4 storage tier (native models), and the secondary NVFP4
    // decode cache for Q8_0/Q6_K/Q5_K models (c8763ad regressed this fallback; restored by also probing
    // wcache_.nvfp4, now the handle's entry).
    const NvFP4CacheEntry* nv_q_e = nvfp4_entry_of(mxfp4_hwq);
    const NvFP4CacheEntry* nv_k_e = nvfp4_entry_of(mxfp4_hwk);
    const NvFP4CacheEntry* nv_v_e = nvfp4_entry_of(mxfp4_hwv);
    const bool wq_is_nvfp4 = nvfp4_tier_or_entry(mxfp4_hwq, nv_q_e);
    const bool wk_is_nvfp4 = nvfp4_tier_or_entry(mxfp4_hwk, nv_k_e);
    const bool wv_is_nvfp4 = nvfp4_tier_or_entry(mxfp4_hwv, nv_v_e);
    bool nvfp4_qkv = (!has_attn_output_gate && n == 1 && wq_is_nvfp4 && wk_is_nvfp4 && wv_is_nvfp4);
    // Gemma-4: disable fused QKV when FP32 accum is active — the fused kernel
    // reads FP16 h instead of fp32_hidden_, losing precision through 128-expert routing.
    bool fused_qkv = (!has_attn_output_gate && !(using_fp32_accum && prof.fp32_residual_norms) &&
                      ex.dp4a_qkv_route_(ly, n, no));
    if (mxfp4_qkv) {
        qkv_mxfp4(mxfp4_hwq, mxfp4_hwk, mxfp4_hwv);
    } else if (nvfp4_qkv) {
        qkv_nvfp4(mxfp4_hwq, mxfp4_hwk, mxfp4_hwv, nv_q_e, nv_k_e, nv_v_e);
    } else if (fused_qkv) {
        ex.dp4a_qkv_(ly, layer, h, no, qv, kk, vv, eps, stream);
    } else {
        qkv_gemm();
    }
    qkv_bias_and_lora();
}

// MXFP4 fused QKV: RMSNorm, optional Hadamard, then MXFP4 GEMV
void AttnLayerPass::qkv_mxfp4(const WeightHandle* mxfp4_hwq, const WeightHandle* mxfp4_hwk,
                              const WeightHandle* mxfp4_hwv) {
    rmsnorm(h, ly.attn_norm, no, eps, stream, ex.svc_.norm_w_off);
    int q_rows = static_cast<int>(mxfp4_hwq->shape[0]);
    int k_rows = static_cast<int>(mxfp4_hwk->shape[0]);
    int v_rows = static_cast<int>(mxfp4_hwv->shape[0]);
    int K = static_cast<int>(mxfp4_hwq->shape[1]);
    int hbs = mxfp4_hwq->payload.mxfp4.hadamard_bs;
    if (hbs > 0 && hadamard_block_size_valid(hbs))
        hadamard_transform_fp16(static_cast<const half*>(no.data), static_cast<half*>(no.data), 1, K, hbs,
                                stream);
    // Reconstruct MxFP4SfAtomWeight structs from handle payloads.
    auto make_mxfp4 = [](const WeightHandle* wh) {
        MxFP4SfAtomWeight mw;
        mw.data = wh->payload.mxfp4.weight;
        mw.scale_factors = wh->payload.mxfp4.scales;
        mw.linear_scales = wh->payload.mxfp4.linear_scales;
        mw.hadamard_bs = wh->payload.mxfp4.hadamard_bs;
        mw.tensor_scale = 1.0f;
        mw.N = static_cast<int>(wh->shape[0]);
        mw.K = static_cast<int>(wh->shape[1]);
        mw.sf_bytes = mxfp4_sfatom_size(mw.N, mw.K);
        return mw;
    };
    auto mw_q = make_mxfp4(mxfp4_hwq);
    auto mw_k = make_mxfp4(mxfp4_hwk);
    auto mw_v = make_mxfp4(mxfp4_hwv);
    gemv_mxfp4_qkv_fused(mw_q, mw_k, mw_v, static_cast<const half*>(no.data), static_cast<half*>(qv.data),
                         static_cast<half*>(kk.data), static_cast<half*>(vv.data), q_rows, k_rows, v_rows, K,
                         stream);
    ex.gemm_.record_dense_({ly.wq_id, ly.wk_id, ly.wv_id}, DensePath::QKV_GEMV_MXFP4);
}

// NVFP4 fused QKV: RMSNorm to FP16 (or folded into the producer), then NVFP4 GEMV
void AttnLayerPass::qkv_nvfp4(const WeightHandle* mxfp4_hwq, const WeightHandle* mxfp4_hwk,
                              const WeightHandle* mxfp4_hwv, const NvFP4CacheEntry* nv_q_e,
                              const NvFP4CacheEntry* nv_k_e, const NvFP4CacheEntry* nv_v_e) {
    const bool nv_q_secondary = (nv_q_e != nullptr);
    const bool nv_k_secondary = (nv_k_e != nullptr);
    const bool nv_v_secondary = (nv_v_e != nullptr);
    // QSA decode reads the normalised `no` after this GEMV: no fold on its layers.
    const NvFP4NormFoldIn qkv_fold = ex.fold_.norm_fold_or_norm_(!ex.qsa_layer_(layer), h, ly.attn_norm, no,
                                                                 kInvalidTensorID, n, eps, ctx.mode, stream);
    // Pick the NvFP4QuantResult: secondary cache (Q8_0+NVFP4-decode) is
    // already a populated struct; primary-tier handle needs reconstruction.
    auto from_handle = [](const WeightHandle* hw) {
        NvFP4QuantResult tmp;
        tmp.packed_data = hw->payload.nvfp4.data;
        tmp.micro_scales = hw->payload.nvfp4.block_scales;
        tmp.tensor_scale = (hw->payload.nvfp4.tensor_scale != nullptr) ? *hw->payload.nvfp4.tensor_scale
                                                                       : 1.0f;
        tmp.N = static_cast<int>(hw->shape[0]);
        tmp.K = hw->shape[1] * 2;
        return tmp;
    };
    // NOLINTNEXTLINE(cppcoreguidelines-slicing): the base is the view (weight_cache_entries.h)
    NvFP4QuantResult nv_q = nv_q_secondary ? NvFP4QuantResult(*nv_q_e) : from_handle(mxfp4_hwq);
    // NOLINTNEXTLINE(cppcoreguidelines-slicing): the base is the view (weight_cache_entries.h)
    NvFP4QuantResult nv_k = nv_k_secondary ? NvFP4QuantResult(*nv_k_e) : from_handle(mxfp4_hwk);
    // NOLINTNEXTLINE(cppcoreguidelines-slicing): the base is the view (weight_cache_entries.h)
    NvFP4QuantResult nv_v = nv_v_secondary ? NvFP4QuantResult(*nv_v_e) : from_handle(mxfp4_hwv);
    int q_rows = nv_q.N;
    int k_rows = nv_k.N;
    int v_rows = nv_v.N;
    int K = nv_q.K;
    gemv_nvfp4_qkv_fused(nv_q, nv_k, nv_v, static_cast<const half*>(no.data), static_cast<half*>(qv.data),
                         static_cast<half*>(kk.data), static_cast<half*>(vv.data), q_rows, k_rows, v_rows, K,
                         stream, qkv_fold);
    ex.gemm_.record_dense_({ly.wq_id, ly.wk_id, ly.wv_id}, DensePath::QKV_GEMV_NVFP4);
}

// Gemma-4 FP32 accum path: read the FP32 residual directly to avoid the
// FP16 round-trip that drops ~1-2% precision per layer and drifts the
// last-token hidden state (sign-flip at L29).
// FP8 prefill path: quantize norm_out→FP8 once, 3 separate FP8 GEMMs
// Use handle tier checks instead of wcache_ probes.
void AttnLayerPass::qkv_gemm() {
    const WeightHandle* fp8_hwq = handle_of(ly.wq_id);
    const WeightHandle* fp8_hwk = handle_of(ly.wk_id);
    const WeightHandle* fp8_hwv = handle_of(ly.wv_id);
    bool fp8_qkv_available = (fp8_tier(fp8_hwq) && fp8_tier(fp8_hwk) && fp8_tier(fp8_hwv));
    // The FP8 x FP8 rows quantize `no` themselves and know no fold: with a pending one (NVFP4
    // producer, n == 1) they read an unnormalised row. Declined here, the norm runs instead.
    const bool fp8_qkv_rows = fp8_qkv_rows_take(n, ex.svc_.fp8x8_min_rows, fp8_qkv_available);
    // Norm fold: only try_attn_qkv_fused_m1_ below reads a folded `no` (n == 1).
    NvFP4NormFoldIn m1_fold{};
    if (using_fp32_accum && prof.fp32_residual_norms) {
        ex.gemm_.fp32_attn_norm_(layer, no, n, eps, ctx.mode, stream);
    } else {
        // Producer fusion: quantize into the small-M scratch inside
        // the norm kernel when Q will take that route (batched
        // decode, NVFP4_SFATOM tier); falls back to plain rmsnorm.
        m1_fold = ex.fold_.norm_fold_or_norm_(attn_norm_fold_rows(n, fp8_qkv_rows) && !ex.qsa_layer_(layer) &&
                                                  ly.wv.data != nullptr,
                                              h, ly.attn_norm, no, ly.wq_id, n, eps, ctx.mode, stream);
    }

    // q/k/v share the quantized input: all three GEMMs take the scale it was quantized with.
    const Fp8ActScale fp8_a_scale = fp8_qkv_rows ? ex.gemm_.quantize_act_fp8_(*fp8_hwq, no, stream)
                                                 : Fp8ActScale{};
    if (fp8_a_scale)
        qkv_fp8x8(fp8_hwq, fp8_hwk, fp8_hwv, fp8_a_scale);
    else
        qkv_fp16_routes(m1_fold);
}

void AttnLayerPass::qkv_fp8x8(const WeightHandle* fp8_hwq, const WeightHandle* fp8_hwk,
                              const WeightHandle* fp8_hwv, Fp8ActScale fp8_a_scale) {
    Tensor fp8_no(ex.svc_.qscratch.fp8_act.get(), QType::FP8_E4M3, no.ndim, no.shape, true);
    // Reconstruct FP8 weight tensors from handle payloads.
    auto make_fp8_tensor = [](const WeightHandle* hw) {
        int64_t wshape[2] = {hw->shape[0], hw->shape[1]};
        return Tensor(hw->payload.fp8.data, QType::FP8_E4M3, 2, wshape, true);
    };
    Tensor fp8_tq = make_fp8_tensor(fp8_hwq);
    Tensor fp8_tk = make_fp8_tensor(fp8_hwk);
    Tensor fp8_tv = make_fp8_tensor(fp8_hwv);
    const Tensor w3[3] = {fp8_tq, fp8_tk, fp8_tv};
    Tensor* const o3[3] = {&q_target, &kk, &vv};
    const float* const s3[3] = {fp8_hwq->payload.fp8.d_scale, fp8_hwk->payload.fp8.d_scale,
                                fp8_hwv->payload.fp8.d_scale};
    const TensorID i3[3] = {ly.wq_id, ly.wk_id, ly.wv_id};
    ex.gemm_.gemm_fp8x8_multi_(i3, fp8_no, w3, o3, s3, 3, fp8_a_scale, ctx.mode, stream);
}

// Fused K+V path: one strided batched GEMM for both projections, looked
// up via WeightRegistry handle (wcache_ is the storage owner only, not the
// lookup mechanism now). Gemma 4 per-layer shapes break the strided-batched K+V layout
// assumption.
void AttnLayerPass::qkv_fp16_routes(const NvFP4NormFoldIn& m1_fold) {
    const Tensor* fused_kv = nullptr;
    Tensor fused_from_handle;
    if (ly.fused_kv_id != kInvalidTensorID) {
        const auto& kv_h = ex.svc_.registry.handle(ly.fused_kv_id);
        if (kv_h.payload.fp16.data) {
            fused_from_handle = Tensor(kv_h.payload.fp16.data, QType::F16, 2, kv_h.shape, true);
            fused_kv = &fused_from_handle;
        }
    }
    if (n > 1 && fused_kv && !per_layer_shapes) {
        // Q: still separate (different output dim with GQA)
        ex.gemm_.gemm_via_handle_(ly.wq_id, no, q_target, ctx);
        // K+V: one batched cuBLAS call
        gemm_kv_batched(no, *fused_kv, kk, vv, stream);
        ex.gemm_.record_dense_({ly.wk_id, ly.wv_id}, DensePath::FP16_PAIR_BATCHED);
    } else {
        qkv_per_weight(m1_fold);
    }
}

// NVFP4 SfAtom prefill QKV reads the SAME normed input three times:
// quantize once (Q's dispatch) into the activation scratch, K/V skip the
// re-quantize via the act-quant hint. Bit-identical reuse.
GemmContext AttnLayerPass::qkv_kv_ctx() const {
    GemmContext kv_ctx = ctx;
    if (n > 1 && ex.gemm_.prefill_routes_nvfp4_sfatom_(ly.wq_id, n, ctx.mode) &&
        ex.gemm_.prefill_routes_nvfp4_sfatom_(ly.wk_id, n, ctx.mode) &&
        (ly.wv.data == nullptr || ex.gemm_.prefill_routes_nvfp4_sfatom_(ly.wv_id, n, ctx.mode))) {
        kv_ctx = ctx.with_act_quant_hint(no.data, n, static_cast<int>(no.shape[1]));
    } else if (n > 32 && ly.wv.data != nullptr &&
               ex.svc_.registry.handle(ly.wq_id).source_qtype == QType::Q8_0 &&
               ex.svc_.registry.handle(ly.wk_id).source_qtype == QType::Q8_0 &&
               ex.svc_.registry.handle(ly.wv_id).source_qtype == QType::Q8_0) {
        // Q8_0 IMMA prefill: same dedupe through the IMMA activation scratch. The tag is
        // cleared first, so k/v reuse only a quantize q's own dispatch wrote (#2416).
        mmq_imma_act_forget();
        kv_ctx = ctx.with_act_quant_hint(no.data, n, static_cast<int>(no.shape[1]));
    }
    return kv_ctx;
}

void AttnLayerPass::qkv_per_weight(const NvFP4NormFoldIn& m1_fold) {
    GemmContext kv_ctx = qkv_kv_ctx();
    // Batched decode on the small-M NVFP4 path: q|k|v as one
    // launch (the 16-tile k/v shapes ride q's wave instead of
    // a striped kernel + reduce each). Declines fall through.
    bool qkv_multi = false;
    if (n > 1 && ly.wv.data != nullptr) {
        const TensorID qkv_ids[3] = {ly.wq_id, ly.wk_id, ly.wv_id};
        Tensor* qkv_outs[3] = {&q_target, &kk, &vv};
        qkv_multi = ex.gemm_.try_smallm_multi_dispatch_(qkv_ids, qkv_outs, 3, no, ctx) ||
                    ex.gemm_.try_smallm_a16_multi_(qkv_ids, qkv_outs, 3, no, ctx);
    } else if (n > 1 && ly.wk.data != nullptr) {
        // K=V layer (Gemma-4 global attention): q|k as one launch, v copied from k below.
        qkv_multi = ex.gemm_.try_smallm_pair_dispatch_(ly.wq_id, ly.wk_id, no, q_target, kk, ctx);
    }
    // Single-stream decode on gated attention (the ungated
    // nvfp4_qkv path above already fuses): q|k|v in one
    // NVFP4 GEMV launch instead of three.
    if (!qkv_multi && n == 1 && ly.wv.data != nullptr)
        qkv_multi = ex.recurrent_.try_attn_qkv_fused_m1_(ly, no, q_target, kk, vv, ctx.mode, stream, m1_fold);
    if (!qkv_multi && m1_fold.ssq)
        rmsnorm(h, ly.attn_norm, no, eps, stream, ex.svc_.norm_w_off);
    // GGUF twin: q|k|v of mixed qtypes in one dp4a launch, one quantize.
    if (!qkv_multi && n == 1 && ly.wv.data != nullptr) {
        const TensorID qkv_ids[3] = {ly.wq_id, ly.wk_id, ly.wv_id};
        Tensor* qkv_outs[3] = {&q_target, &kk, &vv};
        qkv_multi = ex.recurrent_.dp4a_multi_m1_(qkv_ids, qkv_outs, 3, no, ctx, stream);
    }
    if (!qkv_multi)
        qkv_multi = ex.try_i8b32_qkv_(ly, no, q_target, kk, vv, ctx);
    if (!qkv_multi) {
        ex.gemm_.gemm_via_handle_(ly.wq_id, no, q_target, ctx);
        if (ly.wk.data != nullptr)  // null: Gemma-4 KV-shared layer, Q only
            ex.gemm_.gemm_via_handle_(ly.wk_id, no, kk, kv_ctx);
        if (ly.wv.data != nullptr) {
            ex.gemm_.gemm_via_handle_(ly.wv_id, no, vv, kv_ctx);
        }
    }
    // else: K=V sharing path — vv populated below from kk.
}

void AttnLayerPass::qkv_bias_and_lora() {
    // Apply Q/K/V biases if present (Qwen2) — fused 3-way for 1 launch
    add_bias_3way(qv, ly.q_bias, kk, ly.k_bias, vv, ly.v_bias, stream);

    // LoRA deltas on the raw projection outputs (pre QK-norm/pre RoPE, matches
    // HF PEFT's wrapped-Linear semantics). Every QKV arm materializes the
    // normed input in `no` (the fused dp4a arm side-writes it when an adapter is active).
    if (ex.svc_.lora) {
        ex.steering_.lora_on_(layer, LoraProj::Q, no.data, q_target.data, n, stream);  // gated: [q | gate]
        ex.steering_.lora_on_(layer, LoraProj::K, no.data, kk.data, n, stream);
        ex.steering_.lora_on_(layer, LoraProj::V, no.data, vv.data, n, stream);
    }
}

}  // namespace imp
