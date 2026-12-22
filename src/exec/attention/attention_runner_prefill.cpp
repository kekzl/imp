// Prefill attention dispatch of AttentionRunner::run_attention (AttnLayerPass, attention_runner_pass.h).
// NOT a standalone TU: textually #include'd at the end of attention_runner_attend.cpp (one TU, see
// filesize_thresholds.toml). Omitted from CMake; must not be compiled alone. Per-sequence geometry
// arrives as parameters; the ragged cross-sequence path loops it.
// clang-format off: designated-initializer argument lists stay packed (file-size gate)

namespace imp {

void AttnLayerPass::prefill_attend_seq(int seq_n, int q_offset, int row_begin, Tensor seq_q, Tensor seq_k,
                                       Tensor seq_v, Tensor seq_ao, const int* seq_block_tables,
                                       const int* bt_flat, const int* bt_swa_flat, const int* seq_positions) {
    // FP8 KV: this chunk sees its own rows at cache precision, like the gathered past (prefix-cache
    // resend: same greedy reply at a 64- and a 192-token hit).
    ex.round_prefill_kv_to_cache(layer, state, seq_k, seq_v, row_begin, seq_n, stream);
    if (q_offset > 0) {
        prefill_chunked(seq_n, q_offset, row_begin, seq_q, seq_k, seq_v, seq_ao, seq_block_tables, bt_flat,
                        bt_swa_flat, seq_positions);
        return;
    }

    // Prefill dispatch: learned sinks fold into FA2, WMMA FMHA and the cuBLAS softmax.
    // Uniform per-layer shapes (GDN/Mamba2 hybrids) are FA2-servable, same as
    // the chunked path (#924); only truly heterogeneous shapes (Gemma-4 dual
    // head_dim) require cuBLAS. Without this,
    // hybrids never took single-shot FA2, breaking the "FA2 serves all
    // attention" FP8-KV deterministic-skip promise for short prompts.
    // Gemma-4: hd=256 SWA layers (5/6 of layers) take FA2 f16-QK per-layer;
    // hd=512 global layers stay on cuBLAS (faster than the SMEM-capped fused
    // hd=512 kernel, Bq=16 forced by its 99 KB opt-in). The fused hd=512
    // kernel exists only as the O(n)-memory overflow fallback for long context.
    const bool s_matrix_fits = ex.attn_scores_buf_.get() != nullptr &&
                               seq_n <= static_cast<int>(ex.attn_scores_.shape[1]);
    // FMHA only above the S-matrix threshold (see the chunked path for why the
    // #493 prefer-FA2-everywhere override was reverted). hd=512 never prefers
    // the fused path (slower than cuBLAS); stays on cuBLAS until the S-matrix no longer fits.
    const bool prefer_fmha = (seq_n >= attention_section(ex.svc_.dispatch_policy()).fmha_prefill_threshold) &&
                             hd != 512;

    // FP16-QK FA2 is the primary hd=128 prefill kernel at EVERY length: O(n)
    // memory (no S-matrix), at or above cuBLAS throughput across the whole
    // range. Tried BEFORE the S-matrix gate so the fast path doesn't depend on
    // attn_scores_ being allocated large enough for n (a too-small buffer used
    // to drop n~512 chunks into the slow tiled dispatch). cuBLAS is the
    // below-threshold fallback for configs FA2 declines (hd not in {64,128,256}).
    // Sliding-window
    // prefill (#566) uses the same cuBLAS path (it grew a sliding_window
    // softmax mask); the historic hd=256+window failure was root-caused to
    // the deleted fp8-QK kernel's raw e4m3 conversion (#511); the
    // FP16 WMMA kernel serving hd=256 is PPL-identical to cuBLAS.
    const Fa2PrefillArgs fa2{.rcfg = &ex.svc_.dispatch_policy(), .q = &seq_q, .k = &seq_k, .v = &seq_v,
                             .o = &seq_ao, .n = seq_n, .kv_len = seq_n, .nh = nh, .nkv = nkv, .hd = hd,
                             .scale = scale,
                             .sliding_window = layer_sliding_window, .softcap = cfg.attn_logit_softcap,
                             .q_offset = 0, .stream = stream, .sinks = attn_sinks};
    if (const AttnPrefillOuter fp4 = try_fp4_prefill(prefill_tier_args(fa2));
        fp4 != AttnPrefillOuter::UNSET) {
        dispatch_record::set_attn_prefill_outer(fp4);
    } else if (try_fa2_fp16qk_prefill(fa2)) {
        // handled by FA2 f16 — no S-matrix needed (hd 128/256, incl. Gemma-4 SWA)
        dispatch_record::set_attn_prefill_outer(AttnPrefillOuter::FA2_FP16QK);
    } else if (try_hd512_row_invariant_prefill(prefill_tier_args(fa2))) {
        // Deterministic mode: cuBLAS picks its algorithm by n, so a row changed with its chunk (#2167).
        dispatch_record::set_attn_prefill_outer(AttnPrefillOuter::FMHA_CHAIN);
    } else if (s_matrix_fits && !prefer_fmha) {
        // Materialized cuBLAS: below-threshold reference for uniform models FA2
        // declines, and the hd=512 Gemma-4 global layers whenever the
        // S-matrix fits (faster than the SMEM-capped fused hd=512 kernel). hd=256 SWA layers took FA2
        // above.
        dispatch_record::set_attn_prefill_outer(AttnPrefillOuter::CUBLAS);
        attention_cublas_prefill(cublas_prefill_args(fa2, &ex.attn_scores_));
    } else if (hd == 512 && !prefer_fmha && ex.attn_scores_buf_.get() != nullptr &&
               attention_cublas_prefill_sliced(cublas_prefill_args(fa2, &ex.attn_scores_))) {
        dispatch_record::set_attn_prefill_outer(AttnPrefillOuter::CUBLAS_SLICED);
        // hd=512 S-matrix overflow: cuBLAS in workspace-sized q-row slices, faster
        // than the whole-prompt FMHA hd=512 fallback. False only when even a
        // 16-row slice overflows; FMHA below then serves.
    } else {
        // FMHA fallback: tiled O(n) memory chain, sink-capable since #992 (routes
        // sinks to FA2 or WMMA FMHA, throws instead of falling through to a sink-blind
        // kernel). Reached by uniform models above the FMHA threshold, and by
        // hd=512 layers only when the workspace is too degraded for 16-row cuBLAS slices.
        int64_t q4s[4] = {1, (int64_t)seq_n, (int64_t)nh, (int64_t)hd};
        int64_t kv4s[4] = {1, (int64_t)seq_n, (int64_t)nkv, (int64_t)hd};
        int64_t o4s[4] = {1, (int64_t)seq_n, (int64_t)nh, (int64_t)hd};
        Tensor q4 = seq_q.reshape(4, q4s);
        Tensor k4 = seq_k.reshape(4, kv4s);
        Tensor v4 = seq_v.reshape(4, kv4s);
        Tensor o4 = seq_ao.reshape(4, o4s);
        dispatch_record::set_attn_prefill_outer(AttnPrefillOuter::FMHA_CHAIN);
        attention_prefill_dispatch(q4, k4, v4, o4, scale, /*causal=*/true, layer_sliding_window,
                                   cfg.attn_logit_softcap, stream, ex.svc_.dispatch_policy(), /*q_offset=*/0,
                                   static_cast<const half*>(attn_sinks));
    }
    rerun_vision_bidir_rows(fa2, state, q_offset);

    // Persist K, V into cache for later decode steps
    ex.write_kv_cache(layer, state, stream, row_begin, seq_n, bt_flat, bt_swa_flat, seq_positions);
}

// Chunked prefill (prefill_offset>0): gathers past [0,prefill_offset) KV
// to contiguous, appends the current chunk, runs rectangular
// attention_cublas_prefill with q_offset. cudaMallocAsync per layer here
// is an acknowledged exception to "no cudaMalloc in hot loops": chunked
// prefill is excluded from CUDA-graph capture, so the alloc is amortised per chunk per layer, not per
// token.
void AttnLayerPass::prefill_chunked(int seq_n, int q_offset, int row_begin, Tensor& seq_q, Tensor& seq_k,
                                    Tensor& seq_v, Tensor& seq_ao, const int* seq_block_tables,
                                    const int* bt_flat, const int* bt_swa_flat, const int* seq_positions) {
    if (cfg.mla_latent_kv) {
        prefill_chunked_latent(seq_n, q_offset, row_begin, seq_q, seq_k, seq_v, seq_ao, seq_block_tables,
                               bt_flat, seq_positions);
        return;
    }
    KVCache* cache = state.kv_cache;
    check_chunk_kv_dtype();
    int kv_layer = get_kv_layer(ex.kv_layer_map_, layer);
    int kv_bs = cache->block_size();
    int ctx_len = q_offset + seq_n;
    const ChunkPlan plan = plan_chunk(seq_n, ctx_len);
    const bool cap_replay = plan.cap_replay;
    // Sparse prefill (attention.sparse_prefill_topk_tokens): this chunk attends to its own
    // rows plus the selected past pages, compacted ascending; past keys are post-RoPE, so
    // only the causal offset changes (att_off = selected past tokens).
    const auto [past_bt, att_off] = ex.sparse_prefill_pick_(static_cast<const half*>(seq_q.data), seq_n,
                                                            cache, kv_layer, seq_block_tables, q_offset, nh,
                                                            nkv, hd, cap_replay, layer_sliding_window,
                                                            attn_sinks, stream);
    // APA straight from the FP16 paged cache: no gather, no K/V scratch (FP16 cache only). Tile
    // cache only over the uncompacted past. Picture rows re-run over the gathered K/V below.
    if (state.n_image_spans == 0 &&
        try_apa_paged_prefill({.rcfg = &ex.svc_.dispatch_policy(), .cap_replay = cap_replay, .q = &seq_q,
                               .cache = cache, .kv_layer = kv_layer, .past_bt = past_bt, .kv_bs = kv_bs,
                               .kk = &seq_k, .vv = &seq_v, .att_off = att_off, .o = &seq_ao, .n = seq_n,
                               .nh = nh, .nkv = nkv, .hd = hd, .scale = scale,
                               .sliding_window = layer_sliding_window, .softcap = cfg.attn_logit_softcap,
                               .stream = stream, .sinks = attn_sinks,
                               .owner = att_off == q_offset ? state.prefill_req_id : -1})) {
        dispatch_record::set_attn_prefill_outer(AttnPrefillOuter::APA);
        ex.write_kv_cache(layer, state, stream, row_begin, seq_n, bt_flat, bt_swa_flat, seq_positions);
        return;
    }
    if (prefill_chunked_windowed(plan, seq_n, att_off, past_bt, kv_layer, seq_q, seq_k, seq_v, seq_ao)) {
        ex.write_kv_cache(layer, state, stream, row_begin, seq_n, bt_flat, bt_swa_flat, seq_positions);
        return;
    }
    const int att_ctx = att_off + seq_n;
    const int gather_cap = cap_replay ? state.ctx_capacity : att_off;
    const int* d_past = cap_replay ? state.d_past_len : nullptr;
    size_t full_bytes = (size_t)att_ctx * nkv * hd * sizeof(half);

    half* k_full = nullptr;
    half* v_full = nullptr;
    DeviceOwned<half> kv_own;  // I5: the per-call K/V fallback allocation, released on `stream`
    bool used_eager_scratch = false;
    chunk_kv_scratch(full_bytes, cap_replay, k_full, v_full, kv_own, used_eager_scratch);
    // The append below offsets k_full/v_full by att_off rows; a null buffer is UB (#2288).
    require_chunk_kv(k_full, v_full);

    // Gather past KV [0, att_off) directly into k_full[0..att_off], v_full[0..att_off].
    gather_past_kv_fp16(cache, kv_layer, k_full, v_full, past_bt, gather_cap, kv_bs, nkv, hd, ex.kv_scales_,
                        stream, d_past);

    // Append current chunk's K/V at offset att_off.
    if (cap_replay) {
        kv_chunk_append_fp16(k_full, static_cast<const half*>(seq_k.data), state.d_past_len, seq_n, nkv * hd,
                             stream);
        kv_chunk_append_fp16(v_full, static_cast<const half*>(seq_v.data), state.d_past_len, seq_n, nkv * hd,
                             stream);
    } else {
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(k_full + (size_t)att_off * nkv * hd, seq_k.data,
                                           (size_t)seq_n * nkv * hd * sizeof(half), cudaMemcpyDeviceToDevice,
                                           stream));
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(v_full + (size_t)att_off * nkv * hd, seq_v.data,
                                           (size_t)seq_n * nkv * hd * sizeof(half), cudaMemcpyDeviceToDevice,
                                           stream));
    }

    int64_t kv_full_shape[2] = {(int64_t)(cap_replay ? state.ctx_capacity : att_ctx), (int64_t)(nkv * hd)};
    Tensor k_full_t(k_full, QType::F16, 2, kv_full_shape, /*on_device=*/true);
    Tensor v_full_t(v_full, QType::F16, 2, kv_full_shape, /*on_device=*/true);

    // #493's "route ALL hd=128 prefill into FA2 regardless of threshold" was
    // REVERTED: both fp8-quantizing FMHA kernels carry per-layer e4m3 score
    // noise that compounds into prompt-blind/degenerate output at short
    // prompts. FP16 cuBLAS is the accuracy reference; FMHA stays gated behind
    // the S-matrix-capacity threshold. fp8-attention quality above the threshold: #511.

    // #548: prefer the FP16-QK FA2 kernel at EVERY att_ctx for chunked
    // attention, not only below the threshold - O(n) memory like the fp8
    // family but no e4m3 score noise (the e4m3 FMHA family drifted
    // teacher-forced NLL badly on long-context chunks, gated by
    // ChunkedPrefillTest.LongContext_Chunk_Invariance). Declines (hd!=128)
    // fall through to the tiled FP16 WMMA dispatch; fp8-QK stays opt-in only (#511). cuBLAS below the
    // threshold.
    // Replay: the captured KV capacity plus the live device length; else the host length.
    const Fa2PrefillArgs fa2{.rcfg = &ex.svc_.dispatch_policy(), .q = &seq_q, .k = &k_full_t, .v = &v_full_t,
                             .o = &seq_ao, .n = seq_n,
                             .kv_len = cap_replay ? state.ctx_capacity : att_ctx, .nh = nh,
                             .nkv = nkv, .hd = hd, .scale = scale, .sliding_window = layer_sliding_window,
                             .softcap = cfg.attn_logit_softcap, .q_offset = att_off, .stream = stream,
                             .d_kv_len = cap_replay ? state.context_lens : nullptr,
                             .sinks = attn_sinks};
    chunk_attention_kernel(fa2, plan, seq_q, seq_ao, k_full_t, v_full_t, seq_n, att_ctx, att_off);
    rerun_vision_bidir_rows(fa2, state, q_offset);

    if (!cap_replay && !used_eager_scratch) {
        kv_own.reset();  // stream-ordered, behind the attention above; v_full lives in the same allocation
    }

    // Persist current chunk's K/V (same as non-chunked path).
    ex.write_kv_cache(layer, state, stream, row_begin, seq_n, bt_flat, bt_swa_flat, seq_positions);
}

// The chunked kernel choice and its preconditions; aborts / throws where the engine's gates and
// this dispatch disagree (defense in depth).
AttnLayerPass::ChunkPlan AttnLayerPass::plan_chunk(int seq_n, int ctx_len) const {
    ChunkPlan p;
    // Of the chunked branches, ONLY cuBLAS consumes attn_scores_. FP16-QK FA2
    // (hd=128) and tiled FMHA are O(n), no S-matrix. Uniform per-layer shapes
    // (GDN/Mamba2 hybrids) are served by the O(n) family too; only truly
    // heterogeneous shapes (Gemma-4 dual hd 256/512) require cuBLAS; learned sinks (gpt-oss, hd=64) ride FA2.
    // hd=256 rides the stage-1 FA2 port (default on since #932): same fp16-qk
    // kernel family, Bq=64/TWOSLOT instance.
    // FA2 is chosen per-layer: heterogeneous Gemma-4 SWA layers (hd=256)
    // qualify even though the model isn't uniform, since the gather and
    // attention are per-layer. Previously gated on shapes_uniform, forcing all
    // Gemma-4 layers onto cuBLAS.
    p.chunk_fa2_serves = fa2_serves_head_dim(hd);
    // The tiled WMMA FMHA serves any fused head_dim (incl. hd=512), per-layer,
    // so Gemma-4 global layers qualify too. Learned sinks fold into FA2 (hd=64) and WMMA FMHA (#992).
    const bool fmha_hd_ok = fmha_serves_head_dim(hd);
    const bool chunk_fmha_ok = fmha_hd_ok;
    // attn_scores_ is [nh, s_cap, s_cap]; chunked cuBLAS stores [nh, n,
    // ctx_len] FP16 (or FP32 = 2x when use_fp32_s). Capacity constraint is
    // n*ctx_len <= s_cap^2, NOT ctx_len <= s_cap (the old guard wrongly
    // aborted once cumulative ctx_len crossed s_cap even when the matrix still
    // fit). FP32 overflow auto-falls back to FP16-S, so only the FP16 footprint needs guarding here.
    p.s_cap = ex.attn_scores_buf_.get() ? static_cast<int>(ex.attn_scores_.shape[1]) : 0;
    const int s_cap = p.s_cap;
    int64_t fp16_elems_needed = static_cast<int64_t>(seq_n) * ctx_len;
    int64_t fp16_elems_avail = static_cast<int64_t>(s_cap) * s_cap;
    p.smatrix_fits = s_cap > 0 && seq_n <= s_cap && fp16_elems_needed <= fp16_elems_avail;
    // Spec-verify chunks (small n, growing ctx_len) on hd!=128 land on cuBLAS
    // below the FMHA threshold, and cuBLAS re-runs per-new-shape algo
    // selection on every call (workspace memset + benchmark + blocking sync),
    // pure churn per verify. The tiled FMHA keeps no shape-keyed state, so it
    // is preferred for small chunks inside its correctness domain (#847).
    // hd 64/128 never reach this (FA2 serves them); heterogeneous shapes stay on cuBLAS.
    const bool small_growing_chunk = seq_n <= 32 && hd != 128;
    // hd=512 never prefers the fused path: the SMEM-capped WMMA FMHA is
    // several times slower than cuBLAS there. Stays on cuBLAS while the
    // S-matrix fits; the fused hd=512 kernel serves only the S-matrix-overflow (O(n)) fallback.
    p.prefer_fmha = chunk_fmha_ok && hd != 512 &&
                    ((attention_section(ex.svc_.dispatch_policy()).fmha_prefill_threshold > 0 &&
                      ctx_len >= attention_section(ex.svc_.dispatch_policy()).fmha_prefill_threshold) ||
                     small_growing_chunk);
    if (!p.chunk_fa2_serves && !chunk_fmha_ok && !p.smatrix_fits) {
        // Sinks/heterogeneous shapes can ONLY be served by cuBLAS — the
        // engine clamps chunk sizes (max_safe_prefill_chunk) and rejects
        // unservable prompts upfront, so this is defense-in-depth.
        IMP_LOG_ERROR(
            "chunked_prefill: attn_scores_ capacity %d×%d=%lld too small for "
            "n=%d × ctx_len=%d = %lld at L%d — engine should have prevented this",
            s_cap, s_cap, (long long)fp16_elems_avail, seq_n, ctx_len, (long long)fp16_elems_needed, layer);
        std::abort();
    }
    // Graph-captured verify replay mode (#847): kernels must not bake the
    // growing q_offset/ctx_len; grids and the persistent KV scratch are sized
    // for ctx_capacity, real lengths read from device (d_past_len for the
    // gather/append offset, context_lens[0] for the attention KV length).
    p.cap_replay = state.ctx_capacity > 0 && state.d_past_len != nullptr;
    if (p.cap_replay && (!p.chunk_fa2_serves || ctx_len > state.ctx_capacity || state.n_sequences != 1 ||
                         ex.chunk_capture_ctx_ < state.ctx_capacity || !ex.take_chunk_capture_scratch_())) {
        // Reaching here means the engine's chunk_capture_supported() gate and its
        // scratch pre-allocation disagree with this dispatch: a wiring bug.
        // Throwing fails the capture (or eager warmup) cleanly instead of dooming it silently.
        throw std::runtime_error("chunked_prefill: capture-replay preconditions violated");
    }
    return p;
}

void AttnLayerPass::chunk_kv_scratch(size_t full_bytes, bool cap_replay, half*& k_full, half*& v_full,
                                     DeviceOwned<half>& kv_own, bool& used_eager_scratch) {
    if (cap_replay) {
        k_full = ex.chunk_capture_k_.data();
        v_full = ex.chunk_capture_v_.data();
        return;
    }
    // Persistent gather scratch (grow-only, 64 MiB steps so a
    // growing ctx doesn't re-allocate every chunk). Falls back to
    // the per-call alloc when the grow fails.
    if (ex.chunk_eager_bytes_ < full_bytes) {
        constexpr size_t kGrowStep = 64u << 20;
        const size_t cap = ((full_bytes + kGrowStep - 1) / kGrowStep) * kGrowStep;
        ex.chunk_eager_k_.set_release_stream(stream);  // grow path: ordered on this stream
        ex.chunk_eager_v_.set_release_stream(stream);
        // I3-not-bakeable: q_offset > 0 without cap_replay is never captured: prefill graphs take
        // offset 0 only (engine_prefill.cpp), verify captures set cap_replay or chunk_decode_attn.
        ex.chunk_eager_k_.reset();
        ex.chunk_eager_v_.reset();
        ex.chunk_eager_bytes_ = 0;
        // Both or none: a failure leaves the two pointers null.
        half *k_raw = nullptr, *v_raw = nullptr;
        if (device_alloc_all_async(stream, dev_req(k_raw, cap), dev_req(v_raw, cap)) == cudaSuccess)
            ex.chunk_eager_bytes_ = cap;
        ex.chunk_eager_k_.adopt_async(k_raw, cap, stream);
        ex.chunk_eager_v_.adopt_async(v_raw, cap, stream);
    }
    if (ex.chunk_eager_bytes_ >= full_bytes) {
        k_full = ex.chunk_eager_k_.get();
        v_full = ex.chunk_eager_v_.get();
        used_eager_scratch = true;
    } else {
        // One allocation for K and V: a failure leaves nothing to free (#2288).
        half* kv = nullptr;
        const cudaError_t kv_err = device_alloc_all_async(stream, dev_req(kv, chunk_kv_bytes(full_bytes)));
        chunk_kv_split(kv_err, kv, full_bytes, &k_full, &v_full);
        kv_own.adopt_async(kv, chunk_kv_bytes(full_bytes), stream);  // null kv: stays empty
    }
}

// The chunks the HD=256 FA2 serves (no capture replay, no FP4 tier, no picture rerun): the past gathered
// window by window (fa2_kv_window.h), FP16 scratch window + chunk rows, O bit-identical to the full gather.
// false = not taken (or FA2 declined before running), the caller gathers the whole context.
bool AttnLayerPass::prefill_chunked_windowed(const ChunkPlan& plan, int seq_n, int att_off, const int* past_bt,
                                             int kv_layer, const Tensor& seq_q, const Tensor& seq_k,
                                             const Tensor& seq_v, Tensor& seq_ao) {
    if (plan.cap_replay || !plan.chunk_fa2_serves || (state.n_image_spans > 0 && layer_sliding_window > 0) ||
        fmha_sm120_fa2_state_bytes(seq_n, 1, nh, hd) == 0 ||
        fp4_prefill_may_serve(ex.svc_.dispatch_policy(), seq_n, att_off + seq_n, hd, layer_sliding_window,
                              cfg.attn_logit_softcap, attn_sinks))
        return false;
    KVCache* cache = state.kv_cache;
    const int kv_bs = cache->block_size();
    const int window = kv_window_rows(nkv, hd, kv_bs);
    const size_t plane = (size_t)kv_window_scratch_rows(att_off, seq_n, window) * nkv * hd * sizeof(half);
    half* k_s = nullptr;
    half* v_s = nullptr;
    DeviceOwned<half> kv_own;
    bool eager = false;
    chunk_kv_scratch(plane, false, k_s, v_s, kv_own, eager);
    require_chunk_kv(k_s, v_s);
    void* st = att_off >= window ? chunk_fa2_state(fmha_sm120_fa2_state_bytes(seq_n, 1, nh, hd)) : nullptr;
    const bool ok = fa2_prefill_kv_windowed(
        {.q = &seq_q, .o = &seq_ao, .k_chunk = static_cast<const half*>(seq_k.data),
         .v_chunk = static_cast<const half*>(seq_v.data), .n = seq_n, .att_off = att_off, .nh = nh, .nkv = nkv,
         .hd = hd, .scale = scale, .sliding_window = layer_sliding_window, .softcap = cfg.attn_logit_softcap,
         .sinks = static_cast<const half*>(attn_sinks), .window = window, .k_scratch = k_s, .v_scratch = v_s,
         .state = st, .stream = stream},
        [&](int row0, int rows, half* k, half* v) {
            gather_past_kv_fp16(cache, kv_layer, k, v, past_bt + (row0 / kv_bs), rows, kv_bs, nkv, hd,
                                ex.kv_scales_, stream, nullptr);
        });
    if (ok)
        dispatch_record::set_attn_prefill_outer(AttnPrefillOuter::FA2_FP16QK);
    static LogOnce logged_multi;  // evidence that a chunk crossed a window bound
    if (ok && st != nullptr && logged_multi.first())
        IMP_LOG_INFO("Chunked prefill: past K/V gathered in %d-row windows (%d windows at %d past rows, %zu MiB "
                     "FP16 scratch per plane)",
                     window, (att_off / window) + 1, att_off, plane >> 20);
    if (!eager)
        kv_own.reset();  // stream-ordered, behind the attention
    return ok;
}

// Grow-only window state (AttentionRunner::chunk_fa2_state_); null when the grow fails.
void* AttnLayerPass::chunk_fa2_state(size_t bytes) {
    if (bytes == 0)
        return nullptr;
    if (ex.chunk_fa2_state_bytes_ < bytes) {
        ex.chunk_fa2_state_.set_release_stream(stream);
        // I3-not-bakeable: windowed chunks decline under capture replay (prefill_chunked_windowed)
        ex.chunk_fa2_state_.reset();
        ex.chunk_fa2_state_bytes_ = 0;
        uint32_t* raw = nullptr;
        if (device_alloc_all_async(stream, dev_req(raw, bytes)) == cudaSuccess)
            ex.chunk_fa2_state_bytes_ = bytes;
        ex.chunk_fa2_state_.adopt_async(raw, bytes, stream);
    }
    return ex.chunk_fa2_state_.get();
}

void AttnLayerPass::chunk_attention_kernel(const Fa2PrefillArgs& fa2, const ChunkPlan& plan,
                                           const Tensor& seq_q, Tensor& seq_ao, const Tensor& k_full_t,
                                           const Tensor& v_full_t, int seq_n, int att_ctx, int att_off) {
    const bool smatrix_fits = plan.smatrix_fits;
    const bool prefer_fmha = plan.prefer_fmha;
    if (plan.cap_replay) {
        // Replay mode is FA2-only; a decline throws rather than record a stale-length fallback.
        fa2_prefill_for_replay(fa2);
        dispatch_record::set_attn_prefill_outer(AttnPrefillOuter::FA2_FP16QK);
    } else if (const AttnPrefillOuter fp4 = try_fp4_prefill(prefill_tier_args(fa2));
               fp4 != AttnPrefillOuter::UNSET) {
        dispatch_record::set_attn_prefill_outer(fp4);
    } else if (try_fa2_fp16qk_prefill(fa2)) {
        // chunked prefill: FP16-QK FA2 (no S-matrix, no e4m3 noise); declines exactly where
        // chunk_fa2_serves is false (fa2_serves_head_dim).
        dispatch_record::set_attn_prefill_outer(AttnPrefillOuter::FA2_FP16QK);
    } else if (try_hd512_row_invariant_prefill(prefill_tier_args(fa2))) {
        // Same kernel as the single-shot prefill: a row matches in every chunk (#2167).
        dispatch_record::set_attn_prefill_outer(AttnPrefillOuter::FMHA_CHAIN);
    } else if (smatrix_fits && !prefer_fmha) {
        // cuBLAS: below-threshold reference for uniform models, sinks FA2 declined, and
        // hd=512 Gemma-4 global layers whenever their S-matrix fits (faster than
        // the SMEM-capped fused hd=512 kernel). hd=256 SWA layers took FA2 above; only hd=512 layers
        // land here.
        dispatch_record::set_attn_prefill_outer(AttnPrefillOuter::CUBLAS);
        attention_cublas_prefill(cublas_prefill_args(fa2, &ex.attn_scores_));
    } else if (hd == 512 && !prefer_fmha && plan.s_cap > 0 &&
               attention_cublas_prefill_sliced(cublas_prefill_args(fa2, &ex.attn_scores_))) {
        dispatch_record::set_attn_prefill_outer(AttnPrefillOuter::CUBLAS_SLICED);
        // hd=512 S-matrix overflow (long ctx): cuBLAS in workspace-sized q-row
        // slices, faster than the whole-chunk FMHA hd=512 fallback (the FMHA's
        // Bq=16 tile re-reads K/V ~Sq/16 times, KV-bandwidth-amplified). Returns
        // false only when even a 16-row slice overflows the workspace; FMHA then serves.
    } else {
        // Tiled FMHA dispatch: no S-matrix, O(n) memory. Serves uniform-shape
        // chunks above the FMHA threshold, any chunk the S-matrix cannot hold, and
        // hd=512 only when the workspace is too degraded even for 16-row cuBLAS
        // slices. Learned sinks ride along (#992).
        int64_t q4s[4] = {1, (int64_t)seq_n, (int64_t)nh, (int64_t)hd};
        int64_t kv4s[4] = {1, (int64_t)att_ctx, (int64_t)nkv, (int64_t)hd};
        int64_t o4s[4] = {1, (int64_t)seq_n, (int64_t)nh, (int64_t)hd};
        Tensor q4 = seq_q.reshape(4, q4s);
        Tensor k4 = k_full_t.reshape(4, kv4s);
        Tensor v4 = v_full_t.reshape(4, kv4s);
        Tensor o4 = seq_ao.reshape(4, o4s);
        dispatch_record::set_attn_prefill_outer(AttnPrefillOuter::FMHA_CHAIN);
        attention_prefill_dispatch(q4, k4, v4, o4, scale, /*causal=*/true, layer_sliding_window,
                                   cfg.attn_logit_softcap, stream, ex.svc_.dispatch_policy(), att_off,
                                   static_cast<const half*>(attn_sinks));
    }
}

}  // namespace imp
