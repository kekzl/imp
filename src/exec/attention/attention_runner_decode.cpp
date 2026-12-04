// Decode attention dispatch of AttentionRunner::run_attention (AttnLayerPass, attention_runner_pass.h).
// NOT a standalone TU: textually #include'd at the end of attention_runner_attend.cpp (one TU, see
// filesize_thresholds.toml). Omitted from CMake; must not be compiled alone.
// clang-format off: designated-initializer argument lists stay packed (file-size gate)
#include <utility>

namespace imp {

// Decode attention for `sub_n` one-token rows. `sub_state`/`sub_block_tables` are the sub-batch's
// own (block tables, context lens, positions start at its first sequence).
void AttnLayerPass::decode_attend(const InferenceState& sub_state, int sub_n, int row_begin, Tensor sub_q,
                                  Tensor sub_k, Tensor sub_v, Tensor sub_ao, const int* sub_block_tables) {
    // MLA absorbed decode (opt-in attention.mla_absorb): runs the
    // mathematically-equivalent absorbed attention directly from the latent
    // cache (written just before this branch) - no full K/V materialization,
    // no paged cache read. Single-token decode (n==1) only; multi-token (spec) falls through to the
    // materialized paged path.
    if (mla_absorb_active && sub_n == 1) {
        decode_mla_absorbed(sub_state, sub_q, sub_ao);
        return;
    }

    // Decode: write new token's K/V to cache first
    if (rope_k_deferred) {
        decode_write_kv_rope(sub_state, sub_n, sub_k, sub_v, sub_block_tables);
    } else {
        ex.write_kv_cache(layer, sub_state, stream, row_begin, sub_n);
    }

    // Paged attention: Q shape depends on batch size
    int n_seq = sub_state.n_sequences;
    // For MLA: V head dim may be narrower than Q/K head dim.
    // vhd == hd for all non-MLA models (v_head_dim == 0 or == head_dim).
    const int vhd = (cfg.is_mla() && cfg.v_head_dim > 0 && cfg.v_head_dim != hd) ? cfg.v_head_dim : hd;
    // For decode, n_tokens == n_sequences (one token per seq)
    int64_t qd[4] = {n_seq, 1, nh, hd};
    // Output is [batch, 1, n_heads, vhd] — narrower for MLA
    int64_t od[4] = {n_seq, 1, nh, vhd};
    Tensor q4 = sub_q.reshape(4, qd);
    // attn_out_ is allocated for nh*hd; for MLA the live output is only
    // nh*vhd. reshape() enforces equal numel, so build the narrower view from
    // the pointer directly when vhd!=hd; otherwise reshape (identical layout).
    Tensor o4 = (vhd != hd) ? Tensor(sub_ao.data, sub_ao.qtype, 4, od, /*on_device=*/true)
                            : sub_ao.reshape(4, od);

    KVCache* cache = sub_state.kv_cache;
    const int kv_bs = cache->block_size();
    int total_blk = cache->total_blocks();
    QType cache_dtype = cache->qtype();
    int64_t cs[4] = {static_cast<int64_t>(total_blk), static_cast<int64_t>(kv_bs), static_cast<int64_t>(nkv),
                     static_cast<int64_t>(hd)};
    // Use mapped KV layer index for hybrid models (attention layers only)
    int kv_layer = get_kv_layer(ex.kv_layer_map_, layer);
    Tensor k_c(cache->k_ptr(kv_layer, 0), cache_dtype, 4, cs, true);
    Tensor v_c(cache->v_ptr(kv_layer, 0), cache_dtype, 4, cs, true);

    // L2 persistence hint: keep this layer's KV cache in L2 during attention.
    // RTX 5090 has 96 MB L2 — enough for ~3K tokens of KV at FP8.
    set_l2_persist_kv(stream, k_c.data, k_c.nbytes() + v_c.nbytes());

    const int* attn_bt = sub_block_tables;
    const int* attn_ctx_lens = sub_state.context_lens;
    int attn_max_blocks = sub_state.max_blocks_per_seq;
    decode_sparse_select(sub_state, sub_n, n_seq, q4, cache, kv_layer, kv_bs, sub_block_tables, attn_bt,
                         attn_ctx_lens, attn_max_blocks);
    // NVFP4 split-K sizes on the context the kernel walks (#2440): past the engage length a sparse row
    // holds the budget, below it the identity copy of the whole context.
    const bool sparse_selects = attn_bt != sub_block_tables &&
                                sub_state.max_context_len > ex.svc_.qscratch.sparse_engage_blocks * kv_bs;
    const int attn_max_ctx = sparse_selects ? std::min(sub_state.max_context_len,
                                                       ex.svc_.qscratch.sparse_budget_blocks * kv_bs)
                                            : sub_state.max_context_len;

    // Every KV dtype takes split-K from the engine scratch (null = none). INT4, INT8 and MXFP4-KV
    // walk the full block table; NVFP4, FP8 and FP16 the sparse selection (attn_*).
    const PagedDecodeTensorArgs full{.Q = &q4,
                                     .K_cache = &k_c,
                                     .V_cache = &v_c,
                                     .O = &o4,
                                     .block_tables = sub_block_tables,
                                     .context_lens = sub_state.context_lens,
                                     .block_size = kv_bs,
                                     .scale = scale,
                                     .max_context_len = sub_state.max_context_len,
                                     .sliding_window = layer_sliding_window,
                                     .softcap = cfg.attn_logit_softcap,
                                     .stream = stream,
                                     .max_blocks_per_seq = sub_state.max_blocks_per_seq,
                                     .n_sinks = layer_n_sinks,
                                     .attn_sinks = attn_sinks,
                                     .q8_epi = &q8_epi,
                                     .splitk = {.ptr = ex.svc_.qscratch.splitk.data(),
                                                .size = ex.svc_.qscratch.splitk_size}};
    PagedDecodeTensorArgs sel = full;
    sel.block_tables = attn_bt;
    sel.context_lens = attn_ctx_lens;
    sel.max_blocks_per_seq = attn_max_blocks;
    decode_paged_kernel(cache_dtype, full, sel, cache, kv_layer, attn_max_ctx, vhd, sub_k);
    if (attn_sinks && !paged_attention_applies_sinks(cache_dtype)) {
        static LogOnce warned_sinks_kv;
        if (warned_sinks_kv.first()) {
            IMP_LOG_WARN(
                "attention sinks: only the FP16 paged decode kernels apply sinks — "
                "kv_cache.dtype=%d ignores them; use fp16 KV for this model.",
                std::to_underlying(cache_dtype));
        }
    }

    // Clear L2 persistence hint (weights loaded next need L2 space)
    clear_l2_persist(stream);
}

void AttnLayerPass::decode_mla_absorbed(const InferenceState& sub_state, const Tensor& sub_q,
                                        const Tensor& sub_ao) {
    half* cache_layer = ex.mla_absorb_cache_.data() +
                        static_cast<size_t>(layer) * ex.mla_absorb_layer_stride_;
    // ao is [n, nh*hd]; the absorbed kernel writes nh*v_head_dim compact
    // (same layout the paged decode kernel produces), narrowed downstream.
    mla_absorbed_decode({.q = static_cast<const half*>(sub_q.data),
                         .kv_b = static_cast<const half*>(ly.kv_b_proj.data),
                         .cache = cache_layer,
                         .out = static_cast<half*>(sub_ao.data),
                         .scores = ex.mla_absorb_scores_.data(),
                         .context_lens = sub_state.context_lens,
                         .n_heads = nh,
                         .head_dim = hd,
                         .rope_dim = cfg.qk_rope_head_dim,
                         .nope_dim = cfg.qk_nope_head_dim,
                         .kv_lora_rank = cfg.kv_lora_rank,
                         .v_head_dim = cfg.v_head_dim,
                         .max_seq = ex.svc_.mla_absorb_max_seq,
                         .scale = scale,
                         .stream = stream});
}

// Fused: apply RoPE to K during KV cache write (saves 1 kernel launch)
void AttnLayerPass::decode_write_kv_rope(const InferenceState& sub_state, int sub_n, const Tensor& sub_k,
                                         const Tensor& sub_v, const int* sub_block_tables) {
    int kv_layer = get_kv_layer(ex.kv_layer_map_, layer);
    KVCache* cache = sub_state.kv_cache;
    const int kv_block_size_d = cache->block_size();
    int row_elems = nkv * hd;
    int block_stride = kv_block_size_d * row_elems;
    int threads = std::min(row_elems, 256);
    // Per-layer rope_dim (same as prefill rope path above): Gemma 4
    // uses full hd; longrope_freqs encodes the partial-rotary schedule.
    int effective_rope_dim;
    if (prof.rope_full_head_dim) {
        effective_rope_dim = hd;
    } else {
        effective_rope_dim = (cfg.rope_dim > 0) ? cfg.rope_dim : hd;
        effective_rope_dim = std::min(effective_rope_dim, hd);
    }
    const int pairs = effective_rope_dim / 2;
    const float inv_scaling = 1.0f / layer_rope_freq_scale;
    // The K/V views: rows [row_begin, row_begin + n) of the
    // shared workspaces (the whole batch, or a mixed step's riders).
    Tensor kv_view = sub_k;
    Tensor vv_view = sub_v;
    write_kv_cache_rope_fused({.grid = dim3(sub_n, 2),
                               .threads = threads,
                               .stream = stream,
                               .k_in = static_cast<const half*>(kv_view.data),
                               .v_in = static_cast<const half*>(vv_view.data),
                               .positions = sub_state.positions,
                               .block_tables = sub_block_tables,
                               .k_cache_base = static_cast<half*>(cache->k_ptr(kv_layer, 0)),
                               .v_cache_base = static_cast<half*>(cache->v_ptr(kv_layer, 0)),
                               .block_stride = block_stride,
                               .row_elems = row_elems,
                               .block_size = kv_block_size_d,
                               .n_tokens = sub_n,
                               .max_blocks_per_seq = sub_state.max_blocks_per_seq,
                               .n_sequences = sub_state.n_sequences,
                               .n_kv_heads = nkv,
                               .head_dim = hd,
                               .theta = layer_rope_theta,
                               .inv_scaling = inv_scaling,
                               .rope_pairs = pairs,
                               .neox = cfg.rope_neox,
                               .longrope_inv_freqs = longrope_freqs});
    // Sparse decode attention metadata is updated for ALL layers in one
    // batched launch at the end of the forward: selection force-includes the
    // recent blocks, so the one-step lag is harmless.
}

// Sparse decode attention (attention.sparse_topk_tokens): scores all
// context blocks against current queries, swaps in a compacted block
// table + context lens; contexts at/below budget pass through bit-
// identically. Covers plain decode AND spec verify chunks (already
// per-row "sequences"). SWA/streaming layers keep full attention; the init
// gate limits it to F16/FP8/NVFP4 caches, no absorbed MLA, uniform geometry.
void AttnLayerPass::decode_sparse_select(const InferenceState& sub_state, int sub_n, int n_seq,
                                         const Tensor& q4, KVCache* cache, int kv_layer, int kv_bs,
                                         const int* sub_block_tables, const int*& attn_bt,
                                         const int*& attn_ctx_lens, int& attn_max_blocks) {
    auto& qs = ex.svc_.qscratch;
    // max_context_len bounds every row (a captured graph holds its pow2 high-water mark): at or
    // below the engage length the selection is an identity copy, so skip both kernels (6.7 us
    // per layer at 32 streams, Qwen3-14B-NVFP4).
    if (qs.sparse_budget_blocks > 0 && cache->key_minmax_enabled() &&
        sub_state.max_context_len > qs.sparse_engage_blocks * kv_bs && layer_sliding_window <= 0 &&
        layer_n_sinks <= 0 && sub_n == n_seq && n_seq <= qs.sparse_max_rows && attn_max_blocks > 0 &&
        attn_max_blocks <= qs.sparse_max_ctx_blocks && nh / nkv <= 16) {
        // Proof-of-activity for A/B arms: the selection itself is decided
        // device-side, but max_context_len is a host value - once it
        // exceeds the budget, at least one sequence is actually sparse.
        static LogOnce logged_sparse_active;
        if (sub_state.max_context_len > qs.sparse_budget_blocks * kv_bs && logged_sparse_active.first()) {
            IMP_LOG_INFO("sparse decode attention ACTIVE: ctx %d > budget %d tokens",
                         sub_state.max_context_len, qs.sparse_budget_blocks * kv_bs);
        }
        sparse_select_blocks({.q = static_cast<const half*>(q4.data),
                              .minmax_base = cache->key_minmax_ptr(kv_layer, 0),
                              .block_tables = sub_block_tables, .context_lens = sub_state.context_lens,
                              .n_seq = n_seq, .n_heads = nh, .n_kv_heads = nkv, .head_dim = hd,
                              .block_size = kv_bs, .max_blocks_per_seq = sub_state.max_blocks_per_seq,
                              .budget_blocks = qs.sparse_budget_blocks,
                              .sink_blocks = qs.sparse_sink_blocks,
                              .recent_blocks = qs.sparse_recent_blocks,
                              .engage_blocks = qs.sparse_engage_blocks,
                              .table_blocks = qs.sparse_table_blocks,
                              .scores_scratch = qs.sparse_scores.data(),
                              .sparse_block_tables = qs.sparse_block_tables.data(),
                              .sparse_context_lens = qs.sparse_context_lens.data(),
                              .std_coef = cfg::kSparseScoreStdCoef, .stream = stream});
        attn_bt = qs.sparse_block_tables.data();
        attn_ctx_lens = qs.sparse_context_lens.data();
        attn_max_blocks = qs.sparse_table_blocks;
    }
}

// One paged decode kernel per KV dtype; `full` walks the whole block table, `sel` the sparse selection.
void AttnLayerPass::decode_paged_kernel(QType cache_dtype, const PagedDecodeTensorArgs& full,
                                        PagedDecodeTensorArgs sel, KVCache* cache, int kv_layer,
                                        int attn_max_ctx, int vhd, const Tensor& sub_k) {
    if (cache_dtype == QType::INT4) {
        dispatch_record::set_attn_decode(AttnDecodePath::INT4);
        // INT4 paged attention with per-head scales and INT4 unpack (Split-K enabled)
        PagedDecodeTensorArgs a = full;
        a.K_scales = cache->k_scale_ptr(kv_layer, 0);  // FP16
        a.V_scales = cache->v_scale_ptr(kv_layer, 0);
        paged_attention_decode_int4(a);
    } else if (cache_dtype == QType::NVFP4) {
        dispatch_record::set_attn_decode(AttnDecodePath::NVFP4);
        // NVFP4 paged attention: packed FP4 + UE4M3 per-group_of_16 scales (Split-K enabled)
        sel.K_scales = cache->k_scale_ptr(kv_layer, 0);
        sel.V_scales = cache->v_scale_ptr(kv_layer, 0);
        sel.max_context_len = attn_max_ctx;
        paged_attention_decode_nvfp4(sel);
    } else if (cache_dtype == QType::MXFP4_KV) {
        dispatch_record::set_attn_decode(AttnDecodePath::MXFP4_KV);
        // MXFP4-KV paged attention: same kernel as NVFP4 but with UE8M0 scale decode.
        PagedDecodeTensorArgs a = full;
        a.K_scales = cache->k_scale_ptr(kv_layer, 0);
        a.V_scales = cache->v_scale_ptr(kv_layer, 0);
        paged_attention_decode_mxfp4_kv(a);
    } else if (cache_dtype == QType::INT8) {
        dispatch_record::set_attn_decode(AttnDecodePath::INT8);
        // INT8 dp4a paged attention with per-head scales (Split-K enabled)
        PagedDecodeTensorArgs a = full;
        a.K_scales = cache->k_scale_ptr(kv_layer, 0);  // FP16
        a.V_scales = cache->v_scale_ptr(kv_layer, 0);
        paged_attention_decode_int8(a);
    } else if (cache_dtype == QType::FP8_E4M3) {
        dispatch_record::set_attn_decode(AttnDecodePath::FP8);
        // FP8 paged attention with on-the-fly dequant (Split-K enabled)
        // Separate K/V scales fold into (softmax scale, kv_scale): bit-equal when k == v.
        const Fp8KvDecodeScales ds = fp8_kv_decode_scales(scale,
                                                          kv_layer < static_cast<int>(ex.kv_scales_.size())
                                                              ? ex.kv_scales_[kv_layer]
                                                              : Fp8KvScalePair{});
        sel.scale = ds.softmax_scale;
        sel.kv_scale = ds.kv_scale;
        paged_attention_decode_fp8(sel);
    } else {
        dispatch_record::set_attn_decode(AttnDecodePath::FP16);
        // MLA: V slots are hd wide, zero past vhd (mla_assemble_kv v_dst_head_dim=hd): symmetric decode
        // (split-K, templated HD) into kk, dead after the KV write above, then compaction (#2374).
        sel.v_head_dim = vhd;
        paged_attention_decode_mla_padded(sel, static_cast<half*>(sub_k.data), sub_k.numel());
    }
}

}  // namespace imp
