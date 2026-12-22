// AttnLayerPass Q/K/V post-processing and attention dispatch, split from attention_runner.cpp: V copy
// and norm, RoPE window and tables, output-gate split, QK-norm + RoPE, KV share, attend(); the decode
// and prefill phases are the two #include'd fragments at the end. The projections stay in
// attention_runner.cpp. Host C++, -ffp-contract=off (cmake/from_nvcc_sources.cmake).
#include "core/dispatch_policy_fwd.h"
#include "core/config/attention.h"
#include "memory/device_alloc_all.h"
#include "exec/attention/attention_runner.h"
#include <stdexcept>
#include "exec/executor_kernels.h"
#include "exec/executor_helpers.h"
#include "exec/executor_debug.h"
#include "compute/layernorm.h"
#include "compute/rope.h"
#include "compute/attention.h"
#include "compute/attention_cublas.h"
#include "compute/attention_fmha_sm120.h"
#include "compute/attention_paged.h"
#include "compute/dispatch_record.h"  // resolved-path recording (#1205)
#include "compute/kv_gather.h"
#include "compute/mla_kv_assemble.h"
#include "compute/mla_absorb.h"
#include "exec/sparse_attn_select.h"
#include "core/cuda_errors.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "memory/kv_cache.h"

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

void AttnLayerPass::finish_kv_inputs() {
    // Gemma 4: K=V sharing for global attention layers (wv==null): no V
    // projection exists, V is aliased from K. Copy K->V here so downstream
    // code (QK-norm, V-norm, KV-write, attention) sees a valid V tensor.
    if (prof.k_as_v_without_wv && !kv_shared && ly.wv.data == nullptr && kk.data != nullptr &&
        vv.data != nullptr) {
        size_t kv_bytes = static_cast<size_t>(n) * nkv * hd * dtype_size(kk.qtype);
        // Kernel copy: a memcpy node has no programmatic edge and cut the decode graph's PDL chain.
        device_copy_async(vv.data, kk.data, kv_bytes, stream);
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
        // Models with recurrent layers borrow the SSM z buffer (carved by configure_ssm_workspace before the
        // first of them); the others own the rows behind qv_full (Workspace::compute_shared_sizes charges
        // both).
        const size_t es_q = dtype_size(ex.svc_.compute_dtype);
        const size_t qfull = ((static_cast<size_t>(n) * q_out_dim * es_q) + 255) & ~size_t(255);
        void* gate_rows = ex.svc_.facts.has_ssm ? ex.svc_.ssm_z_buf.data
                                                : static_cast<char*>(qv_full.data) + qfull;
        if (gate_rows == nullptr)
            throw std::runtime_error(
                "attention output gate has no buffer: no recurrent layer ran before the first attention "
                "layer, so the SSM z buffer it borrows was never carved (exec_ssm_z_cols())");
        int64_t gate_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(q_actual_dim)};
        attn_gate_buf = Tensor(gate_rows, ex.svc_.compute_dtype, 2, gate_shape, true);

        // Per-head interleaved (Qwen 3.5 layout): Q[t,h*hd:(h+1)*hd] =
        // src[t,h*2*hd:h*2*hd+hd], Gate = src[t,h*2*hd+hd:(h+1)*2*hd]. One fused
        // kernel replaces an nh x 2 cudaMemcpy2DAsync loop.
        attn_gate_split_interleaved(q_target.data, qv.data, attn_gate_buf.data, n, nh, hd, q_out_dim,
                                    static_cast<int>(es_q), stream);
    }
}

// Fused K-RoPE-into-KV-write is declined for: YaRN (#547, gpt-oss) - the
// fused kernels know only theta+1/scale, no ramp/attn_factor, so decode-
// written K would go plain-RoPE and degenerate from token 2; LongRoPE with a
// cos/sin factor, for the same reason; MLA - fused
// kernel doesn't support asymmetric K/V head dims (hd=192, vhd=128);
// M-RoPE active - the fused kernels take one position array per axis-blind rotation, which would
// silently misrotate image tokens.
bool AttnLayerPass::can_fuse_rope_kv(bool layer_rope) const {
    const bool mrope_active = state.mrope.positions != nullptr || state.mrope.pos_delta != nullptr;
    return (!state.is_prefill && n == 1 && qv.qtype == QType::F16 && state.kv_cache &&
            state.kv_cache->qtype() == QType::F16 && layer_rope && cfg.yarn_ext_factor <= 0.0f &&
            !cfg.is_mla() && !mrope_active && cfg.yarn_attn_factor == 1.0f);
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
    if (state.spec_verify_chunk && state.attn_row_block_tables != nullptr && !state.ragged_prefill()) {
        // Verify rows: one batch-1 paged decode per row at its own context and the batch-1 step's split-K
        // plan (decode_attn_row_plan_ctx), so each row's bits are the decode step's.
        for (int i = 0; i < n; ++i) {
            InferenceState row = state;
            row.n_sequences = 1;
            row.n_tokens = 1;
            row.positions = state.positions + i;
            row.block_tables = state.attn_row_block_tables +
                               (static_cast<ptrdiff_t>(i) * state.attn_row_max_blocks);
            row.context_lens = state.attn_row_ctx_lens + i;
            row.max_blocks_per_seq = state.attn_row_max_blocks;
            row.max_context_len = state.attn_row_plan_ctx > 0
                                      ? state.attn_row_plan_ctx
                                      : decode_attn_row_plan_ctx(state.attn_row_plan,
                                                                 state.prefill_offset + 1 + i);
            row.chunk_decode_attn = true;
            decode_attend(row, 1, i, qv.slice(i, i + 1), kk.slice(i, i + 1), vv.slice(i, i + 1),
                          ao.slice(i, i + 1), row.block_tables);
        }
        return;
    }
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

}  // namespace imp

// Phase bodies kept in their historical files (one TU: see the file-size note in filesize_thresholds.toml).
#include "exec/attention/attention_runner_decode.cpp"  // NOLINT(bugprone-suspicious-include): AttnLayerPass decode phases
#include "exec/attention/attention_runner_prefill.cpp"  // NOLINT(bugprone-suspicious-include): AttnLayerPass prefill phases
