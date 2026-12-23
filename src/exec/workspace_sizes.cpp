#include "exec/workspace_sizes.h"

#include "core/config/attention.h"
#include "exec/sparse_attn_geometry.h"
#include "exec/dequant_cap.h"

#include "exec/forward_rows.h"
#include "memory/graph_slots.h"  // kGraphSlotSampleScratchBytes
#include "model/model.h"
#include "quant/nvfp4_gemm.h"
#include "compute/fp4_attn_geometry.h"

#include <algorithm>
#include <cstdio>

namespace imp {

namespace {

// Per-take alignment of the workspace arena (bytes): each take may waste up to this much.
constexpr size_t kTakeAlign = 256;

// Split-K workspace a small-M NVFP4 weight may need: the larger of v1 and v2 (K % 128; K % 128 == 64 runs
// only the workspace-free ws kernel).
size_t smallm_split_k_bytes(int64_t n, int64_t k) {
    if ((k % 128) != 0)
        return 0;
    const size_t v1 = gemm_nvfp4_smallm_workspace_bytes(static_cast<int>(n));
    if ((k % 256) != 0 || (n % 64) != 0)
        return v1;
    return std::max(v1, gemm_nvfp4_smallm_v2_workspace_bytes(static_cast<int>(n), static_cast<int>(k)));
}

// Logical (unpacked) K of a weight tensor. NVFP4 stores two e2m1 values per
// byte, so shape[...] is the PACKED byte count and the dequant target is twice
// as wide — the same distinction allocate_nvfp4_dequant_workspace makes.
struct Dims {
    int64_t n = 0;
    int64_t k = 0;
    bool valid() const { return n > 0 && k > 0; }
};

Dims weight_dims(const Tensor& t) {
    if (!t.data || t.ndim < 2)
        return {};
    const bool packed = (t.qtype == QType::NVFP4);
    if (t.ndim >= 3)  // [n_experts, N, K] — one expert is the dequant unit
        return {t.shape[1], t.shape[2] * (packed ? 2 : 1)};
    return {t.shape[0], t.shape[1] * (packed ? 2 : 1)};
}

// NVFP4 rows of a layer's q + k + v, the W4A16 sibling launch.
int64_t nvfp4_qkv_rows(const TransformerLayer& L) {
    int64_t rows = 0;
    for (const auto* w : {&L.wq, &L.wk, &L.wv})
        rows += w->data && w->ndim == 2 && w->qtype == QType::NVFP4 ? w->shape[0] : 0;
    return rows;
}

// The tensor set the MMVQ / NVFP4-dequant paths can see. Deliberately the same
// list compute_native_cache_demand() scans (runtime/vram_budget.cpp), so the
// two cannot drift apart on a model where one of them matters.
template <class F>
void for_each_weight(const Model& model, const F& f) {
    f(model.output_proj());
    const int n = model.n_layers();
    for (int i = 0; i < n; ++i) {
        const auto& L = model.layer(i);
        f(L.wq); f(L.wk); f(L.wv); f(L.wo);
        f(L.w_gate); f(L.w_up); f(L.w_down);
        f(L.w_gate_shared); f(L.w_up_shared); f(L.w_down_shared);
        f(L.ssm_in); f(L.ssm_out); f(L.gdn_gate);
        if (L.expert_gate_packed.data)
            f(L.expert_gate_packed);
        else if (!L.expert_w_gate.empty())
            f(L.expert_w_gate[0]);
        if (L.expert_up_packed.data)
            f(L.expert_up_packed);
        else if (!L.expert_w_up.empty())
            f(L.expert_w_up[0]);
        if (L.expert_down_packed.data)
            f(L.expert_down_packed);
        else if (!L.expert_w_down.empty())
            f(L.expert_w_down[0]);
    }
}

}  // namespace

std::string ExecT2Demand::describe() const {
    constexpr double kMiB = 1024.0 * 1024.0;
    char buf[512];
    std::snprintf(
        buf, sizeof(buf),
        "mmvq %.1f + nvfp4 %.1f + sample %.1f + pen %.1f + moe %.2f + fp8red %.2f + quant %.2f "
        "+ splitk %.2f + mla %.1f + dry %.2f + cublas %.1f + grpstage %.2f + imma %.1f + chunkcap %.1f "
        "+ smallm %.2f + par %.2f + ra2 %.1f + apa %.1f + apakv %.1f + sparse %.2f MiB",
        mmvq_scratch / kMiB, nvfp4_dequant / kMiB, sample_scratch / kMiB, penalty_counts / kMiB,
        moe_arrays / kMiB, fp8_reduction / kMiB, quant_scratch / kMiB, splitk_scratch / kMiB,
        mla_scratch / kMiB, dry_penalty / kMiB, cublas_workspace / kMiB, grouped_staging / kMiB,
        imma_scratch / kMiB, chunk_capture / kMiB, smallm_scratch / kMiB, parallel_block / kMiB,
        ra2_scratch / kMiB, apa_scratch / kMiB, apa_kv_states / kMiB, sparse_scratch / kMiB);
    return buf;
}

// ── adapter ──────────────────────────────────────────────────────────

ExecShape exec_shape_of(const Model& model) {
    const auto& cfg = model.config();
    const auto& prof = model.profile();
    ExecShape s;
    s.max_seq_len_cfg = cfg.max_seq_len;
    s.hybrid_rows_cap = exec_hybrid_rows_cap(cfg);
    s.fp8_act_max_dim = exec_fp8_act_max_dim(cfg);
    s.is_moe = prof.is_moe;
    s.n_experts = cfg.n_experts;
    s.expert_d_ff = cfg.expert_d_ff;
    s.d_ff = cfg.d_ff;
    s.d_model = cfg.d_model;
    s.vocab_size = cfg.vocab_size;
    s.n_heads = cfg.n_heads;
    s.head_dim = cfg.head_dim;
    s.ssm_inner_size = cfg.ssm_inner_size;
    s.attn_gate_cols = exec_attn_gate_cols(model);
    s.n_experts_active = cfg.n_experts_active;
    s.n_layers = cfg.n_layers;
    // Per-layer maxima for the chunk-capture scratch — see ExecShape.
    for (int x : cfg.n_kv_heads_per_layer)
        s.kv_heads_max = std::max(s.kv_heads_max, x);
    if (s.kv_heads_max <= 0)
        s.kv_heads_max = cfg.n_kv_heads;
    for (int x : cfg.head_dim_per_layer)
        s.head_dim_max = std::max(s.head_dim_max, x);
    if (s.head_dim_max <= 0)
        s.head_dim_max = cfg.head_dim > 0 ? cfg.head_dim
                                          : (cfg.n_heads > 0 ? cfg.d_model / cfg.n_heads : 0);
    s.kv_lora_rank = cfg.kv_lora_rank;
    s.q_lora_rank = cfg.q_lora_rank;
    s.qk_rope_head_dim = cfg.qk_rope_head_dim;
    s.qk_nope_head_dim = cfg.qk_nope_head_dim;
    s.v_head_dim = cfg.v_head_dim;
    s.parallel_block = cfg.parallel_block;
    s.mla_latent_kv = cfg.mla_latent_kv;
    // max_batch_size and use_fp8_prefill are filled by the caller: the model knows neither.
    for_each_weight(model, [&](const Tensor& t) {
        const Dims d = weight_dims(t);
        if (d.valid())
            s.weights.emplace_back(d.n, d.k);
    });
    const MmvqDims mmvq = exec_mmvq_dims(model);
    s.mmvq_max_k = mmvq.max_k;
    s.mmvq_max_expert_down_k = mmvq.expert_down_k;
    s.has_sub5bit_dense = exec_has_sub5bit_dense(model);
    for (int i = 0; i < model.n_layers(); ++i) {
        const auto& L = model.layer(i);
        s.qkv_rows = std::max(s.qkv_rows, nvfp4_qkv_rows(L));
        // IMMA prefill routes (gemm/gemm_router_dispatch.cpp): dense takes Q8_0 only, the MoE batch
        // path takes the GGUF expert stacks. Scanned here rather than reusing mmvq_max_k because
        // that merges dense and expert Ks into one number, and this term needs them apart.
        for (const auto* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.w_gate, &L.w_up, &L.w_down,
                              &L.w_gate_shared, &L.w_up_shared, &L.w_down_shared}) {
            if (w->data && w->ndim >= 2 && w->qtype == QType::Q8_0)
                s.imma_dense_max_k = std::max(s.imma_dense_max_k, static_cast<int>(w->shape[1]));
        }
        for (const auto* w : {&L.expert_up_packed, &L.expert_down_packed, &L.expert_gate_packed}) {
            if (w->data && w->ndim >= 3 &&
                (w->qtype == QType::Q8_0 || w->qtype == QType::Q4_K || w->qtype == QType::Q6_K ||
                 w->qtype == QType::Q5_K || w->qtype == QType::Q5_1))
                s.imma_expert_max_k = std::max(s.imma_expert_max_k, static_cast<int>(w->shape[2]));
        }
    }
    return s;
}

// ── pure core ────────────────────────────────────────────────────────

bool exec_hybrid_rows_cap(const ModelConfig& cfg) {
    return cfg.ssm_inner_size > 0 && cfg.n_experts > 0 && cfg.n_experts_active > 0;
}

int exec_max_tokens(const ExecShape& shape, int max_seq_len) {
    return workspace_rows(max_seq_len > 0 ? max_seq_len : shape.max_seq_len_cfg, shape.prefill_chunk,
                          shape.hybrid_rows_cap);
}

int exec_fp8_act_max_dim(const ModelConfig& cfg) {
    const int hd = cfg.head_dim > 0 ? cfg.head_dim : (cfg.n_heads > 0 ? cfg.d_model / cfg.n_heads : 0);
    int max_dim = std::max({cfg.d_model, cfg.d_ff, cfg.n_heads * hd});
    if (cfg.ssm_inner_size > 0)
        max_dim = std::max({max_dim, cfg.ssm_proj_dim(), cfg.ssm_inner_size,
                            cfg.ssm_conv_channels() + cfg.ssm_inner_size + (2 * cfg.ssm_dt_rank)});
    return max_dim;
}

MmvqDims exec_mmvq_dims(const Model& model) {
    MmvqDims dims;
    for (int i = 0; i < model.n_layers(); i++) {
        const auto& L = model.layer(i);
        for (const auto* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.w_gate, &L.w_up, &L.w_down, &L.w_gate_shared,
                              &L.w_up_shared, &L.w_down_shared, &L.ssm_in, &L.ssm_out, &L.gdn_gate})
            if (w->data && w->ndim >= 2)
                dims.max_k = std::max(dims.max_k, static_cast<int>(w->shape[1]));
        for (const auto* w : {&L.expert_up_packed, &L.expert_down_packed, &L.expert_gate_packed})
            if (w->data && w->ndim >= 3)
                dims.max_k = std::max(dims.max_k, static_cast<int>(w->shape[2]));
        if (L.expert_down_packed.data && L.expert_down_packed.ndim >= 3)
            dims.expert_down_k = std::max(dims.expert_down_k,
                                          static_cast<int>(L.expert_down_packed.shape[2]));
    }
    return dims;
}

bool exec_has_sub5bit_dense(const Model& model) {
    for (int i = 0; i < model.n_layers(); i++) {
        const auto& L = model.layer(i);
        for (const auto* w : {&L.w_gate, &L.w_up, &L.w_down, &L.w_gate_shared, &L.w_up_shared,
                              &L.w_down_shared, &L.wq, &L.wk, &L.wv, &L.wo})
            if (w->data && (w->qtype == QType::Q4_K || w->qtype == QType::Q5_K))
                return true;
    }
    return false;
}

size_t exec_splitk_bytes(int batch, int n_heads, int head_dim, int tokens, int kv_block_size) {
    const int splits = std::clamp((tokens + kv_block_size - 1) / kv_block_size, 1, 128);
    return static_cast<size_t>(batch) * n_heads * splits * (2 + head_dim) * sizeof(float);
}

MlaScratchCols exec_mla_scratch_cols(const MlaLatentShape& s, int q_lora_rank) {
    const size_t lora = static_cast<size_t>(s.kv_lora), rope = static_cast<size_t>(s.rope_dim);
    return {.kv_a = lora + rope,
            .latent = lora,
            .k_rope = rope,
            .kv_b = static_cast<size_t>(s.n_heads) * (s.nope_dim + s.v_dim),
            .q_a = static_cast<size_t>(std::max(q_lora_rank, 0))};
}

int exec_max_weight_k(const ExecShape& shape) {
    int64_t max_k = 0;
    for (const auto& [n, k] : shape.weights) {
        (void)n;
        max_k = std::max(max_k, k);
    }
    return static_cast<int>(max_k);
}

int exec_ssm_z_cols(const ExecShape& shape) { return std::max(shape.ssm_inner_size, shape.attn_gate_cols); }

size_t exec_gdn_beta_offset(int64_t rows, int n_heads, size_t es) {
    const size_t alpha = static_cast<size_t>(rows) * static_cast<size_t>(n_heads) * es;
    return (alpha + 255) & ~size_t(255);
}

size_t exec_gdn_dt_bytes(int64_t max_rows, int n_heads, size_t es) {
    return 2 * exec_gdn_beta_offset(max_rows, n_heads, es);
}

size_t exec_ssm_proj_bytes(int64_t rows, int ssm_proj_dim, size_t elem_bytes) {
    const size_t raw = static_cast<size_t>(rows) * static_cast<size_t>(ssm_proj_dim) * elem_bytes;
    return (raw + 255) & ~size_t(255);
}

size_t exec_ssm_conv_f32_offset(int64_t rows, int conv_channels, size_t es, bool kda) {
    if (kda || rows != 1)
        return 0;
    const size_t row = static_cast<size_t>(conv_channels) * es;
    return (row + 255) & ~size_t(255);
}

size_t exec_kda_split_qkv_offset(int64_t rows, int inner, size_t es, int which) {
    return static_cast<size_t>(which) * static_cast<size_t>(rows) * static_cast<size_t>(inner) * es;
}

size_t exec_kda_split_qkv_bytes(int64_t rows, int inner, size_t es) {
    return exec_kda_split_qkv_offset(rows, inner, es, 3);
}

size_t exec_kda_lora_bytes(int64_t rows, int rank, size_t es) {
    return static_cast<size_t>(rows) * static_cast<size_t>(rank) * es;
}

int exec_attn_gate_cols(const Model& model) {
    const auto& cfg = model.config();
    const int q_cols = cfg.n_heads * cfg.head_dim;
    if (q_cols <= 0)
        return 0;
    // The gate exists when a layer's q_proj is wider than Q alone; the gate half
    // it is split into is exactly q_cols wide (executor_attention.cu).
    for (int i = 0; i < cfg.n_layers; i++) {
        const auto& ly = model.layer(i);
        if (ly.wq.data && static_cast<int>(ly.wq.shape[0]) > q_cols)
            return q_cols;
    }
    return 0;
}

int exec_ssm_z_cols(const Model& model) {
    ExecShape s;
    s.ssm_inner_size = model.config().ssm_inner_size;
    s.attn_gate_cols = exec_attn_gate_cols(model);
    return exec_ssm_z_cols(s);
}

ImmaScratchShape exec_imma_scratch_shape(const ExecShape& shape, int max_seq_len) {
    const int t = exec_max_tokens(shape, max_seq_len);
    if (t <= 0)
        return {};
    // Pick the route with the larger row*K product. The activation triple's two
    // capacity guards (rows*K and rows*(K/32)) scale together, so the winner of
    // the product covers the other route as well.
    ImmaScratchShape best;
    size_t best_bytes = 0;
    auto consider = [&](int rows, int k) {
        if (rows <= 0 || k <= 0)
            return;
        const size_t bytes = static_cast<size_t>(rows) * static_cast<size_t>(k);
        if (bytes > best_bytes) {
            best_bytes = bytes;
            best = {rows, k};
        }
    };
    consider(t, shape.imma_dense_max_k);
    if (shape.imma_expert_max_k > 0)
        consider(t * std::max(1, shape.n_experts_active), shape.imma_expert_max_k);
    return best;
}

ImmaScratchShape exec_imma_scratch_shape(const Model& model, int max_seq_len, int prefill_chunk) {
    ExecShape shape = exec_shape_of(model);
    shape.prefill_chunk = prefill_chunk;
    return exec_imma_scratch_shape(shape, max_seq_len);
}

size_t exec_ra2_workspace_bytes(int sq, int skv, int nh, int nkv, int hd) {
    // ra2::carve: amax[3], ksum[hd], HeadScale{q,k,v}, Qr + Qq per packed row (sq * nh rows), KV blobs
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    const size_t bhk = static_cast<size_t>(nkv), rows = static_cast<size_t>(sq) * nh,
                 d = static_cast<size_t>(hd);
    using namespace fp4_attn_geom;
    const size_t ntkv = (static_cast<size_t>(skv) + kKvTileTokens - 1) / kKvTileTokens,
                 tile = (kRa2TileBytesPerD * d) + kRa2TileBytesExtra;
    return al(bhk * 3 * 4) + al(bhk * d * 4) + al(bhk * 12) + al(rows * 4) + al(rows * d) +
           al(bhk * ntkv * tile);
}

size_t exec_apa_workspace_bytes(int sq, int skv, int nh, int nkv, int hd) {
    // apa::carve (own KV, KV window): amax[3] + 1 ovf word, ksum[hd], HeadScale{q,k,v}, Qr + 2 x (Qq + Qs)
    // per packed row, KV blobs (sink + 2 x 96 tiles above 193 tiles, else every tile), pass-1 masks + ready +
    // tickets + segment counters, per padded row: FP32 partials, (m, l), carry + pass-2 state (nseg > 1)
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    const size_t bhk = static_cast<size_t>(nkv), rows = static_cast<size_t>(sq) * nh,
                 d = static_cast<size_t>(hd);
    using namespace fp4_attn_geom;
    const size_t ntkv = (static_cast<size_t>(skv) + kKvTileTokens - 1) / kKvTileTokens,
                 words = (ntkv + 31) / 32;
    const size_t nqb = ((rows / bhk) + kApaQBlockRows - 1) / kApaQBlockRows;
    const size_t rows_p = bhk * nqb * kApaQBlockRows;
    const size_t nchunk = (ntkv + kApaStatsTiles - 1) / kApaStatsTiles;
    const bool wnd = ntkv - 1 > kApaWinSlots * kApaWinTiles;
    const size_t nseg = wnd ? std::max<size_t>(2, (ntkv - 1 + kApaWinTiles - 1) / kApaWinTiles) : 1;
    const size_t cnt = nseg > 1 ? (2 * nseg * bhk) + (bhk * nqb) : 0;
    const size_t kv_tiles = wnd ? 1 + (kApaWinSlots * kApaWinTiles) : ntkv;
    const size_t seg_state = nseg > 1 ? al(rows_p * 16) + al(rows_p * d * 2) + al(rows_p * 32) : 0;
    return al(((bhk * 3) + 1) * 4) + al(bhk * d * 4) + al(bhk * 12) + al(rows * 4) + al(rows * d) +
           al(rows * d / 8) + al(bhk * kv_tiles * kApaTileBytesPerD * d) +
           al(((bhk * nqb * ((kApaWarpsHd128 * words) + 1)) + 2 + cnt) * 4) + al(rows_p * d * 4) +
           al(rows_p * 8) + seg_state + al(bhk * nchunk * d * 4);
}

// APA prefill workspace, taken once at this bound (attention_apa_set_workspace_bound); hd 128 only.
static size_t apa_scratch_demand(const ExecShape& shape, int t, int max_seq_len) {
    if (!shape.apa_prefill || shape.n_heads <= 0 || shape.kv_heads_max <= 0 || shape.head_dim_max != 128)
        return 0;
    const int skv = (max_seq_len > 0) ? max_seq_len : shape.max_seq_len_cfg;
    return exec_apa_workspace_bytes(t, skv, shape.n_heads, shape.kv_heads_max, 128) + kTakeAlign;
}

size_t exec_apa_kv_state_bytes(int nkv, int hd, int cap_tokens) {
    // apa::kv_state_carve: tiles [nkv][cap][72*hd], HeadScale{q,k,v}, K mean, 48-float fingerprint, redo flag
    auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
    const size_t bhk = static_cast<size_t>(nkv), d = static_cast<size_t>(hd);
    const size_t cap = (static_cast<size_t>(cap_tokens) + 63) / 64;
    return al(bhk * cap * 72 * d) + al(bhk * 12) + al(bhk * d * 4) + al(size_t(48) * 4) + al(4);
}

// APA tile caches: one 256-B-aligned KvState per layer at the context length (attention_apa_set_kv_states).
static void apa_kv_state_demand(const ExecShape& shape, int max_seq_len, ExecT2Demand& out) {
    if (!shape.apa_prefill || !shape.apa_tile_cache || shape.kv_heads_max <= 0 || shape.head_dim_max != 128 ||
        shape.n_layers <= 0)
        return;
    out.apa_kv_cap = (max_seq_len > 0) ? max_seq_len : shape.max_seq_len_cfg;
    const size_t stride = (exec_apa_kv_state_bytes(shape.kv_heads_max, 128, out.apa_kv_cap) + 255) &
                          ~size_t(255);
    out.apa_kv_states = (stride * static_cast<size_t>(shape.n_layers)) + kTakeAlign;
}

// RA2 prefill workspace, taken once at this bound (attention_ra2_set_workspace_bound): prefill
// chunks are <= max_tokens queries over <= max_seq_len keys, and the size grows in both.
static size_t ra2_scratch_demand(const ExecShape& shape, int t, int max_seq_len) {
    if (!shape.ra2_prefill || shape.n_heads <= 0 || shape.kv_heads_max <= 0 || shape.head_dim_max <= 0)
        return 0;
    const int skv = (max_seq_len > 0) ? max_seq_len : shape.max_seq_len_cfg;
    return exec_ra2_workspace_bytes(t, skv, shape.n_heads, shape.kv_heads_max, shape.head_dim_max) +
           kTakeAlign;
}

// Sparse attention scratch, the two takes in allocate_auxiliary_buffers: 3 + 4 slabs.
static size_t sparse_scratch_demand(const ExecShape& shape, int ctx, int logit_tokens) {
    const int kv_bs = shape.kv_block_size > 0 ? shape.kv_block_size : 16;
    size_t bytes = 0;
    if (shape.sparse_topk_tokens > 0) {
        const SparseGeometry g = sparse_geometry(shape.sparse_topk_tokens, cfg::kSparseSinkTokens,
                                                 cfg::kSparseRecentTokens, cfg::kSparseMinCtx, ctx, kv_bs);
        bytes += sparse_decode_scratch(g, logit_tokens).total() + (3 * kTakeAlign);
    }
    if (shape.sparse_prefill_topk_tokens > 0) {
        const SparseGeometry g = sparse_geometry(shape.sparse_prefill_topk_tokens, cfg::kSparseSinkTokens,
                                                 cfg::kSparsePrefillRecentTokens, 0, ctx, kv_bs);
        bytes += sparse_prefill_scratch(g).total() + (4 * kTakeAlign);
    }
    return bytes;
}

ExecT2Demand exec_t2_demand(const ExecShape& shape, int max_seq_len) {
    ExecT2Demand out;
    const int t = exec_max_tokens(shape, max_seq_len);
    const int max_k = exec_max_weight_k(shape);
    if (t <= 0 || max_k <= 0)
        return out;

    // gemm_scratch.cpp: per_call = ceil(K/32) * 36 for the one row MMVQ serves (m_is_one), need = 2x.
    out.mmvq_scratch = ((static_cast<size_t>(max_k) + 31) / 32) * 36 * 2;

    // executor_workspace_buffers.cpp: the largest dequant target at or below the
    // 512 MiB cap. Targets above the cap are served by the uncapturable path,
    // so they must NOT raise the reservation.
    size_t covered = 0;
    auto consider = [&](int64_t n, int64_t k) {
        if (n <= 0 || k <= 0)
            return;
        const size_t bytes = static_cast<size_t>(n) * static_cast<size_t>(k) * 2;
        if (bytes <= kNvfp4DequantCapBytes)
            covered = std::max(covered, bytes);
    };
    // The LM head never dequantizes (exec/dequant_cap.h), as in WorkspacePlanner.
    for (const auto& [n, k] : shape.weights)
        if (n != shape.vocab_size)
            consider(n, k);

    // Config-derived shapes: this runs BEFORE weight upload, and some checkpoints don't
    // carry their final layout yet. gpt-oss forced this: its experts arrive as a 4D
    // expert_gate_up_packed_blocks slot the upload consumes, so a tensor scan sees nothing
    // resembling the dequant target. The real target is one expert's FUSED gate_up
    // (2*expert_d_ff x d_model); deriving it from config instead of tensors makes the
    // reservation independent of when it runs (AUDIT B23).
    if (shape.n_experts > 0) {
        const int64_t eff = shape.expert_d_ff > 0 ? shape.expert_d_ff : shape.d_ff;
        consider(2 * eff, shape.d_model);  // fused gate_up
        consider(eff, shape.d_model);      // gate / up / down individually
        consider(shape.d_model, eff);
    }
    if (shape.d_ff > 0) {
        consider(2 * static_cast<int64_t>(shape.d_ff), shape.d_model);
        consider(shape.d_ff, shape.d_model);
        consider(shape.d_model, shape.d_ff);
    }

    out.nvfp4_dequant = covered;

    // Small-M NVFP4 scratch (gemm/gemm_router_smallm.cpp): the largest of the v1/v2 split-K
    // workspaces over the dense projections (the LM head never takes this route), plus the
    // packed 32-row activation for the widest K. Both kernel variants are charged: kSmallMImpl
    // picks v2 per shape, gemm.nvfp4_smallm_a4=false runs v1. The ws kernel (impl 3, the only one at
    // K % 128 == 64) needs the activation only; gemm/gemm_router_smallm.cpp takes >= 256 workspace bytes.
    {
        size_t ws = gemm_nvfp4_smallm_multi_workspace_bytes(static_cast<int>(shape.qkv_rows));
        int64_t k_max = 0;
        for (const auto& [n, k] : shape.weights) {
            if (n <= 0 || k <= 0 || (k % 64) != 0 || n == shape.vocab_size)
                continue;
            k_max = std::max(k_max, k);
            ws = std::max(ws, smallm_split_k_bytes(n, k));
        }
        if (k_max > 0)
            out.smallm_scratch = std::max<size_t>(ws, 256) + (32 * static_cast<size_t>(k_max / 2)) +
                                 (32 * static_cast<size_t>(k_max / 16)) + (2 * kTakeAlign);
    }

    // Sampling result scratch: two parities of max_logit_tokens slots, each
    // SAMPLE_SCRATCH_BYTES. max_logit_tokens is max(max_batch_size, 8), the BATCH not the
    // context (AUDIT B53).
    const int logit_tokens = std::max(shape.max_batch_size, 8);
    out.sample_scratch = 2ull * static_cast<size_t>(logit_tokens) * kGraphSlotSampleScratchBytes;
    // History-sized penalties: one 16-bit count per vocab entry per row
    // (sampling_preallocate_penalty_counts), 9.3 MiB at 32 rows x 151936.
    if (shape.vocab_size > 0)
        out.penalty_counts = static_cast<size_t>(logit_tokens) * ((shape.vocab_size + 1) / 2) * sizeof(uint32_t);

    // Batched-MoE pointer/scale arrays: work pointers 3*ne void*, fp8 scales ne float, M_per
    // ne int32, alpha_compact ne float, the active-expert counter, and the SFA offset prefix
    // sum (ne+1) int64. A few KiB total; charged so the arena is sized for them.
    if (shape.n_experts > 0) {
        const size_t ne = static_cast<size_t>(shape.n_experts);
        out.moe_arrays = (3 * ne * sizeof(void*))        // d_work_ptrs
                         + (ne * sizeof(float))          // d_fp8_scales
                         + (ne * sizeof(int32_t))        // d_M_per
                         + (ne * sizeof(float))          // d_alpha_compact
                         + sizeof(int32_t)               // d_na
                         + ((ne + 1) * sizeof(int64_t))  // d_sfa_offsets
                         + (2 * ne * sizeof(void*))      // d_B_ptrs_cache, d_SFB_ptrs_cache
                         + (ne * sizeof(float))          // d_alpha_full
                         + (ne * sizeof(void*))          // d_weight_ptrs
                         + (ne * sizeof(void*))          // grouped_sfa_ptrs
                         + (11 * kTakeAlign);            // per-take 256 B alignment
    }

    // dp4a input staging, all three tenants of one sizing family.
    {
        const MmvqDims dims{.max_k = shape.mmvq_max_k, .expert_down_k = shape.mmvq_max_expert_down_k};
        const int max_blocks = dims.max_blocks(shape.n_experts_active);
        if (max_blocks > 0) {
            size_t blocks = static_cast<size_t>(max_blocks) * exec_mmvq_rows(shape.max_batch_size);
            if (shape.has_sub5bit_dense && t > 1)
                blocks += static_cast<size_t>(std::min(t, kDp4aDenseMaxM)) * (dims.max_k / 32);
            out.quant_scratch = (blocks * (kExecBlockQ81Bytes + sizeof(float))) + (5 * kTakeAlign);
        }
    }

    // The batch is max_logit_tokens, not max_batch_size: it inherits the floor of 8.
    if (shape.n_heads > 0) {
        const int hd = shape.head_dim > 0 ? shape.head_dim : (shape.d_model / shape.n_heads);
        if (hd > 0)
            out.splitk_scratch = exec_splitk_bytes(std::max(shape.max_batch_size, 8), shape.n_heads, hd, t,
                                                   shape.kv_block_size > 0 ? shape.kv_block_size : 16) +
                                 kTakeAlign;
    }

    // DRY-penalty staging: one slot per token of advertised context, the bound
    // sampling_preallocate_dry() uses (and the reason its grow path could be deleted): n
    // counts distinct tokens from the penalty window and cannot exceed the history.
    {
        const int effective = (max_seq_len > 0) ? max_seq_len : shape.max_seq_len_cfg;
        const size_t slots = static_cast<size_t>(effective > 0 ? effective : 4096);
        out.dry_penalty = (slots * (sizeof(int32_t) + sizeof(float))) + (2 * kTakeAlign);
    }

    // cuBLASLt workspace + algo-bench scratch (compute/gemm.cu, gemm_init()): not a function
    // of shape at all. cuBLASLt is handed a workspace CEILING and picks algos that fit
    // inside it, so the number is a policy choice. Charged for every model since gemm_init()
    // is unconditional; the site steps down if the arena can't serve the full amount.
    out.cublas_workspace = kExecCublasWorkspaceBytes + kExecBenchScratchBytes + (2 * kTakeAlign);

    // IMMA prefill activation scratch (mmq_q8_imma.cu) plus its split-K
    // partials. The act triple is M*K int8 + M*(K/32) half + M*(K/32) float =
    // M*K*1.1875, taken at the (rows, K) exec_imma_scratch_shape() picks.
    if (const ImmaScratchShape imma = exec_imma_scratch_shape(shape, max_seq_len); imma.valid()) {
        const size_t rows = static_cast<size_t>(imma.rows);
        const size_t k = static_cast<size_t>(imma.k);
        out.imma_scratch = (rows * k) + (rows * (k / 32) * 6) + kExecImmaSplitkBytes + (4 * kTakeAlign);
    }

    // Chunk-capture K/V pair (ensure_chunk_capture_scratch): two buffers of ctx * kv_heads *
    // head_dim halves each. Was the one exec/ buffer left out of the T2 migration because it
    // grows and "a bump arena strands it"; true of intermediate takes, not of taking the
    // bound once, so it's charged here at that size (A7 step 4b.2, AUDIT B13).
    // MLA never captures a chunk (WorkspacePlanner::chunk_capture_supported).
    if (shape.capture_ctx_cap > 0 && shape.kv_heads_max > 0 && shape.head_dim_max > 0 &&
        shape.kv_lora_rank <= 0) {
        const size_t ctx = static_cast<size_t>(shape.capture_ctx_cap);
        out.chunk_capture = (2 * ctx * static_cast<size_t>(shape.kv_heads_max) *
                             static_cast<size_t>(shape.head_dim_max) * sizeof(uint16_t)) +
                            (2 * kTakeAlign);
    }

    // Grouped NVFP4 host-args staging, MoE models only (same gate engine.cpp puts on the prewarm).
    if (shape.is_moe)
        out.grouped_staging = kExecGroupedStagingBytes + kTakeAlign;

    out.ra2_scratch = ra2_scratch_demand(shape, t, max_seq_len);
    out.apa_scratch = apa_scratch_demand(shape, t, max_seq_len);
    apa_kv_state_demand(shape, max_seq_len, out);

    // MLA QKV scratch. kv_lora_rank > 0 IS is_mla(). Sized for max_tokens and, unlike every
    // other tenant here, has NO degradation contract: executor_attention_qkv.cu dereferences
    // all four unconditionally, so a short arena fails the load instead of handing out null.
    if (shape.kv_lora_rank > 0) {
        const MlaLatentShape mla{.n_heads = shape.n_heads,
                                 .rope_dim = shape.qk_rope_head_dim,
                                 .nope_dim = shape.qk_nope_head_dim,
                                 .v_dim = shape.v_head_dim,
                                 .kv_lora = shape.kv_lora_rank};
        const MlaScratchCols cols = exec_mla_scratch_cols(mla, shape.q_lora_rank);
        out.mla_scratch = (static_cast<size_t>(t) * 2 * cols.total()) + ((cols.q_a > 0 ? 5 : 4) * kTakeAlign);

        if (shape.mla_latent_kv)
            out.mla_scratch += mla_latent_scratch_bytes(std::max(shape.max_batch_size, 8), mla) + kTakeAlign;
    }

    // Parallel-block residual pair (take_parallel_block_buffers_): two takes, no degradation.
    out.parallel_block = static_cast<size_t>(shape.parallel_block) * 2 *
                         ((static_cast<size_t>(t) * static_cast<size_t>(shape.d_model) * 2) + kTakeAlign);

    // FP8 activation reduction scratch: kElemsPerThread=4, kBlockSize=256, plus the act-scale and absmax
    // scalars.
    if (shape.use_fp8_prefill && shape.fp8_act_max_dim > 0) {
        const size_t act = static_cast<size_t>(t) * static_cast<size_t>(shape.fp8_act_max_dim);
        const size_t grid = (((act + 3) / 4) + 255) / 256;
        // + one per-token dynamic act scale per row (qscratch_.d_act_row_scales).
        out.fp8_reduction = (grid * sizeof(float)) + (2 * sizeof(float)) +
                            (static_cast<size_t>(t) * sizeof(float)) + (4 * kTakeAlign);
    }

    out.sparse_scratch = sparse_scratch_demand(shape, max_seq_len > 0 ? max_seq_len : t, logit_tokens);

    return out;
}

// ── Model overloads ──────────────────────────────────────────────────

ExecT2Demand exec_t2_demand(const Model& model, const ExecPlanInputs& in) {
    ExecShape shape = exec_shape_of(model);
    shape.prefill_chunk = in.prefill_chunk;
    shape.max_batch_size = in.max_batch_size;
    shape.use_fp8_prefill = in.use_fp8_prefill;
    shape.capture_ctx_cap = in.capture_ctx_cap;
    shape.kv_block_size = in.kv_block_size;
    shape.ra2_prefill = in.ra2_prefill;
    shape.apa_prefill = in.apa_prefill;
    shape.apa_tile_cache = in.apa_tile_cache;
    shape.sparse_topk_tokens = in.sparse_topk_tokens;
    shape.sparse_prefill_topk_tokens = in.sparse_prefill_topk_tokens;
    return exec_t2_demand(shape, in.max_seq_len);
}

bool fp8_act_scratch_needed(const Model& model, bool use_fp8_prefill) {
    if (use_fp8_prefill)
        return true;
    for (int i = 0; i < model.n_layers(); ++i) {
        const auto& L = model.layer(i);
        for (const Tensor* t : {&L.wq, &L.wk, &L.wv, &L.wo, &L.w_gate, &L.w_up, &L.w_down, &L.ssm_in,
                                &L.ssm_out, &L.w_gate_shared, &L.w_up_shared, &L.w_down_shared})
            if (t->data && t->qtype == QType::FP8_E4M3)
                return true;
    }
    return false;
}

}  // namespace imp
