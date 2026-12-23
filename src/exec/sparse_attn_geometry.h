#pragma once

// Sparse decode attention token->block geometry, as a pure function: lives outside the
// .cu because the arithmetic was the defect (#1819) - every conversion used the
// compile-time kKVBlockSize (16) while n_kv_heads<=4 models run a 32-token block, so
// budgets silently doubled. Host-only, dependency-free, testable at both block sizes.

#include <algorithm>
#include <cstddef>

namespace imp {

struct SparseGeometry {
    int budget_blocks = 0;
    int sink_blocks = 0;
    int recent_blocks = 0;
    int engage_blocks = 0;
    int max_ctx_blocks = 0;
    bool budget_raised = false;  // budget was below sink+recent and got lifted
};

// max_ctx_tokens: the engine's effective max_seq_len. The +16 slack mirrors the
// spec verify row tables (spec/spec_verify_capture.cpp table_cap "+ 16"); the
// dispatch gate compares the incoming table stride against this capacity.
inline SparseGeometry sparse_geometry(int topk_tokens, int sink_tokens, int recent_tokens, int min_ctx,
                                      int max_ctx_tokens, int block_size) {
    const int bs = block_size > 0 ? block_size : 1;
    const auto up = [bs](int tokens) { return (std::max(tokens, 0) + bs - 1) / bs; };

    SparseGeometry g;
    g.max_ctx_blocks = up(max_ctx_tokens) + 16;
    g.sink_blocks = up(sink_tokens);
    // The recent window always covers at least the partial tail block.
    g.recent_blocks = std::max(1, up(recent_tokens));
    g.budget_blocks = up(topk_tokens);
    if (g.budget_blocks <= g.sink_blocks + g.recent_blocks) {
        g.budget_blocks = g.sink_blocks + g.recent_blocks + 1;
        g.budget_raised = true;
    }
    // Identity below kSparseMinCtx (the selection's win only outgrows its
    // overhead past ~12k measured); the table rows must hold an identity copy
    // up to that length.
    g.engage_blocks = std::min(g.max_ctx_blocks, std::max(g.budget_blocks, up(min_ctx)));
    return g;
}

// Bytes of the sparse decode scratch: taken from the T2 arena (take_sparse_decode_scratch), charged by
// exec_t2_demand. Rows cover batched decode and the 33-row verify chunk (spec/spec_verify_capture.cpp).
struct SparseDecodeScratch {
    int rows = 0;
    size_t scores = 0, tables = 0, ctx = 0;
    [[nodiscard]] size_t total() const { return scores + tables + ctx; }
};
inline SparseDecodeScratch sparse_decode_scratch(const SparseGeometry& g, int max_logit_tokens) {
    SparseDecodeScratch s;
    s.rows = std::max(max_logit_tokens, 33);
    const size_t rows = static_cast<size_t>(s.rows);
    s.scores = rows * static_cast<size_t>(g.max_ctx_blocks) * sizeof(float);
    s.tables = rows * static_cast<size_t>(g.engage_blocks) * sizeof(int);
    s.ctx = rows * sizeof(int);
    return s;
}

// The sparse prefill scratch (AttentionRunner::allocate_sparse_prefill_scratch_), charged the same way.
inline constexpr int kSparsePrefillMaxRows = 64;  // kMaxPrefillRows in sparse_attn_select.cu
struct SparsePrefillScratch {
    size_t scores = 0, agg = 0, table = 0, ctx = 0;
    [[nodiscard]] size_t total() const { return scores + agg + table + ctx; }
};
inline SparsePrefillScratch sparse_prefill_scratch(const SparseGeometry& g) {
    const size_t cap = static_cast<size_t>(g.max_ctx_blocks);
    return {.scores = kSparsePrefillMaxRows * cap * sizeof(float),
            .agg = cap * sizeof(float),
            .table = cap * sizeof(int),
            .ctx = 2 * sizeof(int)};  // [past len in, selected len out]
}

}  // namespace imp
