#include "runtime/spec/spec_draft_tree.h"

#include "memory/kv_cache.h"
#include "memory/kv_row_move.h"
#include "runtime/request.h"
#include "runtime/spec/spec_decoder.h"

#include <stdexcept>

namespace imp {

bool draft_tree_request_ok(const Request& req) {
    const bool penalties = req.repetition_penalty != 1.0f || req.frequency_penalty != 0.0f ||
                           req.presence_penalty != 0.0f;
    return !penalties && !req.constraints && !req.logprobs && !req.forcing();
}

void stage_tree(int32_t* h_stage, int cap, const SpecVerifyDriver::Chunk& ch, const DraftTree& tree) {
    if (!ch.tree)
        return;
    int32_t* h_positions = h_stage + cap;
    int32_t* h_tree = h_stage + spec_stage_ints(cap, /*tree=*/false);
    int32_t* h_slots = h_tree + 1 + cap;
    h_tree[0] = ch.p0;
    for (int r = 0; r < ch.chunk_pad; ++r) {
        const bool node = r > 0 && r <= ch.K;
        if (node)
            h_positions[r] = ch.p0 + tree.depth[r - 1];
        h_tree[1 + r] = static_cast<int32_t>(node ? tree.mask[r - 1] : 1u << r);
        h_slots[r] = ch.p0 + r;
    }
}

void linearize_tree(SpecVerifyDriver::Step& st, int32_t* h_argmax) {
    SpecVerifyDriver::Chunk& ch = st.ch;
    if (!ch.tree)
        return;
    st.path = draft_tree_path(st.tree, {h_argmax, static_cast<size_t>(ch.chunk_len)});
    ch.K = static_cast<int>(st.path.size()) - 1;
    ch.chunk_len = ch.K + 1;
    st.nd.tokens.resize(ch.K);
    for (int j = 1; j <= ch.K; ++j) {
        h_argmax[j] = h_argmax[st.path[j]];
        st.nd.tokens[j - 1] = st.tree.tokens[st.path[j] - 1];
    }
}

void commit_tree_path(KVCache& kv, const std::vector<int>& block_table, const SpecVerifyDriver::Step& st,
                      cudaStream_t stream) {
    const SpecVerifyDriver::Chunk& ch = st.ch;
    if (!ch.tree)
        return;
    int src[kKvMoveMaxRows], dst[kKvMoveMaxRows];
    int n = 0;
    const auto row = [&](int slot) { return (block_table[slot / ch.kv_bs] * ch.kv_bs) + (slot % ch.kv_bs); };
    for (int j = 1; j <= st.acc.matched; ++j) {
        if (st.path[j] == j)
            continue;
        src[n] = row(ch.p0 + st.path[j]);
        dst[n++] = row(ch.p0 + j);
    }
    if (!kv_move_rows(kv, src, dst, n, stream))
        throw std::runtime_error("draft tree: KV rows of the accepted path not moved");
}

}  // namespace imp
