#include "runtime/spec/spec_draft_tree.h"

#include "memory/kv_cache.h"
#include "memory/kv_row_move.h"
#include "model/model.h"
#include "runtime/request.h"
#include "runtime/spec/spec_decoder.h"
#include "runtime/spec/spec_verify_state.h"

#include <stdexcept>

namespace imp {

bool draft_tree_request_ok(const Request& req) {
    const bool penalties = req.repetition_penalty != 1.0f || req.frequency_penalty != 0.0f ||
                           req.presence_penalty != 0.0f;
    return !penalties && !req.constraints && !req.logprobs && !req.forcing();
}

void block_draft(SpecVerifyDriver::Step& st, Request& req, SpecDecoder& spec, const EngineServices& svc,
                 bool in_batch) {
    if (!spec.dspark_on())
        return;
    const bool dense = svc.ssm_state == nullptr && !svc.model->profile().is_moe;
    st.ngram_turn = dense && req.spec_ngram_turn.serves(static_cast<int>(st.nd.tokens.size()));
    if (st.ngram_turn) {
        spec.dspark_sync(req);
        return;
    }
    if (dense && in_batch) {
        st.nd = {};
        return;
    }
    st.nd = {spec.dspark_draft(req), -1};
    if (st.nd.tokens.empty() || req.spec_ngram_turn.chain_enough() || spec.mtp().enabled() ||
        !tree_route_ok(svc) || !draft_tree_request_ok(req))
        return;
    st.tree = spec.dspark_tree();
    if (!st.tree.empty())
        st.nd.tokens = st.tree.tokens;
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

void commit_tree_path(KVCache& kv, const std::vector<int>& block_table, const std::vector<int>* swa_table,
                      const SpecVerifyDriver::Step& st, cudaStream_t stream) {
    const SpecVerifyDriver::Chunk& ch = st.ch;
    if (!ch.tree)
        return;
    KvRowMoves mv, swa;
    const auto add = [&](KvRowMoves& m, const std::vector<int>& table, int from, int to) {
        const auto row = [&](int slot) { return (table[slot / ch.kv_bs] * ch.kv_bs) + (slot % ch.kv_bs); };
        m.src[m.n] = row(from);
        m.dst[m.n++] = row(to);
    };
    for (int j = 1; j <= st.acc.matched; ++j) {
        if (st.path[j] == j)
            continue;
        add(mv, block_table, ch.p0 + st.path[j], ch.p0 + j);
        if (swa_table != nullptr)
            add(swa, *swa_table, ch.p0 + st.path[j], ch.p0 + j);
    }
    if (!kv_move_rows(kv, mv, swa_table != nullptr ? &swa : nullptr, stream))
        throw std::runtime_error("draft tree: KV rows of the accepted path not moved");
}

}  // namespace imp
