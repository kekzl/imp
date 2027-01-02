#pragma once

// Draft tree of a block drafter: the likeliest nodes of its candidate lattice, verified in one chunk.
// Chunk row 0 is the anchor, row i + 1 is node i. Host only (tests/test_draft_tree.cpp).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <span>
#include <vector>

namespace imp {

// Rows of a tree chunk, the anchor included: one ancestor bit per row.
inline constexpr int kDraftTreeRows = 32;

// score[slot][p][c]: candidate c of draft position slot + 1 after candidate p of the position before it
// (slot 0: p = 0 is the anchor). ids[slot][c]: its token.
struct DraftLattice {
    const float* score = nullptr;
    const int32_t* ids = nullptr;
    int slots = 0;
    int k = 0;
    int vocab = 0;
};

struct DraftTree {
    std::vector<int32_t> tokens;
    std::vector<int> parent;     // chunk row of the parent, always below the node's own row
    std::vector<int> depth;      // 1 = follows the anchor
    std::vector<uint32_t> mask;  // chunk rows the node attends: ancestors, the anchor and itself
    [[nodiscard]] bool empty() const { return tokens.empty(); }
    [[nodiscard]] int size() const { return static_cast<int>(tokens.size()); }
};

// The first max_nodes of `tokens` as a tree with one branch.
inline DraftTree chain_draft_tree(std::span<const int32_t> tokens, int max_nodes) {
    DraftTree t;
    const int n = std::min({static_cast<int>(tokens.size()), max_nodes, kDraftTreeRows - 1});
    for (int i = 0; i < n; ++i) {
        t.tokens.push_back(tokens[static_cast<size_t>(i)]);
        t.parent.push_back(i);
        t.depth.push_back(i + 1);
        t.mask.push_back(static_cast<uint32_t>((uint64_t{1} << (i + 2)) - 1));
    }
    return t;
}

// Best first by the product of the per-position softmax probabilities; ties go to the older candidate.
// Sampled requests use the same tree: scores / 0.7 for temperature 0.7 lose 3 % tokens per verify.
inline DraftTree build_draft_tree(const DraftLattice& lat, int max_nodes) {
    struct Cand {
        double logp;
        int order, parent, slot, c;
        bool operator<(const Cand& o) const { return logp != o.logp ? logp < o.logp : order > o.order; }
    };
    DraftTree t;
    max_nodes = std::min(max_nodes, kDraftTreeRows - 1);
    std::priority_queue<Cand> heap;
    int order = 0;
    const auto expand = [&](double logp, int row, int slot, int prev) {
        if (slot >= lat.slots)
            return;
        const float* s = lat.score + (((static_cast<size_t>(slot) * lat.k) + prev) * lat.k);
        const int32_t* ids = lat.ids + (static_cast<size_t>(slot) * lat.k);
        const auto live = [&](int c) { return std::isfinite(s[c]) && ids[c] >= 0 && ids[c] < lat.vocab; };
        double top = -INFINITY, sum = 0.0;
        for (int c = 0; c < lat.k; ++c)
            if (live(c))
                top = std::max(top, static_cast<double>(s[c]));
        for (int c = 0; c < lat.k; ++c)
            if (live(c))
                sum += std::exp(s[c] - top);
        for (int c = 0; c < lat.k; ++c)
            if (live(c))
                heap.push({logp + s[c] - top - std::log(sum), order++, row, slot, c});
    };
    expand(0.0, 0, 0, 0);
    while (t.size() < max_nodes && !heap.empty()) {
        const Cand n = heap.top();
        heap.pop();
        const int row = t.size() + 1;
        t.tokens.push_back(lat.ids[(static_cast<size_t>(n.slot) * lat.k) + n.c]);
        t.parent.push_back(n.parent);
        t.depth.push_back(n.slot + 1);
        t.mask.push_back((n.parent == 0 ? 1u : t.mask[n.parent - 1]) | (1u << row));
        expand(n.logp, row, n.slot + 1, n.c);
    }
    return t;
}

// Leading drafts of the chain `tokens` whose joint selector probability reaches min_p. A token outside the
// lattice, or no lattice: all of them.
inline int draft_chain_keep(const DraftLattice& lat, std::span<const int32_t> tokens, double min_p) {
    const int n = static_cast<int>(tokens.size());
    if (!lat.score || min_p <= 0.0)
        return n;
    double logp = 0.0;
    int prev = 0;
    for (int slot = 0; slot < std::min(lat.slots, n); ++slot) {
        const float* s = lat.score + (((static_cast<size_t>(slot) * lat.k) + prev) * lat.k);
        const int32_t* ids = lat.ids + (static_cast<size_t>(slot) * lat.k);
        int hit = -1;
        double top = -INFINITY, sum = 0.0;
        for (int c = 0; c < lat.k; ++c)
            if (std::isfinite(s[c])) {
                top = std::max(top, static_cast<double>(s[c]));
                if (hit < 0 && ids[c] == tokens[slot])
                    hit = c;
            }
        if (hit < 0)
            return n;
        for (int c = 0; c < lat.k; ++c)
            if (std::isfinite(s[c]))
                sum += std::exp(s[c] - top);
        logp += s[hit] - top - std::log(sum);
        if (logp < std::log(min_p))
            return slot;
        prev = hit;
    }
    return n;
}

// Chunk rows of the verified path: 0, then the child each row's own token names. Ascending.
inline std::vector<int> draft_tree_path(const DraftTree& t, std::span<const int32_t> row_token) {
    std::vector<int> path{0};
    const int nodes = std::min(t.size(), static_cast<int>(row_token.size()) - 1);
    for (int i = path.back(); i < nodes; ++i)  // node i sits at row i + 1, below every child of it
        if (t.parent[i] == path.back() && t.tokens[i] == row_token[path.back()])
            path.push_back(i + 1);
    return path;
}

}  // namespace imp
