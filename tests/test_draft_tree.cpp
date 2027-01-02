// Draft tree of the block drafter (runtime/draft_tree.h): node order, ancestor masks, the verified path.
#include "runtime/draft_tree.h"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <limits>
#include <random>

namespace {

// 2 slots, 2 candidates. Position 1: A 0.6, B 0.4. After A: C 0.5, D 0.5. After B: C 0.9, D 0.1.
struct Small {
    std::vector<float> score{std::log(0.6f), std::log(0.4f), 0.f,           0.f, std::log(0.5f),
                             std::log(0.5f), std::log(0.9f), std::log(0.1f)};
    std::vector<int32_t> ids{10, 11, 20, 21};
    imp::DraftLattice lat() const {
        return {.score = score.data(), .ids = ids.data(), .slots = 2, .k = 2, .vocab = 100};
    }
};

}  // namespace

TEST(DraftTree, BestFirstByPathProbability) {
    const Small s;
    const imp::DraftTree t = imp::build_draft_tree(s.lat(), 5);
    // 0.6 A, 0.4 B, 0.36 B-C, 0.30 A-C, 0.30 A-D (tie: the older one first)
    EXPECT_EQ(t.tokens, (std::vector<int32_t>{10, 11, 20, 20, 21}));
    EXPECT_EQ(t.parent, (std::vector<int>{0, 0, 2, 1, 1}));
    EXPECT_EQ(t.depth, (std::vector<int>{1, 1, 2, 2, 2}));
    EXPECT_EQ(t.mask, (std::vector<uint32_t>{0b11, 0b101, 0b1101, 0b10011, 0b100011}));
}

TEST(DraftTree, PathFollowsEachRowsOwnToken) {
    const Small s;
    const imp::DraftTree t = imp::build_draft_tree(s.lat(), 5);
    // Row 0 says B (row 2), row 2 says C (row 3); row 3 has no child.
    EXPECT_EQ(imp::draft_tree_path(t, std::vector<int32_t>{11, 0, 20, 7, 0, 0}), (std::vector<int>{0, 2, 3}));
    // C under A is another row than C under B.
    EXPECT_EQ(imp::draft_tree_path(t, std::vector<int32_t>{10, 20, 20, 7, 0, 0}),
              (std::vector<int>{0, 1, 4}));
    EXPECT_EQ(imp::draft_tree_path(t, std::vector<int32_t>{99, 20, 20, 7, 0, 0}), (std::vector<int>{0}));
    // A chunk cut to 2 nodes never reaches row 3.
    EXPECT_EQ(imp::draft_tree_path(t, std::vector<int32_t>{11, 0, 20}), (std::vector<int>{0, 2}));
}

TEST(DraftTree, SkipsUnsetCandidates) {
    Small s;
    s.score[0] = -std::numeric_limits<float>::infinity();
    s.ids[3] = 0x7fffffff;
    const imp::DraftTree t = imp::build_draft_tree(s.lat(), 31);
    EXPECT_EQ(t.tokens, (std::vector<int32_t>{11, 20}));
}

// Chain A-C: 0.6, 0.30. Chain B-C: 0.4, 0.36.
TEST(DraftChainKeep, StopsBelowTheJointProbability) {
    const Small s;
    const std::vector<int32_t> ac{10, 20}, bc{11, 20};
    EXPECT_EQ(imp::draft_chain_keep(s.lat(), ac, 0.25), 2);
    EXPECT_EQ(imp::draft_chain_keep(s.lat(), ac, 0.35), 1);
    // The second draft is scored after B, not after A.
    EXPECT_EQ(imp::draft_chain_keep(s.lat(), bc, 0.35), 2);
    EXPECT_EQ(imp::draft_chain_keep(s.lat(), bc, 0.38), 1);
    EXPECT_EQ(imp::draft_chain_keep(s.lat(), ac, 0.7), 0);
}

TEST(DraftChainKeep, KeepsAllWithoutAVerdict) {
    const Small s;
    const std::vector<int32_t> ac{10, 20}, foreign{99, 20};
    EXPECT_EQ(imp::draft_chain_keep(s.lat(), ac, 0.0), 2);
    EXPECT_EQ(imp::draft_chain_keep({}, ac, 0.9), 2);
    EXPECT_EQ(imp::draft_chain_keep(s.lat(), foreign, 0.9), 2);
}

// A full lattice fills the chunk: 31 nodes, parents before children, one mask bit per depth.
TEST(DraftTree, FullLatticeInvariants) {
    constexpr int kSlots = 15, kK = 16;
    std::mt19937 rng(3);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    std::vector<float> score(static_cast<size_t>(kSlots) * kK * kK);
    std::vector<int32_t> ids(static_cast<size_t>(kSlots) * kK);
    for (auto& v : score)
        v = dist(rng);
    for (size_t i = 0; i < ids.size(); ++i)
        ids[i] = static_cast<int32_t>(i);
    const imp::DraftTree t = imp::build_draft_tree(
        {.score = score.data(), .ids = ids.data(), .slots = kSlots, .k = kK, .vocab = 1000}, 100);
    ASSERT_EQ(t.size(), imp::kDraftTreeRows - 1);
    for (int i = 0; i < t.size(); ++i) {
        const int row = i + 1;
        EXPECT_LT(t.parent[i], row);
        EXPECT_EQ(std::popcount(t.mask[i]), t.depth[i] + 1);
        EXPECT_EQ(std::bit_width(t.mask[i]), row + 1);
        EXPECT_EQ(t.mask[i] & 1u, 1u);
        if (t.parent[i] > 0) {
            EXPECT_EQ(t.mask[i], t.mask[t.parent[i] - 1] | (1u << row));
        }
    }
}

TEST(DraftTree, ChainIsOneBranchCutAtTheRows) {
    std::vector<int32_t> tokens(40);
    for (int i = 0; i < 40; ++i)
        tokens[i] = 100 + i;
    const imp::DraftTree t = imp::chain_draft_tree(tokens, 7);
    ASSERT_EQ(t.size(), 7);
    for (int i = 0; i < 7; ++i) {
        EXPECT_EQ(t.tokens[i], 100 + i);
        EXPECT_EQ(t.parent[i], i);
        EXPECT_EQ(t.depth[i], i + 1);
        EXPECT_EQ(t.mask[i], (1u << (i + 2)) - 1);  // the anchor, every node before it and itself
    }
    const imp::DraftTree full = imp::chain_draft_tree(tokens, 64);
    ASSERT_EQ(full.size(), imp::kDraftTreeRows - 1);
    EXPECT_EQ(full.mask.back(), 0xffffffffu);
    EXPECT_TRUE(imp::chain_draft_tree({}, 7).empty());
}
