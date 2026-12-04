// speculative.mtp_sibling (runtime/spec/mtp_sibling.h): roadmap row 128, the sibling group's gate, accept
// loop, slot choreography and private KV plan.
#include <gtest/gtest.h>

#include "runtime/spec/mtp_sibling.h"

#include <string>
#include <vector>

namespace imp {
namespace {

MtpSiblingAsk staged_ask() {
    return {.on = true,
            .solo = true,
            .n = 1,
            .greedy = true,
            .from_mtp = true,
            .n_draft = 4,
            .alt = 77,
            .depth = 4,
            .factor_rows = true,
            .penalties = false,
            .spares = 3};
}

TEST(MtpSiblingVerify, StagesOnlyForALoneGreedyMtpChainWithARecord) {
    EXPECT_EQ(mtp_sibling_refusal(staged_ask()), nullptr);
    auto with = [](auto edit) {
        MtpSiblingAsk a = staged_ask();
        edit(a);
        return std::string(mtp_sibling_refusal(a) ? mtp_sibling_refusal(a) : "staged");
    };
    EXPECT_EQ(with([](MtpSiblingAsk& a) { a.on = false; }), "off");
    EXPECT_EQ(with([](MtpSiblingAsk& a) { a.n = 2; }), "not_solo") << "n >= 2: the step stays as is";
    EXPECT_EQ(with([](MtpSiblingAsk& a) { a.solo = false; }), "not_solo");
    EXPECT_EQ(with([](MtpSiblingAsk& a) { a.greedy = false; }), "sampled");
    EXPECT_EQ(with([](MtpSiblingAsk& a) { a.n_draft = 0; }), "no_mtp_draft") << "nd == 0";
    EXPECT_EQ(with([](MtpSiblingAsk& a) { a.from_mtp = false; }), "no_mtp_draft") << "suffix / n-gram draft";
    EXPECT_EQ(with([](MtpSiblingAsk& a) { a.alt = -1; }), "no_alt") << "stale or missing rank-2 record";
    EXPECT_EQ(with([](MtpSiblingAsk& a) { a.depth = 1; }), "no_factor_rows");
    EXPECT_EQ(with([](MtpSiblingAsk& a) { a.factor_rows = false; }), "no_factor_rows");
    EXPECT_EQ(with([](MtpSiblingAsk& a) { a.penalties = true; }), "penalties");
    EXPECT_EQ(with([](MtpSiblingAsk& a) { a.spares = 2; }), "spare_slots") << "own spare + S0 + S1";
}

// The accept loop over a staged pair of T = 5 rows: group 0 = [t0, d1..d4], group 1 = [t0, alt, pads].
struct Outcome {
    std::vector<int32_t> out;
    MtpSiblingAccept r;
};
Outcome run(const std::vector<int32_t>& argmax, const std::vector<int32_t>& draft, int32_t alt,
            int stop_tok = -1, int think_left = 1 << 20, int think_tok = -1) {
    Outcome x;
    bool in_think = think_tok >= 0;
    const auto emit = [&](int, int32_t tok) {
        x.out.push_back(tok);
        if (tok == think_tok)
            in_think = false;
        return tok == stop_tok;
    };
    x.r = mtp_sibling_accept_rows(argmax.data(), 5, draft.data(), static_cast<int>(draft.size()), alt,
                                  think_tok >= 0, in_think, think_left, emit);
    return x;
}

const std::vector<int32_t> kDraft{10, 11, 12, 13};

TEST(MtpSiblingVerify, DraftOneAcceptedIgnoresTheSibling) {
    // Group 0 accepts d1, d2, rejects d3; group 1 row 1 (index 6) must not matter.
    const Outcome x = run({10, 11, 40, 0, 0, /*g1*/ 10, 99, 0, 0, 0}, kDraft, 77);
    EXPECT_FALSE(x.r.won);
    EXPECT_EQ(x.r.acc.matched, 2);
    EXPECT_EQ(x.r.acc.emitted, 3);
    EXPECT_EQ(x.r.matched0, 2);
    EXPECT_EQ(x.r.row0, 0);
    EXPECT_EQ(x.out, (std::vector<int32_t>{10, 11, 40}));
}

TEST(MtpSiblingVerify, DraftOneRejectedAndAltIsTheTargetEmitsTwo) {
    const Outcome x = run({77, 5, 5, 5, 5, /*g1*/ 77, 88, 6, 6, 6}, kDraft, 77);
    EXPECT_TRUE(x.r.won);
    EXPECT_EQ(x.r.acc.matched, 1) << "alt counts as one accepted draft";
    EXPECT_EQ(x.r.acc.emitted, 2);
    EXPECT_EQ(x.r.matched0, 0) << "group 0 itself rejected draft 1 (probe, streak)";
    EXPECT_EQ(x.r.row0, 5) << "the head feeds from group 1's rows";
    EXPECT_EQ(x.out, (std::vector<int32_t>{77, 88}));
}

TEST(MtpSiblingVerify, AltTakesGroupZerosTargetNotGroupOnesRowZero) {
    // A near-tie may flip group 1's row 0: the decision and the first token are group 0's.
    const Outcome x = run({77, 5, 5, 5, 5, /*g1*/ 78, 88, 6, 6, 6}, kDraft, 77);
    EXPECT_TRUE(x.r.won);
    EXPECT_EQ(x.out, (std::vector<int32_t>{77, 88}));
}

TEST(MtpSiblingVerify, AltNotTheTargetEmitsOne) {
    const Outcome x = run({50, 5, 5, 5, 5, /*g1*/ 50, 88, 6, 6, 6}, kDraft, 77);
    EXPECT_FALSE(x.r.won);
    EXPECT_EQ(x.r.acc.matched, 0);
    EXPECT_EQ(x.r.acc.emitted, 1);
    EXPECT_EQ(x.out, (std::vector<int32_t>{50}));
}

TEST(MtpSiblingVerify, NotStagedIsTheGroupZeroLoop) {
    const Outcome x = run({77, 5, 5, 5, 5, 77, 88, 6, 6, 6}, kDraft, -1);
    EXPECT_FALSE(x.r.won);
    EXPECT_EQ(x.r.acc.emitted, 1);
    EXPECT_EQ(x.out, (std::vector<int32_t>{77}));
}

TEST(MtpSiblingVerify, StopThinkEdgeAndBudgetKeepAltTheBonus) {
    // A hard stop on alt ends the request: no second token.
    Outcome x = run({77, 5, 5, 5, 5, 77, 88, 6, 6, 6}, kDraft, 77, /*stop_tok=*/77);
    EXPECT_FALSE(x.r.won);
    EXPECT_EQ(x.out, (std::vector<int32_t>{77}));
    // alt closes the think block: it stays the bonus, as a draft would.
    x = run({77, 5, 5, 5, 5, 77, 88, 6, 6, 6}, kDraft, 77, -1, 1 << 20, /*think_tok=*/77);
    EXPECT_FALSE(x.r.won);
    EXPECT_EQ(x.r.acc.emitted, 1);
    // One token left in the think budget.
    x = run({77, 5, 5, 5, 5, 77, 88, 6, 6, 6}, kDraft, 77, -1, /*think_left=*/1);
    EXPECT_FALSE(x.r.won);
    EXPECT_EQ(x.r.acc.emitted, 1);
    // A hard stop on the bonus: both tokens, the request finishes (the caller skips the slots).
    x = run({77, 5, 5, 5, 5, 77, 88, 6, 6, 6}, kDraft, 77, /*stop_tok=*/88);
    EXPECT_TRUE(x.r.won);
    EXPECT_EQ(x.out, (std::vector<int32_t>{77, 88}));
}

constexpr MtpSiblingSlots kSlots{.live = 1, .spare = 9, .s0 = 10, .s1 = 11};

TEST(MtpSiblingVerify, SlotPlanFullAcceptAdoptsTheSpare) {
    constexpr MtpSiblingSlotPlan p = mtp_sibling_slot_plan(kSlots, false, 4, 4, false);
    static_assert(p.adopt && p.live == 9 && p.spare == 1 && p.fold_rows == 0);
    static_assert(p.ret[0] == 10 && p.ret[1] == 11);
}

TEST(MtpSiblingVerify, SlotPlanPartialAndRejectAdoptS0) {
    constexpr MtpSiblingSlotPlan partial = mtp_sibling_slot_plan(kSlots, false, 2, 4, false);
    static_assert(partial.live == 10 && partial.spare == 9 && partial.ret[0] == 1 && partial.ret[1] == 11);
    static_assert(partial.fold_dst == 10 && partial.fold_group == 0 && partial.fold_rows == 2);
    constexpr MtpSiblingSlotPlan reject = mtp_sibling_slot_plan(kSlots, false, 0, 4, false);
    static_assert(reject.live == 10 && reject.fold_rows == 0 && reject.ret[0] == 1);
}

TEST(MtpSiblingVerify, SlotPlanWinFoldsGroupOnesAltRowIntoS0) {
    constexpr MtpSiblingSlotPlan p = mtp_sibling_slot_plan(kSlots, true, 1, 4, false);
    static_assert(p.adopt && p.live == 10 && p.spare == 9);
    static_assert(p.fold_dst == 10 && p.fold_group == 1 && p.fold_rows == 1);
    static_assert(p.ret[0] == 1 && p.ret[1] == 11, "the old live slot and S1 go back to the free spares");
}

TEST(MtpSiblingVerify, SlotPlanFinishedReturnsOnlyTheBorrowed) {
    constexpr MtpSiblingSlotPlan p = mtp_sibling_slot_plan(kSlots, true, 1, 4, true);
    static_assert(!p.adopt && p.fold_rows == 0 && p.ret[0] == 10 && p.ret[1] == 11);
}

TEST(MtpSiblingVerify, PrivateKvCoversEveryGroupOneRow) {
    constexpr MtpSiblingKv mid = mtp_sibling_kv(/*p0=*/20, /*T=*/5, /*kv_bs=*/16, /*blocks_needed=*/2);
    static_assert(mid.bp == 1 && mid.n_priv == 1 && mid.priv_base == 2 && mid.n_back == 1 && mid.seed);
    constexpr MtpSiblingKv cross = mtp_sibling_kv(31, 5, 16, 3);  // rows 31..35, alt at 32
    static_assert(cross.bp == 1 && cross.n_priv == 2 && cross.n_back == 2 && cross.seed);
    constexpr MtpSiblingKv pad_cross = mtp_sibling_kv(28, 5, 16, 3);  // pads at 32 cross, alt at 29 does not
    static_assert(pad_cross.n_priv == 2 && pad_cross.n_back == 1);
    constexpr MtpSiblingKv aligned = mtp_sibling_kv(32, 5, 16, 3);
    static_assert(aligned.bp == 2 && aligned.n_priv == 1 && !aligned.seed);
}

TEST(MtpSiblingVerify, AliasTablesPointGroupOneAtThePrivateBlocks) {
    const int cap = 6, T = 3;
    const std::vector<int> bt{100, 101, 102, 200, 201};  // 3 own blocks, 2 private
    std::vector<int32_t> tab(static_cast<size_t>(T) * cap, -1);
    for (int j = 0; j < T; ++j)
        for (int t = 0; t < 5; ++t)
            tab[(static_cast<size_t>(j) * cap) + t] = bt[static_cast<size_t>(t)];
    mtp_sibling_alias_tables(tab.data(), cap, T, mtp_sibling_kv(31, T, 16, 3), bt.data());
    for (int j = 0; j < T; ++j) {
        const int32_t* row = tab.data() + (static_cast<size_t>(j) * cap);
        EXPECT_EQ(row[0], 100) << "the prefix below the tail stays canonical";
        EXPECT_EQ(row[1], 200);
        EXPECT_EQ(row[2], 201);
    }
}

TEST(MtpSiblingVerify, StatsLine) {
    MtpSiblingStats s;
    s.solo = 100;
    s.staged = 80;
    s.hits = 10;
    s.emitted = 230;
    s.fwd_staged_ms = 80 * 14.0;
    s.fwd_plain_ms = 20 * 13.5;
    const std::string line = mtp_sibling_line(s);
    EXPECT_NE(line.find("[mtp-sibling] solo=100 staged=80 hits=10"), std::string::npos) << line;
    EXPECT_NE(line.find("hits/staged=0.125"), std::string::npos) << line;
    EXPECT_NE(line.find("staged 14.00 ms, unstaged 13.50 ms"), std::string::npos) << line;
}

}  // namespace
}  // namespace imp
