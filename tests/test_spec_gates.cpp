// Regression: speculative.ngram=false used to disable MTP outright, because the shared
// verify-step entry gate asked the n-gram question; with mtp_k=2 the head drafted nothing and
// nothing logged it (found via nsys kernel-instance-count comparison). CPU tests on purpose:
// the rule was an inline Engine method unreachable from any CI lane.

#include "runtime/decode_graph/pipeline_rows.h"
#include "runtime/spec_accept.h"
#include "runtime/request.h"
#include "runtime/spec_gates.h"
#include "runtime/spec/ngram_turn.h"
#include "runtime/stop_mask.h"
#include "runtime/think_stop_logic.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <vector>

using imp::spec_any_drafter;
using imp::spec_ngram_source;
using imp::SpecDrafterState;

namespace {

SpecDrafterState state(bool ngram, bool mtp, bool recycling, bool capable = true) {
    SpecDrafterState s;
    s.ngram_on = ngram;
    s.mtp_on = mtp;
    s.recycling_on = recycling;
    s.model_capable = capable;
    return s;
}

// The regression itself: MTP must reach the verify step with n-gram off.
TEST(SpecGates, MtpDraftsWithNgramOff) {
    EXPECT_TRUE(spec_any_drafter(state(false, true, false)));
}

// ...and the n-gram flag must still mean something while it does.
TEST(SpecGates, NgramSourceStaysOffWhenOnlyMtpIsOn) {
    EXPECT_FALSE(spec_ngram_source(state(false, true, false)));
}

TEST(SpecGates, TokenRecyclingAloneEntersTheVerify) {
    EXPECT_TRUE(spec_any_drafter(state(false, false, true)));
    EXPECT_FALSE(spec_ngram_source(state(false, false, true)));
}

TEST(SpecGates, DSparkAloneEntersTheVerify) {
    SpecDrafterState s = state(false, false, false);
    s.dspark_on = true;
    EXPECT_TRUE(spec_any_drafter(s));
    EXPECT_FALSE(spec_ngram_source(s));
    s.model_capable = false;
    EXPECT_FALSE(spec_any_drafter(s)) << "an incapable model never speculates";
}

TEST(SpecGates, NgramAloneIsUnaffected) {
    EXPECT_TRUE(spec_any_drafter(state(true, false, false)));
    EXPECT_TRUE(spec_ngram_source(state(true, false, false)));
}

// The reverse control: with nothing enabled the step must not be entered, or
// "any drafter" would be true for everyone and the predicate would say nothing.
TEST(SpecGates, NothingEnabledDraftsNothing) {
    EXPECT_FALSE(spec_any_drafter(state(false, false, false)));
    EXPECT_FALSE(spec_ngram_source(state(false, false, false)));
}

// Model capability overrules every flag: a model that cannot speculate must
// not look enabled to anyone, or the decode loop chops itself into bursts for
// drafts that can never happen (#1299).
TEST(SpecGates, IncapableModelOverridesEveryFlag) {
    for (int bits = 0; bits < 8; ++bits) {
        const SpecDrafterState s =
            state(bits & 1, bits & 2, bits & 4, /*capable=*/false);
        EXPECT_FALSE(spec_any_drafter(s)) << "bits=" << bits;
        EXPECT_FALSE(spec_ngram_source(s)) << "bits=" << bits;
    }
}

// spec_ngram_source must never be true where spec_any_drafter is false: the
// matcher runs strictly inside the step it is allowed to enter.
TEST(SpecGates, NgramSourceImpliesTheVerifyIsEntered) {
    for (int bits = 0; bits < 16; ++bits) {
        const SpecDrafterState s = state(bits & 1, bits & 2, bits & 4, bits & 8);
        if (spec_ngram_source(s)) {
            EXPECT_TRUE(spec_any_drafter(s)) << "bits=" << bits;
        }
    }
}

// Capture-mode FA2 derives q_offset = kv_len - rows (attention_fmha_sm120.cu). Both replay
// routes must land on q_offset = p0. The graph used to get p0 + 1 + matched: q_offset
// p0 - (chunk_pad - 1 - matched), every replayed row missing its last keys (#2275).
TEST(SpecGates, HybridReplayKeepsQOffsetAtP0) {
    for (int chunk_pad : {3, 9, 17, 33}) {
        for (int matched = 1; matched < chunk_pad - 1; ++matched) {
            const int p0 = 1000;
            const int kv_graph = imp::spec_replay_kv_len(true, p0, chunk_pad, matched);
            const int kv_eager = imp::spec_replay_kv_len(false, p0, chunk_pad, matched);
            EXPECT_EQ(kv_graph - chunk_pad, p0) << "graph pad=" << chunk_pad << " m=" << matched;
            EXPECT_EQ(kv_eager - (matched + 1), p0) << "eager pad=" << chunk_pad << " m=" << matched;
            EXPECT_NE((p0 + 1 + matched) - chunk_pad, p0) << "old graph kv_len is the defect";
        }
    }
}

// A JSON / schema / grammar / tool-constrained request never verifies: binding it put Qwen3.8-27B
// json_schema turns on the eager MTP path, 92.6 -> 69.0 tok/s.
TEST(SpecGates, MtpBindsOnlyARequestThatCanVerify) {
    EXPECT_TRUE(imp::mtp_binds_request({.mtp_armed = true}));
    EXPECT_FALSE(imp::mtp_binds_request({.mtp_armed = true, .constrained = true}));
    EXPECT_FALSE(imp::mtp_binds_request({.mtp_armed = true, .sampling_refused = true}));
    EXPECT_FALSE(imp::mtp_binds_request({.mtp_armed = false}));
}

// Linear chunk [t0, d1..dK]: the slab ends at row K. A stop at row j < K leaves it ahead.
// Sampled verify on MoE: only host-row experts under the block drafter measured neutral (Qwen4-35B-A3B
// coin t=+1.06 / -0.13), or an MTP head whose rows equal the step (Qwen4-35B-A3B). Resident experts
// (Qwen3-30B-A3B t=+3.96) and any other MTP head on host rows stay refused.
TEST(SpecGates, SampledMoeVerifyNeedsProvenRowsOnHostExperts) {
    EXPECT_TRUE(imp::sampled_moe_verify_ok({}));
    EXPECT_TRUE(
        imp::sampled_moe_verify_ok({.is_moe = true, .block_drafter = true, .experts_host_rows = true}));
    EXPECT_FALSE(imp::sampled_moe_verify_ok({.is_moe = true}));
    EXPECT_FALSE(imp::sampled_moe_verify_ok({.is_moe = true, .block_drafter = true}));
    EXPECT_FALSE(imp::sampled_moe_verify_ok({.is_moe = true, .experts_host_rows = true}));
    EXPECT_TRUE(
        imp::sampled_moe_verify_ok({.is_moe = true, .experts_host_rows = true, .mtp_rows_equal_step = true}));
    EXPECT_FALSE(imp::sampled_moe_verify_ok({.is_moe = true, .mtp_rows_equal_step = true}));
}

// Block drafter wall-time rule. Qwen4-35B-A3B + DFlash2: prose window 8 verifies, 76.9 ms, 20 tokens against
// plain 3.63 ms per token stops; code window 8 verifies, 80.2 ms, 29 tokens runs on.
TEST(SpecGates, TimeStopPricesAWindowAgainstPlainDecode) {
    EXPECT_FALSE(
        imp::spec_time_stop({.verifies = 7, .win_ms = 500.0, .win_tokens = 7, .plain_ms_per_tok = 3.63}));
    EXPECT_TRUE(
        imp::spec_time_stop({.verifies = 8, .win_ms = 76.9, .win_tokens = 20, .plain_ms_per_tok = 3.63}));
    EXPECT_FALSE(
        imp::spec_time_stop({.verifies = 8, .win_ms = 80.2, .win_tokens = 29, .plain_ms_per_tok = 3.63}));
    // Plain speed unknown: only a window under 2.7 tokens per verify stops to measure it.
    EXPECT_TRUE(imp::spec_time_stop({.verifies = 8, .win_ms = 76.9, .win_tokens = 21}));
    EXPECT_FALSE(imp::spec_time_stop({.verifies = 8, .win_ms = 76.0, .win_tokens = 24}));
    // That stop pauses 32 tokens; a stop against a measured plain speed, or a draft-poor one, 128.
    EXPECT_EQ(imp::spec_giveup_burst(true, false), 32);
    EXPECT_EQ(imp::spec_giveup_burst(true, true), 128);
    EXPECT_EQ(imp::spec_giveup_burst(false, false), 128);
}

// N-gram window, Muse-Glimmer-1.5-30B at 80k+: 157.6 ms and 9.01 tokens per verify, plain 60.7 tok/s.
TEST(SpecGates, NgramTimeStopNeedsAMeasuredPlainSpeed) {
    EXPECT_TRUE(imp::spec_ngram_time_stop(
        {.verifies = 8, .win_ms = 1260.8, .win_tokens = 72, .plain_ms_per_tok = 16.47}));
    EXPECT_FALSE(imp::spec_ngram_time_stop({.verifies = 8, .win_ms = 1260.8, .win_tokens = 72}));
    EXPECT_FALSE(imp::spec_ngram_time_stop({.verifies = 8, .win_ms = 1260.8, .win_tokens = 8}));
    // Up to 32k: 36.8 ms and 7.31 tokens per verify, plain 88.3 tok/s.
    EXPECT_FALSE(imp::spec_ngram_time_stop(
        {.verifies = 8, .win_ms = 294.4, .win_tokens = 58, .plain_ms_per_tok = 11.33}));
}

// N-gram drafts beside the block drafter: long copies only, a copy that did not pay waits 1, 2, 4 .. 32
// verifies.
TEST(SpecGates, NgramTurnBacksOffAfterPoorCopies) {
    imp::NgramTurn t;
    EXPECT_FALSE(t.serves(15));
    EXPECT_TRUE(t.serves(16));
    int want = 1;
    for (int round = 0; round < 8; ++round) {
        t.judge_copy(7);
        int waited = 0;
        while (!t.serves(31))
            ++waited;
        EXPECT_EQ(waited, want) << "round " << round;
        want = std::min(want * 2, 32);
    }
    t.judge_copy(7);
    EXPECT_FALSE(t.serves(3)) << "no draft does not use up the wait";
    EXPECT_EQ(t.hold, 32);
    t.judge_copy(15);
    EXPECT_TRUE(t.serves(31)) << "one paying copy clears the record";
}

// The bar is what the block drafter matched lately: 7 tokens lose against a table, win against prose.
TEST(SpecGates, NgramTurnComparesWithTheBlockDrafter) {
    imp::NgramTurn t;
    t.judge_copy(13);
    EXPECT_FALSE(t.serves(31)) << "unmeasured block drafter: it gets one verify";
    t.judge_block(15);
    EXPECT_TRUE(t.serves(31));
    t.judge_copy(13);
    EXPECT_EQ(t.hold, 2) << "the block drafter matched 15";
    EXPECT_TRUE(t.chain_enough());
    for (int i = 0; i < 4; ++i)
        t.judge_block(4);
    EXPECT_FALSE(t.chain_enough());
    t.judge_copy(7);
    EXPECT_EQ(t.hold, 0) << "the block drafter matched 4";
}

TEST(SpecGates, HybridSlabMatchesOnlyAtTheCommittedRow) {
    const int K = 16;
    for (int j = 0; j <= K; ++j)
        EXPECT_EQ(imp::spec_hybrid_slab_at_row(j, K), j == K) << "j=" << j;
}

// A stop or rejection at row j adopts slab j; Qwen4 MTP k=2 keeps rows 0 and 1, 33.9 MiB apart.
TEST(SpecGates, RowSlabKept) {
    EXPECT_TRUE(imp::spec_row_slab_kept(0, 1, 0)) << "one slab: the first row only";
    EXPECT_FALSE(imp::spec_row_slab_kept(1, 1, 0));
    EXPECT_TRUE(imp::spec_row_slab_kept(1, 2, 1 << 20));
    EXPECT_FALSE(imp::spec_row_slab_kept(1, 2, 0)) << "no stride: slab 1 was never written";
    EXPECT_FALSE(imp::spec_row_slab_kept(2, 2, 1 << 20));
    EXPECT_FALSE(imp::spec_row_slab_kept(0, 0, 1 << 20)) << "no snapshot armed";
}

// Block drafter economics. Measured Qwen3-8B-NVFP4 prose: the n-gram rule stopped DSpark after 12
// verifies (12 of 84 drafts accepted = 14 %, 2.00 tok/verify); priced per verify it ran on to 109 verifies
// at 2.34 tok/verify, 348 vs 282 tok/s nospec.
TEST(SpecGates, BlockDrafterIsPricedPerVerify) {
    imp::SpecEconState poor{12, 84, 12, 24, true, 1.8f};
    EXPECT_FALSE(imp::spec_economics(poor).stop);
    EXPECT_FALSE(imp::spec_economics({109, 763, 146, 255, true, 1.8f}).stop);
    poor.block_drafter = false;
    EXPECT_TRUE(imp::spec_economics(poor).stop);
    EXPECT_TRUE(imp::spec_economics(poor).final);
    poor.block_drafter = true;
    poor.min_emit = 0.0f;
    EXPECT_TRUE(imp::spec_economics(poor).stop) << "min_emit 0 = the n-gram rule";
    const imp::SpecEconState low{12, 84, 9, 21, true, 1.8f};  // 1.75 tok/verify
    EXPECT_TRUE(imp::spec_economics(low).stop);
    EXPECT_FALSE(imp::spec_economics(low).final) << "a block drafter re-arms after the next burst";
    const imp::SpecEconState early{7, 49, 0, 7, true, 1.8f};
    EXPECT_FALSE(imp::spec_economics(early).stop) << "no verdict before 8 verifies";
}

// A model of the engine side of spec_accept_rows: think state as track_think_state keeps it,
// the KV rows the rollback keeps, and what the next step forwards.
constexpr int32_t kOpen = 900, kClose = 901, kEos = 902;

struct AcceptRun {
    imp::SpecAccept r;
    bool finished = false;
    bool in_think = false;
    std::vector<int32_t> out;
};

AcceptRun accept(const std::vector<int32_t>& argmax, const std::vector<int32_t>& draft, bool in_think,
                 bool budgeted, int masked_row = -1, int think_left = imp::think_logic::kThinkUnbounded) {
    AcceptRun a;
    a.in_think = in_think;
    const auto emit = [&](int, int32_t tok) {
        a.out.push_back(tok);
        if (tok == kOpen)
            a.in_think = true;
        if (tok == kClose)
            a.in_think = false;
        a.finished = tok == kEos;
        return a.finished;
    };
    const int nd = static_cast<int>(draft.size());
    a.r = imp::spec_accept_rows(argmax.data(), draft.data(), nd, nd + 1, budgeted, a.in_think, think_left,
                                emit, [&](int j) { return j + 1 != masked_row; });
    return a;
}

// track_think_state + content release as the engine keeps them (stop/stop_think.cpp), on a Request.
struct MaskedRun {
    imp::Request req;
    std::vector<int32_t> out;
    imp::SpecAccept r;
};

MaskedRun accept_masked(imp::Request req, const std::vector<int32_t>& argmax,
                        const std::vector<int32_t>& draft, bool check_mask) {
    MaskedRun m{std::move(req), {}, {}};
    imp::Request& q = m.req;
    const bool chunk_mask = imp::stop_mask_active(q, kClose);
    const auto emit = [&](int, int32_t tok) {
        q.output_tokens.push_back(tok);
        m.out.push_back(tok);
        if (tok == kClose && q.in_think_block) {
            q.in_think_block = false;
            q.think_exit_idx = static_cast<int>(q.output_tokens.size());
            q.content_after_think = false;
        } else if (q.think_exit_idx >= 0 && tok != kEos) {
            q.content_after_think = true;
        }
        return tok == kEos && !imp::think_logic::grace_blocks_stop(q.think_exit_idx,
                                                                   static_cast<int>(q.output_tokens.size()),
                                                                   q.content_after_think);
    };
    const auto extends = [&](int) { return !check_mask || imp::stop_mask_unchanged(q, kClose, chunk_mask); };
    const int nd = static_cast<int>(draft.size());
    m.r = imp::spec_accept_rows(argmax.data(), draft.data(), nd, nd + 1, false, q.in_think_block,
                                imp::think_logic::kThinkUnbounded, emit, extends);
    return m;
}

// Qwen4-35B-A3B, German, reasoning_effort high, T 0.7: an n-gram chunk began right after </think>, so every
// row drew with <|im_end|> banned; the answer "3" landed in row 0 and row 1 drew <tool_call> (content
// "3<tool_call>�hink: ..."). The token that flips the mask must end the chunk.
TEST(SpecAcceptRows, StopMaskFlipEndsTheChunkAfterTheAnswer) {
    constexpr int32_t kAnswer = 7, kToolCall = 903;
    imp::Request req;
    req.output_tokens = {kClose};
    req.think_exit_idx = 1;
    ASSERT_TRUE(imp::stop_mask_active(req, kClose)) << "grace window: the chunk draws with the stop banned";

    const MaskedRun stale = accept_masked(req, {kAnswer, kToolCall, kEos}, {kAnswer, kToolCall}, false);
    EXPECT_EQ(stale.out, (std::vector<int32_t>{kAnswer, kToolCall, kEos}))
        << "the defect: a banned-row draw kept";

    const MaskedRun fixed = accept_masked(req, {kAnswer, kToolCall, kEos}, {kAnswer, kToolCall}, true);
    EXPECT_EQ(fixed.out, (std::vector<int32_t>{kAnswer}));
    EXPECT_EQ(fixed.r.emitted, 1);
    EXPECT_EQ(fixed.r.matched, 0) << "the answer is the bonus: the next step draws with the stop allowed";
    EXPECT_FALSE(imp::stop_mask_active(fixed.req, kClose));
}

// Other direction: an unbudgeted think block draws unmasked; a </think> inside the chunk opens the grace
// window, so the row after it (an <|im_end|> that should_stop suppresses into the context) is dropped.
TEST(SpecAcceptRows, StopMaskFlipEndsTheChunkAtTheCloser) {
    imp::Request req;
    req.output_tokens = {kOpen};
    req.in_think_block = true;
    ASSERT_FALSE(imp::stop_mask_active(req, kClose));
    const MaskedRun fixed = accept_masked(req, {kClose, kEos, 7}, {kClose, kEos}, true);
    EXPECT_EQ(fixed.out, (std::vector<int32_t>{kClose}));
    EXPECT_EQ(fixed.r.matched, 0);
}

// Decode pipeline: a row steps synced exactly while the grace mask waits for the first answer token.
TEST(StopGrace, PendingFromCloseUntilTheAnswerToken) {
    imp::Request req;
    req.output_tokens = {kOpen, 7};
    req.in_think_block = true;
    EXPECT_FALSE(imp::stop_grace_pending(req)) << "inside the block: no grace";
    req.in_think_block = false;
    req.output_tokens.push_back(kClose);
    req.think_exit_idx = 3;
    EXPECT_TRUE(imp::stop_grace_pending(req));
    req.output_tokens.push_back(8);  // "\n\n": whitespace keeps the window
    EXPECT_TRUE(imp::stop_grace_pending(req));
    req.content_after_think = true;  // the answer token
    EXPECT_FALSE(imp::stop_grace_pending(req));
    req.content_after_think = false;
    req.ignore_eos = true;
    EXPECT_FALSE(imp::stop_grace_pending(req)) << "ignore_eos never masks";
}

// One row never chains: on a PLE n-gram model its rows are host-staged and a replay reused them
// (Qwen4-35B-A3B greedy, pipelined vs per-step: 3 of 3 thinking replies differed, a tool call broke).
TEST(DecodePipelineRows, OneRowNeverChains) {
    EXPECT_FALSE(imp::pipeline_serves_rows(1, /*ngram_table=*/true, /*ple_device_live=*/true));
    EXPECT_FALSE(imp::pipeline_serves_rows(1, false, false));
    EXPECT_TRUE(imp::pipeline_serves_rows(2, true, true));
    EXPECT_FALSE(imp::pipeline_serves_rows(2, true, false)) << "n-gram rows need the device gather";
    EXPECT_TRUE(imp::pipeline_serves_rows(2, false, false));
}

// Every argmax/draft pattern over {plain, <think>, </think>, eos} at 1 .. 3 drafts: the kept KV rows are
// t0 + matched drafts, so an unfinished request must hold emitted == matched + 1 (B-68: the think break
// sat behind matched++, kept </think> in KV and forwarded it again as the next t0).
TEST(SpecAcceptRows, UnfinishedChunkLeavesExactlyTheBonusOutsideTheKeptRows) {
    const int32_t alphabet[] = {7, kOpen, kClose, kEos};
    int crossings = 0;
    for (int nd = 1; nd <= 3; ++nd) {
        const int rows = nd + 1;
        int n_am = 1, n_dr = 1;
        for (int i = 0; i < rows; ++i)
            n_am *= 4;
        for (int i = 0; i < nd; ++i)
            n_dr *= 5;
        for (int a = 0; a < n_am; ++a) {
            std::vector<int32_t> am(rows);
            for (int i = 0, v = a; i < rows; ++i, v /= 4)
                am[i] = alphabet[v % 4];
            for (int d = 0; d < n_dr; ++d) {
                std::vector<int32_t> dr(nd);
                for (int i = 0, v = d; i < nd; ++i, v /= 5)
                    dr[i] = (v % 5 == 4) ? 8 : alphabet[v % 5];  // 8 never matches
                for (int flags = 0; flags < 4; ++flags) {
                    const bool in_think = (flags & 1) != 0, budgeted = (flags & 2) != 0;
                    const AcceptRun run = accept(am, dr, in_think, budgeted);
                    const auto& r = run.r;
                    ASSERT_EQ(static_cast<int>(run.out.size()), r.emitted);
                    ASSERT_LE(r.matched, nd);
                    for (int i = 0; i < r.matched; ++i)
                        ASSERT_EQ(am[i], dr[i]) << "an accepted row holds its draft token";
                    if (run.finished) {
                        ASSERT_EQ(run.out.back(), kEos);
                        continue;
                    }
                    ASSERT_EQ(r.emitted, r.matched + 1) << "nd " << nd << " am " << a << " dr " << d;
                    if (budgeted && run.in_think != in_think) {
                        ++crossings;
                        const int32_t edge = in_think ? kClose : kOpen;
                        ASSERT_EQ(run.out.back(), edge) << "the crossing token is the bonus";
                        for (int i = 0; i < r.matched; ++i)
                            ASSERT_NE(am[i], edge) << "no kept KV row holds the crossing token";
                    }
                }
            }
        }
    }
    EXPECT_GT(crossings, 10000) << "the sweep must reach the think edge";
}

TEST(SpecAcceptRows, ThinkEdgeAcceptedDraftStaysTheBonus) {
    // The head drafted </think> and the model agreed: 1 token, 0 kept draft rows.
    AcceptRun run = accept({kClose, 7, 7}, {kClose, 7}, /*in_think=*/true, /*budgeted=*/true);
    EXPECT_EQ(run.r.matched, 0);
    EXPECT_EQ(run.r.emitted, 1);
    // One draft in, </think> second: the draft before it is kept.
    run = accept({7, kClose, 7}, {7, kClose}, true, true);
    EXPECT_EQ(run.r.matched, 1);
    EXPECT_EQ(run.r.emitted, 2);
    // No budget: the edge does not end the chunk.
    run = accept({kClose, 7, 7}, {kClose, 7}, true, /*budgeted=*/false);
    EXPECT_EQ(run.r.matched, 2);
    EXPECT_EQ(run.r.emitted, 3);
    // Started outside, stays outside: full accept plus the bonus.
    run = accept({7, 7, 7}, {7, 7}, false, true);
    EXPECT_EQ(run.r.matched, 2);
    EXPECT_EQ(run.r.emitted, 3);
}

TEST(SpecAcceptRows, MaskedNextRowAndStopEndTheChunk) {
    AcceptRun run = accept({7, 7, 7}, {7, 7}, false, false, /*masked_row=*/2);
    EXPECT_EQ(run.r.matched, 1) << "row 2's token is masked out: row 1's token is the bonus";
    EXPECT_EQ(run.r.emitted, 2);
    run = accept({7, kEos, 7}, {7, kEos}, false, false);
    EXPECT_TRUE(run.finished);
    EXPECT_EQ(run.r.matched, 1);
    EXPECT_EQ(run.r.emitted, 2);
    run = accept({7, 8, 7}, {7, 7}, false, false);
    EXPECT_EQ(run.r.matched, 1) << "the diverging token is emitted as the bonus";
    EXPECT_EQ(run.r.emitted, 2);
}

// B-69.1: a fully accepted chunk of 1 .. 4 drafts that starts gap tokens short of the think budget
// emits min(gap, drafts + 1) tokens, so the closer is due at the eager step's count (was: up to
// drafts tokens past it).
TEST(SpecAcceptRows, ChunkEndsAtTheThinkBudget) {
    namespace tl = imp::think_logic;
    const int max_tokens = 1024;
    const int limit = tl::think_limit(max_tokens, 0.5f);
    ASSERT_GT(limit, 16);
    for (int nd = 1; nd <= 4; ++nd) {
        for (int gap = 1; gap <= nd + 3; ++gap) {
            std::vector<int32_t> out(static_cast<size_t>(limit - gap), 7);  // started in think: all reasoning
            const int left = tl::think_tokens_left(0.5f, kClose, max_tokens, out, kOpen,
                                                   /*started_in_think=*/true);
            ASSERT_EQ(left, gap);
            const std::vector<int32_t> am(static_cast<size_t>(nd) + 1, 7), dr(static_cast<size_t>(nd), 7);
            const AcceptRun run = accept(am, dr, /*in_think=*/true, /*budgeted=*/true, -1, left);
            const int want = gap < nd + 1 ? gap : nd + 1;
            EXPECT_EQ(run.r.emitted, want) << "nd " << nd << " gap " << gap;
            EXPECT_EQ(run.r.matched, want - 1) << "the last token is the bonus";
            out.insert(out.end(), run.out.begin(), run.out.end());
            EXPECT_LE(static_cast<int>(out.size()), limit) << "nd " << nd << " gap " << gap;
            EXPECT_EQ(tl::should_force_think_end(0.5f, kClose, max_tokens, out, kOpen, true), gap <= nd + 1);
        }
    }
    // No budget, no closer id, or outside the block: unbounded.
    const std::vector<int32_t> out(8, 7);
    EXPECT_EQ(tl::think_tokens_left(0.0f, kClose, max_tokens, out, kOpen, true), tl::kThinkUnbounded);
    EXPECT_EQ(tl::think_tokens_left(0.5f, -1, max_tokens, out, kOpen, true), tl::kThinkUnbounded);
    EXPECT_EQ(tl::think_tokens_left(0.5f, kClose, max_tokens, out, kOpen, false), tl::kThinkUnbounded);
    const AcceptRun free_run = accept({7, 7, 7}, {7, 7}, true, true);
    EXPECT_EQ(free_run.r.emitted, 3);
}

}  // namespace

// A block drafter and a bound MTP head verify inside a budgeted think block until the budget is spent.
TEST(SpecThinkGate, BudgetedInterior) {
    using imp::spec_think_refused;
    EXPECT_TRUE(spec_think_refused(true, false, false, 100));  // n-gram only: loop bursts
    EXPECT_FALSE(spec_think_refused(true, false, true, 100));
    EXPECT_FALSE(spec_think_refused(true, true, false, 100));
    EXPECT_TRUE(spec_think_refused(true, false, true, 0));  // closer due: eager step
    EXPECT_TRUE(spec_think_refused(true, true, false, 0));
    EXPECT_FALSE(spec_think_refused(false, false, false, 0));  // outside a block or without a budget
}
