// Session pins (#2407): session_id owner, turn replace, budget, TTL, close. Accounting-only
// KVCache (no VRAM), CPU unit lane.
#include <gtest/gtest.h>

#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "runtime/request.h"
#include "runtime/scheduler.h"

#include <cstdint>
#include <memory>
#include <numeric>
#include <vector>

namespace imp {
namespace {

std::unique_ptr<KVCacheManager> MakeManager(int max_blocks) {
    return std::make_unique<KVCacheManager>(KVCache::for_accounting(2, 4, 64, QType::F16, max_blocks));
}

std::vector<int32_t> Tokens(int n_full_blocks, int token_base) {
    std::vector<int32_t> tokens(static_cast<size_t>(n_full_blocks) * 16);
    std::iota(tokens.begin(), tokens.end(), token_base);
    return tokens;
}

// One agent turn: prompt of n_full_blocks blocks from token_base, finish = hash + session pin + free
// (RequestTeardown::finish order). Returns the prefix-cache hit in blocks.
int SessionTurn(KVCacheManager* mgr, int seq_id, const char* session, int n_full_blocks, int token_base,
                int64_t now_ms) {
    const auto tokens = Tokens(n_full_blocks, token_base);
    const int hit = mgr->allocate_blocks_with_prefix(seq_id, tokens);
    mgr->register_block_hashes(seq_id, tokens);
    if (session != nullptr)
        mgr->pin_session(session, seq_id, n_full_blocks, now_ms);
    mgr->free_sequence(seq_id);
    return hit;
}

// Issue acceptance shape on the manager: A turn 1 (2 blocks), filler that needs 6 of 8 blocks
// twice over, A turn 2 (same 2 blocks + 1). Returns turn 2's hit.
int TurnTwoHitAfterFiller(bool pin) {
    auto mgr = MakeManager(8);
    mgr->set_prefix_caching_enabled(true);
    mgr->pins().set_pin_budget_blocks(4);
    EXPECT_EQ(SessionTurn(mgr.get(), 0, pin ? "A" : nullptr, 2, 100, 0), 0);
    EXPECT_EQ(SessionTurn(mgr.get(), 1, nullptr, 6, 1000, 1), 0);
    EXPECT_EQ(SessionTurn(mgr.get(), 2, nullptr, 6, 2000, 2), 0);
    const auto turn2 = Tokens(3, 100);
    const int hit = mgr->allocate_blocks_with_prefix(3, turn2);
    mgr->free_sequence(3);
    return hit;
}

TEST(KVSessionPins, TurnTwoKeepsItsPrefixHitUnderPressure) {
    EXPECT_EQ(TurnTwoHitAfterFiller(/*pin=*/true), 2);   // pinned arm: the whole turn-1 prompt
    EXPECT_EQ(TurnTwoHitAfterFiller(/*pin=*/false), 0);  // unpinned arm: LRU evicted it
}

TEST(KVSessionPins, EvictionTakesUnpinnedLruFirst) {
    auto mgr = MakeManager(8);
    mgr->set_prefix_caching_enabled(true);
    SessionTurn(mgr.get(), 0, "A", 2, 100, 0);
    SessionTurn(mgr.get(), 1, nullptr, 2, 900, 1);
    // 4 cached blocks: A's 2 (older) pinned, the filler's 2 reclaimable.
    EXPECT_EQ(mgr->num_reclaimable_cached_blocks(), 2);
    EXPECT_TRUE(mgr->evict_cached_block());
    EXPECT_TRUE(mgr->evict_cached_block());
    EXPECT_FALSE(mgr->evict_cached_block());
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 2);
}

// Seq 5 still reads the session's 4 blocks when the session closes: they are not reclaimable. Counted as
// such, the next admission emptied the whole prefix cache and still found no block.
TEST(KVSessionPins, ClosedSessionDoesNotOfferBlocksALiveRequestHolds) {
    auto mgr = MakeManager(8);
    mgr->set_prefix_caching_enabled(true);
    mgr->pins().set_pin_budget_blocks(4);
    SessionTurn(mgr.get(), 0, "A", 4, 100, 0);
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(5, Tokens(4, 100)), 4);
    ASSERT_EQ(SessionTurn(mgr.get(), 1, "A", 4, 100, 1), 4);
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(6, Tokens(4, 1000)), 0);
    mgr->pins().close_session("A");
    EXPECT_EQ(mgr->num_reclaimable_cached_blocks(), 0);
    EXPECT_FALSE(mgr->can_allocate(1));
    mgr->register_block_hashes(5, Tokens(4, 100));
    mgr->free_sequence(5);
    EXPECT_EQ(mgr->num_reclaimable_cached_blocks(), 4) << "the last holder hands them to the cache";
}

// Two requests compute the same prompt at once: only the first copy is findable, so both pins hold it.
TEST(KVSessionPins, PinOfADuplicateHoldsTheFindableCopy) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);
    mgr->pins().set_pin_budget_blocks(4);
    const auto prompt = Tokens(4, 100);
    for (int seq : {0, 1})
        ASSERT_EQ(mgr->allocate_blocks_with_prefix(seq, prompt), 0);
    for (int seq : {0, 1})
        mgr->register_block_hashes(seq, prompt);
    for (int seq : {0, 1}) {
        mgr->pin_prefix(seq, 4);
        mgr->free_sequence(seq);
    }
    ASSERT_EQ(SessionTurn(mgr.get(), 2, nullptr, 12, 5000, 0), 0);
    EXPECT_EQ(mgr->allocate_blocks_with_prefix(3, prompt), 4);
}

TEST(KVSessionPins, NextTurnReplacesThePin) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);
    EXPECT_EQ(SessionTurn(mgr.get(), 0, "A", 2, 100, 0), 0);
    EXPECT_EQ(mgr->pins().num_sessions(), 1);
    EXPECT_EQ(mgr->pins().num_session_pinned_blocks(), 2);
    EXPECT_EQ(SessionTurn(mgr.get(), 1, "A", 3, 100, 1), 2);  // turn 2 reuses turn 1's blocks
    EXPECT_EQ(mgr->pins().num_sessions(), 1);
    EXPECT_EQ(mgr->pins().num_session_pinned_blocks(), 3);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 3);
}

TEST(KVSessionPins, CloseReleasesItsBlocks) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);
    SessionTurn(mgr.get(), 0, "A", 2, 100, 0);
    SessionTurn(mgr.get(), 1, "B", 1, 900, 0);
    EXPECT_EQ(mgr->pins().close_session("A"), 2);
    EXPECT_EQ(mgr->pins().close_session("A"), 0);  // idempotent
    EXPECT_EQ(mgr->pins().close_session("nope"), 0);
    EXPECT_EQ(mgr->pins().num_sessions(), 1);
    EXPECT_EQ(mgr->pins().num_session_pinned_blocks(), 1);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 1);
    EXPECT_EQ(mgr->num_reclaimable_cached_blocks(), 2);
}

TEST(KVSessionPins, TtlExpiresIdleSessionsOnly) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);
    SessionTurn(mgr.get(), 0, "A", 2, 100, 0);
    SessionTurn(mgr.get(), 1, "B", 2, 900, 5000);
    EXPECT_EQ(mgr->pins().expire_sessions(7000, 0), 0);     // ttl 0: no TTL
    EXPECT_EQ(mgr->pins().expire_sessions(6000, 6000), 0);  // A idle exactly ttl: kept
    EXPECT_EQ(mgr->pins().expire_sessions(7000, 6000), 1);  // A idle 7000 > 6000
    EXPECT_EQ(mgr->pins().num_sessions(), 1);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 2);
    SessionTurn(mgr.get(), 2, "B", 2, 900, 10000);  // a new turn refreshes B
    EXPECT_EQ(mgr->pins().expire_sessions(15000, 6000), 0);
    EXPECT_EQ(mgr->pins().expire_sessions(16001, 6000), 1);
    EXPECT_EQ(mgr->pins().num_sessions(), 0);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 0);
    EXPECT_EQ(mgr->pins().num_session_pinned_blocks(), 0);
}

TEST(KVSessionPins, BudgetUnpinsLeastRecentlyPinnedSession) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);
    mgr->pins().set_pin_budget_blocks(4);
    SessionTurn(mgr.get(), 0, "A", 2, 100, 0);
    SessionTurn(mgr.get(), 1, "B", 2, 900, 1);
    SessionTurn(mgr.get(), 2, "A", 2, 100, 2);  // A pinned again: B is now the oldest pin
    SessionTurn(mgr.get(), 3, "C", 2, 1700, 3);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 4);
    EXPECT_EQ(mgr->pins().num_sessions(), 2);
    EXPECT_EQ(mgr->pins().close_session("B"), 0);  // B was released by the budget
    EXPECT_EQ(mgr->pins().close_session("A"), 2);
    EXPECT_EQ(mgr->pins().close_session("C"), 2);
}

TEST(KVSessionPins, ShareTheCacheControlBudget) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);
    mgr->pins().set_pin_budget_blocks(3);
    const auto cc = Tokens(2, 100);  // cache_control pin (pin_prefix), oldest owner
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(0, cc), 0);
    mgr->register_block_hashes(0, cc);
    mgr->pin_prefix(0, 2);
    mgr->free_sequence(0);
    SessionTurn(mgr.get(), 1, "A", 2, 900, 0);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 2);  // budget 3: the cache_control pin went first
    EXPECT_EQ(mgr->pins().num_session_pinned_blocks(), 2);
    SessionTurn(mgr.get(), 2, "B", 5, 1700, 1);  // larger than the budget: capped, A released
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 3);
    EXPECT_EQ(mgr->pins().num_sessions(), 1);
    EXPECT_EQ(mgr->pins().num_session_pinned_blocks(), 3);
}

// #2503: budget 0 (server.prefix_pin_budget_pct = 0) = no cache_control pin and no session pin.
// budget > 0: both pin. StreamingLLM sinks pin at 0 (correctness pin, not a cache pin).
int PinnedAfterCacheControlAndSession(int budget_blocks) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);
    mgr->pins().set_pin_budget_blocks(budget_blocks);
    const auto cc = Tokens(2, 100);
    EXPECT_EQ(mgr->allocate_blocks_with_prefix(0, cc), 0);
    mgr->register_block_hashes(0, cc);
    mgr->pin_prefix(0, 2);
    mgr->free_sequence(0);
    SessionTurn(mgr.get(), 1, "A", 2, 900, 0);
    EXPECT_EQ(mgr->pins().num_sessions(), budget_blocks == 0 ? 0 : 1);
    EXPECT_EQ(mgr->pins().num_session_pinned_blocks(), budget_blocks == 0 ? 0 : 2);
    return mgr->pins().num_pinned_blocks();
}

TEST(KVSessionPins, BudgetZeroMeansNoPins) {
    EXPECT_EQ(PinnedAfterCacheControlAndSession(0), 0);
    EXPECT_EQ(PinnedAfterCacheControlAndSession(4), 4);
    EXPECT_EQ(PinnedAfterCacheControlAndSession(3), 2);  // FIFO: cache_control pin released first
}

TEST(KVSessionPins, BudgetZeroKeepsStreamingSinkPins) {
    auto mgr = MakeManager(32);
    mgr->pins().set_pin_budget_blocks(0);
    ASSERT_TRUE(mgr->allocate_blocks(0, 20));
    EXPECT_EQ(mgr->evict_middle_blocks(0, /*n_sink_tokens=*/4, /*n_window_tokens=*/64), 14);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 1);
}

TEST(KVSessionPins, ReleaseIdlePinsKeepsLiveSequencePins) {
    auto mgr = MakeManager(32);
    mgr->set_prefix_caching_enabled(true);
    SessionTurn(mgr.get(), 0, "A", 2, 100, 0);
    ASSERT_TRUE(mgr->allocate_blocks(5, 20));
    EXPECT_EQ(mgr->evict_middle_blocks(5, /*n_sink_tokens=*/4, /*n_window_tokens=*/64), 14);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 3);  // 2 session + 1 sink of live seq 5
    EXPECT_EQ(mgr->release_idle_pins(), 2);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 1);
    EXPECT_EQ(mgr->pins().num_sessions(), 0);
    EXPECT_EQ(mgr->pins().num_session_pinned_blocks(), 0);
}

// 2026-11-30, Flash-Next 209k tokens: turn N's session pin kept turn N+1 (same prefix, near the pool
// size) out of an idle pool until the 600 s TTL. 16-block pool, 4 pinned, turn 2 needs 14 > 12.
TEST(KVSessionPins, PinNeverKeepsAFittingPromptOutOfAnIdlePool) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);
    mgr->pins().set_pin_budget_blocks(4);
    SessionTurn(mgr.get(), 0, "A", 12, 100, 0);
    ASSERT_EQ(mgr->pins().num_pinned_blocks(), 4);
    ASSERT_FALSE(mgr->can_allocate(14));
    Scheduler sched(4);
    sched.set_kv_manager(mgr.get());
    auto turn2 = std::make_shared<Request>();
    turn2->id = 1;
    turn2->input_tokens = Tokens(14, 100);
    turn2->max_tokens = 1;
    turn2->session_id = "A";
    sched.add_request(turn2);
    std::vector<std::shared_ptr<Request>> prefill, decode;
    sched.schedule(prefill, decode);
    ASSERT_EQ(prefill.size(), 1u);
    EXPECT_EQ(mgr->pins().num_sessions(), 0);
}

// 16 blocks, 4 pinned by an idle session, a swapped request needs 13: no live sequence can free the
// rest, so the pins go. With another request running they stay, its end frees blocks.
TEST(KVSessionPins, IdlePinsYieldToASwappedRequestWhenNothingRuns) {
    for (const bool other_runs : {false, true}) {
        auto mgr = MakeManager(16);
        mgr->set_prefix_caching_enabled(true);
        SessionTurn(mgr.get(), 0, "A", 4, 100, 0);
        ASSERT_EQ(mgr->pins().num_pinned_blocks(), 4);
        Scheduler sched(4);
        sched.set_kv_manager(mgr.get());
        sched.set_swap_in(
            [&](Request& r) { return mgr->can_allocate(13) && mgr->allocate_blocks(r.id, 13); });
        std::vector<std::shared_ptr<Request>> reqs, prefill, decode;
        for (int id = 1; id <= (other_runs ? 2 : 1); ++id) {
            reqs.push_back(std::make_shared<Request>());
            reqs.back()->id = id;
            reqs.back()->input_tokens = Tokens(1, 500 * id);
            reqs.back()->max_tokens = 1;
            sched.add_request(reqs.back());
        }
        sched.schedule(prefill, decode);
        ASSERT_EQ(prefill.size(), reqs.size());
        mgr->free_sequence(1);
        reqs[0]->status = RequestStatus::SWAPPED;
        sched.schedule(prefill, decode);
        EXPECT_EQ(sched.swapped_count(), other_runs ? 1 : 0);
        EXPECT_EQ(mgr->pins().num_sessions(), other_runs ? 1 : 0);
    }
}

// Seq 5 reuses session A's 8 pinned blocks, then evicts its middle: a pinned block stays allocated, bound
// and in the table, so A's next turn still hits all 8.
TEST(KVSessionPins, MiddleEvictionLeavesAnotherOwnersPins) {
    auto mgr = MakeManager(32);
    mgr->set_prefix_caching_enabled(true);
    mgr->pins().set_pin_budget_blocks(16);
    SessionTurn(mgr.get(), 0, "A", 8, 100, 0);
    const auto longer = Tokens(20, 100);
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(5, longer), 8);
    mgr->register_block_hashes(5, longer);
    // 20 blocks: sink 0, window 15..19, middle 1..14, of which 1..7 are pinned.
    EXPECT_EQ(mgr->evict_middle_blocks(5, /*n_sink_tokens=*/4, /*n_window_tokens=*/64), 7);
    EXPECT_GE(mgr->block_table(5)[7], 0);
    EXPECT_EQ(mgr->block_table(5)[8], -1);
    mgr->free_sequence(5);
    EXPECT_EQ(mgr->allocate_blocks_with_prefix(6, Tokens(8, 100)), 8);
}

// A hole ends the chain: its hash must not be bound to block -1, where no later sequence could bind it.
TEST(KVSessionPins, AnEvictedMiddleLeavesTheTranscriptCacheable) {
    auto mgr = MakeManager(64);
    mgr->set_prefix_caching_enabled(true);
    const auto text = Tokens(20, 100);
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(0, text), 0);
    ASSERT_EQ(mgr->evict_middle_blocks(0, /*n_sink_tokens=*/4, /*n_window_tokens=*/64), 14);
    mgr->register_block_hashes(0, text);
    mgr->free_sequence(0);
    EXPECT_EQ(SessionTurn(mgr.get(), 1, nullptr, 20, 100, 1), 1);  // the sink block
    EXPECT_EQ(SessionTurn(mgr.get(), 2, nullptr, 20, 100, 2), 20);
}

// The budget is a share of the pool, never of what set_pin_budget_blocks held before; 0 = no pins.
TEST(KVSessionPins, BudgetPercentIsTakenOfThePool) {
    for (const auto& [pct, pinned] : std::vector<std::pair<int, int>>{{0, 0}, {1, 1}, {25, 4}, {100, 8}}) {
        auto mgr = MakeManager(16);
        mgr->set_prefix_caching_enabled(true);
        mgr->set_pin_budget_pct(pct);
        mgr->pins().set_pin_budget_blocks(2);  // stale: as computed for an 8-block commit
        SessionTurn(mgr.get(), 0, "A", 8, 100, 0);
        EXPECT_EQ(mgr->pins().num_pinned_blocks(), pinned) << pct << " %";
    }
}

}  // namespace
}  // namespace imp
