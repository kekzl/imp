// #2486: KV admission by expected decode length, SWAPPED requests come back before new ones.

#include <gtest/gtest.h>

#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "runtime/cfg_guidance.h"
#include "runtime/decode_length_estimate.h"
#include "runtime/request.h"
#include "runtime/scheduler.h"

#include <memory>
#include <vector>

namespace imp {
namespace {

std::unique_ptr<KVCacheManager> make_mgr(int blocks) {
    return std::make_unique<KVCacheManager>(KVCache::for_accounting(2, 4, 64, QType::F16, blocks));
}

std::shared_ptr<Request> make_req(int id, int prompt, int max_tokens) {
    auto r = std::make_shared<Request>();
    r->id = id;
    r->input_tokens.resize(static_cast<size_t>(prompt), id + 1);
    r->max_tokens = max_tokens;
    return r;
}

TEST(KvAdmission, EstimateIsTheP90OfFinishedOutputsWithFloorAndWarmup) {
    DecodeLengthEstimate e;
    EXPECT_EQ(e.tokens(), DecodeLengthEstimate::kInitialTokens);
    for (int i = 1; i <= 10; ++i)
        e.record(i * 100);        // 100..1000
    EXPECT_EQ(e.tokens(), 1000);  // index 9 of 10 sorted
    DecodeLengthEstimate small;
    for (int i = 0; i < DecodeLengthEstimate::kMinSamples; ++i)
        small.record(10);
    EXPECT_EQ(small.tokens(), DecodeLengthEstimate::kFloorTokens);
    EXPECT_EQ(admission_decode_tokens(-1, 8192, e), 8192);
    EXPECT_EQ(admission_decode_tokens(0, 8192, e), 1000);
    EXPECT_EQ(admission_decode_tokens(0, 300, e), 300);
    EXPECT_EQ(admission_decode_tokens(512, 8192, e), 512);
}

// 32 requests, 32-token prompts, max_tokens 8192 (server default), 2000-block pool.
TEST(KvAdmission, ExpectedLengthAdmitsMoreThanMaxTokens) {
    for (const int mode : {-1, 0}) {
        auto mgr = make_mgr(2000);
        Scheduler sched(64);
        sched.set_kv_manager(mgr.get());
        sched.set_admission_decode_mode(mode);
        for (int i = 0; i < 32; ++i)
            sched.add_request(make_req(i, 32, 8192));
        std::vector<std::shared_ptr<Request>> prefill, decode;
        sched.schedule(prefill, decode);
        // mode -1: 2 + (8192/16 + 1) = 515 blocks each, 3 x 515 = 1545 <= 2000 < 4 x 515.
        // mode 0: 2 + (1024/16 + 1) = 67 blocks each, 29 x 67 = 1943 <= 2000 < 30 x 67.
        EXPECT_EQ(prefill.size(), mode < 0 ? 3u : 29u) << "mode " << mode;
    }
}

// imp-server's default max_tokens is the remaining context; plan_tokens keeps admission at the old
// 8192 plan, so no-swap pools (mode -1: SWA, StreamingLLM) admit as many requests as before.
TEST(KvAdmission, RemainingContextDefaultPlansWithPlanTokens) {
    EXPECT_EQ(planning_max_tokens(131040, 8192, 0), 8192);
    EXPECT_EQ(planning_max_tokens(131040, 8192, 8191), 8192);
    EXPECT_EQ(planning_max_tokens(131040, 8192, 8192), 16384) << "the horizon grows with the output";
    EXPECT_EQ(planning_max_tokens(10000, 8192, 9000), 10000) << "never above max_tokens";
    EXPECT_EQ(planning_max_tokens(5000, 0, 0), 5000);
    for (const bool planned : {false, true}) {
        auto mgr = make_mgr(2000);
        Scheduler sched(64);
        sched.set_kv_manager(mgr.get());
        sched.set_admission_decode_mode(-1);
        for (int i = 0; i < 32; ++i) {
            auto r = make_req(i, 32, 131040);
            r->plan_tokens = planned ? 8192 : 0;
            sched.add_request(r);
        }
        std::vector<std::shared_ptr<Request>> prefill, decode;
        sched.schedule(prefill, decode);
        // planned: 515 blocks each as with max_tokens 8192, 3 fit; unplanned: one request holds the pool.
        EXPECT_EQ(prefill.size(), planned ? 3u : 1u) << "planned " << planned;
    }
}

TEST(KvAdmission, SwappedRequestComesBackFirstAndHoldsTheQueue) {
    auto mgr = make_mgr(64);
    Scheduler sched(16);
    sched.set_kv_manager(mgr.get());
    sched.set_admission_decode_mode(0);
    bool allow = false;
    int swap_ins = 0;
    sched.set_swap_in([&](Request& r) {
        if (!allow || !mgr->allocate_blocks(r.id, 4))
            return false;
        ++swap_ins;
        return true;
    });

    auto swapped = make_req(0, 32, 64);
    sched.add_request(swapped);
    std::vector<std::shared_ptr<Request>> prefill, decode;
    sched.schedule(prefill, decode);
    ASSERT_EQ(prefill.size(), 1u);
    // The engine moved its KV to host (kv_pressure/kv_pressure_swap.cpp) and freed the blocks.
    mgr->free_sequence(swapped->id);
    swapped->status = RequestStatus::SWAPPED;

    auto fresh = make_req(1, 32, 64);
    sched.add_request(fresh);
    sched.schedule(prefill, decode);
    EXPECT_TRUE(prefill.empty()) << "a new request must not take the blocks a swapped one waits for";
    EXPECT_TRUE(decode.empty());
    EXPECT_EQ(sched.swapped_count(), 1);

    allow = true;
    sched.schedule(prefill, decode);
    EXPECT_EQ(swap_ins, 1);
    EXPECT_EQ(swapped->status, RequestStatus::DECODING);
    ASSERT_EQ(decode.size(), 1u);
    EXPECT_EQ(decode[0], swapped);
    ASSERT_EQ(prefill.size(), 1u);
    EXPECT_EQ(prefill[0], fresh);
    EXPECT_GT(mgr->outstanding_reserved_blocks(), 0) << "swap-in re-sets the decode reservation";
}

// A guidance pair (cfg_scale) as Engine admits it: the shadow first, the owner once it prefilled.
struct Pair {
    std::shared_ptr<Request> owner, shadow;
    Pair(int id, int prompt, int max_tokens)
        : owner(make_req(id, prompt, max_tokens)), shadow(make_req(id + 1, prompt, max_tokens + 8)) {
        owner->cfg = std::make_shared<CfgState>();
        owner->cfg->shadow = shadow;
        shadow->cfg = std::make_shared<CfgState>();
        shadow->cfg->owner = owner;
    }
};

struct PairSched {
    std::unique_ptr<KVCacheManager> mgr;
    Scheduler sched;
    std::vector<std::shared_ptr<Request>> prefill, decode;
    PairSched(int blocks, int seats) : mgr(make_mgr(blocks)), sched(seats) {
        sched.set_kv_manager(mgr.get());
        sched.set_admission_decode_mode(-1);
    }
    // One round; what it admits has prefilled when it returns.
    size_t round() {
        sched.schedule(prefill, decode);
        for (const auto& r : prefill) {
            r->prefill_offset = static_cast<int>(r->input_tokens.size());
            r->status = RequestStatus::DECODING;
        }
        return prefill.size();
    }
};

// 48 blocks, 900 tokens to generate: the shadow reserved the pool and its owner waited for good.
TEST(KvAdmission, AParkedShadowDoesNotKeepItsOwnerOut) {
    PairSched s(48, 4);
    Pair p(0, 32, 900);
    s.sched.add_request(p.shadow);
    ASSERT_EQ(s.round(), 1u);
    EXPECT_EQ(s.mgr->outstanding_reserved_blocks(), 0) << "a parked shadow holds its prompt only";
    s.sched.add_request(p.owner);
    EXPECT_EQ(s.round(), 1u);
    EXPECT_EQ(p.owner->status, RequestStatus::DECODING);
    EXPECT_GT(s.mgr->outstanding_reserved_blocks(), 0);
}

// Two pairs, two seats: two shadows took both and no owner got in.
TEST(KvAdmission, AShadowTakesTheSeatOfItsOwnerToo) {
    PairSched s(2000, 2);
    Pair a(0, 32, 64), b(2, 32, 64);
    s.sched.add_request(a.shadow);
    s.sched.add_request(b.shadow);
    ASSERT_EQ(s.round(), 1u);
    s.sched.add_request(make_req(9, 16, 64));
    EXPECT_EQ(s.round(), 0u) << "the free seat belongs to the first owner";
    s.sched.add_request(a.owner);
    EXPECT_EQ(s.round(), 1u);
    EXPECT_EQ(a.owner->status, RequestStatus::DECODING);
}

// The owner's prompt does not fit beside its shadow's: the shadow is asked to end, then the owner fits.
TEST(KvAdmission, AParkedShadowYieldsWhenNothingElseCanRun) {
    PairSched s(16, 4);
    Pair p(0, 160, 16);  // 10 blocks each
    s.sched.add_request(p.shadow);
    ASSERT_EQ(s.round(), 1u);
    s.sched.add_request(p.owner);
    for (int i = 0; i < 200 && !p.shadow->cfg->yield; ++i)
        ASSERT_EQ(s.round(), 0u);
    ASSERT_TRUE(p.shadow->cfg->yield);
    s.mgr->free_sequence(p.shadow->id);  // RequestSteering::cfg_tick -> RequestTeardown::finish
    p.shadow->status = RequestStatus::FINISHED;
    EXPECT_EQ(s.round(), 1u);
    EXPECT_EQ(p.owner->status, RequestStatus::DECODING);
}

TEST(KvAdmission, FinishedRequestsFeedTheEstimate) {
    auto mgr = make_mgr(4000);
    Scheduler sched(64);
    sched.set_kv_manager(mgr.get());
    sched.set_admission_decode_mode(0);
    std::vector<std::shared_ptr<Request>> reqs, prefill, decode;
    for (int i = 0; i < DecodeLengthEstimate::kMinSamples; ++i) {
        reqs.push_back(make_req(i, 16, 8192));
        sched.add_request(reqs.back());
    }
    sched.schedule(prefill, decode);
    for (auto& r : reqs) {
        r->output_tokens.assign(400, 7);
        r->status = RequestStatus::FINISHED;
        mgr->free_sequence(r->id);
    }
    sched.schedule(prefill, decode);
    EXPECT_EQ(sched.decode_estimate().samples(), DecodeLengthEstimate::kMinSamples);
    EXPECT_EQ(sched.reserve_decode_tokens(*make_req(99, 16, 8192)), 400);
}

TEST(KvAdmission, GrowthIsAwaitedOnlyInsideTheWindow) {
    const auto now = std::chrono::steady_clock::now();
    Request r;
    EXPECT_FALSE(Scheduler::kv_growth_awaited(r, now)) << "never left short";
    r.kv_short_since = now - std::chrono::milliseconds(Scheduler::kKvGrowWaitMs - 1);
    EXPECT_TRUE(Scheduler::kv_growth_awaited(r, now));
    r.kv_short_since = now - std::chrono::milliseconds(Scheduler::kKvGrowWaitMs);
    EXPECT_FALSE(Scheduler::kv_growth_awaited(r, now));
}

}  // namespace
}  // namespace imp
