// Flex recurrent slots (docs/internals/MEMORY.md): the plan split and the scheduler side. CPU only:
// an accounting KV cache, no device. The SSMState ledger half is in test_memory_allocators.cpp.

#include <gtest/gtest.h>

#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/plan.h"
#include "runtime/request.h"
#include "runtime/scheduler.h"

#include <memory>
#include <vector>

namespace imp {
namespace {

// A lazy state pool keeps every slot whose state fits; the plan charges 8 and the rest are flex slots.
TEST(FlexSlots, ALazyPoolKeepsTheOtherSlotsAsFlex) {
    constexpr auto eq = [](LongContextSlots s, int batch, int flex) {
        return s.batch == batch && s.flex == flex;
    };
    EXPECT_TRUE(eq(long_context_slots(32, 32, true), 32, 24));
    EXPECT_TRUE(eq(long_context_slots(25, 32, true), 25, 17)) << "state for 25 slots fits";
    EXPECT_TRUE(eq(long_context_slots(32, 32, false), 8, 0)) << "a fixed pool allocates what it has";
    EXPECT_TRUE(eq(long_context_slots(3, 32, true), 3, 0)) << "fewer than 8 fit: all planned";
    EXPECT_TRUE(eq(long_context_slots(32, 2, true), 2, 0)) << "the cap bounds it";
    EXPECT_TRUE(eq(long_context_slots(0, 32, true), 0, 0));
}

// A request left short of KV blocks sets kv_starved() (the gate then commits no flex slot) and asks
// for the free flex slots back; the flag clears once the request is seated.
TEST(FlexSlots, KvShortRequestReclaimsAndStarvesTheGate) {
    auto cache = KVCache::for_accounting(
        /*n_layers=*/2, /*n_kv_heads=*/4, /*head_dim=*/64, QType::F16, /*max_blocks=*/8);
    auto mgr = std::make_unique<KVCacheManager>(std::move(cache));
    Scheduler sched(16);
    sched.set_kv_manager(mgr.get());
    int reclaims = 0;
    sched.set_flex_reclaim([&] {
        ++reclaims;
        return Scheduler::FlexReclaim{.freed = 0, .held = 1};
    });

    const auto make = [&](int id) {
        auto req = std::make_shared<Request>();
        req->id = id;
        req->input_tokens.resize(64, id);  // 4 blocks + 2 for max_tokens: one fits a pool of 8
        req->max_tokens = 16;
        sched.add_request(req);
        return req;
    };
    auto a = make(0);
    auto b = make(1);
    std::vector<std::shared_ptr<Request>> prefill, decode;
    sched.schedule(prefill, decode);
    EXPECT_EQ(reclaims, 2) << "once with nothing running, once for the request left short";
    ASSERT_EQ(prefill.size(), 1u);
    EXPECT_TRUE(sched.kv_starved());
    EXPECT_EQ(b->status, RequestStatus::PENDING);

    a->status = RequestStatus::FINISHED;
    mgr->free_sequence(a->id);
    prefill.clear();
    sched.schedule(prefill, decode);
    EXPECT_EQ(prefill.size(), 1u) << "seated once the blocks came back";
    EXPECT_FALSE(sched.kv_starved());
}

}  // namespace
}  // namespace imp
