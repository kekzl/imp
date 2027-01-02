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

// 32 slots, windows charged for 8: the context gets what the other 24 would have held, the id space keeps
// them.
TEST(FlexSlots, ThePlanChargesTheWindowsOfThePlannedSlotsOnly) {
    PlanInput in;
    in.model.n_layers = in.model.n_kv_layers = 52;
    in.model.weight_bytes = 18000ull << 20;
    in.limits.max_batch_size = 32;
    in.limits.max_seq_len = 262144;
    in.limits.kv_block_size = 16;
    in.limits.kv_block_bytes_per_layer = 16384;
    in.budget_bytes = 32000ull << 20;
    in.features.n_swa_layers = 39;
    in.features.swa_live_tokens = 2240;
    in.features.swa_shared_tokens = 1920;
    const PlanResult all = plan_memory(in);
    in.features.swa_planned_seqs = 8;
    const PlanResult lazy = plan_memory(in);
    ASSERT_TRUE(all.ok);
    ASSERT_TRUE(lazy.ok);
    EXPECT_EQ(all.plan.kv.swa_blocks, all.plan.kv.swa_cap_blocks);
    EXPECT_EQ(lazy.plan.kv.swa_cap_blocks, all.plan.kv.swa_cap_blocks);
    EXPECT_EQ(lazy.plan.kv.swa_blocks, swa_window_blocks(2240, 1920, 16, 8));
    EXPECT_LT(lazy.plan.kv.swa_bytes, all.plan.kv.swa_bytes);
    EXPECT_GT(lazy.plan.kv.blocks, all.plan.kv.blocks);
    in.limits.max_batch_size = 4;
    EXPECT_EQ(plan_memory(in).plan.kv.swa_blocks, swa_window_blocks(2240, 1920, 16, 4))
        << "never above the batch";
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
