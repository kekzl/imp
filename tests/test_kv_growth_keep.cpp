#include <gtest/gtest.h>
#include "memory/kv_pool_growth.h"

#include <cstddef>

using namespace imp;

// KV growth leaves the prefill gather the auto context promised: Qwen4-35B-A3B, 8 slots, grew 50962 -> 53295
// blocks into the 260 MiB gather, a lazy SSM slot then missed 23 MiB for 5 min.
TEST(KvGrowthKeep, GrowthLeavesThePromisedGatherFree) {
    constexpr size_t MiB = 1ull << 20;
    const size_t per_block = 92160;  // Qwen4 KV block, NVFP4 + scales
    EXPECT_EQ(growth_affordable_blocks(50000, 267 * MiB, 0, per_block), 50000 + (267 * MiB / per_block));
    EXPECT_EQ(growth_affordable_blocks(50000, 267 * MiB, 260 * MiB, per_block),
              50000 + (7 * MiB / per_block));
    EXPECT_EQ(growth_affordable_blocks(50000, 200 * MiB, 260 * MiB, per_block), 50000u) << "never below base";
    EXPECT_EQ(growth_affordable_blocks(50000, 200 * MiB, 0, 0), 50000u);
}
