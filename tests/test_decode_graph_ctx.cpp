// Decode graph re-capture points (#2182): runtime/decode_graph_ctx.h is header-only.
// Two identical requests in one engine must re-capture at the same contexts under
// runtime.deterministic; the default keeps the growth-only high-water mark (#948).
#include "exec/attention/decode_attn_plan.h"
#include "runtime/decode_graph_ctx.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <vector>

using namespace imp;

namespace {

// Contexts at which one request of `n_prompt` + `n_gen` tokens re-captures.
std::vector<int> captures(int& hw, uint64_t& key, int req_id, int n_prompt, int n_gen, bool det) {
    std::vector<int> at;
    const std::array<int, 1> ids{req_id};
    for (int ctx = n_prompt + 1; ctx <= n_prompt + n_gen; ++ctx)
        if (decode_graph_ctx_recapture(hw, key, ctx, decode_graph_batch_key(ids), det))
            at.push_back(ctx);
    return at;
}

}  // namespace

TEST(DecodeGraphCtx, BucketPow2) {
    EXPECT_EQ(decode_graph_bucket_pow2(0), 1);
    EXPECT_EQ(decode_graph_bucket_pow2(1), 1);
    EXPECT_EQ(decode_graph_bucket_pow2(21), 32);
    EXPECT_EQ(decode_graph_bucket_pow2(128), 128);
    EXPECT_EQ(decode_graph_bucket_pow2(129), 256);
}

TEST(DecodeGraphCtx, DeterministicSecondRequestCapturesAtSameContexts) {
    // #2182 shape: 20-token prompt, 127 decode steps, run twice in one engine.
    int hw = 0;
    uint64_t key = 0;
    const std::vector<int> run1 = captures(hw, key, /*req_id=*/1, 20, 127, true);
    const std::vector<int> run2 = captures(hw, key, /*req_id=*/2, 20, 127, true);
    EXPECT_EQ(run1, (std::vector<int>{21, 33, 65, 129}));
    EXPECT_EQ(run1, run2);
}

TEST(DecodeGraphCtx, DefaultKeepsGrowthOnlyHighWater) {
    // Default mode: run 2 never re-captures, it replays run 1's ctx-129 capture (#948 contract).
    int hw = 0;
    uint64_t key = 0;
    EXPECT_EQ(captures(hw, key, 1, 20, 127, false), (std::vector<int>{21, 33, 65, 129}));
    EXPECT_TRUE(captures(hw, key, 2, 20, 127, false).empty());
    EXPECT_EQ(hw, 256);
}

TEST(DecodeGraphCtx, DeterministicSameBatchStaysGrowthOnly) {
    int hw = 0;
    uint64_t key = 0;
    const std::array<int, 2> ids{3, 4};
    const uint64_t k = decode_graph_batch_key(ids);
    EXPECT_TRUE(decode_graph_ctx_recapture(hw, key, 100, k, true));
    EXPECT_FALSE(decode_graph_ctx_recapture(hw, key, 101, k, true));
    EXPECT_FALSE(decode_graph_ctx_recapture(hw, key, 60, k, true));  // shrink: no re-capture
    EXPECT_TRUE(decode_graph_ctx_recapture(hw, key, 129, k, true));
}

TEST(DecodeGraphCtx, BatchKeyDependsOnIdsAndOrder) {
    const std::array<int, 2> a{3, 4}, b{4, 3}, c{3, 5};
    EXPECT_NE(decode_graph_batch_key(a), decode_graph_batch_key(b));
    EXPECT_NE(decode_graph_batch_key(a), decode_graph_batch_key(c));
    EXPECT_EQ(decode_graph_batch_key(a), decode_graph_batch_key(std::array<int, 2>{3, 4}));
}

TEST(DecodeGraphCtx, BatchKeyOfRequestsMatchesIds) {
    struct R {
        int id;
    };
    R r3{3}, r4{4};
    const std::vector<const R*> reqs{&r3, &r4};
    const std::array<int, 2> ids{3, 4};
    EXPECT_EQ(decode_graph_batch_key_of(reqs), decode_graph_batch_key(ids));
}

// Spec-verify attention rows plan like the batch-1 step graph (exec/attention/decode_attn_plan.h).
TEST(DecodeGraphCtx, VerifyRowPlanFollowsTheStepCapture) {
    EXPECT_EQ(decode_attn_row_plan_ctx({}, 300), 300)
        << "no capture: the eager step plans on its live context";
    const DecodeAttnPlan prewarm{.bucket = 1024, .baked_ctx = decode_attn_plan_ctx(1024)};
    EXPECT_EQ(decode_attn_row_plan_ctx(prewarm, 31), 1025);
    EXPECT_EQ(decode_attn_row_plan_ctx(prewarm, 1024), 1025);
    EXPECT_EQ(decode_attn_row_plan_ctx(prewarm, 1025), 1025) << "past the bucket: where decoding re-captures";
    EXPECT_EQ(decode_attn_row_plan_ctx(prewarm, 1500), 1025);
    EXPECT_EQ(decode_attn_row_plan_ctx(prewarm, 3000), 2049);
    for (int c = 1; c <= 8192; ++c)
        EXPECT_EQ(decode_attn_plan_ctx(c), std::max(1025, (decode_graph_bucket_pow2(c) / 2) + 1)) << c;
}

// A chat that crossed 2048 in verifies leaves the plan plain decode leaves (Qwen4, 2024 + 300 tokens, then a
// 1841-token chat: text differed from plain).
TEST(DecodeGraphCtx, VerifyPastTheBucketRaisesThePlanLikeTheStep) {
    const DecodeAttnPlan fresh{.bucket = 2048, .baked_ctx = decode_attn_plan_ctx(2048)};
    EXPECT_EQ(decode_attn_plan_raised(fresh, 2048).baked_ctx, 1025);
    for (int c : {2049, 2324, 4096, 4097, 20000}) {
        const DecodeAttnPlan p = decode_attn_plan_raised(fresh, c);
        int high_water = 2048;
        uint64_t key = 0;
        ASSERT_TRUE(decode_graph_ctx_recapture(high_water, key, c, 1, false));
        EXPECT_EQ(p.bucket, high_water) << c;
        EXPECT_EQ(p.baked_ctx, decode_attn_plan_ctx(high_water)) << c;
    }
    EXPECT_EQ(decode_attn_plan_raised({}, 5000).baked_ctx, 0) << "no capture yet: rows plan on their context";
    EXPECT_EQ(decode_graph_step_ctx({.bucket = 4096, .baked_ctx = 2049}, 0, 46, false), 4096);
    EXPECT_EQ(decode_graph_step_ctx({.bucket = 4096, .baked_ctx = 2049}, 1, 46, false), 46);
    EXPECT_EQ(decode_graph_step_ctx({.bucket = 4096, .baked_ctx = 2049}, 0, 46, true), 46);
}

// The capture bakes its bucket's plan whatever request it runs at: a 56-token chat after a 19k one.
TEST(DecodeGraphCtx, CapturePlanFollowsTheBucketNotTheRequest) {
    // The prewarm reaches batch 1 at 1000 + about 3 tokens per committed slot, on either side of 1024.
    for (int slots = 1; slots <= 32; ++slots)
        EXPECT_EQ(decode_attn_plan_ctx(decode_graph_bucket_pow2(1000 + (3 * slots))), 1025) << slots;
    EXPECT_EQ(decode_attn_plan_ctx(4096), 2049);
    int high_water = 0;
    uint64_t key = 0;
    ASSERT_TRUE(decode_graph_ctx_recapture(high_water, key, 19187, 1, false));
    ASSERT_FALSE(decode_graph_ctx_recapture(high_water, key, 56, 2, false));
    const DecodeAttnPlan p{.bucket = high_water, .baked_ctx = decode_attn_plan_ctx(high_water)};
    EXPECT_EQ(p.baked_ctx, 16385);
    for (int c : {2049, 4097, 6500, 32768, 40000})
        EXPECT_EQ(decode_attn_plan_ctx(decode_graph_bucket_pow2(c)), decode_attn_plan_ctx(c)) << c;
}
