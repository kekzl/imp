// Weight-upload reserve and the batch it fits (memory/upload_reserve.h, #2393). CPU-only.

#include <gtest/gtest.h>

#include "memory/upload_reserve.h"

#include <cmath>
#include <string>

using namespace imp;

namespace {

constexpr size_t kMiB = 1024ull * 1024;

size_t mib(double v) { return static_cast<size_t>(std::llround(v * static_cast<double>(kMiB))); }

// Qwen3.8-27B-NVFP4, max_seq_len 131072, NVFP4 KV, BF16 state (the #2393 load log):
// workspace 948.62 + safety 256 + snapshot 256; KV capped at total/5 = 6515.89; 79.5 MiB per slot.
UploadReserve qwen38_reserve() {
    UploadReserve r;
    r.fixed_bytes = mib(948.62) + mib(256) + mib(256);
    r.kv_bytes_per_seq = mib(2304);  // 8192 blocks x 16 attn layers x 18432 B
    r.kv_cap_bytes = mib(6515.89);
    r.state_bytes_per_slot = mib(79.5);
    return r;
}

// Budget-view free at upload start: 30691 MiB raw minus the arena's uncommitted 1999.5 MiB.
constexpr double kFreeMiB = 30691.0 - (2095.5 - 96.0);
// Pass-1 weights: 15612.8 MiB at the refusal in layer 59, plus layers 59-63 (estimate).
constexpr double kWeightsMiB = 16640.0;

}  // namespace

TEST(UploadReserve, ReproducesTheLoggedReserveAt64Slots) {
    // "Expert upload reserve: 13064.51 MiB (workspace=948.62, kv=6515.89, ...)"
    const UploadReserve r = qwen38_reserve();
    EXPECT_NEAR(upload_reserve_bytes(r, 64) / double(kMiB), 13064.51, 0.01);
    EXPECT_NEAR(upload_reserve_kv_bytes(r, 64) / double(kMiB), 6515.89, 0.01);
    // Below the KV cap a slot also costs its KV share.
    EXPECT_EQ(upload_reserve_kv_bytes(r, 1), mib(2304));
}

TEST(UploadReserve, Qwen38At64SlotsKeepsTheBatchByTrimmingKv) {
    const UploadReserve r = qwen38_reserve();
    const size_t free_bytes = mib(kFreeMiB), weights = mib(kWeightsMiB);
    ASSERT_GT(weights + upload_reserve_bytes(r, 64), free_bytes) << "the #2393 abort: 64 slots do not fit";
    EXPECT_EQ(upload_fitting_batch(r, 64, free_bytes, weights), 64);
    // KV gives up 6515.89 -> 5502.88 MiB, the rest of free beside weights + state.
    EXPECT_EQ(weights + upload_fit_reserve_bytes(r, 64, free_bytes, weights), free_bytes);
    EXPECT_NE(upload_kv_trim_message(r, 64, free_bytes, weights).find("trimmed 6516 -> 5503 MiB"),
              std::string::npos);
}

TEST(UploadReserve, ClampKeepsTheKvFloorOfOneSequence) {
    const UploadReserve r = qwen38_reserve();
    const size_t free_bytes = mib(kFreeMiB), weights = mib(kWeightsMiB);
    // 1460.62 + 79.5 b + 2304 + 16640 <= 28691.5 -> b <= 104.
    const int fit = upload_fitting_batch(r, 128, free_bytes, weights);
    EXPECT_EQ(fit, 104);
    // KV keeps the floor plus what is left short of one more slot.
    const size_t kv = upload_fit_reserve_bytes(r, fit, free_bytes, weights) -
                      (upload_reserve_bytes(r, fit) - upload_reserve_kv_bytes(r, fit));
    EXPECT_GE(kv, upload_reserve_kv_floor(r));
    EXPECT_LT(kv, upload_reserve_kv_floor(r) + r.state_bytes_per_slot);
    EXPECT_GT(weights + upload_fit_reserve_bytes(r, fit + 1, free_bytes, weights), free_bytes);
}

TEST(UploadReserve, Qwen38Q4KMAt32SlotsIsNotClampedFor39MiB) {
    // "clamped 32 -> 31: 19822 MiB weights + 10190 MiB reserve at 32 slots exceed 29973 MiB free"
    UploadReserve r = qwen38_reserve();
    r.fixed_bytes = mib(1130.0);
    const size_t free_bytes = mib(29973), weights = mib(19822);
    ASSERT_GT(weights + upload_reserve_bytes(r, 32), free_bytes);
    EXPECT_EQ(upload_fitting_batch(r, 32, free_bytes, weights), 32);
    EXPECT_NE(upload_kv_trim_message(r, 32, free_bytes, weights).find("trimmed 6516 -> 6477 MiB"),
              std::string::npos);
    EXPECT_TRUE(upload_kv_trim_message(r, 32, free_bytes + mib(64), weights).empty()) << "fits untrimmed";
}

TEST(UploadReserve, AFittingBatchIsKept) {
    const UploadReserve r = qwen38_reserve();
    const size_t free_bytes = mib(kFreeMiB), weights = mib(kWeightsMiB);
    EXPECT_EQ(upload_fitting_batch(r, 32, free_bytes, weights), 32);
    EXPECT_EQ(upload_fitting_batch(r, 51, free_bytes, weights), 51);
    EXPECT_EQ(upload_fitting_batch(r, 1, free_bytes, weights), 1);
}

TEST(UploadReserve, ZeroWhenOneSlotDoesNotFit) {
    const UploadReserve r = qwen38_reserve();
    const size_t weights = mib(kWeightsMiB);
    EXPECT_EQ(upload_fitting_batch(r, 64, weights + upload_reserve_bytes(r, 1) - 1, weights), 0);
    EXPECT_EQ(upload_fitting_batch(r, 64, weights + upload_reserve_bytes(r, 1), weights), 1);
}

TEST(UploadReserve, ClampMessageNamesConfiguredFittedAndPerSlotCost) {
    const UploadReserve r = qwen38_reserve();
    const std::string m = upload_batch_clamp_message(r, 128, 104, mib(kFreeMiB), mib(kWeightsMiB));
    EXPECT_NE(m.find("clamped 128 -> 104"), std::string::npos) << m;
    EXPECT_NE(m.find("79.5 MiB SSM/GDN state"), std::string::npos) << m;
    EXPECT_NE(m.find("13941 MiB reserve at 128 slots"), std::string::npos) << m;
    EXPECT_NE(m.find("KV reserve 2304 MiB"), std::string::npos) << m;
    EXPECT_NE(m.find("runtime.max_batch_size=104"), std::string::npos) << m;
}

namespace {

// Qwen3.8-27B-NVFP4-QAD, runtime.deterministic (FP32 GDN state), max_seq_len 262144, NVFP4 KV (B-144):
// "11902.00 MiB (workspace=562.89, kv=6433.61)" at 29 slots, "11135.99 (554.38, 6433.61)" at 24.
UploadReserve qad_deterministic_reserve() {
    UploadReserve r;
    r.fixed_bytes = mib(562.89) + mib(256) + mib(256);
    r.kv_bytes_per_seq = mib(4096);  // 262144 tokens x 16384 B
    r.kv_cap_bytes = mib(6433.61);
    r.state_bytes_per_slot = mib(151.5);
    return r;
}

}  // namespace

TEST(UploadReserve, Qwen38QadMtpHeadIsChargedBeforeTheBatchFit) {
    const UploadReserve r = qad_deterministic_reserve();
    EXPECT_NEAR(upload_reserve_bytes(r, 29) / double(kMiB), 11902.0, 0.01);
    const size_t weights = mib(15046), head = mib(810);
    const size_t free_bytes = weights + mib(12479);  // 12479 MiB free beside the weights at the head check
    // Head after the fit: 29 slots keep their full reserve and the head is refused (810 + 11902 > 12479).
    ASSERT_EQ(upload_fitting_batch(r, 29, free_bytes, weights), 29);
    ASSERT_GT(head + upload_fit_reserve_bytes(r, 29, free_bytes, weights), free_bytes - weights);
    // A dense model's head joins Pass 1: checked against the batch-1 reserve, then counted by the fit.
    ASSERT_TRUE(mtp_head_joins_pass1(0));
    EXPECT_LE(head + upload_reserve_bytes(r, 1), free_bytes - weights);
    EXPECT_EQ(upload_fitting_batch(r, 29, free_bytes, weights + head), 29);
    EXPECT_EQ(weights + head + upload_fit_reserve_bytes(r, 29, free_bytes, weights + head), free_bytes);
    EXPECT_NE(upload_kv_trim_message(r, 29, free_bytes, weights + head).find("trimmed 6434 -> 6201 MiB"),
              std::string::npos);
}

TEST(UploadReserve, MoeMtpHeadFollowsTheDeviceExperts) {
    EXPECT_FALSE(mtp_head_joins_pass1(256));
    EXPECT_TRUE(mtp_head_joins_pass1(0));
}

// Qwen4-35B-A3B-NVFP4 + DFlash2 on 32 GB at max_seq_len 8192: 16.88 GiB of experts fit 21.74 GiB minus 10 %
// and the 627.62 MiB reserve, then the drafter (1143 MiB) left the KV pool 313 MiB, below the allocator
// headroom.
TEST(UploadReserve, BlockDrafterMovesQwen4ExpertsToTheHost) {
    const size_t free_bytes = mib(21.74 * 1024), experts = mib(16.88 * 1024), base = mib(627.62);
    const size_t budget = free_bytes - (free_bytes / 10);
    ASSERT_GT(budget - base, experts) << "without the drafter they stay on the card";
    const size_t drafter = drafter_reserve_bytes(790326352, 248320ull * 2048, mib(33.9), 7, mib(1287));
    EXPECT_GT(drafter, mib(1143 + 271 + 1287)) << "covers what the load log shows it taking";
    EXPECT_LT(budget - base - drafter, experts);
}
