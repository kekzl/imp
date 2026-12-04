#include <gtest/gtest.h>

#include "model/mtp_head.h"

#include <cstdint>
#include <vector>

namespace imp {
namespace {

// mtp_upload_peak_bytes decides whether the MTP head is uploaded at all. Upload is 272
// allocations on a per-expert checkpoint; running out partway strands everything already
// uploaded until process exit. Under-estimating here is what lets that happen.

// A stand-in expert weight. The estimator reads shape and the non-null data
// pointer only, so no device memory is involved.
Tensor fake_expert(int64_t rows, int64_t cols) {
    static int placeholder = 0;
    const int64_t shape[4] = {rows, cols, 0, 0};
    return Tensor(&placeholder, QType::F16, 2, shape, /*on_device=*/true);
}

TEST(MtpUploadBudgetTest, PackedLayoutCostsTheFileSize) {
    MtpHead head;
    head.info.file_bytes = 1608ull * 1024 * 1024;

    // No per-expert tensors: nothing is restacked, so nothing is copied twice.
    EXPECT_TRUE(head.experts_up.empty());
    EXPECT_EQ(mtp_upload_peak_bytes(head), head.info.file_bytes);
}

TEST(MtpUploadBudgetTest, PerExpertLayoutAddsBothSlabsAndPoolGrowth) {
    // Nemotron-3.5-Lightning-30B: 128 experts, hidden 2688, d_ff_e 1856.
    constexpr int64_t kExperts = 128, kHidden = 2688, kDffE = 1856;
    MtpHead head;
    head.info.file_bytes = 2550ull * 1024 * 1024;
    for (int64_t e = 0; e < kExperts; e++) {
        head.experts_up.push_back(fake_expert(kDffE, kHidden));
        head.experts_down.push_back(fake_expert(kHidden, kDffE));
    }

    // Both slabs, plus one more for the pool growth the first large request
    // triggers. Probed phase by phase on this checkpoint: 2424 MiB went for the
    // first 1218 MiB slab and 1216 MiB for the second.
    const size_t slab = static_cast<size_t>(kExperts) * kDffE * kHidden * 2;
    EXPECT_EQ(mtp_upload_peak_bytes(head), head.info.file_bytes + 3 * slab);

    // Which lands within 4 MiB of the 6200 MiB the load was measured taking.
    const size_t measured = 6200ull * 1024 * 1024;
    const size_t est = mtp_upload_peak_bytes(head);
    const size_t off = est > measured ? est - measured : measured - est;
    EXPECT_LT(off, 16ull * 1024 * 1024)
        << "estimate " << est / (1024 * 1024) << " MiB against 6200 MiB measured";

    // And it must not be reachable by the file size alone, or a per-expert head
    // gets waved through and strands its allocations partway.
    EXPECT_GT(est, 2 * head.info.file_bytes);
}

TEST(MtpUploadBudgetTest, UnuploadedExpertsAreNotCounted) {
    // Before the upload runs, the per-expert tensors carry host pointers or
    // none at all. Counting a slab for those would refuse heads that fit.
    MtpHead head;
    head.info.file_bytes = 1000;
    const int64_t shape[4] = {16, 16, 0, 0};
    head.experts_up.push_back(Tensor(nullptr, QType::F16, 2, shape, /*on_device=*/false));
    head.experts_down.push_back(Tensor(nullptr, QType::F16, 2, shape, /*on_device=*/false));

    EXPECT_EQ(mtp_upload_peak_bytes(head), 1000u);
}

TEST(MtpUploadBudgetTest, Qwen4PackedBf16ExpertsCostFp8) {
    // Qwen4-35B-A3B: 256 experts, gate_up [256, 1024, 2048] + down [256, 2048, 512] BF16 in a 31-tensor head.
    static uint8_t placeholder = 0;
    const int64_t r[2] = {256, 2048}, gu[3] = {256, 1024, 2048}, dn[3] = {256, 2048, 512};
    MtpHead head;
    head.layout = MtpLayout::Qwen4Exp;
    head.router = Tensor(&placeholder, QType::BF16, 2, r, /*on_device=*/false);
    head.experts_gate_up_packed = Tensor(&placeholder, QType::BF16, 3, gu, /*on_device=*/false);
    head.experts_down_packed = Tensor(&placeholder, QType::BF16, 3, dn, /*on_device=*/false);
    constexpr size_t kWeights = 805306368;  // 256 x 3 x 512 x 2048
    constexpr size_t kRest = 115ull << 20;  // the 29 non-expert tensors
    head.info.file_bytes = kRest + (2 * kWeights);
    // E4M3 bytes + one FP32 scale per 128 x 128 tile (196608 B), the BF16 stacks not counted.
    EXPECT_EQ(mtp_upload_peak_bytes(head), kRest + kWeights + 196608);
    head.layout = MtpLayout::Qwen;  // the Qwen3.6 packed head uploads FP16: the file size stands
    EXPECT_EQ(mtp_upload_peak_bytes(head), head.info.file_bytes);
}

}  // namespace
}  // namespace imp
