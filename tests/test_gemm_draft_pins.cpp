// GemmDraftPins: the MTP draft head's cuBLASLt picks do not choose the model's algo for a shared (M bucket,
// K, N).

#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <random>
#include <vector>

#include "compute/gemm.h"
#include "core/tensor.h"

namespace imp {
namespace {

// Shared-expert shape of Qwen4-35B-A3B: rows 256 and 193 share a bucket and get different heuristic picks.
constexpr int kK = 2048, kN = 512, kDraftM = 256, kModelM = 193;

class GemmDraftPinsTest : public ::testing::Test {
protected:
    void SetUp() override {
        std::mt19937 rng(7);
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<half> a(static_cast<size_t>(kDraftM) * kK), b(static_cast<size_t>(kN) * kK);
        for (half& v : a)
            v = __float2half(dist(rng));
        for (half& v : b)
            v = __float2half(dist(rng));
        ASSERT_EQ(cudaMalloc(&d_a_, a.size() * sizeof(half)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_b_, b.size() * sizeof(half)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_c_, static_cast<size_t>(kDraftM) * kN * sizeof(half)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_a_, a.data(), a.size() * sizeof(half), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(d_b_, b.data(), b.size() * sizeof(half), cudaMemcpyHostToDevice), cudaSuccess);
    }
    void TearDown() override {
        cudaFree(d_a_);
        cudaFree(d_b_);
        cudaFree(d_c_);
    }

    std::vector<uint16_t> run(int m) {
        const int64_t sa[] = {m, kK}, sb[] = {kN, kK}, sc[] = {m, kN};
        Tensor a(d_a_, QType::F16, 2, sa, true), b(d_b_, QType::F16, 2, sb, true);
        Tensor c(d_c_, QType::F16, 2, sc, true);
        gemm(a, b, c, 1.0f, 0.0f, nullptr);
        std::vector<uint16_t> out(static_cast<size_t>(m) * kN);
        EXPECT_EQ(cudaMemcpy(out.data(), d_c_, out.size() * sizeof(half), cudaMemcpyDeviceToHost),
                  cudaSuccess);
        return out;
    }
    static void fresh_cache() {
        gemm_cleanup();
        gemm_init();
    }

    void *d_a_ = nullptr, *d_b_ = nullptr, *d_c_ = nullptr;
};

TEST_F(GemmDraftPinsTest, DraftRowsDoNotPickTheModelsAlgo) {
    fresh_cache();
    const auto alone = run(kModelM);

    fresh_cache();
    {
        const GemmDraftPins pins;
        (void)run(kDraftM);
    }
    EXPECT_EQ(run(kModelM), alone);

    // Control: without the scope the 256-row pick serves the 193 rows and moves their bits.
    fresh_cache();
    (void)run(kDraftM);
    EXPECT_NE(run(kModelM), alone) << "both row counts pick one algo here: choose another shape";
    fresh_cache();
}

}  // namespace
}  // namespace imp
