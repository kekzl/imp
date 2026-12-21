// gemv_fp8_residual_rows (GDN out-projection of 2-4 spec-verify rows, one weight pass): every row equals its
// own gemv_fp8_residual launch (the decode step's M = 1 epilogue: one rounding of dot + h) bitwise at
// M x K 2048 x 4096 (Qwen4-35B-A3B ssm_out) and 1000 x 2064. Mutant: the reference reads row 0 for the last
// row.

#include "quant/fp8_gemv_fold.h"

#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace imp {
namespace {

bool gpu_available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

uint32_t mix(uint32_t s) {
    s ^= s >> 13;
    s *= 0x5bd1e995u;
    s ^= s >> 15;
    return s;
}

half rnd_half(uint32_t i) { return __float2half((static_cast<float>(mix(i) >> 8) / 16777216.0f) - 0.5f); }

// Rows 2..4 of the residual-rows kernel against per-row gemv_fp8_residual; returns the differing halves.
size_t diff_vs_single(int M, int K, int rows, bool mutate) {
    std::vector<uint8_t> h_w(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_w.size(); ++i) {
        uint8_t b = static_cast<uint8_t>(mix(static_cast<uint32_t>(i) * 2654435761u + 7u) >> 9);
        if ((b & 0x7F) == 0x7F)
            b &= 0xFE;  // no E4M3 NaN
        h_w[i] = b;
    }
    std::vector<float> h_s(M);
    for (int i = 0; i < M; ++i)
        h_s[i] = 1e-3f * static_cast<float>(1 + (mix(static_cast<uint32_t>(i) + 3u) % 89));
    std::vector<half> h_x(static_cast<size_t>(rows) * K), h_h(static_cast<size_t>(rows) * M);
    for (size_t i = 0; i < h_x.size(); ++i)
        h_x[i] = rnd_half(static_cast<uint32_t>(i) + 101u);
    for (size_t i = 0; i < h_h.size(); ++i)
        h_h[i] = rnd_half(static_cast<uint32_t>(i) + 7001u);

    uint8_t* d_w = nullptr;
    float* d_s = nullptr;
    half *d_x = nullptr, *d_rows = nullptr, *d_ref = nullptr;
    EXPECT_EQ(cudaMalloc(&d_w, h_w.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_s, M * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_x, h_x.size() * sizeof(half)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_rows, h_h.size() * sizeof(half)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_ref, h_h.size() * sizeof(half)), cudaSuccess);
    cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, h_s.data(), M * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rows, h_h.data(), h_h.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ref, h_h.data(), h_h.size() * sizeof(half), cudaMemcpyHostToDevice);

    for (int r = 0; r < rows; ++r) {
        const int xr = (mutate && r == rows - 1) ? 0 : r;
        gemv_fp8_residual(d_w, 1.0f, d_s, d_x + (static_cast<int64_t>(xr) * K),
                          d_ref + (static_cast<int64_t>(r) * M), M, K, NvFP4NormFoldOut{}, nullptr);
    }
    EXPECT_TRUE(gemv_fp8_residual_rows(d_w, 1.0f, d_s, d_x, d_rows, M, K, rows, nullptr));
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> a(h_h.size()), b(h_h.size());
    cudaMemcpy(a.data(), d_rows, a.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), d_ref, b.size() * 2, cudaMemcpyDeviceToHost);
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i)
        diff += a[i] != b[i];
    cudaFree(d_w);
    cudaFree(d_s);
    cudaFree(d_x);
    cudaFree(d_rows);
    cudaFree(d_ref);
    return diff;
}

struct Case {
    int M, K;
};

class VerifyRowsGdnOut : public ::testing::TestWithParam<Case> {
protected:
    void SetUp() override {
        if (!gpu_available())
            GTEST_SKIP() << "no GPU";
    }
};

TEST_P(VerifyRowsGdnOut, EveryRowEqualsTheM1ResidualGemvBitwise) {
    const Case c = GetParam();
    for (int rows = 2; rows <= 4; ++rows)
        EXPECT_EQ(diff_vs_single(c.M, c.K, rows, false), 0u)
            << "M=" << c.M << " K=" << c.K << " rows=" << rows;
}

TEST_P(VerifyRowsGdnOut, MutantShiftedRowDiffers) {
    const Case c = GetParam();
    EXPECT_GT(diff_vs_single(c.M, c.K, 3, true), 0u);
}

INSTANTIATE_TEST_SUITE_P(Shapes, VerifyRowsGdnOut, ::testing::Values(Case{2048, 4096}, Case{1000, 2064}));

TEST(VerifyRowsGdnOutRange, RefusesOneAndFiveRows) {
    EXPECT_FALSE(gemv_fp8_residual_rows(nullptr, 1.0f, nullptr, nullptr, nullptr, 8, 16, 1, nullptr));
    EXPECT_FALSE(gemv_fp8_residual_rows(nullptr, 1.0f, nullptr, nullptr, nullptr, 8, 16, 5, nullptr));
}

}  // namespace
}  // namespace imp
