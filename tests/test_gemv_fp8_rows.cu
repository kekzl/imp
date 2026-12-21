// gemv_fp8_rowscale_rows (spec verify, 2-4 rows, one weight pass): every output row equals a single-row
// gemv_fp8_rowscale launch bitwise at M x K 8192 x 2048, 4096 x 2048, 2048 x 4096 and 1000 x 2064
// (129 16-byte groups over 32 lanes). Mutant: the reference reads row 0 for the last row.

#include "compute/gemm.h"
#include "core/tensor.h"

#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <utility>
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

struct Case {
    int M, K;
};

class GemvFp8Rows : public ::testing::TestWithParam<Case> {
protected:
    void SetUp() override {
        if (!gpu_available())
            GTEST_SKIP() << "no GPU";
    }
};

// Runs rows 2..4 against per-row launches; returns the number of differing halves.
size_t diff_vs_single(int M, int K, int rows, bool mutate, bool sliced = false) {
    std::vector<uint8_t> h_w(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_w.size(); ++i) {
        uint8_t b = static_cast<uint8_t>(mix(static_cast<uint32_t>(i) * 2654435761u + 11u) >> 7);
        if ((b & 0x7F) == 0x7F)
            b &= 0xFE;  // no E4M3 NaN
        h_w[i] = b;
    }
    std::vector<float> h_s(M);
    for (int i = 0; i < M; ++i)
        h_s[i] = 1e-3f * static_cast<float>(1 + (mix(static_cast<uint32_t>(i) + 5u) % 97));
    std::vector<half> h_x(static_cast<size_t>(rows) * K);
    for (size_t i = 0; i < h_x.size(); ++i)
        h_x[i] = __float2half((static_cast<float>(mix(static_cast<uint32_t>(i) + 99u) >> 8) / 16777216.0f) -
                              0.5f);

    uint8_t* d_w = nullptr;
    float* d_s = nullptr;
    half *d_x = nullptr, *d_y = nullptr, *d_ref = nullptr;
    EXPECT_EQ(cudaMalloc(&d_w, h_w.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_s, M * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_x, h_x.size() * sizeof(half)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_y, static_cast<size_t>(rows) * M * sizeof(half)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_ref, static_cast<size_t>(rows) * M * sizeof(half)), cudaSuccess);
    cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, h_s.data(), M * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice);

    const int64_t ws[2] = {M, K};
    const Tensor w(d_w, QType::FP8_E4M3, 2, ws, true);
    for (int r = 0; r < rows; ++r) {
        const int64_t xs[2] = {1, K}, ys[2] = {1, M};
        const Tensor x(d_x + (static_cast<int64_t>((mutate && r == rows - 1) ? 0 : r) * K), QType::F16, 2, xs,
                       true);
        Tensor y(d_ref + (static_cast<int64_t>(r) * M), QType::F16, 2, ys, true);
        gemv_fp8_rowscale(w, x, y, d_s, nullptr);
    }
    if (sliced) {  // slices [rows, w] laid out one after the other in d_y; the reference is cut below
        const int w[kGemvRowSlices] = {M - (M / 3) - 40, M / 3, 24, 16};
        half* y[kGemvRowSlices];
        half* at = d_y;
        for (int s = 0; s < kGemvRowSlices; at += static_cast<int64_t>(rows) * w[s++])
            y[s] = at;
        EXPECT_TRUE(gemv_fp8_rowscale_rows_sliced(d_w, d_s, d_x, y, w, K, rows, nullptr));
        half* d_cut = nullptr;
        EXPECT_EQ(cudaMalloc(&d_cut, static_cast<size_t>(rows) * M * sizeof(half)), cudaSuccess);
        int col = 0;
        for (int s = 0; s < kGemvRowSlices; col += w[s++])
            EXPECT_EQ(cudaMemcpy2D(d_cut + (y[s] - d_y), w[s] * sizeof(half), d_ref + col, M * sizeof(half),
                                   w[s] * sizeof(half), rows, cudaMemcpyDeviceToDevice),
                      cudaSuccess);
        std::swap(d_ref, d_cut);
        cudaFree(d_cut);
    } else {
        EXPECT_TRUE(gemv_fp8_rowscale_rows(d_w, d_s, d_x, d_y, M, K, rows, nullptr));
    }
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> a(static_cast<size_t>(rows) * M), b(a.size());
    cudaMemcpy(a.data(), d_y, a.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), d_ref, b.size() * 2, cudaMemcpyDeviceToHost);
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i)
        diff += a[i] != b[i];
    cudaFree(d_w);
    cudaFree(d_s);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_ref);
    return diff;
}

TEST_P(GemvFp8Rows, EveryRowEqualsTheSingleRowGemvBitwise) {
    const Case c = GetParam();
    for (int rows = 2; rows <= 4; ++rows)
        EXPECT_EQ(diff_vs_single(c.M, c.K, rows, false), 0u)
            << "M=" << c.M << " K=" << c.K << " rows=" << rows;
}

TEST_P(GemvFp8Rows, SlicedOutputEqualsTheCutPlainOutputBitwise) {
    const Case c = GetParam();
    for (int rows = 2; rows <= 4; ++rows)
        EXPECT_EQ(diff_vs_single(c.M, c.K, rows, false, /*sliced=*/true), 0u)
            << "M=" << c.M << " K=" << c.K << " rows=" << rows;
    EXPECT_GT(diff_vs_single(c.M, c.K, 3, true, /*sliced=*/true), 0u);
}

TEST_P(GemvFp8Rows, MutantShiftedRowDiffers) {
    const Case c = GetParam();
    EXPECT_GT(diff_vs_single(c.M, c.K, 3, true), 0u);
}

INSTANTIATE_TEST_SUITE_P(Shapes, GemvFp8Rows,
                         ::testing::Values(Case{8192, 2048}, Case{4096, 2048}, Case{2048, 4096},
                                           Case{1000, 2064}));

TEST(GemvFp8RowsRange, RefusesOneAndFiveRows) {
    EXPECT_FALSE(gemv_fp8_rowscale_rows(nullptr, nullptr, nullptr, nullptr, 8, 16, 1, nullptr));
    EXPECT_FALSE(gemv_fp8_rowscale_rows(nullptr, nullptr, nullptr, nullptr, 8, 16, 5, nullptr));
}

}  // namespace
}  // namespace imp
