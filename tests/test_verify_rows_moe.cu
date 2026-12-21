// Spec-verify rows of the MoE block's FP16 GEMVs, one weight pass each, every row bitwise equal to the decode
// step's M = 1 launch: gemv_gate_fp32_rows (router, K / 64 in {32, 36, 42} register path, else per-row) vs
// gemv_gate_fp32, and gemv_fp16_rows (F16 shared expert) vs gemm() at M = 1 (gemv_fp16_kernel).
// Mutant: the reference reads row 0 for the last row.

#include "compute/gemm.h"
#include "core/tensor.h"

#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>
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

// Exponents spread over 2^-12..2^3: FP32 sums of the products round, so a changed add order shows.
std::vector<half> rnd(size_t n, uint32_t seed, float scale) {
    std::vector<half> v(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t h = mix(static_cast<uint32_t>(i) * 2654435761u + seed);
        const float mant = 1.0f + (static_cast<float>(h & 1023u) / 1024.0f);
        const float mag = std::ldexp(mant, static_cast<int>((h >> 10) % 16u) - 12);
        v[i] = __float2half(scale * (((h >> 31) != 0u) ? -mag : mag));
    }
    return v;
}

template <class T>
T* upload(const std::vector<T>& h) {
    T* d = nullptr;
    EXPECT_EQ(cudaMalloc(&d, h.size() * sizeof(T)), cudaSuccess);
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}

template <class T>
size_t count_diff(const T* d_a, const T* d_b, size_t n) {
    std::vector<T> a(n), b(n);
    cudaMemcpy(a.data(), d_a, n * sizeof(T), cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), d_b, n * sizeof(T), cudaMemcpyDeviceToHost);
    size_t diff = 0;
    for (size_t i = 0; i < n; ++i)
        diff += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return diff;
}

// Router: n rows of gemv_gate_fp32_rows vs n gemv_gate_fp32 calls.
size_t router_diff(int M, int K, int rows, bool mutate) {
    half* d_w = upload(rnd(static_cast<size_t>(M) * K, 17u, 0.25f));
    half* d_x = upload(rnd(static_cast<size_t>(rows) * K, 91u, 2.0f));
    float *d_y = nullptr, *d_ref = nullptr;
    EXPECT_EQ(cudaMalloc(&d_y, static_cast<size_t>(rows) * M * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_ref, static_cast<size_t>(rows) * M * sizeof(float)), cudaSuccess);
    for (int r = 0; r < rows; ++r) {
        const int xr = (mutate && r == rows - 1) ? 0 : r;
        gemv_gate_fp32(d_w, d_x + (static_cast<int64_t>(xr) * K), d_ref + (static_cast<int64_t>(r) * M), M,
                       K);
    }
    gemv_gate_fp32_rows(d_w, d_x, d_y, rows, M, K);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const size_t diff = count_diff(d_y, d_ref, static_cast<size_t>(rows) * M);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_ref);
    return diff;
}

// Shared expert: gemv_fp16_rows vs gemm() on one row (its M = 1 GEMV).
size_t fp16_diff(int M, int K, int rows, bool mutate) {
    half* d_w = upload(rnd(static_cast<size_t>(M) * K, 5u, 0.1f));
    half* d_x = upload(rnd(static_cast<size_t>(rows) * K, 33u, 2.0f));
    half *d_y = nullptr, *d_ref = nullptr;
    EXPECT_EQ(cudaMalloc(&d_y, static_cast<size_t>(rows) * M * sizeof(half)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_ref, static_cast<size_t>(rows) * M * sizeof(half)), cudaSuccess);
    const int64_t ws[2] = {M, K}, xs[2] = {1, K}, ys[2] = {1, M};
    const Tensor w(d_w, QType::F16, 2, ws, true);
    for (int r = 0; r < rows; ++r) {
        const int xr = (mutate && r == rows - 1) ? 0 : r;
        const Tensor x(d_x + (static_cast<int64_t>(xr) * K), QType::F16, 2, xs, true);
        Tensor y(d_ref + (static_cast<int64_t>(r) * M), QType::F16, 2, ys, true);
        gemm(x, w, y, 1.0f, 0.0f, nullptr);
    }
    EXPECT_TRUE(gemv_fp16_rows(d_w, d_x, d_y, M, K, rows, nullptr));
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const size_t diff = count_diff(reinterpret_cast<const uint16_t*>(d_y),
                                   reinterpret_cast<const uint16_t*>(d_ref), static_cast<size_t>(rows) * M);
    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_ref);
    return diff;
}

struct Case {
    int M, K;
};

class VerifyRowsRouter : public ::testing::TestWithParam<Case> {
protected:
    void SetUp() override {
        if (!gpu_available())
            GTEST_SKIP() << "no GPU";
    }
};

TEST_P(VerifyRowsRouter, EveryRowEqualsTheM1GateGemvBitwise) {
    const Case c = GetParam();
    for (int rows = 2; rows <= 4; ++rows)
        EXPECT_EQ(router_diff(c.M, c.K, rows, false), 0u) << "M=" << c.M << " K=" << c.K << " rows=" << rows;
}

TEST_P(VerifyRowsRouter, MutantShiftedRowDiffers) {
    const Case c = GetParam();
    EXPECT_GT(router_diff(c.M, c.K, 3, true), 0u);
}

// K / 64 = 32, 36, 42 (register kernel) and 16 (per-row fallback).
INSTANTIATE_TEST_SUITE_P(Shapes, VerifyRowsRouter,
                         ::testing::Values(Case{256, 2048}, Case{512, 2304}, Case{128, 2688},
                                           Case{256, 1024}));

class VerifyRowsSharedExpert : public ::testing::TestWithParam<Case> {
protected:
    void SetUp() override {
        if (!gpu_available())
            GTEST_SKIP() << "no GPU";
    }
};

TEST_P(VerifyRowsSharedExpert, EveryRowEqualsTheM1GemmBitwise) {
    const Case c = GetParam();
    for (int rows = 2; rows <= 4; ++rows)
        EXPECT_EQ(fp16_diff(c.M, c.K, rows, false), 0u) << "M=" << c.M << " K=" << c.K << " rows=" << rows;
}

TEST_P(VerifyRowsSharedExpert, MutantShiftedRowDiffers) {
    const Case c = GetParam();
    EXPECT_GT(fp16_diff(c.M, c.K, 3, true), 0u);
}

// Qwen4-35B-A3B gate/up and down, and K % 16 = 8 (the 8-half remainder path).
INSTANTIATE_TEST_SUITE_P(Shapes, VerifyRowsSharedExpert,
                         ::testing::Values(Case{512, 2048}, Case{2048, 512}, Case{1000, 2056},
                                           Case{300, 1032}));

// Gate and up of the shared expert in one launch vs gemm() per weight and row; mutate = up fed the gate
// weight.
size_t fp16_pair_diff(int M, int K, int rows, bool mutate) {
    const size_t wn = static_cast<size_t>(M) * K, yn = static_cast<size_t>(rows) * M;
    half* d_w[2] = {upload(rnd(wn, 5u, 0.1f)), upload(rnd(wn, 6u, 0.1f))};
    half* d_x = upload(rnd(static_cast<size_t>(rows) * K, 33u, 2.0f));
    half *d_y = nullptr, *d_ref = nullptr;
    EXPECT_EQ(cudaMalloc(&d_y, 2 * yn * sizeof(half)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_ref, 2 * yn * sizeof(half)), cudaSuccess);
    const int64_t ws[2] = {M, K}, xs[2] = {1, K}, ys[2] = {1, M};
    for (int s = 0; s < 2; ++s) {
        const Tensor w(d_w[s], QType::F16, 2, ws, true);
        for (int r = 0; r < rows; ++r) {
            const Tensor x(d_x + (static_cast<int64_t>(r) * K), QType::F16, 2, xs, true);
            Tensor y(d_ref + (s * yn) + (static_cast<int64_t>(r) * M), QType::F16, 2, ys, true);
            gemm(x, w, y, 1.0f, 0.0f, nullptr);
        }
    }
    EXPECT_TRUE(gemv_fp16_pair_rows(d_w[0], d_w[mutate ? 0 : 1], d_x, d_y, d_y + yn, M, K, rows, nullptr));
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const size_t diff = count_diff(reinterpret_cast<const uint16_t*>(d_y),
                                   reinterpret_cast<const uint16_t*>(d_ref), 2 * yn);
    cudaFree(d_w[0]);
    cudaFree(d_w[1]);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_ref);
    return diff;
}

TEST_P(VerifyRowsSharedExpert, PairLaunchEqualsTwoGemmsBitwise) {
    const Case c = GetParam();
    for (int rows = 1; rows <= 4; ++rows)
        EXPECT_EQ(fp16_pair_diff(c.M, c.K, rows, false), 0u)
            << "M=" << c.M << " K=" << c.K << " rows=" << rows;
    EXPECT_GT(fp16_pair_diff(c.M, c.K, 3, true), 0u);
}

TEST(VerifyRowsSharedExpertRange, RefusesOneAndFiveRows) {
    EXPECT_FALSE(gemv_fp16_rows(nullptr, nullptr, nullptr, 8, 16, 1, nullptr));
    EXPECT_FALSE(gemv_fp16_rows(nullptr, nullptr, nullptr, 8, 16, 5, nullptr));
    EXPECT_FALSE(gemv_fp16_pair_rows(nullptr, nullptr, nullptr, nullptr, nullptr, 8, 16, 5, nullptr));
}

}  // namespace
}  // namespace imp
