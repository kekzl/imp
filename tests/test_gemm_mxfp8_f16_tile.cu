// gemm_mxfp8_f16_tile (W decoded inside the tile) against gemm_f16_tile on the FP16 matrix the tile's stages
// must hold, e4m3 * 2^(e - bias): same bits and k order, so the outputs match bit for bit.

#include "compute/gemm_f16_tile.h"
#include "compute/gemm_mxfp8_f16_tile.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

float e4m3(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e != 0 ? std::ldexp(static_cast<float>(8 + m), e - 10)
                           : std::ldexp(static_cast<float>(m), -9);
    return (b & 0x80) != 0 ? -v : v;
}

struct Case {
    int M, N, K;
    float alpha, beta;
};

class GemmMxfp8TileTest : public ::testing::TestWithParam<Case> {};

template <class T>
T* device(const std::vector<T>& v) {
    void* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, v.size() * sizeof(T)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
    return static_cast<T*>(p);
}

}  // namespace

TEST_P(GemmMxfp8TileTest, BitEqualToF16TileOnTheDecodedWeight) {
    const auto [M, N, K, alpha, beta] = GetParam();
    std::mt19937 rng(17u + M + N + K);
    std::vector<uint8_t> w(static_cast<size_t>(N) * K), ex(static_cast<size_t>(N) * (K / 32));
    for (auto& b : w) {
        b = static_cast<uint8_t>(rng());
        if ((b & 0x7F) == 0x7F)
            b ^= 1;  // NaN codes never occur in a checkpoint
    }
    for (auto& e : ex)
        e = static_cast<uint8_t>(112 + (rng() % 9));
    const int max_exp = *std::ranges::max_element(ex), bias = max_exp - 6;
    std::vector<half> w16(w.size()), a(static_cast<size_t>(M) * K), d(static_cast<size_t>(M) * N);
    for (size_t i = 0; i < w.size(); ++i)
        w16[i] = __float2half(std::ldexp(e4m3(w[i]), ex[i / 32] - bias));
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (auto& x : a)
        x = __float2half(u(rng));
    for (auto& x : d)
        x = __float2half(u(rng));
    half *da = device(a), *dw16 = device(w16), *ref = device(d), *own = device(d);
    uint8_t *dw = device(w), *dex = device(ex);
    cudaStream_t s = nullptr;
    ASSERT_EQ(cudaStreamCreate(&s), cudaSuccess);
    ASSERT_TRUE(imp::gemm_f16_tile(da, dw16, ref, M, N, K, std::ldexp(alpha, bias - 127), beta, false, s));
    ASSERT_TRUE(imp::gemm_mxfp8_f16_tile(da, dw, dex, max_exp, own, M, N, K, alpha, beta, false, s));
    ASSERT_EQ(cudaStreamSynchronize(s), cudaSuccess);
    std::vector<uint16_t> x(d.size()), y(d.size());
    ASSERT_EQ(cudaMemcpy(x.data(), ref, x.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(y.data(), own, y.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    size_t differ = 0, nonzero = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        differ += x[i] != y[i] ? 1 : 0;
        nonzero += (x[i] & 0x7FFF) != 0 ? 1 : 0;
    }
    std::printf("[mxfp8 tile] M=%d N=%d K=%d beta=%.0f: %zu differ, %zu nonzero\n", M, N, K, beta, differ,
                nonzero);
    EXPECT_EQ(differ, 0u);
    EXPECT_GT(nonzero, x.size() / 2);
    // A refusal launches nothing.
    EXPECT_FALSE(imp::gemm_mxfp8_f16_tile(da, dw, dex, max_exp, own, M, N, K - 32, alpha, beta, false, s));
    for (void* p : {static_cast<void*>(da), static_cast<void*>(dw16), static_cast<void*>(ref),
                    static_cast<void*>(own), static_cast<void*>(dw), static_cast<void*>(dex)})
        cudaFree(p);
    (void)cudaStreamDestroy(s);
}

INSTANTIATE_TEST_SUITE_P(MuseShapes, GemmMxfp8TileTest,
                         ::testing::Values(Case{300, 1536, 1536, 1.0f, 1.0f},
                                           Case{4, 1536, 1536, 0.0625f, 0.0f},
                                           Case{1632, 1536, 8960, 0.0625f, 0.0f},
                                           Case{129, 136, 64, 1.0f, 0.0f}));
