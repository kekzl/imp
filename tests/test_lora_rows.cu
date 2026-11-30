// lora_delta_rows (compute/lora_rows.h) against a double-precision CPU reference: vector path (K, ldx
// multiples of 8), scalar path (odd K, odd ldx), rows 1 / 9 / 32, ranks 16 / 64.
#include <gtest/gtest.h>
#include "compute/lora_rows.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <random>
#include <tuple>
#include <vector>

namespace imp {
namespace {

std::vector<half> rnd_half(size_t n, float scale, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<half> v(n);
    for (half& x : v)
        x = __float2half(d(g));
    return v;
}

template <class T>
T* dev(const std::vector<T>& v) {
    T* p = nullptr;
    EXPECT_EQ(cudaMalloc(&p, v.size() * sizeof(T)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
    return p;
}

// rows, r, K, ldx pad, N
class LoraRows : public ::testing::TestWithParam<std::tuple<int, int, int, int, int>> {};

TEST_P(LoraRows, MatchesDoubleReference) {
    const auto [rows, r, K, pad, N] = GetParam();
    const int ldx = K + pad, ldy = N + 3;
    const float scale = 2.0f;
    const auto A = rnd_half(static_cast<size_t>(r) * K, 0.05f, 1);
    const auto B = rnd_half(static_cast<size_t>(N) * r, 0.05f, 2);
    const auto x = rnd_half(static_cast<size_t>(rows) * ldx, 1.0f, 3);
    const auto y0 = rnd_half(static_cast<size_t>(rows) * ldy, 0.5f, 4);
    half *dA = dev(A), *dB = dev(B), *dx = dev(x), *dy = dev(y0);
    float* dt = nullptr;
    ASSERT_EQ(cudaMalloc(&dt, sizeof(float) * rows * r), cudaSuccess);

    LoraRowsArgs a;
    a.A = dA, a.B = dB, a.r = r, a.K = K, a.N = N, a.scale = scale;
    a.x = dx, a.ldx = ldx, a.y = dy, a.ldy = ldy, a.rows = rows, a.t = dt;
    lora_delta_rows(a, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<half> y(y0.size());
    ASSERT_EQ(cudaMemcpy(y.data(), dy, y.size() * sizeof(half), cudaMemcpyDeviceToHost), cudaSuccess);

    int bad = 0;
    for (int i = 0; i < rows; ++i) {
        std::vector<double> t(r, 0.0);
        for (int j = 0; j < r; ++j)
            for (int k = 0; k < K; ++k)
                t[j] += static_cast<double>(__half2float(A[(static_cast<size_t>(j) * K) + k])) *
                        __half2float(x[(static_cast<size_t>(i) * ldx) + k]);
        for (int c = 0; c < ldy; ++c) {
            const size_t o = (static_cast<size_t>(i) * ldy) + c;
            double want = __half2float(y0[o]);
            if (c < N)
                for (int j = 0; j < r; ++j)
                    want += scale * t[j] * __half2float(B[(static_cast<size_t>(c) * r) + j]);
            const double got = __half2float(y[o]);
            if (std::abs(got - want) > 2e-3 + (2e-3 * std::abs(want)) && ++bad <= 5)
                ADD_FAILURE() << "row " << i << " col " << c << ": got " << got << " want " << want;
        }
    }
    EXPECT_EQ(bad, 0);
    cudaFree(dA), cudaFree(dB), cudaFree(dx), cudaFree(dy), cudaFree(dt);
}

INSTANTIATE_TEST_SUITE_P(
    Shapes, LoraRows,
    ::testing::Values(std::make_tuple(1, 16, 5120, 0, 6144), std::make_tuple(1, 16, 17408, 0, 5120),
                      std::make_tuple(9, 16, 6144, 8, 1032), std::make_tuple(32, 64, 4096, 0, 512),
                      std::make_tuple(1, 16, 1003, 0, 700), std::make_tuple(9, 16, 5120, 3, 300)));

}  // namespace
}  // namespace imp
