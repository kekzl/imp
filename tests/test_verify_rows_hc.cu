// Gated-residual hc_read of 2-4 spec-verify rows in one launch each (grid y = token row): normed, low, inj
// and the mixed outputs of every row equal that row's own n = 1 hc_read_decode + hc_up_mix_decode bitwise, at
// the Qwen4-35B-A3B shape hc 4, d 2048, lowrank 256, 4 inject rows, with and without inject. Mutant: the
// reference reads row 0 for the last row.

#include "compute/gated_residual.h"
#include "core/tensor.h"

#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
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

// Exponents spread over 2^-12..2^1: FP32 sums of the products round, so a changed add order shows.
half* upload_rnd(size_t n, uint32_t seed, float scale) {
    std::vector<half> v(n);
    for (size_t i = 0; i < n; ++i) {
        const uint32_t h = mix(static_cast<uint32_t>(i) * 2654435761u + seed);
        const float mant = 1.0f + (static_cast<float>(h & 1023u) / 1024.0f);
        const float mag = std::ldexp(mant, static_cast<int>((h >> 10) % 14u) - 12);
        v[i] = __float2half(scale * (((h >> 31) != 0u) ? -mag : mag));
    }
    half* d = nullptr;
    EXPECT_EQ(cudaMalloc(&d, n * sizeof(half)), cudaSuccess);
    cudaMemcpy(d, v.data(), n * sizeof(half), cudaMemcpyHostToDevice);
    return d;
}

half* zeros(size_t n) {
    half* d = nullptr;
    EXPECT_EQ(cudaMalloc(&d, n * sizeof(half)), cudaSuccess);
    cudaMemset(d, 0, n * sizeof(half));
    return d;
}

Tensor view(half* p, int64_t rows, int64_t cols) {
    const int64_t s[2] = {rows, cols};
    return Tensor(p, QType::F16, 2, s, true);
}

size_t diff(const half* a, const half* b, size_t n) {
    std::vector<uint16_t> x(n), y(n);
    cudaMemcpy(x.data(), a, n * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(y.data(), b, n * 2, cudaMemcpyDeviceToHost);
    size_t d = 0;
    for (size_t i = 0; i < n; ++i)
        d += x[i] != y[i];
    return d;
}

// All outputs of the rows launches vs the per-row n = 1 launches; returns the differing halves.
size_t rows_vs_single(int rows, bool with_inject, bool mutate) {
    constexpr int hc = 4, d = 2048, lowrank = 256, K = hc * d;
    const int n_inj = with_inject ? hc : 0;
    half* x = upload_rnd(static_cast<size_t>(rows) * K, 3u, 4.0f);
    half* w = upload_rnd(K, 9u, 0.2f);
    half* down = upload_rnd(static_cast<size_t>(lowrank) * K, 21u, 0.05f);
    half* inject = with_inject ? upload_rnd(static_cast<size_t>(n_inj) * K, 47u, 0.05f) : nullptr;
    half* up = upload_rnd(static_cast<size_t>(K) * lowrank, 63u, 0.1f);
    struct Out {
        half *normed, *low, *inj, *h, *mixed, *no;
    };
    const auto alloc = [&] {
        return Out{zeros(static_cast<size_t>(rows) * K),  zeros(static_cast<size_t>(rows) * lowrank),
                   zeros(static_cast<size_t>(rows) * hc), zeros(static_cast<size_t>(rows) * d),
                   zeros(static_cast<size_t>(rows) * d),  zeros(static_cast<size_t>(rows) * d)};
    };
    Out a = alloc(), b = alloc();
    const Tensor tw = view(w, 1, K), tdown = view(down, lowrank, K), tup = view(up, K, lowrank);
    const Tensor tinj_w = with_inject ? view(inject, n_inj, K) : Tensor{};
    const Tensor* pinj = with_inject ? &tinj_w : nullptr;
    {
        Tensor tx = view(x, rows, K), normed = view(a.normed, rows, K), low = view(a.low, rows, lowrank);
        Tensor inj = view(a.inj, rows, hc), h = view(a.h, rows, d), mixed = view(a.mixed, rows, d);
        Tensor no = view(a.no, rows, d);
        EXPECT_TRUE(hc_read_decode_rows(tx, tw, tdown, pinj, normed, low, inj, hc, d, 1e-6f, nullptr));
        EXPECT_TRUE(hc_up_mix_decode_rows(low, tup, normed, h, hc, d, nullptr, &mixed, &no));
    }
    for (int r = 0; r < rows; ++r) {
        const int xr = (mutate && r == rows - 1) ? 0 : r;
        Tensor tx = view(x + (static_cast<size_t>(xr) * K), 1, K);
        Tensor normed = view(b.normed + (static_cast<size_t>(r) * K), 1, K);
        Tensor low = view(b.low + (static_cast<size_t>(r) * lowrank), 1, lowrank);
        Tensor inj = view(b.inj + (static_cast<size_t>(r) * hc), 1, hc);
        Tensor h = view(b.h + (static_cast<size_t>(r) * d), 1, d);
        Tensor mixed = view(b.mixed + (static_cast<size_t>(r) * d), 1, d);
        Tensor no = view(b.no + (static_cast<size_t>(r) * d), 1, d);
        EXPECT_TRUE(hc_read_decode(tx, tw, tdown, pinj, normed, low, inj, hc, d, 1e-6f, nullptr));
        EXPECT_TRUE(hc_up_mix_decode(low, tup, normed, h, hc, d, nullptr, &mixed, &no));
    }
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    size_t n = diff(a.normed, b.normed, static_cast<size_t>(rows) * K) +
               diff(a.low, b.low, static_cast<size_t>(rows) * lowrank) +
               diff(a.h, b.h, static_cast<size_t>(rows) * d) +
               diff(a.mixed, b.mixed, static_cast<size_t>(rows) * d) +
               diff(a.no, b.no, static_cast<size_t>(rows) * d);
    if (with_inject)
        n += diff(a.inj, b.inj, static_cast<size_t>(rows) * hc);
    for (half* p : {x, w, down, inject, up, a.normed, a.low, a.inj, a.h, a.mixed, a.no, b.normed, b.low,
                    b.inj, b.h, b.mixed, b.no})
        cudaFree(p);
    return n;
}

class VerifyRowsHc : public ::testing::TestWithParam<bool> {
protected:
    void SetUp() override {
        if (!gpu_available())
            GTEST_SKIP() << "no GPU";
    }
};

TEST_P(VerifyRowsHc, EveryRowEqualsItsN1HcReadBitwise) {
    for (int rows = 2; rows <= 4; ++rows)
        EXPECT_EQ(rows_vs_single(rows, GetParam(), false), 0u) << "rows=" << rows;
}

TEST_P(VerifyRowsHc, MutantShiftedRowDiffers) { EXPECT_GT(rows_vs_single(3, GetParam(), true), 0u); }

INSTANTIATE_TEST_SUITE_P(Inject, VerifyRowsHc, ::testing::Bool());

TEST(VerifyRowsHcRange, RefusesOneAndFiveRows) {
    constexpr int hc = 4, d = 64, K = hc * d;
    for (const int rows : {1, 5}) {
        const int64_t xs[2] = {rows, K}, ds[2] = {16, K};
        Tensor x(nullptr, QType::F16, 2, xs, true), w(nullptr, QType::F16, 2, xs, true);
        Tensor down(nullptr, QType::F16, 2, ds, true), normed = x, low = x, inj = x;
        EXPECT_FALSE(hc_read_decode_rows(x, w, down, nullptr, normed, low, inj, hc, d, 1e-6f, nullptr));
        EXPECT_FALSE(hc_up_mix_decode_rows(low, down, normed, x, hc, d, nullptr));
    }
}

}  // namespace
}  // namespace imp
