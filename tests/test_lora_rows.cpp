// lora_delta_rows (compute/lora_rows.h) against a double-precision CPU reference: vector path (K, ldx
// multiples of 8), scalar path (odd K, odd ldx), rows 1 / 9 / 32, ranks 16 / 64. The gathered
// mixed-adapter pair (roadmap row 129) against lora_delta_rows per row and the host twin.
#include <gtest/gtest.h>
#include "compute/lora_rows.h"
#include "compute/lora_rows_ref.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

// Mixed-adapter batches (roadmap row 129): lora_delta_rows_gathered over rows of three adapters (ranks 16,
// 8 and one without this projection) and base rows. Each adapted row must carry the bits lora_delta_rows
// gives it alone with its adapter (a single-adapter batch is byte-identical to the pre-row-129 path), base
// and absent-pair rows keep their bits, and every value sits within one fp16 ulp of the host twin.
// rows, K, ldx pad, N
class LoraGathered : public ::testing::TestWithParam<std::tuple<int, int, int, int>> {};

std::vector<uint16_t> bits(const std::vector<half>& v) {
    std::vector<uint16_t> out(v.size());
    std::memcpy(out.data(), v.data(), v.size() * sizeof(half));
    return out;
}

TEST_P(LoraGathered, RowsMatchTheirAdapterAloneBitForBit) {
    const auto [rows, K, pad, N] = GetParam();
    const int ldx = K + pad, ldy = N + 3;
    const int r0 = 16, r1 = 8, max_r = 16;
    const auto A0 = rnd_half(static_cast<size_t>(r0) * K, 0.05f, 21);
    const auto B0 = rnd_half(static_cast<size_t>(N) * r0, 0.05f, 22);
    const auto A1 = rnd_half(static_cast<size_t>(r1) * K, 0.05f, 23);
    const auto B1 = rnd_half(static_cast<size_t>(N) * r1, 0.05f, 24);
    const auto x = rnd_half(static_cast<size_t>(rows) * ldx, 1.0f, 25);
    const auto y0 = rnd_half(static_cast<size_t>(rows) * ldy, 0.5f, 26);
    half *dA0 = dev(A0), *dB0 = dev(B0), *dA1 = dev(A1), *dB1 = dev(B1), *dx = dev(x), *dy = dev(y0);
    const float s0 = 2.0f, s1 = 0.5f;
    const std::vector<LoraSlotPair> table{{dA0, dB0, r0, s0}, {dA1, dB1, r1, s1}, {}};
    std::vector<int> slot(static_cast<size_t>(rows));
    for (int i = 0; i < rows; ++i)  // adapter 0 / 1, absent pair (slot 2), base (-1)
        slot[static_cast<size_t>(i)] = (i % 5 == 4) ? -1 : (i % 4 == 3 ? 2 : i % 2);
    LoraSlotPair* dtab = dev(table);
    int* dslot = dev(slot);
    float* dt = nullptr;
    ASSERT_EQ(cudaMalloc(&dt, sizeof(float) * rows * max_r), cudaSuccess);

    LoraGatherArgs g;
    g.table = dtab, g.row_slot = dslot, g.K = K, g.N = N, g.max_r = max_r;
    g.x = dx, g.ldx = ldx, g.y = dy, g.ldy = ldy, g.rows = rows, g.t = dt;
    lora_delta_rows_gathered(g, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<half> y(y0.size());
    ASSERT_EQ(cudaMemcpy(y.data(), dy, y.size() * sizeof(half), cudaMemcpyDeviceToHost), cudaSuccess);

    // Reference 1: each adapted row through lora_delta_rows alone (rows = 1), same strides.
    int bit_diff = 0;
    for (int i = 0; i < rows; ++i) {
        const int s = slot[static_cast<size_t>(i)];
        const auto row0 = y0.begin() + (static_cast<ptrdiff_t>(i) * ldy);
        std::vector<half> alone(row0, row0 + ldy);
        if (s == 0 || s == 1) {
            half* drow = dev(alone);
            LoraRowsArgs a;
            a.A = s == 0 ? dA0 : dA1, a.B = s == 0 ? dB0 : dB1, a.r = s == 0 ? r0 : r1, a.K = K, a.N = N;
            a.scale = s == 0 ? s0 : s1;
            a.x = dx + (static_cast<size_t>(i) * ldx), a.ldx = ldx, a.y = drow, a.ldy = ldy, a.rows = 1,
            a.t = dt;
            lora_delta_rows(a, nullptr);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(alone.data(), drow, alone.size() * sizeof(half), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            cudaFree(drow);
        }
        const auto rowg = y.begin() + (static_cast<ptrdiff_t>(i) * ldy);
        const std::vector<uint16_t> want = bits(alone), got = bits(std::vector<half>(rowg, rowg + ldy));
        for (int c = 0; c < ldy; ++c)
            if (want[static_cast<size_t>(c)] != got[static_cast<size_t>(c)] && ++bit_diff <= 5)
                ADD_FAILURE() << "row " << i << " (slot " << s << ") col " << c
                              << " differs from its adapter alone";
    }
    EXPECT_EQ(bit_diff, 0);

    // Reference 2: the host twin (compute/lora_rows_ref.h), within one fp16 ulp.
    const auto hA0 = bits(A0), hB0 = bits(B0), hA1 = bits(A1), hB1 = bits(B1), hx = bits(x);
    auto hy = bits(y0);
    const std::vector<LoraSlotPairHost> htab{{hA0.data(), hB0.data(), r0, s0},
                                             {hA1.data(), hB1.data(), r1, s1},
                                             {}};
    lora_gather_rows_host(htab, slot, K, N, hx.data(), ldx, hy.data(), ldy);
    const auto gy = bits(y);
    int far = 0, exact = 0;
    for (size_t o = 0; o < gy.size(); ++o) {
        const int d = std::abs(static_cast<int>(gy[o]) - static_cast<int>(hy[o]));
        exact += d == 0 ? 1 : 0;
        far += d > 1 ? 1 : 0;
    }
    EXPECT_EQ(far, 0);
    std::printf("[ gathered ] rows %d K %d N %d: %d of %zu values bit-equal to the host twin\n", rows, K, N,
                exact, gy.size());
    cudaFree(dA0), cudaFree(dB0), cudaFree(dA1), cudaFree(dB1), cudaFree(dx), cudaFree(dy), cudaFree(dt);
    cudaFree(dtab), cudaFree(dslot);
}

INSTANTIATE_TEST_SUITE_P(Shapes, LoraGathered,
                         ::testing::Values(std::make_tuple(1, 4096, 0, 4096),
                                           std::make_tuple(16, 4096, 0, 12288),
                                           std::make_tuple(32, 1003, 0, 700),
                                           std::make_tuple(9, 5120, 3, 300),
                                           std::make_tuple(300, 2048, 0, 1024)));

}  // namespace
}  // namespace imp
