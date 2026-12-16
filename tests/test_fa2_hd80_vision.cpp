// FA2 at head width 80 (Qwen3-VL-family vision towers: head_dim 72 zero-padded to 80, non-causal, f32_acc)
// vs an fp64 reference, in both tile bands fa2_choose picks: Bq=64 twoslot (< sm_count CTAs) and Bq=128.
// Without f32_acc the width is declined: no f16-accumulated instance exists for it.

#include "compute/attention_fmha_sm120.h"
#include "core/tensor.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace imp {
namespace {

constexpr int kWidth = 80;
constexpr int kHeadDim = 72;
// q.k in [-648, 648], scaled logits std ~3: sharp enough that f16-accumulated QK^T leaves the tolerance.
constexpr float kQkAmp = 3.0f;

bool gpu_available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

// [tokens][heads][80], columns 72..79 zero (what launch_qwen3vl_split_qkv_rope writes).
std::vector<half> padded_rand(int tokens, int heads, uint32_t seed, float amp) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> u(-amp, amp);
    std::vector<half> v(static_cast<size_t>(tokens) * heads * kWidth, __float2half(0.0f));
    for (size_t i = 0; i < v.size(); ++i)
        if (static_cast<int>(i % kWidth) < kHeadDim)
            v[i] = __float2half(u(g));
    return v;
}

// Largest |got - ref| / max(1, |ref|) over the 72 real columns; the 8 pad columns must stay 0.
double max_rel_err(const std::vector<half>& q, const std::vector<half>& k, const std::vector<half>& v,
                   const std::vector<half>& o, int tokens, int heads, float scale, double* pad_max) {
    auto at = [&](const std::vector<half>& x, int t, int h, int d) {
        return static_cast<double>(__half2float(x[((static_cast<size_t>(t) * heads) + h) * kWidth + d]));
    };
    double worst = 0.0;
    *pad_max = 0.0;
    std::vector<double> s(static_cast<size_t>(tokens));
    for (int h = 0; h < heads; ++h) {
        for (int i = 0; i < tokens; ++i) {
            double m = -1e300;
            for (int j = 0; j < tokens; ++j) {
                double dot = 0.0;
                for (int d = 0; d < kHeadDim; ++d)
                    dot += at(q, i, h, d) * at(k, j, h, d);
                s[static_cast<size_t>(j)] = dot * scale;
                m = std::max(m, s[static_cast<size_t>(j)]);
            }
            double l = 0.0;
            for (double& x : s) {
                x = std::exp(x - m);
                l += x;
            }
            for (int d = 0; d < kWidth; ++d) {
                const double got = at(o, i, h, d);
                if (d >= kHeadDim) {
                    *pad_max = std::max(*pad_max, std::fabs(got));
                    continue;
                }
                double ref = 0.0;
                for (int j = 0; j < tokens; ++j)
                    ref += s[static_cast<size_t>(j)] * at(v, j, h, d);
                ref /= l;
                worst = std::max(worst, std::fabs(got - ref) / std::max(1.0, std::fabs(ref)));
            }
        }
    }
    return worst;
}

struct Run {
    bool ran = false;
    std::vector<half> q, k, v, o;
};

Run run_fa2(int tokens, int heads, bool f32_acc) {
    Run r;
    r.q = padded_rand(tokens, heads, 1, kQkAmp);
    r.k = padded_rand(tokens, heads, 2, kQkAmp);
    r.v = padded_rand(tokens, heads, 3, 1.0f);
    r.o.assign(r.q.size(), __float2half(0.0f));
    const size_t bytes = r.q.size() * sizeof(half);
    half *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
    EXPECT_EQ(cudaMalloc(&dq, bytes), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dk, bytes), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dv, bytes), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&dout, bytes), cudaSuccess);
    cudaMemcpy(dq, r.q.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, r.k.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dv, r.v.data(), bytes, cudaMemcpyHostToDevice);
    cudaMemset(dout, 0, bytes);
    const int64_t shape[4] = {1, tokens, heads, kWidth};
    const Tensor Q(dq, QType::F16, 4, shape, true), K(dk, QType::F16, 4, shape, true),
        V(dv, QType::F16, 4, shape, true);
    Tensor O(dout, QType::F16, 4, shape, true);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    r.ran = fmha_sm120_fa2_prefill(Q, K, V, O, scale, /*causal=*/false, 0, 0.0f, nullptr, 0, nullptr, nullptr,
                                   f32_acc);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    cudaMemcpy(r.o.data(), dout, bytes, cudaMemcpyDeviceToHost);
    cudaFree(dq);
    cudaFree(dk);
    cudaFree(dv);
    cudaFree(dout);
    return r;
}

void expect_matches_reference(int tokens, int heads) {
    const Run r = run_fa2(tokens, heads, /*f32_acc=*/true);
    ASSERT_TRUE(r.ran) << "FA2 declined width 80 with f32_acc";
    double pad = 0.0;
    const double err = max_rel_err(r.q, r.k, r.v, r.o, tokens, heads, 1.0f / std::sqrt(72.0f), &pad);
    std::printf("[fa2-hd80] %d tokens x %d heads: max rel err %.3e, pad columns max %.3e\n", tokens, heads,
                err, pad);
    EXPECT_LT(err, 1.5e-3);  // f32: 3.2e-4; f16-accumulated instances: 4.0e-3 / 4.8e-3
    EXPECT_EQ(pad, 0.0);
}

TEST(Fa2Hd80Vision, TwoSlotBandMatchesFp64) {
    if (!gpu_available())
        GTEST_SKIP() << "no CUDA device";
    expect_matches_reference(/*tokens=*/300, /*heads=*/4);  // 3 x 4 = 12 CTAs at Bq=128: the Bq=64 band
}

TEST(Fa2Hd80Vision, Bq128BandMatchesFp64) {
    if (!gpu_available())
        GTEST_SKIP() << "no CUDA device";
    expect_matches_reference(/*tokens=*/1500, /*heads=*/16);  // 12 x 16 = 192 CTAs >= 170 SMs: Bq=128
}

TEST(Fa2Hd80Vision, DeclinedWithoutF32Accumulation) {
    if (!gpu_available())
        GTEST_SKIP() << "no CUDA device";
    EXPECT_FALSE(run_fa2(/*tokens=*/64, /*heads=*/1, /*f32_acc=*/false).ran);
}

}  // namespace
}  // namespace imp
