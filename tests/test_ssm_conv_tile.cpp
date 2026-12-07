// ssm_conv1d_silu_launch: the tiled kernel (2 channels x 16 tokens per thread) against the per-token
// kernel it replaced (rows_only), memcmp on the FP32 output and both snapshot slabs, single sequence and
// grouped with pool slots.
#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "compute/ssm.h"

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace imp {
namespace {

constexpr int kK = 4;

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) {
        cudaMalloc(&p, count * sizeof(T));
        cudaMemset(p, 0, count * sizeof(T));
    }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    void put(const std::vector<T>& h) {
        cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    }
    std::vector<T> get() const {
        std::vector<T> h(n);
        cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
        return h;
    }
};

std::vector<half> rand_half(size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-scale, scale);
    std::vector<half> v(n);
    for (auto& x : v)
        x = __float2half(d(rng));
    return v;
}

std::vector<float> rand_float(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v)
        x = d(rng);
    return v;
}

struct Outs {
    std::vector<float> out, snap;
};

// n_seq groups of n_tokens rows; slots = pool slot per group (grouped launch) or empty (single sequence,
// conv_state = slot 0). snap_n < 0: no snapshot.
Outs run(int n_tokens, int channels, int n_seq, bool grouped, bool bias, int snap_n, int real_n,
         bool rows_only) {
    const size_t rows = static_cast<size_t>(n_seq) * n_tokens;
    const int n_slots = n_seq + 2;
    Dev<half> x(rows * channels), w(static_cast<size_t>(channels) * kK), b(channels);
    Dev<float> state(static_cast<size_t>(n_slots) * channels * kK), prev(static_cast<size_t>(channels) * kK);
    Dev<float> out(rows * channels), snap(static_cast<size_t>(2) * channels * kK);
    Dev<int> slots(n_seq), d_snap(1), d_real(1);
    x.put(rand_half(rows * channels, 1, 2.0f));
    w.put(rand_half(static_cast<size_t>(channels) * kK, 2, 0.5f));
    b.put(rand_half(channels, 3, 0.25f));
    state.put(rand_float(state.n, 4));
    prev.put(rand_float(prev.n, 5));
    std::vector<int> hs(n_seq);
    for (int s = 0; s < n_seq; ++s)
        hs[s] = n_slots - 1 - s;
    slots.put(hs);
    d_snap.put({snap_n});
    d_real.put({real_n});
    ConvTileArgs a{.conv_state = state.p,
                   .x_in = x.p,
                   .weight = w.p,
                   .bias = bias ? b.p : nullptr,
                   .x_out_f32 = out.p,
                   .n_tokens = n_tokens,
                   .channels = channels,
                   .kernel_size = kK,
                   .d_real_n = real_n >= 0 ? d_real.p : nullptr,
                   .conv_snap = snap_n >= 0 ? snap.p : nullptr,
                   .d_snap_n = snap_n >= 0 ? d_snap.p : nullptr,
                   .conv_prev = snap_n >= 0 ? prev.p : nullptr,
                   .seq_slots = grouped ? slots.p : nullptr,
                   .slot_stride = grouped ? static_cast<int64_t>(channels) * kK : 0,
                   .snap2_off = snap_n >= 0 ? static_cast<int64_t>(channels) * kK * 4 : 0,
                   .rows_only = rows_only};
    ssm_conv1d_silu_launch(a, grouped ? n_seq : 1, nullptr);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    return {out.get(), snap.get()};
}

void check(int n_tokens, int channels, int n_seq, bool grouped, bool bias, int snap_n = -1, int real_n = -1) {
    const Outs ref = run(n_tokens, channels, n_seq, grouped, bias, snap_n, real_n, true);
    const Outs got = run(n_tokens, channels, n_seq, grouped, bias, snap_n, real_n, false);
    EXPECT_EQ(std::memcmp(ref.out.data(), got.out.data(), ref.out.size() * sizeof(float)), 0)
        << "out, n_tokens " << n_tokens << " channels " << channels;
    EXPECT_EQ(std::memcmp(ref.snap.data(), got.snap.data(), ref.snap.size() * sizeof(float)), 0)
        << "snap, n_tokens " << n_tokens << " channels " << channels;
}

TEST(SsmConvTile, BitIdenticalPrefillShapes) {
    for (int n : {1, 3, 16, 17, 40, 513})
        check(n, 8192, 1, false, true);
    check(300, 10240, 1, false, false);
    check(33, 34, 1, false, true);  // channels below one block
}

TEST(SsmConvTile, BitIdenticalGroupedSlots) {
    check(2, 8192, 3, true, true);
    check(19, 1024, 4, true, false);
}

TEST(SsmConvTile, BitIdenticalSnapshots) {
    check(8, 2048, 1, false, true, /*snap_n=*/3, /*real_n=*/6);
    check(5, 2048, 1, false, true, /*snap_n=*/2, /*real_n=*/5);
    check(4, 512, 2, true, true, /*snap_n=*/1, /*real_n=*/4);
}

}  // namespace
}  // namespace imp
