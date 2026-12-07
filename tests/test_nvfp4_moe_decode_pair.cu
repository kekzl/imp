#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <vector>
#include "quant/nvfp4_gemm.h"
using namespace imp;

namespace {

uint32_t g_seed = 777u;
uint32_t rnd() {
    g_seed = (g_seed * 1664525u) + 1013904223u;
    return g_seed >> 8;
}

template <class T>
T* upload(const std::vector<T>& v) {
    T* d = nullptr;
    EXPECT_EQ(cudaMalloc(&d, v.size() * sizeof(T)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
    return d;
}

struct Mat {
    NvFP4MoEQuantResult q;
    std::vector<void*> owned;
};

Mat random_experts(int ne, int n, int k) {
    std::vector<uint8_t> w(static_cast<size_t>(ne) * n * (k / 2)), sc(static_cast<size_t>(ne) * n * (k / 16));
    for (auto& v : w)
        v = static_cast<uint8_t>(rnd());
    for (auto& v : sc)
        v = static_cast<uint8_t>(0x30 + (rnd() % 0x20));
    std::vector<float> ts(ne);
    for (auto& v : ts)
        v = 0.001f + (static_cast<float>(rnd() % 100) * 1e-5f);
    Mat m;
    uint8_t* dw = upload(w);
    uint8_t* dsc = upload(sc);
    float* dts = upload(ts);
    m.owned = {dw, dsc, dts};
    m.q.packed_data = dw, m.q.micro_scales = dsc, m.q.tensor_scales = dts, m.q.n_experts = ne;
    m.q.N = n, m.q.K = k, m.q.expert_stride_packed = static_cast<size_t>(n) * (k / 2);
    m.q.expert_stride_ms = static_cast<size_t>(n) * (k / 16), m.q.borrowed = true;
    return m;
}

}  // namespace

// The gate + up pair launch of the host-expert decode against two single decodes: 100 rows (a tail
// block of 4), K 2048, 16 slots over 6 experts with different indices per matrix, one input row per
// 8 slots, all slots and a flags pass (only slots with flag 1, the others keep their sentinel).
TEST(Nvfp4MoeDecodePair, MatchesTwoSingleDecodesBitForBit) {
    const int NE = 6, N = 100, K = 2048, SLOTS = 16, XG = 8;
    Mat a = random_experts(NE, N, K), b = random_experts(NE, N, K);
    std::vector<int32_t> i0(SLOTS), i1(SLOTS), flags(SLOTS);
    for (int s = 0; s < SLOTS; ++s) {
        i0[s] = static_cast<int32_t>(rnd() % NE);
        i1[s] = static_cast<int32_t>(rnd() % NE);
        flags[s] = static_cast<int32_t>(rnd() % 2);
    }
    std::vector<half> x(static_cast<size_t>(SLOTS / XG) * K);
    for (auto& v : x)
        v = __float2half_rn((static_cast<float>(rnd()) / 16777216.0f) - 0.5f);
    int32_t* d_i0 = upload(i0);
    int32_t* d_i1 = upload(i1);
    int32_t* d_fl = upload(flags);
    half* d_x = upload(x);
    const size_t yn = static_cast<size_t>(SLOTS) * N;
    std::vector<half> sentinel(yn, __float2half_rn(-7.0f));
    half* y[4];
    for (auto& p : y)
        p = upload(sentinel);
    for (const bool use_flags : {false, true}) {
        const int32_t* fl = use_flags ? d_fl : nullptr;
        for (half* p : y)
            ASSERT_EQ(cudaMemcpy(p, sentinel.data(), yn * sizeof(half), cudaMemcpyHostToDevice), cudaSuccess);
        gemv_nvfp4_moe_decode(a.q, d_i0, d_x, y[0], N, K, K, SLOTS, nullptr, XG, fl, 1);
        gemv_nvfp4_moe_decode(b.q, d_i1, d_x, y[1], N, K, K, SLOTS, nullptr, XG, fl, 1);
        ASSERT_TRUE(gemv_nvfp4_moe_decode_pair(a.q, d_i0, y[2], b.q, d_i1, y[3], d_x, N, K, K, SLOTS, nullptr,
                                               XG, fl, 1));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        std::vector<half> want(yn), got(yn);
        for (int m = 0; m < 2; ++m) {
            ASSERT_EQ(cudaMemcpy(want.data(), y[m], yn * sizeof(half), cudaMemcpyDeviceToHost), cudaSuccess);
            ASSERT_EQ(cudaMemcpy(got.data(), y[m + 2], yn * sizeof(half), cudaMemcpyDeviceToHost),
                      cudaSuccess);
            EXPECT_EQ(std::memcmp(want.data(), got.data(), yn * sizeof(half)), 0)
                << "matrix " << m << (use_flags ? ", flags pass" : ", all slots");
        }
    }
    // A stride mismatch, or 128 slots x 13 blocks (over 1024 per matrix), launches nothing and says so.
    NvFP4MoEQuantResult odd = b.q;
    odd.expert_stride_ms += 16;
    EXPECT_FALSE(
        gemv_nvfp4_moe_decode_pair(a.q, d_i0, y[2], odd, d_i1, y[3], d_x, N, K, K, SLOTS, nullptr, XG));
    EXPECT_FALSE(
        gemv_nvfp4_moe_decode_pair(a.q, d_i0, y[2], b.q, d_i1, y[3], d_x, N, K, K, 128, nullptr, XG));
    for (void* p : {static_cast<void*>(d_i0), static_cast<void*>(d_i1), static_cast<void*>(d_fl),
                    static_cast<void*>(d_x), static_cast<void*>(y[0]), static_cast<void*>(y[1]),
                    static_cast<void*>(y[2]), static_cast<void*>(y[3])})
        cudaFree(p);
    for (Mat* m : {&a, &b})
        for (void* p : m->owned)
            cudaFree(p);
}
