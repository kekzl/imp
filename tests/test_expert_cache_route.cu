// resolve_route_row (the device expert cache resolve kernel's in-kernel routing) against topk_gating_launch
// in its warp and block forms, followed by scale_fp32_kernel's multiply: same indices, same weight bits.
#include "compute/moe_routing.h"
#include "exec/expert_cache_route.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace imp {
namespace {

__global__ void route_row_kernel(DevRouteTopk rt, int n_experts, int top_k) {
    __shared__ float s_scores[kDevRouteMaxScores];
    __shared__ float s_warp[BLOCK_SIZE / WARP_SIZE];
    __shared__ int s_idx[kDevExpertMaxTopK];
    __shared__ float s_topv[kDevExpertMaxTopK];
    resolve_route_row(rt, n_experts, top_k, s_scores, s_warp, s_idx, s_topv);
}

__global__ void route_rows_kernel(DevRouteTopk rt, int n_experts, int top_k, int n_rows) {
    __shared__ int s_idx[kDevExpertMaxTopK * kDevRouteMaxRows];
    const RouteRowsProbs pr = resolve_route_rows_probs(rt, n_experts, n_rows);
    resolve_route_rows_pick(rt, pr, n_experts, top_k, n_rows, s_idx);
}

// scale_fp32_kernel (src/exec/executor_elementwise.cu).
__global__ void scale_ref_kernel(float* data, float scale, int n) {
    const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (i < n)
        data[i] *= scale;
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { cudaMalloc(&p, n); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
};

template <typename T>
std::vector<T> to_host(const void* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

struct Case {
    int ne, k;
    bool sigmoid, bias, normalize;
    float scale;
};

// 24 rows per case: uniform logits, then 4-level logits (ties in the scores and the selection).
void check(const Case& c) {
    std::mt19937 rng(
        static_cast<uint32_t>((c.ne * 131) + (c.k * 7) + (c.sigmoid ? 3 : 0) + (c.bias ? 5 : 0)));
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    std::vector<half> bias(static_cast<size_t>(c.ne));
    for (auto& b : bias)
        b = __float2half(u(rng) * 0.05f);
    Dev d_logits(c.ne * sizeof(float)), d_bias(c.ne * sizeof(half));
    Dev d_idx(c.k * sizeof(int32_t)), d_w(c.k * sizeof(float));
    Dev d_ridx(c.k * sizeof(int32_t)), d_rw(c.k * sizeof(float));
    cudaMemcpy(d_bias.p, bias.data(), bias.size() * sizeof(half), cudaMemcpyHostToDevice);
    for (int row = 0; row < 24; ++row) {
        std::vector<float> logits(static_cast<size_t>(c.ne));
        for (auto& v : logits)
            v = row < 12 ? u(rng) : static_cast<float>(static_cast<int>(u(rng) * 0.5f));
        cudaMemcpy(d_logits.p, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice);
        const void* bias_p = c.bias ? d_bias.p : nullptr;
        for (const bool block_form : {false, true}) {
            topk_gating_launch({d_logits.p, false, 1, c.ne, c.k, static_cast<int32_t*>(d_ridx.p),
                                static_cast<float*>(d_rw.p), c.sigmoid, c.normalize, bias_p, MoeGroupLimit{}},
                               nullptr, block_form);
            if (c.scale != 1.0f)
                scale_ref_kernel<<<1, 64>>>(static_cast<float*>(d_rw.p), c.scale, c.k);
            DevRouteTopk rt;
            rt.logits = static_cast<const float*>(d_logits.p);
            rt.indices = static_cast<int32_t*>(d_idx.p);
            rt.weights = static_cast<float*>(d_w.p);
            rt.normalize = c.normalize;
            rt.sigmoid = c.sigmoid;
            rt.score_bias = static_cast<const half*>(bias_p);
            rt.scale = c.scale;
            route_row_kernel<<<1, BLOCK_SIZE>>>(rt, c.ne, c.k);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            const auto idx = to_host<int32_t>(d_idx.p, c.k), ridx = to_host<int32_t>(d_ridx.p, c.k);
            const auto w = to_host<float>(d_w.p, c.k), rw = to_host<float>(d_rw.p, c.k);
            ASSERT_EQ(idx, ridx) << "ne " << c.ne << " k " << c.k << " row " << row << " block "
                                 << block_form;
            ASSERT_EQ(std::memcmp(w.data(), rw.data(), w.size() * sizeof(float)), 0)
                << "ne " << c.ne << " k " << c.k << " row " << row << " block " << block_form;
        }
    }
}

// 2-4 rows of one verify step against topk_gating_launch on the same rows: uniform logits, 4-level logits
// (ties), all-equal logits. swap: the reference reads rows 0 and 1 exchanged (the check must fail).
size_t rows_diff(int ne, int k, int n_rows, int kind, bool normalize, bool swap) {
    std::mt19937 rng(static_cast<uint32_t>((ne * 31) + (k * 7) + (n_rows * 3) + kind));
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    std::vector<float> logits(static_cast<size_t>(ne) * n_rows);
    for (auto& v : logits)
        v = kind == 0 ? u(rng) : kind == 1 ? static_cast<float>(static_cast<int>(u(rng) * 0.5f)) : 1.0f;
    std::vector<float> ref = logits;
    if (swap)
        std::swap_ranges(ref.begin(), ref.begin() + ne, ref.begin() + ne);
    const size_t nk = static_cast<size_t>(n_rows) * k;
    Dev d_logits(logits.size() * 4), d_ref(logits.size() * 4), d_idx(nk * 4), d_w(nk * 4), d_ridx(nk * 4),
        d_rw(nk * 4);
    cudaMemcpy(d_logits.p, logits.data(), logits.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ref.p, ref.data(), ref.size() * 4, cudaMemcpyHostToDevice);
    topk_gating_launch({d_ref.p, false, n_rows, ne, k, static_cast<int32_t*>(d_ridx.p),
                        static_cast<float*>(d_rw.p), false, normalize, nullptr, MoeGroupLimit{}},
                       nullptr, false);
    DevRouteTopk rt;
    rt.logits = static_cast<const float*>(d_logits.p);
    rt.indices = static_cast<int32_t*>(d_idx.p);
    rt.weights = static_cast<float*>(d_w.p);
    rt.normalize = normalize;
    route_rows_kernel<<<1, BLOCK_SIZE>>>(rt, ne, k, n_rows);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto a = to_host<uint32_t>(d_idx.p, nk), b = to_host<uint32_t>(d_ridx.p, nk);
    const auto wa = to_host<uint32_t>(d_w.p, nk), wb = to_host<uint32_t>(d_rw.p, nk);
    size_t diff = 0;
    for (size_t i = 0; i < nk; ++i)
        diff += static_cast<size_t>(a[i] != b[i] || wa[i] != wb[i]);
    return diff;
}

}  // namespace

// Qwen4-35B-A3B verify rows: 256 experts, top-8, normalised softmax.
TEST(ExpertCacheRoute, VerifyRowsMatchTheGatingLaunchBitwise) {
    for (const int ne : {64, 128, 256})
        for (const int k : {1, 6, 8})
            for (int rows = 2; rows <= kDevRouteMaxRows; ++rows)
                for (int kind = 0; kind < 3; ++kind)
                    for (const bool normalize : {false, true})
                        ASSERT_EQ(rows_diff(ne, k, rows, kind, normalize, false), 0u)
                            << "ne " << ne << " k " << k << " rows " << rows << " kind " << kind;
    EXPECT_GT(rows_diff(256, 8, 3, 0, true, true), 0u);
}

// Kimi-Linear-48B-A3B: 256 experts, top-8, sigmoid + bias, normalised, scale 2.446.
TEST(ExpertCacheRoute, SigmoidBiasScaleMatchesGatingAndScale) {
    for (const int ne : {64, 128, 256})
        for (const int k : {1, 6, 8})
            check({ne, k, true, true, true, 2.446f});
}

TEST(ExpertCacheRoute, SigmoidVariantsMatch) {
    for (const bool bias : {false, true})
        for (const bool normalize : {false, true})
            for (const float scale : {1.0f, 2.5f})
                check({128, 6, true, bias, normalize, scale});
}

// Qwen4-35B-A3B's route (softmax, no scale) stays as it was.
TEST(ExpertCacheRoute, SoftmaxMatches) {
    for (const int ne : {128, 256})
        for (const float scale : {1.0f, 2.0f})
            check({ne, 8, false, false, true, scale});
}

}  // namespace imp
