// topk_gating_launch: the one-warp form (<= 256 experts, no group limit) against the block kernel.
#include "compute/moe_routing.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace imp {
namespace {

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
// Routers up to 256 experts without a group limit run topk_gating from one warp: indices and weights
// bit-identical to the block kernel; softmax and sigmoid (+ selection bias), FP32 and FP16 logits, ties.
TEST(TopkGating, WarpFormBitIdentical) {
    struct Case {
        int ne, top_k;
        bool sigmoid, bias, f16;
    };
    for (const Case c : {Case{128, 8, false, false, false}, Case{128, 8, false, false, true},
                         Case{256, 8, false, false, false}, Case{64, 6, true, true, false},
                         Case{200, 4, true, false, true}}) {
        const int n_tok = 37;
        std::mt19937 rng(c.ne + c.top_k);
        std::normal_distribution<float> nd(0.0f, 2.0f);
        std::vector<float> lf(static_cast<size_t>(n_tok) * c.ne);
        for (auto& v : lf)
            v = std::round(nd(rng) * 8.0f) / 8.0f;  // coarse grid: ties
        std::vector<half> lh(lf.size()), b(c.ne);
        for (size_t i = 0; i < lf.size(); ++i)
            lh[i] = __float2half(lf[i]);
        for (auto& v : b)
            v = __float2half(nd(rng) * 0.1f);
        const size_t lb = lf.size() * (c.f16 ? sizeof(half) : sizeof(float));
        Dev dl(lb), db(c.ne * sizeof(half)), ir(n_tok * c.top_k * 4), in(n_tok * c.top_k * 4),
            wr(n_tok * c.top_k * 4), wn(n_tok * c.top_k * 4);
        cudaMemcpy(dl.p, c.f16 ? static_cast<const void*>(lh.data()) : static_cast<const void*>(lf.data()),
                   lb, cudaMemcpyHostToDevice);
        cudaMemcpy(db.p, b.data(), c.ne * sizeof(half), cudaMemcpyHostToDevice);
        TopkGatingLaunch a{dl.p,
                           c.f16,
                           n_tok,
                           c.ne,
                           c.top_k,
                           static_cast<int32_t*>(ir.p),
                           static_cast<float*>(wr.p),
                           c.sigmoid,
                           true,
                           c.bias ? db.p : nullptr,
                           MoeGroupLimit{}};
        topk_gating_launch(a, nullptr, /*block_form=*/true);
        a.expert_indices = static_cast<int32_t*>(in.p);
        a.expert_weights = static_cast<float*>(wn.p);
        topk_gating_launch(a, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const size_t n = static_cast<size_t>(n_tok) * c.top_k;
        EXPECT_EQ(to_host<int32_t>(ir.p, n), to_host<int32_t>(in.p, n)) << "ne " << c.ne << " f16 " << c.f16;
        const auto r = to_host<float>(wr.p, n), g = to_host<float>(wn.p, n);
        EXPECT_EQ(std::memcmp(r.data(), g.data(), n * sizeof(float)), 0) << "ne " << c.ne << " f16 " << c.f16;
    }
}

}  // namespace
}  // namespace imp
