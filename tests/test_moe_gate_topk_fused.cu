// moe_gate_topk_fused: the multi-block gate GEMV (buffers.gate_logits set) gives the same expert ids and
// weight bits as the single-block phase 1, at the Qwen4-35B-A3B MTP router shape (256 x 2048, top-8,
// softmax) and with sigmoid + score bias. Mutant: a perturbed x must change the routing.

#include "compute/moe_routing.h"

#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

float unit(uint32_t i, uint32_t seed) {
    return (static_cast<float>(mix((i * 2654435761u) + seed) >> 8) / 16777216.0f) - 0.5f;
}

struct Out {
    std::vector<int32_t> ids;
    std::vector<uint32_t> w;
};

class MoeGateTopkFused : public ::testing::Test {
protected:
    static constexpr int E = 256, D = 2048, TOPK = 8;
    void SetUp() override {
        if (!gpu_available())
            GTEST_SKIP() << "no GPU";
        ASSERT_TRUE(buf_.allocate(1, E, TOPK));
        std::vector<half> w(static_cast<size_t>(E) * D), b(E);
        for (size_t i = 0; i < w.size(); ++i)
            w[i] = __float2half(unit(static_cast<uint32_t>(i), 3u) * 0.1f);
        for (int i = 0; i < E; ++i)
            b[i] = __float2half(unit(static_cast<uint32_t>(i), 77u) * 0.01f);
        ASSERT_EQ(cudaMalloc(&d_w_, w.size() * sizeof(half)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_x_, D * sizeof(half)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&d_b_, E * sizeof(half)), cudaSuccess);
        cudaMemcpy(d_w_, w.data(), w.size() * sizeof(half), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b_, b.data(), E * sizeof(half), cudaMemcpyHostToDevice);
    }
    void TearDown() override {
        cudaFree(d_w_);
        cudaFree(d_x_);
        cudaFree(d_b_);
    }
    void set_x(uint32_t seed) {
        std::vector<half> x(D);
        for (int i = 0; i < D; ++i)
            x[i] = __float2half(unit(static_cast<uint32_t>(i), seed));
        cudaMemcpy(d_x_, x.data(), D * sizeof(half), cudaMemcpyHostToDevice);
    }
    Out run(bool multi_block, bool sigmoid) {
        float* keep = buf_.gate_logits;
        if (!multi_block)
            buf_.gate_logits = nullptr;
        MoeRoutingResult r{};
        moe_gate_topk_fused(d_w_, d_x_, E, D, TOPK, buf_, r, nullptr, sigmoid, true,
                            sigmoid ? d_b_ : nullptr);
        buf_.gate_logits = keep;
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        Out o{std::vector<int32_t>(TOPK), std::vector<uint32_t>(TOPK)};
        cudaMemcpy(o.ids.data(), buf_.expert_indices, TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost);
        cudaMemcpy(o.w.data(), buf_.expert_weights, TOPK * sizeof(float), cudaMemcpyDeviceToHost);
        return o;
    }
    MoeRoutingBuffers buf_;
    half *d_w_ = nullptr, *d_x_ = nullptr, *d_b_ = nullptr;
};

TEST_F(MoeGateTopkFused, MultiBlockLogitsGiveTheSameIdsAndWeightBits) {
    for (uint32_t seed = 1; seed <= 16; ++seed) {
        set_x(seed);
        for (bool sigmoid : {false, true}) {
            const Out a = run(false, sigmoid), b = run(true, sigmoid);
            EXPECT_EQ(a.ids, b.ids) << "seed " << seed << " sigmoid " << sigmoid;
            EXPECT_EQ(a.w, b.w) << "seed " << seed << " sigmoid " << sigmoid;
        }
    }
}

TEST_F(MoeGateTopkFused, MutantOtherInputChangesRouting) {
    set_x(1);
    const Out a = run(true, false);
    set_x(2);
    const Out b = run(true, false);
    EXPECT_NE(a.ids, b.ids);
}

}  // namespace
}  // namespace imp
