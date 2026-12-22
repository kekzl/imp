// group_rmsnorm (register form for groups of 256 / 512 / 1024, ssm_group_rmsnorm.cu) against the legacy
// shared-memory-tree kernel: bitwise equal out of place and in place (the Mamba2 mixer normalises y_buf in
// place). 64 tokens x 8 groups: the reduction order reaches the output only through one rsqrt per row.
#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "compute/ssm.h"
#include "compute/ssm_group_rmsnorm.h"
#include "quant/nvfp4_quant.h"
#include "core/tensor.h"

#include <random>
#include <vector>

#include "test_cuda_skip.h"

namespace imp {
namespace {

Tensor fp16_gpu(int64_t rows, int64_t cols, const std::vector<half>& host) {
    Tensor t;
    t.qtype = QType::F16;
    t.ndim = rows > 0 ? 2 : 1;
    if (rows > 0) {
        t.shape[0] = rows;
        t.shape[1] = cols;
    } else {
        t.shape[0] = cols;
    }
    t.compute_strides();
    t.on_device = true;
    cudaMalloc(&t.data, t.nbytes());
    cudaMemcpy(t.data, host.data(), t.nbytes(), cudaMemcpyHostToDevice);
    return t;
}

std::vector<uint16_t> bits(const Tensor& t) {
    std::vector<uint16_t> h(t.numel());
    cudaMemcpy(h.data(), t.data, t.nbytes(), cudaMemcpyDeviceToHost);
    return h;
}

}  // namespace

TEST(SsmGroupRmsNorm, RegisterFormBitIdenticalToLegacy) {
    SKIP_IF_NO_CUDA();
    constexpr int n_tokens = 64, n_groups = 8;
    for (const int group : {256, 512, 1024, 384}) {
        const int total = group * n_groups;
        std::mt19937 rng(group);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<half> hx(static_cast<size_t>(n_tokens) * total), hw(total);
        for (auto& v : hx)
            v = __float2half(nd(rng) * 2.0f);
        for (auto& v : hw)
            v = __float2half(1.0f + (nd(rng) * 0.2f));
        Tensor x = fp16_gpu(n_tokens, total, hx), w = fp16_gpu(0, total, hw);
        Tensor ref = fp16_gpu(n_tokens, total, hx), out = fp16_gpu(n_tokens, total, hx);
        Tensor inplace = fp16_gpu(n_tokens, total, hx);
        group_rmsnorm_reference(x, w, ref, n_groups, 1e-5f, nullptr);
        group_rmsnorm(x, w, out, n_groups, 1e-5f, nullptr);
        group_rmsnorm(inplace, w, inplace, n_groups, 1e-5f, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const auto r = bits(ref);
        EXPECT_EQ(bits(out), r) << "group " << group;
        EXPECT_EQ(bits(inplace), r) << "group " << group << " in place";
        for (Tensor* t : {&x, &w, &ref, &out, &inplace})
            cudaFree(t->data);
    }
}

// One launch vs group_rmsnorm + quantize_fp16_to_nvfp4_into: FP16 row, nibbles and micro-scales, with an
// all-zero row (low scale clamp) and a static activation scale.
TEST(SsmGroupRmsNorm, Nvfp4FormMatchesTwoLaunches) {
    SKIP_IF_NO_CUDA();
    constexpr int n_tokens = 5, n_groups = 8;
    for (const int group : {256, 512, 1024}) {
        const int total = group * n_groups;
        const size_t packed = static_cast<size_t>(n_tokens) * total / 2, scales = packed / 8;
        std::mt19937 rng(group);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<half> hx(static_cast<size_t>(n_tokens) * total), hw(total);
        for (size_t i = 0; i < hx.size(); ++i)
            hx[i] = __float2half(i < static_cast<size_t>(total) ? 0.0f : nd(rng) * 2.0f);
        for (auto& v : hw)
            v = __float2half(1.0f + (nd(rng) * 0.2f));
        Tensor w = fp16_gpu(0, total, hw), ref = fp16_gpu(n_tokens, total, hx);
        Tensor fused = fp16_gpu(n_tokens, total, hx);
        uint8_t *q_ref = nullptr, *q_fused = nullptr;
        ASSERT_EQ(cudaMalloc(&q_ref, packed + scales), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&q_fused, packed + scales), cudaSuccess);
        for (const float as : {1.0f, 0.37f}) {
            cudaMemcpy(ref.data, hx.data(), ref.nbytes(), cudaMemcpyHostToDevice);
            cudaMemcpy(fused.data, hx.data(), fused.nbytes(), cudaMemcpyHostToDevice);
            cudaMemset(q_fused, 0xAA, packed + scales);
            group_rmsnorm(ref, w, ref, n_groups, 1e-5f, nullptr);
            quantize_fp16_to_nvfp4_into(ref.data, n_tokens, total, q_ref, q_ref + packed, as, nullptr);
            ASSERT_TRUE(group_rmsnorm_nvfp4(fused, w, fused, q_fused, q_fused + packed, n_groups, 1e-5f,
                                            nullptr, as));
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_EQ(bits(fused), bits(ref)) << "group " << group;
            std::vector<uint8_t> a(packed + scales), b(packed + scales);
            cudaMemcpy(a.data(), q_ref, a.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), q_fused, b.size(), cudaMemcpyDeviceToHost);
            EXPECT_EQ(a, b) << "group " << group << " act scale " << as;
        }
        EXPECT_FALSE(group_rmsnorm_nvfp4(fused, w, fused, q_fused, q_fused + packed, n_groups / 2 * 3, 1e-5f,
                                         nullptr, 1.0f));
        cudaFree(q_ref);
        cudaFree(q_fused);
        for (Tensor* t : {&w, &ref, &fused})
            cudaFree(t->data);
    }
}

}  // namespace imp
