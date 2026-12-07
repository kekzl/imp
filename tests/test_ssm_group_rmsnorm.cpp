// group_rmsnorm (register form for groups of 256 / 512 / 1024, ssm_group_rmsnorm.cu) against the legacy
// shared-memory-tree kernel: bitwise equal out of place and in place (the Mamba2 mixer normalises y_buf in
// place). 64 tokens x 8 groups: the reduction order reaches the output only through one rsqrt per row.
#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "compute/ssm.h"
#include "compute/ssm_group_rmsnorm.h"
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

}  // namespace imp
