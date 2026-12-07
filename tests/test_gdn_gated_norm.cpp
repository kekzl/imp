#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "compute/gdn.h"

#include <cstdint>
#include <random>
#include <vector>

namespace imp {
namespace {

// head_dim 128 runs one warp per (token, head): bit-identical to the block-per-head kernel, SiLU and
// sigmoid gate, row counts with a partial last block.
TEST(GDNKernelTest, RMSNormGatedWarpFormBitIdentical) {
    const int head_dim = 128, n_heads = 32;
    for (const int n_tokens : {1, 3, 257}) {
        for (const bool sig : {false, true}) {
            const size_t total = static_cast<size_t>(n_tokens) * n_heads * head_dim;
            std::mt19937 rng(77 + n_tokens);
            std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
            std::vector<half> hy(total), hg(total), hw(head_dim);
            for (auto& x : hy)
                x = __float2half(dist(rng));
            for (auto& x : hg)
                x = __float2half(dist(rng));
            for (auto& x : hw)
                x = __float2half(dist(rng) * 0.3f);
            half *d_ref, *d_got, *d_gate, *d_w;
            cudaMalloc(&d_ref, total * sizeof(half));
            cudaMalloc(&d_got, total * sizeof(half));
            cudaMalloc(&d_gate, total * sizeof(half));
            cudaMalloc(&d_w, head_dim * sizeof(half));
            cudaMemcpy(d_ref, hy.data(), total * sizeof(half), cudaMemcpyHostToDevice);
            cudaMemcpy(d_got, hy.data(), total * sizeof(half), cudaMemcpyHostToDevice);
            cudaMemcpy(d_gate, hg.data(), total * sizeof(half), cudaMemcpyHostToDevice);
            cudaMemcpy(d_w, hw.data(), head_dim * sizeof(half), cudaMemcpyHostToDevice);
            gdn_rmsnorm_gated_silu(d_ref, d_gate, d_w, 1e-6f, n_tokens, n_heads, head_dim, nullptr, sig,
                                   true);
            gdn_rmsnorm_gated_silu(d_got, d_gate, d_w, 1e-6f, n_tokens, n_heads, head_dim, nullptr, sig,
                                   false);
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            std::vector<uint16_t> ref(total), got(total);
            cudaMemcpy(ref.data(), d_ref, total * sizeof(half), cudaMemcpyDeviceToHost);
            cudaMemcpy(got.data(), d_got, total * sizeof(half), cudaMemcpyDeviceToHost);
            EXPECT_EQ(ref, got) << "n_tokens " << n_tokens << " sigmoid " << sig;
            cudaFree(d_ref);
            cudaFree(d_got);
            cudaFree(d_gate);
            cudaFree(d_w);
        }
    }
}

}  // namespace
}  // namespace imp
