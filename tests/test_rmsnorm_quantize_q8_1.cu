// rmsnorm_quantize_q8_1 against the kernel it replaced (origin/main 0a693cba, verbatim below as
// legacy_rmsnorm_q8_1_kernel, runtime-indexed register cache): Q8_1 blocks, block scales and the FP16
// norm output memcmp-equal for d_model 1024 .. 16384, with and without a weight offset.
#include "compute/gemm.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace imp {
namespace {

__global__ void legacy_rmsnorm_q8_1_kernel(
    const half* __restrict__ x,       // [d_model] input hidden state
    const half* __restrict__ weight,  // [d_model] RMSNorm weight
    block_q8_1* __restrict__ q8_out,  // [d_model/32] Q8_1 output blocks
    float* __restrict__ d8_out,       // [d_model/32] Q8_1 block scales
    half* __restrict__ norm_out_ptr,  // [d_model] optional FP16 output (can be null)
    int d_model, float eps, float weight_offset) {
    // Shared memory for cross-warp reduction + inv_rms.
    // Support up to 32 warps (1024 threads).
    __shared__ float warp_reduce[32];
    __shared__ float s_inv_rms;

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;
    // (pdl_wait() dropped: launched without PDL here)
    const int n_q8_blocks = d_model >> 5;  // d_model / 32

    // Phase 1: loads x with warp-aligned Q8_1 block access (coalesced), caches in registers,
    // computes sum of squares. Each warp handles blocks in stride-n_warps order. Max blocks/warp
    // = d_model/(32*n_warps) = d_model/256 (32 for d_model=8192, fits registers).
    float x_cache[32];
    float sum_sq = 0.0f;
    int n_cached = 0;

    for (int b = warp_id; b < n_q8_blocks; b += n_warps) {
        float v = __half2float(x[(b * 32) + lane]);
        x_cache[n_cached++] = v;
        sum_sq += v * v;
    }

// Warp reduce sum_sq
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum_sq += __shfl_xor_sync(0xFFFFFFFF, sum_sq, off);
    if (lane == 0)
        warp_reduce[warp_id] = sum_sq;
    __syncthreads();

    // First warp reduces across all warps
    if (warp_id == 0) {
        float total = (lane < n_warps) ? warp_reduce[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            total += __shfl_xor_sync(0xFFFFFFFF, total, off);
        if (lane == 0)
            s_inv_rms = rsqrtf((total / static_cast<float>(d_model)) + eps);
    }
    __syncthreads();
    float inv_rms = s_inv_rms;

    // Phase 2+3: Normalize (from register cache) + Quantize to Q8_1 (fused).
    // No intermediate shared memory buffer needed.
    int cache_idx = 0;
    for (int b = warp_id; b < n_q8_blocks; b += n_warps) {
        float val = x_cache[cache_idx++] * inv_rms * (__half2float(weight[(b * 32) + lane]) + weight_offset);

        if (norm_out_ptr)
            norm_out_ptr[(b * 32) + lane] = __float2half(val);

        // Warp-level amax for Q8_1 quantization
        float amax = fabsf(val);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, off));

        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;

        int8_t q = static_cast<int8_t>(__float2int_rn(val * id));

        q8_out[b].qs[lane] = q;
        if (lane == 0) {
            q8_out[b].d = __float2half(d);
            d8_out[b] = d;
        }
    }
}

template <typename T>
std::vector<T> to_host(const void* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}

void check(int d_model, float weight_offset) {
    std::mt19937 rng(static_cast<uint32_t>(d_model + static_cast<int>(weight_offset * 10.0f)));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<half> x(static_cast<size_t>(d_model)), w(static_cast<size_t>(d_model));
    for (int i = 0; i < d_model; ++i) {
        x[i] = __float2half(nd(rng) * ((i % 97) == 0 ? 20.0f : 1.0f));  // a few outliers per block
        w[i] = __float2half(0.5f + (0.25f * nd(rng)));
    }
    const int nb = d_model / 32;
    half *d_x = nullptr, *d_w = nullptr, *d_n0 = nullptr, *d_n1 = nullptr;
    block_q8_1 *d_q0 = nullptr, *d_q1 = nullptr;
    float *d_s0 = nullptr, *d_s1 = nullptr;
    cudaMalloc(&d_x, d_model * sizeof(half));
    cudaMalloc(&d_w, d_model * sizeof(half));
    cudaMalloc(&d_n0, d_model * sizeof(half));
    cudaMalloc(&d_n1, d_model * sizeof(half));
    cudaMalloc(&d_q0, nb * sizeof(block_q8_1));
    cudaMalloc(&d_q1, nb * sizeof(block_q8_1));
    cudaMalloc(&d_s0, nb * sizeof(float));
    cudaMalloc(&d_s1, nb * sizeof(float));
    cudaMemcpy(d_x, x.data(), d_model * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w.data(), d_model * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemset(d_q0, 0, nb * sizeof(block_q8_1));
    cudaMemset(d_q1, 0, nb * sizeof(block_q8_1));
    legacy_rmsnorm_q8_1_kernel<<<1, 1024>>>(d_x, d_w, d_q0, d_s0, d_n0, d_model, 1e-6f, weight_offset);
    rmsnorm_quantize_q8_1(d_x, d_w, d_q1, d_s1, d_n1, d_model, 1e-6f, nullptr, weight_offset);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess) << "launch d_model " << d_model;
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto q0 = to_host<block_q8_1>(d_q0, nb), q1 = to_host<block_q8_1>(d_q1, nb);
    const auto s0 = to_host<float>(d_s0, nb), s1 = to_host<float>(d_s1, nb);
    const auto n0 = to_host<half>(d_n0, d_model), n1 = to_host<half>(d_n1, d_model);
    EXPECT_EQ(std::memcmp(q0.data(), q1.data(), nb * sizeof(block_q8_1)), 0) << "q8 d_model " << d_model;
    EXPECT_EQ(std::memcmp(s0.data(), s1.data(), nb * sizeof(float)), 0) << "d8 d_model " << d_model;
    EXPECT_EQ(std::memcmp(n0.data(), n1.data(), d_model * sizeof(half)), 0) << "norm d_model " << d_model;
    for (void* p : {static_cast<void*>(d_x), static_cast<void*>(d_w), static_cast<void*>(d_n0),
                    static_cast<void*>(d_n1), static_cast<void*>(d_q0), static_cast<void*>(d_q1),
                    static_cast<void*>(d_s0), static_cast<void*>(d_s1)})
        cudaFree(p);
}

}  // namespace

// 2304 = Kimi-Linear-48B-A3B; 1024 / 2048 / 4096 / 8192 / 16384 cover every register cache size (4, 8, 32
// Q8_1 blocks per warp) and their edges.
TEST(RmsnormQuantizeQ8_1, BitIdenticalToLegacyKernel) {
    for (const int d : {1024, 2048, 2304, 2560, 4096, 4128, 5120, 8192, 8224, 16384})
        for (const float off : {0.0f, 1.0f})
            check(d, off);
}

}  // namespace imp
