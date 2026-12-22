#pragma once

// Device helpers shared by gated_residual.cu (n = 1) and gated_residual_rows.cu (verify rows).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "compute/gemm_internal_device.cuh"

namespace imp::hc_dev {

inline constexpr int kThreads = 256;
inline constexpr int kMaxHc = 8;  // stream registers

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ void cp16_(half* dst, const half* src) {
    const auto s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(src) : "memory");
}

// Block-wide inv[s] = 1 / rms(x[s*d : s*d + d]) for the hc streams of one smem row, in
// hc_grouped_rmsnorm_kernel's order (thread t: j = t, t + 256, ...; xor tree; warp 0 over warps).
__device__ __forceinline__ void stream_inv_rms_(const half* sx, int hc, int d, float eps,
                                                float (&red)[kMaxHc][kThreads / 32], float (&inv)[kMaxHc],
                                                int tid) {
    const int warp = tid >> 5, lane = tid & 31;
    float part[kMaxHc] = {};
    for (int j = tid; j < d; j += kThreads) {
        float v[kMaxHc];
#pragma unroll
        for (int s = 0; s < kMaxHc; ++s)
            v[s] = s < hc ? __half2float(sx[(static_cast<size_t>(s) * d) + j]) : 0.0f;
#pragma unroll
        for (int s = 0; s < kMaxHc; ++s)
            part[s] += v[s] * v[s];
    }
#pragma unroll
    for (int s = 0; s < kMaxHc; ++s) {
        for (int off = 16; off > 0; off >>= 1)
            part[s] += __shfl_xor_sync(0xffffffffu, part[s], off);
        if (lane == 0 && s < hc)
            red[s][warp] = part[s];
    }
    __syncthreads();
    if (warp == 0)
        for (int s = 0; s < hc; ++s) {
            float v = (lane < kThreads / 32) ? red[s][lane] : 0.0f;
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0)
                inv[s] = rsqrtf((v / static_cast<float>(d)) + eps);
        }
    __syncthreads();
}

// One warp: dot(a, x) over K halves from smem in gemv_fp16_kernel's lane order; lane 0 holds it.
__device__ __forceinline__ float warp_dot_smem_(const half* a, const half* x, int K, int lane) {
    const float4* A_v = reinterpret_cast<const float4*>(a);
    const float4* x_v = reinterpret_cast<const float4*>(x);
    float sum = 0.0f;
    for (int i = lane; i < K / 16; i += 32) {
        const size_t i2 = 2 * static_cast<size_t>(i);
        const float4 a0 = A_v[i2], a1 = A_v[i2 + 1];
        const float4 x0 = x_v[i2], x1 = x_v[i2 + 1];
        const half2* a0h = reinterpret_cast<const half2*>(&a0);
        const half2* x0h = reinterpret_cast<const half2*>(&x0);
        const half2* a1h = reinterpret_cast<const half2*>(&a1);
        const half2* x1h = reinterpret_cast<const half2*>(&x1);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const half2 p = __hmul2(a0h[q], x0h[q]);
            sum += __half2float(p.x) + __half2float(p.y);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const half2 p = __hmul2(a1h[q], x1h[q]);
            sum += __half2float(p.x) + __half2float(p.y);
        }
    }
    return warp_reduce_sum(sum);
}

}  // namespace imp::hc_dev
