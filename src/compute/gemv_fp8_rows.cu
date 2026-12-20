// gemv_fp8_rowscale_rows: R in [2, 4] activation rows against one per-row-scaled FP8 weight, one weight
// pass. Each row runs gemv_fp8_e4m3_kernel<true>'s exact operation order (lane stride, 16-byte groups,
// warp_reduce_sum): output bits equal R single-row launches (GemvFp8Rows test).
#include "compute/gemm.h"
#include "compute/gemm_internal.cuh"
#include "compute/gemm_internal_device.cuh"
#include "core/logging.h"
#include "core/pdl_device.cuh"
#include "core/pdl_launch.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstring>

namespace imp {

namespace {

template <int R>
__global__ void gemv_fp8_rowscale_rows_kernel(const uint8_t* __restrict__ A, const half* __restrict__ x,
                                              half* __restrict__ y, int M, int K,
                                              const float* __restrict__ row_scales) {
    const int warps_per_block = blockDim.x / 32;
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.x * warps_per_block) + warp_id;

    if (row >= M)
        return;
    pdl_wait();  // x is the predecessor's output; A and row_scales are weights
    const float scale = row_scales[row];

    const uint8_t* A_row = A + ((int64_t)row * K);
    float sum[R];
#pragma unroll
    for (int r = 0; r < R; ++r)
        sum[r] = 0.0f;

    const int K_vec = K / 16;
    const float4* A_row_v = reinterpret_cast<const float4*>(A_row);

    for (int i = lane; i < K_vec; i += 32) {
        float4 a_raw = A_row_v[i];
        const uint8_t* a_bytes = reinterpret_cast<const uint8_t*>(&a_raw);
        float a_val[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            __nv_fp8_e4m3 fp8_val;
            memcpy(&fp8_val, &a_bytes[j], 1);
            a_val[j] = (float)fp8_val * scale;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const float4* x_v = reinterpret_cast<const float4*>(x + ((int64_t)r * K));
            float4 x_raw0 = x_v[static_cast<int64_t>(2) * i];
            float4 x_raw1 = x_v[(2 * i) + 1];
            const half* x_lo = reinterpret_cast<const half*>(&x_raw0);
            const half* x_hi = reinterpret_cast<const half*>(&x_raw1);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                sum[r] += a_val[j] * __half2float(x_lo[j]);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                sum[r] += a_val[8 + j] * __half2float(x_hi[j]);
        }
    }

    const int base = K_vec * 16;
    for (int i = base + lane; i < K; i += 32) {
        __nv_fp8_e4m3 fp8_val;
        memcpy(&fp8_val, &A_row[i], 1);
        const float a_val = (float)fp8_val * scale;
#pragma unroll
        for (int r = 0; r < R; ++r)
            sum[r] += a_val * __half2float(x[((int64_t)r * K) + i]);
    }

#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float s = warp_reduce_sum(sum[r]);
        if (lane == 0)
            y[((int64_t)r * M) + row] = __float2half(s);
    }
}

template <int R>
void launch_rows(const uint8_t* A, const half* x, half* y, int M, int K, const float* row_scales,
                 cudaStream_t stream) {
    pdl::enable_kernel(gemv_fp8_rowscale_rows_kernel<R>);
    pdl::launch(gemv_fp8_rowscale_rows_kernel<R>, dim3(gemv_blocks(M)), dim3(kGemvThreads), size_t(0), stream,
                A, x, y, M, K, row_scales);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace

bool gemv_fp8_rowscale_rows(const void* A, const float* d_row_scales, const half* x, half* y, int M, int K,
                            int rows, cudaStream_t stream) {
    const auto* a = static_cast<const uint8_t*>(A);
    switch (rows) {
        case 2:
            launch_rows<2>(a, x, y, M, K, d_row_scales, stream);
            return true;
        case 3:
            launch_rows<3>(a, x, y, M, K, d_row_scales, stream);
            return true;
        case 4:
            launch_rows<4>(a, x, y, M, K, d_row_scales, stream);
            return true;
        default:
            return false;
    }
}

}  // namespace imp
