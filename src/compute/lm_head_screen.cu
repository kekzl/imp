// Screened FP8 LM head (see lm_head_screen.h). The exact kernel copies fp8_head_mma_kernel<1, 8, 2, float>
// (gemv_fp8_rowscale_fp32.cu) behind a candidate check: same chunk order, same w0 + w1 + w2 + w3 fold.

#include "compute/lm_head_screen.h"

#include <cuda_fp8.h>

#include "compute/gemv_fp8_rowscale_mma.cuh"
#include "core/logging.h"
#include "quant/fp8_utils.cuh"

namespace imp {

namespace {

using namespace fp8_rowscale;  // NOLINT(google-build-using-namespace): the head kernel's helpers

constexpr int kNT = 1;  // 8 vocab rows per block: the per-row MMA chain does not depend on kNT
constexpr int kU = 2;   // gemv_fp8_rowscale_fp32's chunk depth (bits do not depend on it)
constexpr int kMaxThreads = 256;

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// One warp per row: squared norms of w8 - w4, w8, w4.
__global__ void lm_head_screen_bound_kernel(const uint8_t* __restrict__ w8, const float* __restrict__ rs,
                                            const uint8_t* __restrict__ p4, const uint8_t* __restrict__ ms4,
                                            float ts4, float* __restrict__ c, int M, int K) {
    const int row = static_cast<int>((blockIdx.x * (blockDim.x / 32)) + (threadIdx.x / 32));
    const int lane = static_cast<int>(threadIdx.x & 31);
    if (row >= M)
        return;
    const uint8_t* r8 = w8 + (static_cast<int64_t>(row) * K);
    const uint8_t* r4 = p4 + (static_cast<int64_t>(row) * (K / 2));
    const uint8_t* m4 = ms4 + (static_cast<int64_t>(row) * (K / 16));
    const float s8 = rs[row];
    float dd = 0.0f;
    float n8 = 0.0f;
    float n4 = 0.0f;
    for (int k = lane * 2; k < K; k += 64) {
        __nv_fp8_e4m3 a0;
        __nv_fp8_e4m3 a1;
        a0.__x = r8[k];
        a1.__x = r8[k + 1];
        const float v8x = static_cast<float>(a0) * s8;
        const float v8y = static_cast<float>(a1) * s8;
        uint32_t w;
        const uint32_t b = r4[k / 2];
        asm("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(w) : "r"(b));
        const float2 e = __half22float2(*reinterpret_cast<const half2*>(&w));
        const float sc = ts4 * fp8_e4m3_to_float_fast(m4[k / 16]);
        const float v4x = e.x * sc;
        const float v4y = e.y * sc;
        dd += ((v8x - v4x) * (v8x - v4x)) + ((v8y - v4y) * (v8y - v4y));
        n8 += (v8x * v8x) + (v8y * v8y);
        n4 += (v4x * v4x) + (v4y * v4y);
    }
    dd = warp_sum(dd);
    n8 = warp_sum(n8);
    n4 = warp_sum(n4);
    if (lane == 0)
        c[row] = (sqrtf(dd) * 1.0001f) + (1e-3f * (sqrtf(n8) + sqrtf(n4)));
}

// ||x||_2 of a K-wide FP16 row, every block the same order.
__device__ float row_norm(const half* __restrict__ x, int K, float* s_red) {
    float ss = 0.0f;
    for (int k = static_cast<int>(threadIdx.x); k < K; k += static_cast<int>(blockDim.x)) {
        const float v = __half2float(x[k]);
        ss += v * v;
    }
    ss = warp_sum(ss);
    const int warp = static_cast<int>(threadIdx.x / 32);
    if ((threadIdx.x & 31) == 0)
        s_red[warp] = ss;
    __syncthreads();
    float t = 0.0f;
    for (int w = 0; w < static_cast<int>(blockDim.x / 32); ++w)
        t += s_red[w];
    __syncthreads();
    return sqrtf(t) * 1.0001f;
}

// partial[b] = max over the block's rows of s - c * ||x||; the last block to finish writes
// scratch[kThr] = max(partial) and scratch[kNx] = ||x|| (atomicInc wraps the ticket to 0 for the
// next call).
__global__ void lm_head_screen_max_kernel(const float* __restrict__ y, const float* __restrict__ c,
                                          const half* __restrict__ x, float* __restrict__ scratch, int M,
                                          int K) {
    __shared__ float s_red[kMaxThreads / 32];
    __shared__ bool s_last;
    const float nx = row_norm(x, K, s_red);
    float m = -INFINITY;
    for (int r = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x); r < M;
         r += static_cast<int>(gridDim.x * blockDim.x))
        m = fmaxf(m, y[r] - (c[r] * nx));
    m = warp_max(m);
    if ((threadIdx.x & 31) == 0)
        s_red[threadIdx.x / 32] = m;
    __syncthreads();
    if (threadIdx.x == 0) {
        float b = -INFINITY;
        for (int w = 0; w < static_cast<int>(blockDim.x / 32); ++w)
            b = fmaxf(b, s_red[w]);
        scratch[blockIdx.x] = b;
        __threadfence();
        auto* ticket = reinterpret_cast<unsigned*>(scratch + kLmHeadScreenTicket);
        s_last = atomicInc(ticket, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!s_last || threadIdx.x != 0)
        return;
    __threadfence();
    float t = -INFINITY;
    for (int i = 0; i < static_cast<int>(gridDim.x); ++i)
        t = fmaxf(t, __ldcg(scratch + i));
    scratch[kLmHeadScreenThr] = t;
    scratch[kLmHeadScreenNx] = nx;
}

// fp8_head_mma_kernel<1, kNT, kU, float> on the tiles holding a candidate row; other tiles exit.
__global__ void __launch_bounds__(kThreads) lm_head_screen_exact_kernel(
    const uint8_t* __restrict__ W, const float* __restrict__ row_scales, const float* __restrict__ cb,
    const half* __restrict__ x, float* __restrict__ y, const float* __restrict__ scratch, int M, int K) {
    constexpr int MT = 1;
    constexpr int kAcc = MT * kNT * 4;
    __shared__ float s_red[kWarps - 1][kAcc][32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int n_base = blockIdx.x * kNT * 8;

    // Candidate check: a tile runs when one of its rows can reach T = max(s - c ||x||).
    const float thr = __ldcg(scratch + kLmHeadScreenThr);
    const float nx = __ldcg(scratch + kLmHeadScreenNx);
    bool cand = false;
    if (threadIdx.x < kNT * 8) {
        const int r = n_base + static_cast<int>(threadIdx.x);
        cand = r < M && y[r] + (cb[r] * nx) >= thr;
    }
    if (__syncthreads_or(cand) == 0)
        return;

    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_len = K / kWarps;
    const int k_begin = warp * k_len;
    const uint4* wp[kNT];
    bool w_ok[kNT];
#pragma unroll
    for (int j = 0; j < kNT; ++j) {
        const int r = n_base + (8 * j) + g;
        w_ok[j] = r < M;
        wp[j] = reinterpret_cast<const uint4*>(W + (static_cast<int64_t>(w_ok[j] ? r : 0) * K));
    }
    const uint4* xp[MT][2];
    bool x_ok[MT][2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int r = (h * 8) + g;
        x_ok[0][h] = r < 1;
        xp[0][h] = reinterpret_cast<const uint4*>(x);
    }
    float acc[MT][kNT][4];
#pragma unroll
    for (int j = 0; j < kNT; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e)
            acc[0][j][e] = 0.0f;
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
    const int k_end = k_begin + k_len;
    int k0 = k_begin;
    for (; k0 + (kU * 64) <= k_end; k0 += kU * 64) {
        uint4 wr[kU][kNT];
#pragma unroll
        for (int u = 0; u < kU; ++u)
#pragma unroll
            for (int j = 0; j < kNT; ++j)
                wr[u][j] = w_ok[j] ? __ldcs(wp[j] + ((k0 + (64 * u)) >> 4) + t) : zero;
#pragma unroll
        for (int u = 0; u < kU; ++u)
            mma_chunk<MT, kNT>(acc, wr[u], xp, x_ok, k0 + (64 * u), t);
    }
    for (; k0 < k_end; k0 += 64) {
        uint4 wr[kNT];
#pragma unroll
        for (int j = 0; j < kNT; ++j)
            wr[j] = w_ok[j] ? __ldcs(wp[j] + (k0 >> 4) + t) : zero;
        mma_chunk<MT, kNT>(acc, wr, xp, x_ok, k0, t);
    }
    if (warp > 0)
        stash_partials<MT, kNT>(acc, s_red[warp - 1], lane);
    __syncthreads();
    if (warp != 0)
        return;
    add_partials<MT, kNT>(acc, s_red, lane);
    store_rows<MT, kNT>(acc, row_scales, y, M, 1, n_base, g, t);
}

}  // namespace

bool lm_head_screen_bound(const void* w8, const float* row_scales, const NvFP4QuantResult& w4, float* c,
                          int M, int K, cudaStream_t stream) {
    if (!w8 || !row_scales || !w4.packed_data || !w4.micro_scales || !c || M <= 0 || K % 16 != 0 ||
        w4.N < M || w4.K != K)
        return false;
    constexpr int kRowsPerBlock = 8;
    lm_head_screen_bound_kernel<<<(M + kRowsPerBlock - 1) / kRowsPerBlock, kRowsPerBlock * 32, 0, stream>>>(
        static_cast<const uint8_t*>(w8), row_scales, static_cast<const uint8_t*>(w4.packed_data),
        static_cast<const uint8_t*>(w4.micro_scales), w4.tensor_scale, c, M, K);
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

bool lm_head_screen_exact(const void* w8, const float* row_scales, const float* c, const half* x, float* y,
                          float* scratch, int M, int K, cudaStream_t stream) {
    if (!w8 || !row_scales || !c || !x || !y || !scratch || M <= 0 || K % (64 * kWarps) != 0)
        return false;
    lm_head_screen_max_kernel<<<kLmHeadScreenPartials, kMaxThreads, 0, stream>>>(y, c, x, scratch, M, K);
    IMP_CUDA_CHECK_LAUNCH();
    const int blocks = (M + (kNT * 8) - 1) / (kNT * 8);
    lm_head_screen_exact_kernel<<<blocks, kThreads, 0, stream>>>(static_cast<const uint8_t*>(w8), row_scales,
                                                                 c, x, y, scratch, M, K);
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

}  // namespace imp
