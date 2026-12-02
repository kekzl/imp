// LoRA delta over row-strided fp16 buffers: t = x . A^T, y += scale * t . B^T (compute/lora_rows.h).
// The decode GEMV of executor_lora.cpp is the rows = 1 case of these kernels.

#include "compute/lora_rows.h"

#include "core/logging.h"

#include <cstdint>

namespace imp {

namespace {

constexpr int kThreads = 256;
constexpr int kInFlight = 4;  // 16-byte loads in flight per thread and operand

__device__ __forceinline__ float dot8(const uint4& a, const uint4& b) {
    const half2* ah = reinterpret_cast<const half2*>(&a);
    const half2* bh = reinterpret_cast<const half2*>(&b);
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 af = __half22float2(ah[i]), bf = __half22float2(bh[i]);
        s = fmaf(af.x, bf.x, s);
        s = fmaf(af.y, bf.y, s);
    }
    return s;
}

// t[row][j] = dot(A[j, :], x[row, :]), fp32: one block per (rank row j, row). Vec: K and ldx multiples
// of 8, A and x 16-byte aligned; 4 x 16-byte loads in flight per thread (the scalar loop took 12.2 us
// per call on Looped-Qwen3.8 decode, 264 calls per token).
template <bool Vec>
__global__ void lora_rows_a_k(const half* __restrict__ A, const half* __restrict__ x, int ldx,
                              float* __restrict__ t, int r, int K) {
    const int j = blockIdx.x;
    if (j >= r)
        return;
    const half* arow = A + (static_cast<int64_t>(j) * K);
    const half* xrow = x + (static_cast<int64_t>(blockIdx.y) * ldx);
    float acc = 0.0f;
    if constexpr (Vec) {
        const uint4* a4 = reinterpret_cast<const uint4*>(arow);
        const uint4* x4 = reinterpret_cast<const uint4*>(xrow);
        const int n8 = K / 8;
        for (int base = threadIdx.x; base < n8; base += kInFlight * kThreads) {
            uint4 av[kInFlight], xv[kInFlight];
#pragma unroll
            for (int u = 0; u < kInFlight; ++u) {
                const int i = base + (u * kThreads);
                av[u] = i < n8 ? a4[i] : make_uint4(0, 0, 0, 0);
                xv[u] = i < n8 ? x4[i] : make_uint4(0, 0, 0, 0);
            }
#pragma unroll
            for (int u = 0; u < kInFlight; ++u)
                acc += dot8(av[u], xv[u]);
        }
    } else {
        for (int k = threadIdx.x; k < K; k += kThreads)
            acc += __half2float(arow[k]) * __half2float(xrow[k]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        acc += __shfl_xor_sync(0xffffffffu, acc, o);
    __shared__ float red[kThreads / 32];
    if ((threadIdx.x & 31) == 0)
        red[threadIdx.x >> 5] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < kThreads / 32; ++w)
            s += red[w];
        t[(static_cast<int64_t>(blockIdx.y) * r) + j] = s;
    }
}

// y[row][i] += scale * dot(B[i, :], t[row, :]): r is tiny, one thread per output column.
__global__ void lora_rows_b_k(const half* __restrict__ B, const float* __restrict__ t, half* __restrict__ y,
                              int ldy, float scale, int N, int r) {
    const int i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i >= N)
        return;
    const half* brow = B + (static_cast<int64_t>(i) * r);
    const float* trow = t + (static_cast<int64_t>(blockIdx.y) * r);
    half* yrow = y + (static_cast<int64_t>(blockIdx.y) * ldy);
    float acc = 0.0f;
    for (int k = 0; k < r; k++)
        acc += __half2float(brow[k]) * trow[k];
    yrow[i] = __float2half(__half2float(yrow[i]) + (scale * acc));
}

}  // namespace

void lora_delta_rows(const LoraRowsArgs& a, cudaStream_t s) {
    if (a.rows <= 0 || a.r <= 0)
        return;
    const bool vec = a.K % 8 == 0 && a.ldx % 8 == 0 &&
                     ((reinterpret_cast<uintptr_t>(a.A) | reinterpret_cast<uintptr_t>(a.x)) % 16) == 0;
    if (vec)
        lora_rows_a_k<true><<<dim3(a.r, a.rows), kThreads, 0, s>>>(a.A, a.x, a.ldx, a.t, a.r, a.K);
    else
        lora_rows_a_k<false><<<dim3(a.r, a.rows), kThreads, 0, s>>>(a.A, a.x, a.ldx, a.t, a.r, a.K);
    IMP_CUDA_CHECK_LAUNCH();
    lora_rows_b_k<<<dim3((a.N + kThreads - 1) / kThreads, a.rows), kThreads, 0, s>>>(a.B, a.t, a.y, a.ldy,
                                                                                     a.scale, a.N, a.r);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp
