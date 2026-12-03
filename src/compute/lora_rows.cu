// LoRA delta over row-strided fp16 buffers: t = x . A^T, y += scale * t . B^T (compute/lora_rows.h).
// The decode GEMV of executor_lora.cpp is the rows = 1 case of these kernels. The gathered pair (roadmap
// row 129) runs the same per-row device code with the adapter picked per row, so a row's bits do not
// depend on which adapters share its batch.

#include "compute/lora_rows.h"

#include "core/logging.h"

#include <algorithm>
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

// This thread's share of dot(arow, xrow). Vec: K and ldx multiples of 8, A and x 16-byte aligned; 4 x
// 16-byte loads in flight per thread (the scalar loop took 12.2 us per call on Looped-Qwen3.8 decode,
// 264 calls per token).
template <bool Vec>
__device__ __forceinline__ float a_partial(const half* __restrict__ arow, const half* __restrict__ xrow,
                                           int K) {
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
    return acc;
}

// Block sum of acc (warp butterfly, then warps 0..7 in order); thread 0 stores it.
__device__ __forceinline__ void block_sum_store(float acc, float* __restrict__ dst) {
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
        *dst = s;
    }
}

// *yi += scale * dot(brow, trow) over r, rounded to fp16 once.
__device__ __forceinline__ void b_apply(const half* __restrict__ brow, const float* __restrict__ trow,
                                        half* __restrict__ yi, float scale, int r) {
    float acc = 0.0f;
    for (int k = 0; k < r; k++)
        acc += __half2float(brow[k]) * trow[k];
    *yi = __float2half(__half2float(*yi) + (scale * acc));
}

// t[row][j] = dot(A[j, :], x[row, :]), fp32: one block per (rank row j, row).
template <bool Vec>
__global__ void lora_rows_a_k(const half* __restrict__ A, const half* __restrict__ x, int ldx,
                              float* __restrict__ t, int r, int K) {
    const int j = blockIdx.x;
    if (j >= r)
        return;
    const float acc = a_partial<Vec>(A + (static_cast<int64_t>(j) * K),
                                     x + (static_cast<int64_t>(blockIdx.y) * ldx), K);
    block_sum_store(acc, t + (static_cast<int64_t>(blockIdx.y) * r) + j);
}

// y[row][i] += scale * dot(B[i, :], t[row, :]): r is tiny, one thread per output column.
__global__ void lora_rows_b_k(const half* __restrict__ B, const float* __restrict__ t, half* __restrict__ y,
                              int ldy, float scale, int N, int r) {
    const int i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i >= N)
        return;
    b_apply(B + (static_cast<int64_t>(i) * r), t + (static_cast<int64_t>(blockIdx.y) * r),
            y + (static_cast<int64_t>(blockIdx.y) * ldy) + i, scale, r);
}

// Gathered A: block (j, row) of the row's own adapter; base rows, absent pairs and j past the adapter's
// rank exit before the first load. The Vec predicate is the host one of lora_delta_rows, per adapter.
__global__ void lora_gather_a_k(const LoraSlotPair* __restrict__ table, const int* __restrict__ row_slot,
                                const half* __restrict__ x, int ldx, float* __restrict__ t, int ldt, int K) {
    const int slot = row_slot[blockIdx.y];
    if (slot < 0)
        return;
    const LoraSlotPair p = table[slot];
    const int j = blockIdx.x;
    if (p.A == nullptr || p.B == nullptr || j >= p.r)
        return;
    const half* arow = static_cast<const half*>(p.A) + (static_cast<int64_t>(j) * K);
    const half* xrow = x + (static_cast<int64_t>(blockIdx.y) * ldx);
    const bool vec = K % 8 == 0 && ldx % 8 == 0 &&
                     ((reinterpret_cast<uintptr_t>(p.A) | reinterpret_cast<uintptr_t>(x)) % 16) == 0;
    const float acc = vec ? a_partial<true>(arow, xrow, K) : a_partial<false>(arow, xrow, K);
    block_sum_store(acc, t + (static_cast<int64_t>(blockIdx.y) * ldt) + j);
}

__global__ void lora_gather_b_k(const LoraSlotPair* __restrict__ table, const int* __restrict__ row_slot,
                                const float* __restrict__ t, int ldt, half* __restrict__ y, int ldy, int N) {
    const int slot = row_slot[blockIdx.y];
    if (slot < 0)
        return;
    const LoraSlotPair p = table[slot];
    const int i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (p.A == nullptr || p.B == nullptr || p.r <= 0 || i >= N)
        return;
    b_apply(static_cast<const half*>(p.B) + (static_cast<int64_t>(i) * p.r),
            t + (static_cast<int64_t>(blockIdx.y) * ldt), y + (static_cast<int64_t>(blockIdx.y) * ldy) + i,
            p.scale, p.r);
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

void lora_delta_rows_gathered(const LoraGatherArgs& a, cudaStream_t s) {
    if (a.rows <= 0 || a.max_r <= 0)
        return;
    constexpr int kRowsPerLaunch = 65535;  // gridDim.y limit: longer prefills run in row chunks
    for (int r0 = 0; r0 < a.rows; r0 += kRowsPerLaunch) {
        const int n = std::min(kRowsPerLaunch, a.rows - r0);
        const int* slot = a.row_slot + r0;
        const half* x = a.x + (static_cast<int64_t>(r0) * a.ldx);
        float* t = a.t + (static_cast<int64_t>(r0) * a.max_r);
        half* y = a.y + (static_cast<int64_t>(r0) * a.ldy);
        lora_gather_a_k<<<dim3(a.max_r, n), kThreads, 0, s>>>(a.table, slot, x, a.ldx, t, a.max_r, a.K);
        IMP_CUDA_CHECK_LAUNCH();
        lora_gather_b_k<<<dim3((a.N + kThreads - 1) / kThreads, n), kThreads, 0, s>>>(a.table, slot, t,
                                                                                      a.max_r, y, a.ldy, a.N);
        IMP_CUDA_CHECK_LAUNCH();
    }
}

}  // namespace imp
