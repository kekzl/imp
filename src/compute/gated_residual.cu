// Qwen4Exp gated residual kernels. See gated_residual.h for the math.

#include "compute/gated_residual.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>
#include <utility>

#include "compute/gemm_internal_device.cuh"
#include "core/logging.h"

namespace imp {

namespace {

constexpr int kThreads = 256;
constexpr int kMaxHc = 8;  // hc_read_decode_kernel stream registers
// Weight rows per hc_read_decode_kernel block, at most (smem cap): Qwen4-35B-A3B 1 / 2 / 4 rows =
// 7.05 / 5.21 us per call, 1 stream 256.0 / 265.6 / 267.3 tok/s.
constexpr int kHcReadRowsMax = 4;

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

// (pointer, bytes) of an optional prefetch tensor; {nullptr, 0} = none.
std::pair<const char*, size_t> l2_span_(const Tensor* t) {
    if (t == nullptr)
        return {nullptr, 0};
    return {static_cast<const char*>(t->data), t->nbytes()};
}

// One block per (row, stream): RMS over d elements, then x / rms * (1 + w).
__global__ void hc_grouped_rmsnorm_kernel(const half* __restrict__ x, const half* __restrict__ w,
                                          half* __restrict__ out, int hc, int d, float eps) {
    const int row = blockIdx.x / hc;
    const int s = blockIdx.x % hc;
    const size_t base = ((static_cast<size_t>(row) * hc) + s) * d;
    const half* xr = x + base;
    const half* wr = w + (static_cast<size_t>(s) * d);
    half* orow = out + base;

    float sum = 0.0f;
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        const float v = __half2float(xr[j]);
        sum += v * v;
    }
    __shared__ float red[kThreads / 32];
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if ((threadIdx.x & 31) == 0)
        red[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = (threadIdx.x < blockDim.x / 32) ? red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_xor_sync(0xffffffffu, v, off);
        if (threadIdx.x == 0)
            red[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf((red[0] / static_cast<float>(d)) + eps);
    for (int j = threadIdx.x; j < d; j += blockDim.x)
        orow[j] = __float2half(__half2float(xr[j]) * inv * (1.0f + __half2float(wr[j])));
}

// One block, one row: out[j] = sum over s of x[s*d + j] / rms(x[s]) * (1 + w[s*d + j]).
__global__ void hc_norm_sum_kernel(const half* __restrict__ x, const half* __restrict__ w,
                                   half* __restrict__ out, int hc, int d, float eps) {
    __shared__ float red[kThreads / 32];
    __shared__ float inv[kMaxHc];
    for (int s = 0; s < hc; ++s) {
        float sum = 0.0f;
        for (int j = threadIdx.x; j < d; j += blockDim.x) {
            const float v = __half2float(x[(static_cast<size_t>(s) * d) + j]);
            sum += v * v;
        }
        for (int off = 16; off > 0; off >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, off);
        if ((threadIdx.x & 31) == 0)
            red[threadIdx.x >> 5] = sum;
        __syncthreads();
        if (threadIdx.x == 0) {
            float v = 0.0f;
            for (int q = 0; q < kThreads / 32; ++q)
                v += red[q];
            inv[s] = rsqrtf((v / static_cast<float>(d)) + eps);
        }
        __syncthreads();
    }
    for (int j = threadIdx.x; j < d; j += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < hc; ++s) {
            const size_t k = (static_cast<size_t>(s) * d) + j;
            acc += __half2float(x[k]) * inv[s] * (1.0f + __half2float(w[k]));
        }
        out[j] = __float2half(acc);
    }
}

__device__ __forceinline__ void cp16_(half* dst, const half* src) {
    const auto s = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(s), "l"(src) : "memory");
}

// Block-wide inv[s] = 1 / rms(x[s*d : s*d + d]) for the hc streams of one smem row, in
// hc_grouped_rmsnorm_kernel's order (thread t: j = t, t + 256, ...; xor tree; warp 0 over warps).
__device__ __forceinline__ void stream_inv_rms_(const half* sx, int hc, int d, float eps,
                                                float (&red)[kMaxHc][kThreads / 32], float (&inv)[kMaxHc]) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float part[kMaxHc] = {};
    for (int j = threadIdx.x; j < d; j += kThreads) {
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
            float v = (lane < blockDim.x / 32) ? red[s][lane] : 0.0f;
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

// Decode (n = 1) hc_read front end: grouped RMSNorm + [down; inject] GEMV + silu / 2*sigmoid.
// rows_per_block (<= kHcReadRowsMax) weight rows per block, 256 threads, warp r dots row r. x, w and the
// rows are cp.async-staged at entry (one DRAM round trip; the scalar L2 loads of the norm cost 9.1 us per
// call). Same op order as hc_grouped_rmsnorm_kernel + gemv_fp16_kernel (sm_120 path) + the epilogue
// kernels: bit-identical.
__global__ void hc_read_decode_kernel(const half* __restrict__ x, const half* __restrict__ w,
                                      const half* __restrict__ down, const half* __restrict__ inject,
                                      half* __restrict__ normed, half* __restrict__ low,
                                      half* __restrict__ inj, int hc, int d, int lowrank, int n_rows,
                                      int rows_per_block, float eps, float inv_hc,
                                      const char* __restrict__ pf, size_t pf_bytes) {
    // blockIdx.y: token row (verify rows; the decode step launches one), its own x, normed, low and inj rows.
    {
        const auto t = static_cast<int64_t>(blockIdx.y);
        x += t * hc * d;
        normed += t * hc * d;
        low += t * lowrank;
        if (inj != nullptr)
            inj += t * (n_rows - lowrank);
        if (t != 0)
            pf_bytes = 0;
    }
    extern __shared__ __align__(16) half s_x[];  // [K] x, then normed in place; [K] w; [rows][K] weight rows
    __shared__ float red[kMaxHc][kThreads / 32];
    __shared__ float inv[kMaxHc];
    const int K = hc * d;
    half* s_w = s_x + K;
    half* s_a = s_w + K;
    const int row0 = static_cast<int>(blockIdx.x) * rows_per_block;
    const int rows = min(rows_per_block, n_rows - row0);
    for (int c = threadIdx.x * 8; c < K; c += kThreads * 8) {
        cp16_(s_x + c, x + c);
        cp16_(s_w + c, w + c);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    for (int r = 0; r < rows; ++r) {
        const int row = row0 + r;
        const half* A_row = row < lowrank ? down + (static_cast<size_t>(row) * K)
                                          : inject + (static_cast<size_t>(row - lowrank) * K);
        half* s_row = s_a + (static_cast<ptrdiff_t>(r) * K);
        for (int c = threadIdx.x * 8; c < K; c += kThreads * 8)
            cp16_(s_row + c, A_row + c);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 1;" ::: "memory");
    __syncthreads();

    stream_inv_rms_(s_x, hc, d, eps, red, inv);
    // 8 halves per thread step (d % 8 == 0: one stream per vector), in place over x.
    for (int j = threadIdx.x * 8; j < K; j += kThreads * 8) {
        const float sc = inv[j / d];
        const float4 xv = *reinterpret_cast<const float4*>(s_x + j);
        const float4 wv = *reinterpret_cast<const float4*>(s_w + j);
        const half* xh = reinterpret_cast<const half*>(&xv);
        const half* wh = reinterpret_cast<const half*>(&wv);
        float4 ov;
        half* oh = reinterpret_cast<half*>(&ov);
#pragma unroll
        for (int q = 0; q < 8; ++q)
            oh[q] = __float2half(__half2float(xh[q]) * sc * (1.0f + __half2float(wh[q])));
        *reinterpret_cast<float4*>(s_x + j) = ov;
        if (blockIdx.x == 0)
            *reinterpret_cast<float4*>(normed + j) = ov;
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    const int r = static_cast<int>(threadIdx.x) / 32;
    // L2 prefetch of the next kernel's weights (hc_up_mix_decode's up), issued once this block's rows landed:
    // this kernel is latency-bound (hot = cold 4.5 us). Qwen4 1 stream: up_mix 304 -> 185, hc_read 397 -> 410
    // us per step; issued at entry it delayed this kernel's own loads (hc_read 396 -> 540 us).
    for (size_t o = ((static_cast<size_t>(blockIdx.x) * kThreads) + threadIdx.x) * 128; o < pf_bytes;
         o += static_cast<size_t>(gridDim.x) * kThreads * 128)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + o));
    if (r >= rows)
        return;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const float sum = warp_dot_smem_(s_a + (static_cast<ptrdiff_t>(r) * K), s_x, K, lane);
    if (lane != 0)
        return;
    const int row = row0 + r;
    const float y = __half2float(__float2half(sum)) * inv_hc;
    if (row < lowrank)
        low[row] = __float2half(y * sigmoidf_(y));
    else
        inj[row - lowrank] = __float2half(2.0f * sigmoidf_(y));
}

// Decode (n = 1) hc_read back end: mixw = low @ up^T and hc_mix in one kernel, one warp per column j.
// Every up row keeps gemv_fp16_kernel's lane order and the mix hc_mix_kernel's: bit-identical.
template <int HC>
__global__ void hc_up_mix_decode_kernel(const half* __restrict__ low, const half* __restrict__ up,
                                        const half* __restrict__ normed, half* __restrict__ out,
                                        half* __restrict__ out2, half* __restrict__ out3, int d, int lowrank,
                                        int hc) {
    {
        const auto t = static_cast<int64_t>(blockIdx.y);  // token row, see hc_read_decode_kernel
        low += t * lowrank;
        normed += t * hc * d;
        out += t * d;
        if (out2)
            out2 += t * d;
        if (out3)
            out3 += t * d;
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = (blockIdx.x * (kThreads / 32)) + warp;
    if (j >= d)
        return;
    const float4* x_v = reinterpret_cast<const float4*>(low);
    float sum[HC] = {};
    for (int i = lane; i < lowrank / 16; i += 32) {
        const size_t i2 = 2 * static_cast<size_t>(i);
        float4 a0[HC], a1[HC];
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const float4* A_v = reinterpret_cast<const float4*>(
                up + (((static_cast<size_t>(s) * d) + j) * lowrank));
            a0[s] = A_v[i2];
            a1[s] = A_v[i2 + 1];
        }
        const float4 x0 = x_v[i2], x1 = x_v[i2 + 1];
        const half2* x0h = reinterpret_cast<const half2*>(&x0);
        const half2* x1h = reinterpret_cast<const half2*>(&x1);
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const half2* a0h = reinterpret_cast<const half2*>(&a0[s]);
            const half2* a1h = reinterpret_cast<const half2*>(&a1[s]);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const half2 p = __hmul2(a0h[q], x0h[q]);
                sum[s] += __half2float(p.x) + __half2float(p.y);
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const half2 p = __hmul2(a1h[q], x1h[q]);
                sum[s] += __half2float(p.x) + __half2float(p.y);
            }
        }
    }
#pragma unroll
    for (int s = 0; s < HC; ++s)
        sum[s] = warp_reduce_sum(sum[s]);
    if (lane != 0)
        return;
    float acc = 0.0f;
#pragma unroll
    for (int s = 0; s < HC; ++s) {
        const half y = __float2half(sum[s]);
        acc += sigmoidf_(__half2float(y)) * __half2float(normed[(static_cast<size_t>(s) * d) + j]);
    }
    const half r = __float2half(acc / static_cast<float>(hc));
    out[j] = r;
    if (out2)
        out2[j] = r;
    if (out3)
        out3[j] = r;
}

// hc_sub + hc_inject_add in one pass: hidden[t, s*d + j] += half(h - mixed)[t, j] * inj[t, s].
__global__ void hc_write_kernel(half* __restrict__ hidden, const half* __restrict__ h,
                                const half* __restrict__ mixed, const half* __restrict__ inj, int hc, int d,
                                int64_t total) {
    const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i >= total)
        return;
    const int64_t t = i / (static_cast<int64_t>(hc) * d);
    const int64_t rem = i - (t * hc * d);
    const int s = static_cast<int>(rem / d);
    const int j = static_cast<int>(rem - (static_cast<int64_t>(s) * d));
    const int64_t k = (t * d) + j;
    const half out = __float2half(__half2float(h[k]) - __half2float(mixed[k]));
    const float g = __half2float(inj[(t * hc) + s]);
    const float o = __half2float(out);
    hidden[i] = __float2half(__half2float(hidden[i]) + (o * g));
}

__global__ void hc_silu_div_kernel(half* __restrict__ x, float inv_hc, int64_t n) {
    const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i < n) {
        const float v = __half2float(x[i]) * inv_hc;
        x[i] = __float2half(v * sigmoidf_(v));
    }
}

// Grid over n*d; loop over the hc streams.
__global__ void hc_mix_kernel(const half* __restrict__ mixw, const half* __restrict__ normed,
                              half* __restrict__ out, half* __restrict__ out2, half* __restrict__ out3,
                              int hc, int d, int64_t nd) {
    const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i >= nd)
        return;
    const int64_t t = i / d;
    const int j = static_cast<int>(i - (t * d));
    const size_t base = (static_cast<size_t>(t) * hc * d) + j;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        const size_t k = base + (static_cast<size_t>(s) * d);
        acc += sigmoidf_(__half2float(mixw[k])) * __half2float(normed[k]);
    }
    const half r = __float2half(acc / static_cast<float>(hc));
    out[i] = r;
    if (out2)
        out2[i] = r;
    if (out3)
        out3[i] = r;
}

__global__ void hc_inject_weights_kernel(half* __restrict__ inj, float inv_hc, int64_t n) {
    const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i < n)
        inj[i] = __float2half(2.0f * sigmoidf_(__half2float(inj[i]) * inv_hc));
}

// Grid over n*hc*d.
__global__ void hc_inject_add_kernel(half* __restrict__ hidden, const half* __restrict__ out,
                                     const half* __restrict__ inj, int hc, int d, int64_t total) {
    const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i >= total)
        return;
    const int64_t t = i / (static_cast<int64_t>(hc) * d);
    const int64_t rem = i - (t * hc * d);
    const int s = static_cast<int>(rem / d);
    const int j = static_cast<int>(rem - (static_cast<int64_t>(s) * d));
    const float g = __half2float(inj[(t * hc) + s]);
    const float o = __half2float(out[(t * d) + j]);
    hidden[i] = __float2half(__half2float(hidden[i]) + (o * g));
}

__global__ void hc_sub_kernel(const half* __restrict__ a, const half* __restrict__ b, half* __restrict__ out,
                              int64_t n) {
    const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i < n)
        out[i] = __float2half(__half2float(a[i]) - __half2float(b[i]));
}

__global__ void hc_repeat_kernel(const half* __restrict__ src, half* __restrict__ dst, int hc, int d,
                                 int64_t total) {
    const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i >= total)
        return;
    const int64_t t = i / (static_cast<int64_t>(hc) * d);
    const int j = static_cast<int>((i - (t * hc * d)) % d);
    dst[i] = src[(t * d) + j];
}

inline int blocks_for(int64_t n) { return static_cast<int>((n + kThreads - 1) / kThreads); }

}  // namespace

void hc_grouped_rmsnorm(const Tensor& x, const Tensor& w, Tensor& out, int hc, int d, float eps,
                        cudaStream_t stream) {
    const int rows = static_cast<int>(x.shape[0]);
    if (rows == 0)
        return;
    hc_grouped_rmsnorm_kernel<<<rows * hc, kThreads, 0, stream>>>(
        static_cast<const half*>(x.data), static_cast<const half*>(w.data), static_cast<half*>(out.data), hc, d,
        eps);
    IMP_CUDA_CHECK_LAUNCH();
}

bool hc_norm_sum(const half* x, const half* w, half* out, int hc, int d, float eps, cudaStream_t stream) {
    if (x == nullptr || w == nullptr || out == nullptr || hc <= 0 || hc > kMaxHc || d <= 0)
        return false;
    hc_norm_sum_kernel<<<1, kThreads, 0, stream>>>(x, w, out, hc, d, eps);
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

void hc_silu_div(Tensor& x, int hc, cudaStream_t stream) {
    const int64_t n = x.numel();
    if (n == 0)
        return;
    hc_silu_div_kernel<<<blocks_for(n), kThreads, 0, stream>>>(static_cast<half*>(x.data),
                                                               1.0f / static_cast<float>(hc), n);
    IMP_CUDA_CHECK_LAUNCH();
}

void hc_mix(const Tensor& mixw, const Tensor& normed, Tensor& out, int hc, int d, cudaStream_t stream,
            Tensor* out2, Tensor* out3) {
    const int64_t nd = out.numel();
    if (nd == 0)
        return;
    hc_mix_kernel<<<blocks_for(nd), kThreads, 0, stream>>>(static_cast<const half*>(mixw.data),
                                                           static_cast<const half*>(normed.data),
                                                           static_cast<half*>(out.data),
                                                           out2 ? static_cast<half*>(out2->data) : nullptr,
                                                           out3 ? static_cast<half*>(out3->data) : nullptr,
                                                           hc, d, nd);
    IMP_CUDA_CHECK_LAUNCH();
}

namespace {
// Token rows of x / normed / low / inj dense in their own columns (n_tok = 1 reads one row).
bool hc_read_rows_dense(const Tensor& x, const Tensor& normed, const Tensor& low, const Tensor* inject,
                        const Tensor& inj, int64_t K, int64_t lowrank, int64_t n_inj, int n_tok) {
    const auto dense = [n_tok](const Tensor& t, int64_t cols) {
        return n_tok == 1 || (t.shape[0] == n_tok && t.stride[0] == cols);
    };
    return x.shape[0] == n_tok && dense(x, K) && dense(normed, K) && dense(low, lowrank) &&
           (inject == nullptr || dense(inj, n_inj));
}

// F16 operands, 16-byte aligned, hc <= kMaxHc, K = hc * d in 16s, down / inject [*, K].
bool hc_read_layout_ok(const Tensor& x, const Tensor& w, const Tensor& down, const Tensor* inject,
                       const Tensor& normed, int hc, int d) {
    const int64_t K = static_cast<int64_t>(hc) * d;
    const auto a16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; };
    const bool inject_ok = inject == nullptr ||
                           (a16(inject->data) && inject->qtype == QType::F16 && inject->shape[1] == K);
    return inject_ok && hc <= kMaxHc && K % 16 == 0 && d % 8 == 0 && a16(x.data) && a16(w.data) &&
           a16(normed.data) && a16(down.data) && down.qtype == QType::F16 && x.qtype == QType::F16 &&
           w.qtype == QType::F16 && down.shape[1] == K;
}

bool hc_read_decode_n(const Tensor& x, const Tensor& w, const Tensor& down, const Tensor* inject,
                      Tensor& normed, Tensor& low, Tensor& inj, int hc, int d, float eps, cudaStream_t stream,
                      const Tensor* prefetch, int n_tok) {
    const int K = hc * d;
    const int lowrank = static_cast<int>(down.shape[0]);
    const int n_inj = inject ? static_cast<int>(inject->shape[0]) : 0;
    // x, w and as many weight rows as kMaxSmem holds (<= kHcReadRowsMax): 4 rows = 96 KiB at Qwen4's
    // K = 8192 (65 blocks for 260 rows), 2 rows at Flash-Next's K = 10240.
    constexpr size_t kMaxSmem = size_t{96} * 1024;
    const size_t row_bytes = static_cast<size_t>(K) * sizeof(half);
    const int rows_per_block = std::clamp(static_cast<int>(kMaxSmem / std::max<size_t>(row_bytes, 1)) - 2, 1,
                                          kHcReadRowsMax);
    const size_t smem = (2 + static_cast<size_t>(rows_per_block)) * row_bytes;
    static const bool smem_ok = cudaFuncSetAttribute(hc_read_decode_kernel,
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                     static_cast<int>(kMaxSmem)) == cudaSuccess;
    if (!smem_ok || smem > kMaxSmem ||
        !hc_read_rows_dense(x, normed, low, inject, inj, K, lowrank, n_inj, n_tok) ||
        !hc_read_layout_ok(x, w, down, inject, normed, hc, d))
        return false;
    const int n_rows = lowrank + n_inj;
    hc_read_decode_kernel<<<dim3((n_rows + rows_per_block - 1) / rows_per_block, n_tok), kThreads, smem,
                            stream>>>(static_cast<const half*>(x.data), static_cast<const half*>(w.data),
                                      static_cast<const half*>(down.data),
                                      inject ? static_cast<const half*>(inject->data) : nullptr,
                                      static_cast<half*>(normed.data), static_cast<half*>(low.data),
                                      inject ? static_cast<half*>(inj.data) : nullptr, hc, d, lowrank, n_rows,
                                      rows_per_block, eps, 1.0f / static_cast<float>(hc),
                                      l2_span_(prefetch).first, l2_span_(prefetch).second);
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

bool hc_up_mix_decode_n(const Tensor& low, const Tensor& up, const Tensor& normed, Tensor& out, int hc, int d,
                        cudaStream_t stream, Tensor* out2, Tensor* out3, int n_tok) {
    const int lowrank = static_cast<int>(up.shape[1]);
    const auto a16 = [](const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; };
    const auto dense = [n_tok](const Tensor* t, int64_t cols) {
        return t == nullptr || n_tok == 1 || (t->shape[0] == n_tok && t->stride[0] == cols);
    };
    if (!dense(&low, lowrank) || !dense(&normed, static_cast<int64_t>(hc) * d) || !dense(&out, d) ||
        !dense(out2, d) || !dense(out3, d))
        return false;
    if (hc != 4 || low.shape[0] != n_tok || out.shape[0] != n_tok || lowrank % 16 != 0 ||
        low.shape[1] != lowrank || up.shape[0] != static_cast<int64_t>(hc) * d || up.qtype != QType::F16 ||
        low.qtype != QType::F16 || normed.qtype != QType::F16 || !a16(low.data) || !a16(up.data))
        return false;
    hc_up_mix_decode_kernel<4>
        <<<dim3((d + (kThreads / 32) - 1) / (kThreads / 32), n_tok), kThreads, 0, stream>>>(
            static_cast<const half*>(low.data), static_cast<const half*>(up.data),
            static_cast<const half*>(normed.data), static_cast<half*>(out.data),
            out2 ? static_cast<half*>(out2->data) : nullptr, out3 ? static_cast<half*>(out3->data) : nullptr,
            d, lowrank, hc);
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}
}  // namespace

bool hc_read_decode(const Tensor& x, const Tensor& w, const Tensor& down, const Tensor* inject,
                    Tensor& normed, Tensor& low, Tensor& inj, int hc, int d, float eps, cudaStream_t stream,
                    const Tensor* prefetch) {
    return hc_read_decode_n(x, w, down, inject, normed, low, inj, hc, d, eps, stream, prefetch, 1);
}

bool hc_up_mix_decode(const Tensor& low, const Tensor& up, const Tensor& normed, Tensor& out, int hc, int d,
                      cudaStream_t stream, Tensor* out2, Tensor* out3) {
    return hc_up_mix_decode_n(low, up, normed, out, hc, d, stream, out2, out3, 1);
}

bool hc_read_decode_rows(const Tensor& x, const Tensor& w, const Tensor& down, const Tensor* inject,
                         Tensor& normed, Tensor& low, Tensor& inj, int hc, int d, float eps,
                         cudaStream_t stream, const Tensor* prefetch) {
    const int n = static_cast<int>(x.shape[0]);
    return n >= 2 && n <= kHcDecodeRowsMax &&
           hc_read_decode_n(x, w, down, inject, normed, low, inj, hc, d, eps, stream, prefetch, n);
}

bool hc_up_mix_decode_rows(const Tensor& low, const Tensor& up, const Tensor& normed, Tensor& out, int hc,
                           int d, cudaStream_t stream, Tensor* out2, Tensor* out3) {
    const int n = static_cast<int>(low.shape[0]);
    return n >= 2 && n <= kHcDecodeRowsMax &&
           hc_up_mix_decode_n(low, up, normed, out, hc, d, stream, out2, out3, n);
}

void hc_write(Tensor& hidden, const Tensor& h, const Tensor& mixed, const Tensor& inj, int hc, int d,
              cudaStream_t stream) {
    const int64_t total = hidden.numel();
    if (total == 0)
        return;
    hc_write_kernel<<<blocks_for(total), kThreads, 0, stream>>>(static_cast<half*>(hidden.data),
                                                                static_cast<const half*>(h.data),
                                                                static_cast<const half*>(mixed.data),
                                                                static_cast<const half*>(inj.data), hc, d,
                                                                total);
    IMP_CUDA_CHECK_LAUNCH();
}

void hc_inject_weights(Tensor& inj, int hc, cudaStream_t stream) {
    const int64_t n = inj.numel();
    if (n == 0)
        return;
    hc_inject_weights_kernel<<<blocks_for(n), kThreads, 0, stream>>>(static_cast<half*>(inj.data),
                                                                     1.0f / static_cast<float>(hc), n);
    IMP_CUDA_CHECK_LAUNCH();
}

void hc_inject_add(Tensor& hidden, const Tensor& out, const Tensor& inj, int hc, int d, cudaStream_t stream) {
    const int64_t total = hidden.numel();
    if (total == 0)
        return;
    hc_inject_add_kernel<<<blocks_for(total), kThreads, 0, stream>>>(
        static_cast<half*>(hidden.data), static_cast<const half*>(out.data), static_cast<const half*>(inj.data),
        hc, d, total);
    IMP_CUDA_CHECK_LAUNCH();
}

void hc_sub(const Tensor& a, const Tensor& b, Tensor& out, cudaStream_t stream) {
    const int64_t n = out.numel();
    if (n == 0)
        return;
    hc_sub_kernel<<<blocks_for(n), kThreads, 0, stream>>>(static_cast<const half*>(a.data),
                                                          static_cast<const half*>(b.data),
                                                          static_cast<half*>(out.data), n);
    IMP_CUDA_CHECK_LAUNCH();
}

void hc_repeat(const Tensor& src, Tensor& dst, int hc, int d, cudaStream_t stream) {
    const int64_t total = dst.numel();
    if (total == 0)
        return;
    hc_repeat_kernel<<<blocks_for(total), kThreads, 0, stream>>>(static_cast<const half*>(src.data),
                                                                 static_cast<half*>(dst.data), hc, d, total);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp
