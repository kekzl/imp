// Spec-verify rows of the gated residual: the weights are staged once per block for every token row.

#include "compute/gated_residual_rows.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cstdint>

#include "compute/gated_residual_device.cuh"
#include "core/logging.h"
#include "core/pdl.h"
#include "core/pdl_device.cuh"
#include "core/pdl_launch.cuh"

namespace imp {

namespace {

using namespace hc_dev;

// hc_read_rows_kernel, verify rows with one staging of the weights: token rows, weight rows per block.
// Qwen4-35B-A3B, 3 tokens, us per call: per-token grid 9.90, norm 1.54 + 3 rows 6.11, norm 1.54 + 2
// rows 5.61.
constexpr int kHcReadSharedTokMax = 3;
constexpr int kHcReadSharedRows = 2;

// Verify rows (2..kHcReadSharedTokMax): the grouped RMSNorm once, one block per (token, stream), x and w
// staged; hc_read_rows_kernel reads the result. Thread order of hc_grouped_rmsnorm_kernel: bit-identical.
__global__ void hc_norm_rows_kernel(const half* __restrict__ x, const half* __restrict__ w,
                                    half* __restrict__ normed, int hc, int d, float eps) {
    pdl_trigger();                               // hc_read_rows_kernel stages its weight rows meanwhile
    extern __shared__ __align__(16) half s_x[];  // [d] x, [d] w
    __shared__ float red[kMaxHc][kThreads / 32];
    __shared__ float inv[kMaxHc];
    half* s_w = s_x + d;
    const int tid = static_cast<int>(threadIdx.x);
    const int64_t base = static_cast<int64_t>(blockIdx.x) * d;
    const int64_t wbase = static_cast<int64_t>(blockIdx.x % hc) * d;
    for (int c = tid * 8; c < d; c += kThreads * 8) {
        cp16_(s_x + c, x + base + c);
        cp16_(s_w + c, w + wbase + c);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    stream_inv_rms_(s_x, 1, d, eps, red, inv, tid);
    for (int j = tid * 8; j < d; j += kThreads * 8) {
        const float4 xv = *reinterpret_cast<const float4*>(s_x + j);
        const float4 wv = *reinterpret_cast<const float4*>(s_w + j);
        const half* xh = reinterpret_cast<const half*>(&xv);
        const half* wh = reinterpret_cast<const half*>(&wv);
        float4 ov;
        half* oh = reinterpret_cast<half*>(&ov);
#pragma unroll
        for (int q = 0; q < 8; ++q)
            oh[q] = __float2half(__half2float(xh[q]) * inv[0] * (1.0f + __half2float(wh[q])));
        *reinterpret_cast<float4*>(normed + base + j) = ov;
    }
}

// [down; inject] GEMV + epilogue of hc_read_decode_kernel over n_tok normed rows: a block stages its weight
// rows once and dots them with every token (warp = token x row). Bit-identical per token.
__global__ void hc_read_rows_kernel(const half* __restrict__ normed, const half* __restrict__ down,
                                    const half* __restrict__ inject, half* __restrict__ low,
                                    half* __restrict__ inj, int K, int lowrank, int n_rows,
                                    int rows_per_block, int n_tok, float inv_hc, const char* __restrict__ pf,
                                    size_t pf_bytes) {
    extern __shared__ __align__(16) half s_x[];  // [n_tok][K] normed, [rows][K] weight rows
    const int tid = static_cast<int>(threadIdx.x);
    const int step = static_cast<int>(blockDim.x) * 8;
    half* s_a = s_x + (static_cast<ptrdiff_t>(n_tok) * K);
    const int row0 = static_cast<int>(blockIdx.x) * rows_per_block;
    const int rows = min(rows_per_block, n_rows - row0);
    for (int r = 0; r < rows; ++r) {
        const int row = row0 + r;
        const half* A_row = row < lowrank ? down + (static_cast<size_t>(row) * K)
                                          : inject + (static_cast<size_t>(row - lowrank) * K);
        half* s_row = s_a + (static_cast<ptrdiff_t>(r) * K);
        for (int c = tid * 8; c < K; c += step)
            cp16_(s_row + c, A_row + c);
    }
    pdl_wait();  // hc_norm_rows_kernel writes normed
    for (int c = tid * 8; c < n_tok * K; c += step)
        cp16_(s_x + c, normed + c);
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    for (size_t o = ((static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x) * 128; o < pf_bytes;
         o += static_cast<size_t>(gridDim.x) * blockDim.x * 128)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(pf + o));
    const int warp = tid / 32;
    const int t = warp / rows_per_block;
    const int r = warp % rows_per_block;
    if (t >= n_tok || r >= rows)
        return;
    const float sum = warp_dot_smem_(s_a + (static_cast<ptrdiff_t>(r) * K),
                                     s_x + (static_cast<ptrdiff_t>(t) * K), K, tid % 32);
    if (tid % 32 != 0)
        return;
    const int row = row0 + r;
    const float y = __half2float(__float2half(sum)) * inv_hc;
    if (row < lowrank)
        low[(static_cast<ptrdiff_t>(t) * lowrank) + row] = __float2half(y * sigmoidf_(y));
    else
        inj[(static_cast<ptrdiff_t>(t) * (n_rows - lowrank)) + (row - lowrank)] = __float2half(2.0f *
                                                                                               sigmoidf_(y));
}

// hc_up_mix_decode_kernel over T token rows: each up row is loaded once and dotted with every token's low.
template <int HC, int T>
__global__ void hc_up_mix_rows_kernel(const half* __restrict__ low, const half* __restrict__ up,
                                      const half* __restrict__ normed, half* __restrict__ out,
                                      half* __restrict__ out2, half* __restrict__ out3, int d, int lowrank) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int j = (blockIdx.x * (kThreads / 32)) + warp;
    if (j >= d)
        return;
    const float4* x_v = reinterpret_cast<const float4*>(low);
    float sum[T][HC] = {};
    for (int i = lane; i < lowrank / 16; i += 32) {
        const size_t i2 = 2 * static_cast<size_t>(i);
        float4 a[HC][2], x[T][2];
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const float4* A_v = reinterpret_cast<const float4*>(
                up + (((static_cast<size_t>(s) * d) + j) * lowrank));
            a[s][0] = A_v[i2];
            a[s][1] = A_v[i2 + 1];
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* xt = x_v + (static_cast<ptrdiff_t>(t) * (lowrank / 8));
            x[t][0] = xt[i2];
            x[t][1] = xt[i2 + 1];
        }
#pragma unroll
        for (int t = 0; t < T; ++t)
#pragma unroll
            for (int s = 0; s < HC; ++s)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const half2* ah = reinterpret_cast<const half2*>(&a[s][h]);
                    const half2* xh = reinterpret_cast<const half2*>(&x[t][h]);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const half2 p = __hmul2(ah[q], xh[q]);
                        sum[t][s] += __half2float(p.x) + __half2float(p.y);
                    }
                }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int s = 0; s < HC; ++s)
            sum[t][s] = warp_reduce_sum(sum[t][s]);
    if (lane != 0)
        return;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < HC; ++s) {
            const half y = __float2half(sum[t][s]);
            acc += sigmoidf_(__half2float(y)) *
                   __half2float(normed[(((static_cast<size_t>(t) * HC) + s) * d) + j]);
        }
        const half r = __float2half(acc / static_cast<float>(HC));
        const size_t o = (static_cast<size_t>(t) * d) + j;
        out[o] = r;
        if (out2)
            out2[o] = r;
        if (out3)
            out3[o] = r;
    }
}

}  // namespace

bool hc_read_rows_shared(const Tensor& x, const Tensor& w, const Tensor& down, const Tensor* inject,
                         Tensor& normed, Tensor& low, Tensor& inj, int hc, int d, float eps,
                         cudaStream_t stream, const Tensor* prefetch, int n_tok) {
    constexpr size_t kMaxSmem = size_t{96} * 1024;
    const int K = hc * d;
    const int lowrank = static_cast<int>(down.shape[0]);
    const int n_rows = lowrank + (inject ? static_cast<int>(inject->shape[0]) : 0);
    const size_t row_bytes = static_cast<size_t>(K) * sizeof(half);
    const char* pf = prefetch ? static_cast<const char*>(prefetch->data) : nullptr;
    const size_t pf_bytes = prefetch ? prefetch->nbytes() : 0;
    if (n_tok >= 2 && n_tok <= kHcReadSharedTokMax) {
        const int rpb = std::min(static_cast<int>(kMaxSmem / row_bytes) - n_tok, kHcReadSharedRows);
        static const bool rows_ok = [] {
            pdl::enable_kernel(hc_read_rows_kernel);
            return cudaFuncSetAttribute(hc_read_rows_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kMaxSmem)) == cudaSuccess;
        }();
        if (rows_ok && rpb >= 1) {
            hc_norm_rows_kernel<<<n_tok * hc, kThreads, 2 * static_cast<size_t>(d) * sizeof(half), stream>>>(
                static_cast<const half*>(x.data), static_cast<const half*>(w.data),
                static_cast<half*>(normed.data), hc, d, eps);
            IMP_CUDA_CHECK_LAUNCH();
            pdl::launch(hc_read_rows_kernel, dim3((n_rows + rpb - 1) / rpb), dim3(2 * kThreads),
                        (static_cast<size_t>(n_tok) + rpb) * row_bytes, stream,
                        static_cast<const half*>(normed.data), static_cast<const half*>(down.data),
                        inject ? static_cast<const half*>(inject->data) : nullptr,
                        static_cast<half*>(low.data), inject ? static_cast<half*>(inj.data) : nullptr, K,
                        lowrank, n_rows, rpb, n_tok, 1.0f / static_cast<float>(hc), pf, pf_bytes);
            IMP_CUDA_CHECK_LAUNCH();
            return true;
        }
    }
    return false;
}

bool hc_up_mix_rows_shared(const Tensor& low, const Tensor& up, const Tensor& normed, Tensor& out, int d,
                           cudaStream_t stream, Tensor* out2, Tensor* out3, int n_tok) {
    const int lowrank = static_cast<int>(up.shape[1]);
    if (n_tok == 2 || n_tok == 3) {
        auto* kernel = n_tok == 2 ? hc_up_mix_rows_kernel<4, 2> : hc_up_mix_rows_kernel<4, 3>;
        kernel<<<(d + (kThreads / 32) - 1) / (kThreads / 32), kThreads, 0, stream>>>(
            static_cast<const half*>(low.data), static_cast<const half*>(up.data),
            static_cast<const half*>(normed.data), static_cast<half*>(out.data),
            out2 ? static_cast<half*>(out2->data) : nullptr, out3 ? static_cast<half*>(out3->data) : nullptr,
            d, lowrank);
        IMP_CUDA_CHECK_LAUNCH();
        return true;
    }
    return false;
}

}  // namespace imp
