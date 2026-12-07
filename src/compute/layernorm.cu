#include "compute/layernorm.h"
#include "compute/warp_reduce.cuh"
#include "core/pdl_launch.cuh"
#include "core/tensor.h"
#include "core/log_once.h"
#include "core/logging.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include "core/pdl_device.cuh"

namespace imp {

__device__ float block_reduce_sum(float val) {
    __shared__ float shared[32];  // one slot per warp, up to 1024 threads = 32 warps
    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;

    val = warp_reduce_sum(val);

    if (lane == 0) {
        shared[warp_id] = val;
    }
    __syncthreads();

    // First warp reduces the warp-level results
    const int num_warps = (blockDim.x + 31) / 32;
    val = (threadIdx.x < num_warps) ? shared[threadIdx.x] : 0.0f;
    if (warp_id == 0) {
        val = warp_reduce_sum(val);
    }
    return val;
}

__device__ __forceinline__ float rms_weight(float w) { return w; }
__device__ __forceinline__ float rms_weight(__half w) { return __half2float(w); }
__device__ __forceinline__ void rms_store(float* p, float v) { *p = v; }
__device__ __forceinline__ void rms_store(__half* p, float v) { *p = __float2half(v); }

// One FP32-input RMSNorm row; kPost multiplies each output by post_scale after the weight.
template <typename TW, typename TO, bool kPost = false>
__device__ __forceinline__ void rmsnorm_fp32_row(const float* __restrict__ x_row,
                                                 const TW* __restrict__ weight, TO* __restrict__ out_row,
                                                 int d_model, float eps, float weight_offset,
                                                 float post_scale = 1.0f) {
    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        const float v = x_row[i];
        sum_sq += v * v;
    }
    sum_sq = block_reduce_sum(sum_sq);

    __shared__ float s_inv_rms;
    if (threadIdx.x == 0) {
        s_inv_rms = rsqrtf((sum_sq / static_cast<float>(d_model)) + eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;

    for (int i = threadIdx.x; i < d_model; i += blockDim.x) {
        const float v = x_row[i] * inv_rms * (rms_weight(weight[i]) + weight_offset);
        rms_store(&out_row[i], kPost ? v * post_scale : v);
    }
}

// RMSNorm, FP32 input. TW = weight, TO = output (float or __half; FP16 rounds at the store).
// <float, float>: F32 rmsnorm(). <__half, __half>: FP32 residual stream (`fp32_hidden_`, Gemma-4)
// into an FP16 GEMM. <__half, float>: Gemma-4 ggml MMVQ prefill, FP32 through norm -> Q8_1.
template <typename TW, typename TO>
__global__ void rmsnorm_fp32_in_kernel(const float* __restrict__ x, const TW* __restrict__ weight,
                                       TO* __restrict__ out, int d_model, float eps, float weight_offset) {
    const int row = blockIdx.x;
    const int64_t off = static_cast<int64_t>(row) * d_model;
    rmsnorm_fp32_row(x + off, weight, out + off, d_model, eps, weight_offset);
}

// FP16 RMSNorm via vectorized float4 loads (8 halfs/load). Requires d_model % 8 == 0.
__global__ void rmsnorm_fp16_kernel(const __half* __restrict__ x, const __half* __restrict__ weight,
                                    __half* __restrict__ out, int d_model, float eps, float weight_offset) {
    const int row = blockIdx.x;
    const int d_vec = d_model >> 3;  // d_model / 8
    const float4* x_vec = reinterpret_cast<const float4*>(x + (static_cast<int64_t>(row) * d_model));
    const float4* w_vec = reinterpret_cast<const float4*>(weight);
    float4* out_vec = reinterpret_cast<float4*>(out + (static_cast<int64_t>(row) * d_model));

    // Pass 1: vectorized sum-of-squares
    float sum_sq = 0.0f;
    pdl_wait();
    for (int i = threadIdx.x; i < d_vec; i += blockDim.x) {
        float4 v = x_vec[i];
        half2 h0 = *reinterpret_cast<half2*>(&v.x);
        half2 h1 = *reinterpret_cast<half2*>(&v.y);
        half2 h2 = *reinterpret_cast<half2*>(&v.z);
        half2 h3 = *reinterpret_cast<half2*>(&v.w);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
        sum_sq += (f0.x * f0.x) + (f0.y * f0.y) + (f1.x * f1.x) + (f1.y * f1.y) + (f2.x * f2.x) +
                  (f2.y * f2.y) + (f3.x * f3.x) + (f3.y * f3.y);
    }
    sum_sq = block_reduce_sum(sum_sq);

    __shared__ float s_inv_rms;
    if (threadIdx.x == 0) {
        s_inv_rms = rsqrtf((sum_sq / static_cast<float>(d_model)) + eps);
    }
    __syncthreads();
    pdl_trigger();
    const float inv_rms = s_inv_rms;

    // Pass 2: vectorized normalize + scale (x re-read hits L1 cache)
    for (int i = threadIdx.x; i < d_vec; i += blockDim.x) {
        float4 xv = x_vec[i];
        float4 wv = w_vec[i];

        half2 xh0 = *reinterpret_cast<half2*>(&xv.x);
        half2 xh1 = *reinterpret_cast<half2*>(&xv.y);
        half2 xh2 = *reinterpret_cast<half2*>(&xv.z);
        half2 xh3 = *reinterpret_cast<half2*>(&xv.w);

        half2 wh0 = *reinterpret_cast<half2*>(&wv.x);
        half2 wh1 = *reinterpret_cast<half2*>(&wv.y);
        half2 wh2 = *reinterpret_cast<half2*>(&wv.z);
        half2 wh3 = *reinterpret_cast<half2*>(&wv.w);

        float2 xf0 = __half22float2(xh0), wf0 = __half22float2(wh0);
        float2 xf1 = __half22float2(xh1), wf1 = __half22float2(wh1);
        float2 xf2 = __half22float2(xh2), wf2 = __half22float2(wh2);
        float2 xf3 = __half22float2(xh3), wf3 = __half22float2(wh3);

        float4 result;
        *reinterpret_cast<half2*>(&result.x) = __float22half2_rn(
            make_float2(xf0.x * inv_rms * (wf0.x + weight_offset),
                        xf0.y * inv_rms * (wf0.y + weight_offset)));
        *reinterpret_cast<half2*>(&result.y) = __float22half2_rn(
            make_float2(xf1.x * inv_rms * (wf1.x + weight_offset),
                        xf1.y * inv_rms * (wf1.y + weight_offset)));
        *reinterpret_cast<half2*>(&result.z) = __float22half2_rn(
            make_float2(xf2.x * inv_rms * (wf2.x + weight_offset),
                        xf2.y * inv_rms * (wf2.y + weight_offset)));
        *reinterpret_cast<half2*>(&result.w) = __float22half2_rn(
            make_float2(xf3.x * inv_rms * (wf3.x + weight_offset),
                        xf3.y * inv_rms * (wf3.y + weight_offset)));

        out_vec[i] = result;
    }
}

// Warp-per-row FP16 RMSNorm (#602): one warp per row, shuffle reductions only, no barriers or smem.
// Block-per-row above was latency-bound: idle threads and a smem round-trip per row.
// 256-thread block = 8 warps = 8 rows per block.
__global__ void rmsnorm_fp16_warp_kernel(const __half* __restrict__ x,
                                         const __half* __restrict__ weight,
                                         __half* __restrict__ out, int rows, int d_model,
                                         float eps, float weight_offset) {
    const int lane = threadIdx.x & 31;
    const int row = (blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int d_vec = d_model >> 3;
    const float4* x_vec = reinterpret_cast<const float4*>(x + (static_cast<int64_t>(row) * d_model));
    const float4* w_vec = reinterpret_cast<const float4*>(weight);
    float4* out_vec = reinterpret_cast<float4*>(out + (static_cast<int64_t>(row) * d_model));

    float sum_sq = 0.0f;
    pdl_wait();
    for (int i = lane; i < d_vec; i += 32) {
        float4 v = x_vec[i];
        half2 h0 = *reinterpret_cast<half2*>(&v.x);
        half2 h1 = *reinterpret_cast<half2*>(&v.y);
        half2 h2 = *reinterpret_cast<half2*>(&v.z);
        half2 h3 = *reinterpret_cast<half2*>(&v.w);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
        sum_sq += (f0.x * f0.x) + (f0.y * f0.y) + (f1.x * f1.x) + (f1.y * f1.y) + (f2.x * f2.x) +
                  (f2.y * f2.y) + (f3.x * f3.x) + (f3.y * f3.y);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sum_sq += __shfl_xor_sync(0xFFFFFFFFu, sum_sq, off);
    const float inv_rms = rsqrtf((sum_sq / static_cast<float>(d_model)) + eps);
    pdl_trigger();

    for (int i = lane; i < d_vec; i += 32) {
        float4 xv = x_vec[i];
        float4 wv = w_vec[i];
        half2 xh0 = *reinterpret_cast<half2*>(&xv.x);
        half2 xh1 = *reinterpret_cast<half2*>(&xv.y);
        half2 xh2 = *reinterpret_cast<half2*>(&xv.z);
        half2 xh3 = *reinterpret_cast<half2*>(&xv.w);
        half2 wh0 = *reinterpret_cast<half2*>(&wv.x);
        half2 wh1 = *reinterpret_cast<half2*>(&wv.y);
        half2 wh2 = *reinterpret_cast<half2*>(&wv.z);
        half2 wh3 = *reinterpret_cast<half2*>(&wv.w);
        float2 xf0 = __half22float2(xh0), wf0 = __half22float2(wh0);
        float2 xf1 = __half22float2(xh1), wf1 = __half22float2(wh1);
        float2 xf2 = __half22float2(xh2), wf2 = __half22float2(wh2);
        float2 xf3 = __half22float2(xh3), wf3 = __half22float2(wh3);
        float4 result;
        *reinterpret_cast<half2*>(&result.x) = __float22half2_rn(
            make_float2(xf0.x * inv_rms * (wf0.x + weight_offset),
                        xf0.y * inv_rms * (wf0.y + weight_offset)));
        *reinterpret_cast<half2*>(&result.y) = __float22half2_rn(
            make_float2(xf1.x * inv_rms * (wf1.x + weight_offset),
                        xf1.y * inv_rms * (wf1.y + weight_offset)));
        *reinterpret_cast<half2*>(&result.z) = __float22half2_rn(
            make_float2(xf2.x * inv_rms * (wf2.x + weight_offset),
                        xf2.y * inv_rms * (wf2.y + weight_offset)));
        *reinterpret_cast<half2*>(&result.w) = __float22half2_rn(
            make_float2(xf3.x * inv_rms * (wf3.x + weight_offset),
                        xf3.y * inv_rms * (wf3.y + weight_offset)));
        out_vec[i] = result;
    }
}

// Row-block batched-decode kernels (plain + NVFP4 producer fusion) live in
// layernorm_rowblock.cu: see rmsnorm_fp16_rowblock() / rmsnorm_nvfp4().

void rmsnorm(const Tensor& x, const Tensor& weight, Tensor& out, float eps, cudaStream_t stream,
             float weight_offset) {
    const int rows = static_cast<int>(x.shape[0]);
    const int d_model = static_cast<int>(x.shape[1]);
    const int block = 512;

    if (rows == 0 || d_model == 0)
        return;
    // No weight: the norm does not exist in this model (Qwen4Exp has no final norm, its
    // hyper-connection mixer is the last step before lm_head; its block pre-norms live in the
    // gated residual). Identity, said once. A kernel fed a null weight dies on an illegal access.
    if (weight.data == nullptr) {
        static LogOnce s_said;
        if (s_said.first()) {
            IMP_LOG_WARN("rmsnorm: null weight, applying the identity (rows=%d d=%d); expected only on "
                         "archs that carry no norm at this site",
                         rows, d_model);
        }
        if (out.data != x.data)
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(out.data, x.data, x.nbytes(), cudaMemcpyDeviceToDevice, stream));
        return;
    }

    switch (x.qtype) {
        case QType::F32:
            pdl::launch(rmsnorm_fp32_in_kernel<float, float>, dim3(rows), dim3(block), 0, stream,
                        static_cast<const float*>(x.data), static_cast<const float*>(weight.data),
                        static_cast<float*>(out.data), d_model, eps, weight_offset);
            break;
        case QType::F16:
            // Kernel choice depends on d_model only, never on rows: a row's output must not
            // change with the chunk it is prefilled in (#2152). d_model >= 2048: register-
            // resident row-block kernel; narrower rows (QK-norm heads): warp-per-row (#602).
            if ((d_model & 7) == 0 && (d_model >> 3) >= 256 && (d_model >> 3) <= 1024) {
                rmsnorm_fp16_rowblock(x, weight, out, rows, d_model, eps, stream, weight_offset);
                break;
            }
            if ((d_model & 7) == 0) {
                const int warps_per_block = 8;
                const int grid = (rows + warps_per_block - 1) / warps_per_block;
                pdl::launch(rmsnorm_fp16_warp_kernel, dim3(grid), dim3(warps_per_block * 32), 0,
                            stream, static_cast<const __half*>(x.data),
                            static_cast<const __half*>(weight.data),
                            static_cast<__half*>(out.data), rows, d_model, eps, weight_offset);
                break;
            }
            pdl::launch(rmsnorm_fp16_kernel, dim3(rows), dim3(block), 0, stream,
                        static_cast<const __half*>(x.data), static_cast<const __half*>(weight.data),
                        static_cast<__half*>(out.data), d_model, eps, weight_offset);
            break;
        default:
            break;
    }
}

void rmsnorm_fp32_to_fp16(const Tensor& x_fp32, const Tensor& weight, Tensor& out_fp16, float eps,
                          cudaStream_t stream, float weight_offset) {
    const int rows = static_cast<int>(x_fp32.shape[0]);
    const int d_model = static_cast<int>(x_fp32.shape[1]);
    if (rows == 0 || d_model == 0)
        return;
    const int block = 512;
    pdl::launch(rmsnorm_fp32_in_kernel<__half, __half>, dim3(rows), dim3(block), 0, stream,
                static_cast<const float*>(x_fp32.data), static_cast<const __half*>(weight.data),
                static_cast<__half*>(out_fp16.data), d_model, eps, weight_offset);
}

// The Gemma-4 router input: rmsnorm, then x post_scale (1/sqrt(d)) in the same kernel (was a scale_fp32
// launch after it), launched with PDL.
__global__ void rmsnorm_fp32_router_kernel(const float* __restrict__ x, const __half* __restrict__ weight,
                                           float* __restrict__ out, int d_model, float eps,
                                           float weight_offset, float post_scale) {
    const int64_t off = static_cast<int64_t>(blockIdx.x) * d_model;
    pdl_wait();  // x is the residual stream the previous kernel wrote
    pdl_trigger();
    rmsnorm_fp32_row<__half, float, true>(x + off, weight, out + off, d_model, eps, weight_offset,
                                          post_scale);
}

// Register form of the router norm for d_model <= 512 x kPer: weights loaded before the grid dependency, x
// read once into registers, same thread ownership and add order as rmsnorm_fp32_row (bit-identical).
// Gemma-4-26B-A4B decode: the two-pass kernel took 3.73 us per layer.
template <int kPer>
__global__ void __launch_bounds__(512) rmsnorm_fp32_router_regs_kernel(const float* __restrict__ x,
                                                                       const __half* __restrict__ weight,
                                                                       float* __restrict__ out, int d_model,
                                                                       float eps, float weight_offset,
                                                                       float post_scale) {
    const int tid = static_cast<int>(threadIdx.x);
    const int nt = static_cast<int>(blockDim.x);
    const int64_t off = static_cast<int64_t>(blockIdx.x) * d_model;
    float wv[kPer], xv[kPer];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int i = tid + (j * nt);
        wv[j] = i < d_model ? rms_weight(weight[i]) + weight_offset : 0.0f;
    }
    pdl_wait();  // x is the residual stream the previous kernel wrote
    pdl_trigger();
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int i = tid + (j * nt);
        xv[j] = i < d_model ? x[off + i] : 0.0f;
    }
    float sum_sq = 0.0f;
#pragma unroll
    for (int j = 0; j < kPer; ++j)
        if (tid + (j * nt) < d_model)
            sum_sq += xv[j] * xv[j];
    sum_sq = block_reduce_sum(sum_sq);
    __shared__ float s_inv_rms;
    if (tid == 0)
        s_inv_rms = rsqrtf((sum_sq / static_cast<float>(d_model)) + eps);
    __syncthreads();
    const float inv_rms = s_inv_rms;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int i = tid + (j * nt);
        if (i < d_model) {
            const float v = xv[j] * inv_rms * wv[j];
            out[off + i] = v * post_scale;
        }
    }
}

void rmsnorm_fp32_to_fp32(const Tensor& x_fp32, const Tensor& weight, float* out_fp32, int rows, int d_model,
                          float eps, cudaStream_t stream, float weight_offset, float post_scale,
                          bool reference) {
    if (rows == 0 || d_model == 0)
        return;
    const int block = 512;
    constexpr int kPer = 8;
    if (!reference && d_model <= block * kPer) {
        pdl::enable_kernel(rmsnorm_fp32_router_regs_kernel<kPer>);
        pdl::launch(rmsnorm_fp32_router_regs_kernel<kPer>, dim3(rows), dim3(block), size_t(0), stream,
                    static_cast<const float*>(x_fp32.data), static_cast<const __half*>(weight.data), out_fp32,
                    d_model, eps, weight_offset, post_scale);
        IMP_CUDA_CHECK_LAUNCH();
        return;
    }
    pdl::enable_kernel(rmsnorm_fp32_router_kernel);
    pdl::launch(rmsnorm_fp32_router_kernel, dim3(rows), dim3(block), size_t(0), stream,
                static_cast<const float*>(x_fp32.data), static_cast<const __half*>(weight.data), out_fp32,
                d_model, eps, weight_offset, post_scale);
    IMP_CUDA_CHECK_LAUNCH();
}

void layernorm_pdl_register() {
    // Only kernels that call pdl_wait() may be registered (core/pdl_device.cuh).
    pdl::enable(reinterpret_cast<const void*>(&rmsnorm_fp16_kernel));
    pdl::enable(reinterpret_cast<const void*>(&rmsnorm_fp16_warp_kernel));
}

// LayerNorm with bias + optional residual (#836, encoder post-LN).
// One CTA per row, staged in dynamic shared memory (d_model * 4 B, e.g. 3 KiB at nomic's 768).
// Mean/var computed via two block reductions.
namespace {
__device__ __forceinline__ float ln_param(const void* p, bool f32, int i) {
    return f32 ? static_cast<const float*>(p)[i]
               : __half2float(static_cast<const __half*>(p)[i]);
}

__device__ float ln_block_sum(float v) {
    __shared__ float warp_sums[32];
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffff, v, m);
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();
    const int n_warps = (blockDim.x + 31) / 32;
    float total = (threadIdx.x < n_warps) ? warp_sums[threadIdx.x] : 0.0f;
    if (threadIdx.x < 32)
        for (int m = 16; m > 0; m >>= 1) total += __shfl_xor_sync(0xffffffff, total, m);
    if (threadIdx.x == 0) warp_sums[0] = total;
    __syncthreads();
    return warp_sums[0];
}

__global__ void layernorm_residual_kernel(const __half* __restrict__ x,
                                          const __half* __restrict__ residual,
                                          const void* __restrict__ w, bool w_f32,
                                          const void* __restrict__ b, bool b_f32,
                                          __half* __restrict__ out, int d, float eps) {
    extern __shared__ float row[];
    const size_t base = static_cast<size_t>(blockIdx.x) * d;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float v = __half2float(x[base + i]);
        if (residual) v += __half2float(residual[base + i]);
        row[i] = v;
        sum += v;
    }
    __syncthreads();
    const float mean = ln_block_sum(sum) / d;
    float var_sum = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float c = row[i] - mean;
        var_sum += c * c;
    }
    __syncthreads();
    const float rstd = rsqrtf((ln_block_sum(var_sum) / d) + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        const float bias = b ? ln_param(b, b_f32, i) : 0.0f;
        out[base + i] = __float2half(((row[i] - mean) * rstd * ln_param(w, w_f32, i)) + bias);
    }
}
}  // namespace

void layernorm_residual(const Tensor& x, const Tensor& residual, const Tensor& weight,
                        const Tensor& bias, Tensor& out, float eps, cudaStream_t stream) {
    const int rows = static_cast<int>(x.shape[0]);
    const int d = static_cast<int>(x.shape[1]);
    const bool w_f32 = weight.qtype == QType::F32;
    const bool b_f32 = bias.qtype == QType::F32;
    const size_t shmem = static_cast<size_t>(d) * sizeof(float);
    layernorm_residual_kernel<<<rows, 256, shmem, stream>>>(
        static_cast<const __half*>(x.data),
        residual.data ? static_cast<const __half*>(residual.data) : nullptr, weight.data, w_f32,
        bias.data, b_f32, static_cast<__half*>(out.data), d, eps);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp
