// Mamba2 gated-output group RMSNorm: one block per (token, group), out may alias x.
// group_rmsnorm_fp16_kernel moved verbatim from ssm.cu; group_rmsnorm_fp16_reg_kernel serves 256-thread
// groups of 256 / 512 / 1024 with the same bits: each thread keeps its E values in registers, adds its
// squares in the same order, and the shared-memory tree runs as warp 0 replaying the cross-warp steps
// (s = 128, 64, 32) from shared memory, then shfl_down for s = 16..1. 2 barriers instead of 9, weights
// before the PDL wait. Nemotron-3-Nano decode (8 groups of 512): the legacy kernel took 2.22 us per layer.
#include "compute/ssm.h"
#include "compute/ssm_group_rmsnorm.h"
#include "quant/nvfp4_pack.cuh"
#include "core/log_once.h"
#include "core/logging.h"
#include "core/pdl_device.cuh"
#include "core/pdl_launch.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>

namespace imp {

// One block per (token, group). Threads reduce over group_size.
__global__ void group_rmsnorm_fp16_kernel(const half* __restrict__ x, const half* __restrict__ weight,
                                          half* __restrict__ out, int total_dim, int n_groups, float eps) {
    int token = blockIdx.x;
    int group = blockIdx.y;
    int group_size = total_dim / n_groups;
    int offset = (token * total_dim) + (group * group_size);

    // Compute sum of squares
    extern __shared__ float sdata[];
    float local_ss = 0.0f;
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float val = __half2float(x[offset + i]);
        local_ss += val * val;
    }

    sdata[threadIdx.x] = local_ss;
    __syncthreads();

    // Tree reduction
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            sdata[threadIdx.x] += sdata[threadIdx.x + s];
        __syncthreads();
    }

    float rms = rsqrtf((sdata[0] / static_cast<float>(group_size)) + eps);

    // Apply norm + weight
    for (int i = threadIdx.x; i < group_size; i += blockDim.x) {
        float val = __half2float(x[offset + i]);
        float w = __half2float(weight[(group * group_size) + i]);
        out[offset + i] = __float2half(val * rms * w);
    }
}

namespace {

constexpr int kRegThreads = 256;

// kQuant: each run of 16 threads also packs its rounded outputs for the small-M NVFP4 GEMM, bit-equal to
// quantize_fp16_to_nvfp4_into on the stored row.
template <int E, bool kQuant>
__global__ void __launch_bounds__(kRegThreads) group_rmsnorm_fp16_reg_kernel(
    const half* x, const half* __restrict__ weight, half* out, int total_dim, int n_groups, float eps,
    uint8_t* __restrict__ xq_packed, uint8_t* __restrict__ xq_scales, float act_scale) {
    constexpr int kGroup = kRegThreads * E;
    constexpr int kWarps = kRegThreads / 32;
    const int t = static_cast<int>(threadIdx.x);
    const int group = static_cast<int>(blockIdx.y);
    const int offset = (static_cast<int>(blockIdx.x) * total_dim) + (group * kGroup);
    __shared__ float s_part[kRegThreads];
    __shared__ float s_rms;

    half wv[E];
#pragma unroll
    for (int e = 0; e < E; ++e)
        wv[e] = weight[(group * kGroup) + t + (e * kRegThreads)];
    pdl_wait();  // x is the scan output
    pdl_trigger();
    half xv[E];
#pragma unroll
    for (int e = 0; e < E; ++e)
        xv[e] = x[offset + t + (e * kRegThreads)];
    float local_ss = 0.0f;
#pragma unroll
    for (int e = 0; e < E; ++e) {
        float val = __half2float(xv[e]);
        local_ss += val * val;
    }
    s_part[t] = local_ss;
    __syncthreads();
    if (t < 32) {
        float v[kWarps];
#pragma unroll
        for (int k = 0; k < kWarps; ++k)
            v[k] = s_part[t + (32 * k)];
#pragma unroll
        for (int h = kWarps / 2; h > 0; h >>= 1) {
#pragma unroll
            for (int k = 0; k < h; ++k)
                v[k] += v[k + h];
        }
        float a = v[0];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            a += __shfl_down_sync(0xffffffffu, a, off);
        if (t == 0)
            s_rms = rsqrtf((a / static_cast<float>(kGroup)) + eps);
    }
    __syncthreads();
    const float rms = s_rms;
#pragma unroll
    for (int e = 0; e < E; ++e) {
        const half r = __float2half(__half2float(xv[e]) * rms * __half2float(wv[e]));
        const int64_t at = static_cast<int64_t>(offset) + t + (static_cast<int64_t>(e) * kRegThreads);
        out[at] = r;
        if constexpr (kQuant) {
            const float v = __half2float(r);
            float amax = fabsf(v);
#pragma unroll
            for (int off = 8; off > 0; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            const float odd = __shfl_xor_sync(0xffffffffu, v, 1);
            uint8_t s8;
            const float inv = 1.0f / (act_scale * nvfp4_encode_micro_scale(amax, act_scale, &s8));
            if ((t & 1) == 0)
                xq_packed[at >> 1] = nvfp4_pack_pair_hw(v * inv, odd * inv);
            if ((t & 15) == 0)
                xq_scales[at >> 4] = s8;
        }
    }
}

template <int E>
void launch_reg(const half* x, const half* w, half* out, int n_tokens, int total_dim, int n_groups, float eps,
                cudaStream_t stream, uint8_t* xq_packed = nullptr, uint8_t* xq_scales = nullptr,
                float act_scale = 1.0f) {
    auto* const kernel = xq_packed != nullptr ? group_rmsnorm_fp16_reg_kernel<E, true>
                                              : group_rmsnorm_fp16_reg_kernel<E, false>;
    pdl::enable_kernel(kernel);
    pdl::launch(kernel, dim3(n_tokens, n_groups), dim3(kRegThreads), size_t(0), stream, x, w, out, total_dim,
                n_groups, eps, xq_packed, xq_scales, act_scale);
}

}  // namespace

void group_rmsnorm_reference(const Tensor& x, const Tensor& weight, Tensor& out, int n_groups, float eps,
                             cudaStream_t stream) {
    int n_tokens = static_cast<int>(x.shape[0]);
    int total_dim = static_cast<int>(x.shape[1]);
    int group_size = total_dim / n_groups;

    // Power of 2 for reduction
    int threads = 1;
    while (threads * 2 <= std::min(group_size, 256))
        threads *= 2;

    dim3 grid(n_tokens, n_groups);
    size_t smem = threads * sizeof(float);

    group_rmsnorm_fp16_kernel<<<grid, threads, smem, stream>>>(static_cast<const half*>(x.data),
                                                               static_cast<const half*>(weight.data),
                                                               static_cast<half*>(out.data), total_dim,
                                                               n_groups, eps);
    IMP_CUDA_CHECK_LAUNCH();
}

void group_rmsnorm(const Tensor& x, const Tensor& weight, Tensor& out, int n_groups, float eps,
                   cudaStream_t stream) {
    const int n_tokens = static_cast<int>(x.shape[0]);
    const int total_dim = static_cast<int>(x.shape[1]);
    const int group_size = total_dim / n_groups;
    const auto* xp = static_cast<const half*>(x.data);
    const auto* wp = static_cast<const half*>(weight.data);
    auto* op = static_cast<half*>(out.data);
    if (group_size == 256)
        launch_reg<1>(xp, wp, op, n_tokens, total_dim, n_groups, eps, stream);
    else if (group_size == 512)
        launch_reg<2>(xp, wp, op, n_tokens, total_dim, n_groups, eps, stream);
    else if (group_size == 1024)
        launch_reg<4>(xp, wp, op, n_tokens, total_dim, n_groups, eps, stream);
    else {
        static LogOnce s_reference;
        if (s_reference.first())  // B-183: Nemotron uses 512; the reference stays as the tests' oracle
            IMP_LOG_WARN("group rmsnorm: reference kernel for group size %d (register forms: 256, 512, 1024)",
                         group_size);
        group_rmsnorm_reference(x, weight, out, n_groups, eps, stream);
        return;
    }
    IMP_CUDA_CHECK_LAUNCH();
}

bool group_rmsnorm_nvfp4(const Tensor& x, const Tensor& weight, Tensor& out, uint8_t* xq_packed,
                         uint8_t* xq_scales, int n_groups, float eps, cudaStream_t stream, float act_scale) {
    const int n_tokens = static_cast<int>(x.shape[0]);
    const int total_dim = static_cast<int>(x.shape[1]);
    if (xq_packed == nullptr || xq_scales == nullptr || n_groups <= 0 || total_dim % n_groups != 0)
        return false;
    const auto* xp = static_cast<const half*>(x.data);
    const auto* wp = static_cast<const half*>(weight.data);
    auto* op = static_cast<half*>(out.data);
    switch (total_dim / n_groups) {
        case 256:
            launch_reg<1>(xp, wp, op, n_tokens, total_dim, n_groups, eps, stream, xq_packed, xq_scales,
                          act_scale);
            break;
        case 512:
            launch_reg<2>(xp, wp, op, n_tokens, total_dim, n_groups, eps, stream, xq_packed, xq_scales,
                          act_scale);
            break;
        case 1024:
            launch_reg<4>(xp, wp, op, n_tokens, total_dim, n_groups, eps, stream, xq_packed, xq_scales,
                          act_scale);
            break;
        default:
            return false;
    }
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

}  // namespace imp
