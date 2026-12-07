// Mamba2 gated-output group RMSNorm: one block per (token, group), out may alias x.
// group_rmsnorm_fp16_kernel moved verbatim from ssm.cu; group_rmsnorm_fp16_reg_kernel serves 256-thread
// groups of 256 / 512 / 1024 with the same bits: each thread keeps its E values in registers, adds its
// squares in the same order, and the shared-memory tree runs as warp 0 replaying the cross-warp steps
// (s = 128, 64, 32) from shared memory, then shfl_down for s = 16..1. 2 barriers instead of 9, weights
// before the PDL wait. Nemotron-3-Nano decode (8 groups of 512): the legacy kernel took 2.22 us per layer.
#include "compute/ssm.h"
#include "compute/ssm_group_rmsnorm.h"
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

template <int E>
__global__ void __launch_bounds__(kRegThreads) group_rmsnorm_fp16_reg_kernel(const half* x,
                                                                             const half* __restrict__ weight,
                                                                             half* out, int total_dim,
                                                                             int n_groups, float eps) {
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
    for (int e = 0; e < E; ++e)
        out[offset + t + (e * kRegThreads)] = __float2half(__half2float(xv[e]) * rms * __half2float(wv[e]));
}

template <int E>
void launch_reg(const half* x, const half* w, half* out, int n_tokens, int total_dim, int n_groups, float eps,
                cudaStream_t stream) {
    pdl::enable_kernel(group_rmsnorm_fp16_reg_kernel<E>);
    pdl::launch(group_rmsnorm_fp16_reg_kernel<E>, dim3(n_tokens, n_groups), dim3(kRegThreads), size_t(0),
                stream, x, w, out, total_dim, n_groups, eps);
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

}  // namespace imp
