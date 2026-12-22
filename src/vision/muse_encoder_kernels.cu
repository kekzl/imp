#include "vision/muse_encoder_kernels.h"

#include "core/logging.h"  // IMP_CUDA_CHECK_LAUNCH

#include <type_traits>

namespace imp {

namespace {

constexpr int kBlock = 256;

unsigned blocks_for(int64_t n) { return static_cast<unsigned>((n + kBlock - 1) / kBlock); }

__global__ void embed_kernel(const half* __restrict__ emb, const int32_t* __restrict__ src,
                             const half* __restrict__ table, const int32_t* __restrict__ taps,
                             const float* __restrict__ weights, float* __restrict__ hidden, int dim,
                             int taps_per_token) {
    const int64_t token = blockIdx.x;
    const int32_t* my_taps = taps + (token * taps_per_token);
    const float* my_w = weights + (token * taps_per_token);
    const half* e = emb + (static_cast<int64_t>(src[token]) * dim);
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        float acc = __half2float(e[j]);
        for (int t = 0; t < taps_per_token; ++t)
            if (my_w[t] != 0.0f)
                acc += my_w[t] * __half2float(table[(static_cast<int64_t>(my_taps[t]) * dim) + j]);
        hidden[(token * dim) + j] = acc;
    }
}

// Block sum of one float per thread; every thread returns it.
__device__ __forceinline__ float block_sum(float v, float* smem) {
    smem[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s)
            smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    const float r = smem[0];
    __syncthreads();
    return r;
}

template <class Out>
__global__ void layernorm_kernel(const float* x, const half* __restrict__ weight,
                                 const half* __restrict__ bias, Out* out, int dim, float eps) {
    extern __shared__ float smem[];
    const float* xr = x + (static_cast<int64_t>(blockIdx.x) * dim);
    Out* outr = out + (static_cast<int64_t>(blockIdx.x) * dim);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x)
        sum += xr[j];
    const float mean = block_sum(sum, smem) / dim;
    float var = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        const float d = xr[j] - mean;
        var += d * d;
    }
    const float inv_std = rsqrtf((block_sum(var, smem) / dim) + eps);
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        const float v = ((xr[j] - mean) * inv_std * __half2float(weight[j])) + __half2float(bias[j]);
        if constexpr (std::is_same_v<Out, half>)
            outr[j] = __float2half(v);
        else
            outr[j] = v;
    }
}

__global__ void residual_kernel(float* __restrict__ hidden, const half* __restrict__ x,
                                const half* __restrict__ bias, float scale, int64_t n, int dim) {
    const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i < n)
        hidden[i] += (scale * __half2float(x[i])) + __half2float(bias[i % dim]);
}

__global__ void pixel_shuffle_kernel(const half* __restrict__ x, const int32_t* __restrict__ merge_src,
                                     half* __restrict__ out, int dim) {
    const int64_t t = blockIdx.x;
    const int wide = 4 * dim;
    for (int j = threadIdx.x; j < wide; j += blockDim.x)
        out[(t * wide) + j] = x[(static_cast<int64_t>(merge_src[(4 * t) + (j & 3)]) * dim) + (j >> 2)];
}

__global__ void rmsnorm_kernel(half* x, int dim, float eps) {
    extern __shared__ float smem[];
    half* xr = x + (static_cast<int64_t>(blockIdx.x) * dim);
    float sq = 0.0f;
    for (int j = threadIdx.x; j < dim; j += blockDim.x) {
        const float v = __half2float(xr[j]);
        sq += v * v;
    }
    const float inv = rsqrtf((block_sum(sq, smem) / dim) + eps);
    for (int j = threadIdx.x; j < dim; j += blockDim.x)
        xr[j] = __float2half(__half2float(xr[j]) * inv);
}

template <class Out>
void layernorm(const float* x, const half* weight, const half* bias, Out* out, int rows, int dim, float eps,
               cudaStream_t stream) {
    layernorm_kernel<Out><<<rows, kBlock, kBlock * sizeof(float), stream>>>(x, weight, bias, out, dim, eps);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace

void launch_muse_embed(const half* emb, const int32_t* src, const half* table, const int32_t* taps,
                       const float* weights, float* hidden, int tokens, int dim, int taps_per_token,
                       cudaStream_t stream) {
    embed_kernel<<<tokens, kBlock, 0, stream>>>(emb, src, table, taps, weights, hidden, dim, taps_per_token);
    IMP_CUDA_CHECK_LAUNCH();
}

void launch_muse_layernorm(const float* x, const half* weight, const half* bias, half* out, int rows, int dim,
                           float eps, cudaStream_t stream) {
    layernorm(x, weight, bias, out, rows, dim, eps, stream);
}

void launch_muse_layernorm(const float* x, const half* weight, const half* bias, float* out, int rows,
                           int dim, float eps, cudaStream_t stream) {
    layernorm(x, weight, bias, out, rows, dim, eps, stream);
}

void launch_muse_residual(float* hidden, const half* x, const half* bias, float scale, int rows, int dim,
                          cudaStream_t stream) {
    const int64_t n = static_cast<int64_t>(rows) * dim;
    residual_kernel<<<blocks_for(n), kBlock, 0, stream>>>(hidden, x, bias, scale, n, dim);
    IMP_CUDA_CHECK_LAUNCH();
}

void launch_muse_pixel_shuffle(const half* x, const int32_t* merge_src, half* out, int merged, int dim,
                               cudaStream_t stream) {
    pixel_shuffle_kernel<<<merged, kBlock, 0, stream>>>(x, merge_src, out, dim);
    IMP_CUDA_CHECK_LAUNCH();
}

void launch_muse_rmsnorm(half* x, int rows, int dim, float eps, cudaStream_t stream) {
    rmsnorm_kernel<<<rows, kBlock, kBlock * sizeof(float), stream>>>(x, dim, eps);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp
