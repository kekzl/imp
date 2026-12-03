#include "vision/gemma4v_encoder_kernels.h"

#include "compute/gemm_lt_ex.h"
#include "compute/warp_reduce.cuh"
#include "core/cublas_check.h"
#include "core/logging.h"  // IMP_CUDA_CHECK_LAUNCH

#include <cstdint>

namespace imp {

namespace {

constexpr int kBlock = 256;

__global__ void rmsnorm_f32in_kernel(const float* __restrict__ x, const half* __restrict__ w,
                                     half* __restrict__ out, int D, float eps) {
    const float* xr = x + (static_cast<int64_t>(blockIdx.x) * D);
    half* o = out + (static_cast<int64_t>(blockIdx.x) * D);
    __shared__ float s_buf[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        ss += xr[i] * xr[i];
    const float inv = rsqrtf((block_reduce_sum(ss, s_buf) / D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        o[i] = __float2half(xr[i] * inv * __half2float(w[i]));
}

__global__ void rmsnorm_add_kernel(float* __restrict__ resid, const float* __restrict__ x,
                                   const half* __restrict__ w, int D, float eps) {
    const float* xr = x + (static_cast<int64_t>(blockIdx.x) * D);
    float* r = resid + (static_cast<int64_t>(blockIdx.x) * D);
    __shared__ float s_buf[32];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        ss += xr[i] * xr[i];
    const float inv = rsqrtf((block_reduce_sum(ss, s_buf) / D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        r[i] += xr[i] * inv * __half2float(w[i]);
}

__global__ void axial_pos_add_kernel(float* __restrict__ x, const half* __restrict__ tbl,
                                     const int* __restrict__ pos_x, const int* __restrict__ pos_y, int np,
                                     int D, int pos_size) {
    const int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (idx >= static_cast<int64_t>(np) * D)
        return;
    const int64_t p = idx / D, d = idx % D;
    x[idx] += __half2float(tbl[(static_cast<int64_t>(pos_x[p]) * D) + d]) +
              __half2float(tbl[((static_cast<int64_t>(pos_size) + pos_y[p]) * D) + d]);
}

__global__ void avg_pool_kernel(const float* __restrict__ in, float* __restrict__ out, int grid_w, int D,
                                int pool, int out_w) {
    const int oy = static_cast<int>(blockIdx.x) / out_w, ox = static_cast<int>(blockIdx.x) % out_w;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float sum = 0.0f;
        for (int py = 0; py < pool; py++)
            for (int px = 0; px < pool; px++) {
                const int64_t cell = (static_cast<int64_t>((oy * pool) + py) * grid_w) + ((ox * pool) + px);
                sum += in[(cell * D) + d];
            }
        out[(static_cast<int64_t>(blockIdx.x) * D) + d] = sum / static_cast<float>(pool * pool);
    }
}

// fminf / fmaxf: an infinite bound passes the value through; a NaN input stays NaN like torch.clamp.
__global__ void clamp16_kernel(const half* in, half* out, int64_t n, float lo,
                               float hi) {  // in == out allowed
    const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i < n) {
        const float v = __half2float(in[i]);
        out[i] = __float2half(v != v ? v : fminf(fmaxf(v, lo), hi));
    }
}

__global__ void clamp32_kernel(float* __restrict__ x, int64_t n, float lo, float hi) {
    const int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (i < n && x[i] == x[i])
        x[i] = fminf(fmaxf(x[i], lo), hi);
}

}  // namespace

void g4v_gemm_f32out(const half* A, const half* B, float* C, int M, int N, int K, cudaStream_t stream) {
    const float f_alpha = 1.0f, f_beta = 0.0f;
    // cuBLAS is column-major: C^T [N, M] = B [N, K] @ A^T [K, M].
    IMP_CUBLAS_CHECK_LOG(lt_gemm_ex({.transa = CUBLAS_OP_T,
                                     .transb = CUBLAS_OP_N,
                                     .m = N,
                                     .n = M,
                                     .k = K,
                                     .alpha = &f_alpha,
                                     .A = B,
                                     .a_type = CUDA_R_16F,
                                     .lda = K,
                                     .B = A,
                                     .b_type = CUDA_R_16F,
                                     .ldb = K,
                                     .beta = &f_beta,
                                     .C = C,
                                     .c_type = CUDA_R_32F,
                                     .ldc = N,
                                     .compute = CUBLAS_COMPUTE_32F,
                                     .stream = stream}));
}

void g4v_rmsnorm_f32in(const float* x, const half* w, half* out, int rows, int D, float eps,
                       cudaStream_t stream) {
    rmsnorm_f32in_kernel<<<rows, kBlock, 0, stream>>>(x, w, out, D, eps);
    IMP_CUDA_CHECK_LAUNCH();
}

void g4v_rmsnorm_add(float* resid, const float* x, const half* w, int rows, int D, float eps,
                     cudaStream_t stream) {
    rmsnorm_add_kernel<<<rows, kBlock, 0, stream>>>(resid, x, w, D, eps);
    IMP_CUDA_CHECK_LAUNCH();
}

void g4v_axial_pos_add(float* x, const half* tbl, const int* pos_x, const int* pos_y, int np, int D,
                       int pos_size, cudaStream_t stream) {
    const int64_t total = static_cast<int64_t>(np) * D;
    axial_pos_add_kernel<<<static_cast<unsigned>((total + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
        x, tbl, pos_x, pos_y, np, D, pos_size);
    IMP_CUDA_CHECK_LAUNCH();
}

void g4v_avg_pool(const float* in, float* out, int grid_h, int grid_w, int D, int pool, cudaStream_t stream) {
    const int out_w = grid_w / pool;
    avg_pool_kernel<<<(grid_h / pool) * out_w, kBlock, 0, stream>>>(in, out, grid_w, D, pool, out_w);
    IMP_CUDA_CHECK_LAUNCH();
}

void g4v_clamp16(const half* in, half* out, int64_t n, float lo, float hi, cudaStream_t stream) {
    clamp16_kernel<<<static_cast<unsigned>((n + kBlock - 1) / kBlock), kBlock, 0, stream>>>(in, out, n, lo,
                                                                                            hi);
    IMP_CUDA_CHECK_LAUNCH();
}

void g4v_clamp32(float* x, int64_t n, float lo, float hi, cudaStream_t stream) {
    clamp32_kernel<<<static_cast<unsigned>((n + kBlock - 1) / kBlock), kBlock, 0, stream>>>(x, n, lo, hi);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp
