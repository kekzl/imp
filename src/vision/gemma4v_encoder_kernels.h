#pragma once

// gemma4v encoder's FP32 residual stream (VisionEncoder::encode_impl_gemma4v): FP16 there cost the
// worst row 0.995 cosine vs HF fp32 (activations reach 2766, Gemma-4-26B-A4B tower). Rows of width D.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace imp {

// C[M, N] (FP32) = A[M, K] @ B[N, K]^T, FP16 operands, FP32 accumulate.
void g4v_gemm_f32out(const half* A, const half* B, float* C, int M, int N, int K, cudaStream_t stream);

// out = rmsnorm(x) * w, x FP32.
void g4v_rmsnorm_f32in(const float* x, const half* w, half* out, int rows, int D, float eps,
                       cudaStream_t stream);

// resid += rmsnorm(x) * w: the sandwich post-norm and its residual add.
void g4v_rmsnorm_add(float* resid, const float* x, const half* w, int rows, int D, float eps,
                     cudaStream_t stream);

// x += x-table[pos_x] + y-table[pos_y]; tbl is [2, pos_size, D].
void g4v_axial_pos_add(float* x, const half* tbl, const int* pos_x, const int* pos_y, int np, int D,
                       int pos_size, cudaStream_t stream);

// [grid_h, grid_w, D] -> [grid_h / pool, grid_w / pool, D] mean, row-major like HF _avg_pool_by_positions
// (x // pool + (grid_w / pool) * (y // pool)), FP32 (the tail subtracts std_bias up to 53760).
void g4v_avg_pool(const float* in, float* out, int grid_h, int grid_w, int D, int pool, cudaStream_t stream);

// use_clipped_linears (E2B / E4B towers): out = clamp(in, lo, hi), in == out allowed; NaN stays NaN.
void g4v_clamp16(const half* in, half* out, int64_t n, float lo, float hi, cudaStream_t stream);
void g4v_clamp32(float* x, int64_t n, float lo, float hi, cudaStream_t stream);

}  // namespace imp
