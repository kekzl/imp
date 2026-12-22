#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace imp {

// Fused MXFP8 W8A16 GEMM: D[M,N] fp16 = alpha * A W^T + beta * D; A [M,K] fp16 row-major (16 B aligned), W
// the ModelOpt MXFP8 pair: E4M3 [N, K] (16 B aligned) + one exponent byte per 32 values [N, K/32], value =
// e4m3 * 2^(e - 127). `max_exp`: largest exponent byte of the matrix (mxfp8_max_exponent). The tile holds
// e4m3 * 2^(e - max_exp + 6) as fp16: exact down to blocks 2^11 under the largest.
// K % 64 == 0, N % 8 == 0; false = refused.
[[nodiscard]] bool gemm_mxfp8_f16_tile(const void* a, const void* w_e4m3, const void* exponents, int max_exp,
                                       void* d, int M, int N, int K, float alpha, float beta, bool acc_fp16,
                                       cudaStream_t stream);

}  // namespace imp
