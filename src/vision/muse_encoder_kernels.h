#pragma once

// Kernels of the Muse Glimmer vision encoder. The residual stream is FP32: after block 49 it reaches 1.9e5,
// past the FP16 range. Everything else runs in FP16.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace imp {

// hidden[i] = emb[src[i]] + sum_t weights[i, t] * table[taps[i, t]]: raster patches into window order.
void launch_muse_embed(const half* emb, const int32_t* src, const half* table, const int32_t* taps,
                       const float* weights, float* hidden, int tokens, int dim, int taps_per_token,
                       cudaStream_t stream);

// LayerNorm with weight and bias over an FP32 row; out may be x for the FP32 output.
void launch_muse_layernorm(const float* x, const half* weight, const half* bias, half* out, int rows, int dim,
                           float eps, cudaStream_t stream);
void launch_muse_layernorm(const float* x, const half* weight, const half* bias, float* out, int rows,
                           int dim, float eps, cudaStream_t stream);

// hidden += scale * x + bias (x is the GEMM output divided by `scale`).
void launch_muse_residual(float* hidden, const half* x, const half* bias, float scale, int rows, int dim,
                          cudaStream_t stream);

// Merged token t, channel c, block entry b (row-major 2x2): out[t][4 c + b] = x[merge_src[4 t + b]][c].
void launch_muse_pixel_shuffle(const half* x, const int32_t* merge_src, half* out, int merged, int dim,
                               cudaStream_t stream);

// Weightless RMSNorm over rows, in place.
void launch_muse_rmsnorm(half* x, int rows, int dim, float eps, cudaStream_t stream);

}  // namespace imp
