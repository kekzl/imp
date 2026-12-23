#pragma once

#include "core/tensor.h"
#include "memory/host_pinned.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace imp {

// Token embedding in mapped pinned host memory (#2484): embedding_lookup reads the mapped view,
// one row per token per step. F32/F16/BF16 tables are stored FP16, Q8_0/Q6_K raw, NVFP4 decoded to FP16.
[[nodiscard]] bool host_embedding_supported(QType q);

// FP16 bit patterns of n source elements (F32, F16 or BF16), split over `threads` workers.
void embedding_to_fp16(const void* src, QType q, size_t n, uint16_t* dst, unsigned threads);

// One NVFP4 row: k FP4 codes (low nibble = even column) * E4M3 scale per 16 columns * tensor_scale, FP32.
void nvfp4_row_to_float(const uint8_t* packed, const uint8_t* scales, float tensor_scale, int64_t k,
                        float* out);

// NVFP4 table (packed [n, k/2] FP4, low nibble = even column; emb.scales E4M3 [n, k/16]; emb.tensor_scale) ->
// FP16 [n, k]. rms_eps > 0: every row divided by sqrt(mean(x^2) + rms_eps) before the rounding.
void nvfp4_embedding_to_fp16(const Tensor& emb, float rms_eps, uint16_t* dst, unsigned threads);

// Moves `emb` into a new mapped pinned buffer appended to `pins`; emb.data becomes its device
// view, an NVFP4 one takes the shape [n, k]. False (emb untouched) on an unsupported qtype or a failed
// pinned allocation.
[[nodiscard]] bool place_embedding_on_host(Tensor& emb, std::vector<PinnedBuffer>& pins,
                                           float rms_eps = 0.0f);

}  // namespace imp
