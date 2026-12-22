#pragma once

// Muse Glimmer 1.5 vision encoder forward: 50 pre-LN blocks (3 windowed, 1 full), pixel shuffle, adapter,
// projection, RMSNorm. Weights are decoded inside the tile GEMMs (MXFP8, NVFP4), no FP16 copy of them.

#include "memory/span.h"
#include "vision/muse_vision.h"
#include "vision/vision_model.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace imp {

class MuseVisionEncoder {
public:
    // `model` uploaded and outliving this encoder. Buffers come from the engine arena, sized for max_patches.
    [[nodiscard]] bool init(const VisionModel& model, int max_patches);
    // Bytes init() takes, from the config alone; equal to taken_bytes() afterwards.
    static size_t demand_bytes(const VisionConfig& c, int max_patches);
    [[nodiscard]] size_t taken_bytes() const { return taken_bytes_; }

    // d_patches: [grid.tokens, features] FP16, raster order. d_out: [grid.tokens / 4, out_hidden_size] FP16.
    [[nodiscard]] bool encode(const half* d_patches, const MuseVisionGrid& grid, half* d_out,
                              cudaStream_t stream);

private:
    [[nodiscard]] bool block(int l, const MuseVisionGrid& grid, cudaStream_t stream);
    [[nodiscard]] bool attention(bool windowed, const MuseVisionGrid& grid, cudaStream_t stream);

    const VisionModel* model_ = nullptr;
    int max_patches_ = 0;
    size_t taken_bytes_ = 0;
    StableSpan<float> d_hidden_;                 // [n, hidden] FP32 residual stream
    StableSpan<half> d_normed_, d_proj_;         // [n, hidden]
    StableSpan<half> d_qkv_;                     // [3, n, hidden]
    StableSpan<half> d_q_, d_k_, d_v_, d_attn_;  // [n, heads, FA2 width]
    StableSpan<half> d_ffn_;                     // [n, intermediate], the adapter's scratch afterwards
    StableSpan<int32_t> d_src_, d_row_, d_col_, d_merge_src_, d_taps_;
    StableSpan<float> d_weights_;
};

}  // namespace imp
