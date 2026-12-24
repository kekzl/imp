#pragma once

// Screened FP8 LM head for one decode row (gemm.lm_head_screen). An NVFP4 copy of the head scores every
// vocab row (s); a per-row bound c (load time) gives |fp8_logit - s| <= c * ||x||_2. Every 8-row tile
// holding a row with s + c * ||x|| >= max(s - c * ||x||) is recomputed with the FP8 head's split-K MMA
// chain (fp8_head_mma_kernel's bits); the other rows keep s and lie provably below the exact maximum, so
// the argmax equals the full FP8 head's. Rows at -1e30 before the threshold (bans) never set it.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "quant/nvfp4_quant.h"

namespace imp {

// Widest head the screen serves. One greedy stream, off -> on: width 2048 gains on Qwen4, LFM2.5 is neutral;
// Qwen3-8B (4096) 295 -> 264 tok/s, Qwen3-14B (5120) 175 -> 165; five models of 2688 to 6656 gain nothing.
constexpr int kLmHeadScreenMaxCols = 2048;
[[nodiscard]] constexpr bool lm_head_screen_pays(int64_t cols) {
    return cols <= kLmHeadScreenMaxCols && cols % 256 == 0;
}

// Load time: c[r] = ||w8_r - w4_r||_2 * (1 + 1e-4) + 1e-3 * (||w8_r||_2 + ||w4_r||_2), w8 = FP8 code * row
// scale, w4 = the NVFP4 copy (linear micro-scales). The 1e-3 term covers both kernels' FP32 rounding.
// False (nothing launched): K % 16 or a shape mismatch.
[[nodiscard]] bool lm_head_screen_bound(const void* w8, const float* row_scales, const NvFP4QuantResult& w4,
                                        float* c, int M, int K, cudaStream_t stream);

// Scratch floats lm_head_screen_exact needs: partial maxima, threshold, ||x||, the last-block ticket (zero at
// allocation: the bulk is cudaMemset once).
constexpr int kLmHeadScreenPartials = 128;
constexpr int kLmHeadScreenThr = kLmHeadScreenPartials;
constexpr int kLmHeadScreenNx = kLmHeadScreenPartials + 1;
constexpr int kLmHeadScreenTicket = kLmHeadScreenPartials + 2;
constexpr int kLmHeadScreenScratch = kLmHeadScreenPartials + 3;

// Decode: y holds s (the NVFP4 GEMV output, FP32 [M]) on entry; the candidate tiles get the FP8 head's
// exact logits. x: the normed row (FP16 [K]) both heads read. False (nothing launched): K % 256.
[[nodiscard]] bool lm_head_screen_exact(const void* w8, const float* row_scales, const float* c,
                                        const half* x, float* y, float* scratch, int M, int K,
                                        cudaStream_t stream);

}  // namespace imp
