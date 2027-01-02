#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace imp {

// DFlash2 block drafter kernels (runtime/dspark_drafter.h). Rows are the rows of one draft block, FP16.
constexpr int kDflash2Taps = 2;       // conv_kernel_size
constexpr int kDflash2TopK = 16;      // selector_top_k
constexpr int kDflash2TopkSegs = 64;  // stage-1 CTAs per row
constexpr int kDflash2MaxRank = 256;  // selector_rank

// Grouped dynamic 2-tap causal conv over block rows, side 0 (sublayer input) or 1 (sublayer output):
//   y[t, c] = (base[0, c] + coef[t, side, 0, c / group]) * x[t, c]
//           + (t >= 1 ? (base[1, c] + coef[t, side, 1, c / group]) * x[t - 1, c] : 0)
// coef [rows, 2 sides * 2 taps * d / group], base [2 taps, d] (the side's slice of base_kernel).
// _in writes FP16; _out adds onto the FP32 residual stream (it reaches 3.2e4 on Qwen4-35B-A3B-Dflash2,
// an FP16 stream went non-finite in layer 1). x and y must not alias.
// block > 0: the rows are several blocks of that many, t counts inside its own.
void dflash2_conv_in(const half* x, const half* coef, const half* base, half* y, int rows, int d, int group,
                     cudaStream_t stream, int block = 0);
void dflash2_conv_out(const float* x, const half* coef, const half* base, float* y, int rows, int d,
                      int group, cudaStream_t stream, int block = 0);
// y[i] = float(x[i]).
void dflash2_widen(const half* x, float* y, int n, cudaStream_t stream);

// Per row the kDflash2TopK largest logits, value descending (lowest index first on ties):
// vals [rows, 16] FP32, ids [rows, 16]. Non-finite logits are skipped. part_vals / part_ids: scratch
// [rows, kDflash2TopkSegs * 16].
void dflash2_topk(const half* logits, int rows, int vocab, float* vals, int32_t* ids, float* part_vals,
                  int32_t* part_ids, cudaStream_t stream);

// Greedy chain walk over rows 1 .. rows - 1 of the block (row 0 is the anchor):
//   score[c] = vals[e, c] + sum_r pred[prev, r] * hs_proj[e, r] * succ[ids[e, c], r]
// prev = *anchor for row 1, else the token picked at the row before; the first largest score wins.
// pred / succ [vocab, rank], hs_proj [rows, rank], vals / ids as dflash2_topk wrote them for `rows` rows.
// out[e] = picked token (out[0] untouched).
void dflash2_selector_walk(const float* vals, const int32_t* ids, const half* hs_proj, const half* pred,
                           const half* succ, const int32_t* anchor, int rows, int rank, int vocab,
                           int32_t* out, cudaStream_t stream);

// The same scores for every predecessor candidate: out[e - 1, p, c], rows 1 .. rows - 1, prev = ids[e - 1, p]
// (row 1: p = 0 is *anchor, the other p stay unwritten). Unset ids score -inf.
void dflash2_pair_scores(const float* vals, const int32_t* ids, const half* hs_proj, const half* pred,
                         const half* succ, const int32_t* anchor, int rows, int rank, int vocab, float* out,
                         cudaStream_t stream);

}  // namespace imp
