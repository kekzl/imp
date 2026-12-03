#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace imp {

// Row-wise top-M logit indices (best first, ties -> lowest index), d_out[row*m+rank].
// M capped at kRowwiseTopMMax. Feeds the Token-Recycling adjacency table
// (speculative.token_recycling) from the spec-verify chunk: m masked argmax passes per
// row, one block per row (rows <= chunk_pad ~32).
inline constexpr int kRowwiseTopMMax = 16;

void rowwise_topm(const float* d_logits, int rows, int vocab, int m, int32_t* d_out,
                  cudaStream_t stream);

// diagnostics.mtp_alt_probe: ranks 1-2 of row r into d_out[2 * (out_row0 + r) ..]; the pairs are -1 first,
// so a failed pass or d_logits == nullptr (half logits) leaves -1. d_out == nullptr: no-op.
void rowwise_top2_probe(const float* d_logits, int rows, int vocab, int32_t* d_out, int out_row0,
                        cudaStream_t stream);

}  // namespace imp
