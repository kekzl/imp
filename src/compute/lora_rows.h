#pragma once

#include "compute/lora_slot_pair.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace imp {

// One projection's LoRA delta over row-strided buffers (#522, B-111 S5):
// y[i][0, N) += scale * (x[i][0, K) . A^T) . B^T, A [r, K] and B [N, r] fp16 row-major.
struct LoraRowsArgs {
    const half* A = nullptr;
    const half* B = nullptr;
    int r = 0, K = 0, N = 0;
    float scale = 1.0f;
    const half* x = nullptr;  // [rows][ldx]
    int ldx = 0;
    half* y = nullptr;  // [rows][ldy], accumulated in fp32 and rounded once
    int ldy = 0;
    int rows = 0;
    float* t = nullptr;  // fp32 rank intermediate [rows][r]
};

// Two kernels, no cuBLAS and no allocation: safe under graph capture and on side streams.
void lora_delta_rows(const LoraRowsArgs& a, cudaStream_t s);

// Gathered delta (BGMV): row i reads slot row_slot[i] (< 0 = base row, unchanged) of `table` and gets
// y[i] += table[s].scale * (x[i] . A_s^T) . B_s^T. Per row the arithmetic of lora_delta_rows, so a row
// carries the bits that adapter alone gives it. Everything a replay varies is device data (row_slot,
// table), so a captured graph stays valid across batch mixes; max_r and rows are baked extents.
struct LoraGatherArgs {
    const LoraSlotPair* table = nullptr;  // device [slots] for this (layer, projection)
    const int* row_slot = nullptr;        // device [rows]
    int K = 0, N = 0;
    int max_r = 0;  // largest rank in the table: grid extent and the row stride of t
    const half* x = nullptr;
    int ldx = 0;
    half* y = nullptr;
    int ldy = 0;
    int rows = 0;
    float* t = nullptr;  // fp32 [rows][max_r]
};
void lora_delta_rows_gathered(const LoraGatherArgs& a, cudaStream_t s);

}  // namespace imp
