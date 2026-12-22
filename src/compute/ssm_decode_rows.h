#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace imp {

// Mamba2 batched decode read in place from the input projection: row i of proj is
// [z (inner) | x (inner) | B (bc) | C (bc) | dt (n_heads)], inner = n_heads * head_dim, bc = n_groups *
// state_size, and owns the conv and scan state of pool slot seq_slots[i] (device table; null = slot i).
struct SsmDecodeRowsArgs {
    const half* proj = nullptr;
    const half* conv_w = nullptr;  // [inner + 2 * bc, 4]
    const half* conv_b = nullptr;  // optional
    float* conv_pool = nullptr;
    int64_t conv_slot_stride = 0;  // floats
    half* xbc = nullptr;           // [n_seq, inner + 2 * bc], conv + SiLU output
    const float* A_log = nullptr;
    const float* D = nullptr;
    const float* dt_bias = nullptr;
    void* h_pool = nullptr;
    size_t h_slot_stride_bytes = 0;
    bool h_fp16 = false;
    half* y = nullptr;  // [n_seq, inner], gated: y * SiLU(z)
    const int* seq_slots = nullptr;
    int n_seq = 0, n_heads = 0, head_dim = 0, state_size = 0, n_groups = 0;
    cudaStream_t stream = nullptr;
};

// Conv1d + SiLU, then the gated scan: two PDL launches, no column copies. Per row bit-identical to
// ssm_conv1d_decode_silu + ssm_scan_decode. false = shape not served, nothing launched.
[[nodiscard]] bool ssm_decode_rows(const SsmDecodeRowsArgs& a);

}  // namespace imp
