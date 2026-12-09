#pragma once
// Qwen4Exp PLE (n-gram per-layer embedding) kernels. FP16 in/out, FP32 math. The projections
// and grouped norms around them reuse gemm() and hc_grouped_rmsnorm(); layer_extras_ple.cpp wires it.

#include "core/tensor.h"

#include <cuda_runtime.h>
#include <cstdint>

namespace imp {

// In place over q: gv[t, s*d + j] = sigmoid(g) * value[t, j] with
// g = dot(key[t, s, :], q[t, s, :]) / sqrt(d), g = sqrt(max(|g|, 1e-6)) * sign(g).
void ple_gate_value(const Tensor& key, Tensor& q_gv, const Tensor& value, int hc, int d, cudaStream_t stream);

// hidden[t, c] += gv[t, c] + silu(sum_k w[c, k] * x[t - (kernel-1-k)*dilation, c]) with
// x = conv_state (state_len = (kernel-1)*dilation rows, the sequence's past) ++ gvn; then
// conv_state <- the last state_len rows of x. w is depthwise [channels, kernel].
// n_seq sequences of n/n_seq rows each; sequence s's [state_len, channels] FP16 rows start at
// conv_state + (slots ? slots[s] : 0) * slot_stride halves (slots: DEVICE, graph-stable).
// Single sequence: d_real_n (device) caps the committed rows (pad rows), snap_state gets the state
// after d_snap_n rows (verify row-0 snapshot). All three nullable.
// Arguments in the old parameter order (audit D-11); Tensors by pointer, required. The trailing
// snap_state / d_snap_n / d_real_n keep the old nullptr defaults.
struct PleConvAddArgs {
    const Tensor* gv = nullptr;
    const Tensor* gvn = nullptr;
    const Tensor* w = nullptr;
    void* conv_state = nullptr;
    int64_t slot_stride = 0;
    const int* slots = nullptr;
    int n_seq = 0;
    Tensor* hidden = nullptr;
    int channels = 0;
    int kernel = 0;
    int dilation = 0;
    cudaStream_t stream = nullptr;
    void* snap_state = nullptr;
    const int* d_snap_n = nullptr;
    const int* d_real_n = nullptr;
    // With snap_state: the state after d_snap_n + 1 rows (verify second-row snapshot), nullable.
    void* snap2_state = nullptr;
    // With snap_state and no d_snap_n: the state after snap_rows (host) rows, the in-pass prefix snapshot.
    int snap_rows = 0;
    // Slabs from snap_state on, snap2_state - snap_state bytes apart: slab k after d_snap_n + k rows.
    int snap_count = 2;
};
void ple_conv_add(const PleConvAddArgs& a);

// out[i] = lut[raw[i]] for i < count: the n-gram rows' E4M3 bytes to FP16 through the 256-entry
// table of ngram_fp8_to_half(b, scale) (bit-equal to the host gather by construction).
void ple_fp8_lut_expand(const uint8_t* raw, const uint16_t* lut, uint16_t* out, int64_t count,
                        cudaStream_t stream);

// The n-gram table as a kernel argument (NGramTable::device_table): rows [total_rows, head_dim] E4M3 in
// mapped pinned host memory, the hash constants by value.
inline constexpr int kPleMaxHeads = 32;
inline constexpr int kPleMaxNGram = 8;
struct PleNGramDevice {
    const uint8_t* rows = nullptr;  // device address of the mapped pinned table
    int64_t total_rows = 0;
    int64_t multipliers[kPleMaxNGram] = {};
    int64_t offsets[kPleMaxHeads] = {};
    int64_t vocab_sizes[kPleMaxHeads] = {};
    int head_dim = 0;
    int n_heads = 0;
    int ngram_size = 0;
    int eos = -1;
};

// Batched decode, one row per sequence: row s hashes tokens[s] with ctx[s, 0..c) (c = ngram_size - 1, the
// tokens before it), gathers its n_heads rows into out_raw[s, n_heads * head_dim] (an id outside the table
// gives a zero row), then shifts ctx[s] <- (ctx[s, 1..c), tokens[s]) for the next step. Bit-equal to
// ngram_hash + NGramTable::gather_raw. All pointers device; capture-safe.
void ple_ngram_gather_device(const PleNGramDevice& t, const int32_t* tokens, int32_t* ctx, int n,
                             uint8_t* out_raw, cudaStream_t stream);

}  // namespace imp
