#pragma once

// Chunked prefill over a quantized (or paged FP16) KV cache without a whole-context FP16 copy: the past is
// gathered to FP16 one window at a time (fa2_kv_window_plan.h) and FA2 carries its online-softmax state
// across windows (Fa2Window, head_dim 256). O is bit-identical to one FA2 call over the full gathered K/V;
// the scratch is window + chunk rows per plane instead of the context (2 x n_kv_heads x head_dim x 2 B per
// token: Qwen4-35B-A3B 2 GiB at 1048576 tokens).

#include "core/tensor.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <functional>

namespace imp {

// Writes past rows [row0, row0 + rows) of one layer's K and V as FP16 [rows, nkv * hd] into k / v.
using KvPastGather = std::function<void(int row0, int rows, half* k, half* v)>;

struct Fa2WindowedChunkArgs {
    const Tensor* q = nullptr;      // [n, nh * hd] F16
    Tensor* o = nullptr;            // [n, nh * hd] F16
    const half* k_chunk = nullptr;  // the chunk's own K rows [n, nkv * hd]
    const half* v_chunk = nullptr;
    int n = 0;
    int att_off = 0;  // past rows; the chunk sits at absolute rows [att_off, att_off + n)
    int nh = 0;
    int nkv = 0;
    int hd = 0;
    float scale = 0.0f;
    int sliding_window = 0;
    float softcap = 0.0f;
    const half* sinks = nullptr;
    int window = 0;             // rows per window (kv_window_rows); <= 0: one window
    half* k_scratch = nullptr;  // kv_window_scratch_rows(att_off, n, window) x nkv * hd each
    half* v_scratch = nullptr;
    void* state = nullptr;  // fmha_sm120_fa2_state_bytes(n, 1, nh, hd); unread with one window
    cudaStream_t stream = nullptr;
};

// false: FA2 declines the shape (checked before anything runs). Throws if a later window declines.
[[nodiscard]] bool fa2_prefill_kv_windowed(const Fa2WindowedChunkArgs& a, const KvPastGather& gather);

}  // namespace imp
