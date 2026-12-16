#pragma once

#include "core/tensor.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace imp {

// Native sm_120 FMHA for prefill: WMMA HMMA fragments (mma.sync.m16n8k16.f16) - NOT
// wgmma/TMEM/tcgen05 (sm_90a, sm_100+ only, unavailable on sm_120a).
// Supports FP16, causal, softcap, sliding window, GQA. Head dims 64/96/128/256; falls back
// otherwise. Q:[batch,seq_q,n_heads,hd] K,V:[batch,seq_kv,n_kv_heads,hd] O: same as Q.
// sinks (gpt-oss #547): optional [n_heads] FP16, virtual extra logit column with no V
// contribution, folded into online-softmax init (m=sink, l=1). nullptr = off.
// fixed_kv_order: forward KV scan for every Q tile; a row's bits then do not depend on its tile.
[[nodiscard]] bool fmha_sm120_prefill(const Tensor& Q, const Tensor& K, const Tensor& V, Tensor& O, float scale,
                        bool causal, int sliding_window, float softcap, cudaStream_t stream,
                        int q_offset = 0, const half* sinks = nullptr, bool fixed_kv_order = false);

// FA2 ("echtes FA"): true register-resident FlashAttention-2. QK^T and PV via hand-written
// mma.m16n8k16 f16, softmax+P kept in registers (no S/P/O smem round-trip) - exploits the layout
// identity between the QK accumulator and the PV A-operand (no transpose). Q in registers, only
// K+V (f16) staged in smem. Each warp: 16 rows, independent online softmax. Head dims 64/128/256.
// d_kv_len: optional device int overriding KV length (K.shape[1] is only buffer capacity);
// kernel derives q_offset=seq_kv-seq_q. Grid depends only on seq_q, so a captured graph replays
// correctly as context grows (#847).
// f32_acc: f32-accumulate QK^T and PV whatever the process f16acc default (Qwen4 vision tower: f16acc put
// the image embeddings at relL2 1.08e-2 from f32 accumulation, the unfused cuBLAS path at 4.4e-3).
[[nodiscard]] bool fmha_sm120_fa2_prefill(const Tensor& Q, const Tensor& K, const Tensor& V, Tensor& O,
                                          float scale, bool causal, int sliding_window, float softcap,
                                          cudaStream_t stream, int q_offset = 0,
                                          const int* d_kv_len = nullptr, const half* sinks = nullptr,
                                          bool f32_acc = false);

// One KV window of a windowed FA2 scan (fa2_kv_window.h): K/V rows are absolute rows [kv_base, ...), the call
// scans KV tiles [kv_base / 64, tile_hi) and hands its online-softmax state (m, l, unnormalized O as raw
// register bits) to the next window through `state`. A row sees the same tiles in the same order with the
// same arithmetic as in one call over the whole K/V: bit-identical O.
struct Fa2Window {
    int kv_base = 0;        // absolute row of K/V row 0, a multiple of 64
    int tile_hi = 0;        // first 64-row KV tile past this window
    void* state = nullptr;  // fmha_sm120_fa2_state_bytes(seq_q, batch, n_heads, head_dim)
    bool load = false;      // continue from state (every window but the first)
    bool store = false;     // write state instead of O (every window but the last)
};

// Windowed FA2, causal: fmha_sm120_fa2_prefill with K/V holding rows [win.kv_base, ...) of a seq_kv-row
// context. Batch 1, head_dim 256 (the other instances compile without the window code). false = declined,
// nothing launched.
[[nodiscard]] bool fmha_sm120_fa2_prefill_window(const Tensor& Q, const Tensor& K, const Tensor& V, Tensor& O,
                                                 float scale, int sliding_window, float softcap,
                                                 cudaStream_t stream, int q_offset, int seq_kv,
                                                 const Fa2Window& win, const half* sinks = nullptr);

// Window state bytes for this Q shape (the instance fmha_sm120_fa2_prefill picks), 0 = not windowable.
[[nodiscard]] size_t fmha_sm120_fa2_state_bytes(int seq_q, int batch, int n_heads, int head_dim);

}  // namespace imp
