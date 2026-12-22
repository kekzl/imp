#pragma once
// Pieces of the MTP draft step shared between its TUs (mtp_forward.cpp, mtp_feed.cpp, mtp_workspace.cpp,
// mtp_kernels.cu) and the Qwen4Exp layer (mtp_forward_qwen4exp.cu). Not part of the public draft API
// (mtp_forward.h).

#include "compute/mtp_forward.h"

namespace imp {

// One device buffer of the head, counted in ws.device_bytes and the mtp_workspace pool.
[[nodiscard]] bool mtp_dev_alloc(MtpDraftWorkspace& ws, void** p, size_t bytes);
// The two head KV caches of kv_bytes each: regions with slot 0 committed when growable serves several
// slots, else two buffers. mtp_kv_release returns the regions (fixed buffers are freed by the caller).
[[nodiscard]] bool mtp_kv_allocate(MtpDraftWorkspace& ws, size_t kv_bytes, int n_kv_slots, Backend* growable);
void mtp_kv_release(MtpDraftWorkspace& ws);
// mtp_commit_slot without the device synchronize before it (the caller has no launch queued).
[[nodiscard]] bool mtp_commit_slot_now(MtpDraftWorkspace& ws, int slot);

// Gated one-row attention over the MTP KV cache: ws.d_input_norm -> ws.d_attn_residual, appends
// this row's K/V at ws.mtp_pos and advances it.
[[nodiscard]] bool mtp_attention_row(const MtpHead& mtp, MtpDraftWorkspace& ws, int hidden_dim,
                                     cudaStream_t stream);  // false: a copy failed, draft abandoned

// MTP KV-cache attention (mtp_attn_scan.cu): one CTA of kMtpScanThreads per (query row, head).
constexpr int kMtpScanThreads = 512;
constexpr int kMtpScanMaxHeadDim = 512;  // head_dim % 8 == 0 and <= this (mtp_workspace_allocate)
// kMtpScanMaxSplits: compute/mtp_workspace_bytes.h (the plan prices ws.d_scan_part from it).

// Both scan kernels opted into the device's largest dynamic smem, once per process (a per-workspace
// value is process-wide: a smaller cache would lower it under a larger one). False: attribute call failed.
[[nodiscard]] bool mtp_scan_smem_opt_in();

// head_dim % 8 == 0 and <= kMtpScanMaxHeadDim, smem opted in; false logs which (mtp_workspace_allocate).
[[nodiscard]] bool mtp_attn_scan_supported(int head_dim);

// FP16: query row r of q [n_rows, num_heads, head_dim] at position base_ctx + r attends cache rows
// [0, base_ctx + r + 1) of k/v [*, num_kv_heads, head_dim] -> out [n_rows, num_heads, head_dim]; ring > 0:
// a ring of `ring` rows, window mtp_ring_lo with d_hi (the slot's largest position written + 1, may be null).
// split_part (ws.d_scan_part): one row over > 512 cache rows runs split-K.
void mtp_attn_scan(const void* q, const void* k_cache, const void* v_cache, void* out, int base_ctx,
                   int n_rows, int num_heads, int num_kv_heads, int head_dim, cudaStream_t stream,
                   float* split_part = nullptr, int ring = 0, const int* d_hi = nullptr);

// Multi-slot rows: row r at d_pos[r] attends its window of slot d_slots[r] (k/v base + slot * slot_elems,
// ring and d_hi[slot] as mtp_attn_scan); max_pos = max over d_pos sizes the scores. split_part
// (ws.d_scan_part) and n_rows <= kMtpScanSlotSplitRows: kMtpScanSlotSplits CTAs per (row, head) + combine.
// Arguments in the old parameter order (audit D-11); ring 0 / d_hi / split_part nullptr are the old defaults.
struct MtpAttnScanSlotsArgs {
    const void* q = nullptr;
    const void* k_base = nullptr;
    const void* v_base = nullptr;
    void* out = nullptr;
    const int* d_slots = nullptr;
    const int* d_pos = nullptr;
    int64_t slot_elems = 0;
    int max_pos = 0;
    int n_rows = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    cudaStream_t stream = nullptr;
    int ring = 0;
    const int* d_hi = nullptr;
    float* split_part = nullptr;
};
void mtp_attn_scan_slots(const MtpAttnScanSlotsArgs& a);
// The kernels mtp_attn_scan_slots launches with window-sized smem (direct, split): the funcs of their nodes
// in a captured graph (mtp_scan_nodes_find).
const void* mtp_attn_scan_rows_fn();
const void* mtp_attn_scan_rows_split_fn();
// Query heads per CTA of a GQA-grouped scan kernel func (0 = not one).
int mtp_attn_scan_group_of(const void* func);
// Dynamic smem a scan node of `func` needs for a window of `rows` (direct, split or grouped).
size_t mtp_scan_node_smem(const void* func, int rows);

// lm_head over ws.d_h_final, then argmax into the caller's slot (mtp_draft_step contract); d_top2: ranks
// 1-2 of the logits (diagnostics.mtp_alt_probe), nullptr = none.
[[nodiscard]] bool mtp_emit_token(MtpDraftWorkspace& ws, const Tensor& main_lm_head, int hidden_dim,
                                  int vocab_size, int* out_token_id, cudaStream_t stream,
                                  const NvFP4QuantResult* lm_head_nvfp4, int32_t* d_out_token,
                                  const void* lm_head_fp8, const float* lm_head_fp8_scales,
                                  int32_t* d_top2 = nullptr);

// Qwen4Exp draft layer (docs/plans/2026-09-28-qwen4exp-mtp.md, steps 1-9). In: the token
// embedding in ws.d_fc_in, d_h_prev [hc_count * hidden]. Out: sample_hidden in ws.d_h_final,
// multi_hidden in ws.d_hc_x (the next step's h_prev). d_h_prev may alias ws.d_hc_x.
[[nodiscard]] bool mtp_qwen4exp_layer(const void* d_h_prev, const MtpHead& mtp, MtpDraftWorkspace& ws, int hidden_dim,
                        cudaStream_t stream);

// The K/V rows alone of n (token, hc hidden row) pairs, appended at ws.mtp_pos: with one layer, all a later
// draft reads of a fed pair. n <= ws.feed_rows_cap. false: a kernel declined, ws.mtp_pos not moved.
[[nodiscard]] bool mtp_qwen4exp_feed_rows(const int32_t* h_tokens, const void* d_hidden_rows, int n,
                                          const MtpHead& mtp, const Tensor& main_tok_emb,
                                          MtpDraftWorkspace& ws, int hidden_dim, cudaStream_t stream);

// Its scratch (hc_feed_bytes) and ws.feed_rows_cap; none for a head without hc streams or when refused.
void mtp_hc_feed_allocate(MtpDraftWorkspace& ws);

// n rows of k/v [num_kv_heads, head_dim] into the active slot's ring at ws.mtp_pos (which stays).
void mtp_kv_append_rows(const MtpDraftWorkspace& ws, const void* d_k, const void* d_v, int n,
                        cudaStream_t stream);

// Launch wrappers of mtp_kernels.cu; FP16 buffers unless stated.
// out[r] = a[r] | b[r]: two [n_rows, hidden_dim] into [n_rows, 2 * hidden_dim].
void mtp_concat_rows(const void* a, const void* b, void* out, int hidden_dim, int n_rows,
                     cudaStream_t stream);
// y[0, n) += x[0, n).
void mtp_add_inplace(void* y, const void* x, int n, cudaStream_t stream);
// attn_out [n_rows, num_heads, head_dim] *= sigmoid(gate), gate = second half of each q_full head.
void mtp_gate_attn_out(void* attn_out, const void* q_full, int num_heads, int head_dim, int n_rows,
                       cudaStream_t stream);
// One row without KV history: out[h] = sigmoid(gate[h]) * v[GQA group of h].
void mtp_gated_v_broadcast(const void* q_full, const void* v, void* out, int num_heads, int num_kv_heads,
                           int head_dim, cudaStream_t stream);
// Argmax of ws.d_logits_f32 (f32) or ws.d_logits into device int d_out.
void mtp_argmax_logits(const MtpDraftWorkspace& ws, bool f32, int vocab_size, int* d_out,
                       cudaStream_t stream);
// ws.d_b_k / d_b_v row r into the ring of slot d_slots[r] at d_pos[r].
void mtp_kv_append_slot_rows(const MtpDraftWorkspace& ws, const int* d_slots, const int* d_pos, int n,
                             cudaStream_t stream);

// Body weight w (0 fc, 1-4 q k v o, 5-7 gate up down) applied to `in`: the NVFP4 copy at <= 32 rows, else
// gemm.
void mtp_body_proj(const MtpDraftWorkspace& ws, int w, const Tensor& in, const Tensor& W, Tensor& out,
                   cudaStream_t stream);

// Pinned staging + copy event of the batched head pass's tables (mtp_pass_tables.cpp); false = none.
[[nodiscard]] bool mtp_pass_staging_create(MtpDraftWorkspace& ws);

}  // namespace imp
