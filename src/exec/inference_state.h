#pragma once

#include "compute/rope.h"  // MRopeParams
#include "core/tensor.h"
#include "exec/attention/decode_attn_plan.h"  // DecodeAttnPlan
#include "memory/kv_cache.h"     // KVCache
#include "memory/ssm_state.h"    // SSMState
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <utility>
#include <vector>

#include "exec/gemm_mode.h"

namespace imp {

// Constrained-decoding hooks referenced only by pointer here; full definitions live in
// compute/json_constrain.h / schema_constrain.h / regex_constrain.h, included by the TUs
// that dereference them (executor.cu).
class JsonConstrainer;
class SchemaConstrainer;
class RegexConstrainer;
class GrammarConstrainer;
struct TokenSpan;  // model/vision_spans.h

// All the state needed for a single forward pass invocation.
struct InferenceState {
    // Input tokens
    const int32_t* token_ids = nullptr;  // [n_tokens] on device
    const int* positions = nullptr;      // [n_tokens] on device
    int n_tokens = 0;

    // KV cache for paged attention (decode)
    KVCache* kv_cache = nullptr;
    const int* block_tables = nullptr;  // [n_sequences, max_blocks_per_seq] on device (2D padded)
    // SWA-group block tables (kv_cache.swa_sizing): same shape/stride as block_tables, -1
    // holes outside the trailing window. Sliding-window layers read/write through this table;
    // nullptr when off (all layers use block_tables).
    const int* block_tables_swa = nullptr;
    const int* context_lens = nullptr;  // [n_sequences] on device
    int max_context_len = 0;

    // SSM state for Mamba2 layers (nullptr for non-hybrid models)
    SSMState* ssm_state = nullptr;
    int ssm_seq_id = 0;  // sequence ID for SSM state access (single-sequence path)

    // Batched GDN decode: when ssm_n_seq > 1, rows belong to ssm_n_seq DIFFERENT sequences
    // (one token each); ssm_seq_slots is a DEVICE array of their recurrent-state slot ids.
    // The scan is sequential in tokens (cannot parallelize one sequence over its timeline),
    // so separate sequences batch instead; this is what keeps FFN/attention GEMMs off M=1.
    // Stable device buffer, not the values: a CUDA graph captures the pointer; the host
    // refills it per step, so a changed sequence set does not force a re-capture.
    const int* ssm_seq_slots = nullptr;
    int ssm_n_seq = 1;
    // Multi-candidate verify chunk on a hybrid (roadmap gap 5, Stage 3): rows are ssm_n_seq
    // candidate groups of ssm_seq_tokens rows; group c owns rows
    // [c*ssm_seq_tokens, (c+1)*ssm_seq_tokens) and recurrent slot ssm_seq_slots[c].
    // Rows past ssm_n_seq*ssm_seq_tokens are capture-bucket pads. d_chunk_len carries the
    // per-GROUP row count (uniform), not the whole chunk's. 0 = not a grouped chunk.
    int ssm_seq_tokens = 0;
    // Qwen4Exp PLE, single-sequence forward: HOST token history (prompt, then output) the
    // n-gram context of positions[0] is read from (tokens at pos0-2, pos0-1). Conv rows: the
    // SSM slab tail of ssm_seq_id / ssm_seq_slots.
    const int32_t* ple_hist_in = nullptr;
    int ple_hist_in_n = 0;
    const int32_t* ple_hist_out = nullptr;
    int ple_hist_out_n = 0;
    // prepare_decode_step_host() staged this step's PLE rows. Per state, not per executor:
    // a graph replay skips host code, so an executor flag outlived the step (#2150).
    bool ple_host_ready = false;
    // Batched decode on the device n-gram table (LayerExtras::ple_device_live): the forward gathers its
    // rows from token_ids and the per-row context buffer, which it advances. Set by the per-step path
    // after ple_stage_decode_ctx; a chained pipeline step replays the same graph.
    bool ple_device_ctx = false;
    [[nodiscard]] bool ssm_grouped_chunk() const {
        return is_prefill && ssm_seq_slots != nullptr && (ssm_n_seq > 1 || ssm_group_verify) &&
               ssm_seq_tokens > 0;
    }
    // Batched verify sets it: a group of one (the solo bound verify) is still a grouped chunk.
    bool ssm_group_verify = false;
    // Batched speculative verify (docs/archive/plans/2026-09-11-batched-mtp-verify.md): a grouped
    // chunk whose groups are DIFFERENT requests. Group g reads slot ssm_seq_slots[g], commits
    // state at d_chunk_len rows into ssm_out_slots[g] and at d_snap_n rows into
    // ssm_snap_slots[g]. nullptr = in-place commit, group-0 snapshot into spec_snap_slab.
    const int* ssm_out_slots = nullptr;
    const int* ssm_snap_slots = nullptr;
    // ssm_fac_out + ssm_tap_out need ssm_out_slots: the ssm_tap_levels rows from d_snap_n on also leave as
    // factor rows + taps, indexed [group * ssm_tap_levels + level] (d_chunk_len = d_snap_n + levels + 1).
    int ssm_tap_levels = 0;
    // Factor rows (compute/gdn_factor.cuh, docs/archive/plans/2026-09-12-factored-verify-spare.md):
    // ssm_fac_out carries a drafted row as (g,k,delta) per head instead of a full state slot,
    // [n_ssm_layers][row][head][ssm_fac_stride] float, per-layer stride ssm_fac_layer_stride.
    float* ssm_fac_out = nullptr;
    int ssm_fac_stride = 0;
    int64_t ssm_fac_layer_stride = 0;
    // Conv half of the same rows (compute/ssm_conv_tap.cu): ssm_tap_out stashes the drafted
    // row's conv input.
    void* ssm_tap_out = nullptr;
    int64_t ssm_tap_layer_stride = 0;

    // Batching
    int n_sequences = 1;         // number of sequences in the batch
    int max_blocks_per_seq = 0;  // max blocks per sequence (for 2D block_table indexing)
    // Spec-verify chunk whose attention runs on the batched-decode split-K path (#964):
    // chunk rows are presented as n_sequences same-KV "sequences" with per-row context_lens
    // and row-replicated block_tables. is_prefill stays true so non-attention code keeps
    // chunk-forward semantics.
    bool chunk_decode_attn = false;
    // chunk_decode_attn rows that all have one block table (no multi-candidate blocks): the K/V is walked
    // once for all of them (PagedDecodeTensorArgs::shared_rows).
    bool chunk_rows_share_kv = false;
    // Hybrid / MoE verify chunk: only the attention takes the rows as same-KV sequences (row tables, per-row
    // context lens), so each row reads the paged decode kernel like the step; the rest stays one sequence.
    const int* attn_row_block_tables = nullptr;
    const int* attn_row_ctx_lens = nullptr;
    int attn_row_max_blocks = 0;
    // Draft-tree verify chunk (chunk_decode_attn rows): positions hold the tree depth, so the KV slot of each
    // row and the rows it attends (PagedDecodeTensorArgs::tree) come from here.
    const int* kv_slots = nullptr;
    // attn_tree_groups requests share the chunk evenly (spec/joint_verify.h): each launches over its own rows
    // and block tables, its tree block [p0 | mask per row] follows the one before.
    const int* attn_tree = nullptr;
    int attn_tree_groups = 1;
    DecodeAttnPlan
        attn_row_plan{};        // the batch-1 step graph's plan the rows follow (decode_attn_row_plan_ctx)
    int attn_row_plan_ctx = 0;  // captured verify: every row's plan context (a graph key); 0 = per row
    // Spec-verify chunk forward (#998): small-M GEMMs may read the NVFP4 decode overlay
    // (one weight pass per MR tile) instead of the M>1 prefill dequant path, since on GGUF
    // K-quants the per-chunk dequant cost made speculation net-negative. Set for every verify
    // chunk regardless of attention route.
    bool spec_verify_chunk = false;
    // Verify reads its argmax from greedy_argmax_all over every chunk row: forward_logits skips its own LM
    // head (a second full head pass per verify step, 0.94 ms on the Qwen3.8-27B FP8 head). logits_out empty.
    bool skip_lm_head = false;
    // One row whose logits feed only d_banned_tokens, the stop mask and a greedy argmax: the LM head may be
    // the screened one (gemm.lm_head_screen), exact at the argmax only. Set by the decode step and graph
    // loop.
    bool lm_head_argmax_only = false;
    // Verify step that runs graph-captured: chunks above kSpecVerifyA16MaxRows rows take the
    // small-M block, the step's eager warmup and fidelity forwards too, so graph and eager match.
    bool spec_verify_smallm = false;
    const int* seq_offsets =
        nullptr;  // [n_sequences+1] for ragged prefill token offsets (optional, nullptr for decode)

    // Cross-sequence ragged prefill (roadmap 0(d)): rows are the CONCATENATED prefill
    // chunks of n_sequences requests. Row-wise work (GEMMs, norms, RoPE) runs over all rows
    // in one launch; attention and GDN conv drop to a per-seq loop over
    // [h_seq_offsets[i], h_seq_offsets[i+1]), falling back to the fused batched GDN kernel
    // with seq_offsets + ssm_seq_slots. h_seq_offsets != nullptr is the activation condition:
    // engine sets it only for n_sequences>1, is_prefill, none of vision/MTP/spec-verify/
    // logprobs/constraints/ppl capture/SWA sizing.
    const int* h_seq_offsets = nullptr;    // HOST [n_sequences+1] row prefix sums
    const int* h_seq_q_offsets = nullptr;  // HOST [n_sequences] per-seq prefill_offset
    const int* h_ssm_slots = nullptr;      // HOST [n_sequences] recurrent-state slots
    [[nodiscard]] bool ragged_prefill() const { return is_prefill && n_sequences > 1 && h_seq_offsets != nullptr; }
    // Mixed prefill+decode step: the LAST n_riders sequences
    // of a ragged prefill state are decoding requests with one row each; run_attention gives
    // them one batched paged-decode launch per layer instead of the per-member prefill
    // dispatch.
    int n_riders = 0;
    int rider_max_context_len = 0;

    // Mode
    bool is_prefill = true;
    // Absolute position of state.positions[0] within the full sequence.
    // 0 means single-chunk prefill or first chunk of a chunked prefill.
    // > 0 means a follow-up chunk: tokens [0, prefill_offset) are already in the KV cache.
    int prefill_offset = 0;
    // Request id of a single-sequence prefill (unique per request), -1 otherwise. Owner key of the APA
    // tile cache: a chunk reuses cached tiles only when the same request quantized them.
    int prefill_req_id = -1;
    // HOST [n_sequences] request id per sequence, valid for the forward it is built for; null = not
    // carried. Inkling decode rows find their slot by it (exec/inkling_slot_table.h).
    const int* h_seq_ids = nullptr;

    // Sampling parameters
    float temperature = 1.0f;
    float top_p = 1.0f;
    int top_k = 0;
    int seed = -1;
    // Device int the sampler adds to `seed` each step (graph loop: d_position_). nullptr = none;
    // when set, `seed` is used raw, negative included.
    const int* d_seed_salt = nullptr;
    float min_p = 0.0f;
    float typical_p = 1.0f;  // Locally typical sampling (1.0 = disabled)
    float repetition_penalty = 1.0f;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    int repeat_last_n = 0;  // How many recent tokens to scan (0 = all)

    // DRY (Don't Repeat Yourself) penalty
    float dry_multiplier = 0.0f;  // 0 = disabled
    float dry_base = 1.75f;
    int dry_allowed_length = 2;
    int dry_penalty_last_n = 0;                    // 0 = full history
    const int32_t* host_penalty_tokens = nullptr;  // HOST pointer for DRY scanning
    int n_host_penalty_tokens = 0;                 // its length: DRY runs without any other penalty
    [[nodiscard]] bool dry_active() const {
        return dry_multiplier > 0.0f && host_penalty_tokens != nullptr && n_host_penalty_tokens > 0;
    }

    // Mirostat v2 adaptive entropy sampling
    int mirostat = 0;                  // 0=off, 2=Mirostat v2
    float mirostat_tau = 5.0f;         // Target entropy
    float mirostat_eta = 0.1f;         // Learning rate
    mutable float mirostat_mu = 0.0f;  // Running variable (updated by sampling)

    // Token history for penalty computation (device pointer, owned by engine)
    const int32_t* penalty_tokens = nullptr;
    int n_penalty_tokens = 0;
    // Device-side penalty token count (for CUDA graph loop where count grows
    // each iteration). When non-null, forward_decode_async reads the count
    // from *d_n_penalty_tokens instead of n_penalty_tokens.
    const int* d_n_penalty_tokens = nullptr;

    // Logprobs: when true, forward() copies logits to h_logits_pinned_ for CPU extraction
    bool logprobs = false;
    int top_logprobs = 0;

    // JSON mode: when non-null, apply logit mask before sampling
    JsonConstrainer* json_constrainer = nullptr;
    SchemaConstrainer* schema_constrainer = nullptr;
    RegexConstrainer* regex_constrainer = nullptr;
    GrammarConstrainer* grammar_constrainer = nullptr;
    // Output tokens still available to this request (max_tokens - produced). A constrainer
    // can forbid illegal tokens but not force termination, so once only enough tokens remain
    // to close the document, the mask narrows to closers (#1104). -1 = unknown, no narrowing.
    int constrain_remaining_tokens = -1;

    // Logit bias (host-side, applied via cudaMemcpy before sampling)
    const std::pair<int32_t, float>* logit_bias = nullptr;
    int n_logit_bias = 0;

    // Banned tokens: set logits to -inf before sampling (e.g. chat template special tokens)
    const int32_t* banned_tokens = nullptr;  // HOST pointer, small list
    int n_banned_tokens = 0;
    const int32_t* d_banned_tokens = nullptr;  // DEVICE pointer (for CUDA graph path)
    int n_d_banned_tokens = 0;
    // Graph path twin of the host stop mask: these ids are banned only while
    // *d_stop_mask_active != 0, a device flag post_decode_step_kernel writes
    // from think_logic::stop_mask_active. All three set, or none.
    const int32_t* d_stop_mask_tokens = nullptr;
    int n_d_stop_mask_tokens = 0;
    const int* d_stop_mask_active = nullptr;

    // Force token: when >= 0, set ALL logits except this token to -inf.
    // Used by think-budget to force </think> generation via logit manipulation
    // so the token lands correctly in the KV cache (NVIDIA NIM approach).
    int32_t force_token = -1;

    // Vision: when non-null, replace vision_token_id positions with vision embeddings
    const half* vision_embeddings = nullptr;  // [n_vision_tokens, d_model] FP16 on device
    int vision_token_id = -1;                 // <image_soft_token> ID
    int vision_token_id2 = -1;                // second placeholder id (Gemma-4 audio beside images), -1 none
    int n_vision_tokens = 0;                  // total in the buffer, across all chunks

    // How many image tokens EARLIER chunks already placed. token_ids is one chunk; without
    // this the k-th placeholder of a later chunk would take the k-th embedding of the image,
    // the wrong region, silently. Zero when the prompt is prefilled in one go.
    int vision_emb_offset = 0;

    // Serial prefill of a ModelConfig::vision_bidir_sliding model: the prompt's picture runs (HOST,
    // prompt positions). Their rows re-run each sliding layer non-causally (vision_bidir_rerun.h).
    const TokenSpan* image_spans = nullptr;
    int n_image_spans = 0;

    // DeepStack (Qwen3-VL): extra visual features ADDED at image-token positions after each
    // of the LM's first n_deepstack layers. Indexed by LM layer (0/1/2), not the vision block
    // tapped (blocks 5/11/17). Each entry has the same shape as vision_embeddings.
    static constexpr int kMaxDeepStack = 4;
    const half* deepstack_embeddings[kMaxDeepStack] = {};
    int n_deepstack = 0;

    // M-RoPE: per-token (t,h,w) positions, [3, n_tokens] on device. Present on EVERY step of
    // an M-RoPE model, even text-only (all three rows equal, bit-identical to single-axis).
    // Always-on because rope dispatch branches on this pointer; a flipping branch would bake
    // the wrong rotation into a CUDA-graph replay. Null for non-M-RoPE models.
    MRopeParams mrope;

    // Graph-captured verify chunk (#847). ctx_capacity > 0 makes chunked continuation
    // attention replayable across context growth: gather grids and KV scratch are sized for
    // ctx_capacity, kernels read real lengths from device (context_lens[0], d_past_len)
    // instead of baking max_context_len/prefill_offset. Requires n_sequences==1 and an
    // FA2-served config (WorkspacePlanner::chunk_capture_supported).
    int ctx_capacity = 0;
    const int* d_past_len = nullptr;  // device int == prefill_offset
    // Device int == real (unpadded) chunk length. Hybrid recurrent-state
    // updates (conv tail, scan final state) read it so the padding rows of a
    // captured verify chunk don't advance the committed state.
    const int* d_chunk_len = nullptr;
    // Speculative verify: second per-sequence recurrent slab, written with the state as of
    // row d_snap_n, alongside the committed one at the real last row. A partial acceptance
    // landing on that row adopts it instead of restoring pre-chunk state and re-forwarding.
    // nullptr disables it; nothing else changes.
    void* spec_snap_slab = nullptr;
    const int* d_snap_n = nullptr;
    // Bytes between spec_snap_count contiguous slabs from spec_snap_slab on (GDN conv + scan, PLE conv,
    // single chunk): slab k holds the state as of d_snap_n + k rows, k accepted drafts adopt it. 0 = one
    // slab.
    int64_t spec_snap2_off = 0;
    int spec_snap_count = 2;
    // The state as it was BEFORE this chunk. The conv snapshot's leading values
    // come from there; reading them from the live buffer races the commit that
    // another block writes into it.
    void* spec_prev_slab = nullptr;
    // Prefix snapshot inside one prefill pass (runtime.prefill_snapshot_in_pass): the GDN conv, the GDN
    // scan and the PLE conv also write their state as of chunk row prefill_snap_row into this
    // SSMState-layout slab (a RecurrentSnapshotStore slab). nullptr = off.
    void* prefill_snap_slab = nullptr;
    int prefill_snap_row = 0;
};

}  // namespace imp
