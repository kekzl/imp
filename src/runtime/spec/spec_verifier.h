#pragma once

// The verify chunk's machinery (B-172 step 4c): staging buffers, the hybrid state scratch, the
// graph-captured chunk (#847) and the batched verify's state. Held by value in SpecDecoder
// (spec_.verifier()); reads engine state through EngineServices. The verify drivers run in
// SpecVerifyDriver (spec_verify_driver.h).
// TUs: spec_verify_buffers.cpp, spec_verify_capture.cpp, spec_batch_verify.cpp.

#include "core/cuda_raii.h"
#include "memory/host_pinned.h"
#include "memory/vram_owned.h"
#include "runtime/engine_services.h"
#include "runtime/spec_batch_verify_state.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <tuple>
#include <vector>

namespace imp {

struct InferenceState;
struct Tensor;
class MtpDrafter;

// Device/pinned staging for the verify chunk (lazy-init, K+1 capacity).
// Ints of the staging block: 3 per row + 4 scalars, a draft tree adds its base, a mask and a slot per row.
// Tree part: one p0 per request of a joint verify (spec/joint_verify.h), a mask and a KV slot per row.
inline constexpr size_t kTreeStageHeads = 6;
constexpr size_t spec_stage_ints(int chunk_cap, bool tree) {
    const auto cap = static_cast<size_t>(chunk_cap);
    return (3 * cap) + 4 + (tree ? kTreeStageHeads + (2 * cap) : 0);
}

// #1055: tokens/positions/row-ctx-lens + the 3 length scalars live in ONE
// device block (d_stage) with a pinned host twin, one H2D per
// step; the named pointers below are stable sub-pointers into it. Same
// layout trick for [argmax | topm], one D2H per step.
struct SpecVerifyBuffers {
    VramOwned<int32_t> d_stage;
    PinnedBuffer h_stage;  // pinned twin of d_stage (T5b)
    int32_t* d_tokens = nullptr;
    int* d_positions = nullptr;
    VramOwned<int> d_block_table;
    VramOwned<int> d_block_table_swa;  // SWA-group mirror (kv_cache.swa_sizing)
    int* d_context_len = nullptr;
    int* d_past_len = nullptr;    // device int: p0 (cached-prefix length)
    int* d_chunk_len = nullptr;   // device int: real (unpadded) chunk length
    VramOwned<int32_t> d_argmax;  // head of the [argmax | topm] block
    // diagnostics.spec_trace only: the chunk's full logits, so the trace can
    // report the top-2 gap per row rather than just which token won.
    VramOwned<float> d_logits;
    std::vector<float> h_logits;
    std::vector<float> h_gate_logits;  // diagnostics.decode_logits_verify: the chunk rows' logits
    PinnedBuffer h_argmax;  // pinned, [argmax | topm] twin (T5b)
    // Token-Recycling top-M harvest (speculative.token_recycling): per-row
    // top-M logit ids from the verify chunk, chunk_cap * kRowwiseTopMMax.
    int32_t* d_topm = nullptr;  // = d_argmax + chunk_cap
    int32_t* h_topm = nullptr;  // = h_argmax + chunk_cap
    // #964 decode-attention verify route (dense, eager): per-row context lens
    // [chunk_cap] and row-replicated block tables [chunk_cap * table_cap] so
    // the chunk's attention runs the batched-decode split-K kernels: row i
    // becomes a same-KV "sequence" with ctx p0+1+i (causality via lengths).
    int* d_row_ctx_lens = nullptr;  // sub-pointer into d_stage
    VramOwned<int> d_row_block_tables;
    PinnedBuffer h_row_tables_pinned;  // pinned staging, chunk_cap * table_cap (T5b)
    // Window layers' twin (kv_cache.swa_sizing only), -1 where nothing was sent.
    VramOwned<int> d_row_block_tables_swa;
    PinnedBuffer h_row_tables_swa;
    bool row_tables_swa_cleared = false;
    // What the device tables hold, so an unchanged table is not sent again: rows x ints of the row
    // tables' pinned twin, and d_block_table's content.
    int row_tables_rows = 0;
    size_t row_tables_ints = 0;
    std::vector<int> block_table_sent;
    // Joint verify (spec/joint_verify.h): the block table each request's joint_rows device rows hold.
    std::vector<std::vector<int>> joint_tables;
    int joint_rows = 0;
    int chunk_cap = 0;
    int table_cap = 0;
    // Hybrid (SSM/GDN) verify: device scratch holding the committed
    // recurrent-state slab across the speculative chunk forward (the chunk
    // advances state through rejected draft positions; on partial acceptance
    // the slab is restored and the accepted prefix re-forwarded).
    VramOwned<char> state_scratch;
    VramOwned<char> state_snap;   // mid-chunk recurrent snapshots: slab k = state after k + 1 chunk rows
    int64_t state_snap2_off = 0;  // bytes between slabs, 0 = one slab only
    int state_snap_count = 1;     // slabs in state_snap (snap_rows())
    int* d_snap_n = nullptr;      // device row count the snapshot is taken at
    // Draft tree, behind the scalars in d_stage: [p0 | ancestor mask per row] and the KV slot per row.
    int* d_tree = nullptr;
    int* d_kv_slots = nullptr;
    size_t state_scratch_bytes = 0;
};

// Capture-fidelity tallies (diagnostics.spec_capture_fidelity). checked is
// the number of cached-graph replays compared against an eager forward of
// the same state; differing counts those whose row-0 argmax disagreed.
struct SpecCaptureFidelity {
    long long checked = 0;
    long long differing = 0;
    double max_delta = 0.0;
};

class SpecVerifier {
public:
    SpecVerifier(EngineServices svc, const MtpDrafter& mtp);
    ~SpecVerifier();
    SpecVerifier(const SpecVerifier&) = delete;
    SpecVerifier& operator=(const SpecVerifier&) = delete;

    // ── Staging buffers and hybrid state scratch (spec_verify_buffers.cpp) ──
    SpecVerifyBuffers& bufs() noexcept { return bufs_; }
    [[nodiscard]] bool ensure_buffers(int chunk_cap, int max_blocks);
    void free_buffers();
    [[nodiscard]] bool ensure_state_scratch();
    // KV plan charge for the hybrid verify scratch (init_kv_cache).
    [[nodiscard]] size_t state_scratch_plan_bytes(size_t ssm_footprint_bytes, int reserved_slots) const;
    void prewarm_state_scratch();  // init time; a no-op once sized or on a non-hybrid model
    // The committed slab of the next verify, copied behind the draft chain while the host works.
    void stage_prev_state(int req_id, int rec_slot, int context_len, cudaStream_t stream);
    // True once if state_scratch holds req_id's slab at context_len and no draft chain ran since.
    [[nodiscard]] bool take_prev_state(int req_id, int rec_slot, int context_len);

    // ── Graph-captured verify chunk (#847, spec_verify_capture.cpp) ──
    // One cached cudaGraphExec_t per padded chunk length (bucket); replayed
    // every verify step after per-step device-buffer refresh. The chunk
    // forward reads all growing lengths from device (InferenceState
    // ctx_capacity mode), so a graph stays valid across context growth.
    int capture_ctx_tier(int ctx_padded, bool paged_attn = false) const;
    // True when this verify step may use the captured path: config on, not
    // doomed, no legacy-GGUF GDN state, no MoE offload, executor-supported
    // attention config, padded context within the resolved capacity.
    // Resolves the capacity + allocates the executor scratch on first
    // eligible use. Hybrids with SSMState qualify: the recurrent chunk
    // kernels read the real chunk length from device (d_chunk_len) so pad
    // rows never advance the committed state.
    [[nodiscard]] bool capture_ready(int ctx_padded, int rows, bool paged_attn = false);
    // Round the real chunk length up to its capture bucket.
    int capture_bucket(int chunk_len) const;
    int capture_bucket_max() const;
    // Launch the cached graph for state.n_tokens (or warm up / capture one).
    // Returns true when the forward ran (replay or captured+launched); false
    // means the caller runs the eager forward itself (warmup, capture or
    // launch failure). Sets the doomed flag after repeated failures: the
    // caller must then clear the state's capture fields before its eager
    // forward (a doom inside the forward means the capture path itself threw).
    [[nodiscard]] bool captured_forward(InferenceState& state, Tensor& logits_out, cudaStream_t stream);
    void free_graphs();
    // A reference: the verify helpers read it again after captured_forward may have set it.
    [[nodiscard]] const bool& capture_doomed() const noexcept { return capture_doomed_; }
    // paged_attn: see capture_ctx_tier.
    [[nodiscard]] int capture_ctx_cap(bool paged_attn = false) const noexcept {
        return paged_attn ? std::max(capture_ctx_cap_, svc_.rt.max_seq_len) : capture_ctx_cap_;
    }
    SpecCaptureFidelity capture_fidelity() const noexcept {
        return {fidelity_checked_, fidelity_differing_, fidelity_max_delta_};
    }

    // ── Batched speculative verify (speculative.batch_verify, spec_batch_verify.cpp) ──
    // docs/archive/plans/2026-09-11-batched-mtp-verify.md, state types in spec_batch_verify_state.h.
    BatchVerifyState& bv() noexcept { return bv_; }
    const BatchVerifyState& bv() const noexcept { return bv_; }
    // Init time, sized from max_batch_size. mtp_batch_verify_k: lowered to 1 when the factor rows fail.
    [[nodiscard]] bool ensure_batch_bufs(int& mtp_batch_verify_k, cudaStream_t stream);
    void free_batch_bufs();
    int acquire_spare_slot(int req_id);

private:
    struct SpecVerifyGraph {
        CudaGraphExec exec;  // RAII: destroyed on map erase/clear
        int eager_uses = 0;  // first use per slot runs eager (algo warmup)
    };

    // Snapshot slabs: 1, 2 where GDN conv + fused scan + PLE conv write later rows, kSpecBlockSnapSlabs
    // there with the block drafter.
    [[nodiscard]] int snap_rows() const;
    // True when a speculative mode can reach the hybrid verify (KV plan charge + init prewarm).
    [[nodiscard]] bool state_scratch_wanted() const;
    struct PrevState {  // whose committed slab state_scratch holds (stage_prev_state)
        int req = -1, slot = -1, ctx = -1;
        uint64_t chain = 0;
        bool operator==(const PrevState&) const = default;
    };
    PrevState prev_state_;
    // diagnostics.spec_capture_fidelity: replay `exec` after an eager forward of the same state, diff
    // row 0. False = the replay launch failed (the caller launches again).
    [[nodiscard]] bool fidelity_replay(InferenceState& state, Tensor& logits_out, cudaGraphExec_t exec,
                                       int rec_slot, cudaStream_t stream);
    // Capture, instantiate and launch the graph for `slot`; false = eager fallback (doom counted).
    [[nodiscard]] bool capture_into(SpecVerifyGraph& slot, InferenceState& state, Tensor& logits_out,
                                    int rec_slot, cudaStream_t stream);

    EngineServices svc_;
    const MtpDrafter& mtp_;  // sibling in SpecDecoder: draft depth for the capture buckets

    SpecVerifyBuffers bufs_;

    // Keyed by (padded chunk length, ctx tier, recurrent slot, group rows).
    // The tier (context rounded up to a power of two) sizes the gather
    // grids: a graph baked for the full 32k capacity spends ~3x the gather
    // time at short contexts, so graphs re-capture when the context outgrows
    // their tier (rare, amortized over thousands of verify steps). Hybrids
    // bake the recurrent-slab pointers (SSMState::seq_base(slot)) into the
    // graph, so each slot keys its own graphs (-1 for dense models), bounded
    // by SSMState::max_sequences (verify is batch-1-gated). Group rows is
    // the grouped recurrent geometry (rows per candidate group on a hybrid,
    // 0 = linear): the scan bakes gridDim.y = W and the per-group row count.
    // Attention plan: the rows' decode_attn_plan_ctx (0 = no per-row attention route).
    std::map<std::tuple<int, int, int, int, int>, SpecVerifyGraph> graphs_;
    int capture_ctx_cap_ = -1;  // resolved capacity; -1 = unresolved, 0 = disabled
    uint64_t capture_ws_gen_ = 0;
    int capture_failures_ = 0;
    bool capture_doomed_ = false;
    // diagnostics.spec_capture_fidelity tallies (see the flag in dispatch_policy.h).
    long long fidelity_checked_ = 0;
    long long fidelity_differing_ = 0;
    double fidelity_max_delta_ = 0.0;

    // docs/archive/plans/2026-09-11-batched-mtp-verify.md.
    BatchVerifyState bv_;
};

}  // namespace imp
