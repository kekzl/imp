#pragma once

// The MTP head as a draft source (B-172 step 4b): workspace, per-request bindings, prefill and verify
// feeds, the batched head pass + graph, the MTP carry, accuracy counters. Held by value in SpecDecoder
// (spec_.mtp()); reads engine state through EngineServices, never a back-pointer. Its own class so
// SpecDecoder stays under the 60-function ratchet. TUs: spec_mtp*.cpp.

#include "core/cuda_raii.h"
#include "memory/host_pinned.h"
#include "runtime/engine_services.h"
#include "runtime/spec/mtp_alt_probe.h"
#include "runtime/spec_batch_verify_state.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace imp {

struct Request;
struct VerifySampling;     // compute/sampling.h
struct MtpDraftWorkspace;  // src/compute/mtp_forward.h
struct MtpPassTables;      // src/compute/mtp_forward.h
struct MtpHeadGraphs;      // src/runtime/mtp_head_graph.h
struct MtpWorkspaceShape;  // src/compute/mtp_workspace_bytes.h
struct NvFP4QuantResult;   // src/quant/nvfp4_quant.h
struct MtpRequestState;    // src/runtime/spec_request.h

// Typed owners of the forward-declared MTP state: operator() = delete (spec_mtp_workspace.cpp,
// spec_mtp_head_graph.cpp).
struct MtpDraftWorkspaceDeleter {
    void operator()(MtpDraftWorkspace* ws) const noexcept;
};
struct MtpHeadGraphsDeleter {
    void operator()(MtpHeadGraphs* g) const noexcept;
};

// Sampled verify refusal (spec_sampled.cpp), nullptr = verify may run. Free so the MTP feed gate and
// SpecDecoder::sampling_refusal read one rule.
[[nodiscard]] const char* spec_sampling_refusal(const EngineServices& svc, const Request& req);

class MtpDrafter {
public:
    explicit MtpDrafter(EngineServices svc);
    ~MtpDrafter();
    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;

    // ── Workspace (spec_mtp_workspace.cpp) ──
    // Enable MTP-based speculative decoding. K = draft length (1-4 typical). Requires model->mtp_->loaded;
    // allocates the workspace. prewarm_state_scratch: SpecVerifier's hybrid verify scratch prewarm, run
    // inside the labelled alloc scope. Init time only. False when the head is absent or the alloc fails.
    [[nodiscard]] bool enable(int k, const std::function<void()>& prewarm_state_scratch);
    [[nodiscard]] bool enabled() const noexcept { return mtp_k_ > 0; }
    [[nodiscard]] int k() const noexcept { return mtp_k_; }
    // Plan row "MTP draft workspace" (init_kv_cache): prices it, keeps the figure, returns it.
    size_t plan_workspace();
    // Taken before Serving when the plan reserved it.
    void take_planned_workspace(const std::function<void()>& prewarm_state_scratch);
    void free_workspace();  // ~Engine: device buffers, then the depth goes to 0

    // ── Drafting (spec_mtp.cpp) ──
    // draft_one: one draft step. Not for direct production use; wired
    // into the decode loop internally.
    // d_top2: ranks 1-2 of the step's logits (diagnostics.mtp_alt_probe), nullptr = none.
    [[nodiscard]] bool draft_one(int prev_token_id, const void* d_h_prev, int hidden_dim, int vocab_size,
                                 int* out_token_id, const int32_t* d_prev_token = nullptr,
                                 int32_t* d_out_token = nullptr, int32_t* d_top2 = nullptr);
    // Feed one prefill chunk's (token, hidden) pairs into the MTP-side KV
    // cache so the head enters decode with the same context as the main
    // model. Call right after the chunk forward (hidden_ holds only this
    // chunk). Pairs follow the DeepSeek MTP convention (emb(t_{i+1}), h_i);
    // the LAST chunk's final pair uses the just-sampled next_token and seeds
    // the pending draft chain. Handles bind/reuse via longest-common-prefix
    // truncation, unbinds on an uncoverable gap. Best-effort: failure just
    // disables MTP drafting for this request.
    void prefill_feed_chunk(const Request& req, int offset, int chunk_len,
                            int next_token /* -1 on non-last chunks */);

    // Tracks MTP next-token prediction accuracy against the actual sampled
    // token. Populated by step_decode when enabled() and the
    // batch is single-sequence. Informational only, does not affect generation.
    struct Accuracy {
        int matches = 0;
        int total = 0;
        float rate() const { return total > 0 ? static_cast<float>(matches) / total : 0.0f; }
    };
    Accuracy accuracy() const noexcept { return mtp_accuracy_; }
    // Per-lookahead accept rate: chain_accept_[k] tracks drafts that were the
    // (k+1)-th in a chain at draft time. chain_accept_[0] == mtp_accuracy_;
    // chain_accept_[1] predicts 2 steps ahead, etc.
    std::vector<Accuracy> chain_accept() const noexcept { return mtp_chain_accept_; }
    void accuracy_reset() noexcept;  // also resets MTP KV cache pos
    // After an eager decode step (spec_mtp_decode.cpp): score the pending predictions against next_token,
    // then feed (next_token, h) and chain-draft. lone = the step's only row, nullptr at batch > 1 or no
    // token.
    void track_decode(const Request* lone, int32_t next_token);

    // ── Verify consumer (#847) ──
    // The MTP head is a draft SOURCE for step_spec_verify_: when the
    // suffix/ngram matcher has no draft, the pending MTP chain fills the
    // verify chunk. The single MTP workspace tracks ONE request at a time
    // (batch-1 gate, same as the verify loop itself).
    // Sync invariant: ws->mtp_pos == req->context_len() - 1; pair i is
    // (emb(t_{i+1}), h_i), so after P pairs the head is ready to draft the
    // token after t_P. mtp_active_.history holds tokens t_0..t_P (size ==
    // mtp_pos + 1), letting a follow-up request resume the cache over a
    // shared prefix via longest-common-prefix match.
    // ── Per-request bindings (batched verify, spec_batch_verify_state.h) ──
    // The fields above describe the ACTIVE binding (mtp_active_.req and its
    // workspace KV slot); other live requests keep theirs parked in
    // mtp_pool_; activate swaps one in (selecting its KV slot).
    MtpBind& active() noexcept { return mtp_active_; }
    const MtpBind& active() const noexcept { return mtp_active_; }
    MtpBindPool& pool() noexcept { return mtp_pool_; }
    const MtpBindPool& pool() const noexcept { return mtp_pool_; }
    void activate(int req_id);  // park the active one, load req_id's (must be bound)
    void release(int req_id);   // request end: binding dropped, slot freed, history kept
    // After a prewarm: no slot history, so the first chat takes the committed slot 0 (32 MiB per further
    // one).
    void forget_slots();
    // The MTP head is bound to this request: its per-step feed needs every token on the host (no async loop).
    [[nodiscard]] bool holds_eager(const Request& req) const;
    // Binds the head: serial prefill. prompts_this_step = the scheduler's prefill batch size,
    // bound_cap = the bound verify's sequence cap (1 when the bound lane is off).
    [[nodiscard]] bool takes_prompt(const Request& req, int prompts_this_step, int bound_cap) const;
    void unbind_if_behind(int req_id, int cur_pos);  // concurrent server: batched steps unbind
    // Economics guard: an MTP-filled verify step costs ~2x a loop step plus K
    // chain forwards plus the hybrid partial-accept replay, so the classic
    // acceptance_poor gate (<15%) never fires at MTP's 44-90% accept even
    // when the step economics lose outright. Tracks emitted-per-MTP-verify
    // and dooms MTP drafting for the request when the average can't beat the
    // break-even (1 + f*k, priced on the k that actually RAN, not the
    // configured ceiling).
    // Adaptive chain depth (AIMD): a fully accepted chain steps toward the
    // configured mtp_k_, any rejection steps toward 1. Draft-poor
    // prompts converge to k=1, draft-rich prompts keep the deep chain.
    // 0 = not bound yet (falls back to mtp_k_).
    int chain_k() const noexcept;  // live adaptive depth, floor 1
    // The depth THIS request resolved to: its own `speculative.mtp_k`, or the
    // server default, bounded by what the process armed. 0 = no MTP drafting
    // for this request. This is the AIMD ceiling; a caller that asked for
    // mtp_k=1 on a k=2 server must not ride the ladder back up to 2.
    int request_k(const Request& req) const;
    // Per-request form of the adaptive depth: the live chain, clamped to the
    // request's ceiling. 0 when the request declined the head.
    int chain_k(const Request& req) const;
    // Consume the pending MTP chain as the verify draft for req (empty when
    // MTP is off / unbound / stale / KV-cap reached).
    std::vector<int32_t> take_draft(const Request& req);
    // After a verify step: feed the emitted tokens' (token, hidden-row)
    // pairs, then chain-draft the next mtp_k_ tokens for the next
    // verify step. Must run BEFORE the hybrid partial-accept re-forward
    // (it reads this chunk's hidden rows).
    // row0: hidden-buffer row offset of the rows that produced the emitted
    // tokens: 0 for the linear chunk, the winning candidate's first row for
    // a multi-candidate chunk.
    void post_verify_update(const Request& req, int emitted, int row0 = 0);
    // The drafts of the last post_verify_update are still being computed (take_draft waits for them).
    [[nodiscard]] bool chain_in_flight() const noexcept { return chain_rb_.n > 0; }
    // Counts the draft chains: equal = no pair was fed since.
    [[nodiscard]] uint64_t chain_serial() const noexcept { return chain_serial_; }
    void unbind(const char* why);
    // diagnostics.mtp_alt_probe (spec_mtp_batched.cpp): score one verify of req's chain, before the next
    // draft replaces it. draft = the verified drafts, target = the verify's token per row (nd + 1),
    // matched = drafts accepted. No-op with the probe off, a non-MTP or a sampled verify.
    void alt_probe_score(const Request& req, bool from_mtp, bool greedy, std::span<const int32_t> draft,
                         const int32_t* target, int matched);

    // ── Batched feeds (spec_mtp_batched.cpp, spec_mtp_head_graph.cpp) ──
    // After a batched verify: one ragged head pass over every bound
    // request's emitted (token, hidden-row) pairs, then one LM-head pass over
    // the last pair of each -> the next draft per request. rows[g] = the
    // request's first hidden row in the chunk, emitted[g] its emitted count.
    // bv: the batched verify's state (SpecVerifier::bv()).
    void batched_feed(const std::vector<std::shared_ptr<Request>>& reqs, const std::vector<int>& rows,
                      const std::vector<int>& emitted, const BatchVerifyState& bv, cudaStream_t stream);
    // the MTP carry: after a batched decode forward, copy each bound row's hidden row into its slot's
    // carry (input position context_len - 1 + pos_bias; 1 = a chained pipeline step); a full carry feeds
    // first.
    void carry_rows(const std::vector<std::shared_ptr<Request>>& rows, int pos_bias, cudaStream_t stream);
    // Feed the carried rows whose next token is known; draft_k > 0: when that is all of them, draft too.
    void carry_flush(const Request& req, int draft_k = 0);

private:
    // The inputs mtp_resolve_request needs, read off this engine.
    MtpRequestState request_state(const Request& req) const;
    // MTP binds at prefill only a request that can verify (spec_gates.h mtp_binds_request).
    [[nodiscard]] bool feed_wanted(const Request& req) const;
    int acquire_slot(const Request& req, int offset);  // mtp_pick_slot over the free slots, -1 = none
    // First prefill chunk takes a head slot; false = the request drafts nothing.
    [[nodiscard]] bool bind_prompt(const Request& req, int offset);
    // Shared helper: run pair catch-up + chain draft from host token list.
    [[nodiscard]] bool feed_pairs(const int32_t* tokens, const void* d_hidden_rows, int n_pairs,
                                  bool chain_after, bool defer = false);
    // feed_pairs' chain after its last pair: K drafts into the pending chain, the head KV rolled back.
    // pred = the last pair's host draft (-1 on the device chain).
    // defer: the drafts' D2H is queued only, land_chain() waits for it.
    [[nodiscard]] bool feed_chain(int K, bool device_chain, int pred, bool defer);
    void land_chain();  // drafts in flight -> the active binding's pending chain; no valid draft unbinds
    void set_pending(std::vector<int32_t>&& chain);
    // batched_feed's pass rows (spec_mtp_batched.cpp): every bound request's emitted pairs.
    struct FeedRows;
    void collect_feed_rows(const std::vector<std::shared_ptr<Request>>& reqs, const std::vector<int>& rows,
                           const std::vector<int>& emitted, FeedRows& out);
    [[nodiscard]] bool workspace_shape(MtpWorkspaceShape& s) const;
    [[nodiscard]] size_t workspace_plan_bytes() const;
    // The NVFP4 draft LM head (speculative.mtp_nvfp4_head) the lone and batched chains read, or nullptr.
    [[nodiscard]] const NvFP4QuantResult* draft_lm_head_nvfp4(NvFP4QuantResult& view) const;
    // The batched head pass over tables already on the device: feed, draft LM head and, per verify depth past
    // 1 and the KV has room, one more feed + LM head for the next draft per request (a graph replay with
    // the MTP head graph), then the drafts' D2H + sync into *drafts. Returns the draft count (m per
    // level); -1 = feed, -2 = LM head, -3 = D2H failed.
    // draws: n_draws draft_row_draws() rows of the bound requests (coupled MTP drafts), 0 =
    // argmax.
    [[nodiscard]] int head_pass(const MtpPassTables& tab, const void* hidden, const NvFP4QuantResult* head,
                                const BatchVerifyState& bv, cudaStream_t stream, const int32_t** drafts,
                                const VerifySampling* draws = nullptr, int n_draws = 0);
    void batched_set_draft(const Request& req, int emitted, std::span<const int32_t> drafts);
    // track_decode past the sync gate: norm the step's hidden row, chain-draft K tokens, keep one pair.
    void decode_chain(int32_t next_token, void* h_data, int cur_pos, int K);
    // diagnostics.mtp_alt_probe (spec_mtp_batched.cpp): b's pending chain gets its rank-2 tokens from top2
    // (2 ints per level, n levels, -1 past them); alt_record_pass does it for every request of a head pass
    // (top-2 rows laid out like its drafts); the summary line every kMtpAltProbeLogEvery verifies, or now
    // when forced.
    void alt_record(MtpBind& b, const int32_t* top2, int n);
    void alt_record_pass(const std::vector<std::shared_ptr<Request>>& reqs, const std::vector<int>& bound_g,
                         int levels, int n_out, cudaStream_t stream);
    void alt_probe_log(bool force);
    void alloc_alt_probe();  // enable(): d_alt_top2_ with the probe on (spec_mtp_workspace.cpp)

    EngineServices svc_;

    // Workspace + draft length for MTP-driven speculative decoding. Active
    // when mtp_k_ > 0 AND the loaded model has model->mtp_->loaded.
    int mtp_k_ = 0;
    // Plan row "MTP draft workspace" (init_kv_cache), taken before Serving by take_planned_workspace.
    size_t mtp_workspace_planned_bytes_ = 0;
    // Device buffers: mtp_workspace_free in free_workspace (~Engine).
    std::unique_ptr<MtpDraftWorkspace, MtpDraftWorkspaceDeleter> mtp_ws_storage_;
    // Rolling MTP-draft-accuracy across the active session.
    // mtp_pool_.pending_prediction is the prediction made at the end of the
    // PREVIOUS decode step; compared to the actual next_token at the start
    // of the CURRENT step. -1 = no pending prediction (start of session,
    // batch>1, prediction call failed, etc).
    Accuracy mtp_accuracy_{};
    // K>1 chain measurement: window of pending predictions. Each entry is
    // (prediction, lookahead_at_draft, intended_position). When the engine
    // generates a token at intended_position, the matching entry is verified
    // and chain_accept_[lookahead] is incremented.
    struct ChainEntry {
        int prediction = 0;
        int lookahead = 0;
        int intended_position = 0;
    };
    std::vector<ChainEntry> mtp_pending_chain_;
    std::vector<Accuracy> mtp_chain_accept_;
    MtpBind mtp_active_;  // the active binding (req >= 0)
    MtpBindPool mtp_pool_;
    // The lone verify's drafts on their way to the host. n > 0: they belong to the active binding.
    struct ChainReadback {
        PinnedBuffer h;
        CudaEvent done;
        int n = 0;
    };
    ChainReadback chain_rb_;
    uint64_t chain_serial_ = 0;
    std::unique_ptr<MtpHeadGraphs, MtpHeadGraphsDeleter> mtp_head_graphs_;
    // diagnostics.mtp_alt_probe: ranks 1-2 per draft row of one pass (kMtpChainSlots x kMtpMaxChainK rows),
    // allocated by enable() only with the probe on; its counters.
    VramOwned<int32_t> d_alt_top2_;
    MtpAltProbe alt_probe_;
};

}  // namespace imp
