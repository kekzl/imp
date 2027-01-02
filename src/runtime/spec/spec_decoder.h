#pragma once

// Speculative decoding (B-172 step 4): draft sources, verify gates and counters. Held by value in
// Engine; reaches shared engine state only through EngineServices, never a back-pointer.
// 4a: n-gram/suffix, token recycling, sampled + constrained verify, stats. 4b: the MTP head
// (MtpDrafter, mtp_drafter.h, held here by value) and DSpark. 4c: the verify chunk's buffers,
// capture and batched state (SpecVerifier, spec_verifier.h, held here by value). The verify drivers
// and gates: SpecVerifyDriver (spec_verify_driver.h, held by Engine after stop_ and graph_).

#include "core/dispatch_policy_fwd.h"
#include "runtime/engine_metrics_snapshot.h"
#include "runtime/engine_services.h"
#include "runtime/spec/mtp_drafter.h"
#include "runtime/spec/spec_verifier.h"
#include "runtime/draft_tree.h"
#include "runtime/spec_gates.h"
#include "runtime/spec_mask_econ.h"
#include "runtime/suffix_draft.h"
#include "memory/vram_owned.h"

#include <chrono>
#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace imp {

struct Request;
class TokenRecycleTable;
class DSparkDrafter;  // src/runtime/dspark_drafter.h

// Steady clock in ms, for the speculation economics.
[[nodiscard]] inline double spec_clock_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

class SpecDecoder {
public:
    explicit SpecDecoder(EngineServices svc);
    ~SpecDecoder();
    SpecDecoder(const SpecDecoder&) = delete;
    SpecDecoder& operator=(const SpecDecoder&) = delete;

    // ── Model-level gate ──
    // Model-level half of SpecVerifyDriver::gates_ok, read per decode step. Resolved ONCE at the end
    // of Engine::init, never lazily: a lazy cache locks the answer in before ssm_state_ is final.
    void resolve_model_capable(bool recurrent, bool experts_on_host, bool chunked_prefill);
    [[nodiscard]] bool model_capable() const noexcept { return model_capable_; }

    // ── Drafter switches per request ──
    // Effective n-gram speculation state for a request: honors the per-request
    // tri-state override (Request::spec_override), else the global default.
    // A model that can never speculate must not look "enabled": the
    // decode loop chops itself into miss_burst bursts whenever this says
    // yes, and a model whose gates always fail made greedy output depend
    // on request history via those burst boundaries (#1299). This is
    // what makes SpecVerifyDriver::gate_refusal's "GGUF-MoE stays on the async
    // loop" comment true.
    [[nodiscard]] bool ngram_enabled(const Request& req) const {
        return spec_ngram_source(drafter_state(req));
    }
    // Does ANY drafter exist for this request? The verify step is shared
    // (n-gram/suffix matcher, MTP head, token recycling all feed the same
    // chunk), so ENTERING the step must ask this, not "is the n-gram source
    // on" - conflating them silently disabled MTP when ngram=false.
    [[nodiscard]] bool any_drafter_enabled(const Request& req) const {
        return spec_any_drafter(drafter_state(req));
    }

    // ── n-gram / suffix source ──
    // Per-request suffix index (speculative.suffix): lazily built over input ++ prediction, extended with
    // output tokens as they land. Erased when the request finishes (request_tables.h row).
    SuffixDraftIndex& suffix_index(const Request& req);
    std::unordered_map<int, SuffixDraftIndex>& suffix_indexes() noexcept { return suffix_idx_; }
    void maybe_rearm(Request& req) const;  // burst-hybrid re-arm of a given-up request
    [[nodiscard]] int effective_miss_burst(const Request& req) const;

    // ── Token recycling (speculative.token_recycling) ──
    // Engine-scoped, cross-request adjacency table, lazily sized to the model vocab. Fed per verify step
    // (prompt bigrams once, then new output tokens); drafts when suffix/n-gram/MTP come up empty.
    TokenRecycleTable& recycle_table();
    void recycle_feed(Request& req);

    // ── Verify gates: sampled (speculative.sampled), constrained, multi-candidate ──
    // Sampled verify (spec_sampled.cpp). Refusal: nullptr = verify may run.
    [[nodiscard]] const char* sampling_refusal(const Request& req) const;
    // Multi-candidate chunks: refused under penalties (not replicated) and sampling (draws per candidate).
    [[nodiscard]] static bool mc_refused(const Request& req);
    // A constrained request the verify cannot serve: sampled with speculative.sampled_constrained off, or
    // its masked verifies proved slower than eager (judge_masked_verify).
    [[nodiscard]] static bool constrained_refused(const Request& req, const cfg::Speculative& scfg);
    // Sampled with a live constraint: the verify masks every row on the device (spec_constrained_rows.h)
    // instead of mask-checking a greedy row's argmax.
    [[nodiscard]] static bool masks_rows(const Request& req);
    // One MTP-drafted masked verify into req.spec_mask_tally; true when it just doomed the request to eager
    // (spec_mask_econ.h), the caller then unbinds MTP.
    [[nodiscard]] static bool judge_masked_verify(Request& req, const cfg::Speculative& scfg,
                                                  const MaskedVerifyStep& s);
    // Does req's constraint mask, in its current FSM state, allow `tok`? apply_mask over a zero row,
    // one float back; false on any error (the caller then stops accepting).
    [[nodiscard]] bool constraint_allows(const Request& req, int32_t tok, cudaStream_t stream);
    // Arms the row draws of the chunk starting at this step (tree: its nodes, empty = linear); false (armed
    // off) when greedy.
    [[nodiscard]] bool arm_verify_sampling(const Request& req, const DraftTree& tree);

    // ── MTP head (mtp_drafter.h) ──
    MtpDrafter& mtp() noexcept { return mtp_; }
    const MtpDrafter& mtp() const noexcept { return mtp_; }
    // Enable MTP-based speculative decoding (MtpDrafter::enable): K = draft length (1-4 typical); the
    // hybrid verify scratch is prewarmed in the same labelled scope. False when the head is absent or the
    // workspace alloc fails. API glue (imp_enable_mtp_spec_decode), init time only.
    [[nodiscard]] bool enable_mtp(int k);

    // ── Verify chunk: buffers, capture, batched state (spec_verifier.h) ──
    SpecVerifier& verifier() noexcept { return verifier_; }
    const SpecVerifier& verifier() const noexcept { return verifier_; }
    // Pre-size the speculative verify path's lazy scratch at init (A7 step 5.4, spec_verify_capture.cpp).
    void prewarm_scratch();
    // A verify that ran its chunk forward and emits nothing: restore the committed hybrid state,
    // roll the KV back to p0, count a miss if asked. Always false (the eager step runs).
    [[nodiscard]] bool verify_abandon(int req_id, bool hybrid, int rec_slot, int p0, bool count_miss,
                                      cudaStream_t stream);
    // Batched verify (spec_batch_verify.cpp): up to depth draft tokens for the request's next positions,
    // written to out; returns the count.
    int batch_draft(Request& req, int depth, int32_t* out, bool& from_mtp);

    // ── DSpark block drafter (speculative.dspark_model, spec_dspark.cpp) ──
    // Loads the drafter and arms the executor feature tap; true when none is configured. offloaded =
    // --gpu-layers is on (refused). The drafter holds the context of up to DSparkDrafter::sequences requests,
    // bound by their prefill (dspark_bind_); a request without one decodes plain.
    [[nodiscard]] bool load_dspark(bool offloaded);
    [[nodiscard]] bool dspark_on() const noexcept { return dspark_ != nullptr; }
    // One verify of `emitted` tokens started at t0: true when the block drafter's wall-time window says
    // stop (spec_time_stop). The first window of an arm is judged at 8 verifies, each later one whole at 32:
    // judged per verify, a slow stretch of a winning request cost it 128 plain tokens (Qwen4-35B-A3B +
    // DFlash2, 4500-token code: 434.1 vs 512.2 tok/s).
    [[nodiscard]] bool dspark_time_poor(Request& req, std::chrono::steady_clock::time_point t0,
                                        int emitted) const;
    // The n-gram form of the rule (spec_ngram_time_stop): one verify of wall_ms that emitted `emitted`
    // tokens.
    [[nodiscard]] bool ngram_time_poor(Request& req, double wall_ms, int emitted) const;
    // After a verify: give up drafting when acceptance, misses or time_poor say so.
    void judge_giveup(Request& req, bool time_poor, bool ngram_timed = false) const;
    // A draft miss hands over to a plain loop burst; the next verify entry prices plain decode on it.
    static void mark_miss_burst(Request& req);
    void price_miss_burst(Request& req) const;
    // Prompt rows [offset, offset + n) of req at feature-tap rows [row0, row0 + n). An unbound request takes
    // a free context, else the one with the fewest tokens left to generate when its own budget is larger.
    void dspark_prefill_feed(const Request& req, int offset, int n, int row0 = 0);
    [[nodiscard]] bool dspark_bound(int req_id) const { return dspark_ && dspark_slot_(req_id) >= 0; }
    void dspark_release(int req_id);  // request end: its context is free
    std::vector<int32_t> dspark_draft(const Request& req);
    // Before a verify of other drafts: appends the kept plain-step rows, which dspark_draft would.
    void dspark_sync(const Request& req);
    // Tree over the lattice of the last dspark_draft (speculative.dspark_tree nodes); empty = no lattice.
    [[nodiscard]] DraftTree dspark_tree() const;
    // One propose pass over every bound request of `reqs`; result i is the tree of request i with at most
    // max_nodes[i] nodes, empty when unbound or 0.
    std::vector<DraftTree> dspark_trees(const std::vector<std::shared_ptr<Request>>& reqs,
                                        const std::vector<int>& max_nodes);
    // rows: chunk rows 0 .. rows - 1, or the first `rows` entries of a tree's path, from feature-tap row
    // row0.
    void dspark_post_verify(const Request& req, int rows, int pos0, const std::vector<int>& path = {},
                            int row0 = 0);
    // Plain decode step: every bound request of `rows` (its row in `rows`, position context_len - 1 +
    // pos_bias): keeps its feature row; dspark_draft appends the kept rows before it proposes. Without them
    // a re-armed request drafts over a context gap (0 of 14 accepted after a 128-token burst, Qwen4-35B-A3B
    // + DFlash2).
    void dspark_stash_row(const std::vector<std::shared_ptr<Request>>& rows, int pos_bias,
                          cudaStream_t stream);
    // The same for one decode row at feature-tap row `row` (a rider of a ragged prefill).
    void dspark_stash_at(const Request& req, size_t row, int pos_bias, cudaStream_t stream);

    // ── Counters (#1321) ──
    // Engine thread and tests only; /metrics reads them through Engine::metrics_snapshot().
    [[nodiscard]] const SpecStats& stats() const noexcept { return stats_; }
    void count_miss() noexcept { stats_.miss_steps++; }
    // One verify step's tally, aggregate plus per draft source.
    void record(bool from_mtp, long long drafted, long long accepted, long long emitted, double wall_ms,
                bool sampled = false) noexcept;
    void log_stats() const;

private:
    // The configuration half, split out so the rule itself lives in
    // spec_gates.h as a pure function and CI can test its truth table without
    // a GPU. The engine supplies the state; it does not own the rule.
    SpecDrafterState drafter_state(const Request& req) const;

    EngineServices svc_;

    bool model_capable_ = false;

    std::unordered_map<int, SuffixDraftIndex> suffix_idx_;

    std::unique_ptr<TokenRecycleTable> recycle_;
    // (speculative.recycle_loop removed: measured a loss on every prompt
    // class tried, see CHANGELOG. The eager token-recycling drafter above stays.)

    VramOwned<char> probe_row_;  // [vocab] float, constraint_allows

    SpecStats stats_{};  // session telemetry (logged when a request finishes)

    MtpDrafter mtp_{svc_};  // after svc_: initialised from it

    // DSpark: its context rows come from the executor feature tap into dspark_feat_
    // ([executor max tokens, feature_dim] FP16).
    std::unique_ptr<DSparkDrafter> dspark_;
    VramOwned<char> dspark_feat_;
    struct DsparkSlot {         // drafter context i (DSparkDrafter::select)
        int req = -1;           // request it belongs to, -1 = free
        long long left = 0;     // tokens that request may still generate, at its last feed
        VramOwned<char> stash;  // [kDsparkStashRows, feature_dim] FP16, plain-step rows not yet appended
        int stash_n = 0;
        int stash_pos0 = 0;
    };
    std::vector<DsparkSlot> dspark_slots_;
    [[nodiscard]] int dspark_slot_(int req_id) const;    // -1 = unbound
    [[nodiscard]] int dspark_bind_(const Request& req);  // its slot, taken when unbound; -1 = none to take
    // Plain ms per token when measured within 4096 tokens of ctx, else 0 (unknown).
    [[nodiscard]] double plain_ms_near_(int ctx) const;
    mutable double plain_ms_per_tok_ = 0.0;  // maybe_rearm and price_miss_burst write both
    mutable int plain_ctx_ = 0;
    void dspark_stash_flush_(int slot, int end_pos);  // appends the kept rows below end_pos

    SpecVerifier verifier_{svc_, mtp_};  // after mtp_: reads its draft depth
};

}  // namespace imp
