#pragma once

// Speculative decoding (B-172 step 4): draft sources, verify gates and counters. Held by value in
// Engine; reaches shared engine state only through EngineServices, never a back-pointer.
// 4a: n-gram/suffix, token recycling, sampled + constrained verify, stats. 4b: the MTP head
// (MtpDrafter, mtp_drafter.h, held here by value) and DSpark. The verify driver, capture and
// buffers (4c) still live on Engine and join here; until then they pass BatchVerifyState in.

#include "runtime/engine_metrics_snapshot.h"
#include "runtime/engine_services.h"
#include "runtime/spec/mtp_drafter.h"
#include "runtime/spec_gates.h"
#include "runtime/suffix_draft.h"
#include "memory/vram_owned.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace imp {

struct Request;
class TokenRecycleTable;
class DSparkDrafter;  // src/runtime/dspark_drafter.h

class SpecDecoder {
public:
    explicit SpecDecoder(EngineServices svc);
    ~SpecDecoder();
    SpecDecoder(const SpecDecoder&) = delete;
    SpecDecoder& operator=(const SpecDecoder&) = delete;

    // ── Model-level gate ──
    // Model-level half of Engine::spec_verify_gates_ok_, read per decode step. Resolved ONCE at the end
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
    // what makes spec_verify_gates_ok_'s "GGUF-MoE stays on the async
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
    // A constrained request the verify cannot serve: a sampled one.
    [[nodiscard]] static bool constrained_refused(const Request& req);
    // Does req's constraint mask, in its current FSM state, allow `tok`? apply_mask over a zero row,
    // one float back; false on any error (the caller then stops accepting).
    [[nodiscard]] bool constraint_allows(const Request& req, int32_t tok, cudaStream_t stream);
    // Arms executor->set_verify_sampling for the chunk starting at this step; false (armed off) when greedy.
    [[nodiscard]] bool arm_verify_sampling(const Request& req);

    // ── MTP head (mtp_drafter.h) ──
    MtpDrafter& mtp() noexcept { return mtp_; }
    const MtpDrafter& mtp() const noexcept { return mtp_; }

    // ── DSpark block drafter (speculative.dspark_model, spec_dspark.cpp) ──
    // Loads the drafter and arms the executor feature tap; true when none is configured. offloaded =
    // --gpu-layers is on (refused). Engine::init_dspark_ clamps the batch to one sequence after it.
    [[nodiscard]] bool load_dspark(bool offloaded);
    [[nodiscard]] bool dspark_on() const noexcept { return dspark_ != nullptr; }
    void dspark_prefill_feed(const Request& req, int offset, int n);
    std::vector<int32_t> dspark_draft(const Request& req);
    void dspark_post_verify(int rows, int pos0);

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
    int dspark_req_ = -1;  // request whose context the drafter holds
};

}  // namespace imp
