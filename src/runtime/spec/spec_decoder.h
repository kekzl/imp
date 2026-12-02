#pragma once

// Speculative decoding (B-172 step 4): draft sources, verify gates and counters. Held by value in
// Engine; reaches shared engine state only through EngineServices, never a back-pointer.
// 4a: n-gram/suffix, token recycling, sampled + constrained verify, stats. MTP, head graph, DSpark
// (4b) and the verify driver, capture, buffers (4c) still live on Engine and join here.

#include "runtime/engine_metrics_snapshot.h"
#include "runtime/engine_services.h"
#include "runtime/suffix_draft.h"
#include "memory/vram_owned.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <unordered_map>

namespace imp {

struct Request;
class TokenRecycleTable;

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

    // ── Counters (#1321) ──
    // Engine thread and tests only; /metrics reads them through Engine::metrics_snapshot().
    [[nodiscard]] const SpecStats& stats() const noexcept { return stats_; }
    void count_miss() noexcept { stats_.miss_steps++; }
    // One verify step's tally, aggregate plus per draft source.
    void record(bool from_mtp, long long drafted, long long accepted, long long emitted, double wall_ms,
                bool sampled = false) noexcept;
    void log_stats() const;

private:
    EngineServices svc_;

    bool model_capable_ = false;

    std::unordered_map<int, SuffixDraftIndex> suffix_idx_;

    std::unique_ptr<TokenRecycleTable> recycle_;
    // (speculative.recycle_loop removed: measured a loss on every prompt
    // class tried, see CHANGELOG. The eager token-recycling drafter above stays.)

    VramOwned<char> probe_row_;  // [vocab] float, constraint_allows

    SpecStats stats_{};  // session telemetry (logged when a request finishes)
};

}  // namespace imp
