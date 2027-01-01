// SpecDecoder (B-172 step 4a): the model-level gate, the n-gram/suffix source's per-request state and
// the token-recycling table, moved out of engine_spec_ngram.cpp and engine_spec_recycle.cpp.

#include "runtime/spec/spec_decoder.h"

#include "core/logging.h"
#include "memory/kv_cache_manager.h"
#include "memory/ssm_state.h"
#include "model/model.h"
#include "runtime/config.h"
#include "runtime/dspark_drafter.h"  // ~SpecDecoder destroys dspark_
#include "runtime/request.h"
#include "runtime/token_recycle_draft.h"
#include "core/config/speculative.h"  // kRecycleSlots, kSpecBurst, kSpecMissBurst

#include <algorithm>
#include <memory>

namespace imp {

SpecDecoder::SpecDecoder(EngineServices svc) : svc_(svc) {}
SpecDecoder::~SpecDecoder() = default;

// Model-level gates, split out of SpecVerifyDriver::gates_ok so ngram_enabled
// can ask the same question without the per-request checks. Nothing here
// depends on a request, so a false answer means "this model never speculates,
// whatever the flag says".
void SpecDecoder::resolve_model_capable(bool recurrent, bool experts_on_host, bool chunked_prefill) {
    const auto& scfg = *svc_.rc.speculative;
    const Model& model = *svc_.model;
    model_capable_ = [&] {
        // LFM2 short conv (run_shortconv) and KDA (run_kda) write no verify snapshot: a rejected draft
        // would keep its window / state.
        if (recurrent && (!scfg.hybrid || model.config().ssm_short_conv || model.config().gdn_kda))
            return false;
        // GGUF-MoE verify re-dequants every activated expert per step, so these
        // stay on the async conditional-graph loop, as does everything when
        // speculative.moe=false.
        if (model.profile().is_moe && !(scfg.moe && model.profile().moe_experts_nvfp4))
            return false;
        // Host-resident experts: verify rows 2..8 take the per-row decode path (run_moe_ffn, device cache
        // or host LRU); the staged path it replaces took 1.9 s per 6 tokens (2026-09-20). Only the MTP
        // source and the block drafter (speculative.dspark_model) draft there. NVFP4-only: GGUF-MoE is
        // refused above.
        if (experts_on_host && scfg.mtp_k <= 0 && scfg.dspark_model.empty())
            return false;
        return chunked_prefill;
    }();
}

SpecDrafterState SpecDecoder::drafter_state(const Request& req) const {
    SpecDrafterState s;
    s.model_capable = model_capable_;
    // "speculative": false means no speculation at all, not just "no
    // n-gram speculation" - it must also stop MTP and recycling (#1639).
    const bool forced_off = req.spec_override == 0;
    s.ngram_on = req.spec_override >= 0 ? req.spec_override == 1 : svc_.rc.speculative->ngram;
    // The head is a per-request contract, not a process-wide switch: a
    // request may lower its depth or turn it off, and asking for it on a
    // process that armed nothing is a DECLINE with a reason rather than a
    // silent plain decode (spec_request.h). The rule is shared with the
    // server so the two cannot disagree about what a request asked for.
    s.mtp_on = mtp_.request_k(req) > 0;
    s.recycling_on = !forced_off && svc_.rc.speculative->token_recycling;
    s.dspark_on = !forced_off && dspark_ != nullptr;
    return s;
}

SuffixDraftIndex& SpecDecoder::suffix_index(const Request& req) {
    auto it = suffix_idx_.find(req.id);
    if (it == suffix_idx_.end()) {
        const auto& scfg = *svc_.rc.speculative;
        it = suffix_idx_.emplace(req.id, SuffixDraftIndex(std::max(1, scfg.min_match), scfg.max_match)).first;
        it->second.append(req.input_tokens);
        it->second.append(req.prediction_tokens);
    }
    return it->second;
}

// Burst-hybrid re-arm: a given-up request whose async-loop burst
// (kSpecBurst tokens) has completed gets a short probe window: two
// draft attempts and a fresh acceptance sample. Think models produce their
// draft-rich region only after the reasoning prose; a sticky give-up would
// lock them out exactly there.
void SpecDecoder::maybe_rearm(Request& req) const {
    const auto& scfg = *svc_.rc.speculative;
    if (!req.spec_ngram_given_up || req.spec_acceptance_doomed || scfg.give_up_after <= 0)
        return;
    if (static_cast<int>(req.output_tokens.size()) - req.spec_last_giveup_pos < req.spec_rearm_after)
        return;
    const int burst = static_cast<int>(req.output_tokens.size()) - req.spec_last_giveup_pos;
    if (req.spec_giveup_ms > 0.0 && burst > 0) {
        plain_ms_per_tok_ = (spec_clock_ms() - req.spec_giveup_ms) / burst;
        plain_ctx_ = req.context_len();
        IMP_LOG_DEBUG("[spec-econ] plain burst: %d tokens, %.2f ms per token", burst, plain_ms_per_tok_);
    }
    req.spec_win_verifies = 0;
    req.spec_win_established = false;
    req.spec_win_verify_ms = 0.0;
    req.spec_win_emitted = 0;
    req.spec_ngram_given_up = false;
    req.spec_consecutive_misses = std::max(0, scfg.give_up_after - 2);
    req.spec_verifies = 0;
    req.spec_drafted = 0;
    req.spec_accepted = 0;
}

// A plain step slows with the context (Qwen4-35B-A3B: 291.5 tok/s at 41 prompt tokens, 289.1 at 4602).
double SpecDecoder::plain_ms_near_(int ctx) const {
    return ctx - plain_ctx_ <= 4096 && plain_ctx_ - ctx <= 4096 ? plain_ms_per_tok_ : 0.0;
}

void SpecDecoder::mark_miss_burst(Request& req) {
    req.spec_miss_burst_ms = spec_clock_ms();
    req.spec_miss_burst_pos = static_cast<int>(req.output_tokens.size());
}

void SpecDecoder::price_miss_burst(Request& req) const {
    constexpr int kMinTokens = 8;  // fewer = the burst did not launch or stopped early
    const int burst = static_cast<int>(req.output_tokens.size()) - req.spec_miss_burst_pos;
    if (dspark_ == nullptr && req.spec_miss_burst_ms > 0.0 && burst >= kMinTokens) {
        plain_ms_per_tok_ = (spec_clock_ms() - req.spec_miss_burst_ms) / burst;
        plain_ctx_ = req.context_len();
    }
    req.spec_miss_burst_ms = 0.0;
}

bool SpecDecoder::ngram_time_poor(Request& req, double wall_ms, int emitted) const {
    ++req.spec_win_verifies;
    req.spec_win_verify_ms += wall_ms;
    req.spec_win_emitted += emitted;
    if (req.spec_win_verifies < (req.spec_win_established ? 32 : 8))
        return false;
    const bool stop = spec_ngram_time_stop({.verifies = req.spec_win_verifies,
                                            .win_ms = req.spec_win_verify_ms,
                                            .win_tokens = req.spec_win_emitted,
                                            .plain_ms_per_tok = plain_ms_near_(req.context_len())});
    if (stop)
        req.spec_rearm_after = cfg::kSpecBurst;
    req.spec_win_established = true;
    req.spec_win_verifies = 0;
    req.spec_win_verify_ms = 0.0;
    req.spec_win_emitted = 0;
    return stop;
}

// Acceptance economics: structured-but-mutating content (number tables,
// counters) produces plenty of suffix matches whose continuations are
// always wrong; pure miss counting never triggers there while every
// step pays a full verify chunk for 1 emitted token. After a fair
// sample, an acceptance rate below 15% can't amortize the verify cost;
// hand the request back to the async loop. ngram_timed: wall time judges instead (4 of 31 drafts can pay),
// the 15 % send a request without a plain speed into the burst that measures it, and make a time stop final.
void SpecDecoder::judge_giveup(Request& req, bool time_poor, bool ngram_timed) const {
    const auto& scfg = *svc_.rc.speculative;
    SpecEconVerdict econ = spec_economics({req.spec_verifies, req.spec_drafted, req.spec_accepted,
                                           req.spec_emitted, dspark_on(), cfg::kDsparkMinEmit});
    if (ngram_timed)
        econ = {.stop = econ.stop && (time_poor || plain_ms_near_(req.context_len()) <= 0.0),
                .final = time_poor};
    const bool acceptance_poor = econ.stop || time_poor;
    // Layer offload: a verify costs one streamed pass like a decode step (190.5 vs 188.6 ms), nothing to
    // amortize.
    if (!req.spec_ngram_given_up && scfg.give_up_after > 0 && svc_.offload_mgr == nullptr &&
        (acceptance_poor || req.spec_consecutive_misses >= scfg.give_up_after)) {
        req.spec_ngram_given_up = true;
        req.spec_last_giveup_pos = static_cast<int>(req.output_tokens.size());
        req.spec_giveup_ms = spec_clock_ms();
        if (!time_poor)
            req.spec_rearm_after = ngram_timed && econ.stop ? cfg::kSpecPriceBurst : cfg::kSpecBurst;
        if (econ.stop && econ.final)
            req.spec_acceptance_doomed = true;  // n-gram economics verdict is final
        IMP_LOG_INFO(
            "spec-ngram: req %d gave up (%s: verifies=%d accepted=%lld/%lld misses=%d) — "
            "re-enabling async graph loop",
            req.id,
            time_poor         ? "slower than plain decode"
            : acceptance_poor ? "acceptance-poor"
                              : "draft-poor",
            req.spec_verifies, req.spec_accepted, req.spec_drafted, req.spec_consecutive_misses);
    }
}

// Adaptive miss burst: consecutive draft misses double the burst length
// (boundary overhead amortizes on draft-poor stretches), a hit resets it.
// Capped at kSpecBurst so re-probing never stops entirely.
int SpecDecoder::effective_miss_burst(const Request& req) const {
    const auto idx = suffix_idx_.find(req.id);
    if (idx != suffix_idx_.end() && idx->second.in_gap())
        return cfg::kSpecGapBurst;
    int burst = cfg::kSpecMissBurst;
    // Cap growth at 4x: longer bursts overshoot draft-rich regions right
    // after a transition (think prose -> code), losing more speculation
    // upside than the saved boundary overhead is worth.
    const int doublings = std::min(2, req.spec_consecutive_misses / 8);
    burst <<= doublings;
    const int cap = cfg::kSpecBurst;
    return std::min(burst, cap);
}

TokenRecycleTable& SpecDecoder::recycle_table() {
    if (!recycle_) {
        recycle_ = std::make_unique<TokenRecycleTable>(svc_.model->config_.vocab_size, cfg::kRecycleSlots);
    }
    return *recycle_;
}

// Ingest this request's not-yet-seen tokens into the engine-scoped
// adjacency table: prompt bigrams once (spec_recycle_fed == 0), then the
// new output tokens (every emit path, verify accepts, loop bursts,
// plain steps, lands in output_tokens, so one cursor covers them all).
void SpecDecoder::recycle_feed(Request& req) {
    TokenRecycleTable& tr = recycle_table();
    const auto& out = req.output_tokens;
    if (req.spec_recycle_fed == 0) {
        const auto& in = req.input_tokens;
        for (size_t i = 1; i < in.size(); ++i)
            tr.observe_pair(in[i - 1], in[i]);
        if (!in.empty() && !out.empty())
            tr.observe_pair(in.back(), out.front());
    }
    for (int i = std::max(1, req.spec_recycle_fed); i < static_cast<int>(out.size()); ++i)
        tr.observe_pair(out[i - 1], out[i]);
    req.spec_recycle_fed = static_cast<int>(out.size());
}

bool SpecDecoder::verify_abandon(int req_id, bool hybrid, int rec_slot, int p0, bool count_miss,
                                 cudaStream_t stream) {
    if (hybrid) {
        SSMState& ssm = *svc_.ssm_state;
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ssm.seq_base(rec_slot), verifier_.bufs().state_scratch.get(),
                                           ssm.per_seq_bytes(), cudaMemcpyDeviceToDevice, stream));
    }
    svc_.kv_manager->rollback(req_id, p0);
    if (count_miss)
        this->count_miss();
    return false;
}

}  // namespace imp
