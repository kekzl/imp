#pragma once

#include "core/config/speculative.h"  // kSpecBurst, kSpecPriceBurst

// Which speculation sources are live, as a pure function of configuration.
//
// The verify step is shared across n-gram/suffix, MTP and token recycling:
// entering it is a question about ALL drafters, running the matcher is a
// question about one. Conflating the two silently disables MTP when
// speculative.ngram=false.
//
// Kept here as a free function so the truth table is testable without a GPU
// or a live Engine. The engine holds the state; this file holds the rule.

namespace imp {

struct SpecDrafterState {
    bool ngram_on = false;      // speculative.ngram, after the per-request override
    bool mtp_on = false;        // speculative.mtp_k > 0
    bool recycling_on = false;  // speculative.token_recycling
    bool dspark_on = false;     // speculative.dspark_model loaded
    // Model-level facts that no flag can overrule (recurrent state without
    // speculative.hybrid, GGUF-MoE, no chunked prefill). False here means this
    // model never speculates, whatever is switched on.
    bool model_capable = false;
};

// Is any drafter able to feed the verify step for this request?
constexpr bool spec_any_drafter(const SpecDrafterState& s) {
    return s.model_capable && (s.ngram_on || s.mtp_on || s.recycling_on || s.dspark_on);
}

// Is the history matcher itself live? Narrower than spec_any_drafter on
// purpose: with n-gram off but MTP on, the step runs and the matcher does not.
constexpr bool spec_ngram_source(const SpecDrafterState& s) {
    return s.model_capable && s.ngram_on;
}

// Does the MTP head bind this request at prefill? Only a request that can verify: a bound one runs
// the eager MTP path every step and skips the constrained pipeline (Qwen3.8-27B-NVFP4: sampled
// 70.8 vs 93.5 tok/s, json_schema 69.0 vs 92.6).
struct MtpBindState {
    bool mtp_armed = false;         // MtpDrafter::enabled() and a workspace
    bool constrained = false;       // constrained, verify refuses it (sampled or constrained=off)
    bool sampling_refused = false;  // SpecDecoder::sampling_refusal said no
};

constexpr bool mtp_binds_request(const MtpBindState& s) {
    return s.mtp_armed && !s.constrained && !s.sampling_refused;
}

// May a sampled request verify on this target? A MoE verify draws from the decode distribution only
// where its experts run the decode row GEMV: host-resident experts under the block drafter
// (Qwen4-35B-A3B coin P(H) t=+1.06 / -0.13). The A4 grouped GEMM shifts it (Qwen3-30B-A3B t=+3.96).
// Or where the MTP rows are the step bit for bit (Qwen4-35B-A3B, 5100 of 5100 rows, #3674).
struct SampledMoeVerify {
    bool is_moe = false;
    bool block_drafter = false;      // speculative.dspark_model set
    bool experts_host_rows = false;  // MoeRunner::moe_host_rows_capture_max() > 0
    bool mtp_rows_equal_step = false;  // mtp_rows_equal_step(head), no n-gram drafts (17-row chunks unproven)
};

constexpr bool sampled_moe_verify_ok(const SampledMoeVerify& s) {
    return !s.is_moe || (s.experts_host_rows && (s.block_drafter || s.mtp_rows_equal_step));
}

// Round-robin batched speculation (#1003 stage 1): at
// batch > 1 one request per step runs its verify while the rest decode
// batched. Entering it is the same question as any verify step: is there a
// draft source, not just `speculative.ngram` by name - the MTP recipe
// (docs/MODELS.md) turns that key off, which silently loses batched
// speculation on an MTP-drafting server.
struct SpecBatchRrState {
    bool recurrent = false;    // ssm_state_ != nullptr (the verify shape differs)
    int batch_rows = 0;        // rows in this step's decode batch
    bool any_drafter = false;  // spec_any_drafter() over the server-wide config
};

constexpr bool spec_batch_rr_active(const SpecBatchRrState& s) {
    return !s.recurrent && s.batch_rows > 1 && s.any_drafter;
}

// Hybrid partial-accept replay: device KV length to stage. Capture-mode FA2 derives
// q_offset = kv_len - rows, so the graph (rows = chunk_pad) needs p0 + chunk_pad and the
// eager replay (rows = matched + 1) needs p0 + 1 + matched; both give q_offset = p0.
constexpr int spec_replay_kv_len(bool graph_replay, int p0, int chunk_pad, int matched) {
    return graph_replay ? p0 + chunk_pad : p0 + 1 + matched;
}

// A hybrid verify chunk leaves the live recurrent slab at the last real row of the chunk.
// A request finishing at emit row j is only at that row when j == K; otherwise the slab is ahead.
constexpr bool spec_hybrid_slab_at_row(int j, int K) { return j == K; }
// The verify forward kept the state after chunk row `row`: slab 0 always, further ones `stride` bytes apart.
constexpr bool spec_row_slab_kept(int row, int kept, int64_t stride) {
    return row < kept && (row == 0 || stride != 0);
}

// Budgeted think interior: device loop bursts count the budget there, so a verify runs only for a drafter
// that needs it (an MTP binding reads every step, #847; a block drafter drafts reasoning too:
// Muse-Glimmer-1.5-30B 8 chats, half of each answer) and never once the budget is spent (the eager step
// forces the closer).
constexpr bool spec_think_refused(bool budgeted_think, bool mtp_bound, bool block_drafter, int think_left) {
    return budgeted_think && ((!mtp_bound && !block_drafter) || think_left == 0);
}

// Speculation economics after a request's verify step: stop drafting? `final` = for the rest of the
// request. N-gram drafts are free, so below 15 % of drafted tokens accepted a verify cannot amortize (final).
// A block drafter pays per verify: emitted / verify below min_emit stops it until the next burst re-arm.
// Qwen3-8B-NVFP4 prose: 2.34 tok/verify at 19 % accepted, 348 vs 282 tok/s nospec; the 15 % rule stopped it.
struct SpecEconState {
    int verifies = 0;
    long long drafted = 0, accepted = 0, emitted = 0;
    bool block_drafter = false;  // speculative.dspark_model loaded
    float min_emit = 0.0f;       // kDsparkMinEmit, 0 = the n-gram rule
};
struct SpecEconVerdict {
    bool stop = false;
    bool final = false;
};

constexpr SpecEconVerdict spec_economics(const SpecEconState& s) {
    constexpr int kSample = 8;  // verifies before judging
    if (s.verifies < kSample)
        return {};
    if (s.block_drafter && s.min_emit > 0.0f)
        return {.stop = static_cast<float>(s.emitted) < static_cast<float>(s.verifies) * s.min_emit,
                .final = false};
    return {.stop = s.accepted * 100 < s.drafted * 15, .final = true};
}

// Block drafter priced on wall time: a window of >= 8 verifies stops when its ms per emitted token exceed
// plain decode's (plain_ms_per_tok, measured over a give-up burst). Plain unknown (0): a window under the 2.7
// tokens per verify break-even stops once to measure it (Qwen4-35B-A3B + DFlash2: prose 2.5, an arithmetic
// answer opens at 3.0 and runs 597.0 tok/s; stopped there it ran 433.2).
struct SpecTimeEcon {
    int verifies = 0;
    double win_ms = 0.0;
    long long win_tokens = 0;
    double plain_ms_per_tok = 0.0;
};
constexpr bool spec_time_stop(const SpecTimeEcon& s) {
    constexpr int kSample = 8;
    if (s.verifies < kSample)
        return false;
    if (s.plain_ms_per_tok <= 0.0)
        return s.win_tokens * 10 < static_cast<long long>(s.verifies) * 27;
    return s.win_ms > s.plain_ms_per_tok * static_cast<double>(s.win_tokens);
}

// N-gram drafts on wall time: the same window over the verify steps alone, judged only against a measured
// plain speed (a miss burst or a give-up burst). Muse-Glimmer-1.5-30B above 80k: 157.6 ms per verify, 9.01
// tokens.
constexpr bool spec_ngram_time_stop(const SpecTimeEcon& s) {
    return s.plain_ms_per_tok > 0.0 && spec_time_stop(s);
}

// Plain tokens after a give-up. A window judged by the 2.7 rule only stops to learn the plain speed, so it
// pauses briefly: Muse-Glimmer-1.5-30B stopped at 8.0 ms per token against 10.1 plain.
constexpr int spec_giveup_burst(bool time_poor, bool plain_known) {
    return time_poor && !plain_known ? cfg::kSpecPriceBurst : cfg::kSpecBurst;
}

// MTP economics guard over a binding's MTP verifies, lone and batched (spec/spec_driver_ngram.cpp).
// cfg_min = speculative.mtp_econ_min_emit: < 0 = 1 + 0.40 * k_ran (k_ran = rows / verify), 0 = off.
// f = 0.40 is the measured break-even acceptance at k = 1 / 2 / 3 (dispatch_policy.h).
constexpr float mtp_econ_min_emit(int verifies, long long rows, float cfg_min) {
    constexpr float kAccept = 0.40f;
    if (cfg_min >= 0.0f || verifies <= 0)
        return cfg_min;
    return 1.0f + (kAccept * (static_cast<float>(rows) / static_cast<float>(verifies)));
}

// Lone MTP chain depth after a verify that ran k drafts: a full accept adds one (up to the request's
// ceiling), a rejection sheds one but not below min(2, ceiling). Qwen4-35B-A3B-NVFP4 mtp_k=3: floor 1
// 365.9 tok/s (2.16 drafts per verify), floor 2 404.8.
constexpr int mtp_next_chain_k(int k_ran, bool full_accept, int ceiling) {
    const int floor = ceiling < 2 ? ceiling : 2;
    const int next = full_accept ? k_ran + 1 : k_ran - 1;
    return next > ceiling ? ceiling : (next < floor ? floor : next);
}

// Unbind MTP for the request: after 8 verifies, emitted below the break-even. The k-aware default also wants
// the shortfall past 1.5 * sqrt(verifies) (emitted per verify spreads by 0.8): 13 tokens in 8 verifies
// stopped a Qwen4-35B-A3B chat that runs 1.83 per verify, 301 -> 317 tok/s without that stop.
constexpr bool mtp_econ_uneconomic(int verifies, long long emitted, long long rows, float cfg_min) {
    constexpr int kSample = 8;
    constexpr float kNoise = 1.5f;
    const float min_emit = mtp_econ_min_emit(verifies, rows, cfg_min);
    const auto n = static_cast<float>(verifies);
    const float short_by = (n * min_emit) - static_cast<float>(emitted);
    return min_emit > 0.0f && verifies >= kSample && short_by > 0.0f &&
           (cfg_min >= 0.0f || short_by * short_by > kNoise * kNoise * n);
}

}  // namespace imp
