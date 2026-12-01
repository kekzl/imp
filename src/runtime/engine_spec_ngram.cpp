// =============================================================================
// engine_spec_ngram.cpp - n-gram (prompt-lookup) speculative decoding
// =============================================================================
//
// Drafts come from suffix matches against the request's own prompt+output
// tokens, no draft model, no MTP head. Two matchers: the suffix index
// (SuffixDraftIndex, speculative.suffix, default) with frequency-voted
// continuations and adaptive draft length, or the legacy single-most-recent
// backward scan (ngram_draft). Verify replays [t0, d1..dK] as a
// teacher-forced continuation chunk through the standard chunked-prefill
// forward (KV written in place), applies the tier-aware LM head to every
// chunk position (executor greedy_argmax_all), and accepts the longest prefix
// where the greedy (sampled request: drawn) token equals the draft. Rejected draft KV
// entries are dropped via KVCacheManager::rollback: safe because draft
// blocks were appended this step and are never content-hashed (prefix
// hashing only covers prompt prefill blocks).
//
// Phase 1 scope (gated in spec_verify_gates_ok_): batch-1, greedy or sampled (engine_spec_sampled.cpp),
// no penalties/logit_bias/DRY/mirostat, no logprobs, no json/schema
// constraints, no think budget, chunked-prefill-capable archs only. The
// verify loop runs eager; the async conditional graph loop stays off while
// speculation is enabled (the host must see every token to draft the next
// step).
//
// Hybrid (SSM/GDN) models (speculative.hybrid): the chunk forward advances
// recurrent state through rejected draft positions, so the committed
// per-sequence state slab is copied to scratch before the chunk. Full
// acceptance keeps the advanced state as-is; partial acceptance restores
// the slab and re-forwards the accepted prefix. Draft sources: the
// suffix/ngram matcher first; when it has no match and an MTP head is
// enabled (--mtp-spec-decode / speculative.mtp_k), the pending MTP chain
// fills the chunk (engine_spec_mtp.cpp).
// =============================================================================

#include "compute/json_constrain.h"
#include "core/config/diagnostics.h"
#include "core/config/speculative.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "memory/kv_cache_manager.h"
#include "model/ngram_table.h"
#include "runtime/engine.h"
#include "runtime/token_recycle_draft.h"
#include "runtime/constraint_manager.h"
#include "runtime/offload_spec_defaults.h"
#include "runtime/spec_trace.h"
#include "runtime/ngram_draft.h"
#include "runtime/request.h"
#include "runtime/spec_accept.h"
#include "runtime/spec_gates.h"
#include "runtime/suffix_draft.h"
#include "runtime/think_stop_logic.h"
#include "compute/mtp_forward.h"
#include "compute/rowwise_topm.h"

#include <cuda_runtime.h>

#include <span>
#include <utility>
#include <algorithm>
#include <chrono>
#include <vector>

namespace imp {

namespace {
// Host work the verify forward must not contain (PLE rows, device expert cache take-over), as in the
// decode step: keeps the per-forward D2H + sync out, so the chunk captures. True = PLE rows staged.
bool verify_prep(GraphExecutor& ex, const Model& model, const Request& req, const int32_t* tokens, int rows,
                 int p0, cudaStream_t stream) {
    const int ple_ctx = ex.ple_context_len();
    std::vector<int32_t>& ctx = ex.ngram_step_scratch();
    ctx.assign(static_cast<size_t>(std::max(ple_ctx, 0)), 0);
    const bool ctx_ok = ple_ctx > 0 && ple_ctx <= 8 &&
                        ngram_context_at(req.input_tokens.data(), static_cast<int>(req.input_tokens.size()),
                                         req.output_tokens.data(), static_cast<int>(req.output_tokens.size()),
                                         p0, ple_ctx, model.config().ple_eos_token_id, ctx.data());
    return ex.prepare_decode_step_host(tokens, rows, 1, ctx_ok ? ctx.data() : nullptr, stream);
}

// Stop at emit row j of a hybrid verify: the slab holds the chunk's committed row, not j
// (spec_hybrid_slab_at_row), so the finish-time transcript snapshot must be skipped.
void mark_slab_ahead(Request& req, bool hybrid, int j, int K) {
    if (hybrid && !spec_hybrid_slab_at_row(j, K))
        req.recurrent_slab_ahead = true;
}

// A finished request's sequence is freed: touch() would re-add a dead id to the LRU.
void touch_if_live(KVCacheManager& kv, const Request& req) {
    if (req.status != RequestStatus::FINISHED)
        kv.touch(req.id);
}

// Eager hybrid replay: stage kv_len = p0 + 1 + matched (spec_replay_kv_len) and return it.
int stage_eager_replay_kv_len(int* d_ctx_len, int p0, int chunk_pad, int matched, cudaStream_t stream) {
    const int kv_len = spec_replay_kv_len(/*graph_replay=*/false, p0, chunk_pad, matched);
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d_ctx_len, &kv_len, sizeof(int), cudaMemcpyHostToDevice, stream));
    return kv_len;
}
}  // namespace

// Burst-hybrid re-arm: a given-up request whose async-loop burst
// (kSpecBurst tokens) has completed gets a short probe window: two
// draft attempts and a fresh acceptance sample. Think models produce their
// draft-rich region only after the reasoning prose; a sticky give-up would
// lock them out exactly there.
void Engine::spec_maybe_rearm_(Request& req) const {
    const auto& scfg = *runtime_config_.speculative;
    if (!req.spec_ngram_given_up || req.spec_acceptance_doomed || scfg.give_up_after <= 0)
        return;
    if (static_cast<int>(req.output_tokens.size()) - req.spec_last_giveup_pos < cfg::kSpecBurst)
        return;
    req.spec_ngram_given_up = false;
    req.spec_consecutive_misses = std::max(0, scfg.give_up_after - 2);
    req.spec_verifies = 0;
    req.spec_drafted = 0;
    req.spec_accepted = 0;
}

// Adaptive miss burst: consecutive draft misses double the burst length
// (boundary overhead amortizes on draft-poor stretches), a hit resets it.
// Capped at kSpecBurst so re-probing never stops entirely.
int Engine::spec_effective_miss_burst_(const Request& req) const {
    int burst = cfg::kSpecMissBurst;
    // Cap growth at 4x: longer bursts overshoot draft-rich regions right
    // after a transition (think prose -> code), losing more speculation
    // upside than the saved boundary overhead is worth.
    const int doublings = std::min(2, req.spec_consecutive_misses / 8);
    burst <<= doublings;
    const int cap = cfg::kSpecBurst;
    return std::min(burst, cap);
}

// Whether a bounded async-loop burst may be launched directly from the spec
// hook (mirrors the launch conditions in step_decode_process_outputs).
bool Engine::spec_burst_launch_ok_(const Request& req) const {
    // IMP_SPEC_TRACE: dump every term. The launch decision decides WHICH
    // kernel mix (loop vs pooled/eager) serves the next tokens, so an
    // asymmetric term here shows up as a greedy flip between requests.
    if (runtime_config_.diagnostics->spec_trace) {
        IMP_LOG_INFO(
            "[burst-ok?] req=%d out=%zu pool_avail=%d offload=%d graphs=%d setup=%d parked=%d "
            "think=%d think_end=%d status=%d",
            req.id, req.output_tokens.size(), (int)decode_graph_pool_[0].graph_path_available(),
            (int)(offload_mgr_ != nullptr), (int)rt_.cuda_graphs, (int)async_graph_runner_.is_setup(),
            (int)async_parked_req_id_, (int)req.in_think_block, (int)think_end_id_, (int)req.status);
    }
    if (!decode_graph_pool_[0].graph_path_available() || offload_mgr_ || !rt_.cuda_graphs)
        return false;
    // A runner that is setup but NOT parked is in flight: blocked. Parked
    // for a DIFFERENT request is fine: try_launch_async_graph_loop tears the
    // stale park down and rebuilds (a parked warmup request would otherwise
    // lock every later server request out of the loop entirely).
    if (async_graph_runner_.is_setup() && async_parked_req_id_ < 0)
        return false;
    // Text-fallback think tracking needs host-side per-token matching.
    if (req.in_think_block && think_end_id_ < 0)
        return false;
    if (req.output_tokens.empty() || req.status != RequestStatus::DECODING)
        return false;
    return true;
}

// Which gate refuses this request, or nullptr when none does.
//
// Split out of spec_verify_gates_ok_ so "why is speculation off" (#1538,
// #1539) can be answered by grepping a stable gate-name string instead of
// re-deriving this function from a log line.
const char* Engine::spec_verify_gate_refusal_(const Request& req, bool ignore_think) const {
    if (req.spec_ngram_given_up) return "given_up";
    // Greedy: verify compares argmax tokens; sampled: drawn tokens (engine_spec_sampled.cpp).
    if (const char* why = spec_sampling_refusal_(req))
        return why;
    // rep/freq/presence penalties are replicated in the verify
    // (greedy_argmax_all) for the unbounded window; a bounded repeat_last_n
    // window slides per chunk row and is not replicated: stay eager there.
    const LaneNeeds needs = req.lane_needs_now();
    if ((needs & lane_refuses::kNgramWindow) != 0)
        return "bounded_repeat_window";
    // Logit-shaping the verify chunk does not replicate disqualifies.
    if ((needs & lane_refuses::kNgramShaping) != 0)
        return "logit_shaping";
    if ((needs & lane_refuses::kNgramHostLogits) != 0 || spec_constrained_refused_(req))
        return "constrained_decode";  // greedy constrained rows are mask-checked
                                      // (engine_spec_constrained.cpp)
    // Think budget forces tokens INSIDE the think block (loop/host-side);
    // verify runs only outside it, since think interior loop bursts handle
    // the budget device-side. Exception: an MTP-bound request runs the
    // interior eager already (a loop burst would desync the MTP cache for
    // the rest of the generation, #847), so verifies between forcing points
    // are legal there; the accept loop ends a chunk at the budget (spec_accept_rows think_left).
    if (!ignore_think && req.think_budget > 0.0f && req.in_think_block) {
        if (!(mtp_spec_decode_enabled() && mtp_bound(mtp_active_, mtp_pool_, req.id)))
            return "think_budget_in_block";
        // Forcing due: the eager step must run NOW to force </think>; a
        // verify would emit past the exhausted budget instead.
        if (think_tokens_left_(req) == 0)
            return "think_budget_in_block";
    }
    if (req.status != RequestStatus::DECODING || req.output_tokens.empty()) return "not_decoding";
    // Recurrent state (SSM/GDN) advances on every forwarded token. The
    // hybrid verify path (speculative.hybrid) rides SSMState's contiguous
    // per-sequence slab for snapshot/restore.
    if (ssm_state_ && !runtime_config_.speculative->hybrid)
        return "recurrent_without_hybrid";
    // MoE speculation engages only for native-NVFP4 experts: the batched
    // verify forward reads the NVFP4 expert cache directly. GGUF-MoE verify
    // re-dequants every activated expert per step, which is net-negative, so
    // those stay on the async conditional-graph loop (as does everything
    // when speculative.moe=false).
    if (!spec_ngram_model_capable_())
        return "model_not_capable";
    return nullptr;
}

bool Engine::spec_verify_gates_ok_(const Request& req, bool ignore_think) const {
    return !think_closer_pending_(req) && spec_verify_gate_refusal_(req, ignore_think) == nullptr;
}

// Model-level gates, split out of spec_verify_gates_ok_ so spec_ngram_enabled_
// can ask the same question without the per-request checks. Nothing here
// depends on a request, so a false answer means "this model never speculates,
// whatever the flag says".
bool Engine::spec_ngram_model_capable_uncached_() const {
    // LFM2 short conv (run_shortconv) and KDA (run_kda) write no verify snapshot: a rejected draft
    // would keep its window / state.
    if (ssm_state_ &&
        (!runtime_config_.speculative->hybrid || model_->config().ssm_short_conv || model_->config().gdn_kda))
        return false;
    // GGUF-MoE verify re-dequants every activated expert per step, so these
    // stay on the async conditional-graph loop, as does everything when
    // speculative.moe=false.
    if (model_->profile().is_moe &&
        !(runtime_config_.speculative->moe && model_->profile().moe_experts_nvfp4))
        return false;
    // Host-resident experts: verify rows 2..8 take the per-row decode path (run_moe_ffn, device cache
    // or host LRU); the staged path it replaces took 1.9 s per 6 tokens (2026-09-20). Only the MTP
    // source drafts there (step_spec_verify_). NVFP4-only: GGUF-MoE is refused above.
    if (experts_on_host_ && runtime_config_.speculative->mtp_k <= 0)
        return false;
    if (!supports_chunked_prefill_())
        return false;
    return true;
}

SuffixDraftIndex& Engine::spec_suffix_index_(const Request& req) {
    auto it = spec_suffix_idx_.find(req.id);
    if (it == spec_suffix_idx_.end()) {
        const auto& scfg = *runtime_config_.speculative;
        it = spec_suffix_idx_
                 .emplace(req.id, SuffixDraftIndex(std::max(1, scfg.min_match), scfg.max_match))
                 .first;
        it->second.append(req.input_tokens);
        it->second.append(req.prediction_tokens);
    }
    return it->second;
}

bool Engine::spec_verify_abandon_(int req_id, bool hybrid, int rec_slot, int p0, bool count_miss,
                                  cudaStream_t stream) {
    if (hybrid)
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ssm_state_->seq_base(rec_slot), spec_state_scratch_.get(),
                                           ssm_state_->per_seq_bytes(), cudaMemcpyDeviceToDevice, stream));
    kv_manager_->rollback(req_id, p0);
    if (count_miss)
        spec_stats_.miss_steps++;
    return false;
}

namespace {
// step_spec_verify_ phases in call order. File-static in this TU (SETTLED S-32: a second TU pays the
// per-TU compile floor); private Engine calls stay in the caller or arrive as lambdas.

bool cuda_ok(cudaError_t err, const char* op) {
    if (err != cudaSuccess) {
        IMP_LOG_ERROR("spec-ngram: %s failed: %s", op, cudaGetErrorString(err));
        return false;
    }
    return true;
}

// Suffix index: input ++ prediction indexed at first use, output
// tokens appended incrementally (every emit path lands in
// output_tokens, so loop-burst tokens are picked up here too).
NgramDraft suffix_draft(SuffixDraftIndex& idx, const std::unordered_map<int, SuffixDraftIndex>& indexes,
                        const Request& req, int pred_end, int k) {
    const int out_indexed = std::clamp(idx.size() - pred_end, 0, static_cast<int>(req.output_tokens.size()));
    idx.append(std::span(req.output_tokens).subspan(static_cast<size_t>(out_indexed)));
    return with_corpus_fallback(idx, indexes, k, std::max(k, cfg::kSpecSuffixKMax));
}

// Legacy matcher: the single most recent backward match over prompt ++ prediction ++ output.
NgramDraft history_draft(const Request& req, int k, const cfg::Speculative& scfg) {
    std::vector<int32_t> history;
    history.reserve(req.input_tokens.size() + req.prediction_tokens.size() + req.output_tokens.size());
    history.insert(history.end(), req.input_tokens.begin(), req.input_tokens.end());
    history.insert(history.end(), req.prediction_tokens.begin(), req.prediction_tokens.end());
    history.insert(history.end(), req.output_tokens.begin(), req.output_tokens.end());
    return ngram_draft(history, k, std::max(1, scfg.min_match), scfg.max_match);
}

// #964 stage 2: a depth-1 draft stops paying past kSpecShallowDraftCtx; MoE-NVFP4 and hybrids are exempt.
bool shallow_at_long_ctx(int draft_len, const Request& req, bool hybrid, const Model& model,
                         const cfg::Speculative& scfg) {
    return draft_len < 2 && req.context_len() > cfg::kSpecShallowDraftCtx && !hybrid &&
           !(model.profile().is_moe && scfg.moe && model.profile().moe_experts_nvfp4);
}

// Dense, non-MoE, non-MLA, no SWA sizing: the chunk rows can ride the batched-decode attention (#964).
bool decode_attn_route_ok(const Model& model, bool hybrid, bool swa_sizing) {
    return !hybrid && !model.profile().is_moe && !model.config().is_mla() && !swa_sizing;
}

// Token-recycling draft from the last emitted token: route (a) candidate rows when open and wide, else a
// linear chain under the same shallow-depth economics as the matcher's draft.
void recycle_draft(const TokenRecycleTable& tr, const Request& req, const cfg::Speculative& scfg, int k,
                   bool offload, bool mc_route_ok, bool hybrid, const Model& model,
                   std::vector<int32_t>& draft, std::vector<std::vector<int32_t>>& mc, int& mc_depth) {
    const auto [width, depth] = recycle_mc_shape(scfg.recycle_width, cfg::kRecycleDepth, k, offload);
    if (mc_route_ok && width > 1) {
        auto cands = tr.draft_candidates(req.output_tokens.back(), width, depth);
        if (cands.size() > 1) {
            mc = std::move(cands);
            mc_depth = 0;
            for (const auto& c : mc)
                mc_depth = std::max(mc_depth, static_cast<int>(c.size()));
        } else if (!cands.empty()) {
            draft = std::move(cands.front());
        }
    } else {
        draft = tr.draft_linear(req.output_tokens.back(), depth, cfg::kRecycleMinStreak);
        if (shallow_at_long_ctx(static_cast<int>(draft.size()), req, hybrid, model, scfg))
            draft.clear();
    }
}

// A step without a draft: count the miss, give up after give_up_after consecutive ones.
void note_draft_miss(Request& req, const cfg::Speculative& scfg, bool offload, Engine::SpecStats& stats) {
    stats.miss_steps++;
    // Giving up re-arms the graph loop, which layer offload never runs: there a miss is a plain decode
    // step. Qwen3-14B Q6_K --gpu-layers 0, code rewrite: 5.30 -> 6.76 tok/s without the give-up.
    if (++req.spec_consecutive_misses >= scfg.give_up_after && scfg.give_up_after > 0 && !offload &&
        !req.spec_ngram_given_up) {
        req.spec_ngram_given_up = true;
        req.spec_last_giveup_pos = static_cast<int>(req.output_tokens.size());
        IMP_LOG_INFO(
            "spec-ngram: req %d gave up after %d consecutive draft misses — "
            "re-enabling async graph loop",
            req.id, req.spec_consecutive_misses);
    }
}

// Verify chunk geometry. Linear: [t0, d1..dK], positions p0..p0+K. mc (route a): one (1 + mc_depth)-row
// group per candidate; K doubles as the stats/economics depth (winner-depth proxy in mc mode).
struct VerifyChunk {
    int32_t t0 = 0;
    int p0 = 0;
    int K = 0;
    int kv_bs = 0;
    bool mc_on = false;
    int mc_depth = 0;
    int mc_rows_per_cand = 0;  // 1 + mc_depth in mc mode, else 0
    int chunk_len = 0;         // real rows
    bool capture_on = false;
    int chunk_pad = 0;     // forwarded rows: the capture bucket when captured
    int ctx_len = 0;       // context including the full (padded) chunk
    int mc_bp = 0;         // first block index the mc rows write
    int mc_n_priv = 0;     // private blocks per candidate
    int mc_priv_base = 0;  // first private block in the table (= blocks needed by the chunk)
    int blocks_target = 0;
};

VerifyChunk chunk_rows(int32_t t0, int p0, int kv_bs, bool mc_on, int mc_depth, int draft_len) {
    VerifyChunk ch;
    ch.t0 = t0;
    ch.p0 = p0;
    ch.kv_bs = kv_bs;
    ch.mc_on = mc_on;
    ch.mc_depth = mc_depth;
    ch.mc_rows_per_cand = mc_on ? (1 + mc_depth) : 0;
    ch.K = mc_on ? mc_depth : draft_len;
    return ch;
}

// attn_scores_ capacity clamp (same rule as chunked prefill):
// n_tokens × ctx_len must fit s_cap². False = decline the step.
bool clamp_to_attn_scores(int s_cap, VerifyChunk& ch, size_t n_cand) {
    if (s_cap <= 0)
        return true;
    const int64_t cap2 = static_cast<int64_t>(s_cap) * s_cap;
    const int64_t ctx_end = static_cast<int64_t>(ch.p0) + 1 + ch.K;
    if (ch.mc_on) {
        // The grouped chunk doesn't shrink gracefully: decline the
        // step instead (only reachable at extreme context).
        const int64_t rows = static_cast<int64_t>(n_cand) * ch.mc_rows_per_cand;
        return !(rows * ctx_end > cap2);
    }
    while (ch.K > 0 && static_cast<int64_t>(ch.K + 1) * ctx_end > cap2)
        --ch.K;
    return ch.K > 0;
}

int real_chunk_rows(const VerifyChunk& ch, size_t n_cand) {
    return ch.mc_on ? static_cast<int>(n_cand) * ch.mc_rows_per_cand : ch.K + 1;
}

// Padded length, context and KV block plan. mc: per-candidate PRIVATE blocks for the block indices the
// candidate rows write (positions p0..p0+mc_depth). They are ordinary appended
// table entries beyond blocks_needed: the per-row tables below alias
// them in place of the canonical entries, and the post-accept rollback
// frees them like any other rejected-draft block.
void plan_chunk_blocks(VerifyChunk& ch, int bucket, size_t n_cand) {
    ch.chunk_pad = ch.capture_on ? bucket : ch.chunk_len;
    ch.ctx_len = ch.p0 + ch.chunk_pad;
    const int blocks_needed = (ch.ctx_len + ch.kv_bs - 1) / ch.kv_bs;
    ch.mc_bp = ch.mc_on ? ch.p0 / ch.kv_bs : 0;
    ch.mc_n_priv = ch.mc_on ? ((ch.p0 + ch.mc_depth) / ch.kv_bs) - ch.mc_bp + 1 : 0;
    ch.mc_priv_base = blocks_needed;
    ch.blocks_target = blocks_needed + (ch.mc_on ? static_cast<int>(n_cand) * ch.mc_n_priv : 0);
}

// KV blocks for all chunk positions (mirror step_decode's append loop).
// On allocation failure, trim back to the pre-step valid length (p0 KV
// entries: t0 has not been forwarded yet) and fall through to the normal
// decode path. False = rolled back, decline the step.
bool grow_chunk_kv(KVCacheManager& kv, int seq, const VerifyChunk& ch, bool swa_sizing) {
    while (static_cast<int>(kv.block_table(seq).size()) < ch.blocks_target) {
        const int new_block = kv.append_block(seq);
        if (new_block < 0) {
            // KV exhausted: roll back the speculative growth and fall
            // through to the normal decode path (evicting a live sequence
            // here would silently corrupt it).
            kv.rollback(seq, ch.p0);
            return false;
        }
    }
    // SWA-aware sizing: keep the trailing window live across the whole
    // chunk's write+read span [p0, ctx_len). Runs after the global append
    // loop above so the SWA table can pad to the grown global length.
    if (swa_sizing) {
        kv.swa_trim(seq, ch.p0);
        if (!kv.swa_prepare(seq, ch.p0, ch.ctx_len)) {
            kv.rollback(seq, ch.p0);
            return false;
        }
    }
    return true;
}

// Staging capacity follows the REAL table size: the async graph loop
// pre-allocates blocks for the whole remaining generation, so the table
// is usually much larger than this chunk needs. Captured graphs bake the
// staging pointers, so size for the largest bucket up front (a later
// realloc would silently invalidate every cached graph). Returns {chunk_cap, table_cap}.
std::pair<int, int> staging_caps(const VerifyChunk& ch, int n_blocks, int bucket_max, int capture_ctx_cap) {
    const int chunk_cap = std::max({ch.chunk_pad, cfg::kSpecDraftK + 1, bucket_max});
    const int table_cap = ch.capture_on
                              ? std::max(n_blocks + 16, ((capture_ctx_cap + ch.kv_bs - 1) / ch.kv_bs) + 16)
                              : n_blocks + 16;
    return {chunk_cap, table_cap};
}

// Stage chunk metadata into the pinned block and upload with ONE H2D
// (#1055): [tokens | positions | row_ctx_lens | ctx_len, past_len,
// chunk_len]. mc: candidate c's rows are [t0, cand_c...] at positions
// p0..p0+len_c; short candidates and the bucket padding fill with t0
// rows whose argmax is never consulted (their KV writes land in dead
// slots: private-block tails past the accepted length, or canonical
// slots past the rollback point). Row ctx lens: real rows attend
// p0+i+1 (per-row causality), pads attend 1 token, consumed only on
// the decode-attn route, harmless otherwise.
void stage_chunk(int32_t* h_stage, int cap, const VerifyChunk& ch, const std::vector<int32_t>& draft,
                 const std::vector<std::vector<int32_t>>& mc) {
    int32_t* h_tokens = h_stage;
    int32_t* h_positions = h_stage + cap;
    int32_t* h_row_lens = h_stage + (2ull * cap);
    // Pad rows sit at positions AFTER every real row in both shapes: the
    // rollback drops them. A pad writing canonical p0 would clobber the
    // hybrid mc partial-accept replay, which re-forwards the chunk after
    // the winner's block copy.
    for (int i = 0; i < ch.chunk_pad; ++i) {
        h_tokens[i] = ch.t0;
        h_positions[i] = ch.p0 + i;
        h_row_lens[i] = 1;
    }
    if (ch.mc_on) {
        for (size_t c = 0; c < mc.size(); ++c) {
            const int r0 = static_cast<int>(c) * ch.mc_rows_per_cand;
            for (int j = 0; j < ch.mc_rows_per_cand; ++j) {
                h_positions[r0 + j] = ch.p0 + j;
                const bool real = j == 0 || j - 1 < static_cast<int>(mc[c].size());
                h_row_lens[r0 + j] = real ? (ch.p0 + j + 1) : 1;
                if (j > 0 && j - 1 < static_cast<int>(mc[c].size()))
                    h_tokens[r0 + j] = mc[c][j - 1];
            }
        }
    } else {
        for (int i = 0; i < ch.K; ++i)
            h_tokens[1 + i] = draft[i];
        for (int i = 0; i < ch.chunk_len; ++i)
            h_row_lens[i] = ch.p0 + i + 1;
    }
    h_stage[3ull * cap] = ch.ctx_len;
    h_stage[(3ull * cap) + 1] = ch.p0;
    h_stage[(3ull * cap) + 2] = ch.chunk_len;
    h_stage[(3ull * cap) + 3] = 1;  // snapshot row (refreshed below on hybrids)
}

// The staged block, the block table and (SWA sizing) the SWA table, in that order. False = an H2D failed.
bool upload_chunk(int32_t* d_stage, const int32_t* h_stage, int cap, int* d_bt, const std::vector<int>& bt,
                  int* d_bt_swa, const std::vector<int>& swa_bt, bool swa_table, cudaStream_t stream) {
    return cuda_ok(cudaMemcpyAsync(d_stage, h_stage, ((3ull * cap) + 4) * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream),
                   "stage H2D") &&
           cuda_ok(cudaMemcpyAsync(d_bt, bt.data(), bt.size() * sizeof(int), cudaMemcpyHostToDevice, stream),
                   "block table H2D") &&
           !(swa_table &&
             !cuda_ok(cudaMemcpyAsync(d_bt_swa, swa_bt.data(), static_cast<int>(swa_bt.size()) * sizeof(int),
                                      cudaMemcpyHostToDevice, stream),
                      "swa block table H2D"));
}

// Device pointers the verify forward reads (staged by upload_chunk).
struct VerifyDevPtrs {
    int32_t* tokens;
    int* positions;
    int* block_table;
    int* block_table_swa;  // nullptr without an SWA table
    int* context_len;
    int* past_len;
    int* chunk_len;
};

void fill_verify_state(InferenceState& state, const VerifyChunk& ch, KVCache* kv, const VerifyDevPtrs& d,
                       bool skip_lm_head, int ctx_tier) {
    state.token_ids = d.tokens;
    state.positions = d.positions;
    state.n_tokens = ch.chunk_pad;
    state.kv_cache = kv;
    state.block_tables = d.block_table;
    state.block_tables_swa = d.block_table_swa;
    state.context_lens = d.context_len;
    state.max_context_len = ch.ctx_len;
    state.n_sequences = 1;
    state.max_blocks_per_seq = 0;
    state.is_prefill = true;
    state.prefill_offset = ch.p0;
    state.spec_verify_chunk = true;
    // greedy_argmax_all projects every chunk row; the fidelity diagnostic compares the forward's own logits.
    state.skip_lm_head = skip_lm_head;
    if (ch.capture_on) {
        // The tier (not the full capacity) sizes the baked gather grids; the
        // executor scratch covers the full capacity, so any tier fits it.
        state.ctx_capacity = ctx_tier;
        state.d_past_len = d.past_len;
        state.d_chunk_len = d.chunk_len;
    }
}

// #964 decode-attention route: present the chunk rows as n same-KV
// "sequences" with per-row context lens (p0+1+i) and row-replicated
// block tables; causality holds by construction, and run_attention
// takes the batched-decode split-K path (quantized-KV direct reads,
// context split across CTAs) instead of the small-M prefill FA2 tile +
// full-context FP16 KV gather.
void bind_decode_attn_route(InferenceState& state, const VerifyChunk& ch, const std::vector<int>& block_table,
                            int32_t* h_row_tables, int row_cap, int* d_row_tables, int* d_row_ctx_lens,
                            int ctx_tier, cudaStream_t stream) {
    // Row ctx lens were staged with the chunk metadata above (pads and
    // short-candidate tails attend 1 token: their output is never read,
    // and a 1-token walk keeps the per-row KV traffic at real-chunk
    // cost). Only the row-replicated tables remain: pinned staging,
    // one H2D of the used region.
    for (int i = 0; i < ch.chunk_pad; ++i)
        std::copy(block_table.begin(), block_table.end(), h_row_tables + (static_cast<size_t>(i) * row_cap));
    // mc: alias each candidate's written block indices [mc_bp ..
    // mc_bp + mc_n_priv) to its private appended blocks: reads of the
    // committed prefix stay canonical, writes are candidate-isolated.
    if (ch.mc_on) {
        for (int i = 0; i < ch.chunk_len; ++i) {
            const int c = i / ch.mc_rows_per_cand;
            int32_t* row = h_row_tables + (static_cast<size_t>(i) * row_cap);
            for (int t = 0; t < ch.mc_n_priv; ++t)
                row[ch.mc_bp + t] = block_table[ch.mc_priv_base + (c * ch.mc_n_priv) + t];
        }
    }
    if (cuda_ok(cudaMemcpyAsync(d_row_tables, h_row_tables,
                                static_cast<size_t>(ch.chunk_pad) * row_cap * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream),
                "row block tables H2D")) {
        state.chunk_decode_attn = true;
        state.n_sequences = ch.chunk_pad;
        state.context_lens = d_row_ctx_lens;
        state.block_tables = d_row_tables;
        state.max_blocks_per_seq = row_cap;
        // Captured graphs bake the split-K grid from max_context_len at
        // capture time: bake the tier ceiling so later replays in the
        // same tier stay covered (per-row device lens bound the real
        // work; #948/#950 pow2-bucket class).
        if (ch.capture_on)
            state.max_context_len = ctx_tier;
    }
    // On H2D failure the state keeps the plain single-sequence chunk
    // fields and the FA2 prefill path serves the forward (correct, slow).
}

// Seed each candidate's private partial block with the committed
// rows of the canonical one (positions [mc_bp*kv_bs, p0); t0 is
// forwarded by the candidate itself). A block-aligned p0 has no
// committed rows in mc_bp; the private block starts fresh.
void seed_mc_private_blocks(KVCache* kv, const std::vector<int>& block_table, const VerifyChunk& ch,
                            size_t n_cand, cudaStream_t stream) {
    if (ch.p0 % ch.kv_bs == 0)
        return;
    int srcs[KVCache::kCopyMaxPairs];
    int dsts[KVCache::kCopyMaxPairs];
    const int n_pairs = std::min(static_cast<int>(n_cand), KVCache::kCopyMaxPairs);
    for (int c = 0; c < n_pairs; ++c) {
        srcs[c] = block_table[ch.mc_bp];
        dsts[c] = block_table[ch.mc_priv_base + (c * ch.mc_n_priv)];
    }
    kv->copy_blocks_device(srcs, dsts, n_pairs, stream);
}

// Snapshot the state as of the chunk's FIRST row: that row is the last
// real token, so it is the state a fully rejected draft needs.
// snap2_off: bytes to a second slab for the state after the SECOND row (one of two drafts accepted);
// grouped (multi-candidate) chunks take the grouped conv/scan launches, which write the first row only.
void arm_first_row_snapshot(InferenceState& state, void* snap, int* d_snap_n, void* prev_slab,
                            const VerifyChunk& ch, int64_t snap2_off, cudaStream_t stream) {
    if (snap != nullptr && d_snap_n != nullptr) {
        const int snap_rows = 1;
        if (cuda_ok(cudaMemcpyAsync(d_snap_n, &snap_rows, sizeof(int), cudaMemcpyHostToDevice, stream),
                    "snapshot row H2D")) {
            state.spec_snap_slab = snap;
            state.d_snap_n = d_snap_n;
            state.spec_prev_slab = prev_slab;  // the pre-chunk copy
            state.spec_snap2_off = ch.mc_on ? 0 : snap2_off;
        }
    }
}

// Forward the chunk; the capture window (begin/end capture) is inside `captured` (spec_captured_forward_).
template <class CapturedFwd>
void forward_verify_chunk(GraphExecutor& ex, InferenceState& state, Tensor& logits_out, bool capture_on,
                          const bool& capture_doomed, CapturedFwd&& captured, cudaStream_t stream) {
    if (capture_on) {
        if (!std::forward<CapturedFwd>(captured)(state, logits_out)) {
            // Warmup use, or capture/launch failed (nothing executed): run
            // eagerly. A doomed capture means the capture-mode path itself
            // threw; strip the capture fields so the eager forward takes the
            // plain host-length chunk path (the padded chunk stays valid).
            if (capture_doomed) {
                state.ctx_capacity = 0;
                state.d_past_len = nullptr;
                // Keep d_chunk_len: the chunk stays padded, and the hybrid
                // recurrent-state updates must still stop at the real length.
            }
            ex.forward_logits(state, logits_out, stream);
        }
    } else {
        ex.forward_logits(state, logits_out, stream);
    }
}

bool penalties_on(const Request& req) {
    return req.repetition_penalty != 1.0f || req.frequency_penalty != 0.0f || req.presence_penalty != 0.0f;
}

int recycle_topm(bool token_recycling) {
    return token_recycling ? std::min({cfg::kRecycleSlots, kRowwiseTopMMax}) : 0;
}

int banned_count(const int32_t* d_ban, bool mask, const StopMask& stop_mask,
                 const std::vector<int32_t>& banned) {
    return !d_ban ? 0 : mask ? stop_mask.n() : static_cast<int>(banned.size());
}

// Verify token for every chunk row, D2H, sync. One D2H covers [argmax | topm] (contiguous block, #1055);
// without the harvest only the argmax prefix is copied. False = nothing emitted.
bool verify_argmax(GraphExecutor& ex, const Request& req, int chunk_len, int32_t* d_argmax,
                   const int32_t* d_hist, int n_hist, const int32_t* d_draft, int32_t* d_topm, int recycle_m,
                   const int32_t* d_ban, int n_ban, int32_t* h_argmax, int chunk_cap, cudaStream_t stream) {
    ex.greedy_argmax_all({.n_rows = chunk_len,
                          .d_out = d_argmax,
                          .stream = stream,
                          .d_hist = d_hist,
                          .n_hist = n_hist,
                          .d_draft = d_draft,
                          .rep_pen = req.repetition_penalty,
                          .freq_pen = req.frequency_penalty,
                          .pres_pen = req.presence_penalty,
                          .d_topm = recycle_m > 0 ? d_topm : nullptr,
                          .topm = recycle_m,
                          .d_banned = d_ban,
                          .n_banned = n_ban});
    ex.set_verify_sampling(nullptr);
    const size_t d2h_ints = recycle_m > 0 ? static_cast<size_t>(chunk_cap) +
                                                (static_cast<size_t>(chunk_len) * recycle_m)
                                          : static_cast<size_t>(chunk_len);
    return cuda_ok(cudaMemcpyAsync(h_argmax, d_argmax, d2h_ints * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                   stream),
                   "argmax D2H") &&
           cuda_ok(cudaStreamSynchronize(stream), "verify sync");
}

// Whole block in runtime/spec_trace.cpp: the speculation loop should
// not carry its own diagnostics, and this one reads full logits.
void trace_verify(const VerifyChunk& ch, const std::vector<int32_t>& draft,
                  const std::vector<std::vector<int32_t>>& mc, const int32_t* h_argmax, GraphExecutor* ex,
                  float* d_logits, std::vector<float>& h_logits, int vocab, cudaStream_t stream) {
    spec_trace_emit_verify(ch.p0, ch.t0, ch.mc_on ? &mc[0] : &draft,
                           ch.mc_on ? static_cast<int>(mc.size()) : 0, h_argmax, ch.chunk_len, ex, d_logits,
                           h_logits, vocab, stream);
}

// mc: the candidate with the longest matching prefix (ties -> higher adjacency rank).
int pick_mc_winner(const int32_t* h_argmax, const std::vector<std::vector<int32_t>>& mc, int rows_per_cand) {
    int best_c = 0, best_m = -1;
    for (size_t c = 0; c < mc.size(); ++c) {
        const int r0 = static_cast<int>(c) * rows_per_cand;
        int m = 0;
        while (m < static_cast<int>(mc[c].size()) && h_argmax[r0 + m] == mc[c][m])
            ++m;
        if (m > best_m) {
            best_m = m;
            best_c = static_cast<int>(c);
        }
    }
    return best_c;
}

// Rows the emit loop verifies: {row offset of the winning group, tokens it verifies against}.
std::pair<int, const std::vector<int32_t>*> accept_target(const VerifyChunk& ch, const int32_t* h_argmax,
                                                          const std::vector<int32_t>& draft,
                                                          const std::vector<std::vector<int32_t>>& mc) {
    if (!ch.mc_on)
        return {0, &draft};
    const int best_c = pick_mc_winner(h_argmax, mc, ch.mc_rows_per_cand);
    return {best_c * ch.mc_rows_per_cand, &mc[best_c]};
}

// mc: materialize the winner's KV, copying its private block(s) covering
// the accepted span [p0, p0+matched] back over the canonical entries.
// The rollback below frees the private blocks; a freed block reused by
// work on ANOTHER stream (a concurrent prefill) must not race the
// in-flight copy, so sync first, but only when such a stream can exist.
// Single-stream steady state (batch=1, no prefill queued) skips the
// sync: every later consumer of the pool enqueues on this same stream,
// ordered after the copy.
void commit_mc_winner(KVCache* kv, const std::vector<int>& block_table, const VerifyChunk& ch, int mc_row0,
                      int matched, const Request& req,
                      const std::vector<std::shared_ptr<Request>>& prefill_batch,
                      const std::vector<std::shared_ptr<Request>>& decode_batch, cudaStream_t stream) {
    if (!ch.mc_on || req.status == RequestStatus::FINISHED)
        return;
    const int mc_best_c = mc_row0 / ch.mc_rows_per_cand;
    int srcs[KVCache::kCopyMaxPairs];
    int dsts[KVCache::kCopyMaxPairs];
    int n_pairs = std::min(((ch.p0 + matched) / ch.kv_bs) - ch.mc_bp + 1, KVCache::kCopyMaxPairs);
    for (int t = 0; t < n_pairs; ++t) {
        srcs[t] = block_table[ch.mc_priv_base + (mc_best_c * ch.mc_n_priv) + t];
        dsts[t] = block_table[ch.mc_bp + t];
    }
    kv->copy_blocks_device(srcs, dsts, n_pairs, stream);
    const bool other_stream_may_reuse = !prefill_batch.empty() || decode_batch.size() > 1;
    if (other_stream_may_reuse)
        IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
}

// Token-Recycling: feed the model's own top-M successor candidates for
// every real chunk row into the adjacency table, rejected rows
// included (the prediction is the model's, valid regardless of
// acceptance; that breadth is what makes the next draft fire).
void feed_recycle_rows(TokenRecycleTable& tr, const VerifyChunk& ch, const std::vector<int32_t>& draft,
                       const std::vector<std::vector<int32_t>>& mc, const int32_t* h_topm, int recycle_m) {
    for (int j = 0; j < ch.chunk_len; ++j) {
        int32_t tok;
        if (ch.mc_on) {
            const int c = j / ch.mc_rows_per_cand;
            const int r = j % ch.mc_rows_per_cand;
            if (r > static_cast<int>(mc[c].size()))
                continue;  // pad row of a short candidate
            tok = (r == 0) ? ch.t0 : mc[c][r - 1];
        } else {
            tok = (j == 0) ? ch.t0 : draft[j - 1];
        }
        tr.observe_topk(tok, std::span(h_topm + static_cast<size_t>(j) * recycle_m, recycle_m));
    }
}

// Hybrid, partial acceptance: the in-place state advanced through
// rejected draft positions, so restore the committed slab and
// re-advance it over the accepted prefix ([t0, d1..d_matched] is still
// staged in d_spec_tokens_). Full acceptance keeps the advanced state;
// finished requests skip (the slot is released). The replay rewrites
// the kept KV rows with identical values.
template <class CapturedFwd>
void restore_hybrid_after_accept(bool hybrid, SSMState* ssm, int rec_slot, void* scratch,
                                 InferenceState& state, const VerifyChunk& ch, int matched,
                                 const Request& req, const bool& capture_doomed, int* d_chunk_len,
                                 int* d_ctx_len, GraphExecutor& ex, CapturedFwd&& captured,
                                 cudaStream_t stream) {
    if (hybrid && matched == 0 && state.spec_snap_slab != nullptr && req.status != RequestStatus::FINISHED) {
        // Nothing was accepted, so the committed state must be the one
        // after the chunk's first row, which the scan just wrote into the
        // snapshot slab. Adopt it: a device copy instead of a full model
        // forward. Everything below is the general path for a partial
        // acceptance that landed further along.
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ssm->seq_base(rec_slot), state.spec_snap_slab,
                                           ssm->per_seq_bytes(), cudaMemcpyDeviceToDevice, stream));
    } else if (hybrid && matched == 1 && matched < ch.K && state.spec_snap_slab != nullptr &&
               state.spec_snap2_off != 0 && req.status != RequestStatus::FINISHED) {
        // One draft accepted: the state after the chunk's second row sits in the second snapshot
        // slab (the replay it replaces ran in 26 of 190 MTP k=2 verifies, a full forward each).
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ssm->seq_base(rec_slot),
                                           static_cast<char*>(state.spec_snap_slab) + state.spec_snap2_off,
                                           ssm->per_seq_bytes(), cudaMemcpyDeviceToDevice, stream));
    } else if (hybrid && matched < ch.K && req.status != RequestStatus::FINISHED) {
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ssm->seq_base(rec_slot), scratch, ssm->per_seq_bytes(),
                                           cudaMemcpyDeviceToDevice, stream));
        Tensor replay_logits;
        bool replayed = false;
        if (ch.capture_on && !capture_doomed) {
            // Reuse the captured chunk graph rather than forwarding eagerly.
            // The graph reads its chunk length from device memory and the
            // GDN scan commits h_state at that row, so the same recording
            // serves a shorter prefix: keep the padded row count, tell the
            // device the real one. Eager here costs more: the difference is
            // launch pacing, not work. kv_len stays p0 + chunk_pad (spec_replay_kv_len).
            const int real_rows = matched + 1;
            if (cuda_ok(cudaMemcpyAsync(d_chunk_len, &real_rows, sizeof(int), cudaMemcpyHostToDevice, stream),
                        "replay chunk len H2D")) {
                state.n_tokens = ch.chunk_pad;
                replayed = std::forward<CapturedFwd>(captured)(state, replay_logits);
            }
        }
        if (!replayed) {
            state.max_context_len = stage_eager_replay_kv_len(d_ctx_len, ch.p0, ch.chunk_pad, matched,
                                                              stream);
            state.n_tokens = matched + 1;
            // Fallback: an unpadded eager forward of the accepted prefix on the
            // plain host-length chunk path.
            state.ctx_capacity = 0;
            state.d_past_len = nullptr;
            state.d_chunk_len = nullptr;
            ex.forward_logits(state, replay_logits, stream);
        }
    }
}

void account_verify(Request& req, int K, int matched, int emitted, bool from_prediction) {
    if (matched == 0) {
        ++req.spec_consecutive_misses;
    } else {
        req.spec_consecutive_misses = 0;
    }
    req.spec_verifies++;
    req.spec_drafted += K;
    req.spec_accepted += matched;
    req.spec_emitted += emitted;
    if (from_prediction) {
        req.pred_accepted += matched;
        req.pred_rejected += K - matched;
    }
}

// MTP economics: an MTP-filled verify must emit enough tokens to beat
// the async loop it displaces (eager chunk ~2x a loop step, plus the
// chain's full-vocab lm_head GEMVs, plus the hybrid partial-accept
// replay). Below ~4 emitted/verify the step loses outright: doom MTP
// drafting for this request; the suffix matcher and miss bursts carry on.
template <class ReqCeiling, class ChainK, class Unbind>
void mtp_verify_econ(MtpBind& b, const cfg::Speculative& scfg, int emitted, int K, int matched,
                     ReqCeiling&& request_k, ChainK&& chain_k, Unbind&& unbind) {
    mtp_econ_count(b, emitted, K, /*batched=*/false);
    // Adaptive chain depth (AIMD): a fully accepted chain earns one more
    // row next draft (up to the configured k), any rejection sheds one.
    // Draft-poor prompts converge to k=1 verifies instead of paying the
    // deep-chunk cost at low accept; draft-rich prompts climb back.
    // Ceiling is the depth THIS request resolved to, not the process-wide
    // one: a caller that asked for mtp_k=1 must not ride the ladder back up.
    const int req_ceiling = std::forward<ReqCeiling>(request_k)();
    if (matched >= K)
        b.k_live = std::min(req_ceiling, std::forward<ChainK>(chain_k)() + 1);
    else
        b.k_live = std::max(1, std::forward<ChainK>(chain_k)() - 1);
    // Break-even avg emitted/verify is configurable (0 disables): the
    // right value depends on the chain lm_head cost (NVFP4 vs FP16) and
    // the verify-chunk cost, both of which have moved since #852.
    // Negative selects the k-aware default 1 + f*k, a draft-acceptance
    // threshold because a verify emits exactly 1 + accepted; k is the
    // k that RAN (avg rows/verify), not the configured ceiling, so a
    // request parked at k_live=1 meets the k=1 break-even. The tally
    // holds the binding's batched verifies too (mtp_econ_count).
    const float cfg_min = scfg.mtp_econ_min_emit;
    if (mtp_econ_uneconomic(b.econ_verifies, b.econ_emitted, b.econ_rows, cfg_min)) {
        IMP_LOG_INFO(
            "[mtp-econ] verifies=%d (batched %d) emitted=%lld rows=%lld min_emit=%.2f "
            "this_emitted=%d matched=%d",
            b.econ_verifies, b.econ_batched, b.econ_emitted, b.econ_rows,
            mtp_econ_min_emit(b.econ_verifies, b.econ_rows, cfg_min), emitted, matched);
        std::forward<Unbind>(unbind)("uneconomic: avg emitted/verify below break-even");
    }
}

// Acceptance economics: structured-but-mutating content (number tables,
// counters) produces plenty of suffix matches whose continuations are
// always wrong; pure miss counting never triggers there while every
// step pays a full verify chunk for 1 emitted token. After a fair
// sample, an acceptance rate below 15% can't amortize the verify cost;
// hand the request back to the async loop.
void judge_spec_giveup(Request& req, const cfg::Speculative& scfg, bool offload, bool dspark) {
    const SpecEconVerdict econ = spec_economics({req.spec_verifies, req.spec_drafted, req.spec_accepted,
                                                 req.spec_emitted, dspark, cfg::kDsparkMinEmit});
    const bool acceptance_poor = econ.stop;
    // Layer offload: a verify costs one streamed pass like a decode step (190.5 vs 188.6 ms), nothing to
    // amortize.
    if (!req.spec_ngram_given_up && scfg.give_up_after > 0 && !offload &&
        (acceptance_poor || req.spec_consecutive_misses >= scfg.give_up_after)) {
        req.spec_ngram_given_up = true;
        req.spec_last_giveup_pos = static_cast<int>(req.output_tokens.size());
        if (acceptance_poor && econ.final)
            req.spec_acceptance_doomed = true;  // n-gram economics verdict is final
        IMP_LOG_INFO(
            "spec-ngram: req %d gave up (%s: verifies=%d accepted=%lld/%lld misses=%d) — "
            "re-enabling async graph loop",
            req.id, acceptance_poor ? "acceptance-poor" : "draft-poor", req.spec_verifies, req.spec_accepted,
            req.spec_drafted, req.spec_consecutive_misses);
    }
}
}  // namespace

bool Engine::step_spec_verify_(std::shared_ptr<Request>& req, cudaStream_t stream, int min_draft) {
    const auto& scfg = *runtime_config_.speculative;
    const int kv_bs = kv_cache_raw_ ? kv_cache_raw_->block_size() : kKVBlockSize;

    // Build the draft from the request's own token history. Predicted-output
    // tokens (OpenAI `prediction`, never forwarded through the model) sit
    // between prompt and output so the current output suffix stays the tail:
    // a completion that tracks the prediction finds max_match-length matches
    // in the prediction region every verify step.
    const int pred_begin = static_cast<int>(req->input_tokens.size());
    const int pred_end = pred_begin + static_cast<int>(req->prediction_tokens.size());

    const int k = cfg::kSpecDraftK;
    // One object, two names: the draft and the history index it came from
    // are produced together.
    NgramDraft nd;
    auto& [draft, draft_start] = nd;
    // The history matcher is the n-gram source, so it answers to the n-gram
    // flag alone. The step is entered whenever ANY drafter is enabled
    // (spec_any_drafter_enabled_), letting MTP and token recycling reach the
    // verify with `speculative.ngram=false` without dragging the matcher in.
    // Host-resident experts: MTP drafts only (k + 1 rows, spec_ngram_model_capable_uncached_).
    const bool ngram_source_on = spec_ngram_enabled_(*req) && !experts_on_host_;
    if (ngram_source_on)  // off: fall through to the MTP / recycling sources below
        nd = scfg.suffix ? suffix_draft(spec_suffix_index_(*req), spec_suffix_idx_, *req, pred_end, k)
                         : history_draft(*req, k, scfg);
    if (dspark_)  // the block drafter replaces the matcher (engine_dspark.cpp)
        nd = {dspark_draft_(*req), -1};
    const bool draft_from_prediction = draft_start >= pred_begin && draft_start < pred_end;
    // #964 stage 2, depth-aware long-context gate: a verify step's cost
    // rises with context, so a 1-token draft stops paying past a
    // long-context threshold while depth >= 2 keeps winning. Discard
    // shallow drafts at long context and let the miss/burst path serve at
    // plain decode speed. MoE-NVFP4 and hybrids are exempt (deep drafts pay
    // for the verify at any context).
    if (!draft.empty() &&
        shallow_at_long_ctx(static_cast<int>(draft.size()), *req, ssm_state_ != nullptr, *model_, scfg)) {
        nd = {};
    }
    // MTP fallback: when the matcher has no draft, the pending MTP chain
    // (drafted at the end of the previous verify step / prefill tail) fills
    // the chunk, since the trained head drafts where suffix matching cannot
    // (#804). Subject to the economics guard below: high accept alone does
    // not pay for the eager chunk + chain lm_head GEMVs + hybrid replay.
    std::vector<std::vector<int32_t>> mc;  // multi-candidate rows (route a, token recycling)
    int mc_depth = 0;
    bool draft_from_mtp = false;
    if (draft.empty() && mtp_spec_decode_enabled()) {
        draft = mtp_take_draft_(*req);
        draft_from_mtp = !draft.empty();
    }
    // Token-Recycling fallback: adjacency draft from the last emitted token.
    // Fires on unigram context: fresh reasoning/agentic prose where the
    // suffix/n-gram sources have no drafts. Preferred shape is the
    // multi-candidate chunk (route (a), `mc` below): `recycle_width`
    // candidates verified at once lift the per-step accept above a single
    // linear chain's verify break-even. Falls back to the linear chain when
    // the decode-attn route (or its gates) is unavailable. Same
    // shallow-depth economics as above: at long context a depth-1 chain
    // does not pay for the verify.
    if (runtime_config_.speculative->token_recycling && !experts_on_host_ && mc.empty()) {
        spec_recycle_feed_(*req);
        const bool mc_refused = spec_mc_refused_(*req);
        // Route (a) preconditions: per-row block tables exist only on the
        // decode-attn verify route; the grouped rows are incompatible with
        // the linear-draft penalty replication and the MTP row consumer.
        const bool mc_route_ok = decode_attn_route_ok(*model_, ssm_state_ != nullptr, swa_sizing_active_) &&
                                 !mc_refused && !mtp_spec_decode_enabled();
        if (draft.empty())
            recycle_draft(spec_recycle_table_(), *req, scfg, k, offload_mgr_ != nullptr, mc_route_ok,
                          ssm_state_ != nullptr, *model_, draft, mc, mc_depth);
    }
    const bool mc_on = !mc.empty();
    // #1003 batch-RR economics: at batch > 1 the WHOLE batch waits for the
    // verify forward while only this request benefits, so a shallow draft
    // is net-negative there. Soft-decline below the caller's depth floor:
    // no miss accounting, no give-up pressure, the request decodes batched
    // this step and gets its next turn with a hopefully deeper draft.
    if (min_draft > 0 && (mc_on ? mc_depth : static_cast<int>(draft.size())) < min_draft)
        return false;
    if (draft.empty() && !mc_on) {
        note_draft_miss(*req, scfg, offload_mgr_ != nullptr, spec_stats_);
        // Skip the eager probe step entirely when a bounded loop burst can
        // take over right away: the eager path costs ~2x per token and the
        // burst forwards output.back() itself. Not while MTP is bound to
        // this request: a burst desyncs the MTP cache for the rest of the
        // generation (#847 sync gate). True = step handled by the burst
        // launch; false = no usable draft, normal decode step.
        return !req->spec_ngram_given_up &&
               !(mtp_spec_decode_enabled() && mtp_bound(mtp_active_, mtp_pool_, req->id)) &&
               spec_burst_launch_ok_(*req) &&
               try_launch_async_graph_loop(req, req->output_tokens.back(), stream,
                                           spec_effective_miss_burst_(*req));
    }

    // Verify chunk. Linear: [t0, d1..dK], positions p0..p0+K. Multi-candidate
    // (route a): mc.size() candidate groups of (1 + mc_depth) rows each;
    // every candidate re-forwards t0 itself (its KV lands in the candidate's
    // PRIVATE block copy, see the mc staging below), so no row is shared and
    // no token-level mask is needed. K doubles as the stats/economics depth
    // (winner-depth proxy in mc mode: the verify cost is ~flat in rows).
    const auto verify_t0 = std::chrono::steady_clock::now();
    VerifyChunk ch = chunk_rows(req->output_tokens.back(), req->context_len() - 1, kv_bs, mc_on, mc_depth,
                                static_cast<int>(draft.size()));
    if (executor_ && !clamp_to_attn_scores(executor_->attn_scores_cap(), ch, mc.size())) {
        spec_stats_.miss_steps++;
        return false;
    }
    ch.chunk_len = real_chunk_rows(ch, mc.size());
    // Graph-captured verify (#847): pad the chunk up to its bucket length so
    // one cached graph serves every draft length in the bucket. Pad rows
    // (copies of t0 after every real row) are causally invisible to the real
    // rows; their KV entries fall to the same rollback that drops rejected
    // drafts, and the argmax window below stays [0, chunk_len).
    // SWA-aware sizing: the verify chunk stays EAGER (captured verify bakes
    // full-context gather grids + a static block-table pointer; the SWA
    // table rewrites every step). Correctness still requires the SWA table
    // below.
    // #964: dense verify chunks route their attention through the
    // batched-decode split-K paged kernels (see the route block below).
    // Composes with capture: the decode kernels pay per-ROW KV traffic, but
    // per-row context lens are data, so pad rows get ctx_len=1 and cost
    // ~nothing extra while the graph still swallows the eager launch count.
    // MoE/hybrid keep the FA2 chunk path (deep drafts amortize it; the
    // hybrid scan needs the chunk-forward semantics).
    const bool decode_attn_route = decode_attn_route_ok(*model_, ssm_state_ != nullptr, swa_sizing_active_);
    const int bucket = spec_capture_bucket_(ch.chunk_len);
    ch.capture_on = !swa_sizing_active_ && spec_capture_ready_(ch.p0 + bucket, bucket);
    plan_chunk_blocks(ch, bucket, mc.size());
    if (!grow_chunk_kv(*kv_manager_, req->id, ch, swa_sizing_active_)) {
        spec_stats_.miss_steps++;
        return false;
    }

    const auto& block_table = kv_manager_->block_table(req->id);
    const auto& swa_block_table = kv_manager_->swa_block_table(req->id);

    const auto [chunk_cap, table_cap] = staging_caps(ch, static_cast<int>(block_table.size()),
                                                     ch.capture_on ? spec_capture_bucket_max_() : 0,
                                                     spec_capture_ctx_cap_);
    if (!ensure_spec_buffers_(chunk_cap, table_cap)) {
        spec_stats_.miss_steps++;
        return false;
    }

    const int cap = spec_chunk_cap_;
    int32_t* h_stage = h_spec_stage_.as<int32_t>();
    stage_chunk(h_stage, cap, ch, draft, mc);
    int rec_slot = -1;

    const bool swa_table = swa_sizing_active_ && !swa_block_table.empty();
    if (!upload_chunk(d_spec_stage_.get(), h_stage, cap, d_spec_block_table_.get(), block_table,
                      d_spec_block_table_swa_.get(), swa_block_table, swa_table, stream))
        return false;

    // Forward the chunk through the standard continuation-prefill path.
    // Capture mode pins the workspace layout to the largest bucket so every
    // bucket's graph bakes the same activation-tensor carve.
    const int ws_rows = ch.capture_on ? std::max(ch.chunk_pad, spec_capture_bucket_max_()) : ch.chunk_len;
    if (!executor_->try_resize_workspace(ws_rows, stream)) {
        spec_stats_.miss_steps++;
        return false;
    }

    InferenceState state;
    const int ctx_tier = ch.capture_on ? spec_capture_ctx_tier_(ch.ctx_len) : 0;
    const VerifyDevPtrs dev{d_spec_tokens_,
                            d_spec_positions_,
                            d_spec_block_table_.get(),
                            swa_table ? d_spec_block_table_swa_.get() : nullptr,
                            d_spec_context_len_,
                            d_spec_past_len_,
                            d_spec_chunk_len_};
    fill_verify_state(state, ch, kv_cache_raw_, dev, !runtime_config_.diagnostics->spec_capture_fidelity,
                      ctx_tier);
    if (decode_attn_route)
        bind_decode_attn_route(state, ch, block_table, h_spec_row_tables_pinned_.as<int32_t>(),
                               spec_block_table_cap_, d_spec_row_block_tables_.get(), d_spec_row_ctx_lens_,
                               ctx_tier, stream);
    // Declines after the KV growth: trim back to p0 (t0 not forwarded yet), count the miss.
    const auto decline = [&] {
        kv_manager_->rollback(req->id, ch.p0);
        spec_stats_.miss_steps++;
        return false;
    };
    if (ch.mc_on) {
        // The grouped chunk is only correct with per-row tables engaged.
        if (!state.chunk_decode_attn)
            return decline();
        seed_mc_private_blocks(kv_cache_raw_, block_table, ch, mc.size(), stream);
    }

    // Hybrid (SSM/GDN): bind the recurrent state and preserve the committed
    // slab, since the chunk forward advances it through rejected draft positions.
    const bool hybrid = ssm_state_ != nullptr;
    if (hybrid) {
        if (!ensure_spec_state_scratch_())
            return decline();
        rec_slot = recurrent_slot_for_(req->id);
        if (!cuda_ok(cudaMemcpyAsync(spec_state_scratch_.get(), ssm_state_->seq_base(rec_slot),
                                     ssm_state_->per_seq_bytes(), cudaMemcpyDeviceToDevice, stream),
                     "state snapshot D2D"))
            return decline();
        (void)fill_recurrent_state(*req, state, /*reset=*/false, stream);  // reset=false cannot fail
        arm_first_row_snapshot(state, spec_state_snap_.get(), d_spec_snap_n_, spec_state_scratch_.get(), ch,
                               spec_state_snap2_off_, stream);
    }

    state.ple_host_ready = !ch.mc_on &&
                           verify_prep(*executor_, *model_, *req, h_stage, ch.chunk_pad, ch.p0, stream);

    Tensor logits_out;
    const auto captured_forward = [&](InferenceState& s, Tensor& out) {
        return spec_captured_forward_(s, out, stream);
    };
    forward_verify_chunk(*executor_, state, logits_out, ch.capture_on, spec_capture_doomed_, captured_forward,
                         stream);

    // Penalty history (production parity: output_tokens, unbounded window).
    const bool penalties = penalties_on(*req);
    const int32_t* d_hist = nullptr;
    int n_hist = 0;
    if (penalties) {
        InferenceState pstate;
        upload_penalties(*req, pstate, stream);
        if (pstate.penalty_tokens == nullptr) {
            // Upload failed: an unpenalized verify would diverge from the
            // eager path; fall back to the normal step.
            return spec_verify_abandon_(req->id, hybrid, rec_slot, ch.p0, /*count_miss=*/true, stream);
        }
        d_hist = pstate.penalty_tokens;
        n_hist = pstate.n_penalty_tokens;
    }

    // Greedy token for every chunk position, D2H, host compare. With
    // token_recycling the same lm-head pass also harvests each row's top-M
    // logit ids for the adjacency table (the model's own successor
    // candidates, Token Recycling's feed signal).
    const int recycle_m = recycle_topm(runtime_config_.speculative->token_recycling);
    // Stop mask (mirrors fill_sampling_params) at the request's state when the
    // chunk starts: a verified stop inside the think block is a rejected draft.
    const bool mask = stop_mask_active(*req, think_end_id_);
    const int32_t* d_ban = mask ? stop_mask_.device(vram_alloc_, stream) : banned_tokens_device_(stream);
    const int n_ban = banned_count(d_ban, mask, stop_mask_, banned_token_ids_);
    const bool sampled = spec_arm_verify_sampling_(
        *req);  // rows draw instead of argmax (engine_spec_sampled.cpp)
    if (!verify_argmax(*executor_, *req, ch.chunk_len, d_spec_argmax_.get(), d_hist, n_hist,
                       d_spec_tokens_ + 1, d_spec_topm_, recycle_m, d_ban, n_ban,
                       h_spec_argmax_.as<int32_t>(), spec_chunk_cap_, stream))
        // no tokens emitted: leave the request exactly as before the step
        return spec_verify_abandon_(req->id, hybrid, rec_slot, ch.p0, /*count_miss=*/false, stream);

    if (runtime_config_.diagnostics->spec_trace)
        trace_verify(ch, draft, mc, h_spec_argmax_.as<int32_t>(), executor_.get(), d_spec_logits_.get(),
                     h_spec_logits_, model_->config().vocab_size, stream);

    // Accept and emit through the same per-token bookkeeping as the eager
    // decode path. mc: pick the candidate with the longest matching prefix
    // first (ties -> higher adjacency rank), then run the shared emit loop
    // over that candidate's rows.
    const auto [mc_row0, acc] = accept_target(ch, h_spec_argmax_.as<int32_t>(), draft, mc);
    // Constrained: a row counts only if the mask allows its argmax; row 0 masked out = eager step.
    if (!spec_constraint_allows_(*req, h_spec_argmax_.as<int32_t>()[mc_row0], stream))
        return spec_verify_abandon_(req->id, hybrid, rec_slot, ch.p0, /*count_miss=*/true, stream);
    // Linear: K (attn-scores clamp may have trimmed the staged chunk below
    // draft.size()). mc: the winning candidate's full length.
    const int acc_len = ch.mc_on ? static_cast<int>(acc->size()) : ch.K;
    const int32_t* am = h_spec_argmax_.as<int32_t>() + mc_row0;
    const auto emit = [&](int j, int32_t tokj) {
        req->output_tokens.push_back(tokj);
        track_think_state(*req, tokj);
        const bool hard_stop = should_stop(*req, tokj) ||
                               static_cast<int>(req->output_tokens.size()) >= req->max_tokens;
        // Per-request FSM; must advance before finish_request returns the
        // manager to the pool, and before the next row's mask probe.
        if (req->constraints)
            req->constraints->update(tokj);
        if (hard_stop) {
            mark_slab_ahead(*req, hybrid, j, ch.K);
            finish_request(req);
        }
        return hard_stop;
    };
    // The next row's token masked out: row j's token is the bonus.
    const auto extends = [&](int j) { return spec_constraint_allows_(*req, am[j + 1], stream); };
    // A token crossing a budgeted think boundary ends the chunk as its bonus (either direction):
    // budget forcing and the post-</think> stop/grace window belong to the eager step.
    // matched = accepted draft tokens (their KV entries are valid).
    const auto [matched, emitted] = spec_accept_rows(am, acc->data(), acc_len, ch.chunk_len - mc_row0,
                                                     req->think_budget > 0.0f, req->in_think_block,
                                                     think_tokens_left_(*req), emit, extends);
    touch_if_live(*kv_manager_, *req);

    commit_mc_winner(kv_cache_raw_, block_table, ch, mc_row0, matched, *req, sched_prefill_batch_,
                     sched_decode_batch_, stream);

    if (recycle_m > 0)
        feed_recycle_rows(spec_recycle_table_(), ch, draft, mc, h_spec_topm_, recycle_m);

    // MTP bookkeeping runs BEFORE the hybrid re-forward below: it consumes
    // this chunk's hidden rows, which the re-forward overwrites.
    if (mtp_spec_decode_enabled())
        mtp_post_verify_update_(*req, emitted, ch.mc_on ? mc_row0 : 0);
    // rows 0..matched: the anchor and the accepted drafts
    dspark_post_verify_(ch.mc_on ? 0 : emitted, ch.p0);

    // Drop KV for rejected draft positions: keep t0 + matched drafts.
    kv_manager_->rollback(req->id, ch.p0 + 1 + matched);

    restore_hybrid_after_accept(hybrid, ssm_state_.get(), rec_slot, spec_state_scratch_.get(), state, ch,
                                matched, *req, spec_capture_doomed_, d_spec_chunk_len_, d_spec_context_len_,
                                *executor_, captured_forward, stream);

    spec_stats_record_(
        draft_from_mtp, ch.K, matched, emitted,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - verify_t0).count(),
        sampled);
    // (request-end stats logging lives in finish_request)

    account_verify(*req, ch.K, matched, emitted, draft_from_prediction);
    if (draft_from_mtp)
        mtp_verify_econ(
            mtp_active_, scfg, emitted, ch.K, matched, [&] { return mtp_request_k_(*req); },
            [&] { return mtp_chain_k_(); }, [&](const char* why) { mtp_unbind_(why); });
    judge_spec_giveup(*req, scfg, offload_mgr_ != nullptr, dspark_ != nullptr);

    return true;
}

// The graph-captured verify (#847) lives in engine_spec_capture.cpp.

}  // namespace imp
