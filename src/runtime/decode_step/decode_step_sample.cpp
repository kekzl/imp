// Decode step sampling and delivery (was in engine_scheduler.cpp and engine_sampling_stop.cpp): the
// two-pass batched sampler with device penalty histories, logprobs, per-row append (phrase ban, think
// state, FSM, finish), the async-loop and constrained-pipeline hand-off, the mixed step's riders.

#include "runtime/decode_step/decode_step.h"

#include "core/config/speculative.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "memory/kv_cache_manager.h"
#include "model/model.h"
#include "model/tokenizer.h"
#include "runtime/config.h"
#include "runtime/constraint_manager.h"
#include "runtime/engine_internal.h"
#include "runtime/lane_needs.h"
#include "runtime/penalty_history.h"
#include "runtime/request.h"
#include "runtime/scheduler.h"
#include "runtime/spec/mtp_drafter.h"
#include "runtime/spec/spec_decoder.h"
#include "runtime/steering/request_steering.h"
#include "runtime/stop/stop_and_snapshot.h"
#include "runtime/teardown/request_teardown.h"

#include <algorithm>
#include <vector>

namespace imp {

using engine_internal::build_logprob_info;
using engine_internal::compute_step_seed;

int PenaltyHistory::slot(int req_id, const std::vector<std::shared_ptr<Request>>& batch) {
    if (!d || slots <= 0)
        return -1;
    int free_i = -1;
    for (int i = 0; i < slots; i++) {
        if (state[i].req_id == req_id)
            return i;
        if (state[i].req_id < 0 && free_i < 0)
            free_i = i;
    }
    if (free_i < 0) {
        // Evict a slot whose owner is not in the current batch. One exists:
        // the caller's row has no slot, so at most batch.size()-1 slots are
        // owned by current rows and slots >= max_batch_size.
        for (int i = 0; i < slots && free_i < 0; i++) {
            bool live = false;
            for (const auto& r : batch)
                if (r->id == state[i].req_id) {
                    live = true;
                    break;
                }
            if (!live)
                free_i = i;
        }
    }
    if (free_i < 0)
        return -1;
    state[free_i].req_id = req_id;
    state[free_i].synced = -1;
    return free_i;
}

// One token per decode row of `logits` (row i = valid_decode[i]) with each
// request's own sampling state: the two-pass async batched sampler,
// device-resident penalty histories, per-row constraint masks, sync-only
// rows after the gather. Shared by step_decode_forward and the mixed
// prefill+decode step (deliver_riders).
std::vector<int32_t> DecodeStep::sample_decode_rows_(InferenceState& state,
                                                     std::vector<std::shared_ptr<Request>>& valid_decode,
                                                     const Tensor& logits, cudaStream_t dec_stream) {
    int n = static_cast<int>(valid_decode.size());

    if (n == 1) {
        auto& req = valid_decode[0];
        int32_t tok = svc_.executor->sampler().sample_single_from_logits(logits, state, dec_stream);
        if (state.mirostat == 2)
            req->mirostat_mu = state.mirostat_mu;
        return {tok};
    }

    std::vector<int32_t> result(n);
    // Two-pass batched sampling: pass 1 ENQUEUES every row's filter+
    // sampler chain into its own scratch slot (stream-ordered, so the
    // shared d_penalty_tokens_ upload/consume pairs stay correct); pass 2
    // gathers all tokens with ONE pinned D2H + ONE stream sync. Rows with
    // sync-only sampling modes (mirostat, logit_bias, CUB-regime top_k)
    // decline untouched in pass 1 and sample synchronously after the gather.
    std::vector<int> sync_rows;
    // Device-resident penalty histories (#1755): row i's history lives in
    // slot hist_slot[i]; after the gather ONE kernel appends this step's
    // sampled tokens (offs[i] < 0 skips a row). Replaces a pageable H2D
    // of the whole output history per row per step.
    imp::PenaltyAppendArgs pen_append;
    pen_append.n = n;
    pen_append.cap = penalty_hist_.cap;
    std::vector<int> pen_row_slot(n, -1);
    for (int i = 0; i < n; i++)
        pen_append.offs[i] = -1;
    for (int i = 0; i < n; i++) {
        auto& req = valid_decode[i];
        InferenceState per_state = state;
        stop_.fill_sampling_params(*req, per_state);
        // Per-step seed (same fix as single-sequence path)
        per_state.seed = compute_step_seed(*req);
        per_state.penalty_tokens = nullptr;
        per_state.n_penalty_tokens = 0;
        bool req_needs_pen = (req->repetition_penalty != 1.0f || req->frequency_penalty != 0.0f ||
                              req->presence_penalty != 0.0f);
        if (req_needs_pen && !req->output_tokens.empty()) {
            const int need = static_cast<int>(req->output_tokens.size());
            int slot = penalty_hist_.slot(req->id, valid_decode);
            if (slot >= 0 && need <= penalty_hist_.cap) {
                auto& hs = penalty_hist_.state[slot];
                if (hs.synced != need) {
                    // Full (re)sync: first batch entry of this request, or
                    // the host history diverged (sync-row step, think strip).
                    IMP_CUDA_CHECK_LOG(
                        cudaMemcpyAsync(penalty_hist_.d.get() + ((size_t)slot * penalty_hist_.cap),
                                        req->output_tokens.data(), (size_t)need * sizeof(int32_t),
                                        cudaMemcpyHostToDevice, dec_stream));
                    hs.synced = need;
                }
                per_state.penalty_tokens = penalty_hist_.d.get() + ((size_t)slot * penalty_hist_.cap);
                per_state.n_penalty_tokens = need;
                pen_row_slot[i] = slot;
            } else if (stop_.penalty().d_tokens && (size_t)need <= stop_.penalty().capacity) {
                // No slot pool: the old shared-buffer upload path.
                IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(stop_.penalty().d_tokens.get(), req->output_tokens.data(),
                                                   (size_t)need * sizeof(int32_t), cudaMemcpyHostToDevice,
                                                   dec_stream));
                per_state.penalty_tokens = stop_.penalty().d_tokens.get();
                per_state.n_penalty_tokens = need;
            }
        }
        // Per-row constraint masks: keeps json_schema/json_mode enforced
        // when the request shares a decode batch (the batch-level state
        // carries no constrainers at n>1; the row sampler applies the
        // mask to this row's logits before sampling).
        if (req->constraints) {
            per_state.schema_constrainer = req->constraints->schema_constrainer();
            per_state.json_constrainer = req->constraints->json_constrainer();
            per_state.regex_constrainer = req->constraints->regex_constrainer();
            per_state.grammar_constrainer = req->constraints->grammar_constrainer();
        } else {
            per_state.schema_constrainer = nullptr;
            per_state.json_constrainer = nullptr;
            per_state.regex_constrainer = nullptr;
            per_state.grammar_constrainer = nullptr;
        }
        per_state.n_sequences = 1;
        Tensor seq_logits = logits.slice(i, i + 1);
        if (!svc_.executor->sampler().sample_single_from_logits_async(seq_logits, per_state, i, dec_stream)) {
            sync_rows.push_back(i);
            // Sync-row token never lands in sample slot i — the device
            // history would diverge; force a resync next step.
            if (pen_row_slot[i] >= 0)
                penalty_hist_.state[pen_row_slot[i]].synced = -1;
        } else if (pen_row_slot[i] >= 0) {
            pen_append.slots[i] = pen_row_slot[i];
            pen_append.offs[i] = static_cast<int>(req->output_tokens.size());
        }
    }
    if (static_cast<int>(sync_rows.size()) < n) {
        bool any_append = false;
        for (int i = 0; i < n && !any_append; i++)
            any_append = pen_append.offs[i] >= 0;
        // The append reads this step's sample slots, so it must follow the
        // stash flush on the stream (the parity has not flipped yet). With
        // the event split it rides behind the flush BEFORE the host waits on
        // the gather: measured 62 us of GPU idle on each side of the append
        // when it was launched only after the sync (+0.5 % median, 3 alternating pairs).
        const int32_t* toks = nullptr;
        bool appended = false;
        if (svc_.executor->sampler().gather_sampled_tokens_async(n, dec_stream)) {
            if (any_append)
                appended = svc_.executor->sampler().append_sampled_history(pen_append, penalty_hist_.d.get(),
                                                                           dec_stream);
            toks = svc_.executor->sampler().wait_gathered_tokens(svc_.executor->sampler().sample_parity());
        } else {
            toks = svc_.executor->sampler().collect_sampled_tokens(n, dec_stream);
            if (toks && any_append)
                appended = svc_.executor->sampler().append_sampled_history(pen_append, penalty_hist_.d.get(),
                                                                           dec_stream);
        }
        if (toks) {
            for (int i = 0; i < n; i++)
                result[i] = toks[i];
            if (appended) {
                for (int i = 0; i < n; i++)
                    if (pen_append.offs[i] >= 0)
                        penalty_hist_.state[pen_append.slots[i]].synced = pen_append.offs[i] + 1;
            }
        } else {
            // Collector unavailable (no slot buffers): every row falls
            // back to the synchronous path below.
            sync_rows.clear();
            for (int i = 0; i < n; i++)
                sync_rows.push_back(i);
        }
    }
    for (int i : sync_rows) {
        auto& req = valid_decode[i];
        InferenceState per_state = state;
        stop_.fill_sampling_params(*req, per_state);
        per_state.seed = compute_step_seed(*req);
        per_state.penalty_tokens = nullptr;
        per_state.n_penalty_tokens = 0;
        bool req_needs_pen = (req->repetition_penalty != 1.0f || req->frequency_penalty != 0.0f ||
                              req->presence_penalty != 0.0f);
        if (req_needs_pen && !req->output_tokens.empty() && stop_.penalty().d_tokens) {
            size_t rn = req->output_tokens.size();
            if (rn <= stop_.penalty().capacity) {
                IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(stop_.penalty().d_tokens.get(), req->output_tokens.data(),
                                                   rn * sizeof(int32_t), cudaMemcpyHostToDevice, dec_stream));
                per_state.penalty_tokens = stop_.penalty().d_tokens.get();
                per_state.n_penalty_tokens = static_cast<int>(rn);
            }
        }
        if (req->constraints) {
            per_state.schema_constrainer = req->constraints->schema_constrainer();
            per_state.json_constrainer = req->constraints->json_constrainer();
            per_state.regex_constrainer = req->constraints->regex_constrainer();
            per_state.grammar_constrainer = req->constraints->grammar_constrainer();
        } else {
            per_state.schema_constrainer = nullptr;
            per_state.json_constrainer = nullptr;
            per_state.regex_constrainer = nullptr;
            per_state.grammar_constrainer = nullptr;
        }
        per_state.n_sequences = 1;
        Tensor seq_logits = logits.slice(i, i + 1);
        result[i] = svc_.executor->sampler().sample_single_from_logits(seq_logits, per_state, dec_stream);
        if (per_state.mirostat == 2)
            req->mirostat_mu = per_state.mirostat_mu;
    }
    return result;
}

// =====================================================================
// step_decode_process_outputs — extract logprobs, distribute tokens,
//                                try async graph loop
// =====================================================================

void DecodeStep::step_decode_process_outputs(std::vector<std::shared_ptr<Request>>& valid_decode,
                                             const std::vector<int32_t>& tokens,
                                             const Tensor& decode_logits_out, bool needs_logprobs,
                                             bool needs_constrained, cudaStream_t dec_stream,
                                             bool allow_loop) {
    Tokenizer* tok = svc_.model->tokenizer();

    // Extract logprobs
    if (needs_logprobs && decode_logits_out.data != nullptr) {
        int vocab_size = static_cast<int>(decode_logits_out.shape[decode_logits_out.ndim - 1]);
        int n_lp = 0;
        for (const auto& r : valid_decode)
            if (r->logprobs)
                n_lp++;
        svc_.executor->sampler().ensure_logits_pinned(vocab_size * n_lp);
        float* h_base = svc_.executor->sampler().h_logits_pinned();

        int slot = 0;
        for (int i = 0; i < static_cast<int>(valid_decode.size()); i++) {
            if (!valid_decode[i]->logprobs)
                continue;
            const float* d_logits = static_cast<const float*>(decode_logits_out.data) +
                                    (static_cast<size_t>(i) * vocab_size);
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(h_base + (static_cast<size_t>(slot) * vocab_size), d_logits,
                                               vocab_size * sizeof(float), cudaMemcpyDeviceToHost,
                                               dec_stream));
            slot++;
        }
        IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(dec_stream));

        slot = 0;
        for (int i = 0; i < static_cast<int>(valid_decode.size()); i++) {
            auto& req = valid_decode[i];
            if (!req->logprobs)
                continue;

            float* h_logits = h_base + (static_cast<size_t>(slot) * vocab_size);
            if (req->forcing())
                steering_.decode_logits_diag(*req, h_logits, vocab_size, req->scored_token(tokens[i]));
            // A forcing step emits forced_decode[forced_pos] below, so that token is the scored one.
            req->output_logprobs.push_back(build_logprob_info(h_logits, vocab_size,
                                                              req->scored_token(tokens[i]), req->top_logprobs,
                                                              tok));
            req->note_scored(req->output_logprobs.back().logprob);
            slot++;
        }
    }

    steering_.collect(valid_decode, tokens, dec_stream);  // lens + SAE, after the logits_ reads above

    // Distribute sampled tokens back to requests
    for (int i = 0; i < static_cast<int>(valid_decode.size()); i++)
        decode_append_row_(valid_decode[i], valid_decode[i]->take_forced(tokens[i]), tok, dec_stream);

    // Try async graph loop after first decode step.
    // Think budget is now handled device-side in post_decode_step_kernel.
    if (allow_loop && decode_graph_pool_[0].graph_path_available() && valid_decode.size() == 1 &&
        !svc_.offload_mgr && svc_.rt.cuda_graphs &&
        // A PARKED runner (burst-hybrid speculation) is setup but idle: it
        // must be allowed back in here, or bursts only ever fire once. A park
        // for a DIFFERENT request is torn down inside the launch.
        (!graph_.loop().runner.is_setup() || graph_.loop().parked_req_id >= 0)) {
        auto& dreq = valid_decode[0];
        // forward_decode_async only implements banned_tokens + rep/freq/presence
        // penalties device-side. Any sampling feature that requires host-side
        // logic (logit_bias, mirostat, typical_p, min_p, DRY) would be silently
        // skipped inside the captured graph — stay on the eager path instead.
        const bool async_compatible = (dreq->lane_needs_now() & lane_refuses::kGraphLoop) == 0 &&
                                      // MTP feed + telemetry hook the per-step path; the async
                                      // conditional-graph loop bypasses it. Stay eager while the head
                                      // is bound to this request (a never-verifying one is not bound).
                                      // n-gram speculation runs the loop in kSpecMissBurst bursts and
                                      // probes for drafts between them.
                                      !spec_.mtp().holds_eager(*dreq);
        // Text-fallback think tracking: when <think>/</think> are not single
        // control-token IDs (NVFP4 SafeTensors for Qwen3 / Qwen3.5 / Qwen3.6
        // ship them as added_tokens with special=False, leaving think_end_id_
        // at -1), the graph kernel's device-side `in_think` predicate is
        // permanently false. eos_id then terminates the loop the moment the
        // model emits <|endoftext|> after an empty </think>, returning a
        // 3-token completion ("<", "answer", ">") with the actual answer
        // never sampled. Host-side track_think_state runs literal-string
        // matching per token but only fires in the eager step_decode path,
        // so route through it whenever the request started inside a think
        // block on a model that lacks single-token think markers.
        const bool needs_eager_for_text_think = dreq->in_think_block && stop_.vocab().think_end_id < 0;
        if (async_compatible && !needs_eager_for_text_think && dreq->status == RequestStatus::DECODING &&
            !dreq->output_tokens.empty()) {
            int32_t last_token = dreq->output_tokens.back();
            // Burst-hybrid speculation: bound the loop so the host can probe
            // for drafts when it returns. Engaged requests use the short
            // miss_burst; given-up requests the long re-probe burst (0 =
            // run to completion).
            int spec_limit = 0;
            if (spec_.ngram_enabled(*dreq)) {
                spec_limit = dreq->spec_ngram_given_up ? cfg::kSpecBurst : spec_.effective_miss_burst(*dreq);
                spec_limit = std::max(spec_limit, 0);
            }
            // #754: streaming requests run the loop too, since
            // DecodeGraphRunner::resume_loop polls the mapped ring buffer and
            // surfaces tokens per-step while the burst is still running, so
            // SSE stays real per-token.
            //
            // F-A2: a request with speculation off would run the UNBOUNDED
            // on-device loop (spec_limit == 0) all the way to max_tokens;
            // the worker polls is_cancelled() per harvested token (#754), but a
            // burst has no device-side abort: Engine::cancel_request waits out
            // its remaining steps before freeing the KV. kDecodeBurst bounds
            // that wait; output is identical (same decode, chunked and
            // relaunched). Speculation keeps its own miss_burst limit.
            int launch_limit = spec_limit;
            // Bound only in the default (non-deterministic) serving mode.
            // The fully-on-device unbounded loop is the one decode path that
            // is greedy bit-reproducible run-to-run (no host re-entry);
            // chunking it would make non-streaming greedy output
            // non-reproducible, breaking the DETERMINISM.md eval guarantee.
            // Deterministic mode runs to completion and never needs
            // mid-burst cancellation, so keep it unbounded there. In
            // production the model is already non-deterministic, so bounding
            // costs no reproducibility and buys cancel responsiveness.
            if (launch_limit == 0 && !svc_.rc.runtime.deterministic)
                launch_limit = kDecodeBurst;
            // Admission-aware burst: while another request is waiting (still
            // pending admission or mid-prefill), Engine::step short-circuits
            // to the resume path for the whole burst, inflating the waiting
            // request's TTFT by ~0.5-1 s per 128-token burst. Shorten the
            // burst so scheduling work interleaves every few tokens; the
            // full burst returns when nothing is waiting. Deterministic mode
            // is exempt (same reasoning as kDecodeBurst above: reproducible
            // evals are single-stream, nothing ever waits).
            if (!svc_.rc.runtime.deterministic &&
                (scheduler_->has_pending() || !sched_prefill_batch_.empty())) {
                constexpr int kBusyBurst = 16;
                if (launch_limit == 0 || launch_limit > kBusyBurst)
                    launch_limit = kBusyBurst;
            }
            // Hybrid decode fairness: other recurrent sequences are waiting
            // for the slice — bound the burst to the slice remainder so the
            // round-robin rotation in step_decode actually runs.
            if (!svc_.rc.runtime.deterministic && hybrid_decode_waiting_) {
                const int quantum = kHybridDecodeQuantum;
                int slice_left = quantum -
                                 (static_cast<int>(dreq->output_tokens.size()) - hybrid_slice_start_);
                slice_left = std::max(1, slice_left);
                if (launch_limit == 0 || launch_limit > slice_left)
                    launch_limit = slice_left;
            }
            // Opportunistic: false = not launched, the next step() decodes eagerly.
            (void)graph_.launch_loop(dreq, last_token, dec_stream, launch_limit, launch_inputs_());
        }
    }

    // Constrained requests (json_mode / json_schema / regex / GBNF grammar)
    // can't run the conditional loop (the FSM is host-side): launch the
    // pipelined constrained decode instead: per tick the host enqueues
    // mask+sample AND the next forward, hiding FSM/mask latency under GPU
    // compute. This matters most for the two newest constrainers, whose cold
    // masks walk the whole vocabulary. masked_sample_async covers banned
    // tokens + greedy/top-k/top-p only: penalties or any host-side sampling
    // feature stays on the eager path.
    if (allow_loop && decode_graph_pool_[0].graph_path_available() && valid_decode.size() == 1 &&
        !svc_.offload_mgr && svc_.rt.cuda_graphs && !graph_.loop().runner.is_setup() &&
        !graph_.constrained().active && needs_constrained) {
        auto& dreq = valid_decode[0];
        // rep/freq/presence penalties and think_budget ARE supported (uploaded
        // or forced per tick like the eager path): the server defaults
        // (repetition_penalty 1.05, think_budget 0.5) must not block the
        // pipeline. min_p/typical_p/mirostat/DRY/logit_bias stay eager.
        const bool pipeline_compatible =
            (dreq->lane_needs_now() & lane_refuses::kConstrainedPipeline) == 0 &&
            !spec_.mtp().holds_eager(*dreq) && dreq->constraints && dreq->constraints->is_active() &&
            // The pipeline enqueues the next forward before the host sees the token: a
            // PLE model needs the token on the host first, host-resident experts need the
            // device cache's take-over before each step (both in prepare_decode_step_host).
            svc_.model->ngram_table() == nullptr && !experts_on_host_;
        if (pipeline_compatible && dreq->status == RequestStatus::DECODING && !dreq->output_tokens.empty()) {
            // Opportunistic: false = not launched, the next step() decodes eagerly.
            (void)graph_.launch_constrained(dreq, dec_stream, launch_inputs_());
        }
    }
}

// One decode row's sampled token: append, think state, FSM, finish.
void DecodeStep::decode_append_row_(std::shared_ptr<Request>& req, int32_t next_token, Tokenizer* tok,
                                    cudaStream_t stream) {
    if (req->phrase)  // hybrid rewind: re-forwards a kept token
        next_token = req->phrase->emit(next_token);
    req->output_tokens.push_back(next_token);
    if (phrase_after_append_(*req, stream))
        return;  // banned phrase completed: rewound to its first token, the next step resamples there
    stop_.track_think_state(*req, next_token);

    IMP_LOG_DEBUG("Decode step %d (ctx=%d, pos=%d): id=%d [%s]", (int)req->output_tokens.size(),
                  req->context_len(), req->context_len() - 1, next_token,
                  tok->decode_token(next_token).c_str());

    // Advance the FSM before finish_request: finishing returns the
    // request's ConstraintManager to the engine pool.
    if (req->constraints)
        req->constraints->update(next_token);

    if (stop_.should_stop(*req, next_token) ||
        static_cast<int>(req->output_tokens.size()) >= req->max_tokens) {
        if (graph_.pipe().in_flight) {
            // A chained step is in flight and still WRITES this row's
            // next KV slot: mark FINISHED (stream delivery proceeds)
            // but defer the KV/slot release to the pipeline drain.
            req->status = RequestStatus::FINISHED;
            req->release_pending = true;
            graph_.pipe().deferred_release.push_back({req, /*final_forwarded=*/true});
        } else {
            teardown_.finish(req);
        }
    }

    svc_.kv_manager->touch(req->id);
}

bool DecodeStep::phrase_after_append_(Request& req, cudaStream_t stream) {
    const auto pos = stop_.phrase_after_append(req, stream);
    if (!pos)
        return false;
    drain_pipeline();
    for (auto& hs : penalty_hist_.state)  // the device history holds the dropped tokens
        if (hs.req_id == req.id)
            hs.synced = -1;
    stop_.phrase_rewind(req, *pos, stream);
    return *pos > 0;  // position 0 was resampled in place: the caller goes on with the new token
}

// Riders: each one's single row is its sequence's last row. Sampled and delivered by the decode path
// (per-request sampler, penalty histories, stop logic, streaming), so a mixed step is
// indistinguishable from prefill followed by decode.
void DecodeStep::deliver_riders(InferenceState& state, std::vector<std::shared_ptr<Request>>& riders,
                                const Tensor& logits, cudaStream_t stream) {
    auto tokens = sample_decode_rows_(state, riders, logits, stream);
    // No async-loop launch from here: the loop would hold the engine on
    // one decoder for a burst while the prompts this step is for wait.
    step_decode_process_outputs(riders, tokens, Tensor(), /*needs_logprobs=*/false,
                                /*needs_constrained=*/false, stream, /*allow_loop=*/false);
}

}  // namespace imp
