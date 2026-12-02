// Pipelined batched decode, host half: one decode step kept in flight so host bookkeeping and SSE
// delivery overlap GPU compute. State and device half: decode_graph/decode_graph_runner.h.

#include "runtime/engine.h"
#include "runtime/engine_internal.h"
#include "runtime/config.h"
#include "memory/buffer.h"
#include "runtime/batch.h"
#include "compute/mtp_forward.h"
#include "compute/dispatch_record.h"
#include "memory/kv_cache.h"
#include "compute/sampling.h"
#include "core/logging.h"

#include <climits>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <chrono>
#include <vector>
#include <utility>

namespace imp {

using engine_internal::compute_step_seed;

// Pipelined batched decode (DecodeGraphRunner::BatchedPipeline): one step in flight.
//
// Step N+1 is enqueued (device token chain feeding step N's sampled tokens as
// input ids, forward-graph replay, per-row sampler enqueue into the OTHER
// parity half) BEFORE step N's tokens are read back; the host then
// event-waits only on step N's gather, overlapping bookkeeping and SSE
// delivery with the GPU's work on N+1.
//
// Scope (v1): every row async-sampleable (greedy or top-k<=SAMPLE_MAX_TOP_K/
// top-p; min_p/typical_p fine); penalties allowed (device-side history), DRY
// excluded (host-side token array); no constraints/logprobs/mirostat/
// logit_bias, no SSM/SWA/StreamingLLM/residual-KV, CUDA graphs on. Anything
// else uses the per-step path unchanged.
//
// Known semantics deltas vs the per-step path:
//  - host state lags the in-flight step by one token: think-budget forcing
//    and stop-string detection fire one step later (KV stays consistent; the
//    row's release is deferred);
//  - a stopped row still has step N+1 computed; its token is discarded and
//    its KV blocks freed only after that step completes (deferred_release).

bool Engine::pipeline_enqueue_next_(int parity, cudaStream_t stream) {
    auto& bd = graph_.pipe();
    const int n = bd.n;
    if (n <= 0 || bd.graph_idx < 0)
        return false;
    // KV pre-booking, history positions, advance kernel, forward replay.
    if (!graph_.chain_forward(parity, decode_graph_pool_[bd.graph_idx],
                              last_decode_max_ctx_per_graph_[bd.graph_idx], stream))
        return false;
    // The chained step's input is the in-flight token, one past the host-visible context.
    spec_.mtp().carry_rows(bd.rows, 1, stream);

    executor_->set_sample_parity(parity);
    Tensor logits = executor_->get_logits_view(n);
    for (int i = 0; i < n; ++i) {
        // Per-row sampling state for a CHAINED step (seed one step ahead of the host-visible
        // output count; penalties read the device-side history including the in-flight token).
        InferenceState per = bd.base_state;
        stop_.fill_sampling_params(*bd.rows[i], per);
        graph_.finish_row_state(*bd.rows[i], i, per, stop_.vocab().think_end_id,
                                stop_.vocab().think_newline_id);
        Tensor seq_logits = logits.slice(i, i + 1);
        if (!executor_->sample_single_from_logits_async(seq_logits, per, i, stream)) {
            // Statically unreachable (eligibility excludes every decline
            // mode); abandoning the half-enqueued step is safe (see above).
            IMP_LOG_ERROR("decode-pipeline: unexpected sampler decline (row %d) — not chaining", i);
            return false;
        }
    }
    return executor_->gather_sampled_tokens_async(n, stream);
}

bool Engine::pipeline_enter_(std::vector<std::shared_ptr<Request>>& rows, const GPUBatch& gpu_batch,
                             int graph_idx, const InferenceState& state, const Tensor& logits,
                             cudaStream_t stream, std::vector<int32_t>& tokens_out) {
    const int n = static_cast<int>(rows.size());
    auto& bd = graph_.pipe();
    // Penalty rows need device-side history BEFORE any sampler runs, or the
    // entry pass samples unpenalized. Falls back to the legacy path (per-row
    // d_penalty_tokens_ upload) if staging is unavailable or history won't fit.
    if (!graph_.staging_ensure())
        return false;
    for (const auto& req : rows) {
        if (static_cast<int>(req->output_tokens.size()) + 2 > graph_.hist_stride())
            return false;
    }
    executor_->set_sample_parity(0);
    for (int i = 0; i < n; ++i) {
        auto& req = rows[i];
        InferenceState per = state;
        stop_.fill_sampling_params(*req, per);
        req->pipe_inflight_force = per.force_token;  // the entry step is the first in-flight one
        per.seed = compute_step_seed(*req);
        per.penalty_tokens = nullptr;
        per.n_penalty_tokens = 0;
        per.host_penalty_tokens = nullptr;
        const bool needs_pen = (req->repetition_penalty != 1.0f || req->frequency_penalty != 0.0f ||
                                req->presence_penalty != 0.0f);
        const int count = static_cast<int>(req->output_tokens.size());
        if (needs_pen && count > 0) {
            // Seeds device history with host-known tokens (advance-kernel
            // keeps it current on chained steps). Async H2D from the
            // pageable vector is safe: the gather event below syncs before
            // process_outputs can grow it.
            int32_t* row_hist = graph_.hist_row(i);
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(row_hist, req->output_tokens.data(), count * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, stream));
            per.penalty_tokens = row_hist;
            per.n_penalty_tokens = count;
        }
        per.schema_constrainer = nullptr;
        per.json_constrainer = nullptr;
        per.regex_constrainer = nullptr;
        per.grammar_constrainer = nullptr;
        per.n_sequences = 1;
        Tensor seq_logits = logits.slice(i, i + 1);
        if (!executor_->sample_single_from_logits_async(seq_logits, per, i, stream)) {
            // Statically unreachable; the already-applied row filters are
            // idempotent under the eligibility gates, so the legacy collect
            // path can safely re-run every row.
            return false;
        }
    }
    if (!executor_->gather_sampled_tokens_async(n, stream)) {
        const int32_t* toks = executor_->collect_sampled_tokens(n, stream);
        if (!toks)
            return false;
        tokens_out.assign(toks, toks + n);
        return true;
    }

    // Chain step N+1 while step N's gather is in flight.
    bd.rows = rows;
    bd.n = n;
    bd.graph_idx = graph_idx;
    bd.gpu = gpu_batch;
    bd.base_state = state;
    bd.base_state.h_seq_ids = nullptr;  // points at this step's rows, stale for the next
    bd.parity = 0;
    bd.in_flight = false;
    bd.steps_since_spec_yield = 0;
    if (pipeline_enqueue_next_(1, stream)) {
        bd.in_flight = true;
        bd.parity = 1;
    } else {
        // A partially attempted chain may have left the executor on the
        // other parity half — every non-pipelined caller expects parity 0.
        executor_->set_sample_parity(0);
        bd.rows.clear();
        bd.n = 0;
    }

    const int32_t* toks = executor_->wait_gathered_tokens(0);
    if (!toks) {
        // No event support — should not happen past sample_pipeline_ready.
        abandon_decode_pipeline();
        return false;
    }
    tokens_out.assign(toks, toks + n);
    return true;
}

void Engine::step_decode_pipeline_(cudaStream_t stream) {
    auto& bd = graph_.pipe();
    auto& db = sched_decode_batch_;
    // Continues only with the EXACT same composition and order (any
    // join/leave/cancel changes the set), while the static gates still hold;
    // applies the same max_batch_size cap as the per-step path.
    size_t eff = db.size();
    const int max_bs_cap = runtime_config_.runtime.max_batch_size;
    if (max_bs_cap > 0 && eff > static_cast<size_t>(max_bs_cap))
        eff = static_cast<size_t>(max_bs_cap);
    bool cont = sched_prefill_batch_.empty() && eff == bd.rows.size();
    if (cont) {
        for (size_t i = 0; i < eff; ++i) {
            if (db[i].get() != bd.rows[i].get()) {
                cont = false;
                break;
            }
        }
    }
    if (cont) {
        for (const auto& r : bd.rows) {
            if (r->status != RequestStatus::DECODING) {
                cont = false;
                break;
            }
        }
    }
    if (cont)
        cont = graph_.batch_eligible(bd.rows);

    // #1003: yields the chain periodically so the plain path's round-robin
    // spec verify gets a turn (otherwise batch>1 speculation never fires).
    // Fields-only candidate check; draft-depth economics run in the RR
    // branch, and the chain re-engages next step via the plain-path entry.
    // Widened like the RR branch itself (engine_scheduler.cpp): checks
    // whether ANY drafter can feed the verify step, not just
    // `speculative.ngram` (dense model + mtp_k=2 + ngram=false is valid).
    // The decode pipeline is always on, so this gate, not the RR
    // branch, decides whether batch>1 speculation happens at all.
    // speculative.mtp_batch_verify hands the step back the same way when the bound rows can verify together.
    if (cont && pipeline_yields_(bd.rows))
        cont = false;

    const int next_parity = bd.parity ^ 1;
    const bool chained = cont && pipeline_enqueue_next_(next_parity, stream);

    // Collect + process the in-flight step (event wait ≈ 0 in steady state —
    // it finished while the host was in the scheduler/server since last step).
    pipeline_collect_process_(stream);

    if (chained) {
        bd.parity = next_parity;
        // If every row just finished, the scheduler goes idle and nothing
        // would ever collect the chained step — drain it now (its tokens are
        // all for FINISHED rows and get discarded).
        bool any_decoding = false;
        for (const auto& r : bd.rows) {
            if (r->status == RequestStatus::DECODING) {
                any_decoding = true;
                break;
            }
        }
        if (!any_decoding)
            drain_decode_pipeline();
    } else {
        // Pipeline ends. If a chained enqueue was attempted and partially
        // enqueued (advance kernel / replay), that work may still reference
        // the deferred rows' KV — order the release behind it.
        if (cont)
            IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
        bd.in_flight = false;
        for (auto& r : bd.rows)
            r->pipe_inflight_force = -1;  // the per-step path sees every token it forced
        pipeline_run_deferred_releases_();
        executor_->set_sample_parity(0);
        bd.rows.clear();
        bd.n = 0;
    }
}

void Engine::pipeline_collect_process_(cudaStream_t stream) {
    auto& bd = graph_.pipe();
    (void)stream;
    const int32_t* toks = executor_->wait_gathered_tokens(bd.parity);
    if (!toks)
        return;
    for (int i = 0; i < bd.n; ++i) {
        auto& req = bd.rows[i];
        if (req->status != RequestStatus::DECODING)
            continue;  // finished/cancelled while this step was in flight — discard
        const int32_t next_token = toks[i];
        req->output_tokens.push_back(next_token);
        stop_.track_think_state(*req, next_token);
        if (stop_.should_stop(*req, next_token) ||
            static_cast<int>(req->output_tokens.size()) >= req->max_tokens) {
            // The successor step (if chained) still writes this row's next
            // KV slot — defer the release until no step references it.
            req->status = RequestStatus::FINISHED;
            req->release_pending = true;
            bd.deferred_release.push_back(req);
        }
        kv_manager_->touch(req->id);
    }
}

void Engine::pipeline_run_deferred_releases_() {
    auto& bd = graph_.pipe();
    // The chained step forwarded each row's final token: KV row and recurrent
    // state cover it, so the finish-time hashes and the transcript snapshot
    // must too (finish_request_release_ reads this flag).
    bd.draining_release = true;
    for (auto& req : bd.deferred_release) {
        finish_request_release_(req);
        req->release_pending = false;  // the server delivers the finish from here
    }
    bd.draining_release = false;
    bd.deferred_release.clear();
}

void Engine::drain_decode_pipeline() {
    auto& bd = graph_.pipe();
    if (bd.in_flight) {
        pipeline_collect_process_(decode_stream());
        bd.in_flight = false;
        for (auto& r : bd.rows)
            r->pipe_inflight_force = -1;
    }
    pipeline_run_deferred_releases_();
    if (executor_)
        executor_->set_sample_parity(0);
    bd.rows.clear();
    bd.n = 0;
}

void Engine::abandon_decode_pipeline() {
    auto& bd = graph_.pipe();
    // Exception/teardown path: never wait on the device here.
    bd.in_flight = false;
    for (auto& r : bd.rows)
        r->pipe_inflight_force = -1;
    pipeline_run_deferred_releases_();
    if (executor_)
        executor_->set_sample_parity(0);
    bd.rows.clear();
    bd.n = 0;
}

}  // namespace imp
