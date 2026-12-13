// Pipelined batched decode (B-172 step 6): eligibility, mapped-pinned staging, KV pre-booking and
// the chained forward (device half); entry, chaining and collect (host half). The deferred release
// (finish_request_release_) is Engine glue in engine_decode_pipeline.cpp.

#include "runtime/decode_graph/decode_graph_runner.h"

#include "core/config/diagnostics.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "compute/sampling.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/layer_offload.h"
#include "model/model.h"
#include "runtime/config.h"
#include "runtime/engine_internal.h"
#include "runtime/lora/lora_rows_bind.h"
#include "runtime/request.h"
#include "runtime/spec/spec_decoder.h"
#include "runtime/stop/stop_and_snapshot.h"
#include "runtime/stop_mask.h"

#include <algorithm>

namespace imp {

using engine_internal::compute_step_seed;

namespace {
inline int pipeline_bucket_pow2(int x) {
    if (x <= 1)
        return 1;
    int b = 1;
    while (b < x)
        b <<= 1;
    return b;
}
}  // namespace

bool DecodeGraphRunner::row_eligible(const Request& r) const {
    // rep/freq/presence penalties ARE supported (device-side history: the
    // server takes the model's repetition_penalty (1.05 on Gemma-4 channel models), so a serving row
    // carries them). DRY needs the host-side token array: excluded.
    if ((r.lane_needs_now() & lane_refuses::kPipelineRow) != 0 || r.constraints)
        return false;
    // Qwen4-35B-A3B T 0.7: 27 of 80 replies ran on past "3" ("3<tool_call>..."): the answer token's successor
    // drew with <|im_end|> still banned (stop_mask.h).
    if (stop_grace_pending(r))
        return false;
    const bool greedy = (r.temperature <= 0.0f || r.top_k == 1);
    if (!greedy) {
        const int vocab = svc_.model ? svc_.model->config_.vocab_size : 0;
        const int top_k = r.top_k > 0 ? r.top_k : 50;
        const int eff_top_k = (top_k <= 0 || top_k > vocab) ? vocab : top_k;
        if (eff_top_k > SAMPLE_MAX_TOP_K)
            return false;  // CUB regime syncs internally: not enqueue-only
    }
    return true;
}

bool DecodeGraphRunner::batch_eligible(const std::vector<std::shared_ptr<Request>>& rows) const {
    const int n = static_cast<int>(rows.size());
    if (n < 1 || n > kMaxGraphPoolSize)
        return false;
    // One row runs the conditional graph loop; a PLE n-gram model is loop_blocked and stepped one synced
    // graph per token instead (Qwen4-35B-A3B 3438 -> 3421 us per step pipelined). Gemma-4 (loop + n-gram
    // spec) read 3449 -> 3454 us pipelined at one row: it stays out.
    if (n == 1 && svc_.model->ngram_table() == nullptr)
        return false;
    if (!svc_.rt.cuda_graphs || svc_.rc.diagnostics->profile)
        return false;
    if (!svc_.decode_batch_pool.is_allocated())
        return false;
    if (svc_.offload_mgr)
        return false;
    // Recurrent hybrids pipeline too: on the batched GDN path (per-step slot table, deferred finish
    // release, transcript snapshot keyed with the final token) six alternating pairs at 32 streams
    // measured +1.4 % median, reversing the #975/#1750 verdict of the older per-step hybrid step.
    // PLE: step N+1 needs step N's token for its n-gram rows; only the device gather (rows and the
    // advancing context inside the forward graph) has it without a host round trip.
    if (svc_.model->ngram_table() != nullptr && !svc_.executor->layer_extras().ple_device_live())
        return false;
    if (svc_.swa_sizing_active || svc_.rt.streaming_kv)
        return false;
    if (!svc_.executor->sampler().sample_pipeline_ready())
        return false;
    for (const auto& r : rows)
        if (!row_eligible(*r))
            return false;
    return true;
}

// Same logging blind spot the prefill-graph gates had (#1646): seven silent
// conditions gate the pipeline, so a non-pipelining model looks identical to
// one that pipelines. Logged once per model load, at the first batch that
// reaches this check.
void DecodeGraphRunner::log_gate_once(const std::vector<std::shared_ptr<Request>>& rows) const {
    static LogOnce logged;
    if (!logged.first())
        return;
    bool rows_ok = true;
    for (const auto& r : rows)
        if (!row_eligible(*r)) {
            rows_ok = false;
            break;
        }
    IMP_LOG_INFO(
        "decode-pipeline: not entering — n=%d graphs=%d profile=%d pool=%d offload=%d "
        "ple=%d swa=%d streaming_kv=%d sampler_ready=%d rows_ok=%d",
        (int)rows.size(), (int)svc_.rt.cuda_graphs, (int)svc_.rc.diagnostics->profile,
        (int)svc_.decode_batch_pool.is_allocated(), (int)(svc_.offload_mgr != nullptr),
        (int)(svc_.model->ngram_table() != nullptr && !svc_.executor->layer_extras().ple_device_live()),
        (int)svc_.swa_sizing_active, (int)svc_.rt.streaming_kv,
        (int)svc_.executor->sampler().sample_pipeline_ready(), (int)rows_ok);
}

void DecodeGraphRunner::finish_row_state(Request& req, int row_idx, InferenceState& per, int32_t think_end_id,
                                         int32_t think_newline_id) const {
    // fill_sampling_params decided the think-budget force from output_tokens, which
    // lacks the in-flight step's token. If that token was itself forced, advance the
    // "\n" then "</think>" sequence by one instead of repeating it (8 of 8 rows closed
    // twice at 103/104 on Qwen3.8-27B, 2026-09-15).
    if (think_end_id >= 0 && req.pipe_inflight_force == think_end_id)
        per.force_token = -1;
    else if (think_newline_id >= 0 && req.pipe_inflight_force == think_newline_id &&
             per.force_token == think_newline_id)
        per.force_token = think_end_id;
    req.pipe_inflight_force = per.force_token;
    // The chained step samples one output AHEAD of the host-visible count:
    // match the seed the eager path would compute after processing the
    // in-flight step (compute_step_seed = base + output count).
    per.seed = compute_step_seed(req) + 1;
    per.penalty_tokens = nullptr;
    per.n_penalty_tokens = 0;
    per.host_penalty_tokens = nullptr;
    // Penalty rows read the per-row device history: tokens are uploaded at
    // entry, the advance kernel appends the in-flight token at `count`, so
    // the chained step penalizes count+1 tokens (matching the eager path).
    const bool needs_pen = (req.repetition_penalty != 1.0f || req.frequency_penalty != 0.0f ||
                            req.presence_penalty != 0.0f);
    if (needs_pen && d_pipe_hist_) {
        per.penalty_tokens = hist_row(row_idx);
        per.n_penalty_tokens = static_cast<int>(req.output_tokens.size()) + 1;
    }
    per.schema_constrainer = nullptr;
    per.json_constrainer = nullptr;
    per.regex_constrainer = nullptr;
    per.grammar_constrainer = nullptr;
    per.n_sequences = 1;
}

bool DecodeGraphRunner::staging_ensure() {
    if (bt_patch_cap_ == 0) {
        // Lazy mapped-pinned staging: at most one appended block per row per
        // step, so kMaxGraphPoolSize entries per parity set cover any batch.
        // Output-token history (penalty rows) sizes to the model context
        // (KV-bounded), capped.
        const int msl = svc_.model ? svc_.model->config().max_seq_len : 0;
        pipe_hist_stride_ = std::max(1024, std::min(msl > 0 ? msl : 32768, 65536));
        bool ok = true;
        // T5b, mapped: PinnedBuffer::device() IS the cudaHostGetDevicePointer
        // result, so the three separate lookups are gone with the three allocs
        // (memory/host_pinned.h).
        auto pin_mapped = [](PinnedBuffer& b, int** d_out, size_t bytes) {
            b = PinnedBuffer::acquire(cuda_host_pinned_allocator(), bytes, HostPinnedKind::Mapped);
            if (b.empty())
                return false;
            *d_out = b.device_as<int>();
            return true;
        };
        for (int p = 0; p < 2 && ok; ++p) {
            const size_t patch_bytes = kMaxGraphPoolSize * sizeof(int);
            ok = pin_mapped(h_bt_patch_off_[p], &d_bt_patch_off_[p], patch_bytes) &&
                 pin_mapped(h_bt_patch_val_[p], &d_bt_patch_val_[p], patch_bytes) &&
                 pin_mapped(h_hist_pos_[p], &d_hist_pos_[p], patch_bytes);
        }
        if (ok) {
            d_pipe_hist_ = VramOwned<int32_t>(svc_.vram,
                                              static_cast<size_t>(kMaxGraphPoolSize) * pipe_hist_stride_,
                                              "pipe_hist");
            ok = static_cast<bool>(d_pipe_hist_);
        }
        if (!ok) {
            for (int p = 0; p < 2; ++p) {
                h_bt_patch_off_[p].reset();
                h_bt_patch_val_[p].reset();
                h_hist_pos_[p].reset();
                d_bt_patch_off_[p] = d_bt_patch_val_[p] = d_hist_pos_[p] = nullptr;
            }
            d_pipe_hist_.reset();
            bt_patch_cap_ = -1;  // don't retry every step
            return false;
        }
        bt_patch_cap_ = kMaxGraphPoolSize;
    }
    return bt_patch_cap_ > 0;
}

int DecodeGraphRunner::prebook_kv_(int parity) {
    const int kv_bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
    const int stride = svc_.decode_batch_pool.max_blocks_per_seq();
    if (!staging_ensure())
        return -1;

    int n_patches = 0;
    for (int i = 0; i < pipe_.n; ++i) {
        auto& req = pipe_.rows[i];
        const int target_ctx = req->context_len() + 1;
        const int blocks_needed = (target_ctx + kv_bs - 1) / kv_bs;
        const auto& bt = svc_.kv_manager->block_table(req->id);
        const int have = static_cast<int>(bt.size());
        if (blocks_needed > have) {
            if (blocks_needed > stride)
                return -1;  // batch-pool stride exhausted: per-step path re-pads
            const int nb = svc_.kv_manager->append_block(req->id);
            if (nb < 0)
                return -1;  // KV exhausted: per-step path handles reject/streaming
            h_bt_patch_off_[parity].as<int>()[n_patches] = (i * stride) + have;
            h_bt_patch_val_[parity].as<int>()[n_patches] = nb;
            ++n_patches;
        }
    }
    return n_patches;
}

bool DecodeGraphRunner::chain_forward(int parity, CudaGraphRunner& runner, int captured_max_ctx,
                                      cudaStream_t stream) {
    const int n = pipe_.n;
    if (!runner.is_ready())
        return false;
    // #948 guard: the captured decode-attention launch topology covers the
    // pow2 context bucket of the capture: never chain past it (the per-step
    // path re-derives the graph at the boundary).
    int next_max_ctx = 0;
    for (const auto& r : pipe_.rows)
        next_max_ctx = std::max(next_max_ctx, r->context_len() + 1);
    if (pipeline_bucket_pow2(next_max_ctx) > captured_max_ctx)
        return false;

    const int n_patches = prebook_kv_(parity);
    if (n_patches < 0)
        return false;

    // Per-row history append positions (= host-visible output count; the
    // in-flight token lands there). Capacity check: a row whose history
    // would outgrow the stride drains to the per-step path.
    for (int i = 0; i < n; ++i) {
        const int count = static_cast<int>(pipe_.rows[i]->output_tokens.size());
        if (count + 2 > pipe_hist_stride_)
            return false;
        h_hist_pos_[parity].as<int>()[i] = count;
    }

    // decode_pipeline_advance: feeds the IN-FLIGHT step's sampled tokens
    // (other parity's slots) as this step's input ids, bumps positions/
    // context lens, appends the per-row history, scatters freshly appended
    // block ids. Stream-ordered after the in-flight step's samplers, before
    // this step's forward.
    decode_pipeline_advance({.n_rows = n,
                             .slot_tokens = svc_.executor->sampler().sample_slot_base(parity ^ 1),
                             .slot_stride_bytes = SAMPLE_SCRATCH_BYTES,
                             .d_token_ids = pipe_.gpu.d_token_ids,
                             .d_positions = pipe_.gpu.d_positions,
                             .d_context_lens = pipe_.gpu.d_context_lens,
                             .d_block_tables = pipe_.gpu.d_block_tables,
                             .n_patches = n_patches,
                             .d_patch_offsets = d_bt_patch_off_[parity],
                             .d_patch_values = d_bt_patch_val_[parity],
                             .d_hist_base = d_pipe_hist_.get(),
                             .hist_stride = pipe_hist_stride_,
                             .d_hist_pos = d_hist_pos_[parity],
                             .stream = stream});
    lora_bind_rows(*svc_.executor, pipe_.rows, {},
                   stream);  // mixed-adapter rows; unchanged = no copy (row 129)
    // false: abandoned chained forward is safe, the per-step path
    // re-uploads batch state and rewrites the same KV slot
    return runner.replay_only(stream);
}

void DecodeGraphRunner::free_pipeline_staging() {
    for (int p = 0; p < 2; ++p) {
        // T5b owners release themselves; the d_* mirrors are views into them, so
        // they only need nulling (memory/host_pinned.h).
        h_bt_patch_off_[p].reset();
        h_bt_patch_val_[p].reset();
        h_hist_pos_[p].reset();
        d_bt_patch_off_[p] = nullptr;
        d_bt_patch_val_[p] = nullptr;
        d_hist_pos_[p] = nullptr;
    }
    d_pipe_hist_.reset();
}

// Host half: one step kept in flight so host bookkeeping and SSE delivery overlap GPU compute.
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

bool DecodeGraphRunner::enqueue_next(int parity, CudaGraphRunner& runner, int captured_max_ctx,
                                     cudaStream_t stream) {
    auto& bd = pipe_;
    const int n = bd.n;
    if (n <= 0 || bd.graph_idx < 0)
        return false;
    // KV pre-booking, history positions, advance kernel, forward replay.
    if (!chain_forward(parity, runner, captured_max_ctx, stream))
        return false;
    // The chained step's input is the in-flight token, one past the host-visible context.
    spec_.mtp().carry_rows(bd.rows, 1, stream);
    spec_.dspark_stash_row(bd.rows, 1, stream);

    auto& ex = *svc_.executor;
    ex.sampler().set_sample_parity(parity);
    Tensor logits = ex.get_logits_view(n);
    for (int i = 0; i < n; ++i) {
        // Per-row sampling state for a CHAINED step (seed one step ahead of the host-visible
        // output count; penalties read the device-side history including the in-flight token).
        InferenceState per = bd.base_state;
        stop_.fill_sampling_params(*bd.rows[i], per);
        finish_row_state(*bd.rows[i], i, per, stop_.vocab().think_end_id, stop_.vocab().think_newline_id);
        Tensor seq_logits = logits.slice(i, i + 1);
        if (!ex.sampler().sample_single_from_logits_async(seq_logits, per, i, stream)) {
            // Statically unreachable (eligibility excludes every decline
            // mode); abandoning the half-enqueued step is safe (see above).
            IMP_LOG_ERROR("decode-pipeline: unexpected sampler decline (row %d) — not chaining", i);
            return false;
        }
    }
    return ex.sampler().gather_sampled_tokens_async(n, stream);
}

bool DecodeGraphRunner::enter(std::vector<std::shared_ptr<Request>>& rows, const GPUBatch& gpu_batch,
                              int graph_idx, CudaGraphRunner& runner, int captured_max_ctx,
                              const InferenceState& state, const Tensor& logits, cudaStream_t stream,
                              std::vector<int32_t>& tokens_out) {
    const int n = static_cast<int>(rows.size());
    auto& bd = pipe_;
    auto& ex = *svc_.executor;
    // Penalty rows need device-side history BEFORE any sampler runs, or the
    // entry pass samples unpenalized. Falls back to the legacy path (per-row
    // d_penalty_tokens_ upload) if staging is unavailable or history won't fit.
    if (!staging_ensure())
        return false;
    for (const auto& req : rows) {
        if (static_cast<int>(req->output_tokens.size()) + 2 > hist_stride())
            return false;
    }
    ex.sampler().set_sample_parity(0);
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
            int32_t* row_hist = hist_row(i);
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
        if (!ex.sampler().sample_single_from_logits_async(seq_logits, per, i, stream)) {
            // Statically unreachable; the already-applied row filters are
            // idempotent under the eligibility gates, so the legacy collect
            // path can safely re-run every row.
            return false;
        }
    }
    if (!ex.sampler().gather_sampled_tokens_async(n, stream)) {
        const int32_t* toks = ex.sampler().collect_sampled_tokens(n, stream);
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
    if (enqueue_next(1, runner, captured_max_ctx, stream)) {
        bd.in_flight = true;
        bd.parity = 1;
    } else {
        // A partially attempted chain may have left the executor on the
        // other parity half — every non-pipelined caller expects parity 0.
        ex.sampler().set_sample_parity(0);
        bd.rows.clear();
        bd.n = 0;
    }

    const int32_t* toks = ex.sampler().wait_gathered_tokens(0);
    if (!toks) {
        // No event support — should not happen past sample_pipeline_ready. Abandon the chain
        // (DecodeStep::abandon_pipeline minus the release: entry runs with nothing in flight, so
        // deferred_release is empty; every chain end released it).
        stop_chain();
        clear_chain();
        return false;
    }
    tokens_out.assign(toks, toks + n);
    return true;
}

bool DecodeGraphRunner::chain_continues(const std::vector<std::shared_ptr<Request>>& decode_batch,
                                        bool prefill_empty) const {
    const auto& bd = pipe_;
    // Applies the same max_batch_size cap as the per-step path.
    size_t eff = decode_batch.size();
    const int max_bs_cap = svc_.rc.runtime.max_batch_size;
    if (max_bs_cap > 0 && eff > static_cast<size_t>(max_bs_cap))
        eff = static_cast<size_t>(max_bs_cap);
    if (!prefill_empty || eff != bd.rows.size())
        return false;
    for (size_t i = 0; i < eff; ++i) {
        if (decode_batch[i].get() != bd.rows[i].get())
            return false;
    }
    for (const auto& r : bd.rows) {
        if (r->status != RequestStatus::DECODING)
            return false;
    }
    return batch_eligible(bd.rows);
}

void DecodeGraphRunner::collect_in_flight() {
    auto& bd = pipe_;
    const int32_t* toks = svc_.executor->sampler().wait_gathered_tokens(bd.parity);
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
        svc_.kv_manager->touch(req->id);
    }
}

bool DecodeGraphRunner::any_row_decoding() const {
    for (const auto& r : pipe_.rows) {
        if (r->status == RequestStatus::DECODING)
            return true;
    }
    return false;
}

void DecodeGraphRunner::stop_chain() {
    pipe_.in_flight = false;
    for (auto& r : pipe_.rows)
        r->pipe_inflight_force = -1;
}

void DecodeGraphRunner::clear_chain() {
    if (svc_.executor)
        svc_.executor->sampler().set_sample_parity(0);
    pipe_.rows.clear();
    pipe_.n = 0;
}

}  // namespace imp
