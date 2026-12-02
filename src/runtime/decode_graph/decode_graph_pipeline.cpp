// Pipelined batched decode, device half (B-172 step 6): eligibility, mapped-pinned staging, KV
// pre-booking and the chained forward. The host half (entry, collect, deferred release) is Engine
// glue in engine_decode_pipeline.cpp.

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
#include "runtime/request.h"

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
    if (n < 2 || n > kMaxGraphPoolSize)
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
    // PLE: step N+1 needs step N's token on the host for its n-gram rows.
    if (svc_.model->ngram_table() != nullptr)
        return false;
    if (svc_.swa_sizing_active || svc_.rt.streaming_kv)
        return false;
    if (!svc_.executor->sample_pipeline_ready())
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
        (int)(svc_.model->ngram_table() != nullptr), (int)svc_.swa_sizing_active, (int)svc_.rt.streaming_kv,
        (int)svc_.executor->sample_pipeline_ready(), (int)rows_ok);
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
                             .slot_tokens = svc_.executor->sample_slot_base(parity ^ 1),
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

}  // namespace imp
