// Decode step forward (was in engine_scheduler.cpp): batch build and upload, the InferenceState, the
// per-batch-size graph pool (re-capture on block, context and recurrent-slot change), the pipelined
// entry, eager sampling.

#include "runtime/decode_step/decode_step.h"

#include "core/config/diagnostics.h"
#include "core/config/gemm.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/ssm_state.h"
#include "model/model.h"
#include "runtime/config.h"
#include "runtime/constraint_manager.h"
#include "runtime/decode_graph_ctx.h"
#include "runtime/engine_internal.h"
#include "runtime/lora/lora_rows_bind.h"
#include "runtime/output/output_capture.h"
#include "runtime/qwen3vl/mrope_binder.h"
#include "runtime/request.h"
#include "runtime/spec/mtp_drafter.h"
#include "runtime/spec/spec_decoder.h"
#include "runtime/steering/request_steering.h"
#include "runtime/stop/stop_and_snapshot.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <vector>

namespace imp {

using engine_internal::compute_step_seed;

namespace {
// gemm.lm_head_screen: a lone greedy row whose sampler only bans (from a device list) reads the screened
// head; typical_p could drop the argmax, every other filter here reads more than the top row.
bool lm_head_argmax_only_row(const InferenceState& s, const cfg::GEMM& gemm, int n_rows, bool logprobs,
                             bool constrained) {
    return gemm.lm_head_screen && n_rows == 1 && (s.temperature <= 0.0f || s.top_k == 1) && !logprobs &&
           !constrained && s.repetition_penalty == 1.0f && s.frequency_penalty == 0.0f &&
           s.presence_penalty == 0.0f && s.dry_multiplier <= 0.0f && s.n_logit_bias == 0 && s.mirostat == 0 &&
           s.typical_p >= 1.0f && s.json_constrainer == nullptr && s.schema_constrainer == nullptr &&
           s.regex_constrainer == nullptr && s.grammar_constrainer == nullptr &&
           (s.n_banned_tokens == 0 || s.n_d_banned_tokens == s.n_banned_tokens);
}

// The screened LM head bakes its ban list into the decode graph: flag, list and length key a re-capture.
void screen_recapture(const InferenceState& s, uint64_t& last_key, CudaGraphRunner& runner) {
    const uint64_t key = s.lm_head_argmax_only ? (reinterpret_cast<uintptr_t>(s.d_banned_tokens) ^
                                                  (static_cast<uint64_t>(s.n_d_banned_tokens) << 48) ^ 1u)
                                               : 0u;
    if (key == last_key)
        return;
    runner.invalidate_for_update_keep_cold();
    last_key = key;
}
}  // namespace

// Populate the InferenceState for a decode step from the uploaded GPU batch.
// Handles per-seq residual metadata (single-seq fast path vs multi-seq
// per-batch upload), sampling params, decode-step seed, penalties, recurrent
// state, and JSON/schema constrainer attach. Returns needs_logprobs so the
// caller knows whether to capture decode_logits_out for the logprobs pass.
void DecodeStep::decode_build_inference_state_(GPUBatch& gpu_batch,
                                               std::vector<std::shared_ptr<Request>>& valid_decode,
                                               int max_ctx, cudaStream_t dec_stream, InferenceState& state,
                                               bool& needs_logprobs, bool& needs_constrained) {
    state.token_ids = gpu_batch.d_token_ids;
    state.positions = gpu_batch.d_positions;
    state.n_tokens = gpu_batch.total_tokens;
    state.n_sequences = gpu_batch.n_sequences;
    h_seq_ids_.resize(valid_decode.size());
    for (size_t i = 0; i < valid_decode.size(); ++i)
        h_seq_ids_[i] = valid_decode[i]->id;
    state.h_seq_ids = h_seq_ids_.data();
    lora_bind_rows(*svc_.executor, valid_decode, {}, dec_stream);  // mixed-adapter rows (roadmap row 129)

    // Batched GDN decode: hand the recurrent kernels one slot id per sequence.
    // Only for a genuine multi-sequence decode step: a single sequence keeps
    // the pointer null and takes the path it always took.
    state.ssm_seq_slots = nullptr;
    state.ssm_n_seq = 1;
    if (svc_.ssm_state && d_ssm_seq_slots_ && gpu_batch.n_sequences > 1 &&
        gpu_batch.total_tokens == gpu_batch.n_sequences &&
        static_cast<size_t>(gpu_batch.n_sequences) <= h_ssm_seq_slots_.size()) {
        bool all_known = true;
        for (int i = 0; i < gpu_batch.n_sequences; ++i) {
            auto it = svc_.recurrent_slot_of.find(valid_decode[static_cast<size_t>(i)]->id);
            if (it == svc_.recurrent_slot_of.end()) {
                all_known = false;
                break;
            }
            h_ssm_seq_slots_[static_cast<size_t>(i)] = it->second;
        }
        // A request without a slot would read another sequence's state, so the
        // whole step falls back rather than guessing one.
        if (all_known) {
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d_ssm_seq_slots_.get(), h_ssm_seq_slots_.data(),
                                               static_cast<size_t>(gpu_batch.n_sequences) * sizeof(int),
                                               cudaMemcpyHostToDevice, dec_stream));
            state.ssm_seq_slots = d_ssm_seq_slots_.get();
            state.ssm_n_seq = gpu_batch.n_sequences;
        }
    }
    state.max_blocks_per_seq = gpu_batch.max_blocks_per_seq;
    state.kv_cache = svc_.kv_cache;
    state.block_tables = gpu_batch.d_block_tables;
    state.block_tables_swa = gpu_batch.d_block_tables_swa;
    state.context_lens = gpu_batch.d_context_lens;
    state.max_context_len = max_ctx;
    state.is_prefill = false;
    mrope_.bind_decode(state, valid_decode, dec_stream);
    stop_.fill_sampling_params(*valid_decode[0], state);

    // Derive per-step seed: mix request seed with output count so each
    // decode step gets a different random draw.  Without this, seed=-1
    // falls back to a fixed 42 on every step, producing identical RNG
    // values and causing repetition loops on long structured outputs.
    state.seed = compute_step_seed(*valid_decode[0]);

    // Penalties (single-sequence only)
    if (gpu_batch.n_sequences == 1) {
        stop_.upload_penalties(*valid_decode[0], state, dec_stream);
    }

    // Recurrent state
    (void)stop_.fill_recurrent_state(*valid_decode[0], state, false, dec_stream);  // reset=false cannot fail

    // Check if any request needs logprobs or constrained mode
    // ONE flag for "this batch is driven by a host-side constraint FSM":
    // every consumer only asks for the disjunction anyway, and a new
    // constrainer added to only one of several checks (regex, #1091) could
    // silently miss the constrained pipeline and stay on the eager path.
    needs_logprobs = false;
    needs_constrained = false;
    for (const auto& r : valid_decode) {
        if (r->logprobs)
            needs_logprobs = true;
        if ((r->lane_needs_now() & lane_need::kConstrained) != 0)
            needs_constrained = true;
    }

    // Schema/JSON constraints for decode. Lazily create the per-request
    // manager if needed (decode might be the first step with json_mode).
    // The single-sequence state carries the request's constrainers (the
    // graph-loop / constrained-pipeline launch paths read them from state);
    // batched decode attaches them per row in sample_decode_rows_, so
    // constraints stay enforced at batch>1.
    for (auto& r : valid_decode)
        output_.ensure_constraints(r);
    if (valid_decode.size() == 1 && valid_decode[0]->constraints) {
        state.schema_constrainer = valid_decode[0]->constraints->schema_constrainer();
        state.json_constrainer = valid_decode[0]->constraints->json_constrainer();
        state.regex_constrainer = valid_decode[0]->constraints->regex_constrainer();
        state.grammar_constrainer = valid_decode[0]->constraints->grammar_constrainer();
    }
}

namespace {
// diagnostics.step_timing: host-side phase attribution for a batched decode
// step. The GPU-side gap profile said 143 us/token of idle sits between the
// sampler tail and the next step's first kernel; this measures WHERE the
// host spends that time. Aggregated every 256 steps at n>1.
struct StepTiming {
    double build = 0, fwd = 0, sample = 0, dist = 0, outside = 0;
    int n = 0;
    std::chrono::steady_clock::time_point last_end{};
};
StepTiming g_step_timing;

// Runs the step graph; the batch-1 graph (index 0) plans attention on its bucket, and a capture records that
// plan for the spec-verify rows.
void execute_step_graph(CudaGraphRunner& runner, cudaStream_t stream, int graph_idx, int bucket,
                        InferenceState& state, DecodeAttnPlan& step1_plan) {
    if (graph_idx == 0)
        state.max_context_len = decode_attn_capture_ctx(bucket, state.max_context_len);
    const int captures = runner.capture_count();
    (void)runner.execute(stream);  // false only without a decode fn; failures fall back to eager inside
    if (graph_idx == 0 && runner.capture_count() != captures)
        step1_plan = {.bucket = bucket, .baked_ctx = state.max_context_len};
}
}  // namespace

bool DecodeStep::decode_graph_usable_(int n_seq) const {
    if (!svc_.rt.cuda_graphs || n_seq <= 0 || n_seq > kMaxGraphPoolSize || !decode_batch_pool_.is_allocated())
        return false;
    // F16 experts: a 2+ row MoE forward reads routing on the host, its capture would throw (B-170).
    return n_seq == 1 || !svc_.executor->moe_runner().moe_batch_decode_uncapturable();
}

void DecodeStep::step_decode_forward(std::vector<std::shared_ptr<Request>>& valid_decode,
                                     cudaStream_t dec_stream) {
    const bool s_timing = svc_.rc.diagnostics->step_timing && valid_decode.size() > 1;
    std::chrono::steady_clock::time_point tp0, tp1, tp2, tp3;
    if (s_timing) {
        tp0 = std::chrono::steady_clock::now();
        if (g_step_timing.last_end.time_since_epoch().count() != 0)
            g_step_timing.outside +=
                std::chrono::duration<double, std::micro>(tp0 - g_step_timing.last_end).count();
    }
    svc_.executor->workspace().arena().resize_workspace(static_cast<int>(valid_decode.size()), dec_stream);

    // Build batched decode
    decode_builder_.reset();

    int max_ctx = 0;
    for (auto& req : valid_decode) {
        int ctx_len = req->context_len();
        max_ctx = std::max(max_ctx, ctx_len);

        int32_t last_token = req->output_tokens.empty() ? req->input_tokens.back()
                                                        : req->output_tokens.back();
        int position = ctx_len - 1;

        const auto& bt = svc_.kv_manager->block_table(req->id);
        const auto& sbt = svc_.kv_manager->swa().table(req->id);
        decode_builder_.add_decode_sequence(last_token, position, bt, ctx_len,
                                            svc_.swa_sizing_active ? std::span<const int>(sbt)
                                                                   : std::span<const int>{});
    }

    Batch batch = decode_builder_.build();

    // Upload to GPU using pre-allocated pool; gpu_private owns the buffers only without a pool.
    GPUBatch gpu_batch;
    GPUBatchOwned gpu_private;
    if (decode_batch_pool_.is_allocated()) {
        int pool_max = decode_batch_pool_.max_blocks_per_seq();
        if (batch.max_blocks_per_seq < pool_max) {
            int n_seq = batch.n_sequences;
            int old_stride = batch.max_blocks_per_seq;
            size_t needed = static_cast<size_t>(n_seq) * pool_max;
            padded_block_table_.resize(needed);
            std::memset(padded_block_table_.data(), 0, needed * sizeof(int));
            for (int s = 0; s < n_seq; s++) {
                for (int b = 0; b < old_stride; b++) {
                    padded_block_table_[(s * pool_max) + b] = batch.block_tables[(s * old_stride) + b];
                }
            }
            batch.block_tables.swap(padded_block_table_);
            // Re-pad the SWA tables at the same stride (-1 = hole, never 0).
            if (!batch.block_tables_swa.empty()) {
                padded_swa_block_table_.assign(needed, -1);
                for (int s = 0; s < n_seq; s++) {
                    for (int b = 0; b < old_stride; b++) {
                        padded_swa_block_table_[(s * pool_max) + b] =
                            batch.block_tables_swa[(s * old_stride) + b];
                    }
                }
                batch.block_tables_swa.swap(padded_swa_block_table_);
            }
            batch.max_blocks_per_seq = pool_max;
        }
        gpu_batch = decode_batch_pool_.upload_into_pool(batch, dec_stream);
    } else {
        gpu_private.upload(batch, dec_stream);
        gpu_batch = gpu_private.view();
    }

    InferenceState state;
    bool needs_logprobs = false;
    bool needs_constrained = false;
    if (s_timing)
        tp1 = std::chrono::steady_clock::now();
    decode_build_inference_state_(gpu_batch, valid_decode, max_ctx, dec_stream, state, needs_logprobs,
                                  needs_constrained);
    // Host work the forward must not contain (PLE rows, device expert cache take-over):
    // done here, so the graph pool can capture and replay the forward.
    engine_internal::prepare_decode_step(*svc_.executor, *svc_.model, valid_decode, batch, dec_stream, state);
    state.lm_head_argmax_only = lm_head_argmax_only_row(state, *svc_.rc.gemm, gpu_batch.n_sequences,
                                                        needs_logprobs, needs_constrained);

    // Per-request sampling lambda

    // Execute forward pass (piecewise CUDA Graph: forward in graph,
    // sampling always eager — per-batch-size graph pool avoids
    // re-capture when continuous batching changes batch size)
    std::vector<int32_t> tokens;
    Tensor decode_logits_out;

    const bool profiling = steering_.arm_decode(valid_decode);  // lens + SAE rows (rows 115, 116)
    int graph_idx = gpu_batch.n_sequences - 1;
    if (!profiling && decode_graph_usable_(gpu_batch.n_sequences)) {
        auto& graph_runner = decode_graph_pool_[graph_idx];

        // Pow-2 bucket the max_blocks_per_seq before comparing. The decode
        // batch pool padding already lifts batch.max_blocks_per_seq to
        // pool_max, so this rarely trips during steady-state decode; if a
        // future path bypasses the pool (e.g. spec-decode verify), pow-2
        // bucketing caps the re-capture frequency to log2(max_blocks) events
        // instead of one per 16-token boundary.
        auto bucket_pow2 = [](int x) -> int {
            if (x <= 1)
                return 1;
            int b = 1;
            while (b < x)
                b <<= 1;
            return b;
        };
        const int bucketed_max_blocks = bucket_pow2(gpu_batch.max_blocks_per_seq);
        if (bucketed_max_blocks != last_decode_max_blocks_per_graph_[graph_idx]) {
            // Topology stable across max_blocks growth (same kernels, only
            // grid dims / params differ): cudaGraphExecUpdate handles this
            // without tearing down the exec + graph mem pool.
            graph_runner.invalidate_for_update_keep_cold();
            last_decode_max_blocks_per_graph_[graph_idx] = bucketed_max_blocks;
        }
        // #948: the decode-attention LAUNCH topology derives from
        // max_context_len on the host (split-K num_splits, GQA vs split-K
        // kernel choice, scratch clamping) and is baked into the capture.
        // The max_blocks bucket above never trips (the pool pads to its
        // stride); this pow2 context bucket is the trigger that actually
        // fires as context grows. Growth-only (monotonic high-water mark):
        // replaying a large-ctx capture for a short request is safe (empty
        // split-K splits write sentinels), but the reverse dereferences a
        // stale-topology kernel (illegal memory access). cudaGraphExecUpdate
        // absorbs same-topology re-captures; a kernel-choice change
        // re-instantiates.
        // runtime.deterministic: a new request set re-captures too, else it replays the
        // previous request's high-water topology (split-K count) at its small contexts (#2182).
        const bool det = svc_.rc.runtime.deterministic;
        if (decode_graph_ctx_recapture(last_decode_max_ctx_per_graph_[graph_idx],
                                       last_decode_batch_key_per_graph_[graph_idx],
                                       decode_graph_step_ctx(graph_.step1_attn_plan, graph_idx, max_ctx, det),
                                       decode_graph_batch_key_of(valid_decode), det))
            graph_runner.invalidate_for_update_keep_cold();
        screen_recapture(state, last_screen_key_per_graph_[graph_idx], graph_runner);
        // Recurrent (SSM/GDN) state pointers are baked into the capture as
        // kernel params. A replay for a request in a DIFFERENT state slot
        // would read/write the previous sequence's state — possible whenever
        // request lifetimes overlap (the next request acquired its slot while
        // the previous one was live) and every time the hybrid decode slice
        // rotates. Same-topology re-capture via graph-exec update.
        if (svc_.ssm_state && gpu_batch.n_sequences == 1) {
            auto slot_it = svc_.recurrent_slot_of.find(valid_decode[0]->id);
            const int slot = (slot_it != svc_.recurrent_slot_of.end()) ? slot_it->second : -1;
            if (slot != decode_graph_recurrent_slot_) {
                graph_runner.invalidate_for_update_keep_cold();
                decode_graph_recurrent_slot_ = slot;
            }
        }
        // Graph captures ONLY forward_logits, sampling runs eager after
        Tensor logits_out;
        graph_runner.set_decode_fn([this, &state, &logits_out](cudaStream_t s) {
            svc_.executor->forward_logits(state, logits_out, s);
        });
        execute_step_graph(graph_runner, dec_stream, graph_idx, last_decode_max_ctx_per_graph_[graph_idx],
                           state, graph_.step1_attn_plan);
        spec_.mtp().carry_rows(valid_decode, 0,
                               dec_stream);  // before graph_.enter chains a forward over the hidden
        spec_.dspark_stash_row(valid_decode, 0, dec_stream);

        if (logits_out.data == nullptr) {
            logits_out = svc_.executor->get_logits_view(gpu_batch.n_sequences);
        }
        // Pipelined entry: gather this step's tokens via the event-based
        // split path and, when everything is graph-replayable and every row
        // async-sampleable, enqueue step N+1 (device token chain) before
        // reading step N's tokens back. Falls through to the legacy
        // synchronous collect for every non-clean case.
        bool piped = false;
        if (!needs_logprobs && !needs_constrained && graph_.batch_eligible(valid_decode)) {
            piped = graph_.enter(valid_decode, gpu_batch, graph_idx, graph_runner,
                                 last_decode_max_ctx_per_graph_[graph_idx], state, logits_out, dec_stream,
                                 tokens);
            if (!log_latch_.pipeline_entered) {
                log_latch_.pipeline_entered = true;
                IMP_LOG_INFO("decode-pipeline: first eligible batch n=%d -> %s", (int)valid_decode.size(),
                             piped ? "ENTERED" : "enter DECLINED");
            }
        } else if (valid_decode.size() >= 2) {
            graph_.log_gate_once(valid_decode);
        }
        if (s_timing)
            tp2 = std::chrono::steady_clock::now();
        // Eager sampling (handles all modes: greedy, top-k/p, penalties,
        // force_token, constraints, logprobs, mirostat)
        steering_.cfg_combine_rows(valid_decode, logits_out,
                                   dec_stream);  // guidance pairs (row 117), before sampling
        if (!piped)
            tokens = sample_decode_rows_(state, valid_decode, logits_out, dec_stream);
        if (s_timing)
            tp3 = std::chrono::steady_clock::now();
        if (needs_logprobs)
            decode_logits_out = logits_out;
    } else {
        svc_.executor->forward_logits(state, decode_logits_out, dec_stream);
        spec_.mtp().carry_rows(valid_decode, 0, dec_stream);
        spec_.dspark_stash_row(valid_decode, 0, dec_stream);
        steering_.cfg_combine_rows(valid_decode, decode_logits_out, dec_stream);
        if (s_timing)
            tp2 = std::chrono::steady_clock::now();
        tokens = sample_decode_rows_(state, valid_decode, decode_logits_out, dec_stream);
        if (s_timing)
            tp3 = std::chrono::steady_clock::now();
    }

    gpu_private.free();  // no-op on the pool path

    // MTP accuracy + per-step chain draft (spec/spec_mtp_decode.cpp): single-sequence steps only.
    spec_.mtp().track_decode(gpu_batch.n_sequences == 1 && !tokens.empty() ? valid_decode[0].get() : nullptr,
                             tokens.empty() ? -1 : tokens[0]);

    // Process outputs: logprobs extraction + token distribution
    steering_.cfg_mirror_tokens(valid_decode, tokens);  // a guidance shadow appends its owner's token
    step_decode_process_outputs(valid_decode, tokens, decode_logits_out, needs_logprobs, needs_constrained,
                                dec_stream);
    if (s_timing) {
        auto tp4 = std::chrono::steady_clock::now();
        // Both branches set tp2/tp3; eager (Inkling): "fwd" = enqueue, "sample" = the GPU wait.
        auto us = [](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
        g_step_timing.build += us(tp0, tp1);
        g_step_timing.fwd += us(tp1, tp2);
        g_step_timing.sample += us(tp2, tp3);
        g_step_timing.dist += us(tp3, tp4);
        g_step_timing.last_end = tp4;
        if (++g_step_timing.n >= 256) {
            const double inv = 1.0 / g_step_timing.n;
            IMP_LOG_INFO(
                "step-timing (n=%d, batch=%zu): build %.0f us, fwd-enqueue+wait %.0f, "
                "sample %.0f, distribute %.0f, outside-step %.0f  (per step)",
                g_step_timing.n, valid_decode.size(), g_step_timing.build * inv, g_step_timing.fwd * inv,
                g_step_timing.sample * inv, g_step_timing.dist * inv, g_step_timing.outside * inv);
            g_step_timing = {};
        }
    }
}

}  // namespace imp
