// Async conditional graph loop (B-172 step 6): launch, rearm of a parked runner, per-step harvest
// and abandon. The tables and KV pre-booking are in decode_graph_runner.cpp; the request finish is
// Engine's (resume_loop hands the request back).

#include "runtime/decode_graph/decode_graph_runner.h"

#include "core/config/diagnostics.h"
#include "core/cuda_errors.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "model/chat_template.h"
#include "model/model.h"
#include "runtime/config.h"
#include "runtime/engine_internal.h"
#include "runtime/graph_eligibility.h"
#include "runtime/lora/lora_rows_bind.h"
#include "runtime/qwen3vl/mrope_binder.h"
#include "runtime/request.h"
#include "runtime/stop/stop_and_snapshot.h"
#include "runtime/think_stop_logic.h"

#include <algorithm>
#include <chrono>
#include <thread>
#include <utility>

namespace imp {

CudaGraphConditionalRunner::Config DecodeGraphRunner::loop_config_(const Request& req, int remaining) const {
    Tokenizer* tok = svc_.model->tokenizer();
    CudaGraphConditionalRunner::Config gcfg;
    gcfg.max_steps = remaining;
    gcfg.initial_context_len = req.context_len();
    gcfg.initial_position = req.context_len() - 1;
    gcfg.eos_id = tok ? tok->eos_id() : -1;
    gcfg.stop_ids = svc_.chat_template.stop_token_ids();
    // Banned tokens (<pad>, <unk>) also stop the graph loop: ban_logits_kernel
    // sets them to -1e30 before sampling, but this catches any that leak through
    // (FP32 precision edge cases with 262K vocab) as a safety net.
    for (int32_t bid : stop_.vocab().banned_ids) {
        gcfg.stop_ids.push_back(bid);
    }
    gcfg.temperature = req.temperature;
    gcfg.top_p = req.top_p;
    gcfg.top_k = req.top_k;
    gcfg.seed = engine_internal::compute_step_seed(req);
    gcfg.ignore_eos = req.ignore_eos;
    // Penalty parameters for device-side application inside the graph loop
    gcfg.repetition_penalty = req.repetition_penalty;
    gcfg.frequency_penalty = req.frequency_penalty;
    gcfg.presence_penalty = req.presence_penalty;
    gcfg.repeat_last_n = req.repeat_last_n;
    if (req.repetition_penalty != 1.0f || req.frequency_penalty != 0.0f || req.presence_penalty != 0.0f) {
        if (!req.output_tokens.empty()) {
            gcfg.penalty_history = req.output_tokens;
        }
    }
    // Think tracking (post_decode_step_kernel, device-side): enabled whenever
    // think_end_id_ >= 0, so reasoning models use the conditional loop instead of
    // eager decode. Mirrors the eager should_stop grace window; budget is opt-in.
    const auto& vocab = stop_.vocab();
    if (vocab.think_end_id >= 0) {
        gcfg.think_start_id = vocab.think_start_id;
        gcfg.think_end_id = vocab.think_end_id;
        gcfg.initial_in_think = req.in_think_block;
        gcfg.think_grace_tokens = think_logic::kMinAnswerAfterThink;
        gcfg.token_is_whitespace = vocab.d_token_is_whitespace.get();
        gcfg.vocab_size = static_cast<int>(vocab.token_is_whitespace.size());
        if (req.think_budget > 0.0f) {
            // Device counter starts at 0 every launch; bounded bursts relaunch mid-think,
            // so the per-launch limit is the REMAINING budget (full grant per burst would
            // over-count). Same think_logic::think_limit the eager sampler enforces.
            const int full = think_logic::think_limit(req.max_tokens, req.think_budget,
                                                      svc_.rc.runtime.think_answer_reserve,
                                                      svc_.rc.runtime.think_max_tokens,
                                                      req.think_budget_tokens);
            bool thinking_now = false;
            const int used = think_logic::count_reasoning_tokens(req.output_tokens, vocab.think_start_id,
                                                                 vocab.think_end_id, req.started_in_think,
                                                                 thinking_now);
            gcfg.think_budget_limit = std::max(1, full - used);
        }
    }
    return gcfg;
}

bool DecodeGraphRunner::rearm_parked_(const std::shared_ptr<Request>& req, int32_t first_token,
                                      int step_limit, cudaStream_t stream) {
    const int ctx = req->context_len();
    if (loop_.parked_req_id != req->id || !refresh_parked_tables(*req, stream))
        return false;
    // Remaining think budget for this launch (the device counter
    // restarts at 0 per launch; see loop_config_).
    int think_limit = 0;
    const auto& vocab = stop_.vocab();
    if (req->think_budget > 0.0f && vocab.think_end_id >= 0) {
        bool thinking_now = false;
        const int used = think_logic::count_reasoning_tokens(req->output_tokens, vocab.think_start_id,
                                                             vocab.think_end_id, req->started_in_think,
                                                             thinking_now);
        think_limit = std::max(1, think_logic::think_limit(req->max_tokens, req->think_budget,
                                                           svc_.rc.runtime.think_answer_reserve,
                                                           svc_.rc.runtime.think_max_tokens,
                                                           req->think_budget_tokens) -
                                      used);
    }
    if (svc_.rc.diagnostics->spec_trace)
        IMP_LOG_INFO("[burst-launch] REARM seed=%d pos=%d ctx=%d limit=%d", (int)first_token, ctx - 1, ctx,
                     step_limit);
    if (!loop_.runner.rearm(first_token, /*position=*/ctx - 1, /*context_len=*/ctx, step_limit,
                            req->in_think_block, think_limit, req->output_tokens, stream) ||
        !loop_.runner.launch(stream))
        return false;
    loop_.req = req;
    loop_.pending_tokens.clear();
    loop_.pending_cursor = 0;
    IMP_LOG_DEBUG("AsyncGraphLoop: rearmed for %d-step burst (ctx=%d)", step_limit, ctx);
    return true;
}

bool DecodeGraphRunner::launch_loop(const std::shared_ptr<Request>& req, int32_t first_token,
                                    cudaStream_t stream, int step_limit, const LaunchInputs& in) {
    // Models with per-step host work (PLE n-gram rows from a host table, device expert
    // cache take-over from the host LRU) decode on the per-step graph pool instead.
    if (loop_blocked(*req, in.experts_on_host))
        return false;
    // Constrained requests (json_mode / json_schema / enforced tool call) can
    // NEVER run here: the loop samples device-side with no FSM mask. Guards the
    // spec-ngram burst hooks, which call this directly, bypassing step_decode (#1002).
    if (req->constraints || req->json_mode || !req->json_schema.empty() || !req->regex_pattern.empty() ||
        !req->grammar.empty() || !req->tool_constraint_tools.empty())
        return false;
    // A pending think-budget force belongs to the eager step: it emits "\n" then
    // "</think>" over two steps. Relaunching the loop between them let the device
    // sample a free token after the "\n", so the eager step forced "\n" again and the
    // block never closed (200-token single-stream reply, 663 chars of reasoning, no
    // answer, Qwen3.8-27B 2026-09-15). Covers every launch site, the burst hooks included.
    // A client end (#2420) and a Harmony opener mid-way belong to the eager step too: the device
    // loop samples freely and would run past them.
    if (stop_.think_closer_pending(*req))
        return false;

    int remaining = prepare_graph_loop(*req, in.swa_burst_cap, step_limit);
    if (remaining <= 0)
        return false;
    step_limit = burst_launch_step_limit(step_limit, remaining);
    lora_bind_uniform(*svc_.executor, *req, 1,
                      stream);  // mixed-adapter row, before rearm or capture (row 129)

    // Fast relaunch: a parked runner from a previous burst of the SAME request
    // keeps its captured graph, reseeding device state instead of recapturing
    // (full setup costs ~10-20 ms/launch). Rearm and fresh-capture share the same eager first-forward
    // semantics (#683).
    if (loop_.runner.is_setup() && loop_.parked_req_id >= 0) {
        if (rearm_parked_(req, first_token, step_limit, stream))
            return true;
        // Rearm impossible (table outgrew capacity / context past ceiling /
        // upload failure): tear down and rebuild below.
        loop_.runner.cleanup();
        release_async_block_tables();
        loop_.parked_req_id = -1;
    }

    // Fallback allocations live in `tables` until adopted below: freed on every failure exit.
    AsyncTables tables;
    if (!stage_async_tables(*req, in.agl_bt, in.agl_bt_swa, in.pool_bt_cap, tables, stream))
        return false;

    svc_.executor->workspace().arena().resize_workspace(1, stream);

    InferenceState state_template;
    state_template.kv_cache = svc_.kv_cache;
    state_template.block_tables = tables.d_bt;
    state_template.block_tables_swa = tables.d_bt_swa;
    state_template.n_sequences = 1;
    state_template.max_blocks_per_seq = tables.capacity;
    state_template.is_prefill = false;

    // Recurrent state for SSM/GDN layers: pointers are constant for
    // single-sequence decode, so they're safe to bake into the graph.
    (void)stop_.fill_recurrent_state(*req, state_template, /*reset=*/false,
                                     stream);  // reset=false cannot fail
    mrope_.bind_single(state_template, *req);

    // Upload banned tokens to device for graph-captured logit masking
    if (const int32_t* d_banned = stop_.banned_tokens_device(stream)) {
        state_template.d_banned_tokens = const_cast<int32_t*>(d_banned);
        state_template.n_d_banned_tokens = static_cast<int>(stop_.vocab().banned_ids.size());
    }
    // Stop mask id list; the runner supplies the per-step flag (cuda_graph.cu).
    if (const int32_t* d_mask = stop_.vocab().stop_mask.device(svc_.vram, stream)) {
        state_template.d_stop_mask_tokens = d_mask;
        state_template.n_d_stop_mask_tokens = stop_.vocab().stop_mask.n();
    }

    if (svc_.rc.diagnostics->spec_trace)
        IMP_LOG_INFO("[burst-launch] FRESH seed=%d ctx=%d limit=%d remaining=%d", (int)first_token,
                     req->context_len(), step_limit, remaining);
    // Captures a ceiling for the WHOLE generation, not this burst (#1647):
    // rearm() refuses once context_len + step_limit exceeds initial_context_len
    // + max_steps. Only when step_limit > 0; with step_limit == 0 the KV blocks are reserved per burst
    // already, so no extra ceiling is needed.
    int capture_steps = remaining;
    if (step_limit > 0) {
        int span = req->max_tokens - static_cast<int>(req->output_tokens.size());
        if (svc_.rt.max_seq_len > 0)
            span = std::min(span, svc_.rt.max_seq_len - req->context_len());
        capture_steps = std::max(remaining, span);
    }
    auto gcfg = loop_config_(*req, capture_steps);
    gcfg.step_limit = step_limit;

    if (!loop_.runner.setup(svc_.executor.get(), state_template, first_token, gcfg, stream))
        return false;
    if (!loop_.runner.launch(stream)) {
        loop_.runner.cleanup();
        return false;
    }

    loop_.req = req;
    adopt_async_tables(std::move(tables));
    loop_.parked_req_id = -1;
    IMP_LOG_DEBUG("AsyncGraphLoop: launched with %d banned tokens", state_template.n_d_banned_tokens);
    loop_.pending_tokens.clear();
    loop_.pending_cursor = 0;
    IMP_LOG_INFO("AsyncGraphLoop: launched for %d remaining tokens", remaining);
    return true;
}

namespace {

// Incremental harvest (#754): poll the mapped ring buffer instead of
// blocking until the whole burst retires, so tokens reach the caller
// (server SSE / imp_decode_step) as the device loop produces them.
// The micro-poll waits for AT LEAST one new token per step() so the
// imp_decode_step zero-token retry bound (8) never trips; the device
// loop runs ahead regardless, this only throttles the host to the
// same per-token cadence as eager decode.
void poll_burst_tokens(CudaGraphConditionalRunner& runner, std::vector<int32_t>& pending,
                       cudaStream_t dec_stream) {
    // Safety valve: a graph that errors out never reaches the stop
    // kernel and thus never publishes done — fall back to a blocking
    // sync (which surfaces the error) instead of polling forever.
    // 30 s dwarfs any legitimate inter-token gap (decode ≤ ~100 ms).
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    int polls = 0;
    while (runner.poll_new_tokens(pending) == 0) {
        if (runner.try_finish_burst(dec_stream)) {
            // Burst retired between polls — drain the tail and stop.
            runner.poll_new_tokens(pending);
            break;
        }
        // A device fault never publishes done: every 50 polls (~10 ms) ask the stream for a
        // sticky error instead of waiting out the 30 s valve. Idle/NotReady are ignored.
        if (++polls % 50 == 0 && cuda_error_is_unrecoverable(cudaStreamQuery(dec_stream))) {
            IMP_LOG_ERROR("AsyncGraphLoop: CUDA context poisoned during a burst");
            runner.finish_burst_blocking(dec_stream);
            break;
        }
        if (std::chrono::steady_clock::now() > deadline) {
            IMP_LOG_ERROR(
                "AsyncGraphLoop: no token for 30 s and no done flag — "
                "forcing blocking burst finish");
            runner.finish_burst_blocking(dec_stream);
            runner.poll_new_tokens(pending);
            break;
        }
        // Burst still running, no new token yet (decode steps are
        // ~3-7 ms; polling every 200 µs keeps SSE latency negligible
        // without spinning a core).
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}

}  // namespace

int DecodeGraphRunner::resume_loop(std::shared_ptr<Request>& finished) {
    auto& lp = loop_;
    if (lp.runner.is_setup() && lp.req) {
        // Ended under the burst (a cancel that could not wait, CancelLanes::Abandon): no
        // token is appended and nothing finishes it; the burst is waited out before step_schedule.
        if (lp.req->status != RequestStatus::DECODING) {
            IMP_LOG_INFO("AsyncGraphLoop: seq %d is %s, burst abandoned", lp.req->id,
                         request_status_name(lp.req->status));
            abandon_loop();
            return 0;
        }
        auto& req = lp.req;

        if (lp.pending_cursor >= static_cast<int>(lp.pending_tokens.size()) && lp.runner.launch_in_flight())
            poll_burst_tokens(lp.runner, lp.pending_tokens, svc_.decode_stream);

        int32_t token = -1;
        if (lp.pending_cursor < static_cast<int>(lp.pending_tokens.size())) {
            token = lp.pending_tokens[lp.pending_cursor++];
            lp.tokens_delivered++;
        }

        bool generation_done = false;
        if (token >= 0) {
            req->output_tokens.push_back(token);
            stop_.track_think_state(*req, token);
            bool is_stop = stop_.should_stop(*req, token);
            generation_done = is_stop || static_cast<int>(req->output_tokens.size()) >= req->max_tokens;
            if (!generation_done)
                return 1;
        }

        auto saved_req = lp.req;

        // Keep the captured graph + block-table buffer parked so the next
        // burst of this request rearms instead of recapturing (~10-20 ms per
        // capture). Fully torn down on request finish or when a different
        // request launches (the FRESH path cleans a foreign park). Not gated
        // on spec_.ngram_enabled: the KV reservation clamps every burst to
        // ~128 steps regardless (#1636), so a spec-OFF generation relaunches
        // just as often.
        const bool park = saved_req && !generation_done;
        if (park) {
            lp.parked_req_id = saved_req->id;
        } else {
            lp.runner.cleanup();
            release_async_block_tables();
            lp.parked_req_id = -1;
        }
        lp.req = nullptr;
        lp.pending_tokens.clear();
        lp.pending_cursor = 0;

        if (generation_done) {
            finished = std::move(saved_req);
            return -1;
        }

        IMP_LOG_DEBUG("AsyncGraphLoop: graph tokens exhausted, continuing with step decode");
    }

    // Clean up stale async graph state
    if (lp.req && !lp.runner.is_setup()) {
        lp.req = nullptr;
        lp.pending_tokens.clear();
        lp.pending_cursor = 0;
    }

    return 0;
}

void DecodeGraphRunner::abandon_loop() {
    // Stream sync, not the done flag: the burst has no device-side abort, it runs to its limit.
    loop_.runner.finish_burst_blocking(svc_.decode_stream);
    loop_.runner.cleanup();
    release_async_block_tables();
    loop_.parked_req_id = -1;
    loop_.req = nullptr;
    loop_.pending_tokens.clear();
    loop_.pending_cursor = 0;
}

}  // namespace imp
