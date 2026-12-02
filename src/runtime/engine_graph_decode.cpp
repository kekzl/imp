#include "runtime/engine.h"
#include "runtime/config.h"
#include "core/config/diagnostics.h"
#include "memory/device_alloc_all.h"
#include "runtime/constraint_manager.h"
#include "runtime/cuda_graph.h"
#include "runtime/engine_internal.h"
#include "runtime/think_stop_logic.h"
#include "memory/kv_cache.h"
#include "model/chat_template.h"
#include "compute/sampling.h"
#include "core/logging.h"

#include <cstring>
#include <utility>
#include <algorithm>
#include <vector>

namespace imp {

// CUDA graph decode launches (async conditional loop, constrained pipeline): Engine glue over the
// state and table mechanics in decode_graph/decode_graph_runner.h.

CudaGraphConditionalRunner::Config Engine::build_graph_config(const Request& req, int remaining) const {
    Tokenizer* tok = model_->tokenizer();
    CudaGraphConditionalRunner::Config gcfg;
    gcfg.max_steps = remaining;
    gcfg.initial_context_len = req.context_len();
    gcfg.initial_position = req.context_len() - 1;
    gcfg.eos_id = tok ? tok->eos_id() : -1;
    gcfg.stop_ids = chat_template_.stop_token_ids();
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
    if (stop_.vocab().think_end_id >= 0) {
        gcfg.think_start_id = stop_.vocab().think_start_id;
        gcfg.think_end_id = stop_.vocab().think_end_id;
        gcfg.initial_in_think = req.in_think_block;
        gcfg.think_grace_tokens = think_logic::kMinAnswerAfterThink;
        gcfg.token_is_whitespace = stop_.vocab().d_token_is_whitespace.get();
        gcfg.vocab_size = static_cast<int>(stop_.vocab().token_is_whitespace.size());
        if (req.think_budget > 0.0f) {
            // Device counter starts at 0 every launch; bounded bursts relaunch mid-think,
            // so the per-launch limit is the REMAINING budget (full grant per burst would
            // over-count). Same think_logic::think_limit the eager sampler enforces.
            const int full = think_logic::think_limit(req.max_tokens, req.think_budget,
                                                      runtime_config_.runtime.think_answer_reserve,
                                                      runtime_config_.runtime.think_max_tokens,
                                                      req.think_budget_tokens);
            bool thinking_now = false;
            const int used = think_logic::count_reasoning_tokens(req.output_tokens,
                                                                 stop_.vocab().think_start_id,
                                                                 stop_.vocab().think_end_id,
                                                                 req.started_in_think, thinking_now);
            gcfg.think_budget_limit = std::max(1, full - used);
        }
    }
    return gcfg;
}

bool Engine::try_launch_async_graph_loop(std::shared_ptr<Request> req, int32_t first_token,
                                         cudaStream_t stream, int step_limit) {
    // Models with per-step host work (PLE n-gram rows from a host table, device expert
    // cache take-over from the host LRU) decode on the per-step graph pool instead.
    if (graph_.loop_blocked(*req, experts_on_host_))
        return false;
    // Constrained requests (json_mode / json_schema / enforced tool call) can
    // NEVER run here: the loop samples device-side with no FSM mask. Guards the
    // spec-ngram burst hooks, which call this directly, bypassing step_decode (#1002).
    if (req->constraints || req->json_mode || !req->json_schema.empty() ||
        !req->regex_pattern.empty() || !req->grammar.empty() || !req->tool_constraint_tools.empty())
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

    int remaining = graph_.prepare_graph_loop(*req, swa_burst_cap_tokens_, step_limit);
    if (remaining <= 0)
        return false;
    step_limit = burst_launch_step_limit(step_limit, remaining);

    // Fast relaunch: a parked runner from a previous burst of the SAME request
    // keeps its captured graph, reseeding device state instead of recapturing
    // (full setup costs ~10-20 ms/launch). Rearm and fresh-capture share the same eager first-forward semantics (#683).
    if (async_graph_runner_.is_setup() && async_parked_req_id_ >= 0) {
        const int ctx = req->context_len();
        if (async_parked_req_id_ == req->id && graph_.refresh_parked_tables(*req, stream)) {
            // Remaining think budget for this launch (the device counter
            // restarts at 0 per launch; see build_graph_config).
            int think_limit = 0;
            if (req->think_budget > 0.0f && stop_.vocab().think_end_id >= 0) {
                bool thinking_now = false;
                const int used = think_logic::count_reasoning_tokens(req->output_tokens,
                                                                     stop_.vocab().think_start_id,
                                                                     stop_.vocab().think_end_id,
                                                                     req->started_in_think, thinking_now);
                think_limit = std::max(1,
                                       think_logic::think_limit(req->max_tokens, req->think_budget,
                                                                runtime_config_.runtime.think_answer_reserve,
                                                                runtime_config_.runtime.think_max_tokens,
                                                                req->think_budget_tokens) -
                                           used);
            }
            if (runtime_config_.diagnostics->spec_trace)
                IMP_LOG_INFO("[burst-launch] REARM seed=%d pos=%d ctx=%d limit=%d", (int)first_token,
                             ctx - 1, ctx, step_limit);
            if (async_graph_runner_.rearm(first_token, /*position=*/ctx - 1, /*context_len=*/ctx, step_limit,
                                          req->in_think_block, think_limit, req->output_tokens, stream) &&
                async_graph_runner_.launch(stream)) {
                async_graph_req_ = req;
                async_pending_tokens_.clear();
                async_pending_cursor_ = 0;
                IMP_LOG_DEBUG("AsyncGraphLoop: rearmed for %d-step burst (ctx=%d)", step_limit,
                              ctx);
                return true;
            }
        }
        // Rearm impossible (table outgrew capacity / context past ceiling /
        // upload failure): tear down and rebuild below.
        async_graph_runner_.cleanup();
        graph_.release_async_block_tables();
        async_parked_req_id_ = -1;
    }

    // Fallback allocations live in `tables` until adopted below: freed on every failure exit.
    DecodeGraphRunner::AsyncTables tables;
    if (!graph_.stage_async_tables(*req, d_agl_block_tables_, d_agl_block_tables_swa_, pool_bt_cap_, tables,
                                   stream))
        return false;

    executor_->resize_workspace(1, stream);

    InferenceState state_template;
    state_template.kv_cache = kv_cache_raw_;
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
    if (const int32_t* d_mask = stop_.vocab().stop_mask.device(vram_alloc_, stream)) {
        state_template.d_stop_mask_tokens = d_mask;
        state_template.n_d_stop_mask_tokens = stop_.vocab().stop_mask.n();
    }

    if (runtime_config_.diagnostics->spec_trace)
        IMP_LOG_INFO("[burst-launch] FRESH seed=%d ctx=%d limit=%d remaining=%d", (int)first_token,
                     req->context_len(), step_limit, remaining);
    // Captures a ceiling for the WHOLE generation, not this burst (#1647):
    // rearm() refuses once context_len + step_limit exceeds initial_context_len
    // + max_steps. Only when step_limit > 0; with step_limit == 0 the KV blocks are reserved per burst already, so no extra ceiling is needed.
    int capture_steps = remaining;
    if (step_limit > 0) {
        int span = req->max_tokens - static_cast<int>(req->output_tokens.size());
        if (max_seq_len() > 0)
            span = std::min(span, max_seq_len() - req->context_len());
        capture_steps = std::max(remaining, span);
    }
    auto gcfg = build_graph_config(*req, capture_steps);
    gcfg.step_limit = step_limit;

    if (!async_graph_runner_.setup(executor_.get(), state_template, first_token, gcfg, stream))
        return false;
    if (!async_graph_runner_.launch(stream)) {
        async_graph_runner_.cleanup();
        return false;
    }

    async_graph_req_ = req;
    graph_.adopt_async_tables(std::move(tables));
    async_parked_req_id_ = -1;
    IMP_LOG_DEBUG("AsyncGraphLoop: launched with %d banned tokens", state_template.n_d_banned_tokens);
    async_pending_tokens_.clear();
    async_pending_cursor_ = 0;
    IMP_LOG_INFO("AsyncGraphLoop: launched for %d remaining tokens", remaining);
    return true;
}

// Pipelined constrained decode (json_mode / json_schema, single seq): the
// conditional graph loop cannot run constrained requests (host-side FSM), so
// this splits each tick, enqueuing the NEXT forward before waiting only for the sampled token, keeping the GPU busy during host FSM/mask turnaround.

bool Engine::try_launch_constrained_pipeline(std::shared_ptr<Request> req, cudaStream_t stream) {
    // SWA-aware sizing: the captured decode graph bakes the block-table pointer,
    // not wired for the per-step SWA table rewrite.
    // Falls back to eager constrained decode (step_decode threads the SWA table): correct, just not
    // pipelined.
    if (swa_sizing_active_)
        return false;
    int budget = graph_.prepare_graph_loop(*req, swa_burst_cap_tokens_);
    if (budget <= 0)
        return false;

    const auto& full_bt = kv_manager_->block_table(req->id);
    int max_blocks_per_seq = static_cast<int>(full_bt.size());

    auto& p = graph_.constrained();
    // Device state from the serving metadata pool; cudaMalloc is the fallback
    // for a pool that failed at init (invariant I2). Pinned landing + event
    // outlive one pipeline: acquired on first launch, released by ~Engine.
    const bool pooled = d_cp_block_tables_ != nullptr && max_blocks_per_seq <= pool_bt_cap_;
    bool ok = true;
    if (pooled) {
        p.d_bt = d_cp_block_tables_;
        p.d_token = d_cp_token_;
        p.d_pos = d_cp_pos_;
        p.d_ctx = d_cp_ctx_;
    } else {
        // All four or none.
        if (device_alloc_all(dev_req(p.d_bt, max_blocks_per_seq * sizeof(int)),
                             dev_req(p.d_token, SAMPLE_SCRATCH_BYTES), dev_req(p.d_pos, sizeof(int)),
                             dev_req(p.d_ctx, sizeof(int))) != cudaSuccess)
            return false;
        p.own[0].adopt(p.d_bt, max_blocks_per_seq * sizeof(int), nullptr);
        p.own[1].adopt(p.d_token, SAMPLE_SCRATCH_BYTES, nullptr);
        p.own[2].adopt(p.d_pos, sizeof(int), nullptr);
        p.own[3].adopt(p.d_ctx, sizeof(int), nullptr);
    }
    if (ok && p.h_token.empty())
        p.h_token = PinnedBuffer::acquire(cuda_host_pinned_allocator(), sizeof(int32_t));
    ok = ok && !p.h_token.empty();
    if (ok && !p.ev)
        ok = p.ev.create(cudaEventDisableTiming);
    if (!ok) {
        graph_.teardown_constrained(/*synchronize=*/false);
        return false;
    }

    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(p.d_bt, full_bt.data(), max_blocks_per_seq * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
    int32_t first_token = req->output_tokens.back();
    int ctx = req->context_len();
    int pos = ctx - 1;
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(p.d_token, &first_token, sizeof(int32_t), cudaMemcpyHostToDevice,
                                       stream));
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(p.d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, stream));
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(p.d_ctx, &ctx, sizeof(int), cudaMemcpyHostToDevice, stream));

    // Engine-owned copy, uploaded at init (StopAndSnapshot::init_vocabulary).
    p.d_banned = const_cast<int32_t*>(stop_.banned_tokens_device(stream));

    // Decode workspace (mirrors step_decode_forward).
    executor_->resize_workspace(1, stream);

    InferenceState& st = p.state;
    st = InferenceState{};
    st.token_ids = p.d_token;
    st.positions = p.d_pos;
    st.n_tokens = 1;
    st.kv_cache = kv_cache_raw_;
    st.block_tables = p.d_bt;
    st.context_lens = p.d_ctx;
    st.max_context_len = ctx + budget;
    st.n_sequences = 1;
    st.max_blocks_per_seq = max_blocks_per_seq;
    st.is_prefill = false;
    st.h_seq_ids = &req->id;  // p.req holds the request for the whole run
    (void)stop_.fill_recurrent_state(*req, st, /*reset=*/false, stream);  // reset=false cannot fail
    mrope_.bind_single(st, *req);
    if (p.d_banned) {
        st.d_banned_tokens = p.d_banned;
        st.n_d_banned_tokens = static_cast<int>(stop_.vocab().banned_ids.size());
    }
    // Sampling params (seed refreshed per tick).
    st.temperature = req->temperature;
    st.top_p = req->top_p;
    st.top_k = req->top_k;
    st.repetition_penalty = req->repetition_penalty;
    st.frequency_penalty = req->frequency_penalty;
    st.presence_penalty = req->presence_penalty;
    st.repeat_last_n = req->repeat_last_n;
    // Constraint hooks: the request's manager was prepared at admission.
    st.schema_constrainer = req->constraints ? req->constraints->schema_constrainer() : nullptr;
    st.json_constrainer = req->constraints ? req->constraints->json_constrainer() : nullptr;
    st.regex_constrainer = req->constraints ? req->constraints->regex_constrainer() : nullptr;
    st.grammar_constrainer = req->constraints ? req->constraints->grammar_constrainer() : nullptr;

    p.runner.set_decode_fn([this](cudaStream_t s) {
        executor_->forward_logits(graph_.constrained().state, graph_.constrained().logits, s);
    });

    // Prime the pipeline: forward for the NEXT token starts now; the mask for
    // it is computed on the next tick (the FSM already absorbed first_token in
    // step_decode_process_outputs).
    if (!p.runner.execute(stream)) {
        graph_.teardown_constrained(/*synchronize=*/true);
        return false;
    }
    p.forward_in_flight = true;
    p.budget = budget;
    p.produced = 0;
    p.req = req;
    p.active = true;
    IMP_LOG_INFO("ConstrainedPipeline: launched for %d budgeted tokens (%s)", budget,
                 st.grammar_constrainer  ? "grammar"
                 : st.regex_constrainer  ? "regex"
                 : st.schema_constrainer ? "schema"
                                         : "json");
    return true;
}

int Engine::step_constrained_pipeline() {
    auto& p = graph_.constrained();
    if (!p.active)
        return 0;
    auto req = p.req;
    if (!req || req->status != RequestStatus::DECODING) {
        graph_.teardown_constrained(/*synchronize=*/true);
        return 0;
    }

    cudaStream_t stream = decode_stream();

    // 1. Mask + sample this tick's logits from the in-flight forward. Mask is
    //    host-computed from FSM state, uploaded stream-ordered behind the logits' producer.
    p.state.seed = engine_internal::compute_step_seed(*req);
    // Remaining output allowance for the force-close mask (#1104): the
    // pipeline keeps its own InferenceState, so it must be refreshed per tick.
    p.state.constrain_remaining_tokens = req->max_tokens - static_cast<int>(req->output_tokens.size());
    // Think-budget enforcement (mirrors fill_sampling_params): when the
    // reasoning budget is exhausted mid-think, force </think> this step.
    p.state.force_token = -1;
    if (stop_.think_end_due(*req))
        p.state.force_token = stop_.vocab().think_end_id;
    // Stop mask (mirrors fill_sampling_params): the host drives this sampler
    // per tick, so the list swap is enough, no device flag.
    p.state.d_banned_tokens = p.d_banned;
    p.state.n_d_banned_tokens = p.d_banned ? static_cast<int>(stop_.vocab().banned_ids.size()) : 0;
    if (p.state.force_token < 0 && stop_mask_active(*req, stop_.vocab().think_end_id)) {
        if (const int32_t* d_mask = stop_.vocab().stop_mask.device(vram_alloc_, stream)) {
            p.state.d_banned_tokens = d_mask;
            p.state.n_d_banned_tokens = stop_.vocab().stop_mask.n();
        }
    }
    // Token-history penalties: per-tick upload, exactly like the eager path.
    p.state.penalty_tokens = nullptr;
    p.state.n_penalty_tokens = 0;
    stop_.upload_penalties(*req, p.state, stream);
    executor_->masked_sample_async(p.state, p.logits, p.d_token, p.h_token.as<int32_t>(), stream);
    launch_pipeline_advance(p.d_pos, p.d_ctx, stream);
    IMP_CUDA_CHECK_LOG(cudaEventRecord(p.ev, stream));

    // 2. Enqueue the NEXT forward before the host knows the token: it reads
    //    d_token (just written by the sampler) on the GPU timeline.
    bool more = (p.produced + 1 < p.budget) &&
                (static_cast<int>(req->output_tokens.size()) + 1 < req->max_tokens);
    if (more)
        // false only without a decode fn; capture/replay failures fall back to eager inside execute().
        (void)p.runner.execute(stream);
    p.forward_in_flight = more;

    // 3. Wait only for the sampled token (GPU continues in forward N+1).
    IMP_CUDA_CHECK_LOG(cudaEventSynchronize(p.ev));
    int32_t token = *p.h_token.as<int32_t>();

    // 4. Harvest: mirrors step_decode_process_outputs for one token.
    req->output_tokens.push_back(token);
    p.produced++;
    stop_.track_think_state(*req, token);
    if (req->constraints)
        req->constraints->update(token);
    kv_manager_->touch(req->id);

    bool done = stop_.should_stop(*req, token) ||
                static_cast<int>(req->output_tokens.size()) >= req->max_tokens;
    if (done) {
        graph_.teardown_constrained(/*synchronize=*/true);
        auto saved = req;
        finish_request(saved);
        return -1;
    }
    if (!more) {
        // KV budget exhausted: drain and let the eager path continue.
        graph_.teardown_constrained(/*synchronize=*/true);
        return 0;
    }
    return 1;
}

}  // namespace imp
