// Pipelined constrained decode (json_mode / json_schema, single seq), B-172 step 6: the
// conditional graph loop cannot run constrained requests (host-side FSM), so this splits each tick,
// enqueuing the NEXT forward before waiting only for the sampled token, keeping the GPU busy during
// host FSM/mask turnaround. Teardown: decode_graph_runner.cpp; the finish is Engine's.

#include "runtime/decode_graph/decode_graph_runner.h"

#include "compute/sampling.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "memory/device_alloc_all.h"
#include "memory/kv_cache_manager.h"
#include "runtime/constraint_manager.h"
#include "runtime/engine_internal.h"
#include "runtime/lora/lora_rows_bind.h"
#include "runtime/qwen3vl/mrope_binder.h"
#include "runtime/request.h"
#include "runtime/stop/stop_and_snapshot.h"
#include "runtime/stop_mask.h"

#include <utility>

namespace imp {

bool DecodeGraphRunner::launch_constrained(const std::shared_ptr<Request>& req, cudaStream_t stream,
                                           const LaunchInputs& in) {
    // SWA-aware sizing: the captured decode graph bakes the block-table pointer,
    // not wired for the per-step SWA table rewrite.
    // Falls back to eager constrained decode (step_decode threads the SWA table): correct, just not
    // pipelined.
    if (svc_.swa_sizing_active)
        return false;
    int budget = prepare_graph_loop(*req, in.swa_burst_cap);
    if (budget <= 0)
        return false;

    const auto& full_bt = svc_.kv_manager->block_table(req->id);
    int max_blocks_per_seq = static_cast<int>(full_bt.size());

    auto& p = cpipe_;
    // Device state from the serving metadata pool; cudaMalloc is the fallback
    // for a pool that failed at init (invariant I2). Pinned landing + event
    // outlive one pipeline: acquired on first launch, released by ~Engine.
    const bool pooled = in.cp_bt != nullptr && max_blocks_per_seq <= in.pool_bt_cap;
    bool ok = true;
    if (pooled) {
        p.d_bt = in.cp_bt;
        p.d_token = in.cp_token;
        p.d_pos = in.cp_pos;
        p.d_ctx = in.cp_ctx;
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
        teardown_constrained(/*synchronize=*/false);
        return false;
    }

    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(p.d_bt, full_bt.data(), max_blocks_per_seq * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
    int32_t first_token = req->output_tokens.back();
    int ctx = req->context_len();
    int pos = ctx - 1;
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(p.d_token, &first_token, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(p.d_pos, &pos, sizeof(int), cudaMemcpyHostToDevice, stream));
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(p.d_ctx, &ctx, sizeof(int), cudaMemcpyHostToDevice, stream));

    // Engine-owned copy, uploaded at init (StopAndSnapshot::init_vocabulary).
    p.d_banned = const_cast<int32_t*>(stop_.banned_tokens_device(stream));

    // Decode workspace (mirrors step_decode_forward).
    svc_.executor->workspace().arena().resize_workspace(1, stream);

    InferenceState& st = p.state;
    st = InferenceState{};
    st.token_ids = p.d_token;
    st.positions = p.d_pos;
    st.n_tokens = 1;
    st.kv_cache = svc_.kv_cache;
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

    p.runner.set_decode_fn(
        [this](cudaStream_t s) { svc_.executor->forward_logits(cpipe_.state, cpipe_.logits, s); });

    // Prime the pipeline: forward for the NEXT token starts now; the mask for
    // it is computed on the next tick (the FSM already absorbed first_token in
    // step_decode_process_outputs).
    lora_bind_uniform(*svc_.executor, *req, 1, stream);  // mixed-adapter row (roadmap row 129)
    if (!p.runner.execute(stream)) {
        teardown_constrained(/*synchronize=*/true);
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

int DecodeGraphRunner::step_constrained(std::shared_ptr<Request>& finished) {
    auto& p = cpipe_;
    if (!p.active)
        return 0;
    auto req = p.req;
    if (!req || req->status != RequestStatus::DECODING) {
        teardown_constrained(/*synchronize=*/true);
        return 0;
    }

    cudaStream_t stream = svc_.decode_stream;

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
        if (const int32_t* d_mask = stop_.vocab().stop_mask.device(svc_.vram, stream)) {
            p.state.d_banned_tokens = d_mask;
            p.state.n_d_banned_tokens = stop_.vocab().stop_mask.n();
        }
    }
    // Token-history penalties: per-tick upload, exactly like the eager path.
    p.state.penalty_tokens = nullptr;
    p.state.n_penalty_tokens = 0;
    stop_.upload_penalties(*req, p.state, stream);
    svc_.executor->masked_sample_async(p.state, p.logits, p.d_token, p.h_token.as<int32_t>(), stream);
    launch_pipeline_advance(p.d_pos, p.d_ctx, stream);
    IMP_CUDA_CHECK_LOG(cudaEventRecord(p.ev, stream));

    // 2. Enqueue the NEXT forward before the host knows the token: it reads
    //    d_token (just written by the sampler) on the GPU timeline.
    bool more = (p.produced + 1 < p.budget) &&
                (static_cast<int>(req->output_tokens.size()) + 1 < req->max_tokens);
    if (more) {
        // Another forward on this stream may have bound its rows since the last tick (roadmap row 129).
        lora_bind_uniform(*svc_.executor, *req, 1, stream);
        // false only without a decode fn; capture/replay failures fall back to eager inside execute().
        (void)p.runner.execute(stream);
    }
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
    svc_.kv_manager->touch(req->id);

    bool done = stop_.should_stop(*req, token) ||
                static_cast<int>(req->output_tokens.size()) >= req->max_tokens;
    if (done) {
        teardown_constrained(/*synchronize=*/true);
        finished = std::move(req);
        return -1;
    }
    if (!more) {
        // KV budget exhausted: drain and let the eager path continue.
        teardown_constrained(/*synchronize=*/true);
        return 0;
    }
    return 1;
}

}  // namespace imp
