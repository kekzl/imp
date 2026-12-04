// Serial chunked prefill, the forward half: state build (pictures, sampling, constraints, penalties,
// recurrent state), the forward (graph-replayed offset-0 chunks), the chunk epilogue and the last
// chunk's first token. The planning half: serial_prefill.cpp.

#include "runtime/prefill/serial_prefill.h"
#include "runtime/prompt_tail.h"
#include "runtime/engine_internal.h"
#include "runtime/config.h"
#include "runtime/constraint_manager.h"
#include "runtime/media/media_frontend.h"
#include "runtime/output/output_capture.h"
#include "runtime/lora/lora_rows_bind.h"
#include "runtime/qwen3vl/mrope_binder.h"
#include "runtime/spec/spec_decoder.h"
#include "runtime/steering/request_steering.h"
#include "runtime/stop/stop_and_snapshot.h"
#include "model/image_placeholders.h"
#include "memory/buffer.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/recurrent_snapshot_store.h"
#include "compute/gemm.h"
#include "compute/sampling.h"
#include "core/cuda_errors.h"
#include "exec/executor_sampling_internal.h"  // launch_ban_logits
#include "core/logging.h"

#include <algorithm>
#include <string>

namespace imp {

using engine_internal::build_logprob_info;

namespace {
// Qwen patches encode once (the encode clears them), then a global mmproj image (C API / imp-cli)
// needs all of its soft tokens or none (a later text turn): soft token k takes row k (audit V-5).
template <class EncodeQwen>
bool prefill_vision_ready(const Request& req, int offset, const VisionPipeline& mm,
                          const EncodeQwen& encode_qwen) {
    if (!req.qwen_patches.empty() && !encode_qwen()) {
        IMP_LOG_ERROR("Qwen3-VL: image encode failed, cancelling request %llu",
                      static_cast<unsigned long long>(req.id));
        return false;
    }
    if (offset != 0 || req.vision_emb || !mm.has_input() || !mm.is_available())
        return true;
    const std::string why = mmproj_placeholder_error(req.input_tokens, mm.soft_token_id(), mm.input_tokens(),
                                                     /*allow_none=*/true);
    if (!why.empty())
        IMP_LOG_ERROR("mmproj: %s, cancelling request %llu", why.c_str(),
                      static_cast<unsigned long long>(req.id));
    return why.empty();
}
}  // namespace

SerialPrefill::Outcome SerialPrefill::run(std::shared_ptr<Request>& req, Chunk& c, cudaStream_t pf_stream) {
    stage_snapshot_(*req, c, pf_stream);
    if (const Outcome o = prepare_window_(*req, c, pf_stream); o != Outcome::Continue)
        return o;

    const auto& block_table = svc_.kv_manager->block_table(req->id);
    const auto& swa_block_table = svc_.kv_manager->swa().table(req->id);
    if (!upload_(*req, c, block_table, swa_block_table, pf_stream))
        return Outcome::CancelSequence;
    // Fallback buffers (sizes as allocated in select_meta_): released on pf_stream
    // behind the kernels enqueued so far, at the reset() below or on any earlier exit.
    if (!c.pool_used)
        c.meta.adopt(pf_stream, {{{c.dev.tok, c.chunk_len * sizeof(int32_t)},
                                  {c.dev.pos, c.chunk_len * sizeof(int)},
                                  {c.dev.bt, block_table.size() * sizeof(int)},
                                  {c.dev.bt_swa, swa_block_table.size() * sizeof(int)},
                                  {c.dev.ctx, sizeof(int)}}});

    InferenceState state;
    if (const Outcome o = build_state_(req, c, state, pf_stream); o != Outcome::Continue)
        return o;

    steering_.arm_prefill_sae(*req, state.n_tokens, c.is_last,
                              pf_stream);  // SAE clamps/features (row 116)
    if (!c.is_last) {
        mid_chunk_(*req, c, state, block_table, pf_stream);
        return Outcome::Continue;
    }
    if (!req->score_token_ids.empty()) {
        // Rerank scoring (/v1/rerank): a cross-encoder reads its verdict from
        // the last position's logits and never samples. Same no-sampling shape
        // as the embedding branch above, but the pooling is a two-logit read.
        Tensor score_logits;
        svc_.executor->forward_logits(state, score_logits, pf_stream);
        c.meta.reset();  // empty on the pool path
        OutputCapture::score_capture(*req, score_logits, pf_stream);
        return Outcome::Finish;
    }
    if (req->embedding_request) {
        // Embedding request (#1005): last chunk forward, pool, finish. No
        // sampling, no DECODING transition; rides the normal finish path (KV
        // free + prefix-hash registration), so re-embedding the same document hits the cache for OTHER
        // requests.
        Tensor logits_unused;
        svc_.executor->forward_logits(state, logits_unused, pf_stream);
        c.meta.reset();  // empty on the pool path
        output_.embed_accumulate_chunk(*req, c.chunk_len, pf_stream, /*last_chunk=*/true);
        output_.embed_finish(*req);
        return Outcome::Finish;
    }
    return last_chunk_(req, c, state, block_table, pf_stream);
}

// First chunk of a request is where its image becomes device-resident: the
// layout needs the prompt's final token sequence, which only exists now.
// CLI leaves the image pending on the engine; server puts it on the request; both end up in
// `MediaFrontend::encode_qwen_image_for`.
bool SerialPrefill::media_ready_(Request& req, int offset, cudaStream_t pf_stream) {
    if (offset == 0) {
        (void)media_.attach_qwen_image(req);
        // The legacy global-image path (imp_set_image + mmproj pipeline) never
        // puts anything on the request, so the prefix-cache guard can't see it.
        // Stamp the hash here, or a session switching pictures matches stale blocks.
        if (req.vision_content_hash == 0 && media_.mmproj().has_input() && media_.mmproj().is_available())
            req.vision_content_hash = media_.pending_image_hash();
    }
    return prefill_vision_ready(req, offset, media_.mmproj(),
                                [&] { return media_.encode_qwen_image_for(req, pf_stream); });
}

void SerialPrefill::bind_request_vision_(const Request& req, int offset, InferenceState& state) const {
    if (req.n_vision_tokens > 0 && req.vision_token_id >= 0 && req.vision_emb) {
        state.vision_embeddings = req.vision_emb->as<half>();
        state.vision_token_id = req.vision_token_id;
        state.vision_token_id2 = req.vision_token_id2;
        state.n_vision_tokens = req.n_vision_tokens;
        // The kernels index placeholders within the chunk they're handed, so
        // they need how many this request already placed. A long prompt can
        // put an image across a chunk boundary; without this the second chunk
        // re-uses the FIRST embeddings silently. Counted over the whole prompt so a prefix-cache hit (starts
        // at `cached_tokens`) is covered too.
        state.vision_emb_offset = image_tokens_before(req.input_tokens, req.vision_token_id, offset,
                                                      req.vision_token_id2);
        state.n_deepstack = std::min<int>(static_cast<int>(req.deepstack_emb.size()),
                                          InferenceState::kMaxDeepStack);
        for (int d = 0; d < state.n_deepstack; ++d)
            state.deepstack_embeddings[d] = req.deepstack_emb[d]->as<half>();
    }
}

SerialPrefill::Outcome SerialPrefill::build_state_(std::shared_ptr<Request>& req, const Chunk& c,
                                                   InferenceState& state, cudaStream_t pf_stream) {
    if (!media_ready_(*req, c.offset, pf_stream)) {
        req->status = RequestStatus::CANCELLED;
        return Outcome::Cancelled;
    }
    const int offset = c.offset;

    // Build InferenceState
    state.token_ids = c.dev.tok;
    state.positions = c.dev.pos;
    state.n_tokens = c.chunk_len;
    mrope_.bind_prefill(state, *req, offset, c.chunk_len, pf_stream);
    bind_request_vision_(*req, offset, state);
    state.image_spans = req->image_spans.data();  // empty unless SerialPrefill::plan filled them
    state.n_image_spans = static_cast<int>(req->image_spans.size());
    state.kv_cache = svc_.kv_cache;
    state.block_tables = c.dev.bt;
    state.block_tables_swa = c.dev.bt_swa;
    state.context_lens = c.dev.ctx;
    state.max_context_len = c.ctx_len;
    state.n_sequences = 1;
    state.max_blocks_per_seq = 0;
    state.is_prefill = true;
    state.prefill_offset = offset;  // absolute pos of state.positions[0]
    state.prefill_req_id = req->id;
    state.h_seq_ids = &req->id;
    lora_bind_uniform(*svc_.executor, *req, c.chunk_len, pf_stream);  // mixed-adapter rows (roadmap row 129)
    stop_.fill_sampling_params(*req, state);

    // Constraints via the per-request ConstraintManager: prepared once on
    // first need, later chunks reuse the state (the old engine-global manager
    // re-prepared on EVERY prefill, clobbering concurrently decoding requests' FSM).
    // thinking_open = req->in_think_block: if the prompt already closed
    // <think> (e.g. /no_think), the preamble gate must enforce immediately instead of absorbing prose until
    // the budget.
    output_.ensure_constraints(req);
    if (req->constraints) {
        state.json_constrainer = req->constraints->json_constrainer();
        state.regex_constrainer = req->constraints->regex_constrainer();
        state.grammar_constrainer = req->constraints->grammar_constrainer();
        state.schema_constrainer = req->constraints->schema_constrainer();
    }

    // Penalties
    stop_.upload_penalties(*req, state, pf_stream);

    // Reset on the first chunk of a new request so previous-request state
    // doesn't leak in; subsequent chunks must NOT reset. First chunk starts at
    // cached_tokens (>0 on a prefix-cache hit: "reset" restores the snapshot instead of zeroing).
    if (!stop_.fill_recurrent_state(*req, state, /*reset=*/(offset == req->cached_tokens), pf_stream)) {
        // Not KV pressure: the transcript snapshot's tail block is gone (#1641 class).
        return Outcome::CancelSequence;
    }
    if (c.snap_stage) {
        state.prefill_snap_slab = c.snap_stage->data;
        state.prefill_snap_row = c.snap_row;
    }
    bind_prompt_vision_(*req, offset, state);
    return Outcome::Continue;
}

void SerialPrefill::bind_prompt_vision_(const Request& req, int offset, InferenceState& state) const {
    if (req.vision_emb && offset == 0) {
        // Per-request (server batched path): the worker encoded req->images into
        // req->vision_emb on admission, so vision batches with text.
        state.vision_embeddings = req.vision_emb->as<half>();
        state.vision_token_id = req.vision_token_id;
        state.vision_token_id2 = req.vision_token_id2;
        state.n_vision_tokens = req.n_vision_tokens;
    } else if (media_.mmproj().has_input() && media_.mmproj().is_available() && offset == 0) {
        // Global path: the C-API (imp_set_image) / imp-cli set ONE image on the
        // engine for the next generation with no per-request embeddings, so
        // bind the global ones (imp_prefill_with_params builds a bare request).
        state.vision_embeddings = media_.mmproj().embeddings();
        state.vision_token_id = media_.mmproj().soft_token_id();
        state.vision_token_id2 = -1;
        state.n_vision_tokens = media_.mmproj().input_tokens();
    }
}

// Prefill graph capture (opt-in): env-gated, pool path (stable device
// buffers), chunk shape stable (non-last chunks share chunk_len =
// prefill_chunk_size). Captured region is forward_logits only, analogous to the decode graph pattern.
bool SerialPrefill::can_capture_(const Chunk& c, const InferenceState& state, bool& kv_append_capturable,
                                 bool& ends_at_snapshot) const {
    const auto& ex = svc_.executor;
    const EngineRuntimeState& rt = svc_.rt;
    const bool prefill_graph_enabled = svc_.rc.runtime.prefill_graph;
    // The M>1 NVFP4 dequant fallback lazy-cudaMallocs when its workspace
    // couldn't be pre-allocated - illegal under CUDA graph capture
    // (cublasLt status 14, cascading capture failure). Run eager for those models (Qwen3.6-35B pp>=4096).
    // The recurrent-snapshot boundary chunk has a request-dependent odd
    // shape: capturing it churns the graph every request, and the odd-M
    // cuBLASLt call can lazily allocate workspace, illegal under capture. Run eager.
    ends_at_snapshot = (c.snap_end > 0 && c.offset + c.chunk_len == c.snap_end) || c.snap_row > 0;
    // moe_prefill_uncapturable: legacy host-args MoE prefill (GGUF Q*_K
    // MoE) reads routing on the host - its capture guard throws, wasting a forward per chunk. Run eager
    // (#874). FP8 KV calibrates its scale (a D2H absmax) on the first prefill after warmup only; once
    // every layer holds its scale, the append is a plain kernel with inv_scale baked in.
    kv_append_capturable = rt.kv_cache_dtype == QType::F16 ||
                           (rt.kv_cache_dtype == QType::FP8_E4M3 && ex->attention().kv_scales_calibrated());
    // Continuation chunks (offset > 0) bake ctx_len/q_offset as host args
    // into attention launches, so a replay only fits that exact offset,
    // which never repeats within a request. Replaying chunk 1's graph for
    // chunk 2+ silently truncated long-context prefill (#981). Capture only the offset-0 chunk; continuations
    // run eager.
    return prefill_graph_enabled && c.pool_used && rt.cuda_graphs && kv_append_capturable && c.offset == 0 &&
           !ends_at_snapshot && !ex->workspace().nvfp4_dequant_uncapturable() &&
           !ex->moe_runner().moe_prefill_uncapturable() &&
           // PLE gathers its n-gram rows on the host per chunk (D2H + sync).
           svc_.model->ngram_table() == nullptr &&
           // n_vision_tokens is a host arg; the graph outlives the request.
           state.vision_embeddings == nullptr && state.n_image_spans == 0 &&
           // a capture skips the SAE hook (row 116)
           !ex->steering().sae_armed();
}

// `runtime.prefill_graph` defaults to true, but seven conditions
// gate the capture with no logging, so a model that never captures
// looked identical to one that does. Report the failing condition once per engine.
void SerialPrefill::log_no_capture_(const Chunk& c, bool kv_append_capturable, bool ends_at_snapshot) {
    const auto& ex = svc_.executor;
    logged_no_capture_ = true;
    IMP_LOG_INFO(
        "prefill graph: not capturing (runtime.prefill_graph=true) — "
        "pf_pool=%d cuda_graphs=%d kv_append_capturable=%d offset0=%d "
        "not_snapshot_end=%d nvfp4_dequant_capturable=%d moe_capturable=%d no_ple=%d",
        (int)c.pool_used, (int)svc_.rt.cuda_graphs, (int)kv_append_capturable, (int)(c.offset == 0),
        (int)!ends_at_snapshot, (int)!ex->workspace().nvfp4_dequant_uncapturable(),
        (int)!ex->moe_runner().moe_prefill_uncapturable(), (int)(svc_.model->ngram_table() == nullptr));
}

// Prefill forward, graph-replayed where it can be (see can_capture_): offset-0 chunks, the last
// chunk included, share one runner keyed on (chunk_len, block count, FP8 KV calibration generation).
void SerialPrefill::forward_logits_(const Chunk& c, InferenceState& state,
                                    const std::vector<int>& block_table, Tensor& logits_out,
                                    cudaStream_t pf_stream) {
    const auto& ex = svc_.executor;
    bool kv_append_capturable = false;
    bool ends_at_snapshot = false;
    const bool can_capture = can_capture_(c, state, kv_append_capturable, ends_at_snapshot);
    // Capture a shape on its second sighting (PrefillGraphCache): capture + instantiate cost more than
    // one eager forward (26.5 ms instantiate at pp512 on Qwen3-30B-A3B), so a one-off prompt
    // length runs eager and leaves the cached graph in place.
    // Recurrent slot in the key: a replay for another request wrote the captured request's
    // slot (Nemotron-H, two equal-length prompts; GDN prompts take the ragged path).
    const PrefillGraphCache::Key key{c.chunk_len, static_cast<int>(block_table.size()),
                                     ex->attention().kv_calibration_generation(),
                                     state.ssm_state ? state.ssm_seq_id : -1};
    CudaGraphRunner* runner = can_capture ? graphs_.select(key) : nullptr;
    if (runner != nullptr) {
        runner->set_decode_fn([this, &state, &logits_out](cudaStream_t s) {
            // cuBLASLt records into the capture as in the verify graphs (#847): this shape ran
            // eagerly before (hysteresis), so Lt's algo cache is warm. The WMMA capture
            // fallback changed greedy output on Qwen3-30B-A3B at token 11.
            gemm_set_lt_capture_allowed(true);
            struct LtReset {
                ~LtReset() { gemm_set_lt_capture_allowed(false); }
            } lt_reset;
            svc_.executor->forward_logits(state, logits_out, s);
        });
        // false only without a decode fn; capture/replay failures fall back to eager inside execute().
        (void)runner->execute(pf_stream);
        if (logits_out.data == nullptr) {
            logits_out = ex->get_logits_view(/*n=*/1);
        }
    } else {
        if (svc_.rc.runtime.prefill_graph && !can_capture && !logged_no_capture_)
            log_no_capture_(c, kv_append_capturable, ends_at_snapshot);
        ex->forward_logits(state, logits_out, pf_stream);
    }
}

void SerialPrefill::mid_chunk_(Request& req, Chunk& c, InferenceState& state,
                               const std::vector<int>& block_table, cudaStream_t pf_stream) {
    const int offset = c.offset;
    const int chunk_len = c.chunk_len;
    Tensor logits_out;

    forward_logits_(c, state, block_table, logits_out, pf_stream);
    svc_.executor->steering().set_sae_rows(
        {}, pf_stream);  // interleaved decode steps must not inherit an SAE arm

    // Teacher-forced NLL for this chunk's positions (imp_perplexity).
    // Runs eagerly after the (possibly graph-replayed) forward; hidden_
    // holds exactly this chunk and nothing reads logits_ afterwards.
    output_.perplexity_chunk(offset, chunk_len, pf_stream);
    steering_.prompt_logprobs_chunk(req, offset, chunk_len, pf_stream);

    // Embedding pooling for this chunk (#1005): hidden_ still holds it.
    if (req.embedding_request)
        output_.embed_accumulate_chunk(req, chunk_len, pf_stream, /*last_chunk=*/false);

    c.meta.reset();  // empty on the pool path

    // MTP: feed this chunk's (token, hidden) pairs while the executor's
    // hidden_ buffer still holds it (feed-only forwards, no lm_head).
    if (spec_.mtp().enabled())
        spec_.mtp().prefill_feed_chunk(req, offset, chunk_len, /*next_token=*/-1);
    spec_.dspark_prefill_feed(req, offset, chunk_len);

    req.prefill_offset = offset + chunk_len;
    IMP_LOG_DEBUG("Chunked prefill: req %d chunk [%d, %d) of %d", req.id, offset, offset + chunk_len,
                  c.total);
    // The chunk ended exactly at the snapshot boundary: capture the
    // recurrent state / SWA window now, before the next chunk advances it.
    if (c.snap_end > 0 && req.prefill_offset == c.snap_end) {
        stop_.maybe_save_recurrent_snapshot(req, c.snap_end, pf_stream);
        stop_.maybe_save_swa_snapshot_span(req.id, req.key_tokens(), pf_stream, /*hard_sync=*/false,
                                           kMinPromptChunkRows);
    }
    if (c.snap_stage)
        stop_.commit_staged_recurrent_snapshot(req, c.snap_end, std::move(c.snap_stage), pf_stream);
}

// Greedy on the last row with an event sync: the forward may replay a graph.
int32_t SerialPrefill::sample_synced_(Chunk& c, InferenceState& state, const std::vector<int>& block_table,
                                      cudaStream_t pf_stream) {
    const auto& ex = svc_.executor;
    Tensor logits_out;
    forward_logits_(c, state, block_table, logits_out, pf_stream);
    Tensor last_logits = logits_out.slice(0, 1);
    int64_t vocab_shape[1] = {last_logits.shape[1]};
    last_logits = last_logits.reshape(1, vocab_shape);

    // Ban special tokens (e.g. Gemma-4 <|channel>) before greedy
    // argmax, or the channel marker triggers is_stop_token and the
    // request finishes with 0 completion tokens. Same logic as
    // GraphExecutor::forward/apply_pre_sample (executor.cu), inlined here because sample_greedy_device runs
    // on raw logits.
    if (state.banned_tokens != nullptr && state.n_banned_tokens > 0 && state.d_banned_tokens != nullptr &&
        state.n_d_banned_tokens == state.n_banned_tokens) {
        launch_ban_logits(static_cast<float*>(last_logits.data), state.d_banned_tokens, state.n_banned_tokens,
                          static_cast<int>(last_logits.shape[0]), pf_stream);
    } else if (state.banned_tokens != nullptr && state.n_banned_tokens > 0) {
        float* lp = static_cast<float*>(last_logits.data);
        int vocab = static_cast<int>(last_logits.shape[0]);
        float neg_inf = -1e30f;
        for (int bi = 0; bi < state.n_banned_tokens; bi++) {
            int32_t tid = state.banned_tokens[bi];
            if (tid >= 0 && tid < vocab) {
                IMP_CUDA_CHECK_LOG(
                    cudaMemcpyAsync(lp + tid, &neg_inf, sizeof(float), cudaMemcpyHostToDevice, pf_stream));
            }
        }
    }

    int32_t* sample_slot = ex->sampler().d_sample_result();
    const bool sample_enqueued = sample_greedy_device(last_logits, sample_slot, sample_pinned_.as<int32_t>(),
                                                      pf_stream);

    if (!done_)
        (void)done_.create();
    const cudaError_t rec_err = cudaEventRecord(done_, pf_stream);

    c.meta.reset();  // empty on the pool path

    // Unrecorded or failed event: sample_pinned_ was never written.
    cuda_sync_or_throw(rec_err, "step_prefill_one event record");
    cuda_sync_or_throw(cudaEventSynchronize(done_), "step_prefill_one");
    sampler_enqueued_or_throw(sample_enqueued, "step_prefill_one");
    return *sample_pinned_.as<int32_t>();
}

// Last chunk: forward + sample.
int32_t SerialPrefill::sample_first_(Request& req, Chunk& c, InferenceState& state,
                                     const std::vector<int>& block_table, Tensor& prefill_logits_out,
                                     cudaStream_t pf_stream) {
    const auto& ex = svc_.executor;
    bool use_event_sync = (!sample_pinned_.empty() && ex->sampler().d_sample_result() != nullptr &&
                           (state.temperature <= 0.0f || state.top_k == 1) && !req.needs_prefill_logits() &&
                           !state.json_constrainer && !state.schema_constrainer && !state.regex_constrainer &&
                           !state.grammar_constrainer);
    if (use_event_sync)
        return sample_synced_(c, state, block_table, pf_stream);
    if (req.needs_prefill_logits()) {
        steering_.arm_prefill_lens(req, state.n_tokens);
        ex->forward_logits(state, prefill_logits_out, pf_stream);
        stop_.phrase_save_logits(req, prefill_logits_out, pf_stream);  // before sampling shapes them
        steering_.cfg_prefill_logits(req, prefill_logits_out,
                                     pf_stream);  // guidance: save (shadow) or combine (owner)
        auto sampled = ex->sampler().sample_from_logits(prefill_logits_out, state, pf_stream);
        const int32_t next_token = sampled[0];

        c.meta.reset();  // empty on the pool path
        return next_token;
    }
    const int32_t next_token = ex->forward(state, pf_stream);

    c.meta.reset();  // empty on the pool path
    return next_token;
}

void SerialPrefill::first_logprobs_(Request& req, const Tensor& prefill_logits_out, int32_t next_token,
                                    cudaStream_t pf_stream) {
    const auto& ex = svc_.executor;
    int vocab_size = static_cast<int>(prefill_logits_out.shape[prefill_logits_out.ndim - 1]);
    ex->sampler().ensure_logits_pinned(vocab_size);

    const float* d_logits = static_cast<const float*>(prefill_logits_out.data);
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ex->sampler().h_logits_pinned(), d_logits, vocab_size * sizeof(float),
                                       cudaMemcpyDeviceToHost, pf_stream));
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(pf_stream));

    req.output_logprobs.push_back(build_logprob_info(ex->sampler().h_logits_pinned(), vocab_size, next_token,
                                                     req.top_logprobs, svc_.model->tokenizer()));
}

SerialPrefill::Outcome SerialPrefill::last_chunk_(std::shared_ptr<Request>& req, Chunk& c,
                                                  InferenceState& state, const std::vector<int>& block_table,
                                                  cudaStream_t pf_stream) {
    Tensor prefill_logits_out;
    int32_t next_token = sample_first_(*req, c, state, block_table, prefill_logits_out, pf_stream);
    if (c.snap_stage)  // the forward completed: sampling read the token back
        stop_.commit_staged_recurrent_snapshot(*req, c.snap_end, std::move(c.snap_stage), pf_stream);

    if (req->mirostat == 2)
        req->mirostat_mu = state.mirostat_mu;

    if (req->logprobs && prefill_logits_out.data != nullptr)
        first_logprobs_(*req, prefill_logits_out, next_token, pf_stream);
    steering_.collect({req}, {next_token}, pf_stream);  // lens + SAE of token 0, after the logits_ reads

    // Teacher-forced NLL for the LAST chunk (imp_perplexity), after
    // sampling + logprob extraction: the partial pass overwrites logits_,
    // so it must run once nothing else reads this chunk's logits.
    output_.perplexity_chunk(c.offset, c.chunk_len, pf_stream);
    steering_.prompt_logprobs_chunk(*req, c.offset, c.chunk_len, pf_stream);

    next_token = stop_.phrase_first_token(*req, next_token,
                                          pf_stream);  // banned phrase in token 0: resampled
    req->output_tokens.push_back(next_token);
    steering_.cfg_first_token(*req);  // a guidance owner hands its first token to its shadow
    stop_.track_think_state(*req, next_token);

    Tokenizer* tok = svc_.model->tokenizer();
    IMP_LOG_DEBUG("Prefill -> token %d (ctx=%d): id=%d [%s]", (int)req->output_tokens.size(),
                  req->context_len(), next_token, tok->decode_token(next_token).c_str());

    // MTP: feed the last chunk's (token, hidden) pairs, earlier chunks
    // were fed inside the chunked-prefill branch above; the final pair
    // uses the just-sampled next_token and seeds the pending draft chain.
    if (spec_.mtp().enabled())
        spec_.mtp().prefill_feed_chunk(*req, c.offset, c.chunk_len, next_token);
    spec_.dspark_prefill_feed(*req, c.offset, c.chunk_len);

    if (req->constraints)
        req->constraints->update(next_token);

    if (stop_.should_stop(*req, next_token) || static_cast<int>(req->output_tokens.size()) >= req->max_tokens)
        return Outcome::Finish;
    req->status = RequestStatus::DECODING;
    // Publish under the same salt these blocks were looked up with, so
    // they can only ever be offered to a prompt with the same picture.
    const bool had_image = req->n_vision_tokens > 0 || !req->images.empty() || req->vision_emb;
    if (svc_.kv_manager->prefix_caching_enabled() && (!had_image || req->vision_content_hash != 0)) {
        svc_.kv_manager->register_block_hashes(req->id, req->key_tokens(), req->prefix_salt);
    }
    return Outcome::Continue;
}

}  // namespace imp
