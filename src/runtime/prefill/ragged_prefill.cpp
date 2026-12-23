// Cross-sequence ragged prefill (runtime.prefill_batch, roadmap 0(d)).
//
// A burst of K short prompts otherwise prefills ONE sequence per forward:
// launch-bound (64 layers x ~100 launches at M~120), ~25% of a 32-stream
// burst wave's wall. This path concatenates the next chunk of each eligible
// request into ONE ragged forward: GEMMs/norms/elementwise/RoPE run over the
// concatenated rows, attention and the GDN conv loop per sequence inside the
// executor, the GDN scan batches sequences via the row-offset table (gdn.h
// ragged contract, #1779).
//
// Scope (phase 1): plain text generation only. Vision, embeddings, rerank
// scoring, logprobs and constrained decoding stay serial per request;
// Mamba2/MLA models, MTP, perplexity capture, SWA sizing and
// the ref_kernel GDN route disables the path entirely.

#include "runtime/prefill/ragged_prefill.h"
#include "runtime/prompt_tail.h"
#include "runtime/snapshot_boundary.h"
#include "runtime/engine_internal.h"
#include "runtime/config.h"
#include "runtime/output/output_capture.h"
#include "runtime/lora/lora_rows_bind.h"
#include "runtime/qwen3vl/mrope_binder.h"
#include "runtime/spec/spec_decoder.h"
#include "runtime/stop/stop_and_snapshot.h"
#include "core/config/gdn.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "core/logging.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace imp {

bool RaggedPrefill::enabled(bool perplexity_active, bool vision_input) {
    if (!svc_.rc.runtime.prefill_batch)
        return false;
    if (perplexity_active || svc_.swa_sizing_active)
        return false;
    // The CLI's engine-global image has no per-request owner: serial only.
    if (vision_input)
        return false;
    const Model& model = *svc_.model;
    if (model_ok_ < 0) {
        bool ok = !model.config_.is_mla();
        bool has_gdn = false;
        for (int i = 0; ok && i < model.config_.n_layers; ++i) {
            const auto& ly = model.layer(i);
            if (ly.gdn_gate.data != nullptr)
                has_gdn = true;
            else if (ly.ssm_in.data != nullptr)
                ok = false;  // Mamba2 (run_ssm) has no ragged path
        }
        // GDN ragged rides the fused batched scan; the fp32out/ref routes
        // have no ragged entry (executor throws as defense in depth).
        if (ok && has_gdn && svc_.rc.gdn->ref_kernel)
            ok = false;
        model_ok_ = ok ? 1 : 0;
        if (!ok)
            IMP_LOG_INFO(
                "prefill_batch: model out of scope (Mamba2/MLA or GDN ref_kernel) "
                "— serial prefill");
    }
    return model_ok_ == 1;
}

// The prompt that takes the MTP head prefills serially: the head feeds from its hidden rows per chunk.
bool RaggedPrefill::member_ok(const Request& req, int prompts_this_step) const {
    return req.ragged_prefill_allowed() &&
           !spec_.mtp().takes_prompt(req, prompts_this_step,
                                     spec_.verifier().bv().bound_only ? spec_.verifier().bv().cap_seq : 1);
}

bool RaggedPrefill::rider_ok(const Request& r) const {
    // A decoder bound to the MTP head stays on the decode step, where its per-token feed runs.
    if (r.status != RequestStatus::DECODING || r.output_tokens.empty() || !r.ragged_prefill_allowed() ||
        spec_.mtp().holds_eager(r))
        return false;
    // A hybrid rider needs its live recurrent slot in the ragged slot table.
    if (svc_.ssm_state && !svc_.recurrent_slot_of.contains(r.id))
        return false;
    // The rider's row is a one-token continuation chunk at its context end;
    // the cuBLAS-only attention configs size their S-matrix from it.
    const int kv_bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
    return !svc_.executor ||
           svc_.executor->workspace().max_safe_prefill_chunk(r.context_len() - 1, 1, kv_bs) >= 1;
}

bool RaggedPrefill::riders_admitted(const std::vector<std::shared_ptr<Request>>& decode_batch,
                                    bool pipeline_in_flight, bool constrained_active) const {
    if (decode_batch.empty())
        return false;
    // Only when nothing else owns the decode batch: a pipelined step in flight,
    // the constrained pipeline or the MoE offload manager. A PARKED async runner
    // is fine: step_impl_ resumes a running one before step_prefill is reached.
    // GDN hybrids ride too: riders decode on their live slots through one batched
    // decode conv + scan per layer (exec/gdn_ragged.h); Mamba2 never reaches here (model gate).
    const char* why = nullptr;
    if (pipeline_in_flight)
        why = "decode pipeline in flight";
    else if (constrained_active)
        why = "constrained pipeline";
    else if (svc_.offload_mgr)
        why = "MoE offload";
    const int max_bs = svc_.rc.runtime.max_batch_size;
    if (!why && max_bs > 0 && static_cast<int>(decode_batch.size()) > max_bs)
        why = "decode batch over max_batch_size";
    // Every decoder must qualify: a batch split between riders and a separate
    // decode step would run two forwards, worse than one.
    if (!why)
        for (const auto& r : decode_batch)
            if (!rider_ok(*r)) {
                why = "a decoder the ragged path does not admit";
                break;
            }
    if (why) {
        IMP_LOG_DEBUG("Mixed step refused: %s (%zu decoding)", why, decode_batch.size());
        return false;
    }
    return true;
}

void RaggedPrefill::begin(Wave& w, size_t n_reqs, const std::vector<std::shared_ptr<Request>>* riders,
                          int effective_chunk, int kv_bs) const {
    w.n_riders = riders ? static_cast<int>(riders->size()) : 0;
    w.geoms.reserve(n_reqs + static_cast<size_t>(w.n_riders));
    w.effective_chunk = effective_chunk;
    w.kv_bs = kv_bs;
    w.rows_left = std::min(effective_chunk, svc_.executor->max_tokens()) - w.n_riders;
}

bool RaggedPrefill::plan_chunk(Wave& w, Request& req, const SnapshotInputs& in, Chunk& c) const {
    if (w.rows_left <= 0) {
        w.deferred++;  // stays in sched_prefill_batch_ for the next step
        return false;
    }
    const int kv_bs = w.kv_bs;
    c.total = static_cast<int>(req.input_tokens.size());
    c.offset = req.prefill_offset;

    // Same guards as SerialPrefill::plan: out-of-scope archs cannot chunk,
    // and cuBLAS-only attention configs must fit the S-matrix.
    if (c.offset == 0 && c.total > w.effective_chunk && !in.chunked_prefill) {
        IMP_LOG_ERROR(
            "Prompt has %d tokens but max_tokens=%d on hybrid/out-of-scope arch — "
            "chunked prefill not supported. Cancelling request %d.",
            c.total, w.effective_chunk, req.id);
        req.status = RequestStatus::CANCELLED;
        return false;
    }
    c.eff = w.effective_chunk;
    if (const auto& ex = svc_.executor) {
        if (c.offset == 0 && c.total > kv_bs) {
            int last_off = ((c.total - 1) / kv_bs) * kv_bs;
            if (ex->workspace().max_safe_prefill_chunk(last_off, kv_bs, kv_bs) < kv_bs) {
                IMP_LOG_ERROR(
                    "Prompt (%d tokens) exceeds the chunked-attention workspace for this model "
                    "(S-matrix cap %d) — cancelling request %d.",
                    c.total, ex->attention().attn_scores_cap(), req.id);
                req.status = RequestStatus::CANCELLED;
                return false;
            }
        }
        int max_chunk = ex->workspace().max_safe_prefill_chunk(c.offset, c.eff, kv_bs);
        if (max_chunk > 0 && c.eff > max_chunk)
            c.eff = max_chunk;
    }

    c.chunk_len = c.total - c.offset;
    c.is_last = true;
    if (c.chunk_len > c.eff) {
        c.chunk_len = keep_prompt_tail(c.eff, c.total - c.offset);
        c.is_last = false;
    }
    c.snap_end = stop_.snapshot_end(req, c.offset, in);
    if (const int n = snapshot_chunk_len(c.offset, c.chunk_len, c.is_last, c.snap_end); n != c.chunk_len) {
        c.chunk_len = n;  // both sides >= kMinPromptChunkRows (#2562)
        c.is_last = false;
    }
    if (c.chunk_len > w.rows_left) {
        c.chunk_len = keep_prompt_tail(w.rows_left, c.total - c.offset);
        c.is_last = false;
    }
    c.ctx_len = c.offset + c.chunk_len;
    return true;
}

bool RaggedPrefill::admit_chunk(Wave& w, const std::shared_ptr<Request>& req, Chunk& c, cudaStream_t stream) {
    // A prefix-cache hit advanced offset and recomputed chunk_len: the
    // row budget still binds.
    if (c.chunk_len > w.rows_left) {
        c.chunk_len = keep_prompt_tail(w.rows_left, c.total - c.offset);
        c.is_last = false;
        c.ctx_len = c.offset + c.chunk_len;
    }
    if (c.chunk_len <= 0) {
        w.deferred++;
        return true;
    }
    w.rows_left -= c.chunk_len;

    // Reset (or snapshot-restore) the recurrent state on the first chunk;
    // later chunks carry it forward. Captures the slot for the batched
    // scan / per-seq conv.
    if (!stop_.fill_recurrent_state(*req, w.state, /*reset=*/(c.offset == req->cached_tokens), stream))
        return false;

    w.geoms.push_back({req, c.offset, c.chunk_len, c.ctx_len, c.is_last, c.snap_end, w.state.ssm_seq_id});
    return true;
}

void RaggedPrefill::add_riders(Wave& w, const std::vector<std::shared_ptr<Request>>* riders) const {
    w.n_pf = static_cast<int>(w.geoms.size());
    if (w.n_riders <= 0)
        return;
    // One-row continuation at the context end: the token to feed is the
    // last sampled one, its KV block was prepared by DecodeStep::prepare_kv.
    for (const auto& r : *riders) {
        // A hybrid rider carries its live recurrent slot (state and conv window),
        // exactly like a later chunk of a chunked prefill; slot 0 belongs to someone else.
        int slot = 0;
        if (svc_.ssm_state) {
            auto it = svc_.recurrent_slot_of.find(r->id);
            if (it == svc_.recurrent_slot_of.end())
                throw std::runtime_error(
                    "mixed step: a hybrid rider has no recurrent slot (mixed_rider_ok_ gate)");
            slot = it->second;
        }
        w.geoms.push_back({r, r->context_len() - 1, 1, r->context_len(), false, 0, slot, true});
    }
}

// Host-side concatenated metadata. Pageable H2D sources are captured at
// enqueue time by CUDA semantics, so plain vectors are safe here.
void RaggedPrefill::build_tables_(Wave& w) const {
    const int n_seq = static_cast<int>(w.geoms.size());
    w.total = 0;
    for (const auto& g : w.geoms)
        w.total += g.chunk_len;
    w.h_tok.assign(static_cast<size_t>(w.total), 0);
    w.h_pos.assign(static_cast<size_t>(w.total), 0);
    w.h_soff.assign(static_cast<size_t>(n_seq) + 1, 0);
    w.h_qoff.assign(static_cast<size_t>(n_seq), 0);
    w.h_slots.assign(static_cast<size_t>(n_seq), 0);
    w.h_ctx.assign(static_cast<size_t>(n_seq), 0);
    w.max_blocks = 0;
    for (const auto& g : w.geoms)
        w.max_blocks = std::max(w.max_blocks, svc_.kv_manager->block_table(g.req->id).size());
    w.h_bt.assign(static_cast<size_t>(n_seq) * w.max_blocks, 0);

    int col = 0;
    for (int s = 0; s < n_seq; ++s) {
        const auto& g = w.geoms[s];
        w.h_soff[s] = col;
        w.h_qoff[s] = g.offset;
        w.h_slots[s] = g.slot;
        w.h_ctx[s] = g.ctx_len;
        const auto& bt = svc_.kv_manager->block_table(g.req->id);
        std::copy(bt.begin(), bt.end(), w.h_bt.begin() + static_cast<size_t>(s) * w.max_blocks);
        for (int i = 0; i < g.chunk_len; ++i) {
            w.h_tok[static_cast<size_t>(col) + i] = g.rider ? g.req->output_tokens.back()
                                                            : g.req->input_tokens[g.offset + i];
            w.h_pos[static_cast<size_t>(col) + i] = g.offset + i;
        }
        col += g.chunk_len;
    }
    w.h_soff[n_seq] = col;
}

// Device metadata from the serving metadata pool (engine_kv_cache_init.cpp):
// fixed regions for max_seq_len rows and max_batch_size tables, so a wave
// uploads without allocating (invariant I2, AUDIT_ARCH_2026 B-4). The wave
// is bounded by the row budget and batch size, so the allocs below are a
// fallback for a pool that failed at init, not for an oversized wave.
// meta_own holds the 6 fallback allocations (empty on the pool path): forward_logits and the
// sampling epilogue can throw, the stream-ordered release runs at scope exit and on that unwind.
bool RaggedPrefill::upload_(Wave& w, cudaStream_t stream, int32_t*& d_tok, int*& d_pos, int*& d_bt,
                            int*& d_ctx, int*& d_soff, int*& d_slots) {
    const int n_seq = static_cast<int>(w.geoms.size());
    const bool pooled = pool_.tok != nullptr && w.total <= pool_.rows_cap && n_seq <= pool_.seq_cap &&
                        static_cast<int>(w.max_blocks) <= pool_.bt_cap;
    bool alloc_ok = true;
    if (pooled) {
        d_tok = pool_.tok;
        d_pos = pool_.pos;
        d_bt = pool_.bt;
        d_ctx = pool_.ctx;
        d_soff = pool_.soff;
        d_slots = pool_.slots;
    } else {
        alloc_ok = device_alloc_all_async(stream, dev_req(d_tok, w.h_tok.size() * sizeof(int32_t)),
                                          dev_req(d_pos, w.h_pos.size() * sizeof(int)),
                                          dev_req(d_bt, std::max<size_t>(w.h_bt.size(), 1) * sizeof(int)),
                                          dev_req(d_ctx, w.h_ctx.size() * sizeof(int)),
                                          dev_req(d_soff, w.h_soff.size() * sizeof(int)),
                                          dev_req(d_slots, w.h_slots.size() * sizeof(int))) == cudaSuccess;
        // All six or none: a failed call left every pointer null, the owners stay empty.
        w.meta_own[0].adopt_async(d_tok, w.h_tok.size() * sizeof(int32_t), stream);
        w.meta_own[1].adopt_async(d_pos, w.h_pos.size() * sizeof(int), stream);
        w.meta_own[2].adopt_async(d_bt, std::max<size_t>(w.h_bt.size(), 1) * sizeof(int), stream);
        w.meta_own[3].adopt_async(d_ctx, w.h_ctx.size() * sizeof(int), stream);
        w.meta_own[4].adopt_async(d_soff, w.h_soff.size() * sizeof(int), stream);
        w.meta_own[5].adopt_async(d_slots, w.h_slots.size() * sizeof(int), stream);
    }
    if (!alloc_ok) {
        IMP_LOG_ERROR("prefill_batch: metadata allocation failed — cancelling %d requests", n_seq);
        return false;
    }
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d_tok, w.h_tok.data(), w.h_tok.size() * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(d_pos, w.h_pos.data(), w.h_pos.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
    if (!w.h_bt.empty())
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d_bt, w.h_bt.data(), w.h_bt.size() * sizeof(int),
                                           cudaMemcpyHostToDevice, stream));
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(d_ctx, w.h_ctx.data(), w.h_ctx.size() * sizeof(int), cudaMemcpyHostToDevice, stream));
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d_soff, w.h_soff.data(), w.h_soff.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d_slots, w.h_slots.data(), w.h_slots.size() * sizeof(int),
                                       cudaMemcpyHostToDevice, stream));
    return true;
}

bool RaggedPrefill::forward(Wave& w, Tensor& logits_out, cudaStream_t stream) {
    const int n_seq = static_cast<int>(w.geoms.size());
    build_tables_(w);
    int32_t* d_tok = nullptr;
    int* d_pos = nullptr;
    int* d_bt = nullptr;
    int* d_ctx = nullptr;
    int* d_soff = nullptr;
    int* d_slots = nullptr;
    if (!upload_(w, stream, d_tok, d_pos, d_bt, d_ctx, d_soff, d_slots))
        return false;

    InferenceState& state = w.state;
    state.token_ids = d_tok;
    state.positions = d_pos;
    state.n_tokens = w.total;
    state.kv_cache = svc_.kv_cache;
    state.block_tables = d_bt;
    state.context_lens = d_ctx;
    state.max_context_len = *std::max_element(w.h_ctx.begin(), w.h_ctx.end());
    state.n_sequences = n_seq;
    state.max_blocks_per_seq = static_cast<int>(w.max_blocks);
    state.is_prefill = true;
    state.prefill_offset = 0;  // per-seq offsets carry the truth (h_seq_q_offsets)
    state.seq_offsets = d_soff;
    state.h_seq_offsets = w.h_soff.data();
    state.h_seq_q_offsets = w.h_qoff.data();
    // The riders are the trailing geoms: run_attention decodes them as one
    // paged batch (inference_state.h, n_riders).
    state.n_riders = w.n_riders;
    state.rider_max_context_len = 0;
    for (int s = w.n_pf; s < n_seq; ++s)
        state.rider_max_context_len = std::max(state.rider_max_context_len, w.h_ctx[static_cast<size_t>(s)]);
    if (svc_.ssm_state) {
        state.h_ssm_slots = w.h_slots.data();
        state.ssm_seq_slots = d_slots;
        state.ssm_n_seq = n_seq;
        state.ssm_seq_id = w.h_slots[0];
    }
    // M-RoPE models bind the concatenated per-request axis rows; text-only
    // requests produce the plain ascending positions, bit-identical to the
    // single-axis path.
    {
        std::vector<std::shared_ptr<Request>> rr;
        std::vector<int> ro, rl;
        rr.reserve(w.geoms.size());
        for (const auto& g : w.geoms) {
            rr.push_back(g.req);
            ro.push_back(g.offset);
            rl.push_back(g.chunk_len);
        }
        mrope_.bind_prefill_ragged(state, rr, ro, rl, w.total, stream);
        lora_bind_rows(*svc_.executor, rr, rl, stream);  // mixed-adapter rows, riders included (row 129)
    }

    svc_.executor->workspace().arena().resize_workspace(w.total, stream);
    if (!stage_ple_(w, stream)) {
        IMP_LOG_ERROR("prefill_batch: PLE staging refused %d rows: cancelling %d requests", w.total, n_seq);
        return false;
    }

    IMP_LOG_DEBUG("Ragged prefill: %d seqs, %d rows (chunk cap %d, %d riders)", n_seq, w.total,
                  w.effective_chunk, w.n_riders);

    counters_.max_seqs.store(std::max(n_seq, counters_.max_seqs.load(std::memory_order_relaxed)),
                             std::memory_order_relaxed);
    svc_.executor->forward_logits(state, logits_out, stream);
    return true;
}

bool RaggedPrefill::stage_ple_(Wave& w, cudaStream_t stream) const {
    if (svc_.model->ngram_table() == nullptr)
        return true;
    LayerExtras& lx = svc_.executor->layer_extras();
    const int ctx_len = lx.ple_context_len();
    const int n_seq = static_cast<int>(w.geoms.size());
    const int32_t eos = svc_.model->config().ple_eos_token_id;
    std::vector<int32_t>& ctx = lx.ngram_step_scratch();
    ctx.assign(static_cast<size_t>(n_seq) * ctx_len, 0);
    for (int s = 0; s < n_seq; ++s) {
        const Request& r = *w.geoms[static_cast<size_t>(s)].req;
        // A rider's row is at context_len - 1, a member's at its chunk offset: both inside the history.
        (void)ngram_context_at(r.input_tokens.data(), static_cast<int>(r.input_tokens.size()),
                               r.output_tokens.data(), static_cast<int>(r.output_tokens.size()),
                               w.h_qoff[static_cast<size_t>(s)], ctx_len, eos,
                               ctx.data() + (static_cast<size_t>(s) * ctx_len));
    }
    w.state.ple_host_ready = lx.ple_stage_ragged(w.h_tok.data(), w.h_soff.data(), n_seq, ctx.data(), stream);
    return w.state.ple_host_ready;
}

// Per-request epilogue. Logits row s belongs to sequence s (forward_logits
// compacted each sequence's last row).
bool RaggedPrefill::finish_row(Wave& w, int s, const Tensor& logits, cudaStream_t stream) {
    auto& g = w.geoms[s];
    auto& req = g.req;
    req->prefill_offset = g.offset + g.chunk_len;
    IMP_LOG_DEBUG("Ragged prefill: req %d chunk [%d, %d) of %d", req->id, g.offset, req->prefill_offset,
                  static_cast<int>(req->input_tokens.size()));
    if (g.snap_end > 0 && req->prefill_offset == g.snap_end) {
        stop_.maybe_save_recurrent_snapshot(*req, g.snap_end, stream);
        stop_.maybe_save_swa_snapshot_span(req->id, req->key_tokens(), req->prefix_salt, stream,
                                           /*hard_sync=*/false, kMinPromptChunkRows);
    }
    return g.is_last && last_row_(*req, logits.slice(s, s + 1), stream);
}

// Last-chunk epilogue of one ragged row: score capture, or sample + stop check. true = finish.
bool RaggedPrefill::last_row_(Request& req, const Tensor& row, cudaStream_t stream) {
    // Score row (#2198 shared): candidate logits of its last position, no sampling.
    if (!req.score_token_ids.empty()) {
        OutputCapture::score_capture(req, row, stream);
        return true;
    }
    InferenceState sst;
    sst.is_prefill = true;
    sst.n_sequences = 1;
    stop_.fill_sampling_params(req, sst);
    stop_.upload_penalties(req, sst, stream);
    auto sampled = svc_.executor->sampler().sample_from_logits(row, sst, stream);
    const int32_t next_token = sampled[0];
    if (req.mirostat == 2)
        req.mirostat_mu = sst.mirostat_mu;

    req.output_tokens.push_back(next_token);
    stop_.track_think_state(req, next_token);

    if (stop_.should_stop(req, next_token) || static_cast<int>(req.output_tokens.size()) >= req.max_tokens)
        return true;
    req.status = RequestStatus::DECODING;
    if (svc_.kv_manager->prefix_caching_enabled())
        svc_.kv_manager->register_block_hashes(req.id, req.key_tokens(), req.prefix_salt);
    return false;
}

InferenceState RaggedPrefill::rider_state(const std::vector<std::shared_ptr<Request>>& riders) const {
    InferenceState dstate;
    dstate.is_prefill = false;
    dstate.n_sequences = 1;
    dstate.kv_cache = svc_.kv_cache;
    stop_.fill_sampling_params(*riders[0], dstate);
    dstate.seed = engine_internal::compute_step_seed(*riders[0]);
    return dstate;
}

}  // namespace imp
