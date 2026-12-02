#include "runtime/engine.h"
#include "memory/recurrent_snapshot_store.h"
#include "runtime/token_recycle_draft.h"
#include "runtime/constraint_manager.h"
#include "runtime/kv_fp8_scale_init.h"
#include "memory/buffer.h"
#include "vision/gemma4v_vision_load.h"
#include "vision/image_processor.h"
#include "vision/qwen3vl_vision_load.h"
#include "vision/vision_pipeline.h"
#include "runtime/request.h"
#include "runtime/dspark_drafter.h"
#include "lora/lora_adapter.h"
#include "runtime/engine_looped.h"  // ~Engine: looped_
#include "exec/inkling_forward.h"  // InklingRuntime, kInklingLoraTargets
#include "runtime/engine_internal.h"
#include "runtime/think_stop_logic.h"
#include "runtime/config.h"
#include "core/dispatch_policy.h"
#include "core/process_diag.h"
#include "runtime/process_diag_install.h"
#include "runtime/vram_budget.h"
#include "runtime/snapshot_host_default.h"
#include "memory/weight_snapshot.h"
#include "runtime/batch.h"
#include "runtime/spec_corpus.h"
#include "compute/mtp_forward.h"
#include "compute/rope.h"  // rope_yarn_corr_dims (MTP rope-scaling parity)
#include "compute/encoder_forward.h"
#include "memory/kv_cache.h"
#include "memory/mem_account.h"
#include "memory/engine_arena.h"
#include "memory/graph_slots.h"
#include "memory/plan.h"
#include "exec/expert_batch_policy.h"
#include "exec/workspace_sizes.h"
#include "memory/backend.h"
#include "memory/vram_query.h"
#include "model/gguf_loader.h"
#include "model/chat_template.h"
#include "model/image_placeholders.h"
#include "runtime/vision_cache_keys.h"
#include "compute/attention_apa.h"
#include "compute/attention_ra2.h"
#include "compute/gemm.h"
#include "compute/mmq_q8_imma.h"
#include "compute/gemm_capture_fp16_sm120.h"
#include "compute/gemm_grouped_nvfp4_tile.h"
#include "compute/attention_cublas.h"
#include "compute/gemm_grouped.h"
#include "compute/sampling.h"
#include "compute/attention.h"
#include "compute/layernorm.h"
#include "core/logging.h"
#include "core/cuda_static_reset.h"

#include <bit>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <functional>
#include <vector>

namespace imp {

// File-local helpers live in runtime/engine_internal.h, shared by the
// per-subsystem engine_*.cpp translation units.

namespace {
// After warmup's raise_ceiling (it refuses once the worker runs). Needs relaxed capture (cuda_graph.cu):
// a global capture would forbid the worker's driver calls while the engine captures. The retry window
// starts with serving: init growth (replan) always reads free VRAM.
void start_kv_grow_ahead(KVCache* kv, int idle_release_s) {
    if (kv == nullptr)
        return;
    kv->set_grow_retry_ms(cfg::kKvGrowRetryMs);
    kv->set_idle_release_ms(idle_release_s * 1000);
    kv->start_grow_ahead();
}
}  // namespace

void MtpDraftWorkspaceDeleter::operator()(MtpDraftWorkspace* ws) const noexcept { delete ws; }
void EncoderWorkspaceDeleter::operator()(EncoderWorkspace* ws) const noexcept { delete ws; }

Engine::Engine()
    : runtime_config_owner_(std::make_unique<RuntimeConfig>()),
      runtime_config_(*runtime_config_owner_),
      dispatch_policy_owner_(std::make_unique<DispatchPolicy>()),
      dispatch_policy_(*dispatch_policy_owner_) {}

Engine::~Engine() {
    // The last step's work can still be queued (a pipelined decode step), and VMM-backed
    // regions (engine arena, lazy pools) unmap with no implicit sync: drain first (#2275).
    IMP_CUDA_CHECK_LOG(cudaDeviceSynchronize());
    // Cross-model CUDA-error-leak guard: the CUDA error state is per primary
    // context, NOT per Engine, so a sticky error from this model's workload
    // survives imp_context_free/imp_model_free and corrupts the NEXT model's
    // first cudaGetLastError()-guarded kernel (e.g. sampling_topk_topp.cu). Drain it here.
    if (cudaError_t leaked = cudaGetLastError(); leaked != cudaSuccess) {
        IMP_LOG_WARN(
            "Engine teardown: cleared a leaked CUDA error (%s) so it cannot "
            "corrupt the next model loaded in this process",
            cudaGetErrorString(leaked));
    }

    if (touch_audit_)
        touch_audit_->report(vram_alloc_, "shutdown");
    // Phase-0 VRAM audit: stop the peak sampler and emit the final table.
    // Teardown allocates nothing but frees plenty; leaving the process in
    // Serving would make the next engine's init look like an I2 violation.
    set_alloc_phase(AllocPhase::Loading);
    free_batch_verify_bufs_();
    if (const uint64_t n = steady_state_allocations(); n > 0) {
        IMP_LOG_WARN(
            "I2: %llu device allocation(s) were made while serving — "
            "see the per-tag warnings above (criterion 3 requires zero)",
            static_cast<unsigned long long>(n));
    }
    MemAccount::instance().sampler_stop();
    MemAccount::instance().report("shutdown");
    engine_arena_close();
    // The arena is gone; every module static that took a slice from it now
    // dangles. reset_static_cuda_state() re-arms them (previously wired only to
    // imp_api_suspend.cpp, so a second engine reused freed memory via
    // gemm_init()'s `if (!s_workspace)` guard). Must run AFTER the arena closes.
    reset_static_cuda_state();

    // Save prefix cache to disk before shutdown (dense only: hybrid reuse
    // needs recurrent snapshots, which are device-resident and not persisted)
    if (kv_manager_ && !config_.prefix_cache_path.empty() && kv_manager_->prefix_caching_enabled() &&
        !ssm_state_) {
        kv_manager_->save_prefix_cache(config_.prefix_cache_path,
                                       prefix_cache_fingerprint(model_fingerprint_(), rt_.kv_cache_dtype,
                                                                runtime_config_),
                                       stream_);
    }

    gemm_cleanup();
    sampling_cleanup();
    if (async_graph_runner_.is_setup()) {
        async_graph_runner_.cleanup();
    }
    async_graph_runner_.drop_spare();
    // Strictly after the runner teardown above: closing the pool frees the
    // slots, so an outstanding lease here means something still holds
    // addresses into memory about to go away. The pool logs that as an error.
    graph_slot_pool().close();
    release_async_block_tables_();
    // The constrained pipeline's pinned landing and event outlive one
    // pipeline (teardown keeps them); this is their one release.
    cpipe_.h_token.reset();
    cpipe_.ev.reset();
    // VramOwned members: reset() here keeps the release order of the hand-written frees it replaced.
    swa_snap_slab_.reset();
    d_ssm_seq_slots_.reset();
    mrope_.free_buffers();
    d_penalty_tokens_.reset();
    d_penalty_hist_.reset();  // had no release before; the owner also frees at member teardown
    d_embed_pool_scratch_.reset();
    d_token_is_whitespace_.reset();
    abandon_decode_pipeline();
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
    log_spec_stats_();
    free_spec_buffers_();
    prefill_pool_.reset();
    pf_staging_evt_.reset();
    // Encoder embedder workspace cleanup (#836)
    if (encoder_ws_storage_) {
        imp::encoder_workspace_free(*encoder_ws_storage_);
        encoder_ws_storage_.reset();
    }
    if (mtp_ws_storage_) {
        imp::mtp_workspace_free(*mtp_ws_storage_);
        mtp_ws_storage_.reset();
        mtp_spec_k_ = 0;
    }
    // stream_, prefill_done_, decode_done_ cleaned up by CudaStream/CudaEvent RAII
    // vision_ cleaned up by VisionPipeline RAII
}


// (mtp_prefill_prompt -> per-chunk mtp_prefill_feed_chunk in engine_spec_mtp.cpp.)

bool Engine::encoder_embed(std::span<const int32_t> tokens, std::vector<float>& out) {
    if (encoder_ws_storage_ == nullptr || !model_) {
        IMP_LOG_ERROR("encoder_embed: no encoder workspace (not an encoder model?)");
        return false;
    }
    auto* ews = encoder_ws_storage_.get();
    out.resize(model_->config_.d_model);
    return imp::encoder_embed(*model_, *ews, tokens, out.data(), stream_);
}

int Engine::encoder_max_tokens() const {
    return encoder_ws_storage_ ? encoder_ws_storage_->max_tokens : 0;
}

cudaStream_t Engine::prefill_stream() const { return stream_; }

cudaStream_t Engine::decode_stream() const { return stream_; }

void Engine::release_request_tables_(Request& req, bool finished) {
    // The 5 rows behind a device or a foreign owner; the 3 host containers go in by reference.
    if (request_tables_.empty())
        request_tables_ = make_request_table_list(EngineRequestTables<SuffixDraftIndex>{
            .kv_sequence = {.name = "kv_sequence",
                            .holds = [this](int id) { return !kv_manager_->block_table(id).empty(); },
                            .release = [this](int id, const Request*) { kv_manager_->free_sequence(id); }},
            .verify_spare_of = bv_.spare_of,
            .verify_spare_free = bv_.free,
            .phrase_ban_state = {.name = "phrase_ban_state",
                                 .holds = [this](int id) { return phrase_rec_.contains(id); },
                                 .release = [this](int id, const Request*) { phrase_release_(id); }},
            .snapshot_protection = {.name = "snapshot_protection",
                                    .holds = {},
                                    .release =
                                        [this](int id, const Request*) {
                                            if (recurrent_snapshots_)
                                                recurrent_snapshots_->unprotect(id);
                                        }},
            .recurrent_slot_of = recurrent_slot_of_,
            .recurrent_slot_free = free_recurrent_slots_,
            .mtp_bind = {.name = "mtp_bind",
                         .holds = [this](int id) { return mtp_bound(mtp_active_, mtp_pool_, id); },
                         .release =
                             [this](int id, const Request* fin) {
                                 // Finish only: the slot's history covers the whole answer for the next turn.
                                 if (fin != nullptr)
                                     mtp_carry_flush_(*fin);
                                 mtp_release_(id);
                             }},
            .spec_suffix_index = spec_suffix_idx_,
            .inkling_slot = {.name = "inkling_slot",
                             .holds =
                                 [this](int id) {
                                     const InklingSlotTable* t = executor_ ? executor_->inkling_slots()
                                                                           : nullptr;
                                     return t && t->find(id) >= 0;
                                 },
                             .release =
                                 [this](int id, const Request*) {
                                     if (InklingSlotTable* t = executor_ ? executor_->inkling_slots()
                                                                         : nullptr)
                                         t->release(id);
                                 }},
        });
    request_tables_.release_all(req.id, finished ? &req : nullptr);
    if (const char* left = request_tables_.first_holding(req.id))
        IMP_LOG_ERROR("request %d: table %s still holds an entry after its teardown", req.id, left);
    // State on the request itself: snapshot buffers, the swapped KV copy, the grammar.
    req.recurrent_restore.reset();
    req.swa_restore.reset();
    req.kv_swap.reset();
    if (req.constraints)
        constraints_return_(std::move(req.constraints));
}

std::shared_ptr<Request> Engine::held_request_(int id) const {
    const auto live = [id](const std::shared_ptr<Request>& r) {
        return r && r->id == id && r->status != RequestStatus::FINISHED &&
               r->status != RequestStatus::CANCELLED;
    };
    if (scheduler_)
        if (auto r = scheduler_->find(id); live(r))
            return r;
    if (auto r = steering_.cfg_find(live))  // guidance: owners held, shadows
        return r;
    for (const auto* lane : {&async_graph_req_, &cpipe_.req})
        if (live(*lane))
            return *lane;
    return nullptr;
}

bool Engine::graph_burst_holds(int req_id) const {
    return async_parked_req_id_ == req_id || (async_graph_req_ && async_graph_req_->id == req_id);
}

void Engine::async_graph_abandon_() {
    // Stream sync, not the done flag: the burst has no device-side abort, it runs to its limit.
    async_graph_runner_.finish_burst_blocking(decode_stream());
    async_graph_runner_.cleanup();
    release_async_block_tables_();
    async_parked_req_id_ = -1;
    async_graph_req_ = nullptr;
    async_pending_tokens_.clear();
    async_pending_cursor_ = 0;
}

bool Engine::cancel_request(const std::shared_ptr<Request>& req, CancelLanes lanes) {
    // Same object, not only the same id: a never-admitted Request carries the default id 0.
    if (!req || held_request_(req->id) != req)
        return false;
    // 1. Lanes: nothing on the device may still read or write the KV blocks and the recurrent
    //    slot freed in step 4. Wait collects all 3 (pipelined step, graph burst, constrained forward).
    if (lanes == CancelLanes::Wait) {
        drain_decode_pipeline();
        if (req->status == RequestStatus::FINISHED)
            return true;  // its last token was in the collected step: finished and released there
        if (async_graph_req_ == req || async_parked_req_id_ == req->id)
            async_graph_abandon_();
        if (cpipe_.active && cpipe_.req == req)
            teardown_constrained_pipeline(/*synchronize=*/true);
    }
    // 2. Terminal status first: finish_request and every lane's harvest refuse a CANCELLED request.
    req->status = RequestStatus::CANCELLED;
    // 3. The slot it holds is zeroed, never `id % cap` (recurrent_slot.h): stream-ordered behind step 1.
    if (ssm_state_)
        if (const auto slot = recurrent_slot_for_reset(recurrent_slot_of_, req->id))
            ssm_state_->reset_sequence(*slot, stream_);
    // 4. Every per-request table, through the list finish_request uses.
    release_request_tables_(*req, /*finished=*/false);
    return true;
}

void Engine::clear_recurrent_snapshots() {
    if (recurrent_snapshots_)
        recurrent_snapshots_->clear();
}

void Engine::reset_batch_pool_cache() { decode_batch_pool_.reset_upload_cache(); }

// Request reset, not a forward change: no graph epoch bump, the decode pool and completed prefill
// graphs stay (inputs upload per step; a pool recapture costs ~100 ms per reset). A changed
// forward or a moved address goes through invalidate_forward_graphs().
void Engine::invalidate_graphs() {
    // Exception/reset path: an in-flight pipelined decode step must not be
    // waited on (the context may be poisoned), drop it and release the
    // deferred KV so the sequences don't leak blocks.
    abandon_decode_pipeline();

    // Preserve decode_graph_pool_ across context resets: decode-step topology
    // (forward_logits) doesn't change between requests, inputs upload fresh
    // each step via the batch pool. Re-capturing every reset costs ~100ms.
    //
    // The conditional graph runner MUST be invalidated: it captures the full
    // decode loop including token feedback, stop conditions, and request-specific
    // KV block pointers.
    if (async_graph_runner_.is_setup()) {
        async_graph_runner_.cleanup();
    }
    async_graph_runner_.drop_spare();
    async_graph_req_ = nullptr;
    async_pending_tokens_.clear();
    async_pending_cursor_ = 0;

    // The pipelined constrained decode holds a captured forward graph plus
    // request-specific device state, same invalidation requirement as the
    // conditional runner.
    if (cpipe_.active)
        teardown_constrained_pipeline(/*synchronize=*/true);

    // Captured verify-chunk graphs (#847) baked the forward as well (incl.
    // any active LoRA kernels/pointers), recapture costs two verify steps.
    free_spec_graphs_();
    // Verify-in-loop (#1055): an in-flight burst must complete before its
    // baked buffers/KV go away; the runner recaptures lazily afterwards.

    // #874 safety net: an exception unwound past an active prefill-chunk
    // capture leaves the stream in capture state, wedging the server
    // permanently. Close any stray capture and drop the prefill runner then.
    // A completed prefill graph stays: it bakes only pool buffers whose
    // contents are uploaded per request (dropping it on every imp_context_reset
    // re-captured and re-instantiated each prefill, 14.6 ms per pp512 on Qwen3-30B).
    cudaStreamCaptureStatus pf_capture = cudaStreamCaptureStatusNone;
    if (prefill_stream() && cudaStreamIsCapturing(prefill_stream(), &pf_capture) == cudaSuccess &&
        pf_capture != cudaStreamCaptureStatusNone)
        prefill_graphs_.invalidate_all();
    abort_stream_capture(prefill_stream());
}

void Engine::invalidate_forward_graphs(const char* reason) {
    // I3: the bump is what every capture family checks before replay (8 capture sites). The eager
    // teardown below covers in-flight state and the 2 runner families that need 1 eager step first.
    const uint64_t epoch = bump_graph_epoch();
    invalidate_graphs();
    prefill_graphs_.invalidate_all();
    for (auto& g : decode_graph_pool_)
        g.invalidate();
    IMP_LOG_INFO("forward graphs invalidated (%s): graph epoch -> %llu", reason,
                 static_cast<unsigned long long>(epoch));
}

int Engine::lora_load(const std::string& path) {
    if (looped_) {
        IMP_LOG_ERROR("lora: %s refused, the Looped adapter owns the LoRA slot", path.c_str());
        return 0;
    }
    if (!caps_.lora) {
        IMP_LOG_ERROR("lora: %s refused, the loaded forward applies no adapter", path.c_str());
        return 0;
    }
    // Inkling's forward adapts q / k / v / o of its own layers (exec/inkling_registry.h), nothing else.
    const InklingRuntime* ink = executor_ ? executor_->inkling_runtime() : nullptr;
    const int n_layers = ink ? ink->w.cfg.n_layers : (model_ ? model_->n_layers() : 0);
    auto a = std::make_unique<LoraAdapter>();
    a->set_targets(ink ? kInklingLoraTargets : LoraTargets{});
    if (!a->load(path, n_layers))
        return 0;
    // The adapter's declared widths become kernel extents (K is read from the
    // projection input, N written to its output), so they are held against
    // the base model here, not discovered on device (AUDIT_ARCH_2026 F1-6).
    if (model_) {
        const auto& cfg = model_->config();
        const int hd = cfg.head_dim > 0 ? cfg.head_dim : cfg.d_model / std::max(cfg.n_heads, 1);
        LoraDims dims = ink ? inkling_lora_dims(ink->w.cfg)
                            : LoraDims{cfg.d_model, cfg.n_heads * hd, cfg.n_kv_heads * hd, cfg.d_ff};
        if (!ink)
            for (int l = 0; l < model_->n_layers(); ++l) {
                const TransformerLayer& ly = model_->layer(l);
                if (ly.wq.data != nullptr && ly.wq.shape[0] > static_cast<int64_t>(dims.q_out))
                    dims.q_proj_out = static_cast<int>(ly.wq.shape[0]);  // q rows + per-head output gate
                if (ly.gdn_gate.data != nullptr) {
                    dims.gdn_qkv = cfg.ssm_conv_channels();
                    dims.gdn_inner = cfg.ssm_inner_size;
                    dims.gdn_heads = cfg.ssm_dt_rank;
                }
            }
        std::string why;
        if (!a->check_dims(dims, &why)) {
            IMP_LOG_ERROR("LoRA: %s refused: %s", path.c_str(), why.c_str());
            return 0;
        }
    }
    // I2: the rank scratch now, not when a request switches to the adapter.
    if (executor_ && !executor_->reserve_lora_scratch(a->max_rank())) {
        IMP_LOG_ERROR("LoRA: %s refused: no VRAM for its rank scratch", path.c_str());
        return 0;
    }
    lora_adapters_.push_back(std::move(a));
    return static_cast<int>(lora_adapters_.size());  // 1-based id
}

bool Engine::lora_set(int id) {
    if (looped_)
        return id == 0;  // the Looped adapter stays active
    if (id < 0 || id > static_cast<int>(lora_adapters_.size()))
        return false;
    if (id > 0 && !lora_adapters_[id - 1])
        return false;  // unloaded slot
    if (id == active_lora_)
        return true;
    active_lora_ = id;
    executor_->set_lora(id == 0 ? nullptr : lora_adapters_[id - 1].get());
    // Captured graphs hold the previous forward (with/without the LoRA kernels, the old adapter's pointers).
    invalidate_forward_graphs("lora_set");
    IMP_LOG_INFO("LoRA: active adapter -> %d%s", id, id == 0 ? " (base)" : "");
    return true;
}

bool Engine::lora_unload(int id) {
    if (id <= 0 || id > static_cast<int>(lora_adapters_.size()) || !lora_adapters_[id - 1])
        return false;
    if (id == active_lora_ && !lora_set(0))
        return false;
    lora_adapters_[id - 1].reset();
    IMP_LOG_INFO("LoRA: adapter %d unloaded", id);
    return true;
}

// Seed of the prefix-cache hash chain: the image it carries and the adapter it
// runs under. Two prompts with the same tokens but a different image or LoRA
// adapter must never share KV (AUDIT_ARCH_2026 E-1). 0 for plain text/base model.
// Computed once at admission; five call sites read it and must agree.
size_t Engine::prefix_salt_(const Request& req) const {
    size_t salt = req.cache_key_tokens.empty() ? req.vision_content_hash : 0;
    if (active_lora_ != 0)
        salt ^= (static_cast<size_t>(active_lora_) + 1) * 0x9E3779B97F4A7C15ULL;
    salt ^= steering_.control_vector_salt();   // steered KV must not serve an unsteered prompt
    for (const auto& [id, v] : req.sae_clamp)  // SAE clamps edit the prompt's residual too (row 116)
        salt = (salt ^ (static_cast<size_t>(id) * 0x9E3779B97F4A7C15ULL) ^ std::bit_cast<uint32_t>(v)) *
               0xBF58476D1CE4E5B9ULL;
    return salt;
}

// Placeholder id of the request's pictures: Qwen pad (video folded into it), mmproj soft token,
// audio token. Needs a content hash; otherwise the request stays out of the cache (salt path).
void Engine::bind_cache_key_tokens_(Request& req) const {
    req.cache_key_tokens.clear();
    if (req.vision_content_hash == 0)
        return;
    int32_t pad = -1;
    if (!req.qwen_patches.empty())
        pad = qwen_image_pad_id_;
    else if (!req.images.empty())
        pad = vision_.soft_token_id();
    else if (!req.audios.empty())
        pad = audio_.audio_token_id();
    if (pad < 0)
        return;
    req.cache_key_tokens = vision_cache_key_tokens(req.input_tokens, pad, req.vision_part_hashes,
                                                   req.vision_content_hash);
}

size_t Engine::effective_free_vram() const {
    // Budget-aware view (installed in init from config_.vram_budget_mb): uses
    // vram_query's process baseline delta, not global device usage, so a
    // co-tenant server's memory is never mis-charged to this process.
    // imp's own books, not the device (I4): the plan's budget input is identical on identical starts.
    const size_t free_mem = vram_planned_free_bytes();
    vram_i4_probe("plan_budget_input");
    return free_mem;
}

void Engine::finish_request(std::shared_ptr<Request>& req) {
    // CANCELLED is terminal: its tables were released by the cancel, a late harvest finishes nothing.
    if (req->status == RequestStatus::CANCELLED)
        return;
    req->status = RequestStatus::FINISHED;
    finish_request_release_(req);
}

// KV/slot release half of finish_request, split out so pipelined batched
// decode can mark a row FINISHED while deferring the KV free until the
// in-flight chained step (which still writes this row's next slot) completes (bd_pipe_.deferred_release).
void Engine::finish_request_release_(std::shared_ptr<Request>& req) {
    // Publish under the salt the prefill looked these blocks up with (image
    // hash, adapter); an image request without a hash was refused the cache
    // at prefill and must not enter it here either.
    const bool had_image = req->n_vision_tokens > 0 || !req->images.empty() || req->vision_emb;
    if (kv_manager_->prefix_caching_enabled() && (!had_image || req->vision_content_hash != 0)) {
        // Register input AND generated tokens, minus the final sampled token
        // (never forwarded, no KV entry; the spec-verify bonus token is the
        // same). Hashing the live reply KV turns the next agent turn's resend
        // into a prefix-cache hit instead of a full re-prefill. runtime.deterministic: prompt only, the
        // reply's KV and state came from the decode kernels and a hit on them differs from a prefill.
        if (req->output_tokens.size() > 1 && !runtime_config_.runtime.deterministic) {
            // Pipelined rows (drain): the chained step forwarded the final token
            // too, so its KV row and state are there and the span includes it.
            const size_t keep = bd_pipe_.draining_release ? 0 : 1;
            // Cache keys of the forwarded span (pictures keyed by content, Request::key_tokens).
            const auto keys = req->key_tokens();
            std::vector<int32_t> forwarded;
            forwarded.reserve(keys.size() + req->output_tokens.size() - keep);
            forwarded.insert(forwarded.end(), keys.begin(), keys.end());
            forwarded.insert(forwarded.end(), req->output_tokens.begin(), req->output_tokens.end() - keep);
            kv_manager_->register_block_hashes(req->id, forwarded, req->prefix_salt);
            // SWA window snapshot over the SAME span: without it the hashed
            // generated blocks are unusable under SWA sizing (reuse limit stops
            // at the last snapshot boundary). Must run before free_sequence
            // recycles the blocks; hard_sync because they're re-allocatable the moment it returns.
            maybe_save_swa_snapshot_span_(req->id, forwarded, stream_, /*hard_sync=*/true);
            // Hybrid twin: the recurrent state over the same span, so the next
            // turn restores at the end of this reply instead of at the prompt boundary.
            maybe_save_transcript_snapshot_(*req, forwarded, stream_);
            inkling_save_snapshot_(*req, forwarded, stream_);
        } else {
            kv_manager_->register_block_hashes(req->id, req->key_tokens(), req->prefix_salt);
            inkling_save_snapshot_(*req, req->key_tokens(), stream_);
        }
        // cache_control / cache_prompt: protect the prompt's full blocks from
        // eviction (must run before free_sequence, pinning needs the live block
        // table). A breakpoint boundary (#1046) caps the pin at the last cache_control marker.
        if (req->pin_kv_prefix) {
            int pin_tokens = static_cast<int>(req->input_tokens.size());
            if (req->pin_kv_prefix_tokens >= 0 && req->pin_kv_prefix_tokens < pin_tokens)
                pin_tokens = req->pin_kv_prefix_tokens;
            int full_blocks = pin_tokens / kv_manager_->kv_cache()->block_size();
            if (full_blocks > 0)
                kv_manager_->pin_prefix(req->id, full_blocks);
        }
        // session_id (#2407): the prompt's full blocks become the session's pin. Pin budget 0 = off.
        if (!req->session_id.empty() &&
            config_.prefix_pin_budget_pct.value_or(kPrefixPinBudgetPctDefault) > 0) {
            const int64_t now_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                       std::chrono::steady_clock::now().time_since_epoch())
                                       .count();
            kv_manager_->pin_session(req->session_id, req->id,
                                     static_cast<int>(req->input_tokens.size()) /
                                         kv_manager_->kv_cache()->block_size(),
                                     now_ms);
        }
    }
    release_request_tables_(*req, /*finished=*/true);
    // Server visibility: the engine outlives requests, so cumulative
    // speculation telemetry is logged per request end (no-op when idle).
    if (spec_any_drafter_enabled_(*req))
        log_spec_stats_();
}

void Engine::cancel_sequence_(const std::shared_ptr<Request>& req) {
    // Same list as finish_request (#1632). Finish-only steps stay there: block hashes, prefix
    // pins, transcript snapshot, MTP carry flush, speculation telemetry.
    release_request_tables_(*req, /*finished=*/false);
}

void Engine::score_capture_(Request& req, const Tensor& logits, cudaStream_t stream) {
    if (req.score_token_ids.empty() || logits.data == nullptr)
        return;
    // logits is [n_rows, vocab]; a cross-encoder's verdict lives at the LAST
    // position, which is the row the sampler would have used.
    const int64_t n_rows = logits.ndim >= 2 ? logits.shape[0] : 1;
    const int64_t vocab = logits.ndim >= 2 ? logits.shape[1] : logits.shape[0];
    const float* last_row = static_cast<const float*>(logits.data) +
                            (static_cast<size_t>(n_rows - 1) * static_cast<size_t>(vocab));
    req.score_out.assign(req.score_token_ids.size(), 0.0f);
    // One D2H per id: the ids are a handful (yes/no), so a full-row copy would
    // move 600 KB to read 8 bytes.
    for (size_t i = 0; i < req.score_token_ids.size(); i++) {
        const int32_t id = req.score_token_ids[i];
        if (id < 0 || id >= static_cast<int32_t>(vocab))
            continue;
        IMP_CUDA_CHECK_LOG(
            cudaMemcpyAsync(&req.score_out[i], last_row + id, sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
}

void Engine::ensure_constraints_(const std::shared_ptr<Request>& req) {
    const bool tool_enforced = !req->tool_constraint_tools.empty();
    const bool regex_enforced = !req->regex_pattern.empty();
    const bool grammar_enforced = !req->grammar.empty();
    if (!(req->json_mode || !req->json_schema.empty() || tool_enforced || regex_enforced ||
          grammar_enforced) ||
        req->constraints)
        return;

    // Pool key: tool-enforced requests key by their tool-call signature so a
    // pooled manager with matching classified tables is reused (#1002). A
    // regex/grammar request keys by its source for the same reason.
    const std::string pool_key_regex = regex_enforced ? ("regex:" + req->regex_pattern) : std::string();
    const std::string pool_key_grammar = grammar_enforced ? ("gbnf:" + req->grammar) : std::string();
    const std::string pool_key = tool_enforced ? ConstraintManager::tool_call_key(req->tool_constraint_tools,
                                                                                  req->tool_envelope_open,
                                                                                  req->tool_envelope_close,
                                                                                  req->tool_constraint_xml)
                                 : regex_enforced   ? pool_key_regex
                                 : grammar_enforced ? pool_key_grammar
                                                    : req->json_schema;
    req->constraints = constraints_checkout_(pool_key);

    bool enforced = false;
    if (tool_enforced)
        enforced = req->constraints->prepare_tool_call(req->tool_constraint_tools, req->tool_envelope_open,
                                                       req->tool_envelope_close, model_->tokenizer(),
                                                       /*thinking_open=*/req->in_think_block,
                                                       req->tool_constraint_optional, req->tool_gate,
                                                       req->tool_constraint_parallel,
                                                       req->tool_constraint_bare_args,
                                                       req->tool_constraint_xml);
    if (!enforced && regex_enforced)
        enforced = req->constraints->prepare_regex(req->regex_pattern, model_->tokenizer(),
                                                   /*thinking_open=*/req->in_think_block);
    if (!enforced && grammar_enforced)
        enforced = req->constraints->prepare_grammar(req->grammar, model_->tokenizer(),
                                                     /*thinking_open=*/req->in_think_block);
    if (!enforced && (req->json_mode || !req->json_schema.empty()))
        req->constraints->prepare(req->json_mode, req->json_schema, model_->tokenizer(), req->has_tools,
                                  req->tool_gate, /*thinking_open=*/req->in_think_block);
}

std::shared_ptr<ConstraintManager> Engine::constraints_checkout_(const std::string& json_schema) {
    // Prefer a pooled manager that already classified this schema or grammar
    // (the key is the schema string, or "gbnf:" + the grammar source).
    if (!json_schema.empty()) {
        for (auto it = constraint_pool_.begin(); it != constraint_pool_.end(); ++it) {
            const std::string& cached_gbnf = (*it)->cached_grammar();
            if ((*it)->cached_schema() == json_schema ||
                (!cached_gbnf.empty() && json_schema == "gbnf:" + cached_gbnf)) {
                auto cm = std::move(*it);
                constraint_pool_.erase(it);
                return cm;
            }
        }
    }
    if (!constraint_pool_.empty()) {
        auto cm = std::move(constraint_pool_.back());
        constraint_pool_.pop_back();
        return cm;
    }
    return std::make_shared<ConstraintManager>();
}

void Engine::constraints_return_(std::shared_ptr<ConstraintManager> cm) {
    if (!cm)
        return;
    cm->reset();
    constexpr size_t kMaxConstraintPool = 8;
    if (constraint_pool_.size() < kMaxConstraintPool)
        constraint_pool_.push_back(std::move(cm));
}

bool Engine::preprocess_image(std::span<const uint8_t> data, ImageData& out) {
    return vision_.preprocess(data, out);
}

// Initialization decomposed into sub-phases: init_apply_rope_override_ /
// init_resolve_kv_dtype_policy_ / init_resolve_ssm_dtype_ / init_resolve_fp8_prefill_ /
// init_resolve_quant_flags_ / init_compute_max_seq_len_ live in runtime/engine_init_resolver.cpp.

bool Engine::init(std::shared_ptr<Model> model, const EngineConfig& config) {
    if (!model)
        return false;

    // A previous engine on this model handle may have freed the model's source
    // weight tensors to reclaim VRAM (Phase-4b drop): rebuilding weight caches
    // then reads freed memory and poisons the CUDA context (#830). Reject up
    // front; dense models that never drop sources are unaffected.
    if (model->sources_consumed()) {
        IMP_LOG_ERROR(
            "Engine::init: this model handle was already bound to an engine whose "
            "weight caches consumed (freed) the model's source tensors — a second "
            "engine cannot be built on it. Reload the model (imp_model_load) to "
            "create another engine.");
        return false;
    }

    model_ = std::move(model);
    config_ = config;

    // Takes the pending RuntimeConfig stashed by tool main (imp-cli/imp-server)
    // via set_pending_runtime_config(), or a freshly loaded env-seeded default
    // if none was set (library/test embeddings). Every Engine::* method reads
    // runtime_config_ from here on; engine_init_resolver_ helpers mutate it in place.
    runtime_config_ = take_pending_runtime_config();
    mtp_verify_depth_follows_k(runtime_config_);  // embedders that skip tools/common/mtp_auto.cpp

    // Bridges the documented imp.conf [server]/[paths] keys into EngineConfig
    // (previously parsed into RuntimeConfig but never read, #541). A CLI flag /
    // C-API value can additionally ENABLE a knob (OR), never clobbering an
    // explicit embedder choice; --mmproj (one-shot) overrides imp.conf.
    // `use_prefix_caching` is NOT OR'd: since #758 flipped the RuntimeConfig
    // default to true, OR-ing would silently override an explicit
    // `use_prefix_caching=0` embedder choice. Both shipped tools already pass
    // their own resolved value, so nothing that ships loses caching (#1299/#1314).
    bridge_runtime_config(config_, runtime_config_);
    rt_ = seed_runtime_state(config_);  // what init resolves goes here, config_ keeps the operator's (C-9)

    // Install the process-wide VRAM budget view BEFORE any sizing runs: every
    // cudaMemGetInfo-based decision below (weight upload gates, cache budgets,
    // KV clamp, workspaces) reads through vram_budget_mem_get_info.
    vram_budget_install(config_.vram_budget_mb.value_or(0));
    vram_i4_probe_enable(runtime_config_.diagnostics->i4_probe);

    // Publishes THIS engine's RuntimeConfig to the process_diag snapshot that
    // leaf kernels read, so exec/ and the kernels agree (a mismatch, e.g.
    // the FA2 head_dim gate, walks the FMHA chain to the #654 throw).
    // Ordering matters twice: BEFORE the arch resolvers below (install() writes
    // gemm.cublas_fp16_acc/deterministic_gemm verbatim; resolvers then promote
    // them - installing after would undo arch-specific decisions), and BEFORE
    // the deterministic-gate true-promotion (must follow install so [runtime]
    // deterministic still implies deterministic_gemm).
    process_diag_install(runtime_config_);

    // The deterministic kernel gate lives in process_diag
    // (process_diag_deterministic_gemm()). [runtime] deterministic implies it,
    // but install() only copies deterministic_gemm, so true-promote it here.
    if (runtime_config_.runtime.deterministic || runtime_config_.runtime.deterministic_gemm)
        process_diag_set_deterministic_gemm(true);

    // D1: derive the architecture profile ONCE, before the resolvers below that
    // currently re-derive GDN/SSM/MoE classification inline. The layers are
    // loaded by now (the resolvers read layer().gdn_gate.data directly).
    model_->build_profile();
    init_inkling_limits_();
    if (!looped_engine_init(*model_, runtime_config_.looped, &looped_))
        return false;
    {
        const auto& mp = model_->profile();
        IMP_LOG_INFO("ModelProfile: moe=%d gdn=%d ssm=%d hybrid=%d dense=%d attn=%s", mp.is_moe, mp.is_gdn,
                     mp.is_ssm, mp.is_hybrid, mp.is_dense, attn_variant_name(mp.attn_variant));
    }

    init_apply_rope_override_();
    init_resolve_kv_dtype_policy_();
    init_resolve_prefill_graph_();
    init_resolve_ssm_dtype_();
    init_resolve_fp8_prefill_();
    init_resolve_quant_flags_();
    init_resolve_kv_block_size_();
    init_resolve_sparse_attention_();

    init_compute_max_seq_len_();

    // Phase-0 VRAM audit harness: lifecycle checkpoints bracket each init
    // sub-phase so the device free-VRAM delta measures that phase's cost with
    // full coverage. Gated, default off.
    if (runtime_config_.diagnostics->vram_audit) {
        MemAccount::instance().set_enabled(true);
        if (!runtime_config_.diagnostics->vram_audit_dump.empty())
            MemAccount::instance().set_dump_path(runtime_config_.diagnostics->vram_audit_dump);
    }
    MemAccount::instance().checkpoint("00_pre_init");
    // Everything already resident before imp allocates anything: CUDA primary
    // context + driver overhead on this WSL2/WDDM box - measured, not assumed,
    // and not imp's memory.
    // Under --vram-budget the context is outside the slice (vram_query.h): 0.
    const size_t ctx_baseline_bytes = vram_budget_bytes() ? 0 : vram_used_at_install_bytes();

    // Headroom kAllocatorHeadroomPct (vram_query.h): covers allocations after the KV pool
    // capped (608 MiB measured, #2482) plus ~500 MiB WSL2/WDDM driver overhead.
    if (!vram_alloc_.init(kAllocatorHeadroomPct / 100.0f)) {
        IMP_LOG_ERROR("Failed to initialize VRAM allocator");
        return false;
    }
    engine_internal::drop_vision_tower_if_disabled(*model_, runtime_config_.runtime.no_vision);
    engine_internal::drop_audio_tower_if_disabled(*model_, runtime_config_.runtime.no_audio);
    // Engine-persistent (T2) arena, opened before the first tenant
    // (docs/internals/MEMORY.md A3.3): its Region reserves capacity against
    // everything allocated later, notably the pre-dequant cache build (AUDIT
    // B23). Sized from exact per-tenant demand; the constant is only a floor for tenants not yet migrated.
    {
        // capture_ctx_cap mirrors engine_spec_capture.cpp: the chunk-capture
        // scratch is sized from min(the configured cap, max_seq_len), and is
        // charged only when speculation can actually take that path.
        const int capture_cap = runtime_config_.speculative->capture
                                    ? (rt_.max_seq_len > 0
                                           ? std::min(cfg::kSpecCaptureCtxCap, rt_.max_seq_len)
                                           : cfg::kSpecCaptureCtxCap)
                                    : 0;
        const auto d = exec_t2_demand(*model_, rt_.max_seq_len, rt_.max_batch_size,
                                      fp8_act_scratch_needed(*model_, rt_.use_fp8_prefill),
                                      runtime_config_.attention->mla_absorb, capture_cap, rt_.kv_block_size,
                                      runtime_config_.attention->ra2_prefill,
                                      engine_internal::apa_eps_for(*model_,
                                                                   runtime_config_.attention->apa_eps) > 0.0f,
                                      runtime_config_.attention->apa_tile_cache);
        // A checkpoint's tower (Qwen3-VL, InternVL, Gemma-4) is engine-lifetime and an arena tenant but
        // uploads during warmup, so its demand must be read off the model's shapes here. Gemma's mmproj tower
        // stays outside the arena for now (docs/audit/SETTLED.md F-12).
        size_t vision_bytes = 0;
        if (model_->vision_tower)
            vision_bytes = model_->vision_tower->config.is_gemma4v
                               ? gemma4v_vision_arena_bytes(*model_->vision_tower)
                               : qwen3vl_vision_arena_bytes(*model_->vision_tower,
                                                            runtime_config_.runtime.vision_max_patches);
        if (!config_.mmproj_path.value_or("").empty())
            vision_bytes += vision_mmproj_arena_bytes(*config_.mmproj_path, model_->config_.d_model);
        // Gemma-4 audio tower + clip scratch: uploaded at warmup, an arena tenant like the Qwen3-VL tower.
        vision_bytes += engine_internal::audio_arena_bytes(*model_);
        // The decode batch pool is engine-lifetime and config-sized but
        // allocated after KV sizing, so reserve for it here. with_swa_tables is
        // unknown yet; assume true, guessing high costs nothing, low exhausts the arena.
        const int kv_bs = rt_.kv_block_size > 0 ? rt_.kv_block_size : 16;
        const size_t batch_pool_bytes = GPUBatchPool::demand_bytes(
            rt_.max_batch_size, (rt_.max_seq_len + kv_ahead_tokens_ + kv_bs - 1) / kv_bs,
            /*with_swa_tables=*/true);
        // *9/8 for 256-byte alignment padding across the arena's takes (integer
        // identical to t + t/8, just one expression instead of two).
        const size_t cap = std::max(kEngineArenaDefaultBytes, (d.total() + vision_bytes + batch_pool_bytes) * 9 / 8);
        // #1629: the open's outcome must be checked and logged separately for
        // success vs failure, not printed unconditionally before the call.
        // Lazy: reserve the demand, commit as tenants take; the vision tower
        // commits only on the first image, not at load.
        const bool arena_lazy = runtime_config_.vram.lazy_commit && vmm_backend() != nullptr;
        const MemError arena_err = engine_arena_open(arena_lazy ? *vmm_backend() : cuda_malloc_backend(), cap,
                                                     arena_lazy);
        if (arena_err == MemError::Ok) {
            attention_ra2_set_workspace_bound(d.ra2_scratch);
            attention_apa_set_workspace_bound(d.apa_scratch);
            attention_apa_set_kv_states(model_->config_.n_layers, model_->config_.n_kv_heads, d.apa_kv_cap);
            IMP_LOG_INFO("engine arena demand: %s + vision %.1f + batchpool %.2f MiB -> %.1f MiB reserved",
                         d.describe().c_str(), vision_bytes / (1024.0 * 1024.0),
                         batch_pool_bytes / (1024.0 * 1024.0), cap / (1024.0 * 1024.0));
        } else {
            IMP_LOG_WARN(
                "engine arena demand: %s + vision %.1f + batchpool %.2f MiB -> open of "
                "%.1f MiB FAILED; tenants fall back to their own allocations",
                d.describe().c_str(), vision_bytes / (1024.0 * 1024.0), batch_pool_bytes / (1024.0 * 1024.0),
                cap / (1024.0 * 1024.0));
        }
        // Name the two charges already known HERE (context, arena region), not
        // after warmup: lets MemAccount::unattributed_signed_bytes() mean "what imp
        // cannot account for" during init (AUDIT B79). Library figure fills in
        // after warmup measures it.
        // A lazy arena is a tracked pool, not a named charge: naming its
        // reservation would count bytes not backed yet.
        MemAccount::instance().set_named_charges(ctx_baseline_bytes, /*library_bytes=*/0,
                                                 engine_arena().lazy() ? 0 : engine_arena().capacity(),
                                                 engine_arena().high_water());
    }
    // T2 slot pool for the conditional graph loop (A7 step 5.3).
    graph_slot_pool_open_for(cuda_malloc_backend(), rt_.max_seq_len,
                             runtime_config_.diagnostics->graph_slot_pool);
    gemm_init();
    // grouped-3x prewarm takes grouped NVFP4 staging + workspace slices from the T2
    // arena so the grouped NVFP4 GEMM never grows mid-capture. Gated on the
    // model having experts, not just sm_120 capability (AUDIT B12): a model
    // without experts never reaches exec/executor_forward_moe*.cu. Workspace measured at
    // 152 320 B (AUDIT B73), not the 512 MiB guess.
    // IMMA prefill scratch (A7 step 8 / AUDIT B13): take it at the charged
    // bound now rather than letting the GEMM climb a staircase of takes later,
    // each intermediate one stranded in a bump arena with no free.
    {
        const auto imma = exec_imma_scratch_shape(*model_, rt_.max_seq_len);
        mmq_q8_imma_preallocate(imma.rows, imma.k);
    }
    if (model_->profile().is_moe) {
        gemm_grouped_nvfp4_prewarm();
    } else {
        IMP_LOG_INFO("grouped NVFP4 prewarm skipped: model has no experts");
    }
    // Two different values are called max_batch_size (#1637):
    // EngineConfig::max_batch_size caps ADMISSION here, runtime.max_batch_size
    // truncates the DECODE batch (engine_scheduler.cpp). When decode is the
    // smaller, rows admitted beyond it hold KV and never decode until a head row finishes.
    // Admission clamps to whichever is smaller. Names stay as-is: one is the
    // C-API field, the other a documented imp.conf key; renaming either breaks a published surface.
    const int admit_cap = admitted_batch(rt_.max_batch_size, runtime_config_.runtime.max_batch_size);
    if (admit_cap < rt_.max_batch_size) {
        IMP_LOG_INFO(
            "admission capped at %d to match runtime.max_batch_size (EngineConfig::max_batch_size "
            "is %d). Admitting more than the decode batch can serve parks the extra rows on their "
            "KV until a head row finishes.",
            admit_cap, rt_.max_batch_size);
    }
    scheduler_ = std::make_unique<Scheduler>(admit_cap);
    if (!engine_internal::open_engine_stream(stream_))
        return false;
    MemAccount::instance().checkpoint("01_prewarm_gemm");

    // Encoder-only embedder (#836): no executor, KV cache, decoder features,
    // or warmup. Upload weights, dequant into the dedicated encoder workspace;
    // /v1/embeddings drives encoder_embed().
    if (model_->profile().is_encoder) {
        if (!model_->upload_weights_gpu(config_.compute_dtype, stream_, 1ULL << 30)) {
            IMP_LOG_ERROR("encoder: weight upload failed");
            return false;
        }
        auto ews = std::make_unique<imp::EncoderWorkspace>();
        int cap = model_->config_.max_seq_len > 0 ? model_->config_.max_seq_len : 2048;
        if (rt_.max_seq_len > 0)
            cap = std::min(cap, rt_.max_seq_len);
        if (!imp::encoder_workspace_init(*ews, *model_, cap, stream_))
            return false;
        const size_t pool_before = release_on_free_pool_reserved(ReleasePool::Q8Sources);
        const int dropped = imp::encoder_drop_sources(*model_, stream_);
        IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream_));
        IMP_LOG_INFO("encoder: freed %d projection sources (Q8 release pool %.1f -> %.1f MiB)", dropped,
                     pool_before / 1048576.0,
                     release_on_free_pool_reserved(ReleasePool::Q8Sources) / 1048576.0);
        encoder_ws_storage_.reset(ews.release());
        IMP_LOG_INFO("Encoder embedder ready (arch=%s, max_tokens=%d, d=%d)",
                     model_arch_name(model_->config_.arch), cap, model_->config_.d_model);
        publish_metrics_snapshot();  // /metrics reads only published state (C-13)
        return true;
    }

    // Everything from here to the end of warmup is expected to allocate.
    set_alloc_phase(AllocPhase::Planning);
    if (!init_weights()) {
        return false;
    }
    MemAccount::instance().checkpoint("02_weights+decode_cache");
    // Before the KV init: the recurrent snapshot host tier follows the spill budget.
    const bool spill_auto = apply_host_spill_auto(runtime_config_, rt_.use_prefix_caching,
                                                  host_mem_available_bytes(), host_ram_headroom_bytes());
    if (!init_kv_cache()) {
        return false;
    }
    // Optional tier: false = off (budget 0, or logged with the reason); serving runs without it.
    (void)kv_manager_->enable_host_spill(
        static_cast<size_t>(std::max(0, runtime_config_.kv_cache->host_spill_mb)) << 20, spill_auto);
    wire_kv_swap_();
    executor_->set_ffn_graphs_enabled(rt_.cuda_graphs);
    prefill_graphs_.set_short_max(runtime_config_.runtime.prefill_graph_prewarm);
    MemAccount::instance().checkpoint("03_kv_cache");
    // Before warmup's graph prewarm: a captured decode step cannot allocate
    // the small-M scratches (#1897). Charged in the T2 arena demand above.
    executor_->allocate_smallm_scratch(stream_);
    if (!init_features())
        return false;
    MemAccount::instance().checkpoint("04_features");
    if (!runtime_config_.runtime.warmup) {
        IMP_LOG_INFO("Warmup SKIPPED (runtime.warmup=false)");
        // kv_cache.fp8_scale=calibrate still needs its static scale.
        calibrate_fp8_kv_scales(*this, rt_.kv_cache_dtype, config_.prefill_chunk_size, true);
    } else {
        warmup();
        // Warns when warmup skipped its forward (MXFP4); the calibration itself ran inside warmup().
        calibrate_fp8_kv_scales(*this, rt_.kv_cache_dtype, config_.prefill_chunk_size, false);
    }
    // Last thing before the guard arms: the speculative verify path's one-shot
    // capacity resolutions (A7 step 5.4), which otherwise land mid-serving.
    prewarm_spec_scratch_();
    MemAccount::instance().checkpoint("05_post_warmup");
    clamp_auto_max_seq_len_to_reachable_kv_();

    // I2: from here on, asking the driver for memory is a defect
    // (docs/internals/MEMORY.md A3.2, AUDIT B8). Debug builds abort on a
    // serving-phase acquisition; release builds count it per tag and log once,
    // since a production server must not die over an accounting bug.
    set_alloc_phase(AllocPhase::Serving);
    start_kv_grow_ahead(kv_cache_raw_, runtime_config_.kv_cache->idle_release_s);
    // Arm the CUDA-side watermarks too: the phase guard only sees Backend
    // traffic, these see every cudaMallocAsync and every graph-owned
    // allocation regardless of who made it (AUDIT B8).
    MemAccount::instance().arm_steady_state_watermarks();
    // Start the device-used peak sampler, then dump the init table reporting
    // the library reserve the first forward ACTUALLY claimed, not the plan's
    // guessed constant (AUDIT B41/B42) - the plan needs the figure before the
    // forward produces it, so it cannot use this. Falls back to the charged
    // value when warmup was skipped (MXFP4, Gemma-4).
    MemAccount::instance().set_named_charges(ctx_baseline_bytes,
                                             measured_library_reserve_ != SIZE_MAX
                                                 ? measured_library_reserve_
                                                 : engine_internal::library_reserve_charge(
                                                       runtime_config_.vram.library_reserve_mb),
                                             engine_arena().lazy() ? 0 : engine_arena().capacity(),
                                             engine_arena().high_water());
    MemAccount::instance().sampler_start(2000);
    MemAccount::instance().report("init_complete");
    touch_audit_ = TouchAudit::start(runtime_config_.diagnostics->vram_touch_audit, vram_alloc_);

    // Model + profile + ssm_state_ are final here and none of the inputs can
    // change afterwards, so the answer is taken once, off the per-step path.
    spec_ngram_model_capable_flag_ = spec_ngram_model_capable_uncached_();
    // An Inkling2-Loop executor holds its sequence slots: its forward replaces the layer loop.
    caps_ = derive_capabilities({.model_loaded = true,
                                 .layer_loop_replaced = executor_->inkling_slots() != nullptr,
                                 .own_forward_lora = executor_->inkling_slots() != nullptr,
                                 .own_forward_rewind = executor_->inkling_slots() != nullptr,
                                 .gated_residual = model_->profile().gated_residual,
                                 .recurrent_state = ssm_state_ != nullptr,
                                 .batched_recurrent_decode = static_cast<bool>(d_ssm_seq_slots_)});
    install_ngram_corpus(runtime_config_.speculative->ngram_corpus, model_->tokenizer(),
                         runtime_config_.speculative->min_match, runtime_config_.speculative->max_match,
                         spec_suffix_idx_);

    publish_metrics_snapshot();  // /metrics reads only published state (C-13)
    return true;
}

// prepare_graph_loop: moved to engine_speculative.cpp
// build_graph_config: moved to engine_speculative.cpp
// try_launch_async_graph_loop: moved to engine_speculative.cpp

void Engine::add_request(std::shared_ptr<Request> req) {
    if (scheduler_) {
        req->id = next_request_id_++;
        // The join between the two id spaces (#1582): several log sites print
        // `req %d` from the counter above (recurrent-slot, MTP) with only the
        // integer, no Request - the mapping is published once here instead.
        if (!req->trace_id.empty())
            IMP_LOG_INFO("request %s -> engine req %d", req->trace_id.c_str(), req->id);
        embed_prepare_(*req);
        // Logit lens and SAE (row 116) the load cannot serve are dropped; the rest set kReadout below
        // (eager decode, no ragged prefill, no speculation).
        if (req->logit_lens > 0 && !caps_.logit_lens)
            req->logit_lens = 0;
        if ((req->sae_top > 0 || !req->sae_clamp.empty()) && !steering_.has_sae()) {
            req->sae_top = 0;
            req->sae_clamp.clear();
        }
        // Seed think state from the prompt tail: chat templates (Qwen3.x,
        // DeepSeek-R1) inject `<think>\n` by default, so without this a model
        // closing its empty think block hits should_stop with
        // in_think_block=false and produces a 0-content completion. Scans
        // decoded text of the last input tokens for whichever marker appears last.
        // BOTH flags must be set together: in_think_block alone leaves the
        // ANSWER-headroom budget dead (count_reasoning_tokens counts 0 outside
        // think). imp-server already seeds both since #784 (build_imp_request_);
        // this path covers imp-cli / embedded src/api only.
        Tokenizer* ptok = model_ ? model_->tokenizer() : nullptr;
        if (ptok && !req->input_tokens.empty()) {
            constexpr int kTailScan = 16;  // covers worst case BPE split + slack
            int n = static_cast<int>(req->input_tokens.size());
            int start = std::max(0, n - kTailScan);
            std::string tail_text;
            for (int i = start; i < n; ++i) {
                tail_text += ptok->decode_token(req->input_tokens[i]);
            }
            const think_logic::ThinkSeed seed = think_logic::seed_from_prompt_tail(tail_text);
            if (seed.in_think)
                req->in_think_block = true;
            if (seed.started_in_think)
                req->started_in_think = true;
        }
        // gpt-oss Harmony starts in the analysis (reasoning) channel
        // (<|channel|>analysis<|message|>, no <think> opener for the scan
        // above). Seed think state so answer-headroom counts reasoning from the
        // start and force-closes the channel (<|end|>) before max_tokens exhausts.
        // A prompt ending on the final-channel opener (ChatTemplate::harmony_open_final_) has no
        // analysis channel: seeding it would force <|end|>...final<|message|> into the answer at the budget.
        const auto opens_final = [&] {
            if (!ptok)
                return false;
            const auto op = ptok->encode("<|channel|>final<|message|>");
            const auto& in = req->input_tokens;
            return !op.empty() && in.size() >= op.size() &&
                   std::equal(op.begin(), op.end(), in.end() - op.size());
        };
        if (harmony_reasoning_ && !opens_final()) {
            req->started_in_think = true;
            req->in_think_block = true;
        }
        // Video: one pad id on the GPU path, types kept for M-RoPE. Before the salt and the
        // prefix lookup, so every cache key sees the folded sequence.
        if (qwen_video_pad_id_ >= 0 && (!req->qwen_patches.empty() || !qwen_pending_patches_.empty()))
            req->qwen_token_types = fold_video_pads(req->input_tokens, qwen_image_pad_id_,
                                                    qwen_video_pad_id_);
        phrase_ban_init_(*req);  // banned phrases: think seed and own logit_bias, after the seeding above
        bind_cache_key_tokens_(*req);  // after the fold: keys see the GPU-path pad ids
        req->prefix_salt = prefix_salt_(*req);
        req->lane_needs = req->admission_lane_needs();  // the lanes' one table (runtime/lane_needs.h)
        // The scheduler, or held until its guidance shadow prefilled (row 117).
        if (auto shadow = steering_.cfg_admit(req); shadow != req) {
            add_request(shadow);
            steering_.cfg_hold(std::move(req));
        } else {
            scheduler_->add_request(std::move(req));
        }
    }
}

}  // namespace imp
