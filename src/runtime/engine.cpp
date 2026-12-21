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
#include "compute/rope.h"  // rope_yarn_corr_dims (MTP rope-scaling parity)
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
// Qwen4Exp PLE: batched decode gathers on the device (and pipelines) once this background copy lands
// (Engine::poll_background flips it, NGramTable::start_device_copy gates it on host RAM). True = started.
bool start_ple_device_copy(Model& model, int max_batch_size) {
    return max_batch_size > 1 && model.ngram_table_mut() != nullptr &&
           model.ngram_table_mut()->start_device_copy();
}

// After warmup's raise_ceiling (it refuses once the worker runs). Needs relaxed capture (get_capture_mode):
// a global capture would forbid the worker's driver calls while the engine captures. The retry window
// starts with serving: init growth (replan) always reads free VRAM.
void start_kv_grow_ahead(KVCache* kv, int idle_release_s) {
    if (kv == nullptr)
        return;
    kv->growth().set_grow_retry_ms(cfg::kKvGrowRetryMs);
    kv->growth().set_idle_release_ms(idle_release_s * 1000);
    kv->growth().start_grow_ahead();
}
}  // namespace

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
    // Persistent prefix cache (row 126): before anything is torn down; shutdown, model swap and idle
    // unload all end here.
    persist_.save(stream_);

    if (touch_audit_)
        touch_audit_->report(vram_alloc_, "shutdown");
    // Phase-0 VRAM audit: stop the peak sampler and emit the final table.
    // Teardown allocates nothing but frees plenty; leaving the process in
    // Serving would make the next engine's init look like an I2 violation.
    set_alloc_phase(AllocPhase::Loading);
    spec_.verifier().free_batch_bufs();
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

    gemm_cleanup();
    sampling_cleanup();
    if (graph_.loop().runner.is_setup()) {
        graph_.loop().runner.cleanup();
    }
    graph_.loop().runner.drop_spare();
    // Strictly after the runner teardown above: closing the pool frees the
    // slots, so an outstanding lease here means something still holds
    // addresses into memory about to go away. The pool logs that as an error.
    graph_slot_pool().close();
    graph_.release_async_block_tables();
    // The constrained pipeline's pinned landing and event outlive one
    // pipeline (teardown keeps them); this is their one release.
    graph_.constrained().h_token.reset();
    graph_.constrained().ev.reset();
    // VramOwned members: reset() here keeps the release order of the hand-written frees it replaced.
    stop_.swa_snap_slab().reset();
    d_ssm_seq_slots_.reset();
    mrope_.free_buffers();
    stop_.penalty().d_tokens.reset();
    penalty_hist_.d.reset();  // had no release before; the owner also frees at member teardown
    output_.free_embed_scratch();
    stop_.vocab().d_token_is_whitespace.reset();
    decode_.abandon_pipeline();
    graph_.free_pipeline_staging();
    spec_.log_stats();
    spec_.verifier().free_buffers();
    prefill_pool_.reset();
    serial_.staging().evt.reset();
    output_.free_encoder();
    spec_.mtp().free_workspace();
    // stream_, decode_done_ cleaned up by CudaStream/CudaEvent RAII (serial_ owns the prefill event)
    // media_ (vision and audio pipelines) cleaned up by RAII
}

// (mtp_prefill_prompt -> per-chunk MtpDrafter::prefill_feed_chunk in spec/spec_mtp.cpp.)

cudaStream_t Engine::prefill_stream() const { return stream_; }

cudaStream_t Engine::decode_stream() const { return stream_; }

bool Engine::graph_burst_holds(int req_id) const {
    const auto& lp = graph_.loop();
    return lp.parked_req_id == req_id || (lp.req && lp.req->id == req_id);
}

bool Engine::cancel_request(const std::shared_ptr<Request>& req, CancelLanes lanes) {
    // Same object, not only the same id: a never-admitted Request carries the default id 0.
    if (!req || teardown_.held(req->id) != req)
        return false;
    // 1. Lanes: nothing on the device may still read or write the KV blocks and the recurrent
    //    slot freed in step 4. Wait collects all 3 (pipelined step, graph burst, constrained forward).
    if (lanes == CancelLanes::Wait) {
        decode_.drain_pipeline();
        if (req->status == RequestStatus::FINISHED)
            return true;  // its last token was in the collected step: finished and released there
        if (graph_.loop().req == req || graph_.loop().parked_req_id == req->id)
            graph_.abandon_loop();
        if (graph_.constrained().active && graph_.constrained().req == req)
            graph_.teardown_constrained(/*synchronize=*/true);
    }
    // 2. Terminal status first: RequestTeardown::finish and every lane's harvest refuse a CANCELLED request.
    req->status = RequestStatus::CANCELLED;
    // 3. The slot it holds is zeroed, never `id % cap` (recurrent_slot.h): stream-ordered behind step 1.
    if (ssm_state_)
        if (const auto slot = recurrent_slot_for_reset(recurrent_slot_of_, req->id))
            ssm_state_->reset_sequence(*slot, stream_);
    // 4. Every per-request table, through the list RequestTeardown::finish uses.
    teardown_.release_tables(*req, /*finished=*/false);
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
    decode_.abandon_pipeline();

    // Preserve decode_graph_pool_ across context resets: decode-step topology
    // (forward_logits) doesn't change between requests, inputs upload fresh
    // each step via the batch pool. Re-capturing every reset costs ~100ms.
    //
    // The conditional graph runner MUST be invalidated: it captures the full
    // decode loop including token feedback, stop conditions, and request-specific
    // KV block pointers.
    if (graph_.loop().runner.is_setup()) {
        graph_.loop().runner.cleanup();
    }
    graph_.loop().runner.drop_spare();
    graph_.loop().req = nullptr;
    graph_.loop().pending_tokens.clear();
    graph_.loop().pending_cursor = 0;

    // The pipelined constrained decode holds a captured forward graph plus
    // request-specific device state, same invalidation requirement as the
    // conditional runner.
    if (graph_.constrained().active)
        graph_.teardown_constrained(/*synchronize=*/true);

    // Captured verify-chunk graphs (#847) baked the forward as well (incl.
    // any active LoRA kernels/pointers), recapture costs two verify steps.
    spec_.verifier().free_graphs();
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
        serial_.graphs().invalidate_all();
    abort_stream_capture(prefill_stream());
}

void Engine::invalidate_forward_graphs(const char* reason) {
    // I3: the bump is what every capture family checks before replay (8 capture sites). The eager
    // teardown below covers in-flight state and the 2 runner families that need 1 eager step first.
    const uint64_t epoch = bump_graph_epoch();
    invalidate_graphs();
    serial_.graphs().invalidate_all();
    for (auto& g : decode_graph_pool_)
        g.invalidate();
    IMP_LOG_INFO("forward graphs invalidated (%s): graph epoch -> %llu", reason,
                 static_cast<unsigned long long>(epoch));
}

void Engine::poll_background(bool idle) {
    // Before ready_at_ (init warmup steps): a flip there would drop the captures of init's prewarm.
    // polling_: the prewarm below steps the engine, whose decode step calls back in here.
    if (polling_ || !warming_.load(std::memory_order_relaxed) ||
        ready_at_ == std::chrono::steady_clock::time_point{})
        return;
    const NGramTable* tab = model_->ngram_table();
    if (tab != nullptr && !tab->device_copy_settled())
        return;
    // The PLE block of a batched decode forward switches to the device gather: re-capture. No pipeline
    // is in flight before the switch (DecodeGraphRunner::batch_eligible refuses PLE without it).
    // One attempt: a throw below still ends warming (the server reports the fault, not "warming").
    struct Settle {
        Engine& e;
        ~Settle() {
            e.polling_ = false;
            e.warming_.store(false, std::memory_order_release);
        }
    } settle{*this};
    polling_ = true;
    const bool flipped = executor_->layer_extras().ple_device_poll(decode_stream());
    if (flipped) {
        invalidate_forward_graphs("PLE device n-gram table ready");
        if (idle && prewarm_token_ >= 0) {
            const bool no_chat_yet = !spec_.mtp().pool().initialized;
            prewarm_graphs_(prewarm_token_, /*at_init=*/false);
            if (no_chat_yet)
                spec_.mtp().forget_slots();
        }
    }
    IMP_LOG_INFO("engine warm: PLE device n-gram table %s, %.1f s after engine ready",
                 !flipped                      ? "unavailable (host gather)"
                 : idle && prewarm_token_ >= 0 ? "live, graphs prewarmed while idle"
                                               : "live, graphs re-capture on the next requests",
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - ready_at_).count());
}

bool Engine::lora_set(int id) {
    bool changed = false;
    if (!steering_.lora_select(id, changed))
        return false;
    if (!changed)
        return true;
    // Captured graphs hold the previous forward (with/without the LoRA kernels, the old adapter's pointers).
    invalidate_forward_graphs("lora_set");
    IMP_LOG_INFO("LoRA: active adapter -> %d%s", id, id == 0 ? " (base)" : "");
    return true;
}

bool Engine::lora_unload(int id) {
    if (!steering_.lora_loaded(id))
        return false;
    if (id == steering_.active_lora() && !lora_set(0))
        return false;
    steering_.lora_free(id);
    if (steering_.lora_mixed())  // the forward's union of adapted projections shrank (roadmap row 129)
        invalidate_forward_graphs("lora_unload");
    return true;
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
// Initialization: the resolve phase (RoPE override, KV/SSM dtype policies, quant flags, max_seq_len) runs as
// free functions over InitResolveCtx in runtime/init/ (engine_init_plan.h); the allocating phases follow.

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
    // runtime_config_ from here on; the runtime/init/ resolvers mutate it in place.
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
    const InitResolveCtx init_ctx{*model_, config_, runtime_config_, rt_, init_plan_};
    resolve_inkling_limits(init_ctx, [this] { graphs_.demote(GraphDemotionReason::InklingOwnForward); });
    if (!looped_engine_init(*model_, runtime_config_.looped, &looped_))
        return false;
    {
        const auto& mp = model_->profile();
        IMP_LOG_INFO("ModelProfile: moe=%d gdn=%d ssm=%d hybrid=%d dense=%d attn=%s", mp.is_moe, mp.is_gdn,
                     mp.is_ssm, mp.is_hybrid, mp.is_dense, attn_variant_name(mp.attn_variant));
    }

    // The resolve phase writes rt_, the RuntimeConfig keys it settles and init_plan_ (runtime/init/).
    resolve_engine_init(init_ctx, scheduler_.get());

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
        // capture_ctx_cap mirrors spec/spec_verify_capture.cpp: the chunk-capture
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
            rt_.max_batch_size, (rt_.max_seq_len + init_plan_.kv_ahead_tokens + kv_bs - 1) / kv_bs,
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
    // /v1/embeddings drives output().encoder_embed().
    if (model_->profile().is_encoder) {
        if (!model_->upload_weights_gpu(config_.compute_dtype, stream_, 1ULL << 30)) {
            IMP_LOG_ERROR("encoder: weight upload failed");
            return false;
        }
        if (!output_.init_encoder())
            return false;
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
    kv_pressure_.wire(scheduler_.get());
    executor_->set_ffn_graphs_enabled(rt_.cuda_graphs);
    serial_.graphs().set_short_max(runtime_config_.runtime.prefill_graph_prewarm);
    MemAccount::instance().checkpoint("03_kv_cache");
    // Before warmup's graph prewarm: a captured decode step cannot allocate
    // the small-M scratches (#1897). Charged in the T2 arena demand above.
    executor_->gemm_router().allocate_smallm_scratch(stream_);
    if (!init_features())
        return false;
    MemAccount::instance().checkpoint("04_features");
    warming_.store(start_ple_device_copy(*model_, rt_.max_batch_size), std::memory_order_release);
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
    spec_.prewarm_scratch();
    MemAccount::instance().checkpoint("05_post_warmup");
    clamp_auto_max_seq_len_to_reachable_kv(init_plan_, kv_cache_raw_, rt_, *model_, runtime_config_,
                                           executor_->max_tokens());
    // Persistent prefix cache (row 126): after warmup (its synthetic prompts, the snapshot host-tier
    // release) and before the serving phase, so a growable pool still grows for the restored blocks.
    persist_.restore(stream_);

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
    spec_.resolve_model_capable(ssm_state_ != nullptr, experts_on_host_, serial_.chunked_supported());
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
                         spec_.suffix_indexes());

    ready_at_ = std::chrono::steady_clock::now();
    publish_metrics_snapshot();  // /metrics reads only published state (C-13)
    return true;
}

// prepare_graph_loop, the loop config and launch: decode_graph/ (DecodeGraphRunner)

void Engine::add_request(std::shared_ptr<Request> req) {
    if (scheduler_) {
        req->id = next_request_id_++;
        // The join between the two id spaces (#1582): several log sites print
        // `req %d` from the counter above (recurrent-slot, MTP) with only the
        // integer, no Request - the mapping is published once here instead.
        if (!req->trace_id.empty())
            IMP_LOG_INFO("request %s -> engine req %d", req->trace_id.c_str(), req->id);
        output_.embed_prepare(*req);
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
        // Muse Glimmer never starts inside reasoning, and "<think>" in its prompt is the user's text.
        if (ptok && !req->input_tokens.empty() && stop_.vocab().think_open_seq.empty()) {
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
        if (stop_.vocab().harmony_reasoning && !opens_final()) {
            req->started_in_think = true;
            req->in_think_block = true;
        }
        // Video: one pad id on the GPU path, types kept for M-RoPE. Before the salt and the
        // prefix lookup, so every cache key sees the folded sequence.
        if (media_.video_pad_id() >= 0 && (!req->qwen_patches.empty() || media_.has_pending_qwen()))
            req->qwen_token_types = fold_video_pads(req->input_tokens, media_.image_pad_id(),
                                                    media_.video_pad_id());
        stop_.phrase_ban_init(
            *req);  // banned phrases: think seed and own logit_bias, after the seeding above
        media_.bind_cache_key_tokens(*req);  // after the fold: keys see the GPU-path pad ids
        req->prefix_salt = steering_.prefix_salt(*req);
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
