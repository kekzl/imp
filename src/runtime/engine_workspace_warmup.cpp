// Engine init phase (tail): workspace buffers + warmup.
//
// init_features: green-context overlap, chat-template detection, the stop vocabulary
// (StopAndSnapshot::init_vocabulary: banned list, think-token cache), vision pipeline, pinned
// sample buffer for CUDA graphs, decode-done event, DRY penalty buffers. See executor_workspace_*.cu for the
// per-subsystem builders.
//
// warmup: optional first forward pass to prime cuBLASLt + CUDA graph capture. Skipped for
// MXFP4 weights (FP16-cache bypass) and Gemma-4 (algo jitter); resets FP8 KV calibration
// after the synthetic BOS pass.
//
// Both run at engine-init time, colocated as the "init tail": after weights + KV
// cache are up but before the engine becomes ready.

#include "runtime/engine.h"
#include "runtime/config.h"
#include "core/config/attention.h"
#include "core/config/speculative.h"
#include "runtime/engine_internal.h"
#include "compute/attention_apa.h"
#include "compute/attention_ra2.h"
#include "compute/sampling.h"
#include "compute/mmq_q8_imma.h"  // mmq_q8_imma_plane_bytes_used
#include "memory/engine_arena.h"
#include "memory/mem_account.h"
#include "memory/plan.h"  // library_reserve_default_bytes
#include "memory/vram_query.h"
#include "core/device_info.h"  // device_under_wddm
#include "core/logging.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace imp {

ExecPlanInputs engine_internal::exec_plan_inputs(const Model& model, const RuntimeConfig& rc,
                                                 const EngineRuntimeState& rt, int prefill_chunk) {
    // Chunk-capture scratch: min(cap, max_seq_len) as in spec/spec_verify_capture.cpp, 0 without speculation.
    int capture_cap = rc.speculative->capture ? cfg::kSpecCaptureCtxCap : 0;
    if (rt.max_seq_len > 0)
        capture_cap = std::min(capture_cap, rt.max_seq_len);
    return {.max_seq_len = rt.max_seq_len,
            .prefill_chunk = prefill_chunk,
            .max_batch_size = rt.max_batch_size,
            .use_fp8_prefill = fp8_act_scratch_needed(model, rt.use_fp8_prefill),
            .capture_ctx_cap = capture_cap,
            .kv_block_size = rt.kv_block_size,
            .ra2_prefill = rc.attention->ra2_prefill,
            .apa_prefill = apa_eps_for(model, rc.attention->apa_eps) > 0.0f,
            .apa_tile_cache = rc.attention->apa_tile_cache,
            .sparse_topk_tokens = rc.attention->sparse_topk_tokens,
            .sparse_prefill_topk_tokens = rc.attention->sparse_prefill_topk_tokens};
}

void engine_internal::set_prefill_attention_bounds(const Model& model, const ExecPlanInputs& in) {
    const ExecT2Demand d = exec_t2_demand(model, in);
    attention_ra2_set_workspace_bound(d.ra2_scratch);
    attention_apa_set_workspace_bound(d.apa_scratch);
    attention_apa_set_kv_states(model.config().n_layers, model.config().n_kv_heads, d.apa_kv_cap);
}

namespace {
// One staggered dummy batch over n decode rows (Engine::prewarm_graphs_). The anchor goes FIRST so its
// long prefill completes before the short ones start decoding; queued last, the shortest-budget request
// would finish during the anchor's prefill and the batch would never peak at full size.
std::vector<std::shared_ptr<Request>> graph_ladder_requests(int n, int max_seq_len, int32_t token,
                                                            int& next_id, bool bypass_prefix_cache) {
    const int anchor_budget = (3 * n) + 8;
    const int anchor_len = std::min(1000, std::max(16, max_seq_len - std::max(64, anchor_budget)));
    std::vector<std::shared_ptr<Request>> reqs;
    reqs.reserve(n);
    for (int i = 0; i < n; i++) {
        auto req = std::make_shared<Request>();
        req->id = next_id++;
        const bool is_anchor = (i == 0);
        req->input_tokens.resize(is_anchor ? anchor_len : 16, token);
        // Staggered budgets: the batch passes through every size n..1, anchor lives longest.
        // The +4 base keeps the shortest request alive across the chunked-prefill window
        // where late requests still prefill while early ones already decode; a base of 2 let
        // the first request finish before the batch assembled fully, so size n never captured.
        // Budgets step by 3: one decode step per size did not capture (Qwen3.8-27B: 16/28); a cold
        // runner spends one step eager (#2396), so each size needs two plus one of slack.
        req->max_tokens = is_anchor ? anchor_budget : (3 * i) + 4;
        req->temperature = 0.0f;
        req->ignore_eos = true;
        req->bypass_prefix_cache = bypass_prefix_cache;
        reqs.push_back(std::move(req));
    }
    return reqs;
}

bool any_unfinished(const std::vector<std::shared_ptr<Request>>& reqs) {
    return std::any_of(reqs.begin(), reqs.end(),
                       [](const auto& r) { return r->status != RequestStatus::FINISHED; });
}
}  // namespace

bool Engine::init_features() {
    const auto& mcfg = model_->config();

    // Chat template
    if (Tokenizer* tok = model_->tokenizer()) {
        auto family = ChatTemplate::detect_family(tok->chat_template_str());
        if (family == ChatTemplateFamily::RAW) {
            family = ChatTemplate::default_family_for_arch(mcfg.arch);
            if (family != ChatTemplateFamily::RAW)
                IMP_LOG_INFO("No chat template in metadata, using %s default for %s",
                             chat_template_family_name(family), model_arch_name(mcfg.arch));
        }
        if (!init_chat_template(chat_template_, family, *tok))
            // A failed template init leaves chat_template_ inert, so every /v1/chat/completions
            // request falls back to raw concatenation (no role markers), which looks like a
            // model-quality problem, not a load problem (#1206 marked init() [[nodiscard]]).
            IMP_LOG_WARN(
                "Chat template init failed for family %s — requests will use raw "
                "prompt concatenation (no role markers)",
                chat_template_family_name(family));
        // Finished transcripts' ids (transcript token reuse); server copies of
        // chat_template_ share the store.
        chat_template_.set_transcript_store(std::make_shared<TranscriptIdStore>());
    }

    stop_.init_vocabulary(decode_stream());  // banned list, think ids, whitespace and stop masks (stop/)

    // Vision and audio towers (runtime/media/): only a failing --mmproj fails the load.
    if (!media_.init(config_.mmproj_path.value_or(""), engine_arena().lazy()))
        return false;

    // Pinned sample buffer for CUDA graphs
    if (!serial_.sample_pinned()) {
        serial_.sample_pinned() = PinnedBuffer::acquire(cuda_host_pinned_allocator(), sizeof(int32_t));
        if (serial_.sample_pinned().empty())
            graphs_.demote(GraphDemotionReason::PinnedSampleBufUnavailable);
    }
    if (!decode_done_)
        (void)decode_done_.create(cudaEventDisableTiming);

    // Pre-allocate DRY penalty buffers to avoid cudaStreamSynchronize on first
    // use during inference (the lazy-alloc path blocks the decode stream).
    if (!sampling_preallocate_dry(rt_.max_seq_len, decode_stream()))
        return false;
    // History-sized penalties (sampling_penalties.cu): per-row token counts,
    // sized like the sampling scratch (max_logit_tokens = max(batch, 8)).
    // false: WARN logged, penalties stay on the sweep kernels (sampling.h).
    (void)sampling_preallocate_penalty_counts(std::max(rt_.max_batch_size, 8), model_->config().vocab_size);
    // 4096 slots is 32 KiB and four times the server's own --max-logit-bias
    // default, so the fallback path in apply_logit_bias stays unreachable for
    // any request the server accepts (#1617).
    sampling_preallocate_logit_bias(4096);

    return true;
}

// What the first forward pass actually claimed, against what the plan charged.
//
// The plan needs this number BEFORE the forward that produces it, so it can't measure
// inline: the charge is a per-host default (library_reserve_default_bytes, imp.conf override)
// and a single constant was wrong in both directions (AUDIT B41). Measuring here and pinning the exact number
// is stable per model + quant path and invariant to batch/context (M5).
//
// Free function: needs no Engine state beyond its two arguments, keeping engine.h (a
// god-header at its size limit) from growing for a diagnostic. Returns SIZE_MAX if the
// claim could not be measured.
//
// `named_in_window` subtracts what the window swallowed that IS already attributed: the
// IMMA prefill planes the first forward takes and the plan already charged (#1899).
// Without it the window double-counts them as an unattributed library claim across starts.
static size_t measure_library_forward_window(size_t free_before, int64_t residual_before,
                                             size_t named_in_window) {
    if (free_before == 0)
        return SIZE_MAX;
    return engine_internal::library_forward_window(residual_before,
                                                   MemAccount::instance().unattributed_signed_bytes(),
                                                   named_in_window);
}

// What this start measured, or why it measured nothing (negative residual: #2347).
static void log_library_measurement(size_t forward_window, int64_t residual, size_t measured,
                                    int library_reserve_mb) {
    if (forward_window == SIZE_MAX)
        return;
    if (residual < 0) {
        // Neither reported as a measurement nor recorded: the next start keeps the plan's charge.
        IMP_LOG_INFO(
            "library reserve: not measured this start: the pool ledger is %.0f MiB above device "
            "use (a pool counted twice), so the residual cannot show the libraries; the plan "
            "keeps charging %.0f MiB and nothing is recorded",
            -residual / (1024.0 * 1024.0),
            engine_internal::library_reserve_charge(library_reserve_mb) / (1024.0 * 1024.0));
        return;
    }
    IMP_LOG_INFO(
        "library reserve: forward window %.0f MiB, whole-init %.0f MiB — charging %.0f MiB "
        "(AUDIT B79/B80)",
        forward_window / (1024.0 * 1024.0), residual / (1024.0 * 1024.0), measured / (1024.0 * 1024.0));
}

// Report the charge against what the plan assumed, and name the value to pin.
//
// The caller takes max(forward_window, whole_init) and caches that: on the NVFP4 path the
// two differed by orders of magnitude, since CUTLASS (until 2026-10-31) claimed during the phase-02 build
// while the window only opens at the warmup forward (AUDIT B79). Runs after the charge is
// decided, so it can recommend the correct number instead of the forward window alone.
static void report_library_reserve(size_t charge, size_t forward_window, size_t whole_init,
                                   int library_reserve_mb) {
    if (charge == SIZE_MAX)
        return;
    const size_t charged = engine_internal::library_reserve_charge(library_reserve_mb);
    const double chg_mib = charged / (1024.0 * 1024.0);
    const double use_mib = charge / (1024.0 * 1024.0);
    using V = engine_internal::LibraryReserveVerdict;
    const V verdict = engine_internal::library_reserve_verdict(charged, charge, library_reserve_mb < 0);
    if (verdict == V::Within) {
        IMP_LOG_INFO(
            "library reserve: charged %.0f MiB, this start measured %.0f MiB (within "
            "tolerance)",
            chg_mib, use_mib);
        return;
    }
    if (verdict == V::DefaultOver) {
        // The planned default for a model with nothing recorded: warmup applies the measurement
        // next, and a persisted cache charges it on the next start. Nothing to pin.
        IMP_LOG_INFO(
            "library reserve: the %.0f MiB host default (%s) is %.0f MiB above this start's %.0f MiB "
            "(forward window %.0f MiB / whole-init %.0f MiB); the KV pool is re-sized to the "
            "measurement (#2436)",
            chg_mib, device_under_wddm() ? "WSL2/WDDM" : "native Linux", chg_mib - use_mib, use_mib,
            forward_window == SIZE_MAX ? 0.0 : forward_window / (1024.0 * 1024.0),
            whole_init / (1024.0 * 1024.0));
        return;
    }
    IMP_LOG_WARN(
        "library reserve MISMATCH: the plan charged %.0f MiB, this start measured %.0f MiB "
        "(%+.0f MiB, forward window %.0f MiB / whole-init %.0f MiB). %s Pin it for this "
        "model with 'vram.library_reserve_mb = %.0f' in imp.conf: that is the number the "
        "plan and the measurement cache both use. The charge is stable per model and "
        "quant path; the forward WINDOW is not, which is why the two figures above can "
        "differ by orders of magnitude (AUDIT B79).",
        chg_mib, use_mib, use_mib - chg_mib,
        forward_window == SIZE_MAX ? 0.0 : forward_window / (1024.0 * 1024.0), whole_init / (1024.0 * 1024.0),
        verdict == V::Under ? "The plan therefore under-reserved: caches and the KV pool were sized "
                              "against VRAM that the libraries then took."
                            : "The plan therefore over-reserved: the pinned or cached value is "
                              "charged as set and nothing re-sizes the KV pool.",
        use_mib);
}

void Engine::warmup() {
    // Skip warmup for MXFP4 models: the warmup forward pass triggers illegal memory access via
    // kernel paths that bypass the FP16 cache and treat raw MXFP4 data as FP16 weights.
    bool has_mxfp4_weights = false;
    for (int i = 0; i < model_->config().n_layers && !has_mxfp4_weights; i++) {
        if (model_->layer(i).wq.qtype == QType::MXFP4)
            has_mxfp4_weights = true;
    }
    if (has_mxfp4_weights) {
        IMP_LOG_INFO("Warmup skipped (MXFP4 model)");
        return;
    }

    // Gemma-4 warms up too: outlier_sensitive_logits forces runtime.deterministic_gemm at init, so
    // BOS-filled warmup inputs cannot pick a cuBLASLt algo; skipping left the reserve unmeasured.

    Tokenizer* tok = model_->tokenizer();
    int32_t warmup_id = tok ? tok->bos_id() : 1;
    if (warmup_id < 0)
        warmup_id = 1;

    // Split the warmup phase in the VRAM audit: a single checkpoint around the whole phase
    // can't say whether unattributed VRAM is the first forward's library claim, the graph
    // captures, or imp's own lazy workspaces. These three cost one cudaMemGetInfo each, at
    // init only (AUDIT B41).
    MemAccount::instance().checkpoint("05a_pre_warmup_forward");
    size_t warm_free_before = 0;
    // A measurement, not a size: only "did the query work" is read (measure_library_forward_window).
    (void)vram_diag_mem_info(&warm_free_before, nullptr);
    const size_t imma_planes_before = mmq_q8_imma_plane_bytes_used();
    const int64_t residual_before = MemAccount::instance().unattributed_signed_bytes();

    for (int prompt_len : {16, 32}) {
        auto req = std::make_shared<Request>();
        req->id = next_request_id_++;
        req->input_tokens.resize(prompt_len, warmup_id);
        req->max_tokens = 2;
        req->temperature = 0.0f;
        req->ignore_eos = true;
        scheduler_->add_request(req);

        for (int i = 0; i < 8 && req->status != RequestStatus::FINISHED; i++)
            (void)step();

        (void)cancel_request(req);  // no-op once FINISHED: the finish released every table
        while (kv_manager_->evict_cached_block()) {}
        req->status = RequestStatus::CANCELLED;
    }
    MemAccount::instance().checkpoint("05b_post_warmup_forward");
    const size_t imma_planes_in_window = mmq_q8_imma_plane_bytes_used() > imma_planes_before
                                             ? mmq_q8_imma_plane_bytes_used() - imma_planes_before
                                             : 0;
    const size_t forward_window = measure_library_forward_window(warm_free_before, residual_before,
                                                                 imma_planes_in_window);

    // Which library claims WHEN depends on the model's execution path, so the forward window
    // only sees part of the charge (Q8_0 measures ~7.5 GiB in-forward; NVFP4 with CUTLASS claimed
    // two phases earlier and measured ~0, AUDIT B79). What imp's own allocations (B78: allocator
    // + async mempool fully named) cannot account for IS the rest (invariant A1.5).
    //
    // This reads the per-pool ledger, which is why note() is no longer gated on
    // VRAM audit table: with an empty ledger the residual is the whole device, and
    // charging from it collapsed the 35B's KV pool 4096 -> 512 tokens (B80).
    //
    // Take the larger: the window can only see a subset, so a window reading HIGHER means the
    // residual lost something to a pool still growing during warmup. Keep the bigger number
    // rather than under-charge the plan.
    const int64_t residual = MemAccount::instance().unattributed_signed_bytes();
    const size_t whole_init = residual > 0 ? static_cast<size_t>(residual) : 0;
    measured_library_reserve_ =
        engine_internal::library_reserve_measurement(forward_window, residual).value_or(SIZE_MAX);
    log_library_measurement(forward_window, residual, measured_library_reserve_, rt_.library_reserve_mb);
    // Only now is there a number to recommend: everything above decides it, and
    // the warning that names it has to come after, not before (#1746).
    report_library_reserve(measured_library_reserve_, forward_window, whole_init, rt_.library_reserve_mb);
    // Remember it, so the NEXT start on this model charges the measured value instead of the
    // constant (AUDIT B49). A write failure is a warning, never a load failure: refusing to
    // serve a model over a cache file would be absurd.
    if (measured_library_reserve_ != SIZE_MAX && !library_reserve_cache_path_.empty()) {
        if (library_reserve_cache_store(library_reserve_cache_path_, library_reserve_key_,
                                        measured_library_reserve_)) {
            // "the next start plans with it" is only true if that path OUTLIVES this process. The
            // supported way to run imp is a container, where the default cache location
            // ($XDG_CACHE_HOME or $HOME/.cache) is ephemeral, so a `docker run --rm` server
            // re-measures forever and keeps charging the constant. Say the condition out loud
            // rather than promise the outcome.
            IMP_LOG_INFO("library reserve: recorded %.0f MiB in %s — the next start on this model "
                         "plans with it IF that path persists (in a container, mount it or set "
                         "vram.library_reserve_cache; otherwise the constant is charged again)",
                         measured_library_reserve_ / (1024.0 * 1024.0),
                         library_reserve_cache_path_.c_str());
        } else {
            IMP_LOG_WARN("library reserve: could not write %s — the next start will charge the "
                         "constant again",
                         library_reserve_cache_path_.c_str());
        }
    }
    // Before the invalidation below: a raised ceiling moves the pool every captured graph read.
    apply_measured_library_reserve_();
    // After the forward-window measurement (its first forward claims the libraries), before the
    // invalidation below: every decode graph captured from here on bakes the static scale in.
    calibrate_fp8_kv_scales(*this, rt_.kv_cache_dtype, config_.prefill_chunk_size, true);

    // Runners stay cold through the prewarm ladder: each size runs one eager step (cuBLASLt probe at
    // that M) before its capture, so no algo probe runs inside a capture (#2396). Marked warm below.
    for (int i = 0; i < kMaxGraphPoolSize; i++)
        decode_graph_pool_[i].invalidate();
    decode_batch_pool_.reset_upload_cache();
    if (graph_.loop().runner.is_setup())
        graph_.loop().runner.cleanup();
    graph_.release_async_block_tables();  // pool views are dropped, only a fallback allocation is freed
    graph_.loop().req = nullptr;
    graph_.loop().pending_tokens.clear();
    graph_.loop().pending_cursor = 0;
    IMP_CUDA_CHECK_LOG(cudaDeviceSynchronize());
    {
        cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess)
            IMP_LOG_ERROR("warmup CUDA error: %s", cudaGetErrorString(e));
    }
    // Clear any stale CUDA errors from warmup (e.g. green context reconfigure
    // failure on consumer GPUs: the error propagates to cuBLASLt otherwise).
    cudaGetLastError();
    IMP_CUDA_CHECK_LOG(cudaDeviceSynchronize());  // ensure all weight upload/dequant kernels are done

    prewarm_token_ = warmup_id;  // poll_background re-runs the prewarm after an idle PLE flip
    prewarm_graphs_(warmup_id, /*at_init=*/true);
    const ModelConfig& mc = model_->config();
    attention_apa_warmup(mc.n_heads, mc.n_kv_heads, mc.head_dim, mc.d_model,
                         engine_internal::apa_eps_for(*model_, runtime_config_.attention->apa_eps), stream_);
    // The prewarm above ran a slot per batch row; the lazy slab hands the pages back so
    // serving starts at zero committed slots.
    IMP_CUDA_CHECK_LOG(cudaDeviceSynchronize());
    stop_.trim_recurrent_slots_after_warmup();
    if (kv_manager_) {
        kv_manager_->swa().note_running(0);
        (void)kv_manager_->swa().reclaim();
    }
    IMP_LOG_INFO("Warmup complete");
}

void Engine::prewarm_graphs_(int32_t token_id, bool at_init) {
    // A calibrated FP8 KV scale wrote cached blocks: an idle re-run keeps it (synthetic prompts do not
    // recalibrate a calibrated layer). Init and an uncalibrated pool drop warmup's trace below.
    const bool keep_kv_scale = !at_init && executor_->attention().kv_scales_calibrated();
    // Decode graph pool: capture every batch size BEFORE serving. Continuous batching visits every
    // batch size on the way up and down, and each never-seen size otherwise pays its capture cost in
    // the first wave of real traffic. One staggered dummy batch walks max_batch_size -> 1 so each pool
    // slot captures now; the anchor carries a ~1000-token prompt so max_ctx sits in the 1024 pow2
    // bucket, keeping the growth-only re-capture trigger (engine_scheduler.cpp) quiet for real requests
    // up to that context. Runs before reset_kv_calibration below so synthetic tokens leave no trace.
    const int n = graph_prewarm_sizes(rt_, ssm_state_.get(), executor_->moe_runner());
    if (n > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        decode_batch_pool_.reset_upload_cache();
        // Idle re-run: no reuse between the dummies, and the real prefix cache (persisted, pinned) stays.
        auto reqs = graph_ladder_requests(n, rt_.max_seq_len, token_id, next_request_id_, !at_init);
        for (const auto& r : reqs)
            scheduler_->add_request(r);
        // 3n+8 decode steps finish the whole ladder; prefill takes a few more.
        const int step_budget = (9 * n) + 32;
        int steps = 0;
        while (any_unfinished(reqs) && steps < step_budget) {
            (void)step();
            steps++;
        }
        int captured = 0;
        std::string missing;
        for (int i = 0; i < n; i++) {
            if (decode_graph_pool_[i].is_ready())
                captured++;
            else
                missing += " " + std::to_string(i + 1);
        }
        decode_.drain_pipeline();  // budget ran out mid-chain: no deferred release outlives the evict below
        for (const auto& r : reqs) {
            (void)cancel_request(r);
            r->status = RequestStatus::CANCELLED;
        }
        while (at_init && kv_manager_->evict_cached_block()) {}
        decode_batch_pool_.reset_upload_cache();
        IMP_CUDA_CHECK_LOG(cudaDeviceSynchronize());
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        IMP_LOG_INFO("graph prewarm%s: %d/%d decode graphs captured (%d steps, %.1f s)%s%s",
                     at_init ? "" : " (PLE flip)", captured, n, steps, dt,
                     missing.empty() ? "" : ", missing sizes:", missing.c_str());
    }
    // The eager pre-capture step exists for per-process lazy init (cuBLASLt probe, workspaces), done
    // by now for the sizes above. Skipping it lets the first REAL request run the captured-graph
    // kernel mix of every later one (greedy request-order independence, docs/DETERMINISM.md).
    for (int i = 0; i < kMaxGraphPoolSize; i++)
        decode_graph_pool_[i].mark_process_warm();
    // Drop FP8 KV calibrated_ flags so the first real prefill re-runs absmax and promotes the
    // per-layer scale via high-water-mark: warmup's synthetic BOS tokens give an unrepresentative
    // K/V absmax. executor_kv_write.cu's high-water-mark logic (FP8 path) keeps the scale
    // monotonically non-decreasing, so warmup's contribution survives if already wider than real
    // prefill, and real prefill widens it further when needed.
    if (!keep_kv_scale)
        executor_->attention().reset_kv_calibration();
    // Short serial prefill lengths, after the reset: the key carries the calibration generation.
    // Each length runs twice: eager (cuBLASLt probes that M outside any capture), then captured. The
    // two prompts differ in their token so the second cannot reuse the first's prefix-cache blocks.
    const int n_max = std::min(
        {runtime_config_.runtime.prefill_graph_prewarm, serial_.graphs().short_max(), rt_.max_seq_len - 2});
    // F16 KV only: an FP8 pool captures once calibrated, and these synthetic prompts must not calibrate it.
    if (n_max <= 0 || !runtime_config_.runtime.prefill_graph || !rt_.cuda_graphs ||
        rt_.kv_cache_dtype != QType::F16)
        return;
    const auto t0 = std::chrono::steady_clock::now();
    const int captures0 = serial_.graphs().captures();
    const int vocab = std::max(2, model_->config().vocab_size);
    for (int len = 1; len <= n_max; len++) {
        for (int pass = 0; pass < 2; pass++) {
            auto req = std::make_shared<Request>();
            req->id = next_request_id_++;
            req->input_tokens.assign(static_cast<size_t>(len), (token_id + pass) % vocab);
            req->max_tokens = 1;
            req->temperature = 0.0f;
            req->ignore_eos = true;
            req->bypass_prefix_cache = !at_init;
            scheduler_->add_request(req);
            for (int i = 0; i < 4 && req->status != RequestStatus::FINISHED; i++)
                (void)step();
            (void)cancel_request(req);
            req->status = RequestStatus::CANCELLED;
            while (at_init && kv_manager_->evict_cached_block()) {}
        }
    }
    IMP_CUDA_CHECK_LOG(cudaDeviceSynchronize());
    IMP_LOG_INFO("prefill graph prewarm: lengths 1..%d, %d graphs captured, %zu cached (%.2f s)", n_max,
                 serial_.graphs().captures() - captures0, serial_.graphs().size(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

}  // namespace imp
