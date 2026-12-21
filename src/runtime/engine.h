#pragma once

#include "model/model.h"
#include "model/chat_template.h"
#include "runtime/scheduler.h"
#include "runtime/spec_gates.h"
#include "runtime/spec_batch_verify_state.h"
#include "runtime/batch.h"
#include "core/cuda_raii.h"
#include "runtime/cuda_graph.h"
#include "runtime/prefill/serial_prefill.h"
#include "runtime/decode_graph/decode_graph_runner.h"
#include "runtime/inkling/inkling_serving.h"
#include "runtime/kv_pressure/kv_pressure.h"
#include "runtime/prefix_persist/prefix_persist.h"
#include "runtime/media/media_frontend.h"
#include "runtime/output/output_capture.h"
#include "runtime/prefill/ragged_prefill.h"
#include "runtime/engine_config.h"
#include "runtime/engine_capabilities.h"
#include "runtime/engine_metrics_snapshot.h"
#include "runtime/steering/request_steering.h"
#include "runtime/qwen3vl/mrope_binder.h"
#include "runtime/spec/spec_decoder.h"
#include "runtime/spec/spec_verify_driver.h"
#include "runtime/decode_step/decode_step.h"
#include "runtime/teardown/request_teardown.h"
#include "runtime/penalty_history.h"
#include "runtime/stop/stop_and_snapshot.h"
#include "runtime/init/engine_init_plan.h"
#include "core/dispatch_policy_fwd.h"
#include "runtime/graph_eligibility.h"
#include "runtime/suffix_draft.h"
#include "runtime/vram_budget.h"
#include "runtime/kv_replan.h"
#include "runtime/request_tables.h"
#include "memory/host_pinned.h"
#include "memory/kv_cache.h"
#include "memory/library_reserve_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/ssm_state.h"
#include "exec/inkling_slab.h"
#include <span>
#include "memory/touch_audit.h"
#include "memory/vram_allocator.h"
#include "vision/inkling_vision.h"
#include "memory/vram_owned.h"
#include "exec/executor_fwd.h"
#include "exec/inference_state.h"
#include "memory/device_owned.h"
#include <atomic>
#include <chrono>
#include <memory>
#include <vector>
#include <map>
#include <tuple>
#include <unordered_map>
#include <string>
#include <cstdint>
#include <cuda_runtime.h>


namespace imp {

struct QwenPatches;      // src/vision/image_processor.h
struct Request;          // runtime/request.h: complete only in the TUs that read it
struct ShadowPlanProbe;  // src/runtime/plan_shadow.h
struct PlanResult;       // src/memory/plan.h
class LayerOffloadManager;     // src/memory/layer_offload.h
class TokenRecycleTable;       // src/runtime/token_recycle_draft.h
class RecurrentSnapshotStore;  // src/memory/recurrent_snapshot_store.h
struct RuntimeConfig;          // src/runtime/config.h: complete only in the TUs that read a key

class Engine {
public:
    Engine();  // defined in engine.cpp: unique_ptr<GraphExecutor> needs the complete type
    ~Engine();

    [[nodiscard]] bool init(std::shared_ptr<Model> model, const EngineConfig& config);

    // Run one step of inference (prefill or decode depending on scheduler)
    [[nodiscard]] bool step();

    void add_request(std::shared_ptr<Request> req);

    // The 1 cancel entry point (server, C API, warmup, guidance): lanes per CancelLanes
    // (request_tables.h), then CANCELLED, then every per-request table. Engine thread only.
    // False = no-op: the engine holds no live request that is this object.
    [[nodiscard]] bool cancel_request(const std::shared_ptr<Request>& r, CancelLanes how = CancelLanes::Wait);

    // Drop all recurrent-state snapshots (call on context_reset alongside the
    // prefix-cache block eviction — stale snapshots must not match new data)
    void clear_recurrent_snapshots();

    // Invalidate all cached CUDA graphs (call on context_reset to ensure
    // deterministic output — stale graph captures can produce different results)
    void invalidate_graphs();

    // The ONE entry point for "the forward's baked addresses or topology changed" (LoRA, control
    // vector, KV ceiling raise): bumps the graph epoch every capture family checks before replay
    // (core/graph_epoch.h, I3) and tears down the families that hold in-flight or request state.
    void invalidate_forward_graphs(const char* reason);

    // LoRA hot-swap (#522): steering().lora_load / active_lora hold the adapters. Swapping
    // invalidates decode graphs (captures hold adapter kernels/pointers); swap between requests.
    [[nodiscard]] bool lora_set(int id);  // 0 deactivates
    [[nodiscard]] bool lora_unload(int id);  // frees it; slot stays empty, ids never reused (prefix salt = id)

    // Control vector (row 114) activation: RequestSteering::control_vector_select, then the graph re-capture.
    [[nodiscard]] bool control_vector_set(int id, float scale);
    // CFG, control vectors, SAE, logit lens, prompt logprobs (B-172 step 2, runtime/steering/).
    RequestSteering& steering() noexcept { return steering_; }
    // Stop vocabulary, think state, sampling params, recurrent slots, prefix snapshots, banned
    // phrases (B-172 step 5, runtime/stop/).
    StopAndSnapshot& stop_snapshot() noexcept { return stop_; }
    const StopAndSnapshot& stop_snapshot() const noexcept { return stop_; }

    // Lens, SAE, LoRA, control vector, phrase ban, CFG on this load (C-6); add_request drops the rest.
    [[nodiscard]] const EngineCapabilities& capabilities() const { return caps_; }

    // Reset batch pool upload cache (call on context_reset to prevent
    // stale block table pointers when KV blocks are reused)
    void reset_batch_pool_cache();

    // Image, video and audio intake (B-172 step 3, runtime/media/): pending CLI pictures, per-request
    // encode, the mmproj / Qwen3-VL / Inkling2 / audio towers.
    MediaFrontend& media() noexcept { return media_; }
    const MediaFrontend& media() const noexcept { return media_; }

    // Embeddings, rerank scores, teacher-forced perplexity (begin/end_perplexity_capture), the
    // encoder embedder (encoder_embed, is_encoder_model), the constraint pool (B-172 step 8b, output/).
    OutputCapture& output() noexcept { return output_; }
    const OutputCapture& output() const noexcept { return output_; }

    // Accessors for C API
    Scheduler* scheduler() const noexcept { return scheduler_.get(); }
    KVCacheManager* kv_manager() const noexcept { return kv_manager_.get(); }

    // The recurrent (SSM/GDN) state pool, or nullptr without one (the slot a request holds:
    // stop_snapshot().recurrent_slot). Readable so a test
    // can compare STATE across two prefill routes: a chained snapshot restore
    // and a cold prefill can diverge in state before it crosses an argmax.
    SSMState* ssm_state() const noexcept { return ssm_state_.get(); }
    // A graph burst (running or parked) still references req_id: false after cancel_request(Wait) (C-5).
    [[nodiscard]] bool graph_burst_holds(int req_id) const;

    // Speculation (B-172 step 4, runtime/spec/): counters via spec().stats(), engine thread and tests
    // only; /metrics reads them through metrics_snapshot(). Types in engine_metrics_snapshot.h.
    // MTP: spec().enable_mtp(k), spec().mtp(); capture fidelity: spec().verifier().capture_fidelity().
    using SpecSourceStats = imp::SpecSourceStats;
    using SpecStats = imp::SpecStats;
    SpecDecoder& spec() noexcept { return spec_; }
    const SpecDecoder& spec() const noexcept { return spec_; }
    // Copy the stepping thread published at the end of the last step (or init, or an idle tick):
    // the only engine state another thread may read while the engine runs (C-13).
    EngineMetricsSnapshot metrics_snapshot() const { return metrics_cell_.read(); }
    // Stepping thread only: step(), init() and the server worker's idle tick call it.
    void publish_metrics_snapshot();
    KVCache* kv_cache() const noexcept { return kv_cache_raw_; }
    // Counters (KV pressure, swaps, growths, StreamingLLM, graph demotion and replays, prefill
    // graphs, kv_pool_floored) are fields of metrics_snapshot(), not accessors (B-172 step 1).
    // Ragged prefill and mixed riders (B-172 step 9b, prefill/): max_seqs / reset_max_seqs (tests, #2198).
    RaggedPrefill& ragged_prefill() noexcept { return ragged_; }
    const RecurrentSnapshotStore* recurrent_snapshots() const noexcept { return recurrent_snapshots_.get(); }
    Model* model() const noexcept { return model_.get(); }
    // Effective context window allocated by the engine (VRAM-aware auto-sizing
    // in init/init_resolver.cpp), may be < the model's declared max context.
    // Callers MUST gate prompt length on this, not model().config().max_seq_len,
    // or an over-long prompt overruns the KV/position buffers (SIGSEGV).
    int max_seq_len() const noexcept { return rt_.max_seq_len; }
    const ChatTemplate& chat_template() const noexcept { return chat_template_; }
    GraphExecutor* executor() const noexcept { return executor_.get(); }
    VRAMAllocator& vram_allocator() noexcept { return vram_alloc_; }

    // Per-Engine RuntimeConfig (replaces the RuntimeConfig::current()
    // singleton). Engine::init snapshots the loaded config; init/init_resolver.cpp
    // mutates it in place for arch-specific defaults; GraphExecutor reads a
    // non-owning pointer set via set_dispatch_policy().
    const RuntimeConfig& runtime_config() const noexcept { return runtime_config_; }

    RuntimeConfig& mutable_runtime_config() noexcept { return runtime_config_; }

    // Engine thread (server idle tick, decode step): once the PLE device n-gram copy settles, flip to
    // the device gather and re-capture; idle = graph prewarm now, busy = lazy captures. Ends warming().
    // idle: the caller holds no request (the server idle tick); the step lists can still name the last
    // cancelled warmup request until the next step clears them.
    void poll_background(bool idle);
    // Any thread: a PLE device n-gram copy or its flip/prewarm is pending (/ready answers "warming").
    [[nodiscard]] bool warming() const noexcept { return warming_.load(std::memory_order_acquire); }

private:
    std::atomic<bool> warming_{false};
    std::chrono::steady_clock::time_point ready_at_{};  // end of init; poll_background waits for it
    int32_t prewarm_token_ = -1;  // token of init's graph prewarm, -1 = it did not run (no re-run either)
    bool polling_ = false;        // poll_background is on the stack (its prewarm steps the engine)

    // ── Core components ──────────────────────────────────────────────
    VRAMAllocator vram_alloc_;
    std::unique_ptr<TouchAudit> touch_audit_;  // diagnostics.vram_touch_audit
    // Per-Engine runtime configuration (replaces the RuntimeConfig::current()
    // process-wide singleton). Initialized from take_pending_runtime_config()
    // at the start of Engine::init(); tool mains stash the loaded config via
    // set_pending_runtime_config() first, embeddings without one get an
    // env-seeded default. Mutated in-place afterward by the init/
    // resolvers for arch-specific defaults (deterministic_gemm, prefill_graph).
    // Owned through a pointer so engine.h needs no runtime/config.h (X-4): a TU that reads a key
    // includes it. runtime_config_ = *runtime_config_owner_, bound in Engine().
    std::unique_ptr<RuntimeConfig> runtime_config_owner_;
    RuntimeConfig& runtime_config_;
    // Snapshot of the nine sections src/exec reads, filled once in init_weights()
    // after the init resolvers have run (F-10). exec/ holds a pointer to THIS,
    // which is what lets it stop including runtime/config.h. Owned through a pointer so engine.h
    // needs no core/config/* (B-123): a gemm key no longer recompiles every engine.h includer.
    std::unique_ptr<DispatchPolicy> dispatch_policy_owner_;
    DispatchPolicy& dispatch_policy_;
    std::shared_ptr<Model> model_;
    EngineConfig config_;    // what the operator set plus the imp.conf bridge; init writes none of it (C-9)
    EngineRuntimeState rt_;  // every field init resolves (batch, context, KV, quant stack); serving flags
    // Why CUDA graphs are off (F-14): the first reason wins, the mid-run one lifts (graph_eligibility.h).
    GraphGate graphs_{rt_.cuda_graphs};

    std::unique_ptr<Scheduler> scheduler_;
    std::unique_ptr<KVCacheManager> kv_manager_;
    KVCache* kv_cache_raw_ = nullptr;  // Non-owning pointer (owned by kv_manager_)
    bool kv_pool_floored_ = false;     // the pool is the rescue floor, not a size
    std::atomic<uint64_t> kv_pressure_rejections_{0};
    // Inkling2-Loop per-slot conv state and sliding K/V rings (exec/inkling_slab.h): before executor_, whose
    // forwards view it, so it is freed after them.
    InklingSlab inkling_slab_;
    std::unique_ptr<GraphExecutor> executor_;
    CudaStream stream_;
    CudaEvent decode_done_;
    int next_request_id_ = 0;

    // ── Step batches ─────────────────────────────────────────────────
    // Decode batch build, padding and capture high-water marks: decode_ (decode_step/decode_step.h).
    GPUBatchPool decode_batch_pool_;
    std::vector<std::shared_ptr<Request>> sched_prefill_batch_;
    // Round-robin cursor for the prefill token budget (#1643): taking a
    // fixed prefix of the batch would starve every later ingest, which is the
    // failure #1634/#1637 came from.
    int sched_prefill_last_id_ = -1;
    int sched_prefill_resume_id_ = -1;  // partly prefilled prompt the next step resumes first
    std::vector<std::shared_ptr<Request>> sched_decode_batch_;

    // ── CUDA Graphs ──────────────────────────────────────────────────
    // Per-batch-size graph pool: avoids re-capture when batch size changes
    // during continuous batching (key = n_sequences). Sized 64 to cover the
    // server's default max_batch_size without extra VRAM (a CudaGraphRunner
    // is a few empty pointers until first capture).
    static constexpr int kMaxGraphPoolSize = DecodeGraphRunner::kMaxGraphPoolSize;
    CudaGraphRunner decode_graph_pool_[kMaxGraphPoolSize];  // index = n_sequences - 1
    std::unique_ptr<struct LoopedEngine> looped_;  // runtime/engine_looped.h; user adapters refused
    // Guidance glue: RequestSteering::cfg_tick decides, this schedules owners and ends shadows.
    void cfg_tick_();

    // Serial offset-0 prefill graphs and the pinned greedy-sample staging: serial_.graphs(),
    // serial_.sample_pinned() (prefill/serial_prefill.h).
    // Decode graph pool per batch size, then the short prompt lengths (runtime.prefill_graph_prewarm).
    // at_init = false (idle PLE flip): keeps the prefix cache and a calibrated FP8 KV scale.
    void prewarm_graphs_(int32_t token_id, bool at_init);
    // Async conditional graph loop: graph_.loop() (DecodeGraphRunner::AsyncLoop).
    // Teacher-forced perplexity capture: output_ (output/output_perplexity.cpp).

    // ── Model-specific state ─────────────────────────────────────────
    std::unique_ptr<SSMState> ssm_state_;

    // Recurrent (SSM/GDN) state slot of each live sequence; the allocator and its free list are
    // StopAndSnapshot's (stop/stop_slots.cpp).
    RecurrentSlotMap recurrent_slot_of_;              // req.id -> slot
    // Device-side slot table for BATCHED GDN decode: max_batch_size ints,
    // allocated once beside the SSM state, refilled per step. Stable POINTER
    // on purpose: a CUDA graph captures the address, so which sequences are
    // in the step can change without forcing a re-capture.
    VramOwned<int> d_ssm_seq_slots_;
    std::vector<int> h_ssm_seq_slots_;  // per decode row: recurrent slot
    // Recurrent-state snapshots (hybrid prefix caching): LRU store of
    // per-sequence SSM/GDN state slabs keyed by the chained KV block hash of
    // the block-aligned prompt prefix they cover. Saved once per prefill,
    // restored at admission so multi-turn requests skip re-prefilling the
    // shared history (dense models need KV blocks only; hybrids also need
    // the recurrent state at the skip boundary).
    std::unique_ptr<RecurrentSnapshotStore> recurrent_snapshots_;
    std::unique_ptr<LayerOffloadManager> offload_mgr_;
    bool experts_on_host_ = false;
    bool dequant_done_ = false;
    // What the init resolve phase decided beyond rt_ (runtime/init/engine_init_plan.h): explicit
    // max_seq_len, Inkling2-Loop context and lookahead, KV rows ahead of a decode step.
    EngineInitPlan init_plan_;
    // One-shot guard for the resolved-dispatch summary (#1205).
    bool dispatch_dump_done_ = false;
    // Balloon reservation for the mandatory native-NVFP4 decode caches
    // (SfAtom slab + nvfp4_moe): held after weight upload until
    // pre_dequant_weights builds the caches. Plain cudaMalloc (not the async
    // pool) so the release is immediately visible to cudaMemGetInfo readers.

    ChatTemplate chat_template_;
    // Constraint pool, embedding pooling and rerank scoring: output_ (output/output_capture.h).

    // ── Pre-allocated prefill metadata (eliminates per-request cudaMalloc) ──
    VramOwned<char> prefill_pool_;
    size_t prefill_pool_size_ = 0;
    // Serial prefill regions and pinned staging: serial_ (SerialPrefill::MetaPool, Staging).
    // The same pool carries every other per-chunk / per-request int array
    // the serving paths upload, one fixed region per path, so none of them
    // allocates while serving (invariant I2). Sized in engine_kv_cache_init.cpp
    // from max_seq_len, max_batch_size and the block-table ceiling.
    void init_serving_metadata_pool_(int max_blocks, int kv_ceiling_effective, int kv_bs);
    // Ragged prefill regions: ragged_ (RaggedPrefill::MetaPool). Async-loop and constrained-pipeline
    // regions: decode_ (DecodeStep::bind_pool).

    // Device penalty histories of the n>1 decode loop and the batched verify (#1755, penalty_history.h).
    PenaltyHistory penalty_hist_;
    // Embedding scratch, encoder workspace: output_. MTP spec-decode state: spec_ (spec/spec_decoder.h).

    // Compare the first forward's actual claim against what the plan charged
    // (AUDIT B41). Diagnostic; logs the number to pin.
    // What the first forward actually claimed; SIZE_MAX until warmup measures
    // it, and stays SIZE_MAX when warmup is skipped. Sentinel, not 0, because
    // zero is a valid measurement: a `> 0` guard would silently fall back to
    // the assumed default and report a charge that was never taken.
    size_t measured_library_reserve_ = SIZE_MAX;
    // Identity + location for persisting the measurement (AUDIT B49). Filled in
    // init_kv_cache, consumed after warmup.
    LibraryReserveKey library_reserve_key_{};
    std::string library_reserve_cache_path_;
    // Init KV sizing inputs; warmup re-sizes the pool at its own measurement (#2436).
    KvReplanInput kv_replan_{};
    void apply_measured_library_reserve_();
    EngineCapabilities caps_;  // set at the end of init beside spec_.resolve_model_capable; all false before
    // After runtime_config_, rt_ and caps_ (services_ binds them; references only, so a later member
    // binds too); components are destroyed before vram_alloc_.
    EngineServices services_{runtime_config_,
                             rt_,
                             caps_,
                             vram_alloc_,
                             model_,
                             executor_,
                             stream_,
                             kv_manager_,
                             kv_cache_raw_,
                             decode_batch_pool_,
                             offload_mgr_,
                             swa_sizing_active_,
                             ssm_state_,
                             recurrent_slot_of_,
                             recurrent_snapshots_,
                             chat_template_};
    RequestSteering steering_{services_, looped_};  // + LoRA adapters (Looped owns the slot when set)
    PrefixPersist persist_{services_, config_, steering_};  // kv_cache.persist_dir (row 126)
    MropeBinder mrope_{services_};    // Qwen3-VL family: per-step M-RoPE positions
    MediaFrontend media_{services_};  // image, video, audio intake
    OutputCapture output_{services_};  // embeddings, rerank scores, perplexity, encoder, constraint pool
    SpecDecoder spec_{services_};     // speculation: draft sources, verify gates, counters
    // Stop vocabulary and think state, sampling params, recurrent slots, prefix snapshots, phrase bans
    // (stop/).
    StopAndSnapshot stop_{services_};
    // Decode pipeline, constrained pipeline, async graph loop (decode_graph/); after stop_ and spec_,
    // which it holds by reference.
    DecodeGraphRunner graph_{services_, stop_, spec_, mrope_};
    // StreamingLLM valve, middle-block eviction, KV swap to host (kv_pressure/); writes rt_ (the valve).
    KvPressure kv_pressure_{services_, rt_, config_};
    // Inkling2-Loop pool bind, slot resume, prefix-reuse cap, cross-slot snapshots (inkling/); creates
    // recurrent_snapshots_ on Inkling, reads output_ and media_ (declared before it).
    InklingServing inkling_{services_, recurrent_snapshots_, output_, media_};
    // Ragged prefill gates, wave geometry, forward and epilogue, mixed riders (prefill/); after stop_,
    // spec_ and mrope_, which it holds by reference.
    RaggedPrefill ragged_{services_, stop_, spec_, mrope_};
    // Serial chunked prefill: scope, chunk size, geometry, KV allocation, upload, forward, epilogue
    // (prefill/); after config_ and the siblings it holds by reference.
    SerialPrefill serial_{services_, config_, stop_, spec_, mrope_, media_, output_, steering_};
    // Applies a SerialPrefill::Outcome (finish, cancel) in the original order; true = the chunk's tail runs.
    [[nodiscard]] bool prefill_outcome_(std::shared_ptr<Request>& req, SerialPrefill::Outcome o);
    // Finish, mid-step cancel, the one per-request table list (C-4), held(id) (teardown/); after the
    // siblings it holds by reference.
    RequestTeardown teardown_{services_, config_,  scheduler_, stop_,     spec_,
                              output_,   inkling_, graph_,     steering_, serial_};
    // Verify gates, single-stream and batched verify drivers (spec/); after graph_ and stop_, which it
    // holds by reference, and the penalty histories it shares with the batched decode.
    SpecVerifyDriver spec_verify_{
        services_,        stop_,         spec_,    graph_, decode_graph_pool_[0], experts_on_host_,
        d_ssm_seq_slots_, penalty_hist_, steering_};
    // The batched decode step: per-row KV, verify routing, graph-pool forward, sampling, delivery, the
    // pipelined release (decode_step/); last of the components, it drives the ones above.
    DecodeStep decode_{services_,
                       {.decode_batch = sched_decode_batch_,
                        .prefill_batch = sched_prefill_batch_,
                        .scheduler = scheduler_,
                        .batch_pool = decode_batch_pool_,
                        .graph_pool = decode_graph_pool_,
                        .d_ssm_seq_slots = d_ssm_seq_slots_,
                        .h_ssm_seq_slots = h_ssm_seq_slots_,
                        .penalty_hist = penalty_hist_,
                        .kv_pressure_rejections = kv_pressure_rejections_,
                        .kv_ahead_tokens = init_plan_.kv_ahead_tokens,
                        .swa_burst_cap = swa_burst_cap_tokens_,
                        .experts_on_host = experts_on_host_,
                        .runtime_config = runtime_config_,
                        .graphs = graphs_,
                        .graph = graph_,
                        .spec = spec_,
                        .spec_verify = spec_verify_,
                        .stop = stop_,
                        .steering = steering_,
                        .mrope = mrope_,
                        .output = output_,
                        .kv_pressure = kv_pressure_,
                        .serial = serial_,
                        .teardown = teardown_}};
    EngineMetricsCell metrics_cell_;  // publish_metrics_snapshot() writes, metrics_snapshot() reads

    // ── SWA-aware KV sizing (kv_cache.swa_sizing) ────────────────────
    // Resolved once in init_kv_cache (gate + geometry). When active, every
    // forward's SWA layers go through the parallel SWA-group block tables;
    // the engine calls kv_manager_->swa().prepare/trim around each
    // forwarded token range (prefill chunks, decode steps, on-device
    // bursts, spec verify chunks).
    bool swa_sizing_active_ = false;
    int swa_window_max_ = 0;        // largest per-layer sliding window (tokens)
    int swa_slack_tokens_ = 0;      // rollback/boundary cushion (tokens)
    // Per-sequence on-device burst span the SWA group is sized for: the graph
    // decode loop clamps its step budget to this (no host trim mid-burst).
    // The prefill chunk is charged once per pool (trimmed on enqueue).
    int swa_burst_cap_tokens_ = 0;

    // ── Stream helpers ───────────────────────────────────────────────
    cudaStream_t prefill_stream() const;
    cudaStream_t decode_stream() const;
    size_t effective_free_vram() const;

    // ── Init sub-phases ────────────────────────────────────────────
    // The resolve phase before them (RoPE, dtypes, quant flags, batch, context, Inkling limits) is free
    // functions in runtime/init/ that write rt_, the RuntimeConfig keys they settle and init_plan_.
    [[nodiscard]] bool init_weights();
    [[nodiscard]] bool init_kv_cache();
    [[nodiscard]] bool init_features();
    void warmup();
    // One-shot "which kernels did this model actually resolve to" summary,
    // read back from compute/dispatch_record.h after the first step that has
    // seen both a prefill and a decode (#1205); after it, one more dense GEMM line per step that
    // recorded a new exit (decode routes, captured graphs).
    void log_resolved_dispatch_once_();

    // Chunked-prefill scope and the resolved chunk size: serial_.chunked_supported(), serial_.chunk_size().
    // Request finish and mid-step cancel, the per-request tables: teardown_ (teardown/request_teardown.h).

    // ── step() sub-phases ─────────────────────────────────────────────
    // The real step body. step() is a thin wrapper so the resolved-dispatch
    // summary runs on EVERY exit: the body has five early returns, and the
    // graphs-ON decode path leaves through the first of them (#1205 placed the
    // call before the final return, where decode almost never arrives).
    [[nodiscard]] bool step_impl_();

    // Schedule prefill/decode batches and reconfigure green contexts.
    // Returns true if there is work to do (batches non-empty).
    [[nodiscard]] bool step_schedule();

    // Process all prefill requests in sched_prefill_batch_.
    void step_prefill(cudaStream_t stream);

    // Process one prefill request (called from step_prefill): Inkling resume, then serial_ phases.
    void step_prefill_one(std::shared_ptr<Request>& req, int effective_chunk, cudaStream_t stream);

    // ── Cross-sequence ragged prefill (runtime.prefill_batch, roadmap 0(d)), glue over ragged_ ──
    // Concatenate the next chunk of each request into one ragged forward
    // (capped at effective_chunk total rows); requests that do not fit stay in
    // sched_prefill_batch_ for the next step. Engine allocates KV, cancels and finishes.
    // `riders` (mixed step): decoding requests whose next
    // token rides the same forward as one-row members, sampled and distributed
    // by decode_.deliver_riders, so the step needs no separate decode forward.
    void step_prefill_ragged_(std::vector<std::shared_ptr<Request>>& reqs, int effective_chunk,
                              cudaStream_t stream, std::vector<std::shared_ptr<Request>>* riders = nullptr);

    // ── Mixed prefill+decode step ──
    // While a burst ingests, every prefill step is followed by a decode step
    // for the wave's finishers, plus its host turnaround. Riding the
    // decoders as one-row members of the ragged prefill forward removes it:
    // their GEMM rows are free next to 2048 prefill rows, their attention
    // runs the per-sequence prefill route, sampling and delivery stay the
    // decode path's. Only decoders the ragged path admits (RaggedPrefill::rider_ok).
    // The decoders that ride this step (each with its KV block prepared),
    // empty when the step is not mixed.
    void mixed_collect_riders_(std::vector<std::shared_ptr<Request>>& riders);
    bool mixed_served_this_step_ = false;

    // The decode step, its KV and valve phase, sampling, delivery and the pipelined release: decode_
    // (decode_step/decode_step.h).
};

}  // namespace imp
