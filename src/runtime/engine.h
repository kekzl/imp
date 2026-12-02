#pragma once

#include "model/model.h"
#include "model/chat_template.h"
#include "runtime/scheduler.h"
#include "runtime/spec_gates.h"
#include "runtime/spec_batch_verify_state.h"
#include "runtime/batch.h"
#include "core/cuda_raii.h"
#include "runtime/cuda_graph.h"
#include "runtime/prefill_graph_cache.h"
#include "vision/vision_pipeline.h"
#include "vision/qwen3vl_pipeline.h"
#include "audio/audio_pipeline.h"
#include "runtime/engine_config.h"
#include "runtime/engine_capabilities.h"
#include "runtime/engine_metrics_snapshot.h"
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
#include "runtime/stop_mask.h"
#include "exec/executor_fwd.h"
#include "exec/inference_state.h"
#include "memory/device_owned.h"
#include <atomic>
#include <memory>
#include <vector>
#include <map>
#include <tuple>
#include <unordered_map>
#include <string>
#include <cstdint>
#include <cuda_runtime.h>


namespace imp {

struct ImageData;  // src/vision/image_processor.h (per-request vision)
struct QwenPatches;      // src/vision/image_processor.h
struct Request;          // runtime/request.h: complete only in the TUs that read it
struct VerifySampling;   // compute/sampling.h
struct ShadowPlanProbe;  // src/runtime/plan_shadow.h
struct PlanResult;       // src/memory/plan.h
struct MtpDraftWorkspace;  // src/compute/mtp_forward.h
struct MtpPassTables;      // src/compute/mtp_forward.h
struct MtpHeadGraphs;      // src/runtime/mtp_head_graph.h
struct MtpWorkspaceShape;  // src/compute/mtp_workspace_bytes.h
struct EncoderWorkspace;   // src/compute/encoder_forward.h
struct NvFP4QuantResult;   // src/quant/nvfp4_quant.h
class DSparkDrafter;       // src/runtime/dspark_drafter.h
class LoraAdapter;         // src/lora/lora_adapter.h
struct ControlVectorDevice;    // src/lora/control_vector.h
struct SaeDevice;              // src/exec/sae.h
class LayerOffloadManager;     // src/memory/layer_offload.h
class TokenRecycleTable;       // src/runtime/token_recycle_draft.h
class ConstraintManager;       // src/runtime/constraint_manager.h
class DecodeLogitsDiag;        // src/runtime/decode_logits_diag.h
struct MtpRequestState;        // src/runtime/spec_request.h
class RecurrentSnapshotStore;  // src/memory/recurrent_snapshot_store.h
struct RuntimeConfig;          // src/runtime/config.h: complete only in the TUs that read a key

// Typed owners of the forward-declared workspaces: operator() = delete, in engine.cpp.
struct MtpDraftWorkspaceDeleter { void operator()(MtpDraftWorkspace* ws) const noexcept; };
struct EncoderWorkspaceDeleter { void operator()(EncoderWorkspace* ws) const noexcept; };
struct MtpHeadGraphsDeleter {
    void operator()(MtpHeadGraphs* g) const noexcept;
};  // engine_spec_mtp_head_graph.cpp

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

    // LoRA hot-swap (#522): activation-path low-rank deltas, compose with
    // every quant tier (no weight patching). Swapping invalidates decode
    // graphs (captures hold adapter kernels/pointers); swap between requests.
    // lora_load returns adapter id >= 1, or 0 on failure; id 0 = base model.
    int lora_load(const std::string& path);
    [[nodiscard]] bool lora_set(int id);  // 0 deactivates
    [[nodiscard]] bool lora_unload(int id);  // frees it; slot stays empty, ids never reused (prefix salt = id)
    int active_lora() const { return active_lora_; }

    // Control vectors (row 114): id >= 1 or 0; one active engine-wide, set() re-captures graphs.
    int control_vector_load(const std::string& path);
    [[nodiscard]] bool control_vector_set(int id, float scale);
    int active_control_vector() const { return active_cvec_; }
    float active_control_vector_scale() const { return active_cvec_scale_; }

    // Lens, SAE, LoRA, control vector, phrase ban, CFG on this load (C-6); add_request drops the rest.
    [[nodiscard]] const EngineCapabilities& capabilities() const { return caps_; }
    // SAE (row 116): one Gemma Scope layout dir per engine; width, 0 = refused.
    int sae_load(const std::string& dir);
    [[nodiscard]] int sae_width() const;

    // Reset batch pool upload cache (call on context_reset to prevent
    // stale block table pointers when KV blocks are reused)
    void reset_batch_pool_cache();

    // Chunked-prefill-aware teacher-forced perplexity (imp_perplexity).
    // begin: uploads tokens + zeroes the per-position NLL buffer; prefix-cache
    // reuse is bypassed while active so every position is forwarded (avoids
    // stale reads from step_prefill_one's chunk-only hidden_ retention).
    // end: fixed-order host reduction (bit-reproducible), returns exp(mean
    // NLL) in *out_ppl, always frees the buffers.
    [[nodiscard]] bool begin_perplexity_capture(std::span<const int32_t> tokens);
    [[nodiscard]] bool end_perplexity_capture(double* out_ppl);

    // Image tokens the pending Qwen3-VL image expands to, 0 when none. The
    // caller needs this BEFORE tokenizing, because the chat template emits one
    // placeholder and the prompt has to hold this many.
    int pending_image_tokens() const;
    // The same total, split per pending image — what `expand_image_placeholders`
    // needs, since each placeholder expands to its OWN picture's count.
    std::vector<int> pending_image_token_counts() const;
    // Server path: CPU-only patchify (safe off the batch worker) and the token
    // count the prompt must reserve for it.
    [[nodiscard]] bool preprocess_image_qwen(std::span<const uint8_t> data, QwenPatches& out) const;
    int image_tokens_of(const QwenPatches& patches) const;
    static constexpr size_t kQwenVideoMaxFrames = 768;  // video: 2..768 frames -> 1 QwenPatches per pair
    [[nodiscard]] bool preprocess_video_qwen(std::span<const std::span<const uint8_t>> frames,
                                             std::vector<QwenPatches>& groups) const;
    void add_pending_qwen_video(std::vector<QwenPatches> groups, size_t content_hash);  // CLI, after images
    // Dynamic-resolution in-checkpoint tower: the Qwen3-VL pipeline or the Inkling2 encoder.
    bool has_qwen_vision() const noexcept { return qwen_vision_.is_ready() || inkling_vision_ != nullptr; }
    [[nodiscard]] VisionFamily vision_family() const noexcept {
        return inkling_vision_ ? VisionFamily::Inkling2 : qwen_vision_.family();
    }
    // Vision: set image for next generation. Returns false if no mmproj loaded.
    // `set_` replaces whatever was pending; `add_` appends, which only the
    // Qwen3-VL tower supports (the mmproj tower holds exactly one image).
    [[nodiscard]] bool set_image(const std::string& path);
    [[nodiscard]] bool set_image_from_memory(std::span<const uint8_t> data);
    [[nodiscard]] bool add_image(const std::string& path);
    [[nodiscard]] bool add_image_from_memory(std::span<const uint8_t> data);
    void clear_image();
    bool has_vision() const noexcept { return vision_.is_available() || has_qwen_vision(); }
    bool has_vision_input() const noexcept { return vision_.has_input(); }
    // Per-request vision (server batched path). preprocess_image is CPU-only
    // (safe off the worker). encode_image_for runs the GPU encode into
    // req->vision_emb: MUST be called from the batch worker (serialized,
    // shares the encoder workspace). False when no vision model or image.
    [[nodiscard]] bool preprocess_image(std::span<const uint8_t> data, ImageData& out);
    [[nodiscard]] bool encode_image_for(Request& req);
    // Gemma-4 audio: is_ready(), token ids and preprocess() (WAV -> log-mel, CPU, any thread).
    // encode_audio_for: GPU encode of req.audios into req.vision_emb (spliced at the audio soft
    // token), batch worker only; false without a tower.
    const AudioPipeline& audio() const noexcept { return audio_; }
    [[nodiscard]] bool encode_audio_for(Request& req);
    // mmproj splice and marker ids, soft tokens per picture (0 without a tower): the server's render check.
    [[nodiscard]] MmprojImageTokens mmproj_image_tokens() const noexcept { return vision_.image_tokens(); }

    // Enable MTP-based speculative decoding. K = draft length (1-4 typical).
    // Requires model->mtp_->loaded. Allocates the MTP workspace via the VRAM
    // allocator. False when the head is absent or the workspace alloc fails.
    [[nodiscard]] bool enable_mtp_spec_decode(int k);
    [[nodiscard]] bool mtp_spec_decode_enabled() const noexcept { return mtp_spec_k_ > 0; }
    int  mtp_spec_decode_k() const noexcept { return mtp_spec_k_; }

    // mtp_draft_one: one draft step. Not for direct production use; wired
    // into the decode loop internally.
    // Encoder embedder (#836): pooled + L2-normalized embedding for `tokens`.
    // Only valid when the loaded model is encoder-only (profile().is_encoder).
    [[nodiscard]] bool encoder_embed(std::span<const int32_t> tokens, std::vector<float>& out);
    bool is_encoder_model() const { return encoder_ws_storage_ != nullptr; }
    // The model has a reasoning closer id the engine can force (</think> or Harmony <|end|>, #2420).
    [[nodiscard]] bool think_closer_available() const noexcept { return think_end_id_ >= 0; }
    // Tokens one encoder_embed call can take, [CLS]/[SEP] included (0 = not an encoder).
    int encoder_max_tokens() const;

    [[nodiscard]] bool mtp_draft_one(int prev_token_id, const void* d_h_prev,
                       int hidden_dim, int vocab_size, int* out_token_id,
                       const int32_t* d_prev_token = nullptr,
                       int32_t* d_out_token = nullptr);

    // Feed one prefill chunk's (token, hidden) pairs into the MTP-side KV
    // cache so the head enters decode with the same context as the main
    // model. Call right after the chunk forward (hidden_ holds only this
    // chunk). Pairs follow the DeepSeek MTP convention (emb(t_{i+1}), h_i);
    // the LAST chunk's final pair uses the just-sampled next_token and seeds
    // the pending draft chain. Handles bind/reuse via longest-common-prefix
    // truncation, unbinds on an uncoverable gap. Best-effort: failure just
    // disables MTP drafting for this request.
    void mtp_prefill_feed_chunk(const Request& req, int offset, int chunk_len,
                                int next_token /* -1 on non-last chunks */);

    // Tracks MTP next-token prediction accuracy against the actual sampled
    // token. Populated by step_decode when mtp_spec_decode_enabled() and the
    // batch is single-sequence. Informational only, does not affect generation.
    struct MtpAccuracy {
        int matches = 0;
        int total   = 0;
        float rate() const { return total > 0 ? static_cast<float>(matches) / total : 0.0f; }
    };
    MtpAccuracy mtp_accuracy() const noexcept { return mtp_accuracy_; }
    // Per-lookahead accept rate: chain_accept_[k] tracks drafts that were the
    // (k+1)-th in a chain at draft time. chain_accept_[0] == mtp_accuracy_;
    // chain_accept_[1] predicts 2 steps ahead, etc.
    std::vector<MtpAccuracy> mtp_chain_accept() const noexcept { return mtp_chain_accept_; }
    void mtp_accuracy_reset() noexcept;  // also resets MTP KV cache pos

    // Capture-fidelity tallies (diagnostics.spec_capture_fidelity). checked is
    // the number of cached-graph replays compared against an eager forward of
    // the same state; differing counts those whose row-0 argmax disagreed.
    struct SpecCaptureFidelity {
        long long checked = 0;
        long long differing = 0;
        double max_delta = 0.0;
    };
    SpecCaptureFidelity spec_capture_fidelity() const noexcept {
        return {spec_fidelity_checked_, spec_fidelity_differing_, spec_fidelity_max_delta_};
    }

    // Accessors for C API
    Scheduler* scheduler() const noexcept { return scheduler_.get(); }
    KVCacheManager* kv_manager() const noexcept { return kv_manager_.get(); }

    // The recurrent (SSM/GDN) state pool, or nullptr without one, and the
    // slot a request holds (-1 once released at finish). Readable so a test
    // can compare STATE across two prefill routes: a chained snapshot restore
    // and a cold prefill can diverge in state before it crosses an argmax.
    SSMState* ssm_state() const noexcept { return ssm_state_.get(); }
    int recurrent_slot(int req_id) const;
    // A graph burst (running or parked) still references req_id: false after cancel_request(Wait) (C-5).
    [[nodiscard]] bool graph_burst_holds(int req_id) const;

    // Speculative-decode counters (#1321), engine thread and tests only; /metrics reads them
    // through metrics_snapshot(). Types in engine_metrics_snapshot.h.
    using SpecSourceStats = imp::SpecSourceStats;
    using SpecStats = imp::SpecStats;
    const SpecStats& spec_stats() const noexcept { return spec_stats_; }
    // Copy the stepping thread published at the end of the last step (or init, or an idle tick):
    // the only engine state another thread may read while the engine runs (C-13).
    EngineMetricsSnapshot metrics_snapshot() const { return metrics_cell_.read(); }
    // Stepping thread only: step(), init() and the server worker's idle tick call it.
    void publish_metrics_snapshot();
    KVCache* kv_cache() const noexcept { return kv_cache_raw_; }
    // True when the KV pool fell back to its rescue floor (a few hundred
    // tokens, not a full context); every prompt past it is cancelled at
    // admission. Permanent for the process (pool sized once at init); the
    // server reads this since /health and /v1/models do not reflect it.
    [[nodiscard]] bool kv_pool_floored() const noexcept { return kv_pool_floored_; }
    // KV-pressure events, for /metrics (#1641). Counted in the engine, where
    // the decision is made; the server reads them at scrape time.
    uint64_t kv_pressure_rejections() const noexcept {
        return kv_pressure_rejections_.load(std::memory_order_relaxed);
    }
    // Requests swapped to host instead of cancelled on a dry pool, process total (#2486).
    uint64_t kv_swaps_out() const noexcept { return kv_swaps_out_.load(std::memory_order_relaxed); }
    // Steps whose decoders rode the ragged prefill forward
    // (mixed step); the test and /metrics read it.
    uint64_t mixed_decode_steps() const noexcept {
        return mixed_decode_steps_.load(std::memory_order_relaxed);
    }
    // Most sequences one ragged prefill forward carried since the last reset (tests, #2198).
    int ragged_prefill_max_seqs() const noexcept {
        return ragged_prefill_max_seqs_.load(std::memory_order_relaxed);
    }
    void reset_ragged_prefill_max_seqs() noexcept {
        ragged_prefill_max_seqs_.store(0, std::memory_order_relaxed);
    }
    // Counted by the pool itself, not mirrored here: growth is decided in
    // KVCache::try_grow_to and a second copy is a second thing to keep in sync.
    uint64_t kv_pool_growths() const noexcept { return kv_cache_raw_ ? kv_cache_raw_->growths() : 0; }
    const PrefillGraphCache& prefill_graphs() const noexcept { return prefill_graphs_; }
    // StreamingLLM auto-enable events (pool >90% full). Each one also demotes
    // CUDA graphs until the pressure clears (promote_graphs_), so it is the
    // preemption signal an operator wants as a counter, not as a WARN line.
    uint64_t streaming_kv_auto_enables() const noexcept {
        return streaming_kv_auto_enables_.load(std::memory_order_relaxed);
    }
    // Blocks StreamingLLM evicted, process total. The demotion stays pinned only
    // while a live sequence carries evicted KV (Scheduler::active_evicted_count).
    uint64_t streaming_kv_evicted_blocks() const noexcept {
        return streaming_kv_evicted_blocks_.load(std::memory_order_relaxed);
    }
    // Times the mid-run demotion was lifted again.
    uint64_t graph_repromotions() const noexcept {
        return graph_repromotions_.load(std::memory_order_relaxed);
    }
    // Counted by the manager (the reclaim is decided there), read here so
    // /metrics needs no manager handle.
    uint64_t prefix_cache_evictions() const noexcept {
        return kv_manager_ ? kv_manager_->cached_block_evictions() : 0;
    }
    const KVHostSpill* kv_host_spill() const noexcept {
        return kv_manager_ ? kv_manager_->host_spill() : nullptr;
    }
    const RecurrentSnapshotStore* recurrent_snapshots() const noexcept { return recurrent_snapshots_.get(); }
    Model* model() const noexcept { return model_.get(); }
    // Effective context window allocated by the engine (VRAM-aware auto-sizing
    // in init_compute_max_seq_len_), may be < the model's declared max context.
    // Callers MUST gate prompt length on this, not model().config().max_seq_len,
    // or an over-long prompt overruns the KV/position buffers (SIGSEGV).
    int max_seq_len() const noexcept { return rt_.max_seq_len; }
    const ChatTemplate& chat_template() const noexcept { return chat_template_; }
    const std::vector<int32_t>& banned_token_ids() const { return banned_token_ids_; }
    GraphExecutor* executor() const noexcept { return executor_.get(); }
    VRAMAllocator& vram_allocator() noexcept { return vram_alloc_; }

    // Per-Engine RuntimeConfig (replaces the RuntimeConfig::current()
    // singleton). Engine::init snapshots the loaded config; engine_init_resolver
    // mutates it in place for arch-specific defaults; GraphExecutor reads a
    // non-owning pointer set via set_dispatch_policy().
    const RuntimeConfig& runtime_config() const noexcept { return runtime_config_; }

    // Why CUDA graphs are off, or None if they are on. Readable so a test can
    // assert the *reason* rather than the resolved bool: several inputs can
    // turn graphs off, and "off for the reason asked for" is the property that
    // distinguishes an honoured setting from a coincidence.
    GraphDemotionReason graph_demotion_reason() const noexcept { return graph_demotion_; }
    // Decode steps a captured graph served: per-step replays (all batch sizes) plus graph-loop tokens.
    // verify's graphs gate reads it (imp-cli --bench); the ON/OFF tok/s ratio is 1.02x on native Linux.
    long long decode_graph_replays() const noexcept {
        long long n = graph_loop_tokens_;
        for (const auto& r : decode_graph_pool_)
            n += r.replay_count();
        return n;
    }
    RuntimeConfig& mutable_runtime_config() noexcept { return runtime_config_; }

private:
    // ── Core components ──────────────────────────────────────────────
    VRAMAllocator vram_alloc_;
    std::unique_ptr<TouchAudit> touch_audit_;  // diagnostics.vram_touch_audit
    // Per-Engine runtime configuration (replaces the RuntimeConfig::current()
    // process-wide singleton). Initialized from take_pending_runtime_config()
    // at the start of Engine::init(); tool mains stash the loaded config via
    // set_pending_runtime_config() first, embeddings without one get an
    // env-seeded default. Mutated in-place afterward by engine_init_resolver
    // helpers for arch-specific defaults (deterministic_gemm, prefill_graph).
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

    // compute_native_cache_demand(*model_) is a pure function of the
    // checkpoint's tensor shapes (stable pre- and post-upload by contract).
    // Scan once, reuse everywhere (auto batch/ctx sizing, VRAM planning).
    const NativeCacheDemand& native_cache_demand() {
        if (!native_cache_demand_valid_) {
            native_cache_demand_ = compute_native_cache_demand(*model_);
            native_cache_demand_valid_ = true;
        }
        return native_cache_demand_;
    }
    NativeCacheDemand native_cache_demand_{};
    bool native_cache_demand_valid_ = false;
    std::unique_ptr<Scheduler> scheduler_;
    std::unique_ptr<KVCacheManager> kv_manager_;
    KVCache* kv_cache_raw_ = nullptr;  // Non-owning pointer (owned by kv_manager_)
    bool kv_pool_floored_ = false;     // the pool is the rescue floor, not a size
    std::atomic<uint64_t> kv_pressure_rejections_{0};
    std::atomic<uint64_t> streaming_kv_auto_enables_{0};
    std::atomic<uint64_t> streaming_kv_evicted_blocks_{0};
    std::atomic<uint64_t> graph_repromotions_{0};
    // Inkling2-Loop per-slot conv state and sliding K/V rings (exec/inkling_slab.h): before executor_, whose
    // forwards view it, so it is freed after them.
    InklingSlab inkling_slab_;
    std::unique_ptr<GraphExecutor> executor_;
    CudaStream stream_;
    CudaEvent prefill_done_;
    CudaEvent decode_done_;
    int next_request_id_ = 0;

    // ── Decode batching ──────────────────────────────────────────────
    GPUBatchPool decode_batch_pool_;
    BatchBuilder decode_builder_;
    std::vector<int> padded_block_table_;
    std::vector<int> padded_swa_block_table_;
    std::vector<std::shared_ptr<Request>> sched_prefill_batch_;
    // Round-robin cursor for the prefill token budget (#1643): taking a
    // fixed prefix of the batch would starve every later ingest, which is the
    // failure #1634/#1637 came from.
    int sched_prefill_last_id_ = -1;
    std::vector<std::shared_ptr<Request>> sched_decode_batch_;
    std::vector<std::shared_ptr<Request>> valid_decode_;

    // ── CUDA Graphs ──────────────────────────────────────────────────
    // Per-batch-size graph pool: avoids re-capture when batch size changes
    // during continuous batching (key = n_sequences). Sized 64 to cover the
    // server's default max_batch_size without extra VRAM (a CudaGraphRunner
    // is a few empty pointers until first capture).
    static constexpr int kMaxGraphPoolSize = 64;
    CudaGraphRunner decode_graph_pool_[kMaxGraphPoolSize];  // index = n_sequences - 1
    std::vector<std::unique_ptr<LoraAdapter>> lora_adapters_;
    int active_lora_ = 0;
    std::unique_ptr<struct LoopedEngine> looped_;  // runtime/engine_looped.h; user adapters refused
    std::vector<std::unique_ptr<ControlVectorDevice>> control_vectors_;
    int active_cvec_ = 0;  // ids never reused: the prefix salt is (id, scale)
    float active_cvec_scale_ = 0.0f;
    size_t control_vector_salt_() const;
    // Decode forward must run eager: diagnostics.profile, or a logit lens row (its stash is armed here).
    [[nodiscard]] bool decode_eager_only_(const std::vector<std::shared_ptr<Request>>& rows);
    // Pool graph for n_seq rows: graphs on, pool slot exists, and no 2+ row F16-expert MoE (B-170).
    [[nodiscard]] bool decode_graph_usable_(int n_seq) const;
    // Logit lens (row 115): prefill stashes the chunk's last row; collect reads every armed row out after
    // sampling into output_lens and disarms. Both are no-ops without a lens request.
    void logit_lens_arm_prefill_(const Request& req, int n_tokens);
    std::unique_ptr<SaeDevice> sae_;
    // DSpark block drafter (speculative.dspark_model, engine_dspark.cpp): its context rows come from the
    // executor feature tap into dspark_feat_ ([executor max tokens, feature_dim] FP16).
    std::unique_ptr<DSparkDrafter> dspark_;
    VramOwned<char> dspark_feat_;
    VramOwned<char> spec_probe_row_;  // [vocab] float, spec_constraint_allows_
    int dspark_req_ = -1;  // request whose context the drafter holds
    [[nodiscard]] bool init_dspark_();
    void dspark_prefill_feed_(const Request& req, int offset, int n);
    std::vector<int32_t> dspark_draft_(const Request& req);
    void dspark_post_verify_(int rows, int pos0);
    [[nodiscard]] bool sae_arm_decode_(const std::vector<std::shared_ptr<Request>>& rows);
    void sae_arm_prefill_(const Request& req, int n_tokens, bool last_chunk, cudaStream_t stream);
    void sae_collect_(const std::vector<std::shared_ptr<Request>>& rows, cudaStream_t stream);
    void logit_lens_collect_(const std::vector<std::shared_ptr<Request>>& rows,
                             const std::vector<int32_t>& tokens, cudaStream_t stream);
    // diagnostics.decode_logits_dump / _ref: one teacher-forced decode row (engine_logit_lens.cpp).
    void decode_logits_diag_(const Request& req, const float* logits, int vocab, int32_t forced);
    std::shared_ptr<DecodeLogitsDiag> decode_logits_diag_state_;  // shared_ptr: incomplete type here
    // Banned phrases (row 118, runtime/phrase_ban.h): token-0 logits saved at prefill, token 0 checked
    // and resampled on a hit, every decode append checked (true = rewound to the phrase start).
    void phrase_save_logits_(Request& req, const Tensor& logits, cudaStream_t stream);
    int32_t phrase_first_token_(Request& req, int32_t token, cudaStream_t stream, bool resample = false);
    [[nodiscard]] bool phrase_after_append_(Request& req, cudaStream_t stream);
    void phrase_rewind_(Request& req, size_t pos, cudaStream_t stream);
    void phrase_ban_init_(Request& req) const;
    VramOwned<float> phrase_scratch_;  // [vocab] token-0 logits for a resample
    struct PhraseRecurrent;            // hybrids: recurrent slabs + replay logprobs, engine_phrase_ban.cpp
    struct PhraseRecurrentFree {
        void operator()(PhraseRecurrent* p) const;
    };
    std::unordered_map<int, std::unique_ptr<PhraseRecurrent, PhraseRecurrentFree>> phrase_rec_;
    PhraseRecurrent& phrase_rec_of_(int req_id);
    void phrase_release_(int req_id);
    void phrase_snapshot_(Request& req, int slot, int consumed, cudaStream_t stream);
    void decode_append_row_(std::shared_ptr<Request>& req, int32_t next_token, Tokenizer* tok,
                            cudaStream_t stream);
    // Classifier-free guidance (row 117, runtime/cfg_guidance.h): owner held until its shadow prefilled,
    // pair rows filtered together, owner row combined before sampling, shadow takes the owner token.
    void cfg_admit_(std::shared_ptr<Request> req);
    void cfg_tick_();
    void cfg_pair_rows_(std::vector<std::shared_ptr<Request>>& rows);
    void cfg_combine_rows_(const std::vector<std::shared_ptr<Request>>& rows, const Tensor& logits,
                           cudaStream_t stream) const;
    void cfg_mirror_tokens_(const std::vector<std::shared_ptr<Request>>& rows,
                            std::vector<int32_t>& tokens) const;
    void cfg_prefill_logits_(Request& req, const Tensor& logits, cudaStream_t stream);
    void cfg_first_token_(Request& req);
    std::vector<std::shared_ptr<Request>> cfg_held_, cfg_shadows_;
    VramOwned<float> cfg_scratch_;  // [vocab] the shadow's first-token logits
    size_t prefix_salt_(const Request& req) const;
    void bind_cache_key_tokens_(Request& req) const;  // Request::cache_key_tokens at admission
    int last_decode_max_blocks_per_graph_[kMaxGraphPoolSize] = {};
    // pow2-bucketed context HIGH-WATER MARK at the last (re)capture: the
    // decode-attention launch topology (split-K num_splits, GQA vs split
    // kernel) derives from max_context_len on the HOST, so a graph captured
    // at a small context replays a stale topology at a much larger one (#948
    // IMA). Monotonic: shrink replays reuse the large-ctx capture (empty
    // splits write sentinels); only growth forces re-derivation.
    int last_decode_max_ctx_per_graph_[kMaxGraphPoolSize] = {};
    // Request-id key of the batch at the last (re)capture; read under runtime.deterministic only.
    uint64_t last_decode_batch_key_per_graph_[kMaxGraphPoolSize] = {};

    // ── Pipelined batched decode (one step in flight) ────────────────
    // Step N+1 (device token-chain + forward-graph replay + sampler enqueue
    // into the other slot-parity half) is enqueued BEFORE step N's tokens
    // are read back; the host then event-waits on step N's gather only and
    // does its bookkeeping while the GPU runs N+1. See step_decode_pipeline_.
    struct BatchedDecodePipeline {
        bool in_flight = false, draining_release = false;  // draining: finish spans include the final token
        int parity = 0;    // slot-set parity of the IN-FLIGHT step
        int n = 0;
        int graph_idx = -1;
        std::vector<std::shared_ptr<Request>> rows;  // batch composition (order fixed)
        GPUBatch gpu;                                // pool pointers of the entered batch
        InferenceState base_state;                   // sampling-field template (entry copy)
        // Rows that host-finished while a chained step was still in flight:
        // their KV must stay allocated until that step's writes completed
        // (the chained forward writes their next KV slot), so free_sequence
        // et al. are deferred to the drain (finish_request_release_).
        std::vector<std::shared_ptr<Request>> deferred_release;
        // #1003: chained steps since the last spec-yield probe — the chain
        // breaks every N steps so the plain path's round-robin verify can run.
        int steps_since_spec_yield = 0;
    };
    BatchedDecodePipeline bd_pipe_;
    // Mapped-pinned block-table patch staging for the chain-advance kernel
    // (parity-alternated so a set is never rewritten while a kernel may
    // still read it). Allocated lazily on first pipeline entry.
    PinnedBuffer h_bt_patch_off_[2];  // mapped (T5b); d_* below is .device()
    PinnedBuffer h_bt_patch_val_[2];
    int* d_bt_patch_off_[2] = {nullptr, nullptr};
    int* d_bt_patch_val_[2] = {nullptr, nullptr};
    int bt_patch_cap_ = 0;
    // Per-row device output-token history for penalty rows: the server
    // defaults to repetition_penalty 1.05, so the common serving row DOES
    // carry penalties — chained steps sample against this history (host
    // upload at entry, advance-kernel append per step). Mapped-pinned
    // per-row append positions, parity-alternated like the patches.
    VramOwned<int32_t> d_pipe_hist_;
    int pipe_hist_stride_ = 0;
    PinnedBuffer h_hist_pos_[2];  // mapped (T5b)
    int* d_hist_pos_[2] = {nullptr, nullptr};

    // Serial offset-0 prefill graphs (runtime.prefill_graph) keyed by (chunk_len, block count, FP8
    // KV calibration generation, recurrent slot or -1): the recurrent kernels bake their slot's
    // state pointers into the graph. One runner per short length (runtime.prefill_graph_prewarm).
    PrefillGraphCache prefill_graphs_;
    // runtime.prefill_graph_prewarm: capture the short prompt lengths before the engine goes ready.
    void prewarm_prefill_graphs_(int32_t token_id);
    // T5b (memory/host_pinned.h): pinned staging for the graph-captured
    // greedy sample. NOT the executor's same-named member — see AUDIT B59.
    PinnedBuffer h_sample_pinned_;
    // Async conditional graph loop
    CudaGraphConditionalRunner async_graph_runner_;
    std::shared_ptr<Request> async_graph_req_;
    int* async_d_block_tables_ = nullptr;
    std::vector<int32_t> async_pending_tokens_;
    int async_pending_cursor_ = 0;
    long long graph_loop_tokens_ = 0;  // tokens the conditional graph loop delivered (decode_graph_replays)
    // Burst-hybrid speculation: after a bounded (step_limit) burst drains,
    // the runner stays "parked" with its captured graph + block-table buffer
    // so the next burst of the SAME request can rearm instead of recapture.
    int async_parked_req_id_ = -1;
    int async_bt_capacity_ = 0;  // block-table slots baked into the graph
    int* async_d_block_tables_swa_ = nullptr;  // SWA-group mirror (kv_cache.swa_sizing)
    // The two views point into the serving metadata pool (d_agl_block_tables_*) or at these
    // owners, which hold a table only when the fallback allocated it (two allocations).
    DeviceOwned<int> async_bt_own_, async_bt_swa_own_;
    // Drops the async loop's block tables: nulls the views, resets the owners. The one release
    // for the teardown sites (scheduler, rearm rebuild, warmup, ~Engine).
    void release_async_block_tables_();

    // Pipelined constrained decode (json_mode / json_schema, single sequence).
    // Constrained requests can't run the conditional graph loop (the grammar
    // FSM lives on the host), but the eager path leaves the GPU idle during
    // every host turnaround (FSM update + mask compute + relaunch). This mode
    // keeps the host FSM authoritative and hides its latency instead: each
    // tick enqueues [mask + sample + advance] for the in-flight forward AND
    // the NEXT forward (which reads the freshly sampled token from device
    // memory), so the GPU is already deep in forward N+1 while the host
    // processes token N.
    struct ConstrainedPipeline {
        bool active = false;
        std::shared_ptr<Request> req;
        CudaGraphRunner runner;  // captures forward_logits only
        InferenceState state{};  // stable device pointers for the whole run
        Tensor logits;           // fixed-address logits view (workspace buffer)
        int32_t* d_token = nullptr;  // SAMPLE_SCRATCH_BYTES (token + multi-block sampler scratch)
        int* d_pos = nullptr;        // [1] current position
        int* d_ctx = nullptr;        // [1] current context length
        int* d_bt = nullptr;         // uploaded block table
        int* d_bt_swa = nullptr;     // SWA-group mirror (kv_cache.swa_sizing)
        // d_bt / d_token / d_pos / d_ctx point into the serving metadata pool (d_cp_*) or at
        // these four owners, which are empty on the pool path.
        DeviceOwned<void> own[4];
        int32_t* d_banned = nullptr;  // banned token ids (engine-owned d_banned_tokens_, not freed here)
        PinnedBuffer h_token;  // pinned landing for the sampled token (T5b)
        CudaEvent ev;                // sampled-token-ready event
        int budget = 0;              // tokens coverable by pre-allocated KV
        int produced = 0;            // tokens harvested by this pipeline
        bool forward_in_flight = false;
    };
    ConstrainedPipeline cpipe_;

    // Teacher-forced perplexity capture (begin/end_perplexity_capture).
    // Device buffers of length n; step_prefill_one writes per-position NLL
    // for every forwarded chunk while active.
    struct PplCapture {
        bool active = false;
        int n = 0;
        DeviceOwned<int32_t> d_tokens;
        DeviceOwned<double> d_nll;
        DeviceOwned<int32_t> d_match;  // per-pos greedy-argmax == next-token
    } ppl_capture_;

    // ── Model-specific state ─────────────────────────────────────────
    std::unique_ptr<SSMState> ssm_state_;

    // Recurrent (SSM/GDN) state-slot allocator. One slot per concurrent
    // sequence (capacity == config.max_batch_size). Slots MUST be unique
    // among live sequences: the recurrent state IS the sequence's memory, so
    // a shared slot leaks one request's context into another.
    std::vector<int> free_recurrent_slots_;           // available slot ids
    RecurrentSlotMap recurrent_slot_of_;              // req.id -> slot
    // Device-side slot table for BATCHED GDN decode: max_batch_size ints,
    // allocated once beside the SSM state, refilled per step. Stable POINTER
    // on purpose: a CUDA graph captures the address, so which sequences are
    // in the step can change without forcing a re-capture.
    VramOwned<int> d_ssm_seq_slots_;
    std::vector<int> h_ssm_seq_slots_, h_seq_ids_;  // per decode row: recurrent slot, request id
    bool recurrent_slots_initialized_ = false;
    // Recurrent-state snapshots (hybrid prefix caching): LRU store of
    // per-sequence SSM/GDN state slabs keyed by the chained KV block hash of
    // the block-aligned prompt prefix they cover. Saved once per prefill,
    // restored at admission so multi-turn requests skip re-prefilling the
    // shared history (dense models need KV blocks only; hybrids also need
    // the recurrent state at the skip boundary).
    std::unique_ptr<RecurrentSnapshotStore> recurrent_snapshots_;
    // SWA window snapshots (kv_cache.swa_snapshot_mb): packed windowed-layer
    // KV per prefix hash, makes prefix caching valid under SWA sizing.
    std::unique_ptr<RecurrentSnapshotStore> swa_snapshots_;
    VramOwned<char> swa_snap_slab_;  // pack/save scratch, swa_snapshot_bytes()
    // Hybrid decode fairness: round-robin rotation state for the batch-1
    // recurrent decode (quantum-based; see step_decode).
    int hybrid_active_req_ = -1;    // request id currently holding the decode slice
    int hybrid_slice_start_ = 0;    // its output_tokens.size() at slice start
    bool hybrid_decode_waiting_ = false;  // other hybrid requests wait this step
    // Recurrent slot whose state pointers the decode graph pool captured.
    // A replay for a request in a DIFFERENT slot would read/write the wrong
    // sequence's state — invalidate (graph-exec update) on slot change.
    int decode_graph_recurrent_slot_ = -1;
    std::unique_ptr<LayerOffloadManager> offload_mgr_;
    bool experts_on_host_ = false;
    bool dequant_done_ = false;
    // max_seq_len came from the operator (--max-seq-len / runtime.max_seq_len /
    // C-API), not the auto resolver. The KV pool check needs the two apart: an
    // auto value is a projection the measured residual may undercut; an
    // explicit one is a request that must be honoured or refused out loud.
    bool max_seq_len_explicit_ = false;
    // One-shot guard for the resolved-dispatch summary (#1205).
    bool dispatch_dump_done_ = false;
    // Why CUDA graphs were turned off, if they were. First reason wins: a model
    // demoted for pure-SSM layers that later also hits KV pressure was never
    // graph-eligible in the first place, and that is the answer worth keeping.
    GraphDemotionReason graph_demotion_ = GraphDemotionReason::None;
    // Balloon reservation for the mandatory native-NVFP4 decode caches
    // (SfAtom slab + nvfp4_moe): held after weight upload until
    // pre_dequant_weights builds the caches. Plain cudaMalloc (not the async
    // pool) so the release is immediately visible to cudaMemGetInfo readers.
    // The banned-token list is built once at warmup; one engine-owned copy,
    // uploaded once, serves all three graph paths (AUDIT B28).
    // VramOwned, not a raw pointer plus cudaFree in engine.cpp: pairs the
    // alloc/free in one place. Frees through the allocator that produced it,
    // once, in its own destructor.
    VramOwned<int32_t> d_banned_tokens_;
    // Upload d_banned_tokens_ if not already resident. Returns nullptr when
    // the list is empty or the upload failed; callers then simply mask nothing.
    const int32_t* banned_tokens_device_(cudaStream_t stream);

    // Stop ids masked on the steps should_stop would suppress one (stop_mask.h).
    StopMask stop_mask_;

    ChatTemplate chat_template_;

    // ── Extracted subsystems ─────────────────────────────────────────
    VisionPipeline vision_;
    // Qwen3-VL's tower rides in the model checkpoint, not in a separate mmproj
    // GGUF, and its token count is per-image — so it gets its own pipeline
    // rather than a mode inside `vision_`.
    Qwen3VLPipeline qwen_vision_;
    // Gemma-4 audio tower from the checkpoint (model->audio_tower); per-clip token counts.
    AudioPipeline audio_;
    // [3, n] device scratch for M-RoPE positions, refilled per step. Two
    // buffers: a captured decode graph bakes in the POINTER, so growing one
    // shared buffer would reallocate it and leave replayed graphs reading
    // freed memory. The decode buffer is sized once to the batch ceiling and
    // never moves; only the prefill one grows.
    VramOwned<int32_t> d_mrope_prefill_;
    int mrope_prefill_cap_ = 0;
    VramOwned<int32_t> d_mrope_decode_;
    int mrope_decode_cap_ = 0;
    // Binds M-RoPE onto a SINGLE-request decode state (graph templates, the
    // speculative chunk). Generated text needs only the scalar delta, so this
    // is the whole binding for every decode path.
    void bind_mrope_single_(InferenceState& state, const Request& req, cudaStream_t stream);
    void free_mrope_buffers_();
    std::vector<int32_t> h_mrope_scratch_;
    // Uploads `h_mrope_scratch_` ([3, n]) and points `state.mrope` at it, with
    // the section split from the model config. No-op for a model without
    // M-RoPE, which is how every text-only model keeps the unchanged path.
    void bind_mrope_(InferenceState& state, int n_tokens, VramOwned<int32_t>& buf, int& cap, bool fixed,
                     cudaStream_t stream);
    // The prompt's own (t, h, w) rows for one prefill chunk.
    // Ragged prefill: concatenate the per-request M-RoPE axis rows of K
    // chunks into one [3, total_rows] device array (engine_qwen3vl.cpp).
    void bind_mrope_prefill_ragged_(InferenceState& state,
                                    const std::vector<std::shared_ptr<Request>>& reqs,
                                    const std::vector<int>& offsets, const std::vector<int>& lens,
                                    int total_rows, cudaStream_t stream);
    void bind_mrope_prefill_(InferenceState& state, const Request& req, int offset, int chunk_len,
                             cudaStream_t stream);
    // One token per request: its position plus that request's continuation
    // delta, replicated across all three axes (generated text is not an image).
    void bind_mrope_decode_(InferenceState& state, const std::vector<std::shared_ptr<Request>>& reqs,
                            cudaStream_t stream);
    // Moves the CLI's single pending image onto the first request that reserves
    // placeholders for it. The server bypasses this and sets
    // `Request::qwen_patches` itself, because it admits images concurrently.
    [[nodiscard]] bool attach_qwen_image_(Request& req);
    // Batch-worker half: patches -> this request's own device buffers.
    // Takes the stream the CALLER will read the result on: encoding on the
    // engine's own stream and reading on the prefill stream is unsynchronised,
    // and the freshly allocated buffer may be RECYCLED memory still holding
    // the previous request's image, so the race surfaces as a wrong answer,
    // not garbage.
    [[nodiscard]] bool encode_qwen_image_for_(Request& req, cudaStream_t stream);
    // Prompt-side half: where the image sits and what it costs in positions.
    // kept[v]: ascending kept token indices of req.qwen_video_evs[v] (EVS; empty = nothing pruned).
    [[nodiscard]] bool build_qwen_layout_(Request& req, const std::vector<Qwen3VLImage>& shapes,
                                          const std::vector<std::vector<int32_t>>& kept);

    // CLI only: images preprocessed on the caller's thread, in the order they
    // were given, waiting for the next request that has placeholders for them.
    std::vector<std::shared_ptr<QwenPatches>> qwen_pending_patches_;
    // Hash over ALL pending images, stamped onto the request that picks them
    // up. Combined rather than per-image because the prefix cache asks one
    // question, "same tokens and same pictures?", and two requests differing
    // only in the order of two images must not share a prefix.
    size_t pending_image_hash_ = 0;
    int32_t qwen_image_pad_id_ = -1, qwen_video_pad_id_ = -1, qwen_vision_end_id_ = -1;
    // Constraint FSM state lives per-request (Request::constraints): a
    // single engine-global manager clobbers FSMs across concurrent
    // prefill/finish and drops enforcement at decode batch>1. The pool
    // recycles idle managers so repeat json_schema requests reuse the
    // classified-token tables instead of re-classifying ~151K vocab tokens.
    std::vector<std::shared_ptr<ConstraintManager>> constraint_pool_;
    std::shared_ptr<ConstraintManager> constraints_checkout_(const std::string& json_schema);
    void constraints_return_(std::shared_ptr<ConstraintManager> cm);
    // Lazily check out + prepare the request's constraint manager (json_mode,
    // json_schema or enforced tool call — #1002). No-op when none apply or
    // the request already holds one.
    void ensure_constraints_(const std::shared_ptr<Request>& req);
    // Embedding requests (#1005): pool the chunk that hidden_ currently holds
    // Read the logits of req.score_token_ids at the LAST position of `logits`
    // into req.score_out (host, fp32). Rerank scoring only; synchronizes.
    void score_capture_(Request& req, const Tensor& logits, cudaStream_t stream);

    // and accumulate into req.embedding_out (host, fp32). Synchronizes the
    // stream (one ~20KB D2H per chunk). Last-token models write only on the last chunk.
    void embed_accumulate_chunk_(Request& req, int chunk_len, cudaStream_t stream, bool last_chunk);
    void embed_prepare_(Request& req) const;  // engine_embed.cpp: append the end token
    void embed_finish_(Request& req) const;   // mean pool: divide by the token count

    // Prompt logprobs (#2207) for the chunk hidden_ holds, rows [offset, offset+chunk_len) of the
    // prompt, into req.prompt_lp (host). Call after every read of the chunk's logits; synchronizes.
    void prompt_logprobs_chunk_(Request& req, int offset, int chunk_len, cudaStream_t stream);
    // Device scratch sized to the largest chunk: rows x (12 + 8 * top_n) bytes.
    struct PromptLpScratch {
        int rows = 0;
        int top_n = 0;
        VramOwned<int32_t> targets, rank, top_ids;
        VramOwned<float> lp, top_lp;
    } prompt_lp_scratch_;

    // ── Pre-allocated prefill metadata (eliminates per-request cudaMalloc) ──
    VramOwned<char> prefill_pool_;
    size_t prefill_pool_size_ = 0;
    int32_t* d_pf_token_ids_ = nullptr;
    int* d_pf_positions_ = nullptr;
    int* d_pf_block_tables_ = nullptr;
    int* d_pf_block_tables_swa_ = nullptr;  // SWA-group mirror (kv_cache.swa_sizing)
    int* d_pf_context_lens_ = nullptr;
    // The same pool carries every other per-chunk / per-request int array
    // the serving paths upload, one fixed region per path, so none of them
    // allocates while serving (invariant I2). Sized in engine_kv_cache_init.cpp
    // from max_seq_len, max_batch_size and the block-table ceiling.
    void init_serving_metadata_pool_(int max_blocks, int kv_ceiling_effective, int kv_bs);
    int pool_bt_cap_ = 0;                // ints per block-table region
    int rg_rows_cap_ = 0;                // ragged prefill: rows per wave
    int rg_seq_cap_ = 0;                 // ragged prefill: members per wave
    int32_t* d_rg_token_ids_ = nullptr;  // ragged prefill (engine_prefill_ragged.cpp)
    int* d_rg_positions_ = nullptr;
    int* d_rg_block_tables_ = nullptr;  // [rg_seq_cap_ x pool_bt_cap_]
    int* d_rg_context_lens_ = nullptr;
    int* d_rg_seq_offsets_ = nullptr;  // [rg_seq_cap_ + 1]
    int* d_rg_ssm_slots_ = nullptr;
    int* d_agl_block_tables_ = nullptr;  // try_launch_async_graph_loop
    int* d_agl_block_tables_swa_ = nullptr;
    int* d_cp_block_tables_ = nullptr;  // constrained pipeline (cpipe_)
    int32_t* d_cp_token_ = nullptr;     // SAMPLE_SCRATCH_BYTES
    int* d_cp_pos_ = nullptr;
    int* d_cp_ctx_ = nullptr;
    PinnedBuffer h_pf_positions_;  // pinned host staging (T5b)
    PinnedBuffer h_pf_token_ids_;  // pinned host staging (T5b)
    // Guards reuse of the pinned staging above: records after the H2D copies
    // are enqueued; the next chunk host-waits on it before REWRITING the
    // pinned source. Without this the host runs many fully-async chunks
    // ahead (no implicit syncs on the FA2 path) and overwrites the staging
    // while earlier copies are still queued -> chunk c uploads chunk c+N's
    // tokens/positions (#548: catastrophic chunked-prefill NLL on Llama).
    CudaEvent pf_staging_evt_;

    // ── Penalty token buffer ─────────────────────────────────────────
    // #1003: round-robin cursor for batched spec verify — id of the request
    // that ran the last verify turn at batch > 1 (cyclic id order).
    int spec_rr_last_id_ = -1;
    // Adaptive yield cadence: the pipeline breaks its chain every this many
    // steps to offer a verify turn. Doubles (up to 64) whenever a turn comes
    // up empty (soft-decline / no candidate) so draft-poor batches pay ~no
    // break overhead; resets to 8 on a successful verify.
    int spec_rr_yield_interval_ = 8;

    VramOwned<int32_t> d_penalty_tokens_;
    // Per-request device-resident penalty histories for the n>1 decode loop
    // (#1755). A slot holds the history on device; one kernel appends each
    // step's sampled tokens from the sample slots. req_id-keyed with lazy
    // evict; a synced-length guard resyncs divergence (host output_tokens is
    // the source of truth).
    VramOwned<int32_t> d_penalty_hist_;
    int penalty_hist_cap_ = 0;    // tokens per slot (= max_seq_len)
    int penalty_hist_slots_ = 0;  // = max_batch_size, <= PenaltyAppendArgs::kMaxRows
    struct PenaltyHistSlot {
        int req_id = -1;
        int synced = -1;  // tokens of req->output_tokens present on device
    };
    std::vector<PenaltyHistSlot> penalty_hist_state_;
    // Find/assign the slot for req_id; evicts a slot whose owner is not in
    // the current batch when full. Returns -1 only if the pool is absent.
    int penalty_hist_slot_(int req_id, const std::vector<std::shared_ptr<Request>>& batch);
    void log_pipeline_gate_once_(const std::vector<std::shared_ptr<Request>>& rows);
    // One-time diagnoses per engine (audit C-12): a swapped-in model logs them again.
    struct LogLatches {
        bool spec_gate = false;           // why n-gram speculation is off (engine_scheduler.cpp)
        bool pipeline_entered = false;    // first eligible batch entered or declined the pipeline
        bool no_prefill_capture = false;  // which condition kept the prefill graph off (engine_prefill.cpp)
    };
    LogLatches log_latch_;
    // Embedding pooling scratch (#1005): [d_model] fp32 chunk partial sums,
    // consumed synchronously per chunk (host accumulation on the request) so
    // interleaved chunks of concurrent embedding requests can share it.
    VramOwned<float> d_embed_pool_scratch_;
    size_t d_penalty_tokens_capacity_ = 0;

    // ── MTP spec-decode ──────────────────────────────────────────
    // Workspace + draft length for MTP-driven speculative decoding. Active
    // when mtp_spec_k_ > 0 AND the loaded model has model->mtp_->loaded.
    // Defined in <compute/mtp_forward.h>; forward-declared to avoid include.
    int mtp_spec_k_ = 0;
    // Plan row "MTP draft workspace" (init_kv_cache), taken before Serving by take_planned_mtp_workspace_.
    size_t mtp_workspace_planned_bytes_ = 0;
    [[nodiscard]] bool mtp_workspace_shape_(MtpWorkspaceShape& s) const;
    [[nodiscard]] size_t mtp_workspace_plan_bytes_() const;
    void take_planned_mtp_workspace_();
    // Device buffers: mtp_workspace_free / encoder_workspace_free in ~Engine.
    std::unique_ptr<MtpDraftWorkspace, MtpDraftWorkspaceDeleter> mtp_ws_storage_;
    std::unique_ptr<EncoderWorkspace, EncoderWorkspaceDeleter> encoder_ws_storage_;  // #836

    // Rolling MTP-draft-accuracy across the active session.
    // mtp_pool_.pending_prediction is the prediction made at the end of the
    // PREVIOUS decode step; compared to the actual next_token at the start
    // of the CURRENT step. -1 = no pending prediction (start of session,
    // batch>1, prediction call failed, etc).
    MtpAccuracy mtp_accuracy_{};
    // K>1 chain measurement: window of pending predictions. Each entry is
    // (prediction, lookahead_at_draft, intended_position). When the engine
    // generates a token at intended_position, the matching entry is verified
    // and chain_accept_[lookahead] is incremented.
    struct MtpChainEntry {
        int prediction = 0;
        int lookahead = 0;
        int intended_position = 0;
    };
    std::vector<MtpChainEntry> mtp_pending_chain_;
    std::vector<MtpAccuracy> mtp_chain_accept_;

    // ── MTP verify consumer (#847), engine_spec_mtp.cpp ──
    // The MTP head is a draft SOURCE for step_spec_verify_: when the
    // suffix/ngram matcher has no draft, the pending MTP chain fills the
    // verify chunk. The single MTP workspace tracks ONE request at a time
    // (batch-1 gate, same as the verify loop itself).
    // Sync invariant: ws->mtp_pos == req->context_len() - 1; pair i is
    // (emb(t_{i+1}), h_i), so after P pairs the head is ready to draft the
    // token after t_P. mtp_active_.history holds tokens t_0..t_P (size ==
    // mtp_pos + 1), letting a follow-up request resume the cache over a
    // shared prefix via longest-common-prefix match.
    // ── Per-request bindings (batched verify, spec_batch_verify_state.h) ──
    // The fields above describe the ACTIVE binding (mtp_active_.req and its
    // workspace KV slot); other live requests keep theirs parked in
    // mtp_pool_; mtp_activate_ swaps one in (selecting its KV slot).
    MtpBind mtp_active_;  // the active binding (req >= 0)
    MtpBindPool mtp_pool_;
    void mtp_activate_(int req_id);   // park the active one, load req_id's (must be bound)
    int mtp_acquire_slot_(const Request& req, int offset);  // mtp_pick_slot over the free slots, -1 = none
    // First prefill chunk takes a head slot; false = the request drafts nothing.
    [[nodiscard]] bool mtp_bind_prompt_(const Request& req, int offset);
    void mtp_release_(int req_id);    // request end: binding dropped, slot freed, history kept
    // After a batched verify: one ragged head pass over every bound
    // request's emitted (token, hidden-row) pairs, then one LM-head pass over
    // the last pair of each -> the next draft per request. rows[g] = the
    // request's first hidden row in the chunk, emitted[g] its emitted count.
    void mtp_batched_feed_(const std::vector<std::shared_ptr<Request>>& reqs, const std::vector<int>& rows,
                           const std::vector<int>& emitted, cudaStream_t stream);
    // The NVFP4 draft LM head (speculative.mtp_nvfp4_head) the lone and batched chains read, or nullptr.
    [[nodiscard]] const NvFP4QuantResult* mtp_draft_lm_head_nvfp4_(NvFP4QuantResult& view) const;
    // The batched head pass over tables already on the device: feed, draft LM head and, per verify depth past
    // 1 and the KV has room, one more feed + LM head for the next draft per request (a graph replay with
    // the MTP head graph), then the drafts' D2H + sync into *drafts. Returns the draft count (m per
    // level); -1 = feed, -2 = LM head, -3 = D2H failed.
    // draws: n_draws draft_row_draws() rows of the bound requests (coupled MTP drafts), 0 =
    // argmax.
    [[nodiscard]] int mtp_head_pass_(const MtpPassTables& tab, const void* hidden,
                                     const NvFP4QuantResult* head, cudaStream_t stream,
                                     const int32_t** drafts, const VerifySampling* draws = nullptr,
                                     int n_draws = 0);
    std::unique_ptr<MtpHeadGraphs, MtpHeadGraphsDeleter> mtp_head_graphs_;
    void mtp_batched_set_draft_(const Request& req, int emitted, std::span<const int32_t> drafts);
    // True when the request's context advanced without MTP pairs (async-loop
    // burst, chunked-prefill gap): drafting stays off for the request.
    // Economics guard: an MTP-filled verify step costs ~2x a loop step plus K
    // chain forwards plus the hybrid partial-accept replay, so the classic
    // acceptance_poor gate (<15%) never fires at MTP's 44-90% accept even
    // when the step economics lose outright. Tracks emitted-per-MTP-verify
    // and dooms MTP drafting for the request when the average can't beat the
    // break-even (1 + f*k, priced on the k that actually RAN, not the
    // configured ceiling).
    // Adaptive chain depth (AIMD): a fully accepted chain steps toward the
    // configured mtp_spec_k_, any rejection steps toward 1. Draft-poor
    // prompts converge to k=1, draft-rich prompts keep the deep chain.
    // 0 = not bound yet (falls back to mtp_spec_k_).
    int mtp_chain_k_() const noexcept;  // live adaptive depth, floor 1
    // The depth THIS request resolved to: its own `speculative.mtp_k`, or the
    // server default, bounded by what the process armed. 0 = no MTP drafting
    // for this request. This is the AIMD ceiling; a caller that asked for
    // mtp_k=1 on a k=2 server must not ride the ladder back up to 2.
    int mtp_request_k_(const Request& req) const;
    // Per-request form of the adaptive depth: the live chain, clamped to the
    // request's ceiling. 0 when the request declined the head.
    int mtp_chain_k_(const Request& req) const;
    // Consume the pending MTP chain as the verify draft for req (empty when
    // MTP is off / unbound / stale / KV-cap reached).
    std::vector<int32_t> mtp_take_draft_(const Request& req);
    // After a verify step: feed the emitted tokens' (token, hidden-row)
    // pairs, then chain-draft the next mtp_spec_k_ tokens for the next
    // verify step. Must run BEFORE the hybrid partial-accept re-forward
    // (it reads this chunk's hidden rows).
    // row0: hidden-buffer row offset of the rows that produced the emitted
    // tokens: 0 for the linear chunk, the winning candidate's first row for
    // a multi-candidate chunk.
    void mtp_post_verify_update_(const Request& req, int emitted, int row0 = 0);
    // Shared helper: run pair catch-up + chain draft from host token list.
    [[nodiscard]] bool mtp_feed_pairs_(const int32_t* tokens, const void* d_hidden_rows,
                         int n_pairs, bool chain_after);
    void mtp_unbind_(const char* why);

    // ── n-gram (prompt-lookup) speculative decoding ─────────────────
    // Drafts come from suffix matches against the request's own context
    // (runtime_config_.speculative); the verify step replays them as a
    // teacher-forced continuation chunk and accepts the longest greedy-
    // matching prefix. Implemented in engine_spec_ngram.cpp. Returns true
    // when it handled this decode step; false falls through to normal decode.
    // min_draft > 0 (#1003 batch-RR): soft-decline when the draft is
    // shallower, since at batch > 1 the whole batch pays for the verify.
    [[nodiscard]] bool step_spec_verify_(std::shared_ptr<Request>& req, cudaStream_t stream, int min_draft = 0);
    // A verify that ran its chunk forward and emits nothing: restore the committed hybrid state,
    // roll the KV back to p0, count a miss if asked. Always false (the eager step runs).
    [[nodiscard]] bool spec_verify_abandon_(int req_id, bool hybrid, int rec_slot, int p0, bool count_miss,
                                            cudaStream_t stream);
    // ── Graph-captured verify chunk (#847), engine_spec_capture.cpp ──
    // One cached cudaGraphExec_t per padded chunk length (bucket); replayed
    // every verify step after per-step device-buffer refresh. The chunk
    // forward reads all growing lengths from device (InferenceState
    // ctx_capacity mode), so a graph stays valid across context growth.
    struct SpecVerifyGraph {
        CudaGraphExec exec;  // RAII: destroyed on map erase/clear
        int eager_uses = 0;  // first use per slot runs eager (algo warmup)
    };
    // Keyed by (padded chunk length, ctx tier, recurrent slot, group rows).
    // The tier (context rounded up to a power of two) sizes the gather
    // grids: a graph baked for the full 32k capacity spends ~3x the gather
    // time at short contexts, so graphs re-capture when the context outgrows
    // their tier (rare, amortized over thousands of verify steps). Hybrids
    // bake the recurrent-slab pointers (SSMState::seq_base(slot)) into the
    // graph, so each slot keys its own graphs (-1 for dense models), bounded
    // by SSMState::max_sequences (verify is batch-1-gated). Group rows is
    // the grouped recurrent geometry (rows per candidate group on a hybrid,
    // 0 = linear): the scan bakes gridDim.y = W and the per-group row count.
    std::map<std::tuple<int, int, int, int>, SpecVerifyGraph> spec_graphs_;
    int spec_capture_ctx_tier_(int ctx_padded, bool paged_attn = false) const;
    int* d_spec_past_len_ = nullptr;   // device int: p0 (cached-prefix length)
    int* d_spec_chunk_len_ = nullptr;  // device int: real (unpadded) chunk length
    int spec_capture_ctx_cap_ = -1;    // resolved capacity; -1 = unresolved, 0 = disabled
    uint64_t spec_capture_ws_gen_ = 0;
    int spec_capture_failures_ = 0;
    bool spec_capture_doomed_ = false;
    // True when this verify step may use the captured path: config on, not
    // doomed, no legacy-GGUF GDN state, no MoE offload, executor-supported
    // attention config, padded context within the resolved capacity.
    // Resolves the capacity + allocates the executor scratch on first
    // eligible use. Hybrids with SSMState qualify: the recurrent chunk
    // kernels read the real chunk length from device (d_chunk_len) so pad
    // rows never advance the committed state.
    [[nodiscard]] bool spec_capture_ready_(int ctx_padded, int rows, bool paged_attn = false);
    // Round the real chunk length up to its capture bucket.
    int spec_capture_bucket_(int chunk_len) const;
    int spec_capture_bucket_max_() const;
    // Pre-size the speculative verify path's lazy scratch at init (A7 step 5.4).
    void prewarm_spec_scratch_();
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
    // Auto max_seq_len down to what the KV pool reaches once init is done (engine_kv_replan.cpp).
    void clamp_auto_max_seq_len_to_reachable_kv_();
    // Launch the cached graph for state.n_tokens (or warm up / capture one).
    // Returns true when the forward ran (replay or captured+launched); false
    // means the caller runs the eager forward itself (warmup, capture or
    // launch failure). Sets spec_capture_doomed_ after repeated failures: the
    // caller must then clear the state's capture fields before its eager
    // forward (a doom inside the forward means the capture path itself threw).
    [[nodiscard]] bool spec_captured_forward_(InferenceState& state, Tensor& logits_out, cudaStream_t stream);
    void free_spec_graphs_();
    // Effective n-gram speculation state for a request: honors the per-request
    // tri-state override (Request::spec_override), else the global default.
    [[nodiscard]] bool spec_ngram_enabled_(const Request& req) const {
        // A model that can never speculate must not look "enabled": the
        // decode loop chops itself into miss_burst bursts whenever this says
        // yes, and a model whose gates always fail made greedy output depend
        // on request history via those burst boundaries (#1299). This is
        // what makes spec_verify_gates_ok_'s "GGUF-MoE stays on the async
        // loop" comment true.
        return spec_ngram_source(spec_drafter_state_(req));
    }
    // Does ANY drafter exist for this request? The verify step is shared
    // (n-gram/suffix matcher, MTP head, token recycling all feed the same
    // chunk), so ENTERING the step must ask this, not "is the n-gram source
    // on" - conflating them silently disabled MTP when ngram=false.
    [[nodiscard]] bool spec_any_drafter_enabled_(const Request& req) const {
        return spec_any_drafter(spec_drafter_state_(req));
    }
    // The configuration half, split out so the rule itself lives in
    // spec_gates.h as a pure function and CI can test its truth table without
    // a GPU. The engine supplies the state; it does not own the rule. Out of line
    // (engine_spec_mtp.cpp) so this header needs no complete Request.
    SpecDrafterState spec_drafter_state_(const Request& req) const;
    // The inputs mtp_resolve_request needs, read off this engine. Out of line
    // (engine_spec_mtp.cpp): this header is at its hard-review ceiling.
    MtpRequestState mtp_request_state_(const Request& req) const;
    // The model-level half of spec_verify_gates_ok_: facts that cannot change
    // between requests or between steps, computed once and cached.
    // spec_ngram_enabled_ sits on the per-step decode path; recomputing this
    // there (it reaches into supports_chunked_prefill_) would put avoidable
    // work on the hot path of every model.
    [[nodiscard]] bool spec_ngram_model_capable_() const { return spec_ngram_model_capable_flag_; }
    // Computed ONCE at the end of Engine::init, never lazily: a lazy cache
    // filled on the first call would lock in the answer before `ssm_state_`
    // and the model profile are final.
    [[nodiscard]] bool spec_ngram_model_capable_uncached_() const;
    bool spec_ngram_model_capable_flag_ = false;
    EngineCapabilities caps_;  // set beside the flag above; all false before init
    // Which gate refuses, or nullptr when none does. See the definition in
    // engine_spec_ngram.cpp for why the reason is a string and not a bool.
    const char* spec_verify_gate_refusal_(const Request& req, bool ignore_think = false) const;
    [[nodiscard]] bool spec_verify_gates_ok_(const Request& req, bool ignore_think = false) const;
    // Sampled verify (speculative.sampled), engine_spec_sampled.cpp. Refusal: nullptr = verify may run.
    const char* spec_sampling_refusal_(const Request& req) const;
    // A constrained request the verify cannot serve: a sampled one.
    [[nodiscard]] bool spec_constrained_refused_(const Request& req) const;
    // Does req's constraint mask, in its current FSM state, allow `tok`? apply_mask over a zero row,
    // one float back; false on any error (the caller then stops accepting).
    [[nodiscard]] bool spec_constraint_allows_(const Request& req, int32_t tok, cudaStream_t stream);
    // Multi-candidate chunks: refused under penalties (not replicated) and sampling (draws per candidate).
    [[nodiscard]] bool spec_mc_refused_(const Request& req) const;
    // Arms executor_->set_verify_sampling for the chunk starting at this step; false (armed off) when greedy.
    [[nodiscard]] bool spec_arm_verify_sampling_(const Request& req);
    // MTP binds at prefill only a request that can verify (spec_gates.h mtp_binds_request).
    [[nodiscard]] bool mtp_feed_wanted_(const Request& req) const;
    // The MTP head is bound to this request: its per-step feed needs every token on the host (no async loop).
    [[nodiscard]] bool mtp_holds_eager_(const Request& req) const;
    [[nodiscard]] bool mtp_takes_prompt_(const Request& req) const;  // binds the head: serial prefill
    void mtp_unbind_if_behind_(int req_id, int cur_pos);  // concurrent server: batched steps unbind
    // the MTP carry: after a batched decode forward, copy each bound row's hidden row into its slot's
    // carry (input position context_len - 1 + pos_bias; 1 = a chained pipeline step); a full carry feeds
    // first.
    void mtp_carry_rows_(const std::vector<std::shared_ptr<Request>>& rows, int pos_bias,
                         cudaStream_t stream);
    // Feed the carried rows whose next token is known; draft_k > 0: when that is all of them, draft too.
    void mtp_carry_flush_(const Request& req, int draft_k = 0);
    [[nodiscard]] bool spec_burst_launch_ok_(const Request& req) const;
    int spec_effective_miss_burst_(const Request& req) const;
    void spec_maybe_rearm_(Request& req) const;
    [[nodiscard]] bool ensure_spec_buffers_(int chunk_cap, int max_blocks);
    void free_spec_buffers_();
    void log_spec_stats_() const;
    // One verify step's tally, aggregate plus per draft source.
    void spec_stats_record_(bool from_mtp, long long drafted, long long accepted, long long emitted,
                            double wall_ms, bool sampled = false) noexcept;
    // Per-request suffix index (speculative.suffix): lazily built over
    // input ++ prediction, extended with output tokens as they land.
    // Erased when the request finishes.
    SuffixDraftIndex& spec_suffix_index_(const Request& req);
    std::unordered_map<int, SuffixDraftIndex> spec_suffix_idx_;
    // Token-Recycling adjacency table (speculative.token_recycling):
    // engine-scoped, cross-request, lazily sized to the model vocab.
    // Fed in step_spec_verify_ (prompt bigrams once, then new output
    // tokens incrementally); drafts a linear successor chain when the
    // suffix/n-gram/MTP sources come up empty.
    TokenRecycleTable& spec_recycle_table_();
    void spec_recycle_feed_(Request& req);
    std::unique_ptr<TokenRecycleTable> spec_recycle_;
    // (speculative.recycle_loop removed: measured a loss on every prompt
    // class tried, see CHANGELOG. The eager token-recycling drafter above stays.)
    // Device/pinned staging for the verify chunk (lazy-init, K+1 capacity).
    // #1055: tokens/positions/row-ctx-lens + the 3 length scalars live in ONE
    // device block (d_spec_stage_) with a pinned host twin, one H2D per
    // step; the named pointers below are stable sub-pointers into it. Same
    // layout trick for [argmax | topm], one D2H per step.
    VramOwned<int32_t> d_spec_stage_;
    PinnedBuffer h_spec_stage_;  // pinned twin of d_spec_stage_ (T5b)
    int32_t* d_spec_tokens_ = nullptr;
    int* d_spec_positions_ = nullptr;
    VramOwned<int> d_spec_block_table_;
    VramOwned<int> d_spec_block_table_swa_;  // SWA-group mirror (kv_cache.swa_sizing)
    int* d_spec_context_len_ = nullptr;
    VramOwned<int32_t> d_spec_argmax_;  // head of the [argmax | topm] block
    // diagnostics.spec_trace only: the chunk's full logits, so the trace can
    // report the top-2 gap per row rather than just which token won.
    VramOwned<float> d_spec_logits_;
    std::vector<float> h_spec_logits_;
    PinnedBuffer h_spec_argmax_;  // pinned, [argmax | topm] twin (T5b)
    // Token-Recycling top-M harvest (speculative.token_recycling): per-row
    // top-M logit ids from the verify chunk, chunk_cap * kRowwiseTopMMax.
    int32_t* d_spec_topm_ = nullptr;  // = d_spec_argmax_ + chunk_cap
    int32_t* h_spec_topm_ = nullptr;  // = h_spec_argmax_ + chunk_cap
    // #964 decode-attention verify route (dense, eager): per-row context lens
    // [chunk_cap] and row-replicated block tables [chunk_cap * table_cap] so
    // the chunk's attention runs the batched-decode split-K kernels: row i
    // becomes a same-KV "sequence" with ctx p0+1+i (causality via lengths).
    int* d_spec_row_ctx_lens_ = nullptr;  // sub-pointer into d_spec_stage_
    VramOwned<int> d_spec_row_block_tables_;
    PinnedBuffer h_spec_row_tables_pinned_;  // pinned staging, chunk_cap * table_cap (T5b)
    int spec_chunk_cap_ = 0;
    int spec_block_table_cap_ = 0;
    // Hybrid (SSM/GDN) verify: device scratch holding the committed
    // recurrent-state slab across the speculative chunk forward (the chunk
    // advances state through rejected draft positions; on partial acceptance
    // the slab is restored and the accepted prefix re-forwarded).
    VramOwned<char> spec_state_scratch_;
    VramOwned<char> spec_state_snap_;   // mid-chunk recurrent snapshot (row 0, then row 1 where written)
    int64_t spec_state_snap2_off_ = 0;  // bytes to the row-1 snapshot, 0 = one row only
    [[nodiscard]] int spec_snap_rows_() const;  // 2 = GDN conv + fused scan write both rows
    // diagnostics.spec_capture_fidelity tallies (see the flag in dispatch_policy.h).
    long long spec_fidelity_checked_ = 0;
    long long spec_fidelity_differing_ = 0;
    double spec_fidelity_max_delta_ = 0.0;
    int* d_spec_snap_n_ = nullptr;     // device row count the snapshot is taken at
    size_t spec_state_scratch_bytes_ = 0;
    [[nodiscard]] bool ensure_spec_state_scratch_();
    // True when a speculative mode can reach the hybrid verify (KV plan charge + init prewarm).
    [[nodiscard]] bool spec_state_scratch_wanted_() const;
    [[nodiscard]] size_t spec_state_scratch_plan_bytes_(size_t ssm_footprint_bytes, int reserved_slots) const;
    void prewarm_spec_state_scratch_();
    int recurrent_slot_for_(int req_id) const;
    // ── Batched speculative verify (speculative.batch_verify) ──
    // docs/archive/plans/2026-09-11-batched-mtp-verify.md, engine_spec_batch_verify.cpp,
    // state types in spec_batch_verify_state.h.
    BatchVerifyState bv_;
    [[nodiscard]] bool ensure_batch_verify_bufs_(
        cudaStream_t stream);  // init-time; sized from max_batch_size
    void free_batch_verify_bufs_();
    int acquire_spare_slot_(int req_id);
    void bound_verify_adopt_slot_(int req_id, int role, int live, int slot);
    // Up to depth draft tokens for the request's next positions, written to out; returns the count.
    int batch_verify_draft_(Request& req, int depth, int32_t* out, bool& from_mtp);
    const char* batch_verify_refusal_(const std::vector<std::shared_ptr<Request>>& batch) const;
    [[nodiscard]] bool pipeline_yields_(const std::vector<std::shared_ptr<Request>>& rows);  // ends a chain
    // Returns true when it handled the step (tokens emitted for every row).
    [[nodiscard]] bool step_spec_verify_batched_(std::vector<std::shared_ptr<Request>>& batch, cudaStream_t stream);
    // Session telemetry (logged when a request finishes).
    SpecStats spec_stats_{};
    EngineMetricsCell metrics_cell_;  // publish_metrics_snapshot() writes, metrics_snapshot() reads

    // ── SWA-aware KV sizing (kv_cache.swa_sizing) ────────────────────
    // Resolved once in init_kv_cache (gate + geometry). When active, every
    // forward's SWA layers go through the parallel SWA-group block tables;
    // the engine calls kv_manager_->swa_prepare/swa_trim around each
    // forwarded token range (prefill chunks, decode steps, on-device
    // bursts, spec verify chunks).
    bool swa_sizing_active_ = false;
    int swa_window_max_ = 0;        // largest per-layer sliding window (tokens)
    int swa_slack_tokens_ = 0;      // rollback/boundary cushion (tokens)
    // Per-sequence on-device burst span the SWA group is sized for: the graph
    // decode loop clamps its step budget to this (no host trim mid-burst).
    // The prefill chunk is charged once per pool (trimmed on enqueue).
    int swa_burst_cap_tokens_ = 0;

    // ── Banned tokens (special/control tokens that must not be generated) ──
    std::vector<int32_t> banned_token_ids_;

    // ── Stream helpers ───────────────────────────────────────────────
    cudaStream_t prefill_stream() const;
    cudaStream_t decode_stream() const;
    size_t effective_free_vram() const;

    // ── Init sub-phases ────────────────────────────────────────────
    [[nodiscard]] bool init_weights();
    [[nodiscard]] bool init_kv_cache();
    // Plan rejected: lower max_batch_size to the largest batch the plan fits
    // when the batch-shaped SSM/GDN state is the overrun (MEMORY.md D14).
    void clamp_max_batch_to_plan_(ShadowPlanProbe& probe, PlanResult& plan, int& ssm_reserved_slots,
                                  VRAMBudget& vram_budget);
    [[nodiscard]] bool init_features();
    // init(family), else an unrecognised checkpoint template (GLM-4.7) renders as its own Jinja.
    [[nodiscard]] bool init_chat_template_(ChatTemplateFamily family, const Tokenizer& tok);
    void warmup();
    // Decode graph pool sizes the warmup ladder captures: 0 = none, 1 = only size 1 (F16 experts).
    [[nodiscard]] int graph_prewarm_sizes_();
    // Config-resolution helpers for the front half of init() — each one
    // mutates rt_ / RuntimeConfig in place, then init() executes
    // init_weights / init_kv_cache / init_features. Order matters: see the
    // call sequence in init() for which flag each one resolves.
    void init_inkling_limits_();
    void inkling_fit_slots_();  // after the executor allocated its workspaces
    // Vision tower of an Inkling2 checkpoint (before the sequence slots take their VRAM), the CPU
    // half of an image request, and the encode of a request's pictures at its first prefill chunk
    // (pictures that end before the resumed position stay unencoded; false = the request fails).
    void inkling_load_vision_();
    [[nodiscard]] bool inkling_preprocess_image_(std::span<const uint8_t> data, QwenPatches& out) const;
    [[nodiscard]] bool inkling_encode_images_(Request& req, int resume, cudaStream_t stream);
    std::unique_ptr<InklingVision> inkling_vision_;
    bool inkling_lookahead_ = true;
    // Rows a decode step writes past its position (Inkling2-Loop lookahead: kInklingKvAhead), 0 elsewhere:
    // decode_prepare_kv_ holds the blocks for them.
    int kv_ahead_tokens_ = 0;
    // Prefill offset of a request chunk: on Inkling2-Loop the first chunk rewinds its slot to at most the
    // offset the prefix cache gave (-1 = no free slot or its pictures failed to encode), else offset.
    int inkling_resume_(Request& req, int offset, cudaStream_t stream);
    // Scheduler prefix-reuse cap on Inkling2-Loop: binds req's slot, returns the blocks it may reuse; a
    // snapshot of the store that reaches further than the slot goes to req.recurrent_restore (B-111 S4).
    int inkling_prefix_reuse_limit_(Request& req);
    // Finish: the slot's state at its last checkpoint of tokens into recurrent_snapshots_, any slot resumes
    // from it. The store itself: recurrent_snapshot_mb / _host_mb of inkling_snap_layout entries.
    void inkling_save_snapshot_(const Request& req, std::span<const int32_t> tokens, cudaStream_t stream);
    void inkling_init_snapshots_();
    std::unordered_map<size_t, int> inkling_snap_origin_;  // snapshot key -> the slot that saved it (log)
    // Unbinds slots whose request the engine no longer holds (a teardown that was skipped).
    void inkling_unbind_stale_();
    // init_kv_cache on Inkling2-Loop: pool layers (-1 = another arch), the block cap (INT_MAX = none), the
    // blocks committed at start, and binding the built pool to the slots (throws when it does not fit).
    [[nodiscard]] int inkling_kv_layers_() const;
    [[nodiscard]] int inkling_pool_cap_(int kv_bs) const;
    [[nodiscard]] int inkling_initial_blocks_(int max_blocks, int ceiling, int kv_bs) const;
    void inkling_attach_pool_();
    // Auto context (no runtime.max_seq_len, no --max-batch): an upper bound before the upload sizes the
    // workspaces, the KV plan's pool then cuts it to what every slot fills.
    [[nodiscard]] int inkling_ctx_bound_(int slots, int model_ctx) const;
    void inkling_fit_context_(int plan_blocks, size_t block_bytes, int kv_bs);
    bool inkling_ctx_auto_ = false;
    void init_apply_rope_override_();
    // One-shot "which kernels did this model actually resolve to" summary,
    // read back from compute/dispatch_record.h after the first step that has
    // seen both a prefill and a decode (#1205); after it, one more dense GEMM line per step that
    // recorded a new exit (decode routes, captured graphs).
    void log_resolved_dispatch_once_();

    void init_resolve_kv_dtype_policy_();
    void init_resolve_prefill_graph_();
    void init_resolve_ssm_dtype_();
    void init_resolve_fp8_prefill_();
    void init_resolve_quant_flags_();
    void init_resolve_kv_block_size_();
    void init_resolve_sparse_attention_();
    void init_compute_max_seq_len_();

    // Stable identity hash of the loaded model (config scalars + a sample of
    // real weight bytes) used to gate the persisted prefix cache so KV from a
    // different model/tokenizer/quant is never restored. See kv_cache_manager.
    uint64_t model_fingerprint_() const;
    // step_prefill_one sub-phase: allocate KV blocks for `req`. Handles
    // prefix-cache reuse + eviction fallback. Returns false on
    // unrecoverable allocation failure (caller cancels request). On
    // successful prefix-cache reuse, advances `offset` / `chunk_len` /
    // `is_last_chunk` / `ctx_len` to skip the cached prefix.
    [[nodiscard]] bool prefill_allocate_kv_blocks_(std::shared_ptr<Request>& req, int kv_bs,
                                                   int total_input, int effective_chunk,
                                                   int& offset, int& chunk_len, bool& is_last_chunk,
                                                   int& ctx_len, cudaStream_t pf_stream);
    // step_prefill_one sub-phase: upload token_ids / positions / block_tables /
    // context_lens to device. Uses the prefill_pool_ buffers when chunk_len <=
    // max_seq_len, otherwise falls back to cudaMallocAsync. Returns false on
    // alloc / memcpy failure (caller sets req->status = CANCELLED, frees its
    // KV blocks). Outputs: device buffer pointers + `pf_pool_used` flag for
    // the matching free path.
    [[nodiscard]] bool prefill_upload_metadata_(std::shared_ptr<Request>& req,
                                                const std::vector<int>& block_table,
                                                const std::vector<int>& swa_block_table,
                                                int chunk_len, int offset, int ctx_len,
                                                cudaStream_t pf_stream,
                                                int32_t*& d_token_ids, int*& d_positions,
                                                int*& d_block_tables, int*& d_block_tables_swa,
                                                int*& d_context_lens, bool& pf_pool_used);
    // step_decode_forward sub-phase: populate `state` from the uploaded
    // GPU batch + per-seq residual metadata + sampling params + recurrent
    // state + JSON/schema constrainers. Returns `needs_logprobs` so the
    // caller knows whether to capture decode_logits_out for the logprobs
    // pass downstream.
    void decode_build_inference_state_(GPUBatch& gpu_batch,
                                       std::vector<std::shared_ptr<imp::Request>>& valid_decode,
                                       int max_ctx, cudaStream_t dec_stream,
                                       InferenceState& state, bool& needs_logprobs,
                                       bool& needs_constrained);

    // Build banned_token_ids_: special/control tokens that must never appear
    // in generated output (e.g. <|im_start|>, <|endoftext|>). Scans tokenizer
    // for control-tagged tokens (authoritative GGUF token_types) or falls back
    // to heuristic patterns. Excludes stop/EOS/think/channel tokens.
    void build_banned_token_list();

    // ── Inference helpers ────────────────────────────────────────────
    bool is_stop_token(int32_t token) const;

    // Whether the model arch + KV dtype combination supports chunked prefill.
    // Returns true for full-attention models (Qwen3, Llama, Mistral) and
    // hybrid GDN+MoE / Mamba2+MoE models (Qwen3.5/3.6, Nemotron-H) with FP16,
    // FP8, or NVFP4 KV cache. Returns false for SWA archs (Gemma-3/4, Llama-4)
    // and sub-byte KV dtypes lacking gather kernels (INT4, TurboQuant).
    bool supports_chunked_prefill_() const;

    // config_.prefill_chunk_size by arch + KV dtype: -1 -> 2048 if chunked prefill is supported, else 0;
    // 0 -> 0 (single chunk); > 0 -> that value if supported, else 0 with WARN.
    int resolve_prefill_chunk_size_() const;

    // Track <think>/<\/think> state and check if generation should stop.
    // Suppresses stop tokens while inside a think block (like llama.cpp).
    void track_think_state(Request& req, int32_t token) const;
    bool should_stop(Request& req, int32_t token) const;
    // A forced think end is due this step: budget exhausted or the client ended the block (#2420).
    [[nodiscard]] bool think_end_due_(const Request& req) const;
    // Reasoning tokens left before the budget forces the closer (think_logic::think_tokens_left).
    [[nodiscard]] int think_tokens_left_(const Request& req) const;
    // think_end_due_ or a forced Harmony opener mid-way: only the eager step may run (#2420).
    [[nodiscard]] bool think_closer_pending_(const Request& req) const;

    // Think token IDs (cached from chat template init, -1 if not a think model);
    // think_newline_id_ = the "\n" a forced think end emits before </think>.
    int32_t think_start_id_ = -1, think_end_id_ = -1, think_newline_id_ = -1;
    // gpt-oss Harmony reasoning: the analysis channel carries chain-of-thought
    // and closes with <|end|> (mapped to think_end_id_ above); there is no
    // <think> opener. Set so the answer-headroom budget can force the analysis
    // -> final channel switch instead of letting reasoning eat all of
    // max_tokens and return an empty final channel (finish=length).
    bool harmony_reasoning_ = false;
    // Forced final-channel opener for the Harmony answer-headroom budget:
    // <|end|><|start|>assistant<|channel|>final<|message|> as token ids. Empty
    // unless harmony_reasoning_. Forcing just <|end|> is not enough: gpt-oss
    // re-opens the analysis channel; forcing the whole opener commits it to the
    // answer channel so the final content is non-empty under a tight budget.
    std::vector<int32_t> harmony_force_seq_;

    // Per-token "decodes to whitespace-only (or empty)" mask, built once for
    // think models. Used by the post-</think> grace so a whitespace/newline
    // token right after the close does not count as real answer content and
    // prematurely release the grace. Host vector + device mirror for the GPU
    // conditional-graph loop; size == vocab.
    std::vector<uint8_t> token_is_whitespace_;
    VramOwned<uint8_t> d_token_is_whitespace_;
    [[nodiscard]] bool token_is_whitespace(int32_t token) const {
        return token >= 0 && token < static_cast<int32_t>(token_is_whitespace_.size()) &&
               token_is_whitespace_[token];
    }
    void upload_penalties(const Request& req, InferenceState& state, cudaStream_t stream);
    void fill_sampling_params(Request& req, InferenceState& state) const;
    // False only on a reset whose transcript-snapshot tail block is gone (caller cancels).
    [[nodiscard]] bool fill_recurrent_state(const Request& req, InferenceState& state, bool reset, cudaStream_t stream);
    int acquire_recurrent_slot_(int req_id);   // distinct free slot for a new sequence
    // Every table keyed by request id (runtime/request_tables.h, 7 rows), built on first use.
    // Finish and cancel release through release_request_tables_ only.
    RequestTableList request_tables_;
    void release_request_tables_(Request& req, bool finished);
    // The live request the engine holds under id (scheduler, guidance hold, lanes), else nullptr.
    // The live request the engine holds under id (scheduler, guidance lists, lanes), else nullptr.
    [[nodiscard]] std::shared_ptr<Request> held_request_(int id) const;
    // Ends the async graph loop: waits out an in-flight burst, frees the runner and its tables.
    void async_graph_abandon_();
    // Scheduler admission gate: the slot the next acquire will hand out is
    // committed (lazy SSM slab), or there is no slab to commit. False leaves
    // the request pending for the next round.
    [[nodiscard]] bool recurrent_slot_admissible_();
    // After warmup: the graph prewarm captured a decode graph per batch size
    // and touched every recurrent slot doing so. Hand the free ones back so
    // the lazy slab starts serving at zero committed slots.
    void trim_recurrent_slots_after_warmup_();
    // Teardown for a request the engine itself ends mid-step (KV exhaustion, failed prefill): no
    // lane references it there. Releases through release_request_tables_, like finish_request.
    void cancel_sequence_(const std::shared_ptr<Request>& req);
    // Recurrent-state snapshots (hybrid prefix caching, engine_sampling_stop.cpp):
    // admission hook (longest restorable prefix, in blocks) + save/position helpers.
    int hybrid_prefix_reuse_limit_(Request& req);
    void maybe_save_recurrent_snapshot_(const Request& req, int snap_end, cudaStream_t stream);
    // Transcript snapshot at request finish (hybrids, always on): the state after
    // every forwarded token, keyed by transcript_snapshot_key(); the partial tail block stays
    // cached with it and fill_recurrent_state clones it on the restore.
    [[nodiscard]] bool transcript_snapshot_active_() const;
    void maybe_save_transcript_snapshot_(const Request& req, std::span<const int32_t> tokens, cudaStream_t stream);
    // SWA window snapshots (kv_cache.swa_snapshot_mb, engine_sampling_stop.cpp):
    // same admission/save pattern as the hybrid pair, but the state is the
    // packed windowed-layer KV instead of the recurrent slab.
    int swa_prefix_reuse_limit_(Request& req);
    int snapshot_end_(const Request& req, int offset = 0) const;  // next hybrid/SWA save position, 0 = none
    void maybe_save_swa_snapshot_span_(int seq_id, std::span<const int32_t> tokens, cudaStream_t stream,
                                       bool hard_sync, int tail_rows = 1);
    void finish_request(std::shared_ptr<Request>& req);

    // ── step() sub-phases ─────────────────────────────────────────────
    // The real step body. step() is a thin wrapper so the resolved-dispatch
    // summary runs on EVERY exit: the body has five early returns, and the
    // graphs-ON decode path leaves through the first of them (#1205 placed the
    // call before the final return, where decode almost never arrives).
    [[nodiscard]] bool step_impl_();

    // The single answer site for "are CUDA graphs off, and why" (F-14). Turns
    // them off if they are still on, records the FIRST reason, and logs it in
    // one format. Idempotent: calling it once graphs are already off keeps the
    // original reason and logs nothing further.
    void demote_graphs_(GraphDemotionReason reason);
    // NVFP4 prequant MoE: logs decode-cache coverage, demotes graphs on an uncovered device layer.
    void check_moe_decode_cache_coverage_();
    // Lifts a mid-run demotion (engine_scheduler.cpp). Init-time reasons stay.
    void promote_graphs_();

    // Returns: 0 = no async graph active, 1 = still running (step returns true),
    //         -1 = graph exhausted/generation done (check scheduler for more work)
    int step_async_graph_resume();

    // Pipelined constrained decode (see ConstrainedPipeline). Launch after the
    // first decode step of an eligible json/schema request; one tick harvests
    // one token. Returns: 0 = inactive/exhausted (fall through to eager),
    // 1 = produced a token and continues, -1 = generation finished.
    [[nodiscard]] bool try_launch_constrained_pipeline(std::shared_ptr<Request> req, cudaStream_t stream);
    int step_constrained_pipeline();
    void teardown_constrained_pipeline(bool synchronize);

    // Schedule prefill/decode batches and reconfigure green contexts.
    // Returns true if there is work to do (batches non-empty).
    [[nodiscard]] bool step_schedule();

    // Process all prefill requests in sched_prefill_batch_.
    void step_prefill(cudaStream_t stream);

    // Process one prefill request (called from step_prefill).
    void step_prefill_one(std::shared_ptr<Request>& req, int effective_chunk, cudaStream_t stream);

    // ── Cross-sequence ragged prefill (runtime.prefill_batch, roadmap 0(d)) ──
    // Model/engine-level gate (lazily probes the layer stack once: Mamba2 and
    // MLA are out of scope, GDN requires the fused batched scan route).
    [[nodiscard]] bool prefill_ragged_enabled_();
    // Per-request gate (Request::ragged_prefill_allowed): vision, embeddings, logprobs and
    // constrained decoding keep the serial path.
    [[nodiscard]] bool prefill_ragged_req_ok_(const Request& req) const;
    // Concatenate the next chunk of each request into one ragged forward
    // (capped at effective_chunk total rows); requests that do not fit stay in
    // sched_prefill_batch_ for the next step. Implementation:
    // engine_prefill_ragged.cpp.
    // `riders` (mixed step): decoding requests whose next
    // token rides the same forward as one-row members, sampled with the
    // decode sampler and distributed by step_decode_process_outputs, so the
    // step needs no separate decode forward.
    void step_prefill_ragged_(std::vector<std::shared_ptr<Request>>& reqs, int effective_chunk,
                              cudaStream_t stream, std::vector<std::shared_ptr<Request>>* riders = nullptr);
    // Last-chunk epilogue of one ragged row: score capture + finish, or sample + stop check.
    void ragged_finish_row_(std::shared_ptr<Request>& req, const Tensor& row, cudaStream_t stream);
    int prefill_ragged_model_ok_ = -1;  // lazy probe: -1 unknown, 0 no, 1 yes

    // ── Mixed prefill+decode step ──
    // While a burst ingests, every prefill step is followed by a decode step
    // for the wave's finishers, plus its host turnaround. Riding the
    // decoders as one-row members of the ragged prefill forward removes it:
    // their GEMM rows are free next to 2048 prefill rows, their attention
    // runs the per-sequence prefill route, sampling and delivery stay the
    // decode path's. Dense models only (no recurrent state to carry), and
    // only decoders the ragged path admits.
    [[nodiscard]] bool mixed_rider_ok_(const Request& r) const;
    // The decoders that ride this step (each with its KV block prepared),
    // empty when the step is not mixed. Fills mixed_served_this_step_.
    void mixed_collect_riders_(std::vector<std::shared_ptr<Request>>& riders);
    bool mixed_served_this_step_ = false;
    std::atomic<uint64_t> mixed_decode_steps_{0};
    std::atomic<int> ragged_prefill_max_seqs_{0};

    // step_decode sub-phase, one decoder: KV block for this step's token,
    // SWA window, StreamingLLM valves. False = cancelled, skip this step.
    [[nodiscard]] bool decode_prepare_kv_(std::shared_ptr<Request>& req, int kv_bs);
    [[nodiscard]] bool decode_kv_exhausted_(std::shared_ptr<Request>& req, int blocks_needed, int blocks_have,
                                            int ctx_len);
    // The >90 % valve (arm StreamingLLM, or lift it) and the middle-block eviction (blocks freed).
    // rescues: on an append that found the pool dry, arm and evict before the cancel; true = freed.
    void kv_valve_check_();
    int streaming_evict_(Request& req, int kv_bs);
    [[nodiscard]] bool kv_valve_rescues_(Request& req, int kv_bs);
    // KV swap (#2486, engine_kv_swap.cpp): out = KV to pinned host + SWAPPED, in = blocks back;
    // false = nothing changed. wire: scheduler hook + admission mode. valve: never while swap answers.
    [[nodiscard]] bool kv_swap_supported_() const;
    void wire_kv_swap_();
    [[nodiscard]] bool kv_valve_armed_(int free_blocks, int reclaimable, int pool_total, int unmet,
                                       int live) const;
    [[nodiscard]] bool kv_swap_out_(Request& req);
    [[nodiscard]] bool kv_swap_in_(Request& req);
    std::atomic<uint64_t> kv_swaps_out_{0};
    // One token per decode row of `logits` (row i = valid_decode[i]) with
    // each request's own sampling state (async batched sampler, device
    // penalty histories, per-row constraints, sync-only rows).
    std::vector<int32_t> sample_decode_rows_(InferenceState& state,
                                             std::vector<std::shared_ptr<Request>>& valid_decode,
                                             const Tensor& logits, cudaStream_t dec_stream);

    // Process all decode requests in sched_decode_batch_.
    void step_decode(cudaStream_t stream);

    // Build batched decode state, run forward pass, sample tokens.
    void step_decode_forward(std::vector<std::shared_ptr<Request>>& valid_decode, cudaStream_t stream);

    // Extract logprobs from decode logits and distribute tokens to requests.
    // allow_loop = false: distribute only, never hand a single decoder to the
    // async graph loop or the constrained pipeline (the mixed step's riders).
    void step_decode_process_outputs(std::vector<std::shared_ptr<Request>>& valid_decode,
                                     const std::vector<int32_t>& tokens, const Tensor& decode_logits_out,
                                     bool needs_logprobs, bool needs_constrained, cudaStream_t stream,
                                     bool allow_loop = true);

    // ── Pipelined batched decode (bd_pipe_) ──────────────────────────
    // Static per-row / per-batch eligibility for the one-step-in-flight
    // pipeline (the clean serving case; see engine_decode_pipeline.cpp).
    [[nodiscard]] bool pipeline_row_eligible_(const Request& r) const;
    [[nodiscard]] bool pipeline_batch_eligible_(const std::vector<std::shared_ptr<Request>>& rows) const;
    // Build the per-row sampling InferenceState for a CHAINED step (seed one
    // step ahead of the host-visible output count; rep/freq/presence
    // penalties read the device-side history including the in-flight token).
    InferenceState pipeline_row_state_(Request& req, int row_idx) const;
    // Lazily allocate the mapped-pinned patch/pos staging + the per-row
    // device history. False = allocation failed (pipeline stays off).
    [[nodiscard]] bool pipeline_staging_ensure_();
    // Append KV blocks needed for the chained step (host ctx + 1) and stage
    // the block-table patches into the mapped-pinned set of `parity`.
    // Returns -1 on allocation failure / stride overflow, else patch count.
    int pipeline_prebook_kv_(int parity);
    // Enqueue the next chained step: advance kernel + graph replay + per-row
    // sampler enqueue (slot parity `parity`) + async gather. False = could
    // not enqueue (nothing was put on the stream beyond the advance guard).
    [[nodiscard]] bool pipeline_enqueue_next_(int parity, cudaStream_t stream);
    // Entry from step_decode_forward: gather step N async, chain N+1 if
    // possible, wait N's event and return its tokens. False = caller must
    // use the legacy synchronous collect path.
    [[nodiscard]] bool pipeline_enter_(std::vector<std::shared_ptr<Request>>& rows, const GPUBatch& gpu_batch,
                         int graph_idx, const InferenceState& state, const Tensor& logits,
                         cudaStream_t stream, std::vector<int32_t>& tokens_out);
    // Steady-state handler called at the top of step_decode while a step is
    // in flight: enqueue N+1 (composition unchanged) or drain, then collect
    // + process the in-flight step. Always completes one decode step.
    void step_decode_pipeline_(cudaStream_t stream);
    // Collect the in-flight step and distribute its tokens (rows no longer
    // DECODING have their token discarded). Marks newly stopped rows
    // FINISHED with deferred KV release.
    void pipeline_collect_process_(cudaStream_t stream);
    // Run deferred releases once no chained step references those rows' KV.
    void pipeline_run_deferred_releases_();
    void finish_request_release_(std::shared_ptr<Request>& req);  // KV/slot half of finish_request

public:
    // Collect + process an in-flight pipelined step and release deferred KV.
    // MUST be called before any external KV free while the engine may have a
    // chained decode step in flight (cancel_request does), and runs
    // implicitly before prefill work and on composition changes.
    void drain_decode_pipeline();
    // Exception-path variant: drop the in-flight step without waiting on the
    // (possibly poisoned) device; still runs deferred KV releases.
    void abandon_decode_pipeline();

private:
    // ── CUDA graph helpers ───────────────────────────────────────────
    // Pre-allocate KV blocks and check preconditions for graph loop.
    // Returns remaining tokens (>0 = ok, <=0 = cannot use graph).
    // step_limit > 0 books KV for that burst only; 0 books the whole
    // remaining generation.
    int prepare_graph_loop(std::shared_ptr<Request>& req, int step_limit = 0);
    // Graph loop refused: PLE host n-gram rows, host-resident experts (async loop only) and
    // teacher-forced requests (the host substitutes every token) decode per step.
    [[nodiscard]] bool graph_loop_blocked_(const Request& r, bool experts_matter) const;

    // Build InferenceState + CudaGraphConditionalRunner::Config for graph loop.
    CudaGraphConditionalRunner::Config build_graph_config(const Request& req, int remaining) const;

    [[nodiscard]] bool try_launch_async_graph_loop(std::shared_ptr<Request> req, int32_t first_token,
                                     cudaStream_t stream, int step_limit = 0);
};

}  // namespace imp
