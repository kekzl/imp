#pragma once

#include "core/cuda_raii.h"
#include "core/kv_fp8_scale.h"
#include "core/dispatch_policy_fwd.h"  // X-4: readers include core/dispatch_policy.h

#include "model/model.h"
#include "memory/device_owned.h"
#include "memory/host_pinned.h"
#include "memory/view_or_owned.h"
#include "memory/vram_owned.h"
#include "memory/kv_cache.h"
#include "memory/span.h"
#include "memory/ssm_state.h"
#include "memory/layer_offload.h"
#include "compute/dispatch_paths.h"
#include "compute/moe_routing.h"
#include "quant/nvfp4_gemm.h"
#include "quant/nvfp4_quant.h"
// Note: quant/turboquant.h removed (TurboQuant retired Phase 5, 2026-05-17).
#include "compute/nvfp4_sfatom_quant.h"
#include "quant/mxfp4_sfatom.h"
#include "core/tensor.h"
#include "compute/sampling.h"  // TopkRowArgs (row-batched sampler staging)
#include "exec/activation_calibrator.h"
#include "exec/expert_cache.h"
#include "exec/expert_cache_device.h"
#include "compute/qsa_indexer.h"
#include "exec/ffn_graph_cache.h"
#include "exec/gemma_pli_state.h"
#include "exec/greedy_argmax_args.h"
#include "exec/sae.h"
#include "exec/buffer_stamp.h"
#include "exec/decode_pipeline_advance.h"
#include "exec/smallm_xq_tag.h"
#include "exec/nvfp4_expert_offload.h"
#include "exec/gemm_mode.h"
#include "exec/inference_state.h"
#include "exec/inkling_forward.h"
#include "exec/moe_ffn_context.h"
#include "exec/weight_caches.h"
#include "exec/weight_handle.h"
#include "exec/gdn_workspace.h"
#include "exec/moe_workspace.h"
#include "exec/quant_scratch.h"
#include "exec/quant_pipeline.h"
#include "exec/workspace.h"
#include "exec/storage_planner.h"
#include "exec/exec_services.h"
#include "exec/gemm/gemm_router.h"
#include "exec/output/exec_sampler.h"
#include "exec/steering/exec_steering.h"
#include "exec/gemm/norm_fold.h"
#include "exec/attention/attention_runner.h"
#include "exec/recurrent/recurrent_mixer.h"
#include "exec/moe/moe_runner.h"
#include "exec/layer_extras/layer_extras.h"
#include "exec/workspace/workspace_planner.h"
#include "exec/layer_shape.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <functional>
#include <initializer_list>
#include <memory>
#include <vector>
#include <span>
#include <unordered_map>
#include <utility>
#include <list>
#include <optional>

namespace imp {

class LoraAdapter;
struct LoraWeights;
enum class LoraProj : uint8_t;
struct LoopedDevice;

// Nvfp4DecodeContext moved to exec/quant_pipeline.h (build-only; consumed by
// the QuantPipeline phase-3 helpers).

// Imperative executor for the transformer forward pass. The Graph class is
// a DAG for visualization/debugging only; this executor hardcodes the
// standard forward pass for efficiency. No graph walking at runtime.
struct GemmContext;  // defined in gemm_context.h
struct LmHeadFacts;  // defined in exec/lm_head_route.h
class GraphExecutor {
public:
    GraphExecutor() = default;
    ~GraphExecutor();

    // Phase 1: Initialize model reference, compute workspace sizes, enable PDL.
    // Does NOT allocate GPU memory — call allocate_workspaces() after weight upload.
    [[nodiscard]] bool init(const Model& model, QType compute_dtype = QType::F16, bool use_pdl = false,
                            int max_batch_size = 1, int max_seq_len = 0, bool use_fp8_prefill = false,
                            int use_nvfp4_decode = 0);

    // Disable FP8 weight cache (must be called before pre_dequant_weights).
    void disable_fp8_prefill() {
        wcache_.use_fp8 = false;
    }

    // Enable dual-path quantization: attention weights stay FP8, FFN weights get NVFP4.
    // Must be called before pre_dequant_weights().
    void set_dual_path_quant(bool enable) {
        wcache_.dual_path_quant = enable;
        hints_.dual_path_attn_fp8_ffn_nvfp4 = enable;
    }

    // Phase 2: Allocate all GPU workspace buffers.
    // Call AFTER weight upload to maximize VRAM available for expert layers.
    // experts_on_host: if true, skip MoE batch dequant buffer allocation.
    [[nodiscard]] bool allocate_workspaces(bool experts_on_host = false);
    // Its estimate before the call: workspace().workspace_estimate(); held after: workspace().arena().

    // Run the full forward pass and return the sampled token ID.
    int32_t forward(const InferenceState& state, cudaStream_t stream = nullptr);

    // Run the forward pass but return raw logits instead of sampling.
    // logits_out will be a view into the internal logits buffer.
    void forward_logits(const InferenceState& state, Tensor& logits_out, cudaStream_t stream = nullptr);

    // Embedding pooling (#1005): column-wise sum of the final RMSNorm of hidden_[0..n_tokens)
    // (HF last_hidden_state) into d_out[d_model] fp32. Runs after a chunk's forward while hidden_
    // still holds it; engine accumulates chunk sums host-side for full-input pooling.
    void pool_hidden_sum(int n_tokens, float* d_out, cudaStream_t stream);
    // Last-token pooling (ModelConfig::embed_last_token_pool): final RMSNorm of hidden_[n_tokens-1]
    // into d_out[d_model] fp32, the HF last_hidden_state row sentence-transformers pools.
    void pool_hidden_last(int n_tokens, float* d_out, cudaStream_t stream);

    // Async decode: forward reads the token from device memory (d_token_id),
    // samples, writes back to d_token_id. No host-device sync; returns
    // immediately. h_mapped is pinned memory for host polling of the token.
    // Runs under graph capture, so no throw: false = sampler not enqueued, abort the capture (#2307).
    [[nodiscard]] bool forward_decode_async(const InferenceState& state, int32_t* d_token_id,
                                            int32_t* h_mapped, cudaStream_t stream = nullptr);

    // Constrained async sampling (pipelined constrained decode): applies
    // device-side banned-token + active json/schema mask, samples on device.
    // Writes to d_result (must be SAMPLE_SCRATCH_BYTES) and async-copies to
    // h_pinned. No host-device sync; order via an event.
    // Eager (not captured): a sampler that enqueued nothing throws (#2307).
    static void masked_sample_async(const InferenceState& state, const Tensor& logits, int32_t* d_result,
                                    int32_t* h_pinned, cudaStream_t stream);

    // Set centralized VRAM allocator for budget-tracked allocations.
    // Must be called before allocate_workspaces() / pre_dequant_weights().
    void set_vram_allocator(class VRAMAllocator* alloc) { vram_alloc_ = alloc; }

    // What smallm_xq_ holds: a matching tag skips the re-quantize with an act-quant hint (gate/up,
    // q/k/v, GDN in/z) or while a producer stamp is live (view_tokens retires it). Never read by
    // the SfAtom prefill consumer.
    SmallMXqTag smallm_xq_tag_;

    // A producer (add_norm_for_smallm_, fp32_post_attn_fused_, fp32_tail_fused_) wrote no for (w, n).
    BufferStamp<PrenormPayload> prenorm_;
    // Not a BufferStamp: a retired tag would apply layer_out_scale twice, not re-run a launch.
    int fp32_tail_layer_ = -1;
    BufferStamp<unsigned long long*> norm_fold_;  // armed: out = no, key = gamma, payload = ssq slot

    // Set layer offload manager (optional, for weight offloading)
    void set_offload_manager(LayerOffloadManager* mgr) { offload_mgr_ = mgr; }
    // Piecewise FFN prefill graphs (#2435, executor_ffn_graph.cpp); replays for /metrics and tests.
    void set_ffn_graphs_enabled(bool cuda_graphs);
    [[nodiscard]] uint64_t ffn_graph_replays() const { return ffn_graphs_.replays(); }

    int max_tokens() const { return max_tokens_; }

    // Inkling2-Loop sequence slots by request id (null for every other arch); the branch itself is
    // layer_extras/ (LayerExtras::run_inkling_).
    InklingRuntime* inkling_runtime() const { return inkling_.get(); }
    InklingSlotTable* inkling_slots() const { return inkling_ ? &inkling_->table : nullptr; }

    // Get a view of the logits buffer for n tokens (for CUDA graph replay,
    // where forward_logits isn't called but the graph writes to this buffer).
    Tensor get_logits_view(int n) const { return svc_.view_tokens(logits_, n); }

    // QJL projection accessor removed (TurboQuant retired Phase 5, 2026-05-17).

    // Public view_tokens wrapper for external callers.
    Tensor view_hidden(int n_tokens) const { return svc_.view_tokens(hidden_, n_tokens); }
    // h_prev rows for an MTP head: the hc streams [n, hc*d] on a gated-residual model (Qwen4Exp
    // multi_hidden after the last combine, the final mixer leaves them untouched), else hidden_.
    Tensor view_mtp_hidden(int n_tokens) const {
        return hc_hidden_.data != nullptr ? svc_.view_tokens(hc_hidden_, n_tokens) : view_hidden(n_tokens);
    }

    // Executor reads dispatch decisions from a DispatchPolicy owned by Engine
    // (the nine former RuntimeConfig sections; RuntimeConfig::current() is
    // gone). Engine wires this via set_dispatch_policy() during init; contract
    // is "set before first access". A bare GraphExecutor in tests must wire one itself.
    void set_dispatch_policy(const DispatchPolicy& p) noexcept { dispatch_policy_ = &p; }
    // The KV cache's real block size, resolved by the engine before init().
    // Workspace sizing that converts a token count into a block count needs
    // this and not kKVBlockSize - the two differ on n_kv_heads <= 4 models.
    void set_kv_block_size(int n) noexcept { kv_block_size_ = n > 0 ? n : kKVBlockSize; }
    // KV dtype the engine will build the pool with; sizes the expert cache's share of unused KV room.
    void set_kv_cache_dtype(QType q) noexcept { kv_plan_dtype_ = q; }
    // KV tokens the expert cache regrow leaves free, 0 = max_seq_len (an auto context keeps only its floor).
    void set_kv_regrow_keep_tokens(int n) noexcept { kv_keep_tokens_ = n; }
    // Resolved prefill chunk (0 = unchunked): init() sizes per-forward workspaces for
    // max(chunk, 2048) rows instead of 4096 (Qwen3-14B-Q6_K: -363 MiB).
    void set_prefill_chunk(int n) noexcept { prefill_chunk_ = n; }
    // Between init() and allocate_workspaces(): a larger chunk (experts placed on the host after
    // init) re-sizes the per-forward rows as init() would have. Smaller or equal: no-op.
    void raise_prefill_chunk(int n);

    // Activation calibration ([calibration] enabled): collects per-input-
    // channel activation magnitudes off gemm_via_handle_ for an offline
    // quantizer. Engine turns this on before the first forward and turns CUDA
    // graphs off with it, since the collector allocates lazily (a capture forbids that).
    void enable_calibration(bool hessian = false) {
        if (!calib_)
            calib_ = std::make_unique<ActivationCalibrator>(vram_alloc_);
        if (hessian)
            calib_->enable_hessian();
    }
    const ActivationCalibrator* calibration() const { return calib_.get(); }

    const DispatchPolicy& dispatch_policy() const noexcept {
        // CRITICAL: set_dispatch_policy() must be called before any forward.
        // Hard-failing here would crash unit tests; cold default is acceptable.
        return dispatch_policy_or_default(dispatch_policy_);
    }
    // GEMM routing (exec/gemm/gemm_router.h): dense dispatch, small-M, FP8, LM-head views, fusions.
    GemmRouter& gemm_router() noexcept { return gemm_; }
    // Outputs (exec/output/exec_sampler.h): sampling, verify sampling, draft draws, perplexity, prompt
    // logprobs.
    ExecSampler& sampler() noexcept { return sampler_; }
    // Steering (exec/steering/exec_steering.h): logit lens, SAE, control vector, LoRA, feature tap.
    ExecSteering& steering() noexcept { return steering_; }
    // Attention (exec/attention/attention_runner.h): QSA, KV write, FP8 KV scale calibration, MLA.
    AttentionRunner& attention() noexcept { return attention_; }
    // Norm fold across an M=1 NVFP4 residual GEMV and the next NVFP4 GEMV (exec/gemm/norm_fold.h).
    NormFold& norm_fold() noexcept { return fold_; }
    // Recurrent mixers (exec/recurrent/recurrent_mixer.h): GDN, KDA, Mamba2 SSM, LFM2 short conv.
    RecurrentMixer& recurrent() noexcept { return recurrent_; }
    // MoE (exec/moe/moe_runner.h): decode, host experts, shared-expert overlap, device expert cache.
    MoeRunner& moe_runner() noexcept { return moe_runner_; }
    // PLE, Gemma-4 PLI + KV share, Looped hooks, Inkling2-Loop branch (exec/layer_extras/layer_extras.h).
    LayerExtras& layer_extras() noexcept { return layer_extras_; }
    // Workspace planning (exec/workspace/workspace_planner.h): phase carvers, NVFP4 dequant workspace, the
    // workspace estimate, prefill chunk clamp and verify-chunk capture; the arena itself via arena().
    WorkspacePlanner& workspace() noexcept { return planner_; }
    // Init-time weight quantization (exec/quant_pipeline.h): pre_dequant_weights, expert cache sizing,
    // the MTP draft's NVFP4 LM-head view.
    QuantPipeline& quant_pipeline() noexcept { return quant_pipeline_; }

private:

    class VRAMAllocator* vram_alloc_ = nullptr;
    const Model* model_ = nullptr;
    QType compute_dtype_ = QType::F16;
    float norm_w_off_ = 0.0f;          // Gemma: 1.0 (norms use w+1 instead of w)
    void* v_norm_ones_buf_ = nullptr;  // Gemma 4: ones buffer for V-norm (no learned weight)
    bool initialized_ = false;
    int max_tokens_ = 0;
    int prefill_chunk_ = 0;  // set_prefill_chunk
    // init() capped max_tokens_ at hybrid_forward_rows_cap (SSM/GDN hybrid).
    bool hybrid_rows_cap_ = false;

    void finalize_logits_(Tensor& logits_out, int n, cudaStream_t stream);  // soft-cap + final-logit dump

    // Activation calibration collector — null unless [calibration] enabled.
    std::unique_ptr<ActivationCalibrator> calib_;

    // LoRA (issue #522), control vector (row 114), SAE rows (row 116): set by steering_, read by 4+
    // clusters through ExecServices.
    const LoraAdapter* lora_ = nullptr;
    // exec/layer_extras/looped_device.h; null = no loop. shared_ptr: deleter bound at creation, the type
    // stays incomplete here. LayerExtras::looped_install sets it.
    std::shared_ptr<LoopedDevice> looped_;
    const ControlVectorDevice* cvec_ = nullptr;
    std::vector<SaeRowSpec> sae_rows_;
    int max_logit_tokens_ = 0;     // max tokens needing LM head projection (= max(max_batch_size, 8))
    int kv_block_size_ = kKVBlockSize;  // real KV block size (set_kv_block_size)
    int cur_n_tokens_ = 0;         // set by forward_logits for use by run_ffn
    FfnGraphCache ffn_graphs_;
    bool ffn_graphs_enabled_ = false;
    int ffn_graph_rows_ = 0;  // this forward's padded FFN rows, 0 = eager
    // Per forward: padded rows when the FFN phase can replay a graph, else 0 (pads zeroed).
    int ffn_graph_begin_(const InferenceState& state, int n, cudaStream_t stream);
    void run_ffn_phase_(int layer, cudaStream_t stream);
    int cur_layer_ = -1;           // set by forward_logits; keys calibration entries
    int cur_decode_step_ = 0;      // set by forward_logits for debug dump tagging
    // Set once by forward_logits; read only where a GemmContext is built, every helper takes ctx.mode.
    GemmMode cur_mode_;
    // Fewest rows on the FP8 x FP8 route: 1 on a one-row decode step under gemm.fp8_smallm_m1, else 2.
    int fp8x8_min_rows_ = 2;

    // Programmatic Dependent Launch: when true, custom kernels have the PDL
    // attribute set so the GPU can overlap tail of one kernel with head of next.
    bool use_pdl_ = false;

    // Owns the workspace buffers + sizes + the decode/prefill swap state; the
    // moved methods write the activation/phase tensors below through pointers
    // set in ws_.init() (see exec/workspace.h).
    Workspace ws_;

    // Persistent activation tensors (views into the persistent workspace)
    Tensor hidden_;    // [max_tokens, d_model] FP16
    Tensor residual_;  // [max_tokens, d_model] FP16
    Tensor norm_out_;  // [max_tokens, d_model] FP16
    // Qwen4Exp gated residual (profile().gated_residual): the true residual is hc x d wide and
    // lives in hc_hidden_; hidden_ carries only the current block's d-wide mixed input / output.
    Tensor hc_hidden_;  // [max_tokens, hc*d] FP16, the hyper-connection streams
    Tensor hc_normed_;  // [max_tokens, hc*d] FP16, hc_norm output
    Tensor hc_mixw_;    // [max_tokens, hc*d] FP16, sigmoid(up(silu(down(normed)/hc))) mix weights
    Tensor hc_low_;     // [max_tokens, hc_lowrank] FP16
    Tensor hc_inj_;     // [max_tokens, hc] FP16, 2*sigmoid(inject(normed)/hc)
    Tensor hc_mixed_;   // [max_tokens, d] FP16, the block input kept for out = h - mixed; aliases residual_
    bool residual_holds_input_ = false;  // hc_read_ left the block input in residual_ (exec_services.h)
    // I5: the allocations behind the five owned hc_* tensors, in that order (hc_mixed_ aliases residual_).
    std::array<DeviceOwned<void>, 5> hc_buf_;
    // Gemma-4 E-variant PLE scratch + KV-share rows (exec/gemma_pli_state.h); LayerExtras allocates them.
    GemmaPliState gpli_;
    Tensor logits_;    // [max_logit_tokens, vocab_size]

    // FP32 residual accumulator for post-norm architectures (Gemma-3):
    // prevents FP16 overflow in the residual stream over many layers. FP32 is
    // the "true" hidden state; FP16 hidden_ is only RMSNorm input (scale-
    // invariant, so clamping is safe). nullptr for pre-norm models.
    DeviceOwned<void> fp32_accum_buf_;
    Tensor fp32_hidden_;  // [max_tokens, d_model] FP32 — true hidden state

    // Shared/persistent workspace buffers + per-phase sizes live in ws_. The
    // phase tensors below are views carved by WorkspacePlanner's
    // configure_*_workspace methods (slicing ws_.shared()); the hot path reads them as members.

    // Dense FFN phase tensors (views into shared_workspace_, set by configure_ffn_workspace)
    Tensor gate_out_;    // [max_tokens, d_ff]
    Tensor up_out_;      // [max_tokens, d_ff]
    Tensor swiglu_out_;  // [max_tokens, d_ff]
    Tensor ffn_out_;     // [max_tokens, d_model]

    // MoE workspace (phase tensors + separately allocated buffers)
    MoEWorkspace moe_;

    // SSM phase tensors (views into shared_workspace_, set by configure_ssm_workspace)
    Tensor ssm_proj_buf_;  // [max_tokens, ssm_in_dim] for ssm_in projection
    Tensor ssm_xBC_buf_;   // [max_tokens, conv_channels] for conv output
    Tensor ssm_y_buf_;     // [max_tokens, inner_size] for scan output
    Tensor ssm_z_buf_;     // [max_tokens, inner_size] for gate
    Tensor ssm_out_buf_;   // [max_tokens, d_model] for ssm_out projection
    Tensor ssm_dt_buf_;    // [max_tokens, n_heads] for dt after split
    Tensor gdn_fused_proj_buf_;  // [max_tokens, conv_channels+inner+2*n_heads] FP16 — output
                                 // of the fused GDN input GEMV when ly.gdn_input_packed is
                                 // built; sized only for facts_.has_gdn models.

    GdnWorkspace gdn_ws_;  // GDN scan / alpha-beta workspaces and their log flags (gdn_workspace.h)

    // --- Separately allocated buffers (not part of unified workspace) ---

    // LRU cache for host-resident expert weights on GPU.
    // Keeps recently-used experts in VRAM to avoid repeated H2D copies.
    ExpertLRUCache expert_cache_;
    // First sizing of expert_cache_ (allocate_workspaces), kept so pre_dequant_weights can
    // re-init the still-empty cache with the bytes Phase 4b freed on top.
    size_t expert_cache_budget_ = 0;
    size_t expert_cache_slot_raw_ = 0;
    bool expert_cache_nvfp4_slots_ = false;
    std::vector<bool> expert_cache_layers_;  // layers with host experts: the only ones given slots
    DeviceExpertCache dev_expert_cache_;  // decode: routing -> slots -> gather, all on device
    // Expert cache auto budget: KV bytes a context shorter than the model default leaves unused.
    QType kv_plan_dtype_ = QType::F16;
    int kv_ctx_tokens_ = 0;  // engine max_seq_len as init() got it
    int kv_ctx_batch_ = 0;   // engine max_batch_size, 0 = unknown
    int kv_keep_tokens_ = 0;  // set_kv_regrow_keep_tokens

    // gemm_nvfp4 M>1 fallback workspace descriptor: qscratch_.nvfp4_dequant points here (audit D-9);
    // workspace/ (WorkspacePlanner) owns the buffer behind it and fills or clears it.
    Nvfp4DequantWorkspace nvfp4_dequant_ws_;

    int mla_absorb_max_seq_ = 0;  // rows of attention().mla_absorb_cache_ per layer
    // The MLA QKV quartet is the one T2 tenant with no null-tolerant consumer, so
    // an arena that cannot serve it fails the load instead of handing out a
    // pointer the KV projection will dereference (A7 step 4b.2, I6).
    bool mla_scratch_unservable_ = false;

    // Weight caches (FP16, FP8, NVFP4, SfAtom NVFP4/MXFP4, fused KV/gate+up)
    WeightCaches wcache_;

    // Mode flags mirrored from wcache_ for PlanHints (hints_ is the Phase 5 source of truth).
    PlanHints hints_;

    // The build-only StoragePlan (storage_plan_) and apply_arch_rules_()
    // moved into QuantPipeline (exec/quant_pipeline.h) — no hot-path reader.

    // WeightRegistry: parallel handle store (Phase 2+ shim, populated alongside wcache_)
    WeightRegistry registry_;

    // Quantization scratch buffers (FP8 act, tile act, dp4a, dequant, split-K)
    QuantScratch qscratch_;

    // --- Layer index mappings ---

    // Mapping from global layer index to SSM layer index (for SSMState access)
    std::vector<int> ssm_layer_map_;  // ssm_layer_map_[global_idx] = ssm_idx, or -1

    // YaRN correction dimension boundaries [2], precomputed at init.
    // yarn_corr_dims_[0] = start (full interpolation below), yarn_corr_dims_[1] = end (full extrapolation
    // above)
    float yarn_corr_dims_[2] = {0.0f, 0.0f};

    // LongRoPE pre-computed inverse frequencies (device memory)
    DeviceOwned<float> longrope_short_freqs_;  // [rope_pairs] device
    DeviceOwned<float> longrope_long_freqs_;   // [rope_pairs] device
    int longrope_orig_max_pos_ = 0;
    int longrope_n_pairs_ = 0;

    // Model feature flags, widest expert FFN, SSM z columns: set during init for workspace computation
    // (exec/layer_shape.h); Workspace and workspace/ read them.
    LayerFacts facts_;

    // --- Layer offload manager (non-owning, set by engine) ---
    LayerOffloadManager* offload_mgr_ = nullptr;

    // --- Per-Engine RuntimeConfig (Phase 5 Track D, non-owning) ---
    // Engine wires this via set_dispatch_policy() during Engine::init.
    // Replaces RuntimeConfig::current() inside GraphExecutor::* methods.
    const DispatchPolicy* dispatch_policy_ = nullptr;

    // The shared/persistent scratch arena (allocate_*_workspace,
    // compute_shared_sizes, workspace_estimate, resize_workspace) moved into Workspace
    // (exec/workspace.h); GraphExecutor owns ws_. The per-phase carvers are WorkspacePlanner's
    // (workspace/): they write the activation-tensor members above through ExecServices.

    // Lifecycle (init, allocate_workspaces, these two): they take and release every component's buffers.
    void allocate_auxiliary_buffers(
        bool skip_batch_dequant = false);  // dequant scratch, MoE staging, routing buffers
    void free_buffers();

    // Per-layer helpers
    void run_ffn(int layer, cudaStream_t stream);
    // Per-call phases of run_ffn: a friend, not a member (class-size gate).
    friend struct FfnLayerPass;

public:
    // Expert cache holds native NVFP4 host experts (the device expert cache path).
    [[nodiscard]] bool expert_cache_nvfp4_slots() const { return expert_cache_nvfp4_slots_; }

private:
    // Inkling2-Loop slots (layer_extras/ runs them); GemmRouter and ExecSteering read it too.
    std::unique_ptr<InklingRuntime> inkling_;
    // Qwen4Exp gated residual (executor_gated_residual.cpp). hc_read_ turns the hc streams into the
    // block input in hidden_[n] (and the inject gates when `inject` is set); hc_write_ recovers the
    // block output from hidden_ (block convention: h = mixed + out) and injects it into the streams.
    void hc_read_(const Tensor& norm_w, const Tensor& down, const Tensor& up, const Tensor* inject, int n,
                  cudaStream_t stream, bool write_first = false);
    void hc_write_(int n, cudaStream_t stream);
    // The block's hc_write may wait for layer i + 1's hc_read: no step in between writes hidden_ or
    // hc_mixed_ (layer_out_scale, PLI, PLE, control vector, SAE, DeepStack, looped passes, debug forward).
    [[nodiscard]] bool hc_write_defers_(const InferenceState& state, int i, int max_layer) const;
    [[nodiscard]] bool hc_alloc_(int max_tokens);  // the seven hc_* buffers, no-op without gated_residual
    void hc_free_();
public:
    // Host work a decode step needs BEFORE its forward, so the forward itself is
    // capture-clean: PLE rows for the step's tokens (LayerExtras::ple_stage_decode_step) and the device
    // expert cache's take-over of the pool from the host LRU path. Called by the engine
    // per decode step with the host copies of the batch's token ids, n_seq sequences of
    // n/n_seq rows and ple_ctx [n_seq][layer_extras().ple_context_len()]. True = PLE rows staged (set
    // InferenceState::ple_host_ready); false without PLE or on a shape it does not serve.
    [[nodiscard]] bool prepare_decode_step_host(const int32_t* ids, int n, int n_seq, const int32_t* ple_ctx,
                                                cudaStream_t stream) {
        dev_expert_cache_.take_over(stream);
        return layer_extras_.ple_stage_decode_step(ids, n, n_seq, ple_ctx, stream);
    }
    // The same host work for a batched decode step (n == n_seq > 1) on the device n-gram table: only the
    // rows' contexts cross. True = InferenceState::ple_device_ctx; false = take prepare_decode_step_host.
    [[nodiscard]] bool prepare_decode_step_device(int n, int n_seq, const int32_t* ple_ctx,
                                                  cudaStream_t stream) {
        if (n != n_seq || n_seq < 2 || !layer_extras_.ple_device_live())
            return false;
        dev_expert_cache_.take_over(stream);
        return layer_extras_.ple_stage_decode_ctx(ple_ctx, n_seq, stream);
    }
    // Test hook: the state a failed T2 take of the q8_1/d8 scratch leaves (MoE decode -> FP16 arm).
    void drop_dp4a_scratch_for_test() {
        qscratch_.q8_1_buf = {};
        qscratch_.d8_buf = {};
    }

private:
    // Last: svc_ binds members declared above (references only); components die before them.
    ExecServices svc_{model_,
                      vram_alloc_,
                      registry_,
                      wcache_,
                      qscratch_,
                      ws_,
                      calib_,
                      compute_dtype_,
                      norm_w_off_,
                      cur_layer_,
                      cur_mode_,
                      fp8x8_min_rows_,
                      fp32_tail_layer_,
                      lora_,
                      cvec_,
                      sae_rows_,
                      looped_,
                      offload_mgr_,
                      dispatch_policy_,
                      fp32_accum_buf_,
                      fp32_hidden_,
                      hidden_,
                      residual_,
                      norm_out_,
                      residual_holds_input_,
                      moe_,
                      gpli_,
                      prenorm_,
                      smallm_xq_tag_,
                      norm_fold_,
                      initialized_,
                      max_logit_tokens_,
                      logits_,
                      inkling_,
                      max_tokens_,
                      kv_block_size_,
                      ssm_z_buf_,
                      v_norm_ones_buf_,
                      yarn_corr_dims_,
                      longrope_short_freqs_,
                      longrope_long_freqs_,
                      longrope_orig_max_pos_,
                      mla_absorb_max_seq_,
                      cur_n_tokens_,
                      cur_decode_step_,
                      ssm_layer_map_,
                      ssm_proj_buf_,
                      ssm_xBC_buf_,
                      ssm_y_buf_,
                      ssm_out_buf_,
                      ssm_dt_buf_,
                      gdn_fused_proj_buf_,
                      gdn_ws_,
                      expert_cache_,
                      dev_expert_cache_,
                      hc_hidden_,
                      facts_.has_moe,
                      facts_.max_expert_eff,
                      nvfp4_dequant_ws_,
                      hc_normed_,
                      hc_mixw_,
                      hc_mixed_,
                      hc_inj_,
                      facts_,
                      gate_out_,
                      up_out_,
                      swiglu_out_,
                      ffn_out_,
                      hints_,
                      expert_cache_budget_,
                      expert_cache_slot_raw_,
                      expert_cache_nvfp4_slots_,
                      expert_cache_layers_,
                      kv_plan_dtype_,
                      kv_ctx_tokens_,
                      kv_ctx_batch_,
                      kv_keep_tokens_};
    GemmRouter gemm_{svc_};
    ExecSampler sampler_{svc_, gemm_};
    ExecSteering steering_{svc_, sampler_};
    NormFold fold_{svc_, gemm_};
    RecurrentMixer recurrent_{svc_, gemm_, steering_, fold_};
    AttentionRunner attention_{svc_, gemm_, steering_, fold_, recurrent_};
    LayerExtras layer_extras_{svc_, gemm_};
    MoeRunner moe_runner_{svc_, gemm_};
    WorkspacePlanner planner_{svc_, attention_, moe_runner_};
    // Init-time weight-quantization pipeline (D2 extraction). Owns the build-only
    // StoragePlan; fills the long-lived caches above by reference in build().
    QuantPipeline quant_pipeline_{svc_};
};

}  // namespace imp
