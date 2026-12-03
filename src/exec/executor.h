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
#include "exec/moe_decode_args.h"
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
struct LoopedFolded;

// Nvfp4DecodeContext moved to exec/quant_pipeline.h (build-only; consumed by
// the QuantPipeline phase-3 helpers).

// Imperative executor for the transformer forward pass. The Graph class is
// a DAG for visualization/debugging only; this executor hardcodes the
// standard forward pass for efficiency. No graph walking at runtime.
struct GemmContext;  // defined in gemm_context.h
struct KdaScanArgs;  // defined in compute/kda.h; only executor_kda.cpp builds one
struct LmHeadFacts;  // defined in exec/lm_head_route.h
struct VRAMBudget;   // defined in runtime/vram_budget.h; only pre_dequant_weights() names it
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
        hints_.prefer_fp8 = false;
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

    // Estimated GPU memory needed by allocate_workspaces(), used by Engine for
    // the expert upload reserve. The S-matrix term is included only when the
    // allocator would actually build one (#943): FA2-served configs skip it, so
    // charging it here would hold phantom headroom out of the cache/KV planners.
    size_t workspace_estimate() const {
        return ws_.workspace_estimate(/*include_attn_scores=*/!fa2_serves_all_prefill());
    }
    // What allocate_workspaces() already holds of that estimate.
    size_t workspace_allocated() const { return ws_.allocated_bytes(); }

    // Run the full forward pass and return the sampled token ID.
    int32_t forward(const InferenceState& state, cudaStream_t stream = nullptr);

    // Run the forward pass but return raw logits instead of sampling.
    // logits_out will be a view into the internal logits buffer.
    void forward_logits(const InferenceState& state, Tensor& logits_out, cudaStream_t stream = nullptr);

    // Teacher-forced perplexity over tokens[0..n-1]. Call AFTER a SINGLE-CHUNK
    // prefill of the same tokens (uses the persistent hidden_). Bench/eval
    // only. For chunked prefill use OutputCapture::begin/end_perplexity_capture,
    // which accumulates via perplexity_nll_partial after every chunk.
    double perplexity_nll(std::span<const int32_t> tokens, cudaStream_t stream = nullptr);

    // Per-chunk NLL accumulation: applies the tier-aware LM head to
    // hidden_[0..chunk_len-1] (absolute corpus positions chunk_start..+len-1),
    // writes -log p(next token) into d_nll[global_pos]. Enqueues on `stream`
    // only; caller reduces after a sync. Overwrites logits_: call only after
    // all reads of the chunk's logits are done. Optional d_match: greedy argmax == actual next token.
    void perplexity_nll_partial(const int32_t* d_tokens, int n_total, int chunk_start,
                                int chunk_len, double* d_nll, cudaStream_t stream,
                                int32_t* d_match = nullptr);

    // Prompt logprobs (#2207) for hidden_[0..n_rows): row r scores d_targets[r]; writes logprob,
    // 1-based rank and top_n (id, logprob) per row. Enqueue only; overwrites logits_ like the above.
    // d_logits [chunk_rows x vocab] FP32: one LM-head GEMM per chunk (#2257); null = per-batch driver.
    void prompt_logprobs_partial(const int32_t* d_targets, int n_rows, int top_n, float* d_lp,
                                 int32_t* d_rank, int32_t* d_top_ids, float* d_top_lp, float* d_logits,
                                 int chunk_rows, cudaStream_t stream);

    // Logit lens (row 115): hidden_ rows the following eager forwards stash after every layer; empty = off.
    // logit_lens_readout: tier-aware LM head over the stash, targets[r] = the token row r sampled;
    // out is [layer x row]. False = no stash or no scratch; nothing written.
    void set_lens_rows(std::vector<int> rows);
    [[nodiscard]] bool logit_lens_readout(const std::vector<int32_t>& targets, int top_n,
                                          struct LogitLensResult& out, cudaStream_t stream);
    // SAE (row 116, exec/sae.h): set_sae at load; set_sae_rows arms the next eager forwards
    // (empty = off); sae_readout = the readout rows of the last forward, false = none.
    void set_sae(const SaeDevice* sae) { sae_ = sae; }
    void set_sae_rows(std::vector<SaeRowSpec> rows, cudaStream_t stream);
    [[nodiscard]] bool sae_readout(SaeReadout& out, cudaStream_t stream);
    [[nodiscard]] bool sae_armed() const { return !sae_rows_.empty(); }

    // Embedding pooling (#1005): column-wise sum of the final RMSNorm of hidden_[0..n_tokens)
    // (HF last_hidden_state) into d_out[d_model] fp32. Runs after a chunk's forward while hidden_
    // still holds it; engine accumulates chunk sums host-side for full-input pooling.
    void pool_hidden_sum(int n_tokens, float* d_out, cudaStream_t stream);
    // Last-token pooling (ModelConfig::embed_last_token_pool): final RMSNorm of hidden_[n_tokens-1]
    // into d_out[d_model] fp32, the HF last_hidden_state row sentence-transformers pools.
    void pool_hidden_last(int n_tokens, float* d_out, cudaStream_t stream);

    // Greedy verify for n-gram speculative decoding: applies the tier-aware LM
    // head to hidden_[0..n_rows-1] (same logits as production greedy, incl.
    // softcap), writes argmax to d_out. Overwrites logits_.
    // Optional penalties: d_hist ends with the chunk's t0; d_draft holds chunk
    // tokens after t0, so row j also penalizes d_draft[0..j-1] (production parity).
    // d_topm/topm: writes each row's top-M post-penalty logit ids, harvested by
    // the Token-Recycling adjacency drafter.
    // allow_w4a4_head: batched-decode W4A4 LM head instead of the per-row GEMV.
    // d_banned_alt/h_row_alt: per-request think-stop mask for rows where
    // h_row_alt[row]!=0, in place of d_banned.
    // h_row_hist/h_row_pens: per-row penalty histories for a batched chunk's
    // mixed-request rows, applied before the ban and argmax. Exclusive with d_hist.
    // set_verify_sampling(s): until reset with nullptr, row r draws from s instead of the argmax.
    void set_verify_sampling(const VerifySampling* s) {
        verify_sampling_ = s ? std::optional(*s) : std::nullopt;
        verify_rows_.clear();
    }
    // set_verify_sampling_rows(rows, n): a mixed-request chunk (batched verify) until reset with
    // set_verify_sampling(nullptr). Row r draws with rows[r], seed rows[r].seed0 as given; top_k 0 = argmax
    // row.
    void set_verify_sampling_rows(const VerifySampling* rows, int n) {
        verify_sampling_.reset();
        verify_rows_.assign(rows, rows + n);
    }
    void greedy_argmax_all(const GreedyArgmaxArgs& a);

    // LM head + argmax over EXTERNAL, already-normed rows ([n_rows,d_model]
    // FP16, e.g. MTP head output): draft_nvfp4 (W4A16, one weight pass per 4 rows) when given, else the
    // batched-decode W4A4 LM head, else the FP8 head, no output norm applied. False (nothing written) when
    // none is built or on a GEMM failure.
    // draft_vocab > 0: the draft copy or the FP8 head scores rows [0, draft_vocab) only (mtp_draft_vocab).
    // draw_top_k > 0: rows draw_row0.. of stage_draft_draws are drawn instead of the argmax.
    [[nodiscard]] bool lm_head_rows_argmax(const void* d_rows, int n_rows, int32_t* d_out,
                                           cudaStream_t stream, const NvFP4QuantResult* draft_nvfp4 = nullptr,
                                           int draft_vocab = 0, int draw_row0 = 0, int draw_top_k = 0);
    // Coupled MTP drafts (coupled MTP drafts): stages draws[n] (row lv * m + i = the i-th row of
    // the lv-th lm_head_rows_argmax call of one head pass, top_k in [1, SAMPLE_MAX_TOP_K]) and uploads the
    // args. Returns the largest top_k, 0 = nothing staged (the pass takes the argmax).
    static constexpr int kDraftDrawRows = 32;  // 4 draft levels x 8 requests, 2.02 MiB
    [[nodiscard]] int stage_draft_draws(const VerifySampling* draws, int n, int m,
                                        const NvFP4QuantResult* draft_nvfp4, int draft_vocab,
                                        cudaStream_t stream);

    // Materializes the LM-head projection of hidden_[0..n_rows) into
    // d_out[n_rows,vocab_size] fp32 (same re-projection as greedy_argmax_all,
    // but copying rows instead of reducing). Consumed by the spec trace
    // (spec_trace.cpp). Call while the chunk-forward workspace is still active.
    void project_logits_all(int n_rows, float* d_out, cudaStream_t stream);

    // Sample tokens from pre-computed logits (for use after CUDA graph execution).
    std::vector<int32_t> sample_from_logits(const Tensor& logits, const InferenceState& state,
                                            cudaStream_t stream = nullptr);

    // Single-token sampling, avoids a vector alloc; use for single-sequence
    // decode. Enqueue-only per-row sampling into scratch slot slot_idx (no
    // readback/sync); returns false for sync-only modes (mirostat, logit_bias,
    // CUB top_k) without touching the row. Gather via collect_sampled_tokens.
    [[nodiscard]] bool sample_single_from_logits_async(const Tensor& logits, const InferenceState& state, int slot_idx,
                                         cudaStream_t stream = nullptr);
    // collect / gather: a failed row-sampler launch throws, never a stale slot as a token (#2310).
    const int32_t* collect_sampled_tokens(int n_slots, cudaStream_t stream = nullptr);
    // One-launch append of this step's sampled tokens (strided slots, ACTIVE
    // parity half) into per-request device penalty histories: row i maps
    // slot i -> hist[slots[i]*cap+offs[i]]; offs[i]<0 skips. Enqueue after the
    // row samplers, before the parity flip.
    [[nodiscard]] bool append_sampled_history(const PenaltyAppendArgs& args, int32_t* d_hist,
                                cudaStream_t stream = nullptr);

    // Parity-buffered sampling for pipelined batched decode: slot region,
    // pinned gather buffer, and top-k staging are allocated x2; parity selects
    // the active half so step N+1's sampler chains enqueue into p^1 while step
    // N's tokens (p) are still in flight to host. gather_sampled_tokens_async
    // replaces the stream sync with an event; wait_gathered_tokens waits only
    // that event. Non-pipelined callers run at parity 0.
    void set_sample_parity(int parity) { sample_parity_ = parity & 1; }
    int sample_parity() const { return sample_parity_; }
    [[nodiscard]] bool gather_sampled_tokens_async(int n_slots, cudaStream_t stream = nullptr);
    const int32_t* wait_gathered_tokens(int parity);
    // Device pointer of slot 0 of the given parity set (the chain-advance
    // kernel reads sampled tokens strided by SAMPLE_SCRATCH_BYTES from here).
    const int32_t* sample_slot_base(int parity) const;
    [[nodiscard]] bool sample_pipeline_ready() const {
        return d_sample_result_.data() && !h_sample_pinned_.empty() && !h_row_args_.empty() &&
               d_row_args_.data() && sample_gather_evt_[0] && sample_gather_evt_[1];
    }
    int32_t sample_single_from_logits(const Tensor& logits, const InferenceState& state,
                                      cudaStream_t stream = nullptr);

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

    // Pre-dequantize quantized weights to FP16 on GPU for fast prefill GEMM.
    // Must be called AFTER model weights are uploaded to GPU.
    // budget: VRAM budget with per-phase caps computed by Engine::plan_vram_budget().
    void pre_dequant_weights(cudaStream_t stream, const VRAMBudget& budget);
    void regrow_expert_cache_();

    // Allocates the gemm_nvfp4 dequant workspace sized to the max NVFP4 weight.
    // Must run AFTER pre_dequant_weights(). Skips if no NVFP4 weights exist or
    // the largest exceeds the 512 MiB sanity cap; the fallback then lazy-cudaMallocs on non-captured streams.
    [[nodiscard]] bool allocate_nvfp4_dequant_workspace();

    // Builds the SfAtom NVFP4 LM-head weight for batched decode (n>1): one
    // tensor-core GEMM (weight read once) instead of per-row/batched-M GEMV
    // (read ceil(M/4)x). Only the SfAtom scale buffer is allocated; FP4 data
    // borrows the NVFP4 decode cache. No-op unless serving and LM head is NVFP4. Must run AFTER
    // pre_dequant_weights().
    void build_lm_head_sfatom_(cudaStream_t stream);
    // LM head as one NVFP4 GEMM (own tile), fp32 logits [rows, vocab] from the rows quantized into qscratch_;
    // runtime.deterministic passes no stream-K workspace. false = refused (the GEMV path takes over).
    [[nodiscard]] bool lm_head_nvfp4_gemm_f32_(int rows, float* logits, cudaStream_t stream);

    // Split-K workspace for gemm_nvfp4_smallm (batched-decode small-M GEMMs).
    // Sized lazily on the first eager use, stable across graph capture.
    // Each a T2 arena slice (never freed) or, after a lazy regrowth, a private allocation the
    // handle releases: per scratch, the workspace can outgrow its slice while xq keeps its own.
    ViewOrOwned<void> smallm_ws_;
    size_t smallm_ws_bytes_ = 0;
    ViewOrOwned<void> smallm_xq_;  // A4 activation quantize scratch [32, Kmax]
    size_t smallm_xq_bytes_ = 0;
    // What smallm_xq_ holds: a matching tag skips the re-quantize with an act-quant hint (gate/up,
    // q/k/v, GDN in/z) or while a producer stamp is live (view_tokens retires it). Never read by
    // the SfAtom prefill consumer.
    SmallMXqTag smallm_xq_tag_;

    // Grow the small-M xq scratch (no-op while capturing; resize
    // invalidates the shared-activation tag).
    void ensure_smallm_xq_(size_t xq_need, cudaStream_t stream);
    // Producer-fusion gate + scratch handout: returns the xq packed/scales
    // pointers when consumer_id's weight will take the small-M NVFP4 route for
    // [M,K] F16 activations and the scratch fits; nullptr otherwise (caller
    // runs unfused kernels). Never allocates while `stream` is capturing. *act_scale_out: quantize with it.
    // k_align: K multiple the producer accepts (256 for the norm producers, 64 for GeGLU).
    uint8_t* smallm_producer_xq_(TensorID consumer_id, int M, int K, const GemmMode& mode,
                                 cudaStream_t stream, uint8_t** scales_out, float* act_scale_out,
                                 int k_align = 256);
    [[nodiscard]] float act_scale_of_(TensorID id) const;  // WeightHandle::act_scale, 1.0 for an invalid id
    // The plain-NVFP4 weight the small-M GEMM reads for `h`: the native
    // NVFP4_SFATOM source, or on decode rows (#1897) the NVFP4 decode overlay
    // of a dequantable GGUF source. False when neither exists; prompt rows on
    // a GGUF source keep the full-precision dequant route. Single gate shared
    // by the dispatch block, sibling-pair dispatch and producer fusion.
    [[nodiscard]] bool smallm_weight_(const WeightHandle& h, NvFP4QuantResult& out, bool decode_rows) const;
    // Grow the small-M GEMM workspace to `need` bytes; a no-op while
    // `stream` is capturing (twin of ensure_smallm_xq_).
    void ensure_smallm_ws_(size_t need, cudaStream_t stream);
    // Fused rmsnorm+quantize when the consumer takes the small-M route; falls
    // back to plain rmsnorm() internally. `consumer_id` is the FIRST GEMM
    // reading `no` (q/gate/GDN in); further readers skip via the act-quant hint.
    void rmsnorm_for_smallm_(const Tensor& h, const Tensor& w, Tensor& no, TensorID consumer_id, int n,
                             float eps, const GemmMode& mode, cudaStream_t stream, float weight_offset);
    // Producer-side residual fusion (#2414): h = a + r, r = h and the NEXT block's
    // rmsnorm_for_smallm_(h, w, no) in one launch. The consumer then skips its residual copy and
    // its norm (prenorm_matches_). False = caller runs elementwise_add_store as before.
    [[nodiscard]] bool add_norm_for_smallm_(const Tensor& a, Tensor& r, Tensor& h, const Tensor& w,
                                            Tensor& no, TensorID consumer_id, int n, float eps,
                                            const GemmMode& mode, cudaStream_t stream);
    [[nodiscard]] bool prenorm_matches_(const Tensor& w, const Tensor& no, int n) const {
        return prenorm_.matches(no.data, w.data, n);
    }
    // A block's entry view of norm_out_: carries the prenorm and norm-fold stamps aimed at this block.
    Tensor block_norm_view_(int n);
    // No other writer of h between producer and consumer: no LoRA, gated residual, parallel
    // block, FP32 residual or debug forward; small-M rows only.
    [[nodiscard]] bool residual_fusion_ok_(int n) const;
    // Block-start residual save r = h, skipped when the producer already wrote it for (norm_w, no, n).
    void save_residual_(Tensor& r, const Tensor& h, const Tensor& norm_w, const Tensor& no, int n,
                        cudaStream_t stream);
    // FFN end, no post-norm: h = fo + r, fused with the next layer's residual save + attn norm when
    // that layer is plain attention and nothing scales h in between.
    void ffn_residual_add_(int layer, const Tensor& fo, Tensor& r, Tensor& h, Tensor& no, int n, float eps,
                           const GemmMode& mode, cudaStream_t stream);
    // A producer (add_norm_for_smallm_, fp32_post_attn_fused_, fp32_tail_fused_) wrote no for (w, n).
    BufferStamp<PrenormPayload> prenorm_;
    // FP32-residual sandwich-norm fusion (executor_fp32_residual.cpp, Gemma-4
    // decode): each replaces a chain of norm / add / copy / scale / quantize launches, same bits.
    [[nodiscard]] bool fp32_resid_fuse_ok_(int n, const GemmMode& mode) const;
    // Q/K/V input from fp32_hidden_: skipped when the previous layer's tail wrote it, else one launch
    // with the small-M NVFP4 quantize of the Q GEMM.
    void fp32_attn_norm_(int layer, Tensor& no, int n, float eps, const GemmMode& mode, cudaStream_t stream);
    // Post-attention accumulate + residual save + the MoE pre-norm (phase 2 then skips both).
    [[nodiscard]] bool fp32_post_attn_fused_(int layer, const Tensor& po, int n, const GemmMode& mode,
                                             cudaStream_t stream);
    // The post-attention FP32 accumulate: fused as above, else rmsnorm_fp32_accum_to_fp16.
    void fp32_post_attn_(int layer, const Tensor& po, Tensor& h, Tensor& fp32_h, int n, float eps,
                         const GemmMode& mode, cudaStream_t stream);
    // Phase-8 tail: both branch post-norms, add, post_ffn_norm accumulate, layer_out_scale and the
    // next layer's attention norm + quantize. Sets fp32_tail_layer_ so the forward skips the scale.
    [[nodiscard]] bool fp32_tail_ok_(int layer, int n, const GemmMode& mode) const;
    void fp32_tail_fused_(int layer, Tensor& h, const Tensor& sd, int n, const GemmMode& mode,
                          cudaStream_t stream);
    // Not a BufferStamp: a retired tag would apply layer_out_scale twice, not re-run a launch.
    int fp32_tail_layer_ = -1;
    // Norm fold (quant/nvfp4_gemm.h), executor_norm_fold.cu. begin: per forward. arm: at an M=1
    // NVFP4 residual producer, targets the next norm. take: at that norm; ssq == nullptr means
    // run rmsnorm() as before.
    // Olmo-3 block: no pre-norms, h += post_attn_norm(attn(h)); h += post_ffn_norm(mlp(h)).
    [[nodiscard]] static bool post_norm_only_(const TransformerLayer& ly) {
        return ly.attn_norm.data == nullptr && ly.ffn_norm.data == nullptr &&
               ly.post_attn_norm.data != nullptr && ly.post_ffn_norm.data != nullptr;
    }
    // post_attn_norm applied to the attention output (Gemma sandwich, Olmo-3), not as the FFN input norm.
    [[nodiscard]] static bool attn_post_norm_(const TransformerLayer& ly) {
        return ly.post_attn_norm.data != nullptr && (ly.ffn_norm.data != nullptr || post_norm_only_(ly));
    }
    // h = r + post_attn_norm(po) (Gemma-4 sandwich, Olmo-3) instead of h = rmsnorm(po + r).
    [[nodiscard]] static bool attn_norm_then_add_(const TransformerLayer& ly, bool sandwich_norms) {
        return attn_post_norm_(ly) && (sandwich_norms || post_norm_only_(ly));
    }
    // Fused QK-norm+RoPE serves a per-head norm (weight hd), or a sub-head norm at n == 1.
    // A norm over all heads (Olmo-3, weight heads*hd) takes qk_norm_separate_().
    [[nodiscard]] static bool qk_norm_fusable_(const TransformerLayer& ly, int hd, int n) {
        const int64_t wq = ly.attn_q_norm.shape[0], wk = ly.attn_k_norm.shape[0];
        return (wq == hd && wk == hd) || (n == 1 && wq <= hd && wk <= hd);
    }
    // Separate QK RMSNorm: per head, per norm-dim chunk (Qwen3.5-27B-mxfp4: 256 of 512), or over all
    // heads (Olmo-3). In place on qv/kk.
    void qk_norm_separate_(const TransformerLayer& ly, Tensor& qv, Tensor& kk, int n, int nh, int nkv, int hd,
                           float eps, cudaStream_t stream);
    // ao reaches wo as the reduce wrote it: no output gate (Qwen3.5 sigmoid_mul), no MLA compaction.
    [[nodiscard]] static bool attn_out_q8_epilogue_ok_(bool fuse_o_residual, bool out_gate, bool mla) {
        return fuse_o_residual && !out_gate && !mla;
    }
    // Q8_1 of ao for the dp4a wo GEMV: taken from the reduce epilogue when it ran, else quantized here.
    void quantize_attn_out_q8_(const Tensor& ao, int K, bool epilogue_written, cudaStream_t stream);
    // n == 1 dp4a QKV: q|k share a dp4a qtype, v any dp4a qtype (Q4_K_M: Q6_K attn_v on half the layers).
    [[nodiscard]] bool dp4a_qkv_route_(const TransformerLayer& ly, int n, const Tensor& no) const;
    // MLA Q: wq(no), or with q_lora_rank > 0 (V3, GLM) wq(rmsnorm(q_a_proj(no), q_a_layernorm)).
    void mla_q_projection_(const TransformerLayer& ly, const Tensor& no, Tensor& qv, int n, float eps,
                           const GemmContext& ctx);
    // Ling-3.0 MLA head gate: logits with the Q projection, sigmoid scales the compact output. No-op without
    // it.
    void mla_head_gate_logits_(const TransformerLayer& ly, const Tensor& no, int n, cudaStream_t stream);
    void mla_apply_head_gate_(const TransformerLayer& ly, const Tensor& ao, int n, int nh, cudaStream_t s);
    // RMSNorm+Q8_1 once; q|k|v in one launch, or q|k plus a v GEMV on the same Q8_1 when v's qtype differs.
    void dp4a_qkv_(const TransformerLayer& ly, int layer, const Tensor& h, Tensor& no, Tensor& qv, Tensor& kk,
                   Tensor& vv, float eps, cudaStream_t stream);
    // Pre-FFN norm weight; Qwen3.5+ carries post_attn_norm instead of ffn_norm; null = identity.
    static const Tensor& ffn_norm_weight_(const TransformerLayer& ly) {
        if (ly.ffn_norm.data != nullptr || post_norm_only_(ly))
            return ly.ffn_norm;
        return ly.post_attn_norm.data != nullptr ? ly.post_attn_norm : ly.attn_norm;
    }
    // Cohere2 parallel block (cfg.parallel_block): h + attn(norm(h)) + ffn(norm(h)).
    // stage 0 before attention, 1 between attention and FFN, 2 after the FFN; no-op otherwise.
    [[nodiscard]] bool take_parallel_block_buffers_();
    void parallel_block_step_(int stage, int n, cudaStream_t stream);
    void norm_fold_begin_(int n, cudaStream_t stream);
    NvFP4NormFoldOut norm_fold_arm_(int layer, bool after_ffn, const Tensor& no);
    NvFP4NormFoldIn norm_fold_take_(const Tensor& norm_w, const Tensor& no, const Tensor& h, float eps);
    // take (when allow), else rmsnorm_for_smallm_() into no.
    NvFP4NormFoldIn norm_fold_or_norm_(bool allow, const Tensor& h, const Tensor& w, Tensor& no,
                                       TensorID consumer_id, int n, float eps, const GemmMode& mode,
                                       cudaStream_t stream);
    StableSpan<unsigned long long> norm_fold_ssq_;  // fixed-point slots, engine arena, zeroed per M=1 forward
    int norm_fold_slot_ = 0;
    bool norm_fold_on_ = false;       // this forward: n == 1, flag on, not deterministic
    BufferStamp<unsigned long long*> norm_fold_;  // armed: out = no, key = gamma, payload = ssq slot
    // Fused swiglu+quantize when the down projection takes the small-M
    // route (true: tile act scratch holds quantize(so), M > 32); else plain swiglu(). gelu: GeGLU,
    // small-M rows only (K % 64: Gemma-4 shared down K 2112), else plain geglu().
    [[nodiscard]] bool swiglu_for_smallm_(const Tensor& go, const Tensor& uo, Tensor& so,
                                          TensorID consumer_id, int n, const GemmMode& mode,
                                          cudaStream_t stream, bool gelu = false);
    // Gate + up GEMMs (NVFP4 act-quant dedupe). SwiGLU quant epilogue: the up epilogue writes the down
    // input (packed + SfAtom in uo's buffer) into swiglu_epi_, uo / so stay unwritten; reset per run_ffn.
    void gate_up_prefill_(const TransformerLayer& ly, const Tensor& no, Tensor& go, Tensor& uo, int n,
                          const GemmContext& ctx);
    [[nodiscard]] bool swiglu_epi_eligible_(const TransformerLayer& ly, const Tensor& no, const Tensor& go,
                                            const Tensor& uo, int n, const GemmMode& mode) const;
    struct SwigluEpi {
        const void* act = nullptr;
        const void* sf = nullptr;
    } swiglu_epi_;
    // FFN down GEMM: on swiglu_epi_ when set (gemm_nvfp4_prequant_), else gemm_via_handle_.
    void ffn_down_gemm_(TensorID id, const Tensor& so, Tensor& fo, const GemmContext& ctx);
    // NVFP4 tile GEMM on activation bytes quantized elsewhere (`input`: shape only); a refusal fails loud.
    void gemm_nvfp4_prequant_(TensorID id, const Tensor& input, const void* act, const void* act_sf,
                              Tensor& output, const GemmContext& ctx);
    // NVFP4 view of the LM head for the MTP draft chain's M=1 logits GEMV:
    // fills `out` from the secondary decode cache or the native-NVFP4 registry
    // tier (same sources the decode-path LM head uses). False when the LM head
    // isn't NVFP4-served; callers then keep the FP16 GEMV. Returned pointers borrow executor storage, do not
    // free.
    [[nodiscard]] bool lm_head_nvfp4_view(NvFP4QuantResult& out) const;
    // FP8 per-row LM head (gemm.nvfp4_lm_head=fp8) for the MTP draft chain; false when not built.
    [[nodiscard]] bool lm_head_fp8_view(const void*& weight, const float*& row_scales) const;

    // Set KV layer mapping (must be called before forward pass for hybrid models)
    // Also sizes the per-KV-layer FP8 scale vectors (scale 1.0, uncalibrated). executor_kv_write.cu.
    void set_kv_layer_map(std::vector<int> map);

    // Drops calibrated_ AND the per-layer scale value (not just the flag) after
    // warmup: synthetic BOS tokens give unrepresentative K/V absmax (too-tight
    // scale overflows to FP8_MAX on real data, or too-wide scale under-uses
    // the FP8 grid). High-water-mark within one generation still applies via
    // std::max in executor_kv_write.cu. No-op on static scales (kv_cache.fp8_scale).
    void reset_kv_calibration();

    // FP8 KV append bakes inv_scale into a captured prefill graph: capturable once every layer is
    // calibrated; the generation moves when reset_kv_calibration() drops the scales.
    [[nodiscard]] bool kv_scales_calibrated() const;
    uint64_t kv_calibration_generation() const { return kv_calib_gen_; }
    // Static FP8 KV scales (executor_kv_write.cu): one K/V pair per KV layer, never recalibrated afterwards.
    void set_static_kv_scales(const std::vector<Fp8KvScalePair>& scales);
    // Next prefill records per-layer absmax (no 1.0 floor): kv_calibration_amax()[2l] K, [2l+1] V, and
    // the FP16 exponent histograms kv_calibration_hist()[(2l + {0 K, 1 V}) * kFp8KvHistBins + bin].
    void begin_kv_scale_calibration();
    [[nodiscard]] const std::vector<float>& kv_calibration_amax() const { return kv_cal_amax_; }
    [[nodiscard]] const std::vector<uint32_t>& kv_calibration_hist() const { return kv_cal_hist_; }
    [[nodiscard]] const std::vector<Fp8KvScalePair>& kv_scales() const { return kv_scales_; }

    // Set layer offload manager (optional, for weight offloading)
    void set_offload_manager(LayerOffloadManager* mgr) { offload_mgr_ = mgr; }
    // Piecewise FFN prefill graphs (#2435, executor_ffn_graph.cpp); replays for /metrics and tests.
    void set_ffn_graphs_enabled(bool cuda_graphs);
    [[nodiscard]] uint64_t ffn_graph_replays() const { return ffn_graphs_.replays(); }

    // Carve the shared workspace for a token count. try_: false on a failed grow, old carve kept;
    // resize_workspace throws there instead (a caller that cannot fall back, audit C-11).
    [[nodiscard]] bool try_resize_workspace(int n, cudaStream_t s) { return ws_.try_resize_workspace(n, s); }
    void resize_workspace(int rows, cudaStream_t s) { ws_.resize_workspace(rows, s); }
    int max_tokens() const { return max_tokens_; }

    // Takes the small-M NVFP4 workspace + activation scratch for the largest
    // eligible weight from the T2 arena before the first captured decode step:
    // a capture cannot allocate, and on a GGUF source no eager forward reaches
    // the small-M block first, so without this every captured batched-decode
    // graph baked in the dequant fallback (#1897). Falls back to lazy cudaMalloc growth otherwise.
    void allocate_smallm_scratch(cudaStream_t stream);

    // Capacity of the [n_heads, attn_seq, attn_seq] FP16 attn-scores workspace.
    // Engine's chunked-prefill path must clamp chunk_len so n × ctx_len ≤ cap².
    // Returns 0 if the buffer wasn't allocated (VRAM-constrained / WMMA fallback).
    int attn_scores_cap() const {
        return attn_scores_buf_.get() ? static_cast<int>(attn_scores_.shape[1]) : 0;
    }

    // Attention shapes are uniform when per-layer shape arrays are absent or
    // carry one distinct nonzero value (GDN/Mamba2 hybrids zero non-attention
    // layers). Uniform models are servable by the O(n) FA2/FMHA family; only
    // truly heterogeneous shapes (Gemma-4 dual head_dim 256/512) need the rectangular cuBLAS path.
    [[nodiscard]] bool attn_shapes_uniform() const;

    // True when FP16-QK FA2 serves ALL prefill for this model (uniform shapes,
    // no learned sinks, hd 64/128/256). Shared by the S-matrix allocator skip and
    // workspace_estimate() so the two cannot drift
    // (#943).
    [[nodiscard]] bool fa2_serves_all_prefill() const;

    // Largest prefill chunk at `offset` the chunked-attention dispatch can
    // serve without overflowing the cuBLAS S-matrix: n*(offset+n) <= s_cap^2
    // and n <= s_cap, floored to a kv_bs multiple. O(n) FA2/FMHA-served chunks
    // need no S-matrix and return `desired` unchanged. 0 = even a kv_bs chunk
    // cannot be served; caller must reject the request.
    int max_safe_prefill_chunk(int offset, int desired, int kv_bs) const;
    // executor_inkling.cu: Inkling2-Loop sequence slots by request id (null for every other arch).
    InklingRuntime* inkling_runtime() const { return inkling_.get(); }
    InklingSlotTable* inkling_slots() const { return inkling_ ? &inkling_->table : nullptr; }
    void set_inkling_lookahead(bool on) { inkling_lookahead_ = on; }
    // The engine's per-slot recurrent slab (Engine::inkling_slab_), set before allocate_workspaces().
    void set_inkling_slab(InklingSlab* slab) { inkling_slab_ = slab; }
    // Draft weights and contexts of the decode lookahead, once, at init: after Phase 4 built the FP8 LM
    // head and the engine bound the KV pool (InklingServing::attach_pool). No-op for other arches.
    void inkling_attach_draft(cudaStream_t stream);

    // Graph-captured verify chunk (#847): the chunked continuation forward is
    // replayable only when FP16-QK FA2 serves EVERY attention layer with
    // device-read lengths: uniform hd=128, no learned sinks, no MLA, no
    // LongRoPE.
    [[nodiscard]] bool chunk_capture_supported() const;
    // Rows a captured verify chunk may carry when every MoE layer is host-resident NVFP4 served
    // per row by the device expert cache (the captured decode path); 0 = not that layout.
    int moe_host_rows_capture_max() const;
    // Persistent K/V scratch for the replayable chunked continuation
    // ([ctx_capacity,nkv,hd] FP16 each), replacing the per-layer
    // cudaMallocAsync whose size would bake the growing ctx_len into the
    // graph. Idempotent; false on allocation failure.
    [[nodiscard]] bool ensure_chunk_capture_scratch(int ctx_capacity);

    // Grow-once scratch for the speculative verify path (argmax partials,
    // per-vocab penalty counts), sized from init-time constants so the engine
    // pre-warms it instead of letting the first verify step allocate while serving.
    [[nodiscard]] bool ensure_verify_scratch(bool with_penalties);
    // Sampled-verify rows: TopkRowArgs + SAMPLE_SCRATCH_BYTES per row (~64.5 KiB).
    [[nodiscard]] bool ensure_verify_sample_scratch(int rows);
    void prewarm_verify_scratch(int sample_rows = 0, bool draft_draws = false);
    // Bumped whenever the shared forward workspace is reallocated. A captured
    // verify graph holds raw pointers into it — the engine invalidates its
    // graphs when this changes.
    uint64_t workspace_generation() const { return ws_.generation(); }

    // Get a view of the logits buffer for n tokens (for CUDA graph replay,
    // where forward_logits isn't called but the graph writes to this buffer).
    Tensor get_logits_view(int n) const { return view_tokens(logits_, n); }

    // QJL projection accessor removed (TurboQuant retired Phase 5, 2026-05-17).

    // Pre-allocated device buffer for sampling output (stable address for CUDA graph).
    int32_t* d_sample_result() const { return d_sample_result_.data(); }

    // Pinned host buffer for logprobs extraction.
    float* h_logits_pinned() const { return h_logits_pinned_.as<float>(); }

    // Ensure pinned logits buffer is allocated for the given number of floats.
    // For single sequence: pass vocab_size. For batched logprobs: pass vocab_size * n_sequences.
    void ensure_logits_pinned(int total_floats);

    // Configure StreamingLLM smart KV cache: keeps the first n_sinks tokens
    // and the last `window` tokens, drops the rest; n_sinks=0 disables.
    // Honoured only by the FP16 GQA decode kernel; quantized variants ignore this and fall back to plain
    // sliding-window attention.
    void set_streaming_kv(int n_sinks, int window) {
        streaming_n_sinks_ = (n_sinks > 0) ? n_sinks : 0;
        streaming_window_ = (window > 0) ? window : 0;
    }
    int streaming_window() const { return streaming_window_; }

    // LoRA runtime delta (#522): activation-path low-rank deltas, no weight
    // patching, works with every quant tier. nullptr = base model. Caller
    // (Engine) must invalidate decode graphs around swaps: the captured graph
    // holds the adapter's kernel launches/pointers.
    void set_lora(const LoraAdapter* adapter);
    const LoraAdapter* lora() const { return lora_; }
    // I2: rank scratch for an adapter of max_rank, sized when it loads so set_lora allocates nothing.
    [[nodiscard]] bool reserve_lora_scratch(int max_rank);

    // Looped Qwen3.8 (model/looped_adapter.h): uploads the folded entries / mixers and the pass buffers
    // after the model's layer list expanded, and rebuilds the recurrent slot map for it. Init only.
    [[nodiscard]] bool looped_install(const LoopedFolded& f, cudaStream_t stream, std::string* why);

    // Control vector (roadmap row 114): h += scale * v_l after layer l on every forward;
    // nullptr = off. Caller (Engine) invalidates captured graphs around a change: the
    // pointer and scale are kernel arguments.
    void set_control_vector(const struct ControlVectorDevice* cv, float scale);

    // Public view_tokens wrapper for external callers.
    Tensor view_hidden(int n_tokens) const { return view_tokens(hidden_, n_tokens); }
    FeatureTap feature_tap;  // exec/sae.h; feature_tap_configure() sets it
    // h_prev rows for an MTP head: the hc streams [n, hc*d] on a gated-residual model (Qwen4Exp
    // multi_hidden after the last combine, the final mixer leaves them untouched), else hidden_.
    Tensor view_mtp_hidden(int n_tokens) const {
        return hc_hidden_.data != nullptr ? view_tokens(hc_hidden_, n_tokens) : view_hidden(n_tokens);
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
    // Resolved prefill chunk (0 = unchunked): init() sizes per-forward workspaces for
    // max(chunk, 2048) rows instead of 4096 (Qwen3-14B-Q6_K: -363 MiB).
    void set_prefill_chunk(int n) noexcept { prefill_chunk_ = n; }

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

private:
    // The init-time weight-quantization pipeline (23 pre_dequant_*/
    // nvfp4_decode_* methods + the build-only StoragePlan) was extracted to
    // QuantPipeline (exec/quant_pipeline.h); GraphExecutor owns one and
    // delegates pre_dequant_weights() to it.

    // StreamingLLM (sinks + window). 0 = disabled.
    int streaming_n_sinks_ = 0;
    int streaming_window_ = 0;

    class VRAMAllocator* vram_alloc_ = nullptr;
    const Model* model_ = nullptr;
    QType compute_dtype_ = QType::F16;
    float norm_w_off_ = 0.0f;          // Gemma: 1.0 (norms use w+1 instead of w)
    void* v_norm_ones_buf_ = nullptr;  // Gemma 4: ones buffer for V-norm (no learned weight)
    bool initialized_ = false;
    int max_tokens_ = 0;
    int prefill_chunk_ = 0;  // set_prefill_chunk

    // Shared eval-side LM-head driver: applies the tier-aware LM head to
    // hidden_[0..n_rows) in batches of max_logit_tokens_, calling
    // consume(logits_view, row0, csz) per batch (softcap already applied).
    // Used by perplexity_nll_partial and greedy_argmax_all. allow_w4a4_head
    // routes NVFP4 LM heads through the NVFP4-activation tile GEMM (true
    // only for the perplexity harness); spec-decode verify passes false so
    // batch=1 output stays bit-identical to the FP16-activation GEMV.
    void for_each_lm_head_batch_(int n_rows, cudaStream_t stream, bool allow_w4a4_head,
                                 const std::function<void(const Tensor&, int, int)>& consume);
    // The LM-head driver's input: lm_rows_ (logit lens, FP16 [n x d_model]) while set, else hidden_[0..n).
    const Tensor* lm_rows_ = nullptr;
    [[nodiscard]] Tensor lm_head_rows_(int n) const;
    // FP8 per-row LM head (gemm.nvfp4_lm_head=fp8): final norm + gemv_fp8_rowscale_fp32 over h's rows
    // into lg (FP32). False = no FP8 head built; the caller keeps its own dispatch.
    [[nodiscard]] bool lm_head_fp8_(const Tensor& h, Tensor& lg, cudaStream_t stream);
    // FP8-tier head on normed rows `no` -> FP32 lg, per-token activation scales. False: not served.
    [[nodiscard]] bool lm_head_fp8_tier_(const WeightHandle& lm_h, const Tensor& no, Tensor& lg,
                                         cudaStream_t stream);
    // Inputs of lm_head_route() (exec/lm_head_route.h) for the loaded head.
    [[nodiscard]] LmHeadFacts lm_head_facts_() const;
    // The NVFP4 head the GEMVs read: the Phase-3 secondary cache entry, else the registry payload.
    [[nodiscard]] NvFP4QuantResult lm_head_nvfp4_() const;
    void finalize_logits_(Tensor& logits_out, int n, cudaStream_t stream);  // soft-cap + final-logit dump
    // Prompt logprobs (#2257): LM head for hidden_[row0, row0 + csz) into lg (FP32, vocab slabs of
    // slab_w columns, compute/prompt_logprobs_rows.h). False = no one-GEMM route, nothing written.
    [[nodiscard]] bool prompt_lm_head_chunk_(int row0, int csz, float* lg, int& slab_w, cudaStream_t stream);
    // greedy_argmax_all's per-batch pick: argmax, or a draw per row under set_verify_sampling.
    void pick_verify_rows_(const Tensor& lg, int row0, int csz, int n_rows, int32_t* d_out,
                           cudaStream_t stream);
    // Under set_verify_sampling_rows: each run of sampled rows in [row0, row0 + csz) overwrites the argmax.
    void draw_verify_row_runs_(const Tensor& lg, int row0, int csz, int n_rows, int32_t* d_out,
                               cudaStream_t stream);

    // Spec-decode verify argmax partials (lazy, grows only; freed in
    // free_buffers).
    DeviceOwned<void> verify_argmax_scratch_;
    size_t verify_argmax_scratch_sz_ = 0;
    // Spec-decode verify penalty counts: [vocab] int32 occurrence counts of
    // the shared history (lazy; freed in free_buffers).
    DeviceOwned<int32_t> verify_pen_counts_;
    int verify_pen_counts_cap_ = 0;
    // Sampled verify: device [rows x TopkRowArgs (256-aligned) | rows x SAMPLE_SCRATCH_BYTES], pinned args
    // twin.
    std::optional<VerifySampling> verify_sampling_;
    std::vector<VerifySampling> verify_rows_;  // set_verify_sampling_rows, indexed by chunk row
    VramOwned<char> verify_sample_scratch_;
    PinnedBuffer h_verify_sample_args_;
    int verify_sample_rows_cap_ = 0;
    // Coupled MTP draft draws, same layout for kDraftDrawRows rows. Allocated once, never regrown: a
    // head-pass graph bakes the pointers.
    VramOwned<char> draft_draw_scratch_;
    PinnedBuffer h_draft_draw_args_;
    [[nodiscard]] bool ensure_draft_draw_scratch_();
    // Logit columns lm_head_rows_argmax scores per row (the FP8 head's draft_vocab prefix, else the vocab).
    [[nodiscard]] int draft_rows_vocab_(const NvFP4QuantResult* draft_nvfp4, int draft_vocab) const;

    // Activation calibration collector — null unless [calibration] enabled.
    std::unique_ptr<ActivationCalibrator> calib_;

    // LoRA (issue #522)
    const LoraAdapter* lora_ = nullptr;
    DeviceOwned<void> lora_scratch_;  // fp32[kLoraRowsMax*max_rank] + fp16[max_tokens*max_rank]
    // exec/looped_device.h; null = no loop. shared_ptr: deleter bound at creation, the type stays incomplete
    // here.
    std::shared_ptr<LoopedDevice> looped_;
    // Looped hooks before executed layer `layer`: anchor save, pass entry, cross-pass mixer, LoopCD.
    void looped_before_layer_(int layer, int n, cudaStream_t stream);
    size_t lora_scratch_sz_ = 0;
    void lora_delta_(const LoraWeights& w, const void* x, void* y, int n, cudaStream_t stream);
    // The active adapter's (layer, p) delta into y; no-op without an adapter or that pair.
    void lora_on_(int layer, LoraProj p, const void* x, void* y, int n, cudaStream_t stream);
    void wire_inkling_lora_();  // InklingRuntime::lora = the active adapter + its scratch planes
    const ControlVectorDevice* cvec_ = nullptr;
    float cvec_scale_ = 0.0f;
    void control_vector_add_(int layer, int n, cudaStream_t stream);
    std::vector<int> lens_rows_;  // logit lens: rows stashed per layer, [layer x rows x d_model] FP16
    int lens_layers_ = 0;         // layers stashed since set_lens_rows
    VramOwned<char> lens_scratch_;
    size_t lens_scratch_bytes_ = 0;
    void post_layer_taps_(int layer, int n, cudaStream_t stream);  // logit lens rows + feature_tap
    const SaeDevice* sae_ = nullptr;
    std::vector<SaeRowSpec> sae_rows_;
    int sae_n_readout_ = 0;
    bool sae_ran_ = false;
    std::vector<int32_t> sae_h_int_;  // host mirror of sae_idx_: rows | readout slot | clamp offsets | ids
    std::vector<float> sae_h_vals_;
    VramOwned<float> sae_x_, sae_acts_, sae_vals_, sae_out_;  // out: [readout, width] acts, then err pairs
    VramOwned<int32_t> sae_idx_;
    void sae_apply_(int n, cudaStream_t stream);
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
    // Every GemmContext of this forward: cur_mode_ plus the model's force_mmvq (audit D-7).
    [[nodiscard]] GemmContext gemm_ctx_(cudaStream_t stream, bool verify_small_m_routes = true) const;
    // Captured verify rows on the small-M block: only above kSpecVerifyA16MaxRows.
    [[nodiscard]] static bool verify_smallm_rows_(const GemmMode& mode, int M) {
        return mode.verify_smallm && M > kSpecVerifyA16MaxRows;
    }
    // Fewest rows on the FP8 x FP8 route: 1 on a one-row decode step under gemm.fp8_smallm_m1, else 2.
    int fp8x8_min_rows_ = 2;
    bool cur_per_row_lm_ = false;  // set by forward_logits, per-row Q8_1 LM head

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
    Tensor hc_mixed_;   // [max_tokens, d] FP16, the block input kept for out = h - mixed
    // I5: the allocations behind the six hc_* tensors, in that order.
    std::array<DeviceOwned<void>, 6> hc_buf_;
    // Qwen4Exp PLE (executor_ple.cpp): pinned staging for the gathered n-gram rows, the
    // n-gram id scratch. Sequence state (conv rows) is the SSM slab tail per slot.
    PinnedBuffer ple_host_;
    PinnedBuffer ple_readback_;  // token ids + first position of the chunk, D2H per forward
    Tensor ple_emb_dev_;         // [max_tokens, d] FP16, the gathered rows on the device
    DeviceOwned<void> ple_emb_buf_;  // I5: the allocation behind ple_emb_dev_
    std::vector<int64_t> ple_ids_;
    std::vector<int32_t> ple_step_ctx_;
    CudaEvent ple_h2d_done_;
    GemmaPliState gpli_;  // Gemma-4 E-variant PLE scratch + KV-share rows (exec/gemma_pli_state.h)
    // Qwen4Exp QSA indexer (executor_qsa.cpp): per QSA layer the raw index keys [ctx, 128]
    // and block keys [ctx/ratio, 128] of the ONE sequence; token-sized GEMM/query buffers;
    // selection lists and a scratch paged K/V for qsa_rows_ query rows.
    struct QsaLayerState {
        void* raw_keys = nullptr;
        void* block_keys = nullptr;
    };
    std::vector<QsaLayerState> qsa_layers_;
    std::vector<DeviceOwned<void>> qsa_store_;  // I5: owns every QSA buffer below, the members are views
    Tensor qsa_qk_, qsa_q_;  // [max_tokens, (nh+1)*128], [max_tokens, nh*128] FP16
    float* qsa_scores_ = nullptr;
    int32_t* qsa_sel_tokens_ = nullptr;
    int32_t* qsa_sel_count_ = nullptr;
    int32_t* qsa_scratch_bt_ = nullptr;
    int32_t* qsa_scratch_ctx_ = nullptr;
    void* qsa_k_scratch_ = nullptr;
    void* qsa_v_scratch_ = nullptr;
    int qsa_max_ctx_ = 0, qsa_nb_max_ = 0, qsa_rows_ = 0, qsa_blocks_per_row_ = 0;
    int qsa_valid_ = 0;        // raw keys valid for positions [0, qsa_valid_) (prefill bookkeeping)
    bool qsa_seq_ok_ = true;   // false: this sequence runs dense (resumed prefix, no keys)
    Tensor logits_;    // [max_logit_tokens, vocab_size]

    // FP32 residual accumulator for post-norm architectures (Gemma-3):
    // prevents FP16 overflow in the residual stream over many layers. FP32 is
    // the "true" hidden state; FP16 hidden_ is only RMSNorm input (scale-
    // invariant, so clamping is safe). nullptr for pre-norm models.
    DeviceOwned<void> fp32_accum_buf_;
    Tensor fp32_hidden_;  // [max_tokens, d_model] FP32 — true hidden state

    // Shared/persistent workspace buffers + per-phase sizes live in ws_. The
    // phase tensors below are views carved by GraphExecutor's
    // configure_*_workspace methods (slicing ws_.shared()); the hot path reads them as members.

    // Attention phase tensors (views into the shared workspace, set by configure_attn_workspace)
    Tensor q_;         // [max_tokens, n_heads * head_dim]
    Tensor k_;         // [max_tokens, n_kv_heads * head_dim]
    Tensor v_;         // [max_tokens, n_kv_heads * head_dim]
    Tensor attn_out_;  // [max_tokens, n_heads * head_dim]
    Tensor proj_out_;  // [max_tokens, d_model]

    // cuBLAS attention S-matrix workspace (separately allocated, not part of shared workspace).
    // [n_heads, max_tokens, max_tokens] FP16 — used only during prefill.
    DeviceOwned<void> attn_scores_buf_;
    size_t attn_scores_buf_size_ = 0;
    Tensor attn_scores_;  // 3D tensor view into attn_scores_buf_

    // Persistent K/V scratch for the graph-captured verify chunk (#847),
    // sized by ensure_chunk_capture_scratch. chunk_capture_ctx_ is the
    // ctx_capacity the buffers cover (0 = unallocated).
    StableSpan<half> chunk_capture_k_;
    StableSpan<half> chunk_capture_v_;
    int chunk_capture_ctx_ = 0;
    // Lazy engine arena: ensure_chunk_capture_scratch only checks the room; the pair of
    // chunk_capture_bytes_ each is taken by take_chunk_capture_scratch_ at the first captured chunk.
    size_t chunk_capture_bytes_ = 0;
    [[nodiscard]] bool take_chunk_capture_scratch_();

    // Persistent K/V gather scratch for the EAGER chunked path. Spec-verify
    // re-enters that path per layer per verify step; per-call
    // cudaMallocAsync/FreeAsync cost ~140 alloc pairs per verify on hybrids
    // (#847). Grow-only, reused across layers (stream-ordered use).
    DeviceOwned<half> chunk_eager_k_;
    DeviceOwned<half> chunk_eager_v_;
    size_t chunk_eager_bytes_ = 0;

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
                                 // built; sized only for has_gdn_ models.

    GdnWorkspace gdn_ws_;  // GDN scan / alpha-beta workspaces and their log flags (gdn_workspace.h)
    bool attn_m1_qkv_logged_ = false;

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
    size_t ssm_pool_bytes_ = 0;  // VRAMBudget::ssm_footprint_bytes: lazy state slots, committed while serving
    size_t library_reserve_pending_ = 0;  // VRAMBudget::library_reserve_bytes: claimed on the first forward
    [[nodiscard]] size_t expert_cache_full_bytes_(size_t slot_raw) const;
    [[nodiscard]] std::vector<bool> host_expert_layers_() const;
    [[nodiscard]] size_t expert_cache_ctx_slack_bytes_() const;
    [[nodiscard]] size_t expert_cache_free_slack_bytes_() const;
    [[nodiscard]] size_t kv_bytes_per_token_() const;
    struct ShexpOverlap {
        CudaStream stream;
        CudaEvent fork;
        CudaEvent join;
        DeviceOwned<char> buf;  // gate | up | act ([eff] each) | down ([d]), compute dtype
        int eff = 0;
        int d = 0;
        bool pending = false;  // forked, phase 8 has not joined yet
    } shexp_overlap_;
    // Expert gather overlap: the miss gather on its own stream, the hit GEMVs beside it.
    struct GatherOverlap {
        CudaStream stream;
        CudaEvent resolved;
        CudaEvent gathered;
        // Expert prefetch: predict + prefetch resolve on pf_stream, the prefetch gather on `stream`.
        CudaStream pf_stream;
        CudaEvent pf_fork, pf_read, pf_ready, pf_gathered;
        int pf_layer = -1;  // layer whose prefetch is in flight
        VramOwned<char> pf_x;  // [d_model] FP16, hc-norm router input (Qwen4Exp)
    } gather_overlap_;

    // Pre-allocated dequant scratch for the gemm_nvfp4 fallback (M>1 only): a view of the
    // engine-persistent arena (freed wholesale) or a private allocation (arena closed or short).
    // Set up by allocate_nvfp4_dequant_workspace(); nvfp4_dequant_ws_ hands it to gemm_nvfp4 per
    // call (qscratch_.nvfp4_dequant, audit D-9). Lets the fallback run inside CUDA stream capture.
    ViewOrOwned<void> nvfp4_dequant_ws_buf_;
    size_t nvfp4_dequant_ws_size_ = 0;
    // Lazy engine arena: the workspace is taken at the first fallback that needs it
    // (nvfp4_dequant_ws_.provide); until then the buffer is null and the size is set.
    bool nvfp4_dequant_ws_deferred_ = false;
    Nvfp4DequantWorkspace nvfp4_dequant_ws_;
    static void* provide_nvfp4_dequant_ws_(void* self);
    [[nodiscard]] bool acquire_nvfp4_dequant_ws_(size_t covered_bytes);
    void release_nvfp4_dequant_ws_();

    // MLA persistent QKV scratch, pre-allocated once (sized for max_tokens) so
    // the materialized two-step KV projection never calls cudaMallocAsync
    // inside the CUDA-graph-captured decode region (capture rejects
    // stream-ordered alloc/free -> silent eager fallback + degeneration).
    StableSpan<half> mla_kv_a_buf_;    // [max_tokens, kv_lora_rank + qk_rope_head_dim]
    StableSpan<half> mla_latent_buf_;  // [max_tokens, kv_lora_rank]
    StableSpan<half> mla_k_rope_buf_;  // [max_tokens, qk_rope_head_dim]
    StableSpan<half> mla_kv_b_buf_;    // [max_tokens, n_heads*(qk_nope_head_dim+v_head_dim)]
    StableSpan<half> mla_q_a_buf_;     // [max_tokens, q_lora_rank], q_lora models only
    StableSpan<half> par_in_buf_;      // [max_tokens, d_model] FP16, parallel_block only: layer input
    StableSpan<half> par_attn_buf_;    // [max_tokens, d_model] FP16, parallel_block only: input + attn

    // MLA absorbed-decode latent KV cache (opt-in attention.mla_absorb).
    // Per-layer slice [max_seq, kv_lora_rank+qk_rope_head_dim] FP16: cols
    // [0:kv_lora_rank] = RMSNorm'd latent, rest = post-RoPE decoupled key.
    // Allocated only when mla_absorb is set, model is_mla(), every layer's kv_b_proj is FP16. Single-sequence
    // only.
    StableSpan<half> mla_absorb_cache_;       // [n_layers, max_seq, kv_lora+rope]
    StableSpan<float> mla_absorb_scores_;     // [n_heads, max_seq] decode scratch
    size_t mla_absorb_layer_stride_ = 0;      // halfs per layer = max_seq*(kv_lora+rope)
    int mla_absorb_max_seq_ = 0;
    // The MLA QKV quartet is the one T2 tenant with no null-tolerant consumer, so
    // an arena that cannot serve it fails the load instead of handing out a
    // pointer the KV projection will dereference (A7 step 4b.2, I6).
    bool mla_scratch_unservable_ = false;

    // Set when allocate_nvfp4_dequant_workspace() could NOT pre-allocate the
    // M>1 dequant scratch (weight exceeds the cap, or alloc failed). The
    // fallback then lazy-cudaMallocs, illegal inside CUDA graph capture; the
    // scheduler reads this to skip prefill-graph capture.
    bool nvfp4_dequant_uncapturable_ = false;

public:
    [[nodiscard]] bool nvfp4_dequant_uncapturable() const { return nvfp4_dequant_uncapturable_; }

    // True when MoE prefill will run the legacy host-args fallback (no grouped
    // NVFP4 workspace, e.g. GGUF Q*_K MoE). That path reads routing on
    // the host (D2H+sync) and throws under active capture, so the scheduler
    // must not attempt prefill-graph capture at all (#874).
    [[nodiscard]] bool moe_prefill_uncapturable() const;

    // F16 experts (BF16 checkpoints): every M > 1 MoE forward, batched decode included, runs the
    // host-args legacy path, so decode graphs for 2+ sequences are never attempted (B-170).
    [[nodiscard]] bool moe_batch_decode_uncapturable() const;

private:
    // Init-time weight-quantization pipeline (D2 extraction). Owns the build-only
    // StoragePlan; fills the long-lived caches below by reference in build().
    QuantPipeline quant_pipeline_;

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

    // SfAtom NVFP4 LM head for the batched-decode (n>1) tile GEMM (#2937). Borrows
    // the FP4 data from the NVFP4 decode cache; owns only the SfAtom scales.
    // Built by build_lm_head_sfatom_() when serving; freed in the destructor.
    NvFP4SfAtomCacheEntry lm_head_sfatom_;  // SfAtom owned, or a view of the prefill cache entry
    bool lm_head_sfatom_ready_ = false;

    // Pre-allocated sampling result buffers (avoids cudaMalloc/cudaFree per token).
    void apply_row_filters_(float* lp, int vocab, const InferenceState& state, cudaStream_t stream);
    // nullptr only for an empty list; alloc or upload failure throws (#2313).
    const int32_t* banned_cache_(const InferenceState& state, cudaStream_t stream);
    // Flushes return the args-upload or launch status; != cudaSuccess = those rows
    // hold stale tokens (#2310, #2313).
    [[nodiscard]] cudaError_t flush_pending_topk_rows_(cudaStream_t stream);
    // Row-batched top-k/top-p staging: sample_single_from_logits_async stashes
    // eligible rows here instead of launching; collect_sampled_tokens uploads
    // args (one pinned H2D) and fires ONE partial + ONE finalize launch for
    // the whole batch. Greedy rows launch immediately.
    PinnedBuffer h_row_args_;            // pinned, 2 x sample_slots_ entries (parity halves, T5b)
    StableSpan<TopkRowArgs> d_row_args_;  // device mirror (same layout)
    int n_pending_topk_rows_ = 0;
    int pending_topk_max_k_ = 0;
    int pending_topk_vocab_ = 0;
    // Greedy + penalty row staging, same stash/flush contract as top-k above.
    // Flush order in the collectors is penalties -> greedy -> top-k, preserving
    // each row's own penalties-before-sampler order on the single stream.
    [[nodiscard]] cudaError_t flush_pending_greedy_rows_(cudaStream_t stream);
    [[nodiscard]] cudaError_t flush_pending_penalty_rows_(cudaStream_t stream);
    PinnedBuffer h_greedy_args_;              // pinned, 2 x sample_slots_ (parity halves)
    StableSpan<GreedyRowArgs> d_greedy_args_;  // device mirror
    int n_pending_greedy_rows_ = 0;
    PinnedBuffer h_pen_args_;                 // pinned, 2 x sample_slots_ (parity halves)
    StableSpan<PenaltyRowArgs> d_pen_args_;   // device mirror
    int n_pending_pen_rows_ = 0;
    int pending_sample_vocab_ = 0;
    // Static banned-token list cache (see apply_row_filters_): one device copy
    // PER list, keyed on host pointer + count, freed in free_buffers. The
    // penalty stash keeps a row's pointer until the flush, so two lists in one
    // step (stop mask on a thinking row, plain bans on a closed one) must not
    // share a buffer: a closed row then read the mask and never sampled EOS (#2019).
    struct BannedCacheEntry {
        const int32_t* src = nullptr;
        int n = 0;
        DeviceOwned<int32_t> d;
        size_t cap = 0;
    };
    static constexpr int kBannedCacheEntries = 4;
    BannedCacheEntry banned_cache_entries_[kBannedCacheEntries];
    int banned_cache_next_ = 0;
    StableSpan<int32_t> d_sample_result_;  // device buffer for argmax/sample kernel output
                                           // (2 x sample_slots_ x SAMPLE_SCRATCH_BYTES parity
                                           // halves; slot 0 of parity 0 = single-seq)
    PinnedBuffer h_sample_pinned_;        // async D2H sample result staging (T5b)
                                          // (2 x sample_slots_ int32s, parity halves)
    int sample_slots_ = 0;                // batched sampling slots per parity set (= max_batch_size)
    int sample_parity_ = 0;               // active parity half for async enqueue/flush/gather
    CudaEvent sample_gather_evt_[2];  // per-parity gather-done events

    // Pinned host buffer for logprobs extraction (D2H copy of logits)
    PinnedBuffer h_logits_pinned_;      // [vocab_size] pinned host memory (T5b)
    int h_logits_pinned_size_ = 0;      // vocab_size used for allocation

    // --- Layer index mappings ---

    // Mapping from global layer index to SSM layer index (for SSMState access)
    std::vector<int> ssm_layer_map_;  // ssm_layer_map_[global_idx] = ssm_idx, or -1

    // Mapping from global layer index to KV cache layer index (for attention layers only)
    std::vector<int> kv_layer_map_;  // kv_layer_map_[global_idx] = kv_idx, or -1

    // Per-KV-layer FP8 scales for online calibration.
    // Scale = absmax / 448.0; used as inv_scale = 1/scale for write, scale for read.
    std::vector<Fp8KvScalePair> kv_scales_;  // [n_kv_layers] per-layer FP8 K and V scale
    std::vector<bool> kv_calibrated_;  // [n_kv_layers] whether scale has been calibrated
    bool kv_scales_static_ = false;    // set_static_kv_scales: reset_kv_calibration keeps them
    bool kv_cal_collect_ = false;      // begin_kv_scale_calibration: record amax, no floor
    std::vector<float> kv_cal_amax_;   // [2 * n_kv_layers] K, V absmax per layer
    std::vector<uint32_t> kv_cal_hist_;  // [2 * n_kv_layers * kFp8KvHistBins] K, V exponent histograms
    uint64_t kv_calib_gen_ = 0;

    // YaRN correction dimension boundaries [2], precomputed at init.
    // yarn_corr_dims_[0] = start (full interpolation below), yarn_corr_dims_[1] = end (full extrapolation
    // above)
    float yarn_corr_dims_[2] = {0.0f, 0.0f};

    // LongRoPE pre-computed inverse frequencies (device memory)
    DeviceOwned<float> longrope_short_freqs_;  // [rope_pairs] device
    DeviceOwned<float> longrope_long_freqs_;   // [rope_pairs] device
    int longrope_orig_max_pos_ = 0;
    int longrope_n_pairs_ = 0;

    // --- Model feature flags (set during init for workspace computation) ---
    bool has_moe_ = false;
    bool has_ssm_ = false;
    bool has_gdn_ = false;
    bool has_dense_ffn_ = false;

    // Max expert FFN hidden dim from actual packed tensor shapes (may differ from cfg.expert_d_ff)
    int max_expert_eff_ = 0;

    // Columns of the SSM z buffer, which the attention output gate borrows
    // (exec_ssm_z_cols). Cached at init: configure_ssm_workspace() runs on every
    // recurrent layer of every forward, and computing it scans all layers.
    int ssm_z_cols_ = 0;

    // --- Layer offload manager (non-owning, set by engine) ---
    LayerOffloadManager* offload_mgr_ = nullptr;

    // --- Per-Engine RuntimeConfig (Phase 5 Track D, non-owning) ---
    // Engine wires this via set_dispatch_policy() during Engine::init.
    // Replaces RuntimeConfig::current() inside GraphExecutor::* methods.
    const DispatchPolicy* dispatch_policy_ = nullptr;

    // The shared/persistent scratch arena (allocate_*_workspace,
    // compute_shared_sizes, workspace_estimate, resize_workspace) moved into Workspace
    // (exec/workspace.h); GraphExecutor owns ws_ and delegates. The four
    // per-phase carvers stay here: they write GraphExecutor's activation-tensor
    // members by slicing the shared buffer, so they belong on GraphExecutor.
    void configure_attn_workspace(int max_tokens);
    void configure_ffn_workspace(int max_tokens);
    void configure_moe_workspace(int max_tokens);
    void configure_ssm_workspace(int max_tokens);

    void allocate_auxiliary_buffers(
        bool skip_batch_dequant = false);  // dequant scratch, MoE staging, routing buffers
    void allocate_sparse_prefill_scratch_();  // executor_sparse_prefill.cpp
    // Past KV a continuation chunk attends to: the selected compacted table and its token count,
    // or the dense table and q_offset (attention.sparse_prefill_topk_tokens off or not engaged).
    struct SparsePrefillPast {
        const int* table;
        int past;
    };
    SparsePrefillPast sparse_prefill_pick_(const half* q, int n, KVCache* cache, int kv_layer,
                                           const int* table, int q_offset, int nh, int nkv, int hd,
                                           bool cap_replay, int sliding_window, const void* sinks,
                                           cudaStream_t stream);
    void free_buffers();
    [[nodiscard]] bool init_rope_tables_(const ModelConfig& cfg);        // YaRN dims, LongRoPE freqs
    void init_expert_dims_(const Model& model, const ModelConfig& cfg);  // max_expert_eff_

    // Per-layer helpers
    void run_attention(int layer, const InferenceState& state, cudaStream_t stream);
    void run_ffn(int layer, cudaStream_t stream);
    // Per-call phases of run_attention / run_ffn / run_gdn: friends, not members (class-size gate).
    friend struct AttnLayerPass;
    friend struct FfnLayerPass;
    friend struct GdnLayerPass;
    void run_moe_ffn(int layer, cudaStream_t stream);

    // 5.1.3.d transitional: route M>1 prefill through WeightHandle dispatch
    // (tier-aware, no raw-data deref), M=1 decode through legacy dispatch
    // (dp4a on original quant is fastest). Caller passes both the TensorID
    void gemm_via_handle_(TensorID id, const Tensor& input,
                          Tensor& output, const GemmContext& ctx);
    // The ladder itself: every exit returns the DensePath it ran (dispatch_record::set_dense).
    DensePath gemm_via_handle_(const WeightHandle& h, const Tensor& input, Tensor& output,
                               const GemmContext& ctx);
    // FP16 input -> qscratch_.fp8_act for an FP8-tier weight: the weight's static input scale
    // (gemm.fp8_static_act_scale), else per-token dynamic scales; a row never depends on its neighbours.
    // Null = no scratch.
    Fp8ActScale quantize_act_fp8_(const WeightHandle& hw, const Tensor& input, cudaStream_t stream);
    // M>1 GEMM on an FP8-tier weight: FP8 x FP8 cuBLASLt, else (native) FP16 dequant scratch.
    void gemm_fp8_prefill_(const WeightHandle& h, const FP8CacheEntry& e, const Tensor& input, Tensor& output,
                           const GemmContext& ctx);
    // out = as * *w_scale * a8 w8^T + beta out, E4M3 operands: own small-M / tile, else cuBLASLt (scalar a
    // only). Returns the exit it took.
    DensePath gemm_fp8x8_(const Tensor& a8, const Tensor& w8, Tensor& out, float beta, Fp8ActScale a,
                          const float* w_scale, const GemmMode& mode, cudaStream_t stream);
    // 2-3 FP8 weights on one FP8 activation, beta 0 (q|k|v, gate|up): one small-M launch on decode rows,
    // else gemm_fp8x8_ per weight. ids/w8/out/w_scale arrays of `count`; records each id's exit.
    void gemm_fp8x8_multi_(const TensorID* ids, const Tensor& a8, const Tensor* w8, Tensor* const* out,
                           const float* const* w_scale, int count, Fp8ActScale a, const GemmMode& mode,
                           cudaStream_t stream);
    // dispatch_record::set_dense_each under each weight's own kind; an invalid id records nothing.
    void record_dense_(std::initializer_list<TensorID> ids, DensePath p) const;
    // Records `ids` under `p` when ok; returns ok (a sibling launch that may decline).
    [[nodiscard]] bool record_dense_if_(bool ok, const TensorID* ids, int n, DensePath p) const;
    // --gpu-layers: ensure_layer + prefetch / release_layer around layer i. Streamed layers rebind
    // handle.source_data to the matmul's current data (slot, then host): gemm_via_handle_ reads it.
    void offload_enter_(int layer, int n_layers, cudaStream_t stream);
    void offload_leave_(int layer, cudaStream_t stream);
    void rebind_streamed_sources_(int layer);
    // Source freed in Phase 4b: rebuild from a copy (executor_gemm_dispatch.cu).
    void released_source_gemm_(const WeightHandle& h, const Tensor& input, Tensor& output, const GemmContext& ctx);
    // Sibling-pair small-M dispatch: two weights consuming the SAME input,
    // both routing to the smallm v2 kernel, run as one launch
    // (gemm_nvfp4_smallm_v2_pair_a4). False (and no-op) when either weight
    // would not take that route; caller then issues the two separate calls it would have anyway.
    [[nodiscard]] bool try_smallm_pair_dispatch_(TensorID id_a, TensorID id_b, const Tensor& input,
                                   Tensor& out_a, Tensor& out_b, const GemmContext& ctx);
    // Batched-decode GDN alpha+beta projections in one narrow FP16 launch
    // False and no-op when a weight is not
    // FP16-resident or a shape doesn't fit; caller then issues its two calls.
    [[nodiscard]] bool try_gdn_alpha_beta_narrow_(TensorID alpha_id, TensorID beta_id, const Tensor& input, Tensor& alpha_out,
                                    Tensor& beta_out, cudaStream_t stream);
    GemmContext gdn_q8_reuse_ctx_(int layer, const Tensor& no, const GemmContext& ctx) const;
    // The NVFP4 view gemm_via_handle_ would hand the M=1 decode GEMV for this
    // weight (decode tier NVFP4_LINEAR in wcache_.nvfp4, or native NVFP4_SFATOM via
    // its source bytes). false = that dispatch would not take the GEMV.
    [[nodiscard]] bool nvfp4_decode_weight_(TensorID id, NvFP4QuantResult& out) const;
    // FP8 bytes gemm_via_handle_ would hand gemv_fp8 at M=1 (decode tier FP8 in wcache_.fp8).
    [[nodiscard]] bool fp8_decode_weight_(TensorID id, Fp8M1Weight& out) const;
    // M=1 GDN input on FP8 in/gate + FP16 alpha/beta reading a folded norm row (one launch,
    // no rmsnorm). Same decline contract and output layout as try_gdn_input_fused_m1_.
    [[nodiscard]] bool try_gdn_input_fp8_fold_m1_(const TransformerLayer& ly, const Tensor& input,
                                                  Tensor& proj, Tensor& gate_out, int n_heads,
                                                  const GemmMode& mode, cudaStream_t stream,
                                                  const NvFP4NormFoldIn& fold);
    // M=1 GDN launch fusion : in_proj+gate+alpha+beta in one
    // GEMV; out-proj adds the residual in its epilogue. False and no-op when a
    // weight/shape doesn't fit. alpha/beta land in ssm_dt_buf_ (alpha at 0,
    // beta at the 256-byte-aligned offset) for the scan to read.
    [[nodiscard]] bool try_gdn_input_fused_m1_(const TransformerLayer& ly, const Tensor& input, Tensor& proj,
                                               Tensor& gate_out, int n_heads, const GemmMode& mode,
                                               cudaStream_t stream, const NvFP4NormFoldIn& fold);
    // M=1 GGUF twin: the dp4a-routed ones of in_proj / gate / alpha+beta in one gemv_dp4a_multi
    // launch on one q8_1 quantize. Returns the kGdnDp4a* bits written (alpha/beta as above); 0 = no launch.
    enum : int { kGdnDp4aIn = 1, kGdnDp4aGate = 2, kGdnDp4aAb = 4, kGdnGateDone = 8, kGdnM1Fused = 16 };
    [[nodiscard]] int try_gdn_input_dp4a_m1_(const TransformerLayer& ly, const Tensor& input, Tensor& proj,
                                             Tensor& gate_out, int n_heads, const GemmContext& ctx,
                                             cudaStream_t stream);
    // run_gdn step 2 without the load-time pack: proj, early gate, (M=1 fused) alpha/beta. Returns kGdnDp4a*
    // | kGdnGateDone (gate written) | kGdnM1Fused (the NVFP4 4-way GEMV ran).
    int gdn_unpacked_input_(const TransformerLayer& ly, const Tensor& h, Tensor& no, Tensor& proj, int inner,
                            int n_heads, float eps, const NvFP4NormFoldIn& in_fold, const GemmContext& ctx,
                            cudaStream_t stream);
    // GGUF blocks of a weight whose M=1 GEMV is the dp4a source kernel (tier FP16/Undefined, no NVFP4/FP8
    // copy).
    [[nodiscard]] const void* dp4a_m1_source_(TensorID id, int64_t N, int64_t K, QType& qtype) const;
    // All n weights dp4a-routed: one q8_1 quantize of `input` + one gemv_dp4a_multi; false = nothing
    // launched.
    [[nodiscard]] bool dp4a_multi_m1_(const TensorID* ids, Tensor* const* outs, int n, const Tensor& input,
                                      const GemmContext& ctx, cudaStream_t stream);
    [[nodiscard]] bool gdn_out_residual_m1_ok_(const TransformerLayer& ly, int n, const Tensor& h,
                                               const GemmMode& mode) const;
    void gdn_out_residual_m1_(int layer, const TransformerLayer& ly, const Tensor& y, Tensor& h, cudaStream_t stream);
    // M=1 attention q|k|v in one NVFP4 GEMV launch on gated-attention models
    // (the ungated nvfp4_qkv path already does this). Same decline contract.
    [[nodiscard]] bool try_attn_qkv_fused_m1_(const TransformerLayer& ly, const Tensor& input, Tensor& q_out,
                                              Tensor& k_out, Tensor& v_out, const GemmMode& mode,
                                              cudaStream_t stream, const NvFP4NormFoldIn& fold);
    // gemm.i8_attn_proj decode rows: q|k|v (q|k on a K=V layer) in one gemv_i8b32_multi_f16 launch when
    // every present projection has an I8B32 copy. False = nothing launched.
    [[nodiscard]] bool try_i8b32_qkv_(const TransformerLayer& ly, const Tensor& input, Tensor& q_out,
                                      Tensor& k_out, Tensor& v_out, const GemmContext& ctx);
    // General form: 2..3 weights on one input (attention q|k|v adds the
    // striped k/v shapes to q's single-stripe wave). Outputs must have row
    // stride N.
    [[nodiscard]] bool try_smallm_multi_dispatch_(const TensorID* ids, Tensor* const* outs, int count, const Tensor& input,
                                    const GemmContext& ctx);
    // True when an M>1 dispatch of `id` is guaranteed to take the NVFP4
    // tile prefill block (which quantizes input into shared activation
    // scratch). Gates the act-quant-hint dedupe at QKV/gate-up call sites;
    // must be CONSERVATIVE: false negative just re-quantizes, false positive skips with stale scratch.
    [[nodiscard]] bool prefill_routes_nvfp4_sfatom_(TensorID id, int M, const GemmMode& mode) const;
    // MoE forward-pass phase helpers. The per-call locals live in the
    // MoeFfnContext struct declared just above the GraphExecutor class.
    void moe_ffn_phase1_setup_();
    void moe_ffn_phase2_state_and_norm_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    void moe_ffn_phase3_route_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    void moe_ffn_phase7_scatter_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    // [calibration]: pooled expert-input statistic plus one down-input statistic per expert.
    void calibrate_moe_experts_(int layer, cudaStream_t stream, const MoeFfnContext& ctx);
    void moe_ffn_phase8_post_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    // Phase 2 on the FP32 residual: take fp32_post_attn_fused_'s r + no (true = done), and the
    // pre-norm from fp32_hidden_ (skipped when prenormed) + the n == 1 Q8_1 copy for dp4a.
    [[nodiscard]] bool moe_take_prenorm_(const Tensor& norm_w, MoeFfnContext& ctx);
    void moe_fp32_prenorm_(const Tensor& norm_w, MoeFfnContext& ctx, bool prenormed, cudaStream_t stream);
    // Gemma-4 FP16 router input (scatter_out scratch); skipped when fp32_post_attn_fused_ wrote it.
    Tensor moe_router_in_fp16_(const TransformerLayer& ly, const MoeFfnContext& ctx, cudaStream_t stream);
    // Phase 8 without fp32_tail_fused_: sanitize, branch post-norms, shared FFN, residual.
    void moe_ffn_phase8_unfused_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    // NVFP4→FP16 batch dequant fallback (when the grouped NVFP4
    // GEMM can't fire). Predicate is checked internally; returns true if the
    // path ran.
    [[nodiscard]] bool try_run_moe_nvfp4_dequant_batch_prefill_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    // Legacy MoE prefill path (D2H-sync + serial / batched-dequant /
    // pre-cached-FP16 dispatch). Unconditional — caller selects when no
    // other path matched.
    void run_moe_legacy_fallback_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    // Own grouped NVFP4 GEMM MoE prefill (device-args / smallM / legacy host-args
    // sub-variants). Predicate is checked
    // internally; returns true if the path ran.
    [[nodiscard]] bool try_run_moe_grouped_nvfp4_prefill_(int layer, cudaStream_t stream, MoeFfnContext& ctx);
    // Cheap precondition mirror for the device-args fast path, read upstream
    // of moe_gather to skip the gather when the path is guaranteed to fire (it
    // reads ctx.no via sorted_token_ids and doesn't need the gathered
    // intermediate). A mismatch costs at most one wasted gather, never wrong output.
    [[nodiscard]] bool moe_grouped_will_use_device_args_(int layer, const MoeFfnContext& ctx) const;
    [[nodiscard]] bool moe_skip_gather_(int layer, const MoeFfnContext& ctx) const;
    // Optional shared expert (parallel dense FFN), called from run_moe_ffn
    // after routed experts wrote into h. Reads `no` (post-norm), adds its
    // result into `h` via elementwise_add. No-op when ly.w_up_shared is null
    // or the runtime opt-out is set.
    void run_shared_expert_ffn(int layer, cudaStream_t stream, int n, int d,
                               float eps, const Tensor& no, Tensor& h);
    // Shared expert up to its gated down output in the given [n, eff] / [n, d] scratch, no add.
    Tensor shared_expert_core_(int layer, cudaStream_t stream, int n, int d, float eps, const Tensor& no,
                               void* gate_buf, void* up_buf, void* act_buf, void* down_buf, bool raw = false);
    // Shared-expert overlap (executor_forward_moe_nvfp4_host.cu): fork runs the shared expert
    // on shexp_overlap_.stream; join waits for it and does the add. False = not forked.
    void init_shexp_overlap_();
    void free_shexp_overlap_();
    void init_gather_overlap_();  // expert gather overlap, expert prefetch
    // Layer + 1's routing from layer's MoE input x (Qwen4Exp with the hc-norm router input: the hc
    // streams normed for layer + 1); true = its prefetch resolve runs on pf_stream.
    [[nodiscard]] bool predict_next_experts_(int layer, const void* x, cudaStream_t stream);
    void join_expert_prefetch_(cudaStream_t stream);  // waits for an unconsumed prefetch
    [[nodiscard]] bool fork_shared_expert_(int layer, cudaStream_t stream, int d, const Tensor& no);
    [[nodiscard]] bool join_shared_expert_(cudaStream_t stream, int n, int d, Tensor& h);
    // MoE decode fast-path (n=1, device-resident packed experts): dispatches
    // all top_k experts in a single kernel per projection (NVFP4 and dp4a/FP16
    // sub-paths handled internally). Sets residual_fused=true when the
    // weighted sum fused the residual add (no shared expert active).
    void run_moe_decode_fast(const MoeDecodeFastArgs& a);
    // Device expert cache staging of n_rows rows; true = the gather runs on gather_overlap_.stream and
    // the GEMVs of entries that missed wait on gather_overlap_.gathered (moe_.entry_miss() flags them).
    [[nodiscard]] bool stage_dev_experts_(int layer, const int32_t* expert_indices, int top_k, int n_rows,
                                          bool non_gated_experts, size_t* ms_off, const void* x,
                                          cudaStream_t stream);
    // Top-k of the router logits; a softmax decode row bound for stage_dev_experts_ launches nothing:
    // the resolve kernel routes it (pending_route_, consumed there).
    void run_topk_or_defer_(int layer, const Tensor& logits, int top_k, bool sigmoid, bool normalize,
                            const void* score_bias, MoeGroupLimit grp, bool decode_fast,
                            MoeRoutingOwned& routing, cudaStream_t stream);
    [[nodiscard]] bool defer_topk_to_resolve_(int layer, const Tensor& logits, int top_k, bool sigmoid,
                                              const void* score_bias, MoeGroupLimit grp, bool decode_fast);
    DevRouteTopk pending_route_{};
    // Decode step for a layer whose NVFP4 experts live on host: stages the routed experts of n_rows
    // rows (n_rows > 1: device expert cache only) into the LRU cache's slot pool, runs fused NVFP4 GEMVs
    // against it. Called only when run_moe_decode_fast's dispatch predicate
    // (nvfp4_expert_offload.h) confirms every precondition holds.
    void run_moe_decode_nvfp4_host(const MoeDecodeNvfp4HostArgs& a);
    // Host-resident NVFP4 experts, 2..kHostDecodeRowsMax rows: one resolve + gather + GEMV set for all
    // rows on the device expert cache, else each row through the n == 1 path
    // (executor_forward_moe_nvfp4_host.cu).
    [[nodiscard]] bool host_decode_rows_ok_(int layer, int n, int top_k) const;
    void run_moe_decode_rows_host_(int layer, cudaStream_t stream, MoeFfnContext& ctx);

    // Stages every expert of one host-resident NVFP4 layer into
    // moe_.layer_stage_buf, so prefill reads them from device memory instead
    // of two H2D per expert. Fills `out` with one view per projection; true when at least one was staged.
    [[nodiscard]] bool stage_nvfp4_layer_(int layer, cudaStream_t stream, const int32_t* expert_offsets,
                            StagedProj out[kExpertProjCount]);

    // Builds a grouped-GEMM device-args view over a layer staged by
    // stage_nvfp4_layer_, so a host-resident layer dispatches like a
    // device-resident one. False when the layer was not staged, a projection
    // could not build its SfAtom view, or the opt-in is off.
    [[nodiscard]] bool build_staged_device_args_(const MoeFfnContext& ctx, bool non_gated,
                                   MoEWorkspace::PerLayerNvfp4DeviceArgsCache& out) const;

    // Stage a host-resident layer (once per MoE call, carried on ctx) and say
    // whether the staged copy can carry the grouped NVFP4 prefill.
    [[nodiscard]] bool stage_layer_for_prefill_(int layer, cudaStream_t stream, MoeFfnContext& ctx);

    // Chunked staging: experts [e0, e0 + n) of p0 into slot 0 and p1 (-1 = none) into slot 1,
    // SfAtom view and the per-expert pointer entries [e0, e0 + n) of each projection filled.
    [[nodiscard]] bool stage_nvfp4_block_(int layer, int e0, int n, int p0, int p1, const int32_t* expert_offsets,
                            cudaStream_t stream);
    // The chunked grouped NVFP4 prefill of a staged-in-blocks host layer: gemm(proj, e0, n) per block,
    // act_quantize between the gate+up and the down pass. False on any stage or GEMM failure.
    [[nodiscard]] bool run_staged_blocks_(int layer, cudaStream_t stream, const MoeFfnContext& ctx,
                            const std::function<bool(ExpertProj, int, int)>& gemm,
                            const std::function<void()>& act_quantize);
    // Staging tables uploaded once: B / SFB pointers per layout span, the alpha row per layer.
    void stage_ptrs_(int p, int e0, int n, const char* packed, size_t pb, const char* sf, size_t sfe,
                     cudaStream_t stream);
    float* stage_alpha_row_(int layer, cudaStream_t stream);

public:
    // Throws when a MoE layer's NVFP4 experts are host-resident and nothing
    // can serve them from there. Call after pre_dequant_weights(): needs
    // Phase 0's promotion and the initialised expert cache.
    void verify_host_expert_placement() const;
    // Builds the device-driven expert cache over the host-resident NVFP4 layers
    // (device expert cache); no-op when the pool or the mapped pinned slabs are missing.
    // Returns true when every MoE layer whose experts stay on the host is served by it (a
    // captured decode step then replays correctly); the engine demotes graphs otherwise.
    [[nodiscard]] bool init_device_expert_cache();
    [[nodiscard]] bool device_expert_cache_covers_host_layers() const;
    // Any MoE layer served from the host expert tier (decode rows run one at a time there).
    [[nodiscard]] bool device_expert_cache_tiered() const;
    // Expert cache holds native NVFP4 host experts (the device expert cache path).
    [[nodiscard]] bool expert_cache_nvfp4_slots() const { return expert_cache_nvfp4_slots_; }

private:
    // Computes MoE routing: gate logits (FP32 router fast-path for Gemma-4
    // already done by caller, signaled via fp32_gate_logits_ready) + topk
    // gating + per-expert weight scaling (Nemotron, Gemma-4). Caller passes
    // pre-normalized router_in if !fp32_gate_logits_ready.
    void compute_moe_routing(int layer, cudaStream_t stream, int n, int d, int ne, int top_k,
                             const Tensor& router_in, bool fp32_gate_logits_ready, bool will_decode_fast,
                             const void* router_bias_ptr, bool use_sigmoid, bool norm_weights,
                             MoeRoutingOwned& routing);

public:
    // Per-layer expert imbalance, readable while serving (#1548). peak = worst
    // max(M_e) on that layer; mean_max = average per-launch maxima; mean_rows
    // = average rows per expert per launch. mean_max/mean_rows says whether a
    // layer is padding-bound (grouped GEMM pads every expert to one M tile).
    struct MoeImbalance {
        uint32_t peak_max = 0;
        double mean_max = 0.0;
        double mean_rows = 0.0;
        uint32_t launches = 0;
    };
    std::vector<MoeImbalance> moe_imbalance() const;
    // The accumulator moe_imbalance() reads, for the per-step metrics snapshot (C-13); null until
    // the first MoE prefill allocates it. read_moe_imbalance: one D2H, any thread, buffer alive.
    struct MoeImbalanceSource {
        const unsigned int* acc = nullptr;
        int layers = 0, experts = 0;
    };
    MoeImbalanceSource moe_imbalance_source() const {
        return {moe_.imb_acc.get(), moe_.imb_layers, moe_.imb_experts};
    }
    static std::vector<MoeImbalance> read_moe_imbalance(const MoeImbalanceSource& src);

private:
    // Write + release the expert-activation histogram (diagnostics.moe_expert_hist).
    // Destructor-time, so it covers the whole process rather than one request.
    void dump_moe_expert_hist_();
    void dump_moe_expert_trace_();
    // Fused Q6_K prefill MoE path: reads Q6_K weights directly, no FP16
    // dequant scratch. TC variant uses gather-free sorted_token_ids
    // indirection; scalar variant materializes the gathered buffer. Fills
    // moe_.expert_{gate,up,swiglu,down}; true when the path was taken.
    [[nodiscard]] bool try_run_moe_q6k_prefill(int layer, cudaStream_t stream, int n, int d, int eff,
                                 int ne, int expanded, bool non_gated_experts, QType up_qtype,
                                 const MoeRoutingResult& routing, const Tensor& no);
    // Fused Q4_K prefill: reads Q4_K weights directly, FP16 activations from
    // L1/L2 cache. Same interface as Q6_K but with Q4_K dequant logic.
    [[nodiscard]] bool try_run_moe_q4k_prefill(int layer, cudaStream_t stream, int n, int d, int eff,
                                 int ne, int expanded, bool non_gated_experts, QType up_qtype,
                                 const MoeRoutingResult& routing, const Tensor& no);
    // Gemma-4 ggml MMVQ per-token prefill: FP16 batch dequant + gemm_moe_batched
    // per projection (one cuBLASLt batch per expert M; dequants all experts in one
    // shot). One D2H sync per layer for offsets (unavoidable for the grouped
    // GEMM API). Falls through to scatter; true when the path was taken.
    [[nodiscard]] bool try_run_moe_fp16_batch_prefill(int layer, cudaStream_t stream, int n, int d, int eff, int ne,
                                        int expanded, bool non_gated_experts, QType up_qtype,
                                        const MoeRoutingResult& routing);
    // FP8 batch prefill: Q6_K → FP8 dequant, per-expert FP16→FP8 quantize,
    // cuBLAS FP8 grouped GEMM → FP16. Falls back to FP16 batch when scales
    // unavailable. Used when FP16 batch buffer can't fit but FP8 can.
    [[nodiscard]] bool try_run_moe_fp8_batch_prefill(int layer, cudaStream_t stream, int n, int d, int eff,
                                       int ne, int expanded, bool non_gated_experts,
                                       QType up_qtype, const MoeRoutingResult& routing);
    void run_ssm(int layer, const InferenceState& state, cudaStream_t stream);
    // Recurrent non-GDN layer: LFM2 short conv (cfg.ssm_short_conv) or Mamba2.
    void run_ssm_layer_(int layer, const InferenceState& state, cudaStream_t stream);
    // LFM2 short-conv layer.
    void run_shortconv(int layer, const InferenceState& state, cudaStream_t stream);
    // executor_inkling.cu: Inkling2-Loop runs all its layers there and returns 0, else n_layers.
    int run_inkling_(const InferenceState& state, Tensor& h, int n, cudaStream_t stream);
    // Lookahead: one head pass for a stored call's rows; a decode step copies its row (true = copied).
    void inkling_look_logits_(int slot, cudaStream_t stream);
    [[nodiscard]] bool inkling_take_logits_(Tensor& lg, cudaStream_t stream);
    std::unique_ptr<InklingRuntime> inkling_;
    bool inkling_lookahead_ = true;
    InklingSlab* inkling_slab_ = nullptr;  // not owned: the engine's
    void run_gdn(int layer, const InferenceState& state, cudaStream_t stream);
    // GDN-slot layer: Kimi Delta Attention when cfg.gdn_kda (executor_kda.cpp), else run_gdn.
    void run_recurrent_mixer_(int layer, const InferenceState& state, cudaStream_t stream);
    void run_kda(int layer, const InferenceState& state, cudaStream_t stream);
    // proj_in_xbc: the q|k|v rows are already in ssm_xBC_buf_ (kda_split_qkv_), no copy of proj.
    void kda_conv_(int layer, const InferenceState& state, const Tensor& proj, float* conv_f32, int ssm_idx,
                   cudaStream_t stream, bool proj_in_xbc = false);
    // Kimi-Linear: NVFP4 q / k / v as three GEMMs (three global scales), interleaved into ssm_xBC_buf_ rows.
    void kda_split_qkv_(int layer, const Tensor& normed, const GemmContext& ctx, cudaStream_t stream);
    // Kimi-Linear rank-r LoRA projection out = (x @ a^T) @ b^T, the [n, r] intermediate in ssm_y_buf_.
    void kda_lora_(TensorID a_id, TensorID b_id, const Tensor& normed, Tensor& out, const GemmContext& ctx);
    void kda_scan_(int layer, const InferenceState& state, KdaScanArgs a, int ssm_idx, cudaStream_t stream);
    // Qwen4Exp gated residual (executor_gated_residual.cpp). hc_read_ turns the hc streams into the
    // block input in hidden_[n] (and the inject gates when `inject` is set); hc_write_ recovers the
    // block output from hidden_ (block convention: h = mixed + out) and injects it into the streams.
    void hc_read_(const Tensor& norm_w, const Tensor& down, const Tensor& up, const Tensor* inject, int n,
                  cudaStream_t stream);
    void hc_write_(int n, cudaStream_t stream);
    [[nodiscard]] bool hc_alloc_(int max_tokens);  // the seven hc_* buffers, no-op without gated_residual
    void hc_free_();
    // Qwen4Exp PLE (executor_ple.cpp): adds the n-gram block's output to the hc streams before
    // the layer's attention hyper-connection. No-op family without model_->ngram_table().
    [[nodiscard]] bool ple_alloc_(int max_tokens);
    void ple_free_();
    // Gemma-4 E-variant (executor_gemma_pli.cpp), no-ops without PLE / KV sharing.
    [[nodiscard]] bool gemma_pli_alloc_(int max_tokens);
    void gemma_pli_free_();
    void pli_inputs_run_(const InferenceState& state, int n, cudaStream_t stream);
    void pli_layer_run_(int layer, int n, cudaStream_t stream);
    // Qwen4Exp QSA indexer (executor_qsa.cpp). qsa_decode_ replaces the dense decode kernel
    // for one sequence (false: caller runs dense); qsa_prefill_ recomputes the rows whose
    // selection is no longer all-true after the dense chunk attention.
    [[nodiscard]] bool qsa_layer_(int layer) const;
    QsaGeom qsa_geom_(int layer) const;
    [[nodiscard]] bool qsa_alloc_(int max_tokens);
    [[nodiscard]] bool qsa_ensure_ctx_(const InferenceState& state, cudaStream_t stream);
    void qsa_free_();
    // ctx_hint: highest context length any of these rows can reach (decode:
    // state.max_context_len, prefill: last position + 1). It only sizes the split-K
    // decision, and passing the constant cap there made the below-budget path reduce in a
    // different order than dense attention on the same bytes.
    void qsa_attend_rows_(int layer, const InferenceState& state, const void* q_rows, void* o_rows, int rows,
                          const int* bt, float scale, int ctx_hint, cudaStream_t stream);
    [[nodiscard]] bool qsa_decode_(int layer, const InferenceState& state, const Tensor& no, Tensor& qv, Tensor& ao,
                     const int* bt, float scale, cudaStream_t stream);
    void qsa_prefill_(int layer, const InferenceState& state, int n, const Tensor& no, Tensor& qv, Tensor& ao,
                      const int* bt, float scale, cudaStream_t stream);
    void qsa_debug_rows_(int layer, const InferenceState& state, const void* q_rows, const void* o_dense,
                         int rows, int p0, const int* bt, float scale, cudaStream_t stream);
    void ple_run_(const InferenceState& state, int layer, int n, cudaStream_t stream);
    // Host half of the PLE for one chunk: n-gram hash, table gather into pinned staging, H2D
    // into ple_emb_dev_. n_seq sequences of n/n_seq rows, ctx [n_seq][ngram_size-1] their
    // contexts. Stateless; outside any graph capture.
    void ple_prepare_host_(const int32_t* ids, int n, int n_seq, const int32_t* ctx, cudaStream_t stream);

public:
    // Host work a decode step needs BEFORE its forward, so the forward itself is
    // capture-clean: PLE rows for the step's tokens (ple_prepare_host_) and the device
    // expert cache's take-over of the pool from the host LRU path. Called by the engine
    // per decode step with the host copies of the batch's token ids, n_seq sequences of
    // n/n_seq rows and ple_ctx [n_seq][ple_context_len()]. True = PLE rows staged (set
    // InferenceState::ple_host_ready); false without PLE or on a shape it does not serve.
    [[nodiscard]] bool prepare_decode_step_host(const int32_t* ids, int n, int n_seq, const int32_t* ple_ctx,
                                  cudaStream_t stream);
    // Tokens of n-gram context per PLE row (ngram_size - 1), 0 without PLE.
    int ple_context_len() const;
    // Host-expert LRU cache as sized (0 without one).
    size_t expert_cache_bytes() const {
        return static_cast<size_t>(expert_cache_.n_slots_) * expert_cache_.slot_size_;
    }
    int expert_cache_slots_per_layer() const { return expert_cache_.slots_per_layer_; }
    int64_t expert_cache_misses() const { return expert_cache_.misses_; }
    // Test hook: the state a failed T2 take of the q8_1/d8 scratch leaves (MoE decode -> FP16 arm).
    void drop_dp4a_scratch_for_test() {
        qscratch_.q8_1_buf = {};
        qscratch_.d8_buf = {};
    }
    std::vector<int32_t>& ngram_step_scratch() { return ple_step_ctx_; }  // [n_seq][ctx], engine-filled

private:

    // Layer type detection (based on tensor presence)
    [[nodiscard]] bool layer_has_attention(int layer) const;
    [[nodiscard]] bool layer_has_ssm(int layer) const;
    [[nodiscard]] bool layer_has_gdn(int layer) const;
    [[nodiscard]] bool layer_has_moe(int layer) const;
    [[nodiscard]] bool layer_has_dense_ffn(int layer) const;

    // Writes computed K/V into KV cache blocks. Default call (row_begin=0,
    // n_rows=-1, null overrides) is the historical single-sequence path. The
    // ragged-prefill per-seq loop passes a row range plus FLAT per-seq block
    // tables and a positions pointer, forcing single-sequence kernel indexing.
    void write_kv_cache(int layer, const InferenceState& state, cudaStream_t stream, int row_begin = 0,
                        int n_rows = -1, const int* bt_flat = nullptr, const int* bt_swa_flat = nullptr,
                        const int* positions_override = nullptr);
    // FP8 KV: rounds a prefill chunk's own K/V rows in place to the value the cache will hold, so the
    // chunk attends to them as a later chunk (gather) and decode do; a row no longer depends on where its
    // chunk starts. No-op for other KV dtypes.
    void round_prefill_kv_to_cache(int layer, const InferenceState& state, Tensor& seq_k, Tensor& seq_v,
                                   int row_begin, int n_rows, cudaStream_t stream);
    // FP8 KV K/V scales of kv_layer; calibrates on rows [row_begin, row_begin+n) of k_/v_ first if unset.
    Fp8KvScalePair fp8_kv_scales_(int kv_layer, int row_begin, int n, int row_elems, cudaStream_t stream);

    // Create a Tensor view of the first n_tokens rows of a max_tokens buffer.
    Tensor view_tokens(const Tensor& buf, int n_tokens) const;
};

}  // namespace imp
