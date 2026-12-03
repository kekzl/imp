#pragma once

// Attention of the forward pass (B-173 step 4): run_attention and its per-call phases (AttnLayerPass,
// attention_runner_pass.h), QSA indexer, KV write and FP8 KV scale calibration, MLA head gate, sparse
// prefill, Cohere2 parallel block. Held by value in GraphExecutor (attention()); reads executor state through
// ExecServices, GEMM routing through GemmRouter, LoRA through ExecSteering, the norm fold through NormFold.

#include "compute/qsa_indexer.h"
#include "core/kv_fp8_scale.h"
#include "core/tensor.h"
#include "core/tensor_kind.h"
#include "exec/exec_services.h"
#include "exec/layer_shape.h"
#include "memory/device_owned.h"
#include "memory/span.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace imp {

class GemmRouter;
class ExecSteering;
class NormFold;
class KVCache;
struct GemmContext;
struct GemmMode;
struct InferenceState;
struct NvFP4NormFoldIn;

// The two n == 1 q|k|v GEMVs still on GraphExecutor (recurrent cluster, B-173 step 5 moves them): the runner
// calls them through these pointers until then. `self` is the executor, opaque here; no other use.
struct AttnM1Glue {
    void* self = nullptr;
    bool (*qkv_nvfp4_m1)(void* self, const TransformerLayer& ly, const Tensor& input, Tensor& q_out,
                         Tensor& k_out, Tensor& v_out, const GemmMode& mode, cudaStream_t stream,
                         const NvFP4NormFoldIn& fold) = nullptr;
    bool (*dp4a_multi_m1)(void* self, const TensorID* ids, Tensor* const* outs, int n, const Tensor& input,
                          const GemmContext& ctx, cudaStream_t stream) = nullptr;
};

class AttentionRunner {
public:
    AttentionRunner(ExecServices svc, GemmRouter& gemm, ExecSteering& steering, NormFold& fold,
                    AttnM1Glue glue)
        : svc_(svc), gemm_(gemm), steering_(steering), fold_(fold), glue_(glue) {}
    AttentionRunner(const AttentionRunner&) = delete;
    AttentionRunner& operator=(const AttentionRunner&) = delete;

    // Per-layer attention sub-pass (attention_runner.cpp): carves the attention views of the shared
    // workspace, then runs AttnLayerPass.
    void run_attention(int layer, const InferenceState& state, cudaStream_t stream);

    // Set KV layer mapping (must be called before forward pass for hybrid models)
    // Also sizes the per-KV-layer FP8 scale vectors (scale 1.0, uncalibrated). attention_runner_kv_write.cu.
    void set_kv_layer_map(std::vector<int> map);

    // Drops calibrated_ AND the per-layer scale value (not just the flag) after
    // warmup: synthetic BOS tokens give unrepresentative K/V absmax (too-tight
    // scale overflows to FP8_MAX on real data, or too-wide scale under-uses
    // the FP8 grid). High-water-mark within one generation still applies via
    // std::max in attention_runner_kv_write.cu. No-op on static scales (kv_cache.fp8_scale).
    void reset_kv_calibration();

    // FP8 KV append bakes inv_scale into a captured prefill graph: capturable once every layer is
    // calibrated; the generation moves when reset_kv_calibration() drops the scales.
    [[nodiscard]] bool kv_scales_calibrated() const;
    uint64_t kv_calibration_generation() const { return kv_calib_gen_; }
    // Static FP8 KV scales (attention_runner_kv_write.cu): one K/V pair per KV layer, never recalibrated
    // afterwards.
    void set_static_kv_scales(const std::vector<Fp8KvScalePair>& scales);
    // Next prefill records per-layer absmax (no 1.0 floor): kv_calibration_amax()[2l] K, [2l+1] V, and
    // the FP16 exponent histograms kv_calibration_hist()[(2l + {0 K, 1 V}) * kFp8KvHistBins + bin].
    void begin_kv_scale_calibration();
    [[nodiscard]] const std::vector<float>& kv_calibration_amax() const { return kv_cal_amax_; }
    [[nodiscard]] const std::vector<uint32_t>& kv_calibration_hist() const { return kv_cal_hist_; }
    [[nodiscard]] const std::vector<Fp8KvScalePair>& kv_scales() const { return kv_scales_; }

    // Capacity of the [n_heads, attn_seq, attn_seq] FP16 attn-scores workspace.
    // Engine's chunked-prefill path must clamp chunk_len so n × ctx_len ≤ cap².
    // Returns 0 if the buffer wasn't allocated (VRAM-constrained / WMMA fallback).
    int attn_scores_cap() const {
        return attn_scores_buf_.get() ? static_cast<int>(attn_scores_.shape[1]) : 0;
    }

    // Configure StreamingLLM smart KV cache: keeps the first n_sinks tokens
    // and the last `window` tokens, drops the rest; n_sinks=0 disables.
    // Honoured only by the FP16 GQA decode kernel; quantized variants ignore this and fall back to plain
    // sliding-window attention.
    void set_streaming_kv(int n_sinks, int window) {
        streaming_n_sinks_ = (n_sinks > 0) ? n_sinks : 0;
        streaming_window_ = (window > 0) ? window : 0;
    }
    int streaming_window() const { return streaming_window_; }

    // Persistent K/V scratch for the replayable chunked continuation
    // ([ctx_capacity,nkv,hd] FP16 each), replacing the per-layer
    // cudaMallocAsync whose size would bake the growing ctx_len into the
    // graph. Idempotent; false on allocation failure.
    [[nodiscard]] bool ensure_chunk_capture_scratch(int ctx_capacity);

    // Cohere2 parallel block (cfg.parallel_block): h + attn(norm(h)) + ffn(norm(h)).
    // stage 0 before attention, 1 between attention and FFN, 2 after the FFN; no-op otherwise.
    [[nodiscard]] bool take_parallel_block_buffers_();
    void parallel_block_step_(int stage, int n, cudaStream_t stream);
    // Qwen4Exp QSA indexer (attention_runner_qsa.cpp), allocate_workspaces / free_buffers.
    [[nodiscard]] bool qsa_alloc_(int max_tokens);
    void qsa_free_();
    void allocate_sparse_prefill_scratch_();  // attention_runner_sparse_prefill.cpp

    // Buffers GraphExecutor's allocate_auxiliary_buffers / free_buffers take and release (allocation
    // point and order unchanged); only attention reads them.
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
    StableSpan<half> mla_absorb_cache_;    // [n_layers, max_seq, kv_lora+rope]
    StableSpan<float> mla_absorb_scores_;  // [n_heads, max_seq] decode scratch
    size_t mla_absorb_layer_stride_ = 0;   // halfs per layer = max_seq*(kv_lora+rope)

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

    // Persistent K/V gather scratch for the EAGER chunked path. Spec-verify
    // re-enters that path per layer per verify step; per-call
    // cudaMallocAsync/FreeAsync cost ~140 alloc pairs per verify on hybrids
    // (#847). Grow-only, reused across layers (stream-ordered use).
    DeviceOwned<half> chunk_eager_k_;
    DeviceOwned<half> chunk_eager_v_;
    size_t chunk_eager_bytes_ = 0;

private:
    friend struct AttnLayerPass;  // per-call phases of run_attention (attention_runner_pass.h)

    // Carve q_ .. proj_out_ from the shared workspace for a token count (pure pointer arithmetic).
    void configure_attn_workspace(int max_tokens);
    // Lazy engine arena: ensure_chunk_capture_scratch only checks the room; the pair of
    // chunk_capture_bytes_ each is taken by take_chunk_capture_scratch_ at the first captured chunk.
    [[nodiscard]] bool take_chunk_capture_scratch_();

    // h = r + post_attn_norm(po) (Gemma-4 sandwich, Olmo-3) instead of h = rmsnorm(po + r).
    [[nodiscard]] static bool attn_norm_then_add_(const TransformerLayer& ly, bool sandwich_norms) {
        return attn_post_norm(ly) && (sandwich_norms || post_norm_only(ly));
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
    // gemm.i8_attn_proj decode rows: q|k|v (q|k on a K=V layer) in one gemv_i8b32_multi_f16 launch when
    // every present projection has an I8B32 copy. False = nothing launched.
    [[nodiscard]] bool try_i8b32_qkv_(const TransformerLayer& ly, const Tensor& input, Tensor& q_out,
                                      Tensor& k_out, Tensor& v_out, const GemmContext& ctx);
    // GraphExecutor::try_attn_qkv_fused_m1_ / dp4a_multi_m1_ through glue_ (AttnM1Glue above).
    [[nodiscard]] bool try_attn_qkv_fused_m1_(const TransformerLayer& ly, const Tensor& input, Tensor& q_out,
                                              Tensor& k_out, Tensor& v_out, const GemmMode& mode,
                                              cudaStream_t stream, const NvFP4NormFoldIn& fold) {
        return glue_.qkv_nvfp4_m1(glue_.self, ly, input, q_out, k_out, v_out, mode, stream, fold);
    }
    [[nodiscard]] bool dp4a_multi_m1_(const TensorID* ids, Tensor* const* outs, int n, const Tensor& input,
                                      const GemmContext& ctx, cudaStream_t stream) {
        return glue_.dp4a_multi_m1(glue_.self, ids, outs, n, input, ctx, stream);
    }

    // Qwen4Exp QSA indexer (attention_runner_qsa.cpp). qsa_decode_ replaces the dense decode kernel
    // for one sequence (false: caller runs dense); qsa_prefill_ recomputes the rows whose
    // selection is no longer all-true after the dense chunk attention.
    [[nodiscard]] bool qsa_layer_(int layer) const;
    QsaGeom qsa_geom_(int layer) const;
    [[nodiscard]] bool qsa_ensure_ctx_(const InferenceState& state, cudaStream_t stream);
    // ctx_hint: highest context length any of these rows can reach (decode:
    // state.max_context_len, prefill: last position + 1). It only sizes the split-K
    // decision, and passing the constant cap there made the below-budget path reduce in a
    // different order than dense attention on the same bytes.
    void qsa_attend_rows_(int layer, const InferenceState& state, const void* q_rows, void* o_rows, int rows,
                          const int* bt, float scale, int ctx_hint, cudaStream_t stream);
    [[nodiscard]] bool qsa_decode_(int layer, const InferenceState& state, const Tensor& no, Tensor& qv,
                                   Tensor& ao, const int* bt, float scale, cudaStream_t stream);
    void qsa_prefill_(int layer, const InferenceState& state, int n, const Tensor& no, Tensor& qv, Tensor& ao,
                      const int* bt, float scale, cudaStream_t stream);
    void qsa_debug_rows_(int layer, const InferenceState& state, const void* q_rows, const void* o_dense,
                         int rows, int p0, const int* bt, float scale, cudaStream_t stream);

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

    ExecServices svc_;
    GemmRouter& gemm_;
    ExecSteering& steering_;
    NormFold& fold_;
    AttnM1Glue glue_;

    // StreamingLLM (sinks + window). 0 = disabled.
    int streaming_n_sinks_ = 0;
    int streaming_window_ = 0;

    // Attention phase tensors (views into the shared workspace, set by configure_attn_workspace)
    Tensor q_;         // [max_tokens, n_heads * head_dim]
    Tensor k_;         // [max_tokens, n_kv_heads * head_dim]
    Tensor v_;         // [max_tokens, n_kv_heads * head_dim]
    Tensor attn_out_;  // [max_tokens, n_heads * head_dim]
    Tensor proj_out_;  // [max_tokens, d_model]

    size_t chunk_capture_bytes_ = 0;  // take_chunk_capture_scratch_ takes two of these

    // Qwen4Exp QSA indexer (attention_runner_qsa.cpp): per QSA layer the raw index keys [ctx, 128]
    // and block keys [ctx/ratio, 128] of the ONE sequence; token-sized GEMM/query buffers;
    // selection lists and a scratch paged K/V for qsa_rows_ query rows.
    struct QsaLayerState {
        void* raw_keys = nullptr;
        void* block_keys = nullptr;
    };
    std::vector<QsaLayerState> qsa_layers_;
    std::vector<DeviceOwned<void>> qsa_store_;  // I5: owns every QSA buffer below, the members are views
    Tensor qsa_qk_, qsa_q_;                     // [max_tokens, (nh+1)*128], [max_tokens, nh*128] FP16
    float* qsa_scores_ = nullptr;
    int32_t* qsa_sel_tokens_ = nullptr;
    int32_t* qsa_sel_count_ = nullptr;
    int32_t* qsa_scratch_bt_ = nullptr;
    int32_t* qsa_scratch_ctx_ = nullptr;
    void* qsa_k_scratch_ = nullptr;
    void* qsa_v_scratch_ = nullptr;
    int qsa_max_ctx_ = 0, qsa_nb_max_ = 0, qsa_rows_ = 0, qsa_blocks_per_row_ = 0;
    int qsa_valid_ = 0;       // raw keys valid for positions [0, qsa_valid_) (prefill bookkeeping)
    bool qsa_seq_ok_ = true;  // false: this sequence runs dense (resumed prefix, no keys)

    // Mapping from global layer index to KV cache layer index (for attention layers only)
    std::vector<int> kv_layer_map_;  // kv_layer_map_[global_idx] = kv_idx, or -1

    // Per-KV-layer FP8 scales for online calibration.
    // Scale = absmax / 448.0; used as inv_scale = 1/scale for write, scale for read.
    std::vector<Fp8KvScalePair> kv_scales_;  // [n_kv_layers] per-layer FP8 K and V scale
    std::vector<bool> kv_calibrated_;        // [n_kv_layers] whether scale has been calibrated
    bool kv_scales_static_ = false;          // set_static_kv_scales: reset_kv_calibration keeps them
    bool kv_cal_collect_ = false;            // begin_kv_scale_calibration: record amax, no floor
    std::vector<float> kv_cal_amax_;         // [2 * n_kv_layers] K, V absmax per layer
    std::vector<uint32_t> kv_cal_hist_;      // [2 * n_kv_layers * kFp8KvHistBins] K, V exponent histograms
    uint64_t kv_calib_gen_ = 0;
};

}  // namespace imp
