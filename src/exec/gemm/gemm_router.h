#pragma once

// GEMM routing of the forward pass (B-173 step 1): the dense dispatch ladder, small-M NVFP4, FP8 x FP8,
// NVFP4 prequant, LM-head views, FP32-residual and small-M producer fusions, layer offload enter/leave.
// Held by value in GraphExecutor (gemm_router()); reads executor state through ExecServices, no back-pointer.

#include "compute/dispatch_paths.h"
#include "core/tensor.h"
#include "core/tensor_kind.h"
#include "exec/exec_services.h"
#include "exec/gemm/dense_gemm_decision.h"
#include "exec/gemm_mode.h"
#include "exec/inference_state.h"
#include "exec/weight_cache_entries.h"
#include "memory/view_or_owned.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>

namespace imp {

struct GemmContext;    // exec/gemm_context.h
struct WeightHandle;   // core/weight_handle.h
struct FP8CacheEntry;  // exec/weight_caches.h
struct NvFP4QuantResult;
struct Fp8ActScale;    // exec/quant_scratch.h
struct MoeFfnContext;  // exec/moe_ffn_context.h
struct LmHeadFacts;    // exec/lm_head_route.h
struct TransformerLayer;

// Captured verify rows on the small-M block: only above kSpecVerifyA16MaxRows.
[[nodiscard]] inline bool verify_smallm_rows(const GemmMode& mode, int M) {
    return mode.verify_smallm && M > kSpecVerifyA16MaxRows;
}

class GemmRouter {
public:
    explicit GemmRouter(ExecServices svc) : svc_(svc) {}
    GemmRouter(const GemmRouter&) = delete;
    GemmRouter& operator=(const GemmRouter&) = delete;

    [[nodiscard]] const DispatchPolicy& dispatch_policy() const noexcept { return svc_.dispatch_policy(); }
    // The small-M activation tag; the dispatch TU's route helpers stamp and read it.
    [[nodiscard]] SmallMXqTag& smallm_xq_tag() const noexcept { return svc_.smallm_xq_tag; }

    // ── Dense dispatch (gemm_router_dispatch.cpp) ─────────────────────
    // Every GemmContext of this forward: cur_mode_ plus the model's force_mmvq (audit D-7).
    [[nodiscard]] GemmContext gemm_ctx_(cudaStream_t stream, bool verify_small_m_routes = true) const;
    // 5.1.3.d transitional: route M>1 prefill through WeightHandle dispatch
    // (tier-aware, no raw-data deref), M=1 decode through legacy dispatch
    // (dp4a on original quant is fastest). Caller passes both the TensorID
    void gemm_via_handle_(TensorID id, const Tensor& input, Tensor& output, const GemmContext& ctx);
    // The ladder itself: every exit returns the DensePath it ran (dispatch_record::set_dense).
    DensePath gemm_via_handle_(const WeightHandle& h, const Tensor& input, Tensor& output,
                               const GemmContext& ctx);
    // dispatch_record::set_dense_each under each weight's own kind; an invalid id records nothing.
    void record_dense_(std::initializer_list<TensorID> ids, DensePath p) const;
    // Records `ids` under `p` when ok; returns ok (a sibling launch that may decline).
    [[nodiscard]] bool record_dense_if_(bool ok, const TensorID* ids, int n, DensePath p) const;
    // True when an M>1 dispatch of `id` is guaranteed to take the NVFP4
    // tile prefill block (which quantizes input into shared activation
    // scratch). Gates the act-quant-hint dedupe at QKV/gate-up call sites;
    // must be CONSERVATIVE: false negative just re-quantizes, false positive skips with stale scratch.
    [[nodiscard]] bool prefill_routes_nvfp4_sfatom_(TensorID id, int M, const GemmMode& mode) const;
    // --gpu-layers: ensure_layer + prefetch / release_layer around layer i. Streamed layers rebind
    // handle.source_data to the matmul's current data (slot, then host): gemm_via_handle_ reads it.
    void offload_enter_(int layer, int n_layers, cudaStream_t stream);
    void offload_leave_(int layer, cudaStream_t stream);

    // ── FP8 (gemm_router_fp8.cpp, gemm_router_dispatch.cpp) ───────────
    // FP16 input -> qscratch_.fp8_act for an FP8-tier weight: the weight's static input scale
    // (gemm.fp8_static_act_scale), else per-token dynamic scales; a row never depends on its neighbours.
    // Null = no scratch.
    Fp8ActScale quantize_act_fp8_(const WeightHandle& hw, const Tensor& input, cudaStream_t stream);
    // out = as * *w_scale * a8 w8^T + beta out, E4M3 operands: own small-M / tile, else cuBLASLt (scalar a
    // only). Returns the exit it took.
    DensePath gemm_fp8x8_(const Tensor& a8, const Tensor& w8, Tensor& out, float beta, Fp8ActScale a,
                          const float* w_scale, const GemmMode& mode, cudaStream_t stream);
    // 2-3 FP8 weights on one FP8 activation, beta 0 (q|k|v, gate|up): one small-M launch on decode rows,
    // else gemm_fp8x8_ per weight. ids/w8/out/w_scale arrays of `count`; records each id's exit.
    void gemm_fp8x8_multi_(const TensorID* ids, const Tensor& a8, const Tensor* w8, Tensor* const* out,
                           const float* const* w_scale, int count, Fp8ActScale a, const GemmMode& mode,
                           cudaStream_t stream);

    // ── Small-M NVFP4 (gemm_router_smallm.cpp) ────────────────────────
    // Takes the small-M NVFP4 workspace + activation scratch for the largest
    // eligible weight from the T2 arena before the first captured decode step:
    // a capture cannot allocate, and on a GGUF source no eager forward reaches
    // the small-M block first, so without this every captured batched-decode
    // graph baked in the dequant fallback (#1897). Falls back to lazy cudaMalloc growth otherwise.
    void allocate_smallm_scratch(cudaStream_t stream);
    // free_buffers: a T2 arena slice dies with the arena; a grown buffer is released.
    void release_smallm_scratch();
    // Grow the small-M xq scratch (no-op while capturing; resize
    // invalidates the shared-activation tag).
    void ensure_smallm_xq_(size_t xq_need, cudaStream_t stream);
    // Grow the small-M GEMM workspace to `need` bytes; a no-op while
    // `stream` is capturing (twin of ensure_smallm_xq_).
    void ensure_smallm_ws_(size_t need, cudaStream_t stream);
    // The plain-NVFP4 weight the small-M GEMM reads for `h`: the native
    // NVFP4_SFATOM source, or on decode rows (#1897) the NVFP4 decode overlay
    // of a dequantable GGUF source. False when neither exists; prompt rows on
    // a GGUF source keep the full-precision dequant route. Single gate shared
    // by the dispatch block, sibling-pair dispatch and producer fusion.
    [[nodiscard]] bool smallm_weight_(const WeightHandle& h, NvFP4QuantResult& out, bool decode_rows) const;
    // Sibling-pair small-M dispatch: two weights consuming the SAME input,
    // both routing to the smallm v2 kernel, run as one launch
    // (gemm_nvfp4_smallm_v2_pair_a4). False (and no-op) when either weight
    // would not take that route; caller then issues the two separate calls it would have anyway.
    [[nodiscard]] bool try_smallm_pair_dispatch_(TensorID id_a, TensorID id_b, const Tensor& input,
                                                 Tensor& out_a, Tensor& out_b, const GemmContext& ctx);
    // Two F16 source weights of one shape on one input, 1 row or 2..kSpecVerifyA16MaxRows verify rows: one
    // gemv_fp16_pair_rows launch, bits as the two single calls. False (and no-op) otherwise.
    [[nodiscard]] bool try_fp16_pair_dispatch_(TensorID id_a, TensorID id_b, const Tensor& input,
                                               Tensor& out_a, Tensor& out_b, const GemmContext& ctx);
    // General form: 2..3 weights on one input (attention q|k|v adds the
    // striped k/v shapes to q's single-stripe wave). Outputs must have row
    // stride N.
    [[nodiscard]] bool try_smallm_multi_dispatch_(const TensorID* ids, Tensor* const* outs, int count,
                                                  const Tensor& input, const GemmContext& ctx);

    // ── Producer fusions: norm / residual / activation + quantize ─────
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
    // Block-start residual save r = h, skipped when the producer already wrote it for (norm_w, no, n).
    void save_residual_(Tensor& r, const Tensor& h, const Tensor& norm_w, const Tensor& no, int n,
                        cudaStream_t stream);
    // FFN end, no post-norm: h = fo + r, fused with the next layer's residual save + attn norm when
    // that layer is plain attention and nothing scales h in between.
    void ffn_residual_add_(int layer, const Tensor& fo, Tensor& r, Tensor& h, Tensor& no, int n, float eps,
                           const GemmMode& mode, cudaStream_t stream);
    // Fused swiglu+quantize when the down projection takes the small-M
    // route (true: tile act scratch holds quantize(so), M > 32); else plain swiglu(). gelu: GeGLU,
    // small-M rows only (K % 64: Gemma-4 shared down K 2112), else plain geglu().
    [[nodiscard]] bool swiglu_for_smallm_(const Tensor& go, const Tensor& uo, Tensor& so,
                                          TensorID consumer_id, int n, const GemmMode& mode,
                                          cudaStream_t stream, bool gelu = false);

    // ── FFN gate/up/down (gemm_router_smallm.cpp, gemm_router_dispatch.cpp) ──
    // Gate + up GEMMs (NVFP4 act-quant dedupe). SwiGLU quant epilogue: the up epilogue writes the down
    // input (packed + SfAtom in uo's buffer) into swiglu_epi_, uo / so stay unwritten; reset per run_ffn.
    void gate_up_prefill_(const TransformerLayer& ly, const Tensor& no, Tensor& go, Tensor& uo, int n,
                          const GemmContext& ctx);
    // FFN down GEMM: on swiglu_epi_ when set (gemm_nvfp4_prequant_), else gemm_via_handle_.
    void ffn_down_gemm_(TensorID id, const Tensor& so, Tensor& fo, const GemmContext& ctx);

    // ── FP32-residual sandwich-norm fusion (gemm_router_fp32_residual.cpp, Gemma-4 decode) ──
    // Each replaces a chain of norm / add / copy / scale / quantize launches, same bits.
    // Q/K/V input from fp32_hidden_: skipped when the previous layer's tail wrote it, else one launch
    // with the small-M NVFP4 quantize of the Q GEMM.
    void fp32_attn_norm_(int layer, Tensor& no, int n, float eps, const GemmMode& mode, cudaStream_t stream);
    // The post-attention FP32 accumulate: fused as above, else rmsnorm_fp32_accum_to_fp16.
    void fp32_post_attn_(int layer, const Tensor& po, Tensor& h, Tensor& fp32_h, int n, float eps,
                         const GemmMode& mode, cudaStream_t stream);
    // Phase-8 tail: both branch post-norms, add, post_ffn_norm accumulate, layer_out_scale and the
    // next layer's attention norm + quantize. Sets fp32_tail_layer_ so the forward skips the scale.
    // The caller also requires no forked shared expert (MoeRunner::shexp_pending).
    [[nodiscard]] bool fp32_tail_ok_(int layer, int n, const GemmMode& mode) const;
    void fp32_tail_fused_(int layer, Tensor& h, const Tensor& sd, int n, const GemmMode& mode,
                          cudaStream_t stream);
    // Phase 2 on the FP32 residual: take fp32_post_attn_fused_'s r + no (true = done), and the
    // pre-norm from fp32_hidden_ (skipped when prenormed) + the n == 1 Q8_1 copy for dp4a.
    [[nodiscard]] bool moe_take_prenorm_(const Tensor& norm_w, MoeFfnContext& ctx);
    void moe_fp32_prenorm_(const Tensor& norm_w, MoeFfnContext& ctx, bool prenormed, cudaStream_t stream);

    // ── LM head (gemm_router_lm_head.cpp) ─────────────────────────────
    // FP8 per-row LM head (gemm.nvfp4_lm_head=fp8) for the MTP draft chain; false when not built.
    [[nodiscard]] bool lm_head_fp8_view(const void*& weight, const float*& row_scales) const;
    // FP8-tier head on normed rows `no` -> FP32 lg, per-token activation scales. False: not served.
    [[nodiscard]] bool lm_head_fp8_tier_(const WeightHandle& lm_h, const Tensor& no, Tensor& lg,
                                         cudaStream_t stream);
    // Inputs of lm_head_route() (exec/lm_head_route.h) for the loaded head.
    [[nodiscard]] LmHeadFacts lm_head_facts_() const;
    // The NVFP4 head the GEMVs read: the Phase-3 secondary cache entry, else the registry payload.
    [[nodiscard]] NvFP4QuantResult lm_head_nvfp4_() const;
    // FP8 per-row LM head (gemm.nvfp4_lm_head=fp8): final norm + gemv_fp8_rowscale_fp32 over h's rows
    // into lg (FP32). False = no FP8 head built; the caller keeps its own dispatch. argmax_mask set (one row
    // feeding a plain argmax): the gemm.lm_head_screen head, its bans (-1e30) applied before the threshold;
    // rows that cannot reach the top keep the NVFP4 score.
    [[nodiscard]] bool lm_head_fp8_(const Tensor& h, Tensor& lg, cudaStream_t stream,
                                    const std::function<void(float*)>& argmax_mask = {});
    // Builds the SfAtom NVFP4 LM-head weight for batched decode (n>1): one
    // tensor-core GEMM (weight read once) instead of per-row/batched-M GEMV
    // (read ceil(M/4)x). Only the SfAtom scale buffer is allocated; FP4 data
    // borrows the NVFP4 decode cache. No-op unless serving and LM head is NVFP4. Must run AFTER
    // pre_dequant_weights().
    void build_lm_head_sfatom_(cudaStream_t stream);
    // LM head as one NVFP4 GEMM (own tile), fp32 logits [rows, vocab] from the rows quantized into qscratch_;
    // runtime.deterministic passes no stream-K workspace. false = refused (the GEMV path takes over).
    [[nodiscard]] bool lm_head_nvfp4_gemm_f32_(int rows, float* logits, cudaStream_t stream);
    // free_buffers: releases only SfAtom scales it built itself; .data and a borrowed SfAtom are cache views.
    void release_lm_head_sfatom();

    // Split-K workspace for gemm_nvfp4_smallm (batched-decode small-M GEMMs).
    // Sized lazily on the first eager use, stable across graph capture.
    // Each a T2 arena slice (never freed) or, after a lazy regrowth, a private allocation the
    // handle releases: per scratch, the workspace can outgrow its slice while xq keeps its own.
    ViewOrOwned<void> smallm_ws_;
    size_t smallm_ws_bytes_ = 0;
    ViewOrOwned<void> smallm_xq_;  // A4 activation quantize scratch [32, Kmax]
    size_t smallm_xq_bytes_ = 0;
    struct SwigluEpi {
        const void* act = nullptr;
        const void* sf = nullptr;
    } swiglu_epi_;
    // SfAtom NVFP4 LM head for the batched-decode (n>1) tile GEMM (#2937). Borrows
    // the FP4 data from the NVFP4 decode cache; owns only the SfAtom scales.
    // Built by build_lm_head_sfatom_() when serving; freed in the destructor.
    NvFP4SfAtomCacheEntry lm_head_sfatom_;  // SfAtom owned, or a view of the prefill cache entry
    bool lm_head_sfatom_ready_ = false;

private:
    // lm_head_fp8_: a row of an Inkling2 lookahead call copies its stored logits (true = copied).
    [[nodiscard]] bool inkling_take_logits_(Tensor& lg, cudaStream_t stream);
    // NVFP4 tile GEMM on activation bytes quantized elsewhere (`input`: shape only); a refusal fails loud.
    void gemm_nvfp4_prequant_(TensorID id, const Tensor& input, const void* act, const void* act_sf,
                              Tensor& output, const GemmContext& ctx);
    // offload_enter_: a streamed layer's handle.source_data follows its matmul's current data.
    void rebind_streamed_sources_(int layer);
    // Facts select_dense_path (exec/gemm/dense_gemm_decision.h) decides gemm_via_handle_ from.
    [[nodiscard]] DenseGemmFacts dense_facts_(const WeightHandle& h, const Tensor& input,
                                              const Tensor& output, const GemmContext& ctx) const;
    // Launches one ladder exit; false = its kernel refused at launch (dense_path_can_decline).
    [[nodiscard]] bool run_dense_path_(DensePath p, const WeightHandle& h, const Tensor& input,
                                       Tensor& output, const GemmContext& ctx);
    // run_dense_path_ for the exits after the FP16 tier.
    [[nodiscard]] bool run_prompt_path_(DensePath p, const WeightHandle& h, const Tensor& input,
                                        Tensor& output, const GemmContext& ctx);
    // Source freed in Phase 4b: rebuild from a copy (gemm_router_released.cpp).
    void released_source_gemm_(const WeightHandle& h, const Tensor& input, Tensor& output,
                               const GemmContext& ctx);
    // M>1 GEMM on an FP8-tier weight: FP8 x FP8 cuBLASLt, else (native) FP16 dequant scratch.
    void gemm_fp8_prefill_(const WeightHandle& h, const FP8CacheEntry& e, const Tensor& input, Tensor& output,
                           const GemmContext& ctx);
    // Producer-fusion gate + scratch handout: returns the xq packed/scales
    // pointers when consumer_id's weight will take the small-M NVFP4 route for
    // [M,K] F16 activations and the scratch fits; nullptr otherwise (caller
    // runs unfused kernels). Never allocates while `stream` is capturing. *act_scale_out: quantize with it.
    // k_align: K multiple the producer accepts (256 for the norm producers, 64 for GeGLU).
    uint8_t* smallm_producer_xq_(TensorID consumer_id, int M, int K, const GemmMode& mode,
                                 cudaStream_t stream, uint8_t** scales_out, float* act_scale_out,
                                 int k_align = 256);
    [[nodiscard]] float act_scale_of_(TensorID id) const;  // WeightHandle::act_scale, 1.0 for an invalid id
    // A producer stamped `no` for (w, n): the consumer skips its norm (and residual save).
    [[nodiscard]] bool prenorm_matches_(const Tensor& w, const Tensor& no, int n) const {
        return svc_.prenorm.matches(no.data, w.data, n);
    }
    // No other writer of h between producer and consumer: no LoRA, gated residual, parallel
    // block, FP32 residual or debug forward; small-M rows only.
    [[nodiscard]] bool residual_fusion_ok_(int n) const;
    [[nodiscard]] bool swiglu_epi_eligible_(const TransformerLayer& ly, const Tensor& no, const Tensor& go,
                                            const Tensor& uo, int n, const GemmMode& mode) const;
    // FP32-residual fusions apply: decode rows, FP32 accumulate, nothing else writes h.
    [[nodiscard]] bool fp32_resid_fuse_ok_(int n, const GemmMode& mode) const;
    // Post-attention accumulate + residual save + the MoE pre-norm (phase 2 then skips both).
    [[nodiscard]] bool fp32_post_attn_fused_(int layer, const Tensor& po, int n, const GemmMode& mode,
                                             cudaStream_t stream);

    ExecServices svc_;
};

}  // namespace imp
