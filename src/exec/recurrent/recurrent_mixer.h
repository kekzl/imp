#pragma once

// Recurrent mixers of the forward pass (B-173 step 5): Gated DeltaNet (+ GdnLayerPass), Kimi Delta
// Attention, Mamba2 SSM, LFM2 short conv, and the M=1 fused-GEMV helpers they share with attention.
// Held by value in GraphExecutor (recurrent()); reads executor state through ExecServices, GEMM routing
// through GemmRouter, LoRA through ExecSteering, the norm fold through NormFold, no back-pointer. The caller
// runs configure_ssm_workspace first: the ssm_* views stay on GraphExecutor, the workspace carves them.

#include "core/tensor.h"
#include "exec/exec_services.h"
#include "exec/gdn_workspace.h"
#include "exec/gemm_mode.h"
#include "exec/inference_state.h"
#include "exec/recurrent/gdn_l2_prefetch.h"
#include "quant/nvfp4_gemm.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace imp {

struct GemmContext;  // exec/gemm_context.h
struct KdaScanArgs;  // compute/kda.h; only recurrent_mixer_kda.cpp builds one
struct TransformerLayer;
class GemmRouter;    // exec/gemm/gemm_router.h
class ExecSteering;  // exec/steering/exec_steering.h: LoRA deltas on the GDN projections
class NormFold;      // exec/gemm/norm_fold.h

class RecurrentMixer {
public:
    RecurrentMixer(ExecServices svc, GemmRouter& gemm, ExecSteering& steering, NormFold& fold)
        : svc_(svc), gemm_(gemm), steering_(steering), fold_(fold) {}
    RecurrentMixer(const RecurrentMixer&) = delete;
    RecurrentMixer& operator=(const RecurrentMixer&) = delete;

    // ── Layer entry points (GraphExecutor::forward_logits) ────────────
    // GDN-slot layer: Kimi Delta Attention when cfg.gdn_kda (recurrent_mixer_kda.cpp), else run_gdn.
    void run_recurrent_mixer_(int layer, const InferenceState& state, cudaStream_t stream);
    // Recurrent non-GDN layer: LFM2 short conv (cfg.ssm_short_conv) or Mamba2.
    void run_ssm_layer_(int layer, const InferenceState& state, cudaStream_t stream);

    // ── M=1 fused GEMVs attention calls too (AttnLayerPass) ───────────
    // M=1 attention q|k|v in one NVFP4 GEMV launch on gated-attention models
    // (the ungated nvfp4_qkv path already does this). Same decline contract.
    [[nodiscard]] bool try_attn_qkv_fused_m1_(const TransformerLayer& ly, const Tensor& input, Tensor& q_out,
                                              Tensor& k_out, Tensor& v_out, const GemmMode& mode,
                                              cudaStream_t stream, const NvFP4NormFoldIn& fold);
    // All n weights dp4a-routed: one q8_1 quantize of `input` + one gemv_dp4a_multi; false = nothing
    // launched.
    [[nodiscard]] bool dp4a_multi_m1_(const TensorID* ids, Tensor* const* outs, int n, const Tensor& input,
                                      const GemmContext& ctx, cudaStream_t stream);
    // InferenceState::prefill_snap_slab is served: every recurrent layer is GDN on a non-reference scan (no
    // Mamba2, LFM2 or KDA layer), no looped pass.
    [[nodiscard]] bool prefill_snapshot_in_pass_ok() const;
    // InferenceState::spec_snap2_off is served (snapshot slabs past the first): the GDN conv and scan write
    // them (and the PLE conv beside), Mamba2, LFM2 and KDA write slab 0 only.
    [[nodiscard]] static bool writes_later_snapshots(const Model& model);

private:
    // Per-call phases of run_gdn: a friend, not members (recurrent_mixer_gdn_pass.h).
    friend struct GdnLayerPass;

    // ── Mamba2 / LFM2 (recurrent_mixer_mamba2.cpp, recurrent_mixer_shortconv.cpp) ──
    void run_ssm(int layer, const InferenceState& state, cudaStream_t stream);
    void ssm_split_conv_scan_(int layer, const InferenceState& state, const Tensor& proj, int n,
                              cudaStream_t stream);
    // LFM2 short-conv layer.
    void run_shortconv(int layer, const InferenceState& state, cudaStream_t stream);

    // ── Gated DeltaNet (recurrent_mixer_ssm_gdn.cu, recurrent_mixer_gdn_alpha_beta.cpp) ──
    void run_gdn(int layer, const InferenceState& state, cudaStream_t stream);
    // Batched-decode GDN alpha+beta projections in one narrow FP16 launch
    // False and no-op when a weight is not
    // FP16-resident or a shape doesn't fit; caller then issues its two calls.
    [[nodiscard]] bool try_gdn_alpha_beta_narrow_(TensorID alpha_id, TensorID beta_id, const Tensor& input,
                                                  Tensor& alpha_out, Tensor& beta_out, cudaStream_t stream);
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
    [[nodiscard]] bool gdn_out_residual_m1_ok_(const TransformerLayer& ly, int n, const Tensor& h,
                                               const GemmMode& mode) const;
    void gdn_out_residual_m1_(int layer, const TransformerLayer& ly, const Tensor& y, Tensor& h,
                              cudaStream_t stream);
    [[nodiscard]] bool gdn_out_residual_rows_(const TransformerLayer& ly, const Tensor& y, Tensor& h, int n,
                                              const GemmMode& mode, cudaStream_t stream);

    // ── Kimi Delta Attention (recurrent_mixer_kda.cpp) ────────────────
    void run_kda(int layer, const InferenceState& state, cudaStream_t stream);
    // proj_in_xbc: the q|k|v rows are already in ssm_xBC_buf_ (kda_split_qkv_), no copy of proj.
    void kda_conv_(int layer, const InferenceState& state, const Tensor& proj, float* conv_f32, int ssm_idx,
                   cudaStream_t stream, bool proj_in_xbc = false);
    // Kimi-Linear: NVFP4 q / k / v as three GEMMs (three global scales), interleaved into ssm_xBC_buf_ rows.
    void kda_split_qkv_(int layer, const Tensor& normed, const GemmContext& ctx, cudaStream_t stream);
    // Kimi-Linear rank-r LoRA projection out = (x @ a^T) @ b^T, the [n, r] intermediate in ssm_y_buf_.
    void kda_lora_(TensorID a_id, TensorID b_id, const Tensor& normed, Tensor& out, const GemmContext& ctx);
    void kda_scan_(int layer, const InferenceState& state, KdaScanArgs a, int ssm_idx, cudaStream_t stream);

    ExecServices svc_;
    GemmRouter& gemm_;
    ExecSteering& steering_;
    NormFold& fold_;
    GdnL2Prefetch l2pf_;  // gdn.l2_prefetch
    bool attn_m1_qkv_logged_ = false;
};

}  // namespace imp
