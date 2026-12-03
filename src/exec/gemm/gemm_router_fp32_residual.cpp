// FP32-residual sandwich-norm fusion (Gemma-4 decode). Per layer the unfused
// chain is: attn_norm (+ the Q GEMM's quantize), post_attn accumulate, residual copy, MoE pre-norm,
// MoE-branch sanitize + post-norm, dense-branch sanitize + post-norm, add, post_ffn accumulate,
// layer_out_scale on FP16 and FP32. Here: post-attn launch, tail launch (carries the next layer's
// attn_norm + quantize), and the shared-MLP norm + quantize. Bits equal (tests/test_fp32_residual_norm.cu).

#include "compute/fp32_residual_norm.h"
#include "compute/gemm.h"
#include "compute/layernorm.h"
#include "core/logging.h"
#include "exec/gemm/gemm_router.h"
#include "exec/gemm_context.h"
#include "exec/layer_shape.h"
#include "exec/gemma_pli_state.h"
#include "exec/moe_ffn_context.h"
#include "exec/moe_workspace.h"
#include "exec/sae.h"
#include "memory/layer_offload.h"
#include "exec/activation_calibrator.h"
#include "exec/quant_scratch.h"
#include "exec/weight_caches.h"
#include "exec/weight_handle.h"
#include "exec/workspace.h"
#include "model/model.h"
#include "core/dispatch_policy_fwd.h"
#include "core/config/moe.h"
#include "exec/executor_debug.h"
#include "exec/executor_helpers.h"
#include "exec/executor_kernels.h"

#include <cmath>
#include <stdexcept>

namespace imp {

namespace {
bool f16_weight(const Tensor& t) { return t.data != nullptr && t.qtype == QType::F16; }
}  // namespace

bool GemmRouter::fp32_resid_fuse_ok_(int n, const GemmMode& mode) const {
    // Decode rows only (n == 1 or batched decode / verify); prefill keeps the unfused chain.
    return fp32_resid_mode_rows(mode, n) && svc_.fp32_accum_buf.get() != nullptr &&
           svc_.model->profile().fp32_residual_norms && svc_.compute_dtype == QType::F16 && !svc_.calib &&
           svc_.lora == nullptr && svc_.cvec == nullptr && svc_.sae_rows.empty() &&
           !debug_forward_enabled() && !svc_.model->config().parallel_block &&
           !svc_.model->profile().gated_residual;
}

void GemmRouter::fp32_attn_norm_(int layer, Tensor& no, int n, float eps, const GemmMode& mode,
                                 cudaStream_t stream) {
    const auto& ly = svc_.model->layer(layer);
    // The previous layer's tail already wrote no (and the Q GEMM's quantize) for this norm.
    const bool pre = prenorm_matches_(ly.attn_norm, no, n);
    if (pre)
        svc_.smallm_xq_tag.adopt(no.data, svc_.prenorm.payload.xq_gen);
    svc_.prenorm.clear();
    if (pre)
        return;
    Tensor fp32_h = svc_.view_tokens(svc_.fp32_hidden, n);
    const int d = svc_.model->config().d_model;
    if (fp32_resid_fuse_ok_(n, mode) && f16_weight(ly.attn_norm) &&
        fp32_residual_norm_fits(Fp32ResidMode::kNorm, d)) {
        uint8_t* xs = nullptr;
        float as = 1.0f;
        uint8_t* xp = smallm_producer_xq_(ly.wq_id, n, d, mode, stream, &xs, &as);
        Fp32ResidArgs a;
        a.d_model = d;
        a.eps = eps;
        a.w_off = svc_.norm_w_off;
        a.fp32 = static_cast<float*>(fp32_h.data);
        a.w_norm = static_cast<const half*>(ly.attn_norm.data);
        a.no_out = static_cast<half*>(no.data);
        a.xq_packed = xp;
        a.xq_scales = xs;
        a.act_scale = as;
        if (fp32_residual_norm(Fp32ResidMode::kNorm, a, n, stream)) {
            if (xp != nullptr)
                svc_.smallm_xq_tag.stamp_producer(no.data, n, d, as);
            return;
        }
    }
    rmsnorm_fp32_to_fp16(fp32_h, ly.attn_norm, no, eps, stream, svc_.norm_w_off);
}

bool GemmRouter::fp32_post_attn_fused_(int layer, const Tensor& po, int n, const GemmMode& mode,
                                       cudaStream_t stream) {
    const auto& cfg = svc_.model->config();
    const auto& ly = svc_.model->layer(layer);
    // The MoE phase-2 norm this launch takes over: sandwich models read ffn_pre_norm_2 (Gemma-4).
    if (!fp32_resid_fuse_ok_(n, mode) || !layer_is_moe(ly) || moe_section(svc_.dispatch_policy()).skip ||
        !svc_.model->profile().sandwich_norms || !f16_weight(ly.ffn_pre_norm_2) ||
        !f16_weight(ly.post_attn_norm) || po.qtype != QType::F16 ||
        !fp32_residual_norm_fits(Fp32ResidMode::kPostAttn, cfg.d_model))
        return false;
    Tensor h = svc_.view_tokens(svc_.hidden, n);
    Tensor r = svc_.view_tokens(svc_.residual, n);
    Tensor no = svc_.view_tokens(svc_.norm_out, n);
    Fp32ResidArgs a;
    a.d_model = cfg.d_model;
    a.eps = cfg.rms_norm_eps;
    a.w_off = svc_.norm_w_off;
    a.in_a = static_cast<const half*>(po.data);
    a.w_accum = static_cast<const half*>(ly.post_attn_norm.data);
    a.fp32 = static_cast<float*>(svc_.view_tokens(svc_.fp32_hidden, n).data);
    a.h_out = static_cast<half*>(h.data);
    a.r_out = static_cast<half*>(r.data);
    a.w_norm = static_cast<const half*>(ly.ffn_pre_norm_2.data);
    a.no_out = static_cast<half*>(no.data);
    // Gemma-4 scaled router, rows >= 2 (n == 1 keeps its FP32 router input): moe_router_in_fp16_'s
    // norm reads the same FP32 row, so it shares this launch's inv_rms.
    const bool router = n >= 2 && svc_.model->profile().scaled_router_norm &&
                        f16_weight(ly.ffn_gate_inp_scale) && svc_.moe.scatter_out.data != nullptr &&
                        svc_.compute_dtype == QType::F16;
    if (router) {
        a.w_norm2 = static_cast<const half*>(ly.ffn_gate_inp_scale.data);
        a.w_off2 = 0.0f;
        a.no2_out = static_cast<half*>(svc_.moe.scatter_out.data);
        a.no2_scale = 1.0f / std::sqrt(static_cast<float>(cfg.d_model));
    }
    if (!fp32_residual_norm(Fp32ResidMode::kPostAttn, a, n, stream))
        return false;
    // moe_ffn_phase2_state_and_norm_ skips its residual copy and norm on this match, the router its norm.
    svc_.prenorm.stamp(no.data, ly.ffn_pre_norm_2.data, n, {0, router ? svc_.moe.scatter_out.data : nullptr});
    return true;
}

void GemmRouter::fp32_post_attn_(int layer, const Tensor& po, Tensor& h, Tensor& fp32_h, int n, float eps,
                                 const GemmMode& mode, cudaStream_t stream) {
    if (fp32_post_attn_fused_(layer, po, n, mode, stream))
        return;
    // FP32 residual += post_attn_norm(po), h = FP16 view of it.
    rmsnorm_fp32_accum_to_fp16(static_cast<const half*>(po.data),
                               static_cast<const half*>(svc_.model->layer(layer).post_attn_norm.data),
                               static_cast<float*>(fp32_h.data), static_cast<half*>(h.data), n,
                               svc_.model->config().d_model, eps, svc_.norm_w_off, stream);
}

bool GemmRouter::moe_take_prenorm_(const Tensor& norm_w, MoeFfnContext& ctx) {
    if (!svc_.model->profile().fp32_residual_norms || svc_.fp32_accum_buf.get() == nullptr ||
        !prenorm_matches_(norm_w, ctx.no, ctx.n))
        return false;
    ctx.router_prenormed = svc_.prenorm.payload.router != nullptr &&
                           svc_.prenorm.payload.router == svc_.moe.scatter_out.data;
    svc_.prenorm.clear();
    return true;
}

void GemmRouter::moe_fp32_prenorm_(const Tensor& norm_w, MoeFfnContext& ctx, bool prenormed,
                                   cudaStream_t stream) {
    // Gemma-4 FP32 accum: read the FP32 residual directly, no FP16 round-trip.
    if (!prenormed) {
        Tensor fp32_h = svc_.view_tokens(svc_.fp32_hidden, ctx.n);
        rmsnorm_fp32_to_fp16(fp32_h, norm_w, ctx.no, ctx.eps, stream, svc_.norm_w_off);
    }
    // Populate Q8_1 buffer from FP16 norm_out for dp4a decode path
    if (ctx.n == 1 && svc_.qscratch.q8_1_buf.data() != nullptr && svc_.qscratch.d8_buf.data() != nullptr) {
        quantize_fp16_to_q8_1(static_cast<const half*>(ctx.no.data), svc_.qscratch.q8_1_buf.data(),
                              svc_.qscratch.d8_buf.data(), ctx.d, stream);
    }
}

bool GemmRouter::fp32_tail_ok_(int layer, int n, const GemmMode& mode) const {
    const auto& prof = svc_.model->profile();
    const auto& ly = svc_.model->layer(layer);
    return fp32_resid_fuse_ok_(n, mode) && prof.sandwich_norms && prof.sanitize_ffn_fp16 &&
           f16_weight(ly.ffn_post_norm_2) && f16_weight(ly.ffn_post_norm_1) && f16_weight(ly.post_ffn_norm) &&
           f16_weight(ly.ffn_pre_norm_2) && f16_weight(ly.ffn_norm) && ly.w_up_shared.data != nullptr &&
           ly.shared_expert_gate_inp.data == nullptr && !svc_.shexp_pending &&
           (svc_.gpli.inputs.data == nullptr || ly.pli_gate.data == nullptr) &&
           fp32_residual_norm_fits(Fp32ResidMode::kTail, svc_.model->config().d_model);
}

void GemmRouter::fp32_tail_fused_(int layer, Tensor& h, const Tensor& sd, int n, const GemmMode& mode,
                                  cudaStream_t stream) {
    const auto& cfg = svc_.model->config();
    const auto& prof = svc_.model->profile();
    const auto& ly = svc_.model->layer(layer);
    const int d = cfg.d_model;
    Fp32ResidArgs a;
    a.d_model = d;
    a.eps = cfg.rms_norm_eps;
    a.w_off = svc_.norm_w_off;
    a.in_a = static_cast<const half*>(h.data);
    a.w_a = static_cast<const half*>(ly.ffn_post_norm_2.data);
    a.in_b = static_cast<const half*>(sd.data);
    a.w_b = static_cast<const half*>(ly.ffn_post_norm_1.data);
    a.w_accum = static_cast<const half*>(ly.post_ffn_norm.data);
    a.fp32 = static_cast<float*>(svc_.view_tokens(svc_.fp32_hidden, n).data);
    a.h_out = static_cast<half*>(h.data);
    // The forward's layer_out_scale block scales only a device-resident scalar.
    if (ly.layer_out_scale.data != nullptr && ly.layer_out_scale.on_device)
        a.layer_scale = static_cast<const half*>(ly.layer_out_scale.data);
    // Next layer's attention norm: only where its Q/K/V input comes from fp32_attn_norm_ (rows >= 2:
    // n == 1 takes the fused NVFP4 QKV GEMV on the FP16 view).
    const int nl = layer + 1;
    const bool next = n >= 2 && nl < cfg.n_layers && svc_.offload_mgr == nullptr &&
                      layer_is_attention(svc_.model->layer(nl)) && !layer_is_gdn(svc_.model->layer(nl)) &&
                      !layer_is_ssm(svc_.model->layer(nl)) &&
                      prof.attn_variant != ModelProfile::AttnVariant::MLA &&
                      attn_post_norm(svc_.model->layer(nl)) && f16_weight(svc_.model->layer(nl).attn_norm);
    Tensor no = svc_.view_tokens(svc_.norm_out, n);
    uint8_t* xp = nullptr;
    uint8_t* xs = nullptr;
    if (next) {
        a.w_norm = static_cast<const half*>(svc_.model->layer(nl).attn_norm.data);
        a.no_out = static_cast<half*>(no.data);
        float as = 1.0f;
        xp = smallm_producer_xq_(svc_.model->layer(nl).wq_id, n, d, mode, stream, &xs, &as);
        a.xq_packed = xp;
        a.xq_scales = xs;
        a.act_scale = as;
    }
    if (!fp32_residual_norm(Fp32ResidMode::kTail, a, n, stream))
        throw std::runtime_error("fp32_tail_fused_: launch refused inside fp32_tail_ok_'s envelope");
    svc_.fp32_tail_layer = layer;
    if (!next)
        return;
    if (xp != nullptr)
        svc_.smallm_xq_tag.stamp_producer(no.data, n, d, a.act_scale);
    svc_.prenorm.stamp(no.data, svc_.model->layer(nl).attn_norm.data, n,
                       {xp != nullptr ? svc_.smallm_xq_tag.producer_gen : 0, nullptr});
}

}  // namespace imp
