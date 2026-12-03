#include "exec/executor.h"
#include "exec/executor_ffn_pass.h"
#include "lora/lora_adapter.h"
#include "exec/executor_kernels.h"
#include "exec/executor_kernels.cuh"
#include "exec/executor_gemv_helpers.h"
#include "exec/executor_helpers.h"
#include "exec/gemm_context.h"
#include "exec/weight_tier_entries.h"
#include "compute/layernorm.h"
#include "compute/gemm.h"
#include "compute/gemm_q6k.h"
#include "compute/gemv_dp4a_multi.h"
#include "compute/nvfp4_sfatom_quant.h"
#include "compute/activation.h"
#include "compute/dispatch_record.h"
#include "compute/hadamard.h"
#include "quant/quant_gemm.h"
#include "quant/dequant_gpu.h"
#include "quant/fp8_quant.h"
#include "quant/nvfp4_gemm.h"
#include "quant/mxfp4_gemm.h"
#include "core/log_once.h"
#include "core/logging.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>

namespace imp {

// dispatch_gemv_residual: from executor_gemv_helpers.h

// Down-projection context: the act-quant hint when the SwiGLU kernel already quantized `so`.
static GemmContext prequant_hint(const GemmContext& ctx, bool prequant, const Tensor& so, int n) {
    return prequant ? ctx.with_act_quant_hint(so.data, n, static_cast<int>(so.shape[1])) : ctx;
}

// Mixed-type gate/up (UD GGUF) on the one Q8_1 input: one gemv_dp4a_multi launch instead of two GEMVs
// false = a type it does not serve, nothing launched.
static bool ffn_gate_up_dp4a_multi(const Tensor& w_gate, const Tensor& w_up, const block_q8_1* q8,
                                   const float* d8, Tensor& go, Tensor& uo, int d, cudaStream_t stream) {
    if (!gemv_dp4a_multi_supports(w_gate.qtype, d) || !gemv_dp4a_multi_supports(w_up.qtype, d))
        return false;
    const Dp4aGemvSeg segs[2] = {{w_gate.data, w_gate.qtype, static_cast<half*>(go.data),
                                  static_cast<int>(w_gate.shape[0])},
                                 {w_up.data, w_up.qtype, static_cast<half*>(uo.data),
                                  static_cast<int>(w_up.shape[0])}};
    if (!gemv_dp4a_multi(segs, 2, q8, d8, d, stream))
        return false;
    const TensorKind kinds[2] = {TensorKind::W_GATE, TensorKind::W_UP};
    dispatch_record::set_dense_each(kinds, 2, DensePath::DP4A_MULTI_M1);
    static LogOnce logged;  // activity proof, once
    if (logged.first()) {
        IMP_LOG_INFO("FFN M=1 mixed-type gate|up dp4a multi GEMV ACTIVE (%s + %s, K=%d)",
                     qtype_name(w_gate.qtype), qtype_name(w_up.qtype), d);
    }
    return true;
}

// ---------------------------------------------------------------------------
// FFN sub-pass for one layer
// ---------------------------------------------------------------------------

void GraphExecutor::run_ffn(int layer, cudaStream_t stream) {
    // Configure shared workspace for dense FFN phase
    planner_.configure_ffn_workspace(ws_.shared_max_tokens());
    FfnLayerPass pass{*this, layer, stream};
    pass.run();
}

// Phases in the historical statement order: views -> L2 hint -> down plan -> gate/up -> down -> LoRA.
void FfnLayerPass::run() {
    bind_views();
    set_l2_hint();
    plan_down_fusion_m1();
    plan_down_fusion_beta1();
    save_residual_if_unfused();

    // GemmContext for all weight GEMM dispatches in this function.
    ctx = ex.gemm_.gemm_ctx_(stream);
    ex.gemm_.swiglu_epi_ = {};  // set by gate_up_prefill_ when the up epilogue wrote the down input

    gate_up();
    down();
    lora_down();

    // Clear L2 streaming hint so subsequent layers start with default policy.
    clear_l2_policy(stream);
}

void FfnLayerPass::bind_views() {
    // cur_n_tokens_ is set by forward_logits before the layer loop.
    n = ex.cur_n_tokens_;
    eps = cfg.rms_norm_eps;

    h = ex.svc_.view_tokens(ex.hidden_, n);
    r = ex.svc_.view_tokens(ex.residual_, n);
    no = ex.svc_.block_norm_view(n);
    go = ex.svc_.view_tokens(ex.gate_out_, n);
    uo = ex.svc_.view_tokens(ex.up_out_, n);
    so = ex.svc_.view_tokens(ex.swiglu_out_, n);
    fo = ex.svc_.view_tokens(ex.ffn_out_, n);
}

// L2 streaming hint: deprioritize FFN weight data in L2 to preserve cached
// activations and KV data from prior layers.  The access policy window covers
// the address span of the three weight tensors (gate, up, down).
void FfnLayerPass::set_l2_hint() {
    const char* lo = static_cast<const char*>(ly.w_gate.data);
    const char* hi = lo;
    auto update = [&](const void* p, size_t sz) {
        if (!p)
            return;
        auto* cp = static_cast<const char*>(p);
        lo = std::min(lo, cp);
        hi = std::max(hi, cp + sz);
    };
    if (!ly.w_gate.dropped_source)
        update(ly.w_gate.data, ly.w_gate.nbytes());
    if (!ly.w_up.dropped_source)
        update(ly.w_up.data, ly.w_up.nbytes());
    if (!ly.w_down.dropped_source)
        update(ly.w_down.data, ly.w_down.nbytes());
    if (lo < hi)
        set_l2_streaming(stream, lo, static_cast<size_t>(hi - lo));
}

// 1. Save residual (skip if fused down-proj+residual will handle it).
//    For FP32 accumulator path: residual is kept in fp32_hidden_, skip FP16 copy.
// Qwen3.5: uses post_attn_norm instead of ffn_norm (ffn_norm is null)
void FfnLayerPass::plan_down_fusion_m1() {
    ffn_norm_w = &ffn_norm_weight(ly);
    has_post_ffn_norm = (ly.post_ffn_norm.data != nullptr);
    using_fp32_accum = (ex.fp32_accum_buf_.get() != nullptr && has_post_ffn_norm);

    // Fetch handles for w_down (used in multiple fuse-flag decisions below).
    hwd = handle_of(ly.w_down_id);
    wd_tier = hwd ? hwd->primary_tier : StorageTier::Undefined;

    will_fuse_down_mxfp4 = (!has_post_ffn_norm && n == 1 && h.qtype == QType::F16 &&
                            wd_tier == StorageTier::MXFP4 && hwd->payload.mxfp4.linear_scales != nullptr);
    // NVFP4 down: primary tier OR Phase-3 secondary NVFP4 decode cache
    // (Q8_0/Q6_K/Q5_K models). c8763ad refactor dropped the secondary check.
    wd_nv_e = nvfp4_entry_of(hwd);
    wd_nvfp4_secondary = (wd_nv_e != nullptr);
    will_fuse_down_nvfp4 = (!has_post_ffn_norm && !will_fuse_down_mxfp4 && n == 1 && h.qtype == QType::F16 &&
                            (wd_tier == StorageTier::NVFP4_LINEAR || wd_nvfp4_secondary));
    will_fuse_down_residual = (!has_post_ffn_norm && !will_fuse_down_nvfp4 && n == 1 &&
                               ex.qscratch_.q8_1_buf.data() != nullptr &&
                               ex.qscratch_.d8_buf.data() != nullptr && h.qtype == QType::F16 &&
                               is_dp4a_qtype(ly.w_down.qtype));
}

void FfnLayerPass::plan_down_fusion_beta1() {
    // gemm.fp8_smallm_m1: one FP8 decode row accumulates into hidden like n > 1.
    will_fuse_down_beta1 = (!has_post_ffn_norm && !will_fuse_down_residual && !will_fuse_down_nvfp4 &&
                            fp8_beta1_rows(n, ex.fp8x8_min_rows_, wd_tier) &&
                            (wd_tier == StorageTier::FP16 || wd_tier == StorageTier::FP8));
    will_fuse_down_dequant_beta1 = (!has_post_ffn_norm && !will_fuse_down_residual && !will_fuse_down_nvfp4 &&
                                    !will_fuse_down_beta1 && n > 1 && ex.qscratch_.dequant.get() != nullptr &&
                                    dequant_gpu_supported(ly.w_down.qtype));
}

void FfnLayerPass::save_residual_if_unfused() {
    if (!will_fuse_down_residual && !will_fuse_down_beta1 && !will_fuse_down_dequant_beta1 &&
        !will_fuse_down_nvfp4 && !will_fuse_down_mxfp4 && !using_fp32_accum) {
        ex.gemm_.save_residual_(r, h, *ffn_norm_w, no, n,
                                stream);  // skipped when the producer saved it (#2414)
    }
}

// 3. Gate and Up projections
//    For decode (n=1): fuse RMSNorm→Q8_1→GEMV to avoid redundant quantization.
void FfnLayerPass::gate_up() {
    auto* q8 = ex.qscratch_.q8_1_buf.data();
    int d = static_cast<int>(h.shape[1]);
    // Fetch handles for w_gate and w_up
    const WeightHandle* hwg = handle_of(ly.w_gate_id);
    const WeightHandle* hwu = handle_of(ly.w_up_id);

    // MXFP4 gate+up decode path
    bool mxfp4_ffn = (n == 1 && mxfp4_linear_tier(hwg) && mxfp4_linear_tier(hwu));
    // NVFP4 gate+up decode path: primary tier OR Phase-3 secondary cache
    const NvFP4CacheEntry* nv_g_e = nvfp4_entry_of(hwg);
    const NvFP4CacheEntry* nv_u_e = nvfp4_entry_of(hwu);
    const bool wg_is_nvfp4 = nvfp4_tier_or_entry(hwg, nv_g_e);
    const bool wu_is_nvfp4 = nvfp4_tier_or_entry(hwu, nv_u_e);
    bool nvfp4_ffn = (n == 1 && wg_is_nvfp4 && wu_is_nvfp4);
    bool fused_ffn_norm = (n == 1 && q8 != nullptr && ex.qscratch_.d8_buf.data() != nullptr &&
                           h.qtype == QType::F16 && is_dp4a_qtype(ly.w_gate.qtype) &&
                           is_dp4a_qtype(ly.w_up.qtype));
    if (mxfp4_ffn) {
        gate_up_mxfp4(hwg, hwu);
    } else if (nvfp4_ffn) {
        gate_up_nvfp4(hwg, hwu, nv_g_e, nv_u_e);
    } else if (fused_ffn_norm) {
        gate_up_dp4a(q8, d);
    } else {
        gate_up_gemm(hwg, hwu);
    }

    // LoRA deltas on gate/up: every arm above materializes the normed FFN
    // input in `no` (the fused dp4a arm side-writes it), and go/uo hold
    // the raw projection outputs before the activation.
    if (ex.lora_) {
        if (const LoraWeights* w = ex.lora_->get(layer, LoraProj::GATE))
            ex.steering().lora_delta_(*w, no.data, go.data, n, stream);
        if (const LoraWeights* w = ex.lora_->get(layer, LoraProj::UP))
            ex.steering().lora_delta_(*w, no.data, uo.data, n, stream);
    }
}

// MXFP4 gate+up: RMSNorm, optional Hadamard, then MXFP4 fused GEMV
void FfnLayerPass::gate_up_mxfp4(const WeightHandle* hwg, const WeightHandle* hwu) {
    rmsnorm(h, *ffn_norm_w, no, eps, stream, ex.norm_w_off_);
    int ffn_rows = static_cast<int>(ly.w_gate.shape[0]);
    int d = static_cast<int>(h.shape[1]);
    int hbs = hwg->payload.mxfp4.hadamard_bs;
    if (hbs > 0 && hadamard_block_size_valid(hbs))
        hadamard_transform_fp16(static_cast<const half*>(no.data), static_cast<half*>(no.data), 1, d, hbs,
                                stream);
    // Reconstruct MxFP4SfAtomWeight structs from handle payloads.
    auto make_mxfp4 = [](const WeightHandle* hw) {
        MxFP4SfAtomWeight mw{};
        mw.data = hw->payload.mxfp4.weight;
        mw.scale_factors = hw->payload.mxfp4.scales;
        mw.linear_scales = hw->payload.mxfp4.linear_scales;
        mw.hadamard_bs = hw->payload.mxfp4.hadamard_bs;
        return mw;
    };
    auto mw_g = make_mxfp4(hwg);
    auto mw_u = make_mxfp4(hwu);
    gemv_mxfp4_gate_up_fused(mw_g, mw_u, static_cast<const half*>(no.data), static_cast<half*>(go.data),
                             static_cast<half*>(uo.data), ffn_rows, d, stream);
    ex.gemm_.record_dense_({ly.w_gate_id, ly.w_up_id}, DensePath::GATE_UP_GEMV_MXFP4);
}

// NVFP4 gate+up: RMSNorm to FP16 (or folded into the producer), then NVFP4 fused GEMV
void FfnLayerPass::gate_up_nvfp4(const WeightHandle* hwg, const WeightHandle* hwu,
                                 const NvFP4CacheEntry* nv_g_e, const NvFP4CacheEntry* nv_u_e) {
    const bool nv_g_secondary = (nv_g_e != nullptr);
    const bool nv_u_secondary = (nv_u_e != nullptr);
    int d = static_cast<int>(h.shape[1]);
    const NvFP4NormFoldIn ffn_fold = ex.fold_.norm_fold_or_norm_(true, h, *ffn_norm_w, no, kInvalidTensorID,
                                                                 n, eps, ctx.mode, stream);
    int ffn_rows = static_cast<int>(ly.w_gate.shape[0]);
    // Pick source: secondary NVFP4 cache (Q8_0/Q6_K/Q5_K) is already a
    // populated struct; primary-tier handle needs reconstruction.
    auto from_handle = [](const WeightHandle* hw) {
        NvFP4QuantResult tmp;
        tmp.packed_data = hw->payload.nvfp4.data;
        tmp.micro_scales = hw->payload.nvfp4.block_scales;
        tmp.tensor_scale = (hw->payload.nvfp4.tensor_scale != nullptr) ? *hw->payload.nvfp4.tensor_scale
                                                                       : 1.0f;
        tmp.N = static_cast<int>(hw->shape[0]);
        tmp.K = static_cast<int64_t>(static_cast<int>(hw->shape[1])) * 2;
        return tmp;
    };
    // NOLINTNEXTLINE(cppcoreguidelines-slicing): the base is the view (weight_cache_entries.h)
    NvFP4QuantResult nv_g = nv_g_secondary ? NvFP4QuantResult(*nv_g_e) : from_handle(hwg);
    // NOLINTNEXTLINE(cppcoreguidelines-slicing): the base is the view (weight_cache_entries.h)
    NvFP4QuantResult nv_u = nv_u_secondary ? NvFP4QuantResult(*nv_u_e) : from_handle(hwu);
    gemv_nvfp4_gate_up_fused(nv_g, nv_u, static_cast<const half*>(no.data), static_cast<half*>(go.data),
                             static_cast<half*>(uo.data), ffn_rows, d, stream, ffn_fold);
    ex.gemm_.record_dense_({ly.w_gate_id, ly.w_up_id}, DensePath::GATE_UP_GEMV_NVFP4);
}

// Fused RMSNorm + Q8_1: quantize once, use for both gate and up
void FfnLayerPass::gate_up_dp4a(block_q8_1* q8, int d) {
    rmsnorm_quantize_q8_1(static_cast<const half*>(h.data), static_cast<const half*>(ffn_norm_w->data), q8,
                          ex.qscratch_.d8_buf.data(), static_cast<half*>(no.data), d, eps, stream,
                          ex.norm_w_off_);
    // Fused gate+up GEMV reads both weights in one format: mixed types (UD GGUF, e.g.
    // Q4_K gate + IQ4_XS up) run one dp4a GEMV each on the same Q8_1 input.
    int ffn_rows = static_cast<int>(ly.w_gate.shape[0]);
    if (ly.w_up.qtype == ly.w_gate.qtype) {
        gemv_gate_up_fused(ly.w_gate.data, ly.w_up.data, q8, ex.qscratch_.d8_buf.data(),
                           static_cast<half*>(go.data), static_cast<half*>(uo.data), ffn_rows, d,
                           ly.w_gate.qtype, stream);
        ex.gemm_.record_dense_({ly.w_gate_id, ly.w_up_id}, DensePath::GATE_UP_DP4A);
    } else if (!ffn_gate_up_dp4a_multi(ly.w_gate, ly.w_up, q8, ex.qscratch_.d8_buf.data(), go, uo, d,
                                       stream)) {
        dispatch_dp4a_gemv(ly.w_gate.qtype, ly.w_gate.data, q8, ex.qscratch_.d8_buf.data(),
                           static_cast<half*>(go.data), ffn_rows, d, stream);
        dispatch_dp4a_gemv(ly.w_up.qtype, ly.w_up.data, q8, ex.qscratch_.d8_buf.data(),
                           static_cast<half*>(uo.data), static_cast<int>(ly.w_up.shape[0]), d, stream);
        ex.gemm_.record_dense_({ly.w_gate_id, ly.w_up_id}, DensePath::DP4A_GEMV);
    }
}

void FfnLayerPass::gate_up_gemm(const WeightHandle* hwg, const WeightHandle* hwu) {
    // Producer fusion: quantize into the small-M scratch inside the
    // norm kernel when gate will take that route (batched decode,
    // NVFP4_SFATOM tier); falls back to plain rmsnorm.
    ex.gemm_.rmsnorm_for_smallm_(h, *ffn_norm_w, no, ly.w_gate_id, n, eps, ctx.mode, stream, ex.norm_w_off_);

    // FP8 prefill path: quantize norm_out→FP8 once, 2 separate FP8 GEMMs
    const bool fp8_ffn = (n >= ex.fp8x8_min_rows_ && !ctx.mode.force_fp16 && fp8_tier(hwg) && fp8_tier(hwu));
    const Fp8ActScale fp8_a_scale = fp8_ffn ? ex.gemm_.quantize_act_fp8_(*hwg, no, stream) : Fp8ActScale{};
    if (fp8_a_scale) {
        // Reconstruct FP8 weight tensors from handle payloads.
        auto make_fp8_tensor = [](const WeightHandle* hw) {
            int64_t wshape[2] = {hw->shape[0], hw->shape[1]};
            return Tensor(hw->payload.fp8.data, QType::FP8_E4M3, 2, wshape, true);
        };
        Tensor fp8_no(ex.qscratch_.fp8_act.get(), QType::FP8_E4M3, no.ndim, no.shape, true);
        Tensor fp8_tg = make_fp8_tensor(hwg);
        Tensor fp8_tu = make_fp8_tensor(hwu);
        const Tensor w2[2] = {fp8_tg, fp8_tu};
        Tensor* const o2[2] = {&go, &uo};
        const float* const s2[2] = {hwg->payload.fp8.d_scale, hwu->payload.fp8.d_scale};
        const TensorID i2[2] = {ly.w_gate_id, ly.w_up_id};
        ex.gemm_.gemm_fp8x8_multi_(i2, fp8_no, w2, o2, s2, 2, fp8_a_scale, ctx.mode, stream);
        return;
    }
    // Read fused gate+up via WeightRegistry handle — the wcache_
    // map is no longer the lookup mechanism (it remains the
    // storage owner; cleanup happens via wcache_.clear()).
    const Tensor* fused_gu = nullptr;
    Tensor fused_from_handle;
    if (ly.fused_gate_up_id != kInvalidTensorID) {
        const auto& h = ex.registry_.handle(ly.fused_gate_up_id);
        if (h.payload.fp16.data) {
            fused_from_handle = Tensor(h.payload.fp16.data, QType::F16, 2, h.shape, true);
            fused_gu = &fused_from_handle;
        }
    }
    if (n > 1 && fused_gu) {
        // Batched gate+up: single cuBLAS call for both projections
        gemm_pair_batched(no, *fused_gu, go, uo, stream);
        ex.gemm_.record_dense_({ly.w_gate_id, ly.w_up_id}, DensePath::FP16_PAIR_BATCHED);
    } else if (ex.gemm_.try_smallm_pair_dispatch_(ly.w_gate_id, ly.w_up_id, no, go, uo, ctx)) {
        // Batched-decode sibling pair: gate and up in ONE smallm
        // v2 launch (same quantized activation, two weight sets).
    } else {
        ex.gemm_.gate_up_prefill_(ly, no, go, uo, n, ctx);
    }
}

// Gated activation + down projection + residual add. Decode (n=1, dp4a):
// fuse activation->Q8_1->GEMV+residual. SwiGLU: swiglu_quantize_q8_1 fuses
// activation+Q8_1 in one kernel, no intermediate FP16 buffer.
void FfnLayerPass::down() {
    auto* q8 = ex.qscratch_.q8_1_buf.data();
    bool fused_down_residual = (!has_post_ffn_norm && n == 1 && q8 != nullptr &&
                                ex.qscratch_.d8_buf.data() != nullptr && so.qtype == QType::F16 &&
                                is_dp4a_qtype(ly.w_down.qtype));
    if (will_fuse_down_mxfp4) {
        down_mxfp4();
    } else if (will_fuse_down_nvfp4) {
        down_nvfp4();
    } else if (fused_down_residual) {
        down_dp4a_residual(q8);
    } else {
        down_fp32_post_norm_or_gemm(q8);
    }
}

void FfnLayerPass::down_mxfp4() {
    int K_d = static_cast<int>(ly.w_down.shape[1]);
    int M_d = static_cast<int>(ly.w_down.shape[0]);
    // Reconstruct MxFP4SfAtomWeight from handle payload.
    MxFP4SfAtomWeight wd_mxfp4{};
    wd_mxfp4.data = hwd->payload.mxfp4.weight;
    wd_mxfp4.scale_factors = hwd->payload.mxfp4.scales;
    wd_mxfp4.linear_scales = hwd->payload.mxfp4.linear_scales;
    wd_mxfp4.hadamard_bs = hwd->payload.mxfp4.hadamard_bs;
    // MXFP4 fused SwiGLU/GeGLU + GEMV + residual
    int hbs = wd_mxfp4.hadamard_bs;
    if (hbs > 0 && hadamard_block_size_valid(hbs)) {
        // Hadamard: can't fuse SwiGLU with GEMV — need rotation between them
        if (cfg.ffn_activation != FFNActivation::GEGLU) {
            swiglu(go, uo, so, stream);
        } else {
            geglu(go, uo, so, stream);
        }
        hadamard_transform_fp16(static_cast<const half*>(so.data), static_cast<half*>(so.data), 1, K_d, hbs,
                                stream);
        gemv_mxfp4_residual(wd_mxfp4, static_cast<const half*>(so.data), static_cast<half*>(h.data),
                            static_cast<const half*>(h.data), M_d, K_d, stream);
    } else if (cfg.ffn_activation != FFNActivation::GEGLU) {
        gemv_mxfp4_swiglu_residual(wd_mxfp4, static_cast<const half*>(go.data),
                                   static_cast<const half*>(uo.data), static_cast<half*>(h.data),
                                   static_cast<const half*>(h.data), M_d, K_d, stream);
    } else {
        gemv_mxfp4_geglu_residual(wd_mxfp4, static_cast<const half*>(go.data),
                                  static_cast<const half*>(uo.data), static_cast<half*>(h.data),
                                  static_cast<const half*>(h.data), M_d, K_d, stream);
    }
    ex.gemm_.record_dense_({ly.w_down_id}, DensePath::GEMV_MXFP4_RESIDUAL);
}

void FfnLayerPass::down_nvfp4() {
    // Pick source: secondary NVFP4 cache (Q8_0/Q6_K/Q5_K decode path)
    // is already a populated struct; primary-tier handle needs reconstruction.
    NvFP4QuantResult wd_nvfp4;
    if (wd_nvfp4_secondary) {
        // NOLINTNEXTLINE(cppcoreguidelines-slicing): the base is the view (weight_cache_entries.h)
        wd_nvfp4 = *wd_nv_e;
    } else {
        wd_nvfp4.packed_data = hwd->payload.nvfp4.data;
        wd_nvfp4.micro_scales = hwd->payload.nvfp4.block_scales;
        wd_nvfp4.tensor_scale = (hwd->payload.nvfp4.tensor_scale != nullptr)
                                    ? *hwd->payload.nvfp4.tensor_scale
                                    : 1.0f;
        wd_nvfp4.N = static_cast<int>(hwd->shape[0]);
        wd_nvfp4.K = static_cast<int64_t>(static_cast<int>(hwd->shape[1])) * 2;  // packed → logical K
    }
    int K_d = wd_nvfp4.K;
    int M_d = wd_nvfp4.N;
    int n_mb_d = K_d / 16;
    if (n_mb_d <= 512) {
        // Small K: fused SwiGLU/GeGLU + NVFP4 GEMV + residual (MR path)
        if (cfg.ffn_activation != FFNActivation::GEGLU) {
            gemv_nvfp4_swiglu_residual(wd_nvfp4, static_cast<const half*>(go.data),
                                       static_cast<const half*>(uo.data), static_cast<half*>(h.data),
                                       static_cast<const half*>(h.data), M_d, K_d, stream);
        } else {
            gemv_nvfp4_geglu_residual(wd_nvfp4, static_cast<const half*>(go.data),
                                      static_cast<const half*>(uo.data), static_cast<half*>(h.data),
                                      static_cast<const half*>(h.data), M_d, K_d, stream);
        }
    } else {
        // Large K (e.g. 12288): split activation + GEMV. The fused kernel's
        // silu/gelu compute dominates at large K, while the separate vectorized
        // activation kernel is cheap and the GEMV then uses prmt dequant (no smem LUT, no bank
        // conflicts).
        if (cfg.ffn_activation != FFNActivation::GEGLU) {
            swiglu(go, uo, so, stream);
        } else {
            geglu(go, uo, so, stream);
        }
        gemv_nvfp4_residual(wd_nvfp4, static_cast<const half*>(so.data), static_cast<half*>(h.data),
                            static_cast<const half*>(h.data), M_d, K_d, stream,
                            ex.fold_.norm_fold_arm_(layer, /*after_ffn=*/true, no));
    }
    ex.gemm_.record_dense_({ly.w_down_id}, DensePath::GEMV_NVFP4_RESIDUAL);
}

void FfnLayerPass::down_dp4a_residual(block_q8_1* q8) {
    int K_d = static_cast<int>(ly.w_down.shape[1]);
    int M_d = static_cast<int>(ly.w_down.shape[0]);
    // Fuses activation + Q8_1 quantization into one kernel (saves a launch).
    // Fusing act+quant+GEMV further regresses: the 2-pass SwiGLU
    // recomputation doubles gate/up L2 reads while the kpar GEMV is already
    // memory-bound on weight reads. Separate quant + kpar reaches higher occupancy.
    if (cfg.ffn_activation != FFNActivation::GEGLU) {
        swiglu_quantize_q8_1(static_cast<const half*>(go.data), static_cast<const half*>(uo.data), q8,
                             ex.qscratch_.d8_buf.data(), K_d, stream);
    } else {
        geglu_quantize_q8_1(static_cast<const half*>(go.data), static_cast<const half*>(uo.data), q8,
                            ex.qscratch_.d8_buf.data(), K_d, stream);
    }
    // Use h.data as residual source (memcpy was skipped)
    const half* residual_ptr = static_cast<const half*>(h.data);
    dispatch_gemv_residual(ly.w_down.qtype, ly.w_down.data, q8, ex.qscratch_.d8_buf.data(),
                           static_cast<half*>(h.data), residual_ptr, M_d, K_d, stream);
    ex.gemm_.record_dense_({ly.w_down_id}, DensePath::DP4A_RESIDUAL);
}

void FfnLayerPass::down_fp32_post_norm_or_gemm(block_q8_1* q8) {
    if (has_post_ffn_norm && using_fp32_accum && n == 1 && wd_tier == StorageTier::NVFP4_LINEAR &&
        h.qtype == QType::F16) {
        // NVFP4 post-norm FP32 accum decode: activation → NVFP4 GEMV → post-norm.
        // ~40% less weight traffic than dp4a Q8_0 path.
        NvFP4QuantResult wd_nvfp4;
        wd_nvfp4.packed_data = hwd->payload.nvfp4.data;
        wd_nvfp4.micro_scales = hwd->payload.nvfp4.block_scales;
        wd_nvfp4.tensor_scale = (hwd->payload.nvfp4.tensor_scale != nullptr)
                                    ? *hwd->payload.nvfp4.tensor_scale
                                    : 1.0f;
        wd_nvfp4.N = static_cast<int>(hwd->shape[0]);
        wd_nvfp4.K = static_cast<int64_t>(static_cast<int>(hwd->shape[1])) * 2;  // packed → logical K
        int K_d = wd_nvfp4.K;
        int M_d = wd_nvfp4.N;
        if (cfg.ffn_activation != FFNActivation::GEGLU)
            swiglu(go, uo, so, stream);
        else
            geglu(go, uo, so, stream);
        gemv_nvfp4_kpar(wd_nvfp4, static_cast<const half*>(so.data), static_cast<half*>(fo.data), M_d, K_d,
                        stream);
        ex.gemm_.record_dense_({ly.w_down_id}, DensePath::GEMV_NVFP4);
        Tensor fp32_h = ex.svc_.view_tokens(ex.fp32_hidden_, n);
        rmsnorm_fp32_accum_to_fp16_kernel<<<n, 256, 0, stream>>>(
            static_cast<const half*>(fo.data), static_cast<const half*>(ly.post_ffn_norm.data),
            static_cast<float*>(fp32_h.data), static_cast<half*>(h.data), cfg.d_model, eps, ex.norm_w_off_);
        IMP_CUDA_CHECK_LAUNCH();
    } else if (has_post_ffn_norm && using_fp32_accum && n == 1 && q8 != nullptr &&
               ex.qscratch_.d8_buf.data() != nullptr && is_dp4a_qtype(ly.w_down.qtype)) {
        // Post-norm FP32 accum decode: fused activation→Q8_1 + GEMV + fused post-norm.
        // Saves 3 kernel launches per layer vs the fallback path.
        int K_d = static_cast<int>(ly.w_down.shape[1]);
        int M_d = static_cast<int>(ly.w_down.shape[0]);
        if (cfg.ffn_activation != FFNActivation::GEGLU)
            swiglu_quantize_q8_1(static_cast<const half*>(go.data), static_cast<const half*>(uo.data), q8,
                                 ex.qscratch_.d8_buf.data(), K_d, stream);
        else
            geglu_quantize_q8_1(static_cast<const half*>(go.data), static_cast<const half*>(uo.data), q8,
                                ex.qscratch_.d8_buf.data(), K_d, stream);
        half* fo_ptr = static_cast<half*>(fo.data);
        dispatch_dp4a_gemv(ly.w_down.qtype, ly.w_down.data, q8, ex.qscratch_.d8_buf.data(), fo_ptr, M_d, K_d,
                           stream);
        ex.gemm_.record_dense_({ly.w_down_id}, DensePath::DP4A_GEMV);
        Tensor fp32_h = ex.svc_.view_tokens(ex.fp32_hidden_, n);
        rmsnorm_fp32_accum_to_fp16_kernel<<<n, 256, 0, stream>>>(
            static_cast<const half*>(fo.data), static_cast<const half*>(ly.post_ffn_norm.data),
            static_cast<float*>(fp32_h.data), static_cast<half*>(h.data), cfg.d_model, eps, ex.norm_w_off_);
        IMP_CUDA_CHECK_LAUNCH();
    } else {
        down_gemm();
    }
}

// Non-dp4a paths: activation must produce FP16 intermediate in so.
void FfnLayerPass::down_gemm() {
    bool down_prequant = false;  // scratch holds quantize(so) for the SfAtom down (#2470)
    switch (cfg.ffn_activation) {
        case FFNActivation::GEGLU:
            geglu(go, uo, so, stream);
            break;
        default:
            // Producer fusion: quantize into the small-M scratch
            // inside the activation kernel when down will take that
            // route; falls back to plain swiglu.
            down_prequant = ex.gemm_.swiglu_for_smallm_(go, uo, so, ly.w_down_id, n, ctx.mode, stream);
            break;
    }
    const Fp8ActScale down_a_scale = (will_fuse_down_beta1 && !ctx.mode.force_fp16 &&
                                      wd_tier == StorageTier::FP8)
                                         ? ex.gemm_.quantize_act_fp8_(*hwd, so, stream)
                                         : Fp8ActScale{};
    if (down_a_scale) {
        // FP8 beta=1: hidden = fp8(swiglu_out) @ fp8(w_down)^T + hidden
        Tensor fp8_so(ex.qscratch_.fp8_act.get(), QType::FP8_E4M3, so.ndim, so.shape, true);
        int64_t wshape[2] = {hwd->shape[0], hwd->shape[1]};
        Tensor fp8_wd(hwd->payload.fp8.data, QType::FP8_E4M3, 2, wshape, true);
        ex.gemm_.record_dense_({ly.w_down_id},
                               ex.gemm_.gemm_fp8x8_(fp8_so, fp8_wd, h, 1.0f, down_a_scale,
                                                    hwd->payload.fp8.d_scale, ctx.mode, stream));
    } else if (will_fuse_down_beta1 && wd_tier == StorageTier::FP16) {
        // Fused: hidden = swiglu_out @ w_down^T + hidden (cuBLAS beta=1).
        ex.gemm_.gemm_via_handle_(ly.w_down_id, so, h, ctx.with_beta(1.0f));
    } else if ((will_fuse_down_beta1 || will_fuse_down_dequant_beta1) &&
               ex.qscratch_.dequant.get() != nullptr && dequant_gpu_supported(ly.w_down.qtype)) {
        // Dequant into scratch, then beta=1.0 GEMM directly into hidden (which holds residual)
        ex.gemm_.gemm_via_handle_(ly.w_down_id, so, h, ctx.with_beta(1.0f));
    } else {
        ex.gemm_.ffn_down_gemm_(ly.w_down_id, so, fo, prequant_hint(ctx, down_prequant, so, n));
        if (has_post_ffn_norm && using_fp32_accum) {
            // Post-FFN norm → FP32 accumulation (no D2D copy needed)
            Tensor fp32_h = ex.svc_.view_tokens(ex.fp32_hidden_, n);
            rmsnorm_fp32_accum_to_fp16_kernel<<<n, 256, 0, stream>>>(
                static_cast<const half*>(fo.data), static_cast<const half*>(ly.post_ffn_norm.data),
                static_cast<float*>(fp32_h.data), static_cast<half*>(h.data), cfg.d_model, eps,
                ex.norm_w_off_);
            IMP_CUDA_CHECK_LAUNCH();
        } else if (has_post_ffn_norm) {
            // Post-FFN norm + residual: h = rmsnorm(fo) + r
            // Fused: 2 ops → 1 kernel
            rmsnorm_add_residual(fo, ly.post_ffn_norm, r, h, eps, stream, ex.norm_w_off_);
        } else {
            // No post-norm: h = fo + residual, fused with the next layer's attn norm (#2414)
            ex.gemm_.ffn_residual_add_(layer, fo, r, h, no, n, eps, ctx.mode, stream);
        }
    }
}

// LoRA delta on down_proj: h already holds residual + Wd.act. Fused arms
// never materialize `so`, but go/uo are intact, so recompute the
// activation into `so` for the delta input. Sandwich-norm archs would need
// the delta inside the norm; declined in v1 (logged).
void FfnLayerPass::lora_down() {
    if (ex.lora_) {
        if (const LoraWeights* w = ex.lora_->get(layer, LoraProj::DOWN)) {
            if (!has_post_ffn_norm) {
                if (cfg.ffn_activation == FFNActivation::GEGLU)
                    geglu(go, uo, so, stream);
                else
                    swiglu(go, uo, so, stream);
                ex.steering().lora_delta_(*w, so.data, h.data, n, stream);
            } else {
                static LogOnce warned;
                if (warned.first()) {
                    IMP_LOG_WARN("LoRA: down_proj adapter on a post-ffn-norm arch is unsupported (v1) — "
                                 "delta skipped");
                }
            }
        }
    }
}

}  // namespace imp
