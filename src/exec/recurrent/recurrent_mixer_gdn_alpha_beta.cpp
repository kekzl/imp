// GDN alpha/beta at M >= 2: one launch for both instead of two cuBLAS
// GEMMs (nvjet+splitKreduce each, 4 launches/layer, none PDL-registered):
// gemm_f16_narrow_smallm (M<=32, batched decode) or gemm_f16_narrow_prefill
// (M>32), both split-K tensor-core launches. Output layout matches the
// two-call form (alpha at ssm_dt_buf_, beta at the 256-byte-aligned
// offset), so the scan is untouched.

#include "compute/gemm_f16_narrow_prefill.h"
#include "compute/gemm_f16_narrow_smallm.h"
#include "compute/gemm.h"
#include "compute/gemv_dp4a_multi.h"
#include "compute/layernorm.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "core/process_diag.h"
#include "compute/mmq_q8_imma.h"
#include "exec/activation_calibrator.h"
#include "exec/gemm/gemm_router.h"
#include "exec/gemm/norm_fold.h"
#include "exec/quant_scratch.h"
#include "exec/weight_caches.h"
#include "exec/recurrent/recurrent_mixer.h"
#include "exec/recurrent/recurrent_mixer_gdn_pass.h"
#include "exec/weight_handle.h"
#include "model/model.h"
#include "exec/gemm_context.h"
#include "exec/inference_state.h"
#include "exec/workspace_sizes.h"
#include "quant/fp8_gemv_fold.h"
#include "quant/nvfp4_gemm.h"
#include <stdexcept>

namespace imp {

namespace {

// FP16 device pointer of an FP16-resident weight: the dequant cache entry
// when the source was BF16/quantized, else the FP16 source itself (tier
// Undefined: Qwen3.8 alpha/beta are dequantized NVFP4->F16 at load and sit
// in no cache, so gemm_via_handle_ runs them through the uncached
// fallback). nullptr = not FP16-resident, or a different shape than expected.
const half* fp16_weight_ptr(const WeightHandle& h, int64_t N, int64_t K) {
    if ((h.primary_tier != StorageTier::FP16 && h.primary_tier != StorageTier::Undefined) ||
        h.shape[0] != N || h.shape[1] != K)
        return nullptr;
    if (const Fp16CacheEntry* e = h.entries.fp16; e != nullptr && e->qtype == QType::F16 && e->data)
        return static_cast<const half*>(e->data);
    if (h.source_qtype == QType::F16 && h.source_data)
        return static_cast<const half*>(h.source_data);
    return nullptr;
}

// FP16 row-major input of >= 2 rows, FP16 alpha/beta outputs of one width.
bool narrow_operands_ok(const Tensor& input, const Tensor& alpha_out, const Tensor& beta_out) {
    return input.shape[0] >= 2 && input.qtype == QType::F16 && alpha_out.qtype == QType::F16 &&
           beta_out.qtype == QType::F16 && input.stride[0] == input.shape[1] &&
           beta_out.shape[1] == alpha_out.shape[1];
}

}  // namespace

bool RecurrentMixer::try_gdn_alpha_beta_narrow_(TensorID alpha_id, TensorID beta_id, const Tensor& input,
                                                Tensor& alpha_out, Tensor& beta_out, cudaStream_t stream) {
    const int M = static_cast<int>(input.shape[0]);
    const bool prefill = M > 32;
    // runtime.deterministic: prefill at split 1 (no workspace), a row's bits independent of M.
    // cuBLAS picks its algorithm per M bucket (#2556).
    const bool det_prefill = prefill && process_diag_deterministic();
    if (prefill ? (!det_prefill && svc_.gdn_ws.ab_prefill.get() == nullptr) : svc_.gdn_ws.ab.get() == nullptr)
        return false;
    if (alpha_id == kInvalidTensorID || beta_id == kInvalidTensorID)
        return false;
    if (svc_.lora != nullptr || svc_.calib)
        return false;
    const TensorID ab_ids[2] = {alpha_id, beta_id};
    if (!narrow_operands_ok(input, alpha_out, beta_out))
        return false;
    const int64_t K = input.shape[1];
    const int64_t N = alpha_out.shape[1];
    const half* wa = fp16_weight_ptr(svc_.registry.handle(alpha_id), N, K);
    const half* wb = fp16_weight_ptr(svc_.registry.handle(beta_id), N, K);
    if (!wa || !wb) {
        if (!svc_.gdn_ws.ab_narrow_logged) {
            svc_.gdn_ws.ab_narrow_logged = true;
            const auto& h = svc_.registry.handle(alpha_id);
            IMP_LOG_INFO(
                "gdn alpha/beta narrow GEMM declined: alpha tier=%d source_qtype=%d shape=[%lld,%lld] "
                "expected [%lld,%lld] fp16_cache=%d (two-call route)",
                static_cast<int>(h.primary_tier), static_cast<int>(h.source_qtype), (long long)h.shape[0],
                (long long)h.shape[1], (long long)N, (long long)K, h.entries.fp16 != nullptr ? 1 : 0);
        }
        return false;
    }
    if (prefill) {
        const bool ok = gemm_f16_narrow_prefill(static_cast<const half*>(input.data), M, static_cast<int>(K),
                                                wa, static_cast<half*>(alpha_out.data), static_cast<int>(N),
                                                wb, static_cast<half*>(beta_out.data), static_cast<int>(N),
                                                det_prefill ? nullptr : svc_.gdn_ws.ab_prefill.get(),
                                                det_prefill ? 0 : svc_.gdn_ws.ab_prefill_bytes, stream);
        if (ok && !svc_.gdn_ws.ab_prefill_logged) {
            svc_.gdn_ws.ab_prefill_logged = true;
            IMP_LOG_INFO("gdn alpha/beta prefill GEMM ACTIVE (M=%d, K=%lld, N=%lld x 2)", M, (long long)K,
                         (long long)N);
        }
        return gemm_.record_dense_if_(ok, ab_ids, 2, DensePath::F16_NARROW);
    }
    const bool ok = gemm_f16_narrow_smallm(static_cast<const half*>(input.data), M, static_cast<int>(K), wa,
                                           static_cast<half*>(alpha_out.data), static_cast<int>(N), wb,
                                           static_cast<half*>(beta_out.data), static_cast<int>(N),
                                           svc_.gdn_ws.ab.get(), svc_.gdn_ws.ab_bytes, stream);
    if (ok && !svc_.gdn_ws.ab_narrow_logged) {
        svc_.gdn_ws.ab_narrow_logged = true;
        IMP_LOG_INFO("gdn alpha/beta narrow GEMM ACTIVE (M=%d, K=%lld, N=%lld x 2)", M, (long long)K,
                     (long long)N);
    }
    return gemm_.record_dense_if_(ok, ab_ids, 2, DensePath::F16_NARROW);
}

// Mirrors the M=1, beta=0 NVFP4 cases of gemm_via_handle_ (gemm/gemm_router_dispatch.cpp).
bool RecurrentMixer::nvfp4_decode_weight_(TensorID id, NvFP4QuantResult& out) const {
    if (id == kInvalidTensorID)
        return false;
    const WeightHandle& h = svc_.registry.handle(id);
    const StorageTier decode = (h.decode_tier == StorageTier::Undefined) ? h.primary_tier : h.decode_tier;
    if (decode == StorageTier::NVFP4_LINEAR) {
        if (h.entries.nvfp4 == nullptr)
            return false;
        // NOLINTNEXTLINE(cppcoreguidelines-slicing): the base is the view (weight_cache_entries.h)
        out = *h.entries.nvfp4;
        return true;
    }
    if (decode == StorageTier::NVFP4_SFATOM && h.source_data && h.source_scales) {
        out.packed_data = const_cast<void*>(h.source_data);
        out.micro_scales = const_cast<void*>(h.source_scales);
        out.tensor_scale = h.source_tensor_scale;
        out.N = h.shape[0];
        out.K = h.shape[1] * 2;
        return true;
    }
    return false;
}

// FP16 alpha/beta rows [N, K] for the fused M=1 input GEMV. Mixed checkpoints (NVFP4 in/gate beside
// unquantized alpha/beta, Qwen3.8-27B-NVFP4-QAD) carry the alpha|beta pack [2 * N, K], alpha rows first:
// its halves are the rows. Without a pack: the two handles' FP16 weights.
template <class Registry>
static bool gdn_ab_rows(const TransformerLayer& ly, const Registry& reg, int64_t N, int64_t K,
                        const half*& wa, const half*& wb) {
    const Tensor& ab = ly.gdn_alpha_beta_packed;
    if (ab.data) {
        if (ab.qtype != QType::F16 || ab.shape[0] != 2 * N || ab.shape[1] != K)
            return false;
        wa = static_cast<const half*>(ab.data);
        wb = wa + (N * K);
        return true;
    }
    if (ly.gdn_alpha_id == kInvalidTensorID || ly.gdn_beta_id == kInvalidTensorID)
        return false;
    wa = fp16_weight_ptr(reg.handle(ly.gdn_alpha_id), N, K);
    wb = fp16_weight_ptr(reg.handle(ly.gdn_beta_id), N, K);
    return wa && wb;
}

bool RecurrentMixer::try_gdn_input_fused_m1_(const TransformerLayer& ly, const Tensor& input, Tensor& proj,
                                             Tensor& gate_out, int n_heads, const GemmMode& mode,
                                             cudaStream_t stream, const NvFP4NormFoldIn& fold) {
    if (!m1_fusion_mode_ok(mode) || svc_.calib || n_heads <= 0)
        return false;
    if (input.shape[0] != 1 || input.qtype != QType::F16 || proj.qtype != QType::F16 ||
        gate_out.qtype != QType::F16 || svc_.compute_dtype != QType::F16 || svc_.ssm_dt_buf.data == nullptr)
        return false;
    const int64_t K = input.shape[1];
    NvFP4QuantResult w_in, w_gate;
    if (!nvfp4_decode_weight_(ly.ssm_in_id, w_in) || !nvfp4_decode_weight_(ly.gdn_gate_id, w_gate))
        return false;
    if (w_in.K != K || w_gate.K != K || w_in.N != proj.shape[1] || w_gate.N != gate_out.shape[1])
        return false;
    const int64_t N = n_heads;
    const half* wa = nullptr;
    const half* wb = nullptr;
    if (!gdn_ab_rows(ly, svc_.registry, N, K, wa, wb))
        return false;
    half* alpha_out = static_cast<half*>(svc_.ssm_dt_buf.data);
    half* beta_out = reinterpret_cast<half*>(static_cast<char*>(svc_.ssm_dt_buf.data) +
                                             exec_gdn_beta_offset(1, static_cast<int>(N), sizeof(half)));
    const bool ok = gemv_nvfp4_gdn_input_fused(w_in, w_gate, wa, wb, static_cast<int>(N),
                                               static_cast<const half*>(input.data),
                                               static_cast<half*>(proj.data),
                                               static_cast<half*>(gate_out.data), alpha_out, beta_out,
                                               static_cast<int>(K), stream, fold);
    if (ok && !svc_.gdn_ws.m1_input_logged) {
        svc_.gdn_ws.m1_input_logged = true;
        IMP_LOG_INFO("gdn M=1 fused input GEMV ACTIVE (K=%lld, rows %lld + %lld + 2 x %lld)", (long long)K,
                     (long long)w_in.N, (long long)w_gate.N, (long long)N);
    }
    const TensorID ids[4] = {ly.ssm_in_id, ly.gdn_gate_id, ly.gdn_alpha_id, ly.gdn_beta_id};
    return gemm_.record_dense_if_(ok, ids, 4, DensePath::GDN_INPUT_GEMV_NVFP4);
}

int RecurrentMixer::gdn_unpacked_input_(const TransformerLayer& ly, const Tensor& h, Tensor& no, Tensor& proj,
                                        int inner, int n_heads, float eps, const NvFP4NormFoldIn& in_fold,
                                        const GemmContext& ctx, cudaStream_t stream) {
    const int n = static_cast<int>(no.shape[0]);
    // Batched-decode sibling pair: in-projection and gate both consume `no`,
    // and the gate output buffer (ssm_z_buf_) is untouched until
    // RMSNormGated after the scan, so computing the gate here is a pure
    // reorder; one smallm v2 launch for both when both route there.
    int64_t gate_shape_early[2] = {static_cast<int64_t>(n), static_cast<int64_t>(inner)};
    Tensor gate_early(svc_.ssm_z_buf.data, svc_.compute_dtype, 2, gate_shape_early, true);
    // M=1: in_proj, gate, alpha and beta in one GEMV
    // launch; alpha/beta land in the 4-call layout of step 4 of run_gdn.
    if (try_gdn_input_fused_m1_(ly, no, proj, gate_early, n_heads, ctx.mode, stream, in_fold))
        return kGdnM1Fused | kGdnGateDone;
    // FP8 in/gate (mixed NVFP4 + FP8 checkpoints): the same four projections on the folded row.
    if (in_fold.ssq &&
        try_gdn_input_fp8_fold_m1_(ly, no, proj, gate_early, n_heads, ctx.mode, stream, in_fold))
        return kGdnM1Fused | kGdnGateDone;
    if (in_fold.ssq)
        rmsnorm(h, ly.attn_norm, no, eps, stream, svc_.norm_w_off);
    // M=1 GGUF: the dp4a-routed projections of mixed qtypes in one launch.
    int d = try_gdn_input_dp4a_m1_(ly, no, proj, gate_early, n_heads, ctx, stream);
    bool in_done = (d & kGdnDp4aIn) != 0;
    if ((d & kGdnDp4aGate) != 0)
        d |= kGdnGateDone;
    if (!in_done && (d & kGdnGateDone) == 0 &&
        gemm_.try_smallm_pair_dispatch_(ly.ssm_in_id, ly.gdn_gate_id, no, proj, gate_early, ctx)) {
        in_done = true;
        d |= kGdnGateDone;
    }
    if (!in_done)
        gemm_.gemm_via_handle_(ly.ssm_in_id, no, proj, ctx);
    return d;
}

const void* RecurrentMixer::dp4a_m1_source_(TensorID id, int64_t N, int64_t K, QType& qtype) const {
    if (id < 0 || id >= static_cast<TensorID>(svc_.registry.size()))
        return nullptr;
    const WeightHandle& h = svc_.registry.handle(id);
    const StorageTier decode = (h.decode_tier == StorageTier::Undefined) ? h.primary_tier : h.decode_tier;
    if ((decode != StorageTier::FP16 && decode != StorageTier::Undefined) || h.source_released ||
        h.source_data == nullptr || h.shape[0] != N || h.shape[1] != K ||
        !gemv_dp4a_multi_supports(h.source_qtype, static_cast<int>(K)) || h.entries.nvfp4 != nullptr ||
        h.entries.fp8 != nullptr)
        return nullptr;
    qtype = h.source_qtype;
    return h.source_data;
}

int RecurrentMixer::try_gdn_input_dp4a_m1_(const TransformerLayer& ly, const Tensor& input, Tensor& proj,
                                           Tensor& gate_out, int n_heads, const GemmContext& ctx,
                                           cudaStream_t stream) {
    if (ctx.mode.spec_verify || svc_.calib || svc_.lora != nullptr || n_heads <= 0 || ctx.force_mmvq ||
        input.shape[0] != 1 || input.qtype != QType::F16 || proj.qtype != QType::F16 ||
        gate_out.qtype != QType::F16 || svc_.ssm_dt_buf.data == nullptr ||
        ly.gdn_alpha_beta_packed.data != nullptr || svc_.qscratch.q8_1_buf.data() == nullptr ||
        svc_.qscratch.d8_buf.data() == nullptr)
        return 0;
    const int64_t K = input.shape[1];
    if (K % 32 != 0 || K / 32 > svc_.qscratch.q8_1_max_blocks)
        return 0;
    Dp4aGemvSeg segs[kDp4aMultiMaxSegs];
    int n = 0;
    TensorID seg_ids[kDp4aMultiMaxSegs];
    int done = 0;
    auto add = [&](TensorID id, int64_t N, half* y, int bit) {
        QType qt = QType::NONE;
        if (const void* w = dp4a_m1_source_(id, N, K, qt)) {
            seg_ids[n] = id;
            segs[n++] = {w, qt, y, static_cast<int>(N)};
            done |= bit;
        }
    };
    add(ly.ssm_in_id, proj.shape[1], static_cast<half*>(proj.data), kGdnDp4aIn);
    add(ly.gdn_gate_id, gate_out.shape[1], static_cast<half*>(gate_out.data), kGdnDp4aGate);
    // alpha and beta join together (the scan reads both from one layout) or not at all.
    QType qa = QType::NONE;
    QType qb = QType::NONE;
    if (dp4a_m1_source_(ly.gdn_alpha_id, n_heads, K, qa) != nullptr &&
        dp4a_m1_source_(ly.gdn_beta_id, n_heads, K, qb) != nullptr) {
        half* alpha_out = static_cast<half*>(svc_.ssm_dt_buf.data);
        half* beta_out = reinterpret_cast<half*>(static_cast<char*>(svc_.ssm_dt_buf.data) +
                                                 exec_gdn_beta_offset(1, n_heads, sizeof(half)));
        add(ly.gdn_alpha_id, n_heads, alpha_out, kGdnDp4aAb);
        add(ly.gdn_beta_id, n_heads, beta_out, kGdnDp4aAb);
    }
    if (n < 2)
        return 0;  // nothing to merge: the per-projection route is the same launch count
    auto* q8 = svc_.qscratch.q8_1_buf.data();
    quantize_fp16_to_q8_1(static_cast<const half*>(input.data), q8, svc_.qscratch.d8_buf.data(),
                          static_cast<int>(K), stream);
    if (!gemv_dp4a_multi(segs, n, q8, svc_.qscratch.d8_buf.data(), static_cast<int>(K), stream))
        throw std::runtime_error("try_gdn_input_dp4a_m1_: gemv_dp4a_multi refused vetted segments");
    static LogOnce logged;  // activity proof, once
    if (logged.first()) {
        IMP_LOG_INFO("gdn M=1 dp4a multi input GEMV ACTIVE (K=%lld, %d weights, mask %d)", (long long)K, n,
                     done);
    }
    (void)gemm_.record_dense_if_(true, seg_ids, n, DensePath::DP4A_MULTI_M1);
    return done;
}

bool RecurrentMixer::dp4a_multi_m1_(const TensorID* ids, Tensor* const* outs, int n, const Tensor& input,
                                    const GemmContext& ctx, cudaStream_t stream) {
    if (ctx.mode.spec_verify || svc_.calib || svc_.lora != nullptr || n < 2 || n > kDp4aMultiMaxSegs ||
        ctx.force_mmvq || input.shape[0] != 1 || input.qtype != QType::F16 ||
        svc_.qscratch.q8_1_buf.data() == nullptr || svc_.qscratch.d8_buf.data() == nullptr)
        return false;
    const int64_t K = input.shape[1];
    if (K % 32 != 0 || K / 32 > svc_.qscratch.q8_1_max_blocks)
        return false;
    Dp4aGemvSeg segs[kDp4aMultiMaxSegs];
    for (int i = 0; i < n; ++i) {
        QType qt = QType::NONE;
        const void* w = outs[i]->qtype == QType::F16 ? dp4a_m1_source_(ids[i], outs[i]->shape[1], K, qt)
                                                     : nullptr;
        if (w == nullptr)
            return false;
        segs[i] = {w, qt, static_cast<half*>(outs[i]->data), static_cast<int>(outs[i]->shape[1])};
    }
    auto* q8 = svc_.qscratch.q8_1_buf.data();
    quantize_fp16_to_q8_1(static_cast<const half*>(input.data), q8, svc_.qscratch.d8_buf.data(),
                          static_cast<int>(K), stream);
    if (!gemv_dp4a_multi(segs, n, q8, svc_.qscratch.d8_buf.data(), static_cast<int>(K), stream))
        throw std::runtime_error("dp4a_multi_m1_: gemv_dp4a_multi refused vetted segments");
    static LogOnce logged;  // activity proof, once
    if (logged.first()) {
        IMP_LOG_INFO("M=1 dp4a multi GEMV ACTIVE (K=%lld, %d weights, rows %d + %d)", (long long)K, n,
                     segs[0].rows, segs[1].rows);
    }
    return gemm_.record_dense_if_(true, ids, n, DensePath::DP4A_MULTI_M1);
}

bool RecurrentMixer::gdn_out_residual_m1_ok_(const TransformerLayer& ly, int n, const Tensor& h,
                                             const GemmMode& mode) const {
    if (n != 1 || h.qtype != QType::F16)
        return false;
    if (!m1_fusion_mode_ok(mode) || svc_.calib || svc_.lora != nullptr)
        return false;
    NvFP4QuantResult w;
    if (nvfp4_decode_weight_(ly.ssm_out_id, w))
        return w.N == h.shape[1];
    Fp8M1Weight w8;
    return fp8_decode_weight_(ly.ssm_out_id, w8) && w8.N == h.shape[1];
}

// Mirrors the M=1 FP8 case of gemm_via_handle_ (gemm/gemm_router_dispatch.cpp).
bool RecurrentMixer::fp8_decode_weight_(TensorID id, Fp8M1Weight& out) const {
    if (id == kInvalidTensorID)
        return false;
    const WeightHandle& h = svc_.registry.handle(id);
    const StorageTier decode = (h.decode_tier == StorageTier::Undefined) ? h.primary_tier : h.decode_tier;
    if (decode != StorageTier::FP8)
        return false;
    const FP8CacheEntry* e = h.entries.fp8;
    if (e == nullptr || e->weight.data == nullptr)
        return false;
    out.data = e->weight.data;
    out.scale = e->host_scale;
    out.row_scales = e->d_row_scales;
    out.N = h.shape[0];
    out.K = (h.primary_tier == StorageTier::NVFP4_SFATOM) ? h.shape[1] * 2 : h.shape[1];
    return true;
}

bool RecurrentMixer::try_gdn_input_fp8_fold_m1_(const TransformerLayer& ly, const Tensor& input, Tensor& proj,
                                                Tensor& gate_out, int n_heads, const GemmMode& mode,
                                                cudaStream_t stream, const NvFP4NormFoldIn& fold) {
    if (!m1_fusion_mode_ok(mode) || svc_.calib || svc_.lora != nullptr || n_heads <= 0)
        return false;
    if (input.shape[0] != 1 || input.qtype != QType::F16 || proj.qtype != QType::F16 ||
        gate_out.qtype != QType::F16 || svc_.compute_dtype != QType::F16 || svc_.ssm_dt_buf.data == nullptr)
        return false;
    const int64_t K = input.shape[1];
    Fp8M1Weight w_in, w_gate;
    if (!fp8_decode_weight_(ly.ssm_in_id, w_in) || !fp8_decode_weight_(ly.gdn_gate_id, w_gate))
        return false;
    if (w_in.K != K || w_gate.K != K || w_in.N != proj.shape[1] || w_gate.N != gate_out.shape[1])
        return false;
    const int64_t N = n_heads;
    const half* wa = nullptr;
    const half* wb = nullptr;
    if (!gdn_ab_rows(ly, svc_.registry, N, K, wa, wb))
        return false;
    Fp8GdnInputArgs a;
    a.w_in = static_cast<const uint8_t*>(w_in.data);
    a.w_gate = static_cast<const uint8_t*>(w_gate.data);
    a.w_alpha = wa;
    a.w_beta = wb;
    a.rs_in = w_in.row_scales;
    a.rs_gate = w_gate.row_scales;
    a.s_in = w_in.scale;
    a.s_gate = w_gate.scale;
    a.x = static_cast<const half*>(input.data);
    a.y_in = static_cast<half*>(proj.data);
    a.y_gate = static_cast<half*>(gate_out.data);
    a.y_alpha = static_cast<half*>(svc_.ssm_dt_buf.data);
    a.y_beta = reinterpret_cast<half*>(static_cast<char*>(svc_.ssm_dt_buf.data) +
                                       exec_gdn_beta_offset(1, static_cast<int>(N), sizeof(half)));
    a.n_in = static_cast<int>(w_in.N);
    a.n_gate = static_cast<int>(w_gate.N);
    a.n_ab = static_cast<int>(N);
    a.K = static_cast<int>(K);
    a.fold = fold;
    gemv_fp8_gdn_input(a, stream);
    if (!svc_.gdn_ws.m1_fp8_input_logged) {
        svc_.gdn_ws.m1_fp8_input_logged = true;
        IMP_LOG_INFO(
            "gdn M=1 FP8 fused input GEMV on the folded norm row ACTIVE (K=%lld, rows %lld + %lld + 2 x "
            "%lld)",
            (long long)K, (long long)w_in.N, (long long)w_gate.N, (long long)N);
    }
    gemm_.record_dense_({ly.ssm_in_id, ly.gdn_gate_id, ly.gdn_alpha_id, ly.gdn_beta_id},
                        DensePath::GDN_INPUT_GEMV_FP8);
    return true;
}

void RecurrentMixer::gdn_out_residual_m1_(int layer, const TransformerLayer& ly, const Tensor& y, Tensor& h,
                                          cudaStream_t stream) {
    NvFP4QuantResult w;
    Fp8M1Weight w8;
    if (!nvfp4_decode_weight_(ly.ssm_out_id, w) && fp8_decode_weight_(ly.ssm_out_id, w8)) {
        if (w8.K != y.shape[1] || w8.N != h.shape[1] || y.qtype != QType::F16)
            throw std::runtime_error("gdn_out_residual_m1_: FP8 out-projection shape changed after the gate");
        gemv_fp8_residual(w8.data, w8.scale, w8.row_scales, static_cast<const half*>(y.data),
                          static_cast<half*>(h.data), static_cast<int>(w8.N), static_cast<int>(w8.K),
                          fold_.norm_fold_arm_(layer, /*after_ffn=*/false,
                                               svc_.view_tokens(svc_.norm_out, 1)),
                          stream);
        if (!svc_.gdn_ws.m1_out_logged) {
            svc_.gdn_ws.m1_out_logged = true;
            IMP_LOG_INFO("gdn M=1 FP8 out-projection with residual epilogue ACTIVE (N=%lld, K=%lld)",
                         (long long)w8.N, (long long)w8.K);
        }
        gemm_.record_dense_({ly.ssm_out_id}, DensePath::GEMV_FP8_RESIDUAL);
        return;
    }
    if (!nvfp4_decode_weight_(ly.ssm_out_id, w) || w.K != y.shape[1] || w.N != h.shape[1] ||
        y.qtype != QType::F16)
        throw std::runtime_error("gdn_out_residual_m1_: out-projection shape/tier changed after the gate");
    // One thread owns each output row: it reads residual[row] before it
    // writes y[row], so h may be both.
    gemv_nvfp4_residual(w, static_cast<const half*>(y.data), static_cast<half*>(h.data),
                        static_cast<const half*>(h.data), static_cast<int>(w.N), static_cast<int>(w.K),
                        stream,
                        fold_.norm_fold_arm_(layer, /*after_ffn=*/false, svc_.view_tokens(svc_.norm_out, 1)));
    if (!svc_.gdn_ws.m1_out_logged) {
        svc_.gdn_ws.m1_out_logged = true;
        IMP_LOG_INFO("gdn M=1 out-projection with residual epilogue ACTIVE (N=%lld, K=%lld)", (long long)w.N,
                     (long long)w.K);
    }
    gemm_.record_dense_({ly.ssm_out_id}, DensePath::GEMV_NVFP4_RESIDUAL);
}

// Verify rows (2..4) of the FP8 M = 1 out-projection: one weight pass, each row the step's single rounding of
// dot + h. False where the step would not take gdn_out_residual_m1_ on its FP8 arm.
bool RecurrentMixer::gdn_out_residual_rows_(const TransformerLayer& ly, const Tensor& y, Tensor& h, int n,
                                            const GemmMode& mode, cudaStream_t stream) {
    if (!mode.spec_verify || n < 2 || n > kSpecVerifyA16MaxRows)
        return false;
    GemmMode step = mode;
    step.spec_verify = false;
    NvFP4QuantResult w;
    Fp8M1Weight w8;
    if (!gdn_out_residual_m1_ok_(ly, 1, h, step) || nvfp4_decode_weight_(ly.ssm_out_id, w) ||
        !fp8_decode_weight_(ly.ssm_out_id, w8) || w8.K != y.shape[1] || w8.N != h.shape[1] ||
        y.qtype != QType::F16)
        return false;
    return gemv_fp8_residual_rows(w8.data, w8.scale, w8.row_scales, static_cast<const half*>(y.data),
                                  static_cast<half*>(h.data), static_cast<int>(w8.N), static_cast<int>(w8.K),
                                  n, stream);
}

bool RecurrentMixer::try_attn_qkv_fused_m1_(const TransformerLayer& ly, const Tensor& input, Tensor& q_out,
                                            Tensor& k_out, Tensor& v_out, const GemmMode& mode,
                                            cudaStream_t stream, const NvFP4NormFoldIn& fold) {
    if (!m1_fusion_mode_ok(mode) || svc_.calib)
        return false;
    if (input.shape[0] != 1 || input.qtype != QType::F16 || q_out.qtype != QType::F16 ||
        k_out.qtype != QType::F16 || v_out.qtype != QType::F16)
        return false;
    const int64_t K = input.shape[1];
    NvFP4QuantResult wq, wk, wv;
    if (!nvfp4_decode_weight_(ly.wq_id, wq) || !nvfp4_decode_weight_(ly.wk_id, wk) ||
        !nvfp4_decode_weight_(ly.wv_id, wv))
        return false;
    if (wq.K != K || wk.K != K || wv.K != K || wq.N != q_out.shape[1] || wk.N != k_out.shape[1] ||
        wv.N != v_out.shape[1])
        return false;
    gemv_nvfp4_qkv_fused(wq, wk, wv, static_cast<const half*>(input.data), static_cast<half*>(q_out.data),
                         static_cast<half*>(k_out.data), static_cast<half*>(v_out.data),
                         static_cast<int>(wq.N), static_cast<int>(wk.N), static_cast<int>(wv.N),
                         static_cast<int>(K), stream, fold);
    if (!attn_m1_qkv_logged_) {
        attn_m1_qkv_logged_ = true;
        IMP_LOG_INFO("attention M=1 fused q|k|v NVFP4 GEMV ACTIVE (K=%lld, rows %lld + %lld + %lld)",
                     (long long)K, (long long)wq.N, (long long)wk.N, (long long)wv.N);
    }
    gemm_.record_dense_({ly.wq_id, ly.wk_id, ly.wv_id}, DensePath::QKV_GEMV_NVFP4);
    return true;
}

// Uncached Q8_0 gate/alpha/beta at rows 2..32 reuse the IMMA quantize of `no` that ssm_in (any IMMA
// kind) or the gate wrote. The tag is cleared first, so only this layer's quantize counts (#2416).
GemmContext RecurrentMixer::gdn_q8_reuse_ctx_(int layer, const Tensor& no, const GemmContext& ctx) const {
    const int n = static_cast<int>(no.shape[0]);
    const auto& ly = svc_.model->layer(layer);
    auto raw_q8 = [&](TensorID id) {
        return id >= 0 && id < static_cast<TensorID>(svc_.registry.size()) &&
               svc_.registry.handle(id).source_qtype == QType::Q8_0 &&
               !gemm_.prefill_routes_nvfp4_sfatom_(id, n, ctx.mode);
    };
    if (n < 2 || n > 32 || !raw_q8(ly.gdn_gate_id) || !raw_q8(ly.gdn_alpha_id) || !raw_q8(ly.gdn_beta_id))
        return ctx;
    mmq_imma_act_forget();
    return ctx.with_act_quant_hint(no.data, n, static_cast<int>(no.shape[1]));
}

// No adapter, no calibration, F16 compute.
bool gdn_verify_packed_rows(const TransformerLayer& ly, int n, const GemmMode& mode,
                            const ExecServices& svc) {
    return mode.spec_verify && n >= 2 && n <= kSpecVerifyA16MaxRows && ly.gdn_input_packed.data &&
           ly.gdn_input_packed.dropped_source && svc.gdn_fused_proj_buf.data &&
           svc.compute_dtype == QType::F16 && svc.lora == nullptr && !svc.calib;
}

// [n, proj | gate | alpha | beta] -> ssm_z_buf, ssm_dt_buf (alpha, beta) and the returned proj rows: the
// conv's own input buffer when the GEMV writes the slices itself. Copied slices cost 5 graph nodes, 6.5 us
// per layer.
void* gdn_verify_packed_input(const TransformerLayer& ly, const Tensor& no, int n, int n_heads, int inner,
                              int conv_channels, const ExecServices& svc, GemmRouter& gemm,
                              const GemmContext& ctx, cudaStream_t stream) {
    const int cc = ly.gdn_packed_conv_channels, gi = ly.gdn_packed_inner, nh = ly.gdn_packed_n_heads;
    if (cc != conv_channels || gi != inner || nh != n_heads)
        throw std::runtime_error("gdn_verify_packed_input: pack layout differs from the layer");
    const size_t es = sizeof(half);
    const WeightHandle& pack = svc.registry.handle(ly.gdn_input_packed_id);
    const FP8CacheEntry* fp8 = pack.entries.fp8 != nullptr ? pack.entries.fp8 : pack.entries.released_fp8;
    auto* const dt = static_cast<half*>(svc.ssm_dt_buf.data);
    if (fp8 != nullptr && fp8->d_row_scales != nullptr && no.qtype == QType::F16 &&
        gemv_fp8_rowscale_rows_sliced(fp8->weight.data, fp8->d_row_scales, static_cast<const half*>(no.data),
                                      {static_cast<half*>(svc.ssm_xBC_buf.data),
                                       static_cast<half*>(svc.ssm_z_buf.data), dt,
                                       dt + (exec_gdn_beta_offset(n, nh, es) / es)},
                                      {cc, gi, nh, nh}, static_cast<int>(no.shape[1]), n, ctx.stream)) {
        gemm.record_dense_({ly.gdn_input_packed_id}, DensePath::GEMV_FP8_ROWS);
        return svc.ssm_xBC_buf.data;
    }
    const int total = cc + gi + (2 * nh);
    const int64_t fused_shape[2] = {n, total};
    Tensor fused_out(svc.gdn_fused_proj_buf.data, svc.compute_dtype, 2, fused_shape, true);
    gemm.gemm_via_handle_(ly.gdn_input_packed_id, no, fused_out, ctx);
    const char* src = static_cast<const char*>(svc.gdn_fused_proj_buf.data);
    char* ab = static_cast<char*>(svc.ssm_dt_buf.data);
    const struct {
        void* dst;
        int col, width;
    } cuts[4] = {{svc.ssm_proj_buf.data, 0, cc},
                 {svc.ssm_z_buf.data, cc, gi},
                 {ab, cc + gi, nh},
                 {ab + exec_gdn_beta_offset(n, nh, es), cc + gi + nh, nh}};
    for (const auto& c : cuts)
        if (cudaMemcpy2DAsync(c.dst, c.width * es, src + (c.col * es), total * es, c.width * es, n,
                              cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
            throw std::runtime_error("gdn_verify_packed_input: slice copy failed");
    return svc.ssm_proj_buf.data;
}

}  // namespace imp
