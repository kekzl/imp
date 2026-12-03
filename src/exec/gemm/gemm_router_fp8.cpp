// FP8 x FP8 GEMMs of the executor (gemm_fp8_prefill_ and the FP8 x FP8 members): own small-M,
// own tile or cuBLASLt on FP8 activations, the sibling small-M launch, and the activation quantize.

#include "exec/gemm/gemm_router.h"
#include "exec/gemm_context.h"
#include "exec/activation_calibrator.h"
#include "exec/quant_scratch.h"
#include "exec/weight_caches.h"
#include "exec/weight_handle.h"
#include "exec/workspace.h"
#include "model/model.h"
#include "core/dispatch_policy.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "core/process_diag.h"
#include "compute/gemm.h"
#include "quant/fp8_gemm_smallm.h"
#include "quant/fp8_quant.h"
#include "quant/nvfp4_gemm_tile.h"

#include <cuda_fp16.h>

namespace imp {

DensePath GemmRouter::gemm_fp8x8_(const Tensor& a8, const Tensor& w8, Tensor& out, float beta, Fp8ActScale a,
                                  const float* w_scale, const GemmMode& mode, cudaStream_t stream) {
    const int M = static_cast<int>(a8.numel() / a8.shape[a8.ndim - 1]);
    const int K = static_cast<int>(a8.shape[a8.ndim - 1]);
    const int N = static_cast<int>(w8.shape[0]);
    const bool own_ok = out.qtype == QType::F16 && a8.is_contiguous() && out.is_contiguous() && a && w_scale;
    // gemm.fp8_smallm_max_m: decode rows only (prompt rows stay on the M-invariant Lt pin, #2152).
    const int smallm_max = svc_.dispatch_policy().gemm.fp8_smallm_max_m;
    if (fp8_smallm_mode_rows(mode, svc_.fp8x8_min_rows) && M <= smallm_max && own_ok &&
        gemm_fp8_smallm(a8.data, w8.data, a.d, w_scale, beta, static_cast<half*>(out.data), M, N, K, stream,
                        a.per_row)) {
        static LogOnce logged;  // activity proof, once
        if (logged.first()) {
            IMP_LOG_INFO("gemm.fp8_smallm_max_m: own FP8 small-M GEMM ACTIVE (M=%d N=%d K=%d beta=%.0f)", M,
                         N, K, beta);
        }
        return DensePath::FP8_SMALLM;
    }
    // imp::cfg::kFp8TileMinM: own tile from M 2048 (Qwen3-8B-FP8 pp4096 +0.6 %); below, cuBLASLt (pp512 own
    // -18
    // %). Per-token scales take the tile at every M: cuBLASLt 13.4 refuses FP8 OUTER_VEC_32F on sm_120. They
    // run data-parallel only (no stream-K plan chosen by M), so a prompt row does not change with its chunk.
    void* sk_ws = (process_diag_deterministic() || a.per_row) ? nullptr : svc_.qscratch.fp8_tile_ws.get();
    if ((a.per_row || M >= imp::cfg::kFp8TileMinM) && own_ok &&
        gemm_fp8_tile({.a_data = a8.data,
                       .w_data = w8.data,
                       .a_scale = a.d,
                       .w_scale = w_scale,
                       .beta = beta,
                       .d_fp16 = out.data,
                       .M = M,
                       .N = N,
                       .K = K,
                       .stream = stream,
                       .variant = -1,
                       .workspace = sk_ws,
                       .workspace_bytes = svc_.qscratch.fp8_tile_ws_size,
                       .a_per_row = a.per_row})) {
        static LogOnce logged;  // activity proof, once
        if (logged.first()) {
            IMP_LOG_INFO("fp8_tile: own FP8 prefill GEMM ACTIVE (M=%d N=%d K=%d beta=%.0f)", M, N, K, beta);
        }
        return DensePath::FP8_TILE;
    }
    if (a.per_row)  // quantize_act_fp8_ checked K % 64 and N % 8: unreachable unless a sibling's N is odd
        throw_runtime_error(
            "gemm_fp8x8_: FP8 per-token activation scales, no own GEMM serves M=%d N=%d K=%d beta=%.0f", M, N,
            K, beta);
    gemm_cublaslt(a8, w8, out, 1.0f, beta, a.d, w_scale, stream);
    return DensePath::FP8_CUBLASLT;
}

void GemmRouter::gemm_fp8x8_multi_(const TensorID* ids, const Tensor& a8, const Tensor* w8,
                                   Tensor* const* out, const float* const* w_scale, int count, Fp8ActScale a,
                                   const GemmMode& mode, cudaStream_t stream) {
    const int M = static_cast<int>(a8.numel() / a8.shape[a8.ndim - 1]);
    const int K = static_cast<int>(a8.shape[a8.ndim - 1]);
    const auto& g = svc_.dispatch_policy().gemm;
    bool ok = fp8_smallm_mode_rows(mode, svc_.fp8x8_min_rows) && M <= g.fp8_smallm_max_m &&
              a8.is_contiguous() && count >= 2 && count <= kFp8SmallMMaxSiblings;
    Fp8SmallMSibling t[kFp8SmallMMaxSiblings] = {};
    for (int i = 0; ok && i < count; ++i) {
        ok = out[i]->qtype == QType::F16 && out[i]->is_contiguous();
        t[i] = {w8[i].data, w_scale[i], static_cast<half*>(out[i]->data), static_cast<int>(w8[i].shape[0])};
    }
    if (ok && gemm_fp8_smallm_multi(t, count, a8.data, a.d, M, K, stream, a.per_row)) {
        static LogOnce logged;  // activity proof, once
        if (logged.first()) {
            IMP_LOG_INFO("fp8_smallm_multi: own FP8 small-M sibling GEMM ACTIVE (M=%d count=%d K=%d)", M,
                         count, K);
        }
        (void)record_dense_if_(true, ids, count, DensePath::FP8_SMALLM_MULTI);
        return;
    }
    for (int i = 0; i < count; ++i)
        record_dense_({ids[i]}, gemm_fp8x8_(a8, w8[i], *out[i], 0.0f, a, w_scale[i], mode, stream));
}

Fp8ActScale GemmRouter::quantize_act_fp8_(const WeightHandle& hw, const Tensor& input, cudaStream_t stream) {
    if (!svc_.qscratch.fp8_act.get() || !input.is_contiguous() ||
        static_cast<size_t>(input.numel()) > svc_.qscratch.fp8_act_size)
        return {};
    if (hw.payload.fp8.d_act_scale && svc_.dispatch_policy().gemm.fp8_static_act_scale &&
        quantize_fp16_to_fp8_e4m3_dscale(input.data, svc_.qscratch.fp8_act.get(), input.numel(),
                                         hw.payload.fp8.d_act_scale, stream))
        return {hw.payload.fp8.d_act_scale, false};
    // Per-token dynamic scales (vLLM's dynamic FP8): a row's codes and scale depend on that row only.
    // Served by the own small-M / tile GEMMs (K % 64 == 0, N % 8 == 0).
    const int K = static_cast<int>(input.shape[input.ndim - 1]);
    const int64_t M = K > 0 ? input.numel() / K : 0;
    if (svc_.qscratch.d_act_row_scales.data() && M <= svc_.qscratch.act_row_scales_n && K % 64 == 0 &&
        hw.shape[0] % 8 == 0 &&
        quantize_fp8_act_rows(input.data, svc_.qscratch.fp8_act.get(), static_cast<int>(M), K,
                              svc_.qscratch.d_act_row_scales.data(), stream)) {
        static LogOnce logged;  // activity proof, once
        if (logged.first()) {
            IMP_LOG_INFO("FP8 activations: per-token dynamic scales ACTIVE (M=%ld K=%d)",
                         static_cast<long>(M), K);
        }
        return {svc_.qscratch.d_act_row_scales.data(), true};
    }
    // Legacy batch-wide absmax (K % 64 != 0, no row-scale scratch): a row depends on its batch.
    if (!svc_.qscratch.d_act_scale.data())
        return {};
    static LogOnce warned;
    if (warned.first())
        IMP_LOG_WARN("FP8 activations: batch-wide absmax scale (M=%ld K=%d N=%ld), rows depend on the batch",
                     static_cast<long>(M), K, static_cast<long>(hw.shape[0]));
    Tensor fp8_in(svc_.qscratch.fp8_act.get(), QType::FP8_E4M3, input.ndim, input.shape, true);
    quantize_fp16_to_fp8_e4m3(input, fp8_in, svc_.qscratch.d_act_scale.data(), stream,
                              svc_.qscratch.d_fp8_block_maxes.data(), svc_.qscratch.d_fp8_absmax.data(),
                              svc_.qscratch.fp8_max_grid);
    return {svc_.qscratch.d_act_scale.data(), false};
}

void GemmRouter::gemm_fp8_prefill_(const WeightHandle& h, const FP8CacheEntry& e, const Tensor& input,
                                   Tensor& output, const GemmContext& ctx) {
    int64_t wshape[2] = {h.shape[0],
                         (h.primary_tier == StorageTier::NVFP4_SFATOM) ? h.shape[1] * 2 : h.shape[1]};
    Tensor fp8_w(e.weight.data, QType::FP8_E4M3, 2, wshape, true);
    // cuBLASLt has no F16 x FP8 GEMM (status 15): quantize the activation first.
    if (input.qtype == QType::F16 && e.d_scale) {
        if (const Fp8ActScale a_scale = quantize_act_fp8_(h, input, ctx.stream)) {
            Tensor fp8_in(svc_.qscratch.fp8_act.get(), QType::FP8_E4M3, input.ndim, input.shape, true);
            gemm_fp8x8_(fp8_in, fp8_w, output, ctx.beta, a_scale, e.d_scale, ctx.mode, ctx.stream);
            return;
        }
    }
    // Native FP8 the activation scratch cannot serve: FP16 weight in the dequant scratch.
    const size_t w_f16 = static_cast<size_t>(wshape[0]) * wshape[1] * sizeof(half);
    if (e.native_source && input.qtype == QType::F16 && svc_.qscratch.dequant.get() &&
        w_f16 <= svc_.qscratch.dequant_size) {
        dequantize_fp8_e4m3_to_fp16(fp8_w.data, svc_.qscratch.dequant.get(),
                                    static_cast<int>(wshape[0] * wshape[1]), e.host_scale, ctx.stream);
        Tensor w16(svc_.qscratch.dequant.get(), QType::F16, 2, wshape, true);
        gemm(input, w16, output, 1.0f, ctx.beta, ctx.stream);
        return;
    }
    static LogOnce s_native_warned;
    if (e.native_source && s_native_warned.first())
        IMP_LOG_ERROR("native FP8 prefill: no activation or dequant scratch (N=%ld K=%ld)",
                      static_cast<long>(wshape[0]), static_cast<long>(wshape[1]));
    gemm_cublaslt(input, fp8_w, output, 1.0f, ctx.beta, nullptr, e.d_scale, ctx.stream);
}

}  // namespace imp
