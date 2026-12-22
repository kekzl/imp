// gemm_router_dispatch.cpp: GEMM dispatch entry of GemmRouter (gemm_via_handle_ and its route ladder).
#include "core/dispatch_policy.h"
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
// Extracted from executor_kernels.cu (D3, structural-debt audit): the
// WeightHandle-keyed GEMM dispatch (gemm_via_handle_) and its uncached
// dequant->cuBLAS safety-net fallback, pulled out of the kernel grab-bag.
#include "compute/dispatch_record.h"
#include "exec/executor_kernels.h"
#include "exec/executor_helpers.h"
#include "exec/executor_gemv_helpers.h"
#include "exec/gemm_context.h"
#include "exec/gemm_dispatch_fallback.h"
#include "exec/gemm_kernel_registry.h"
#include "exec/weight_dequant.h"
#include "exec/weight_tier_entries.h"
#include "exec/gemm/gemm_router.h"
#include "memory/layer_offload.h"
#include "exec/activation_calibrator.h"
#include "exec/quant_scratch.h"
#include "exec/weight_caches.h"
#include "exec/weight_handle.h"
#include "exec/workspace.h"
#include "model/model.h"
#include "compute/weight_dispatch.h"
#include "core/tensor_kind.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "core/sm120_limits.h"
#include "compute/gemm.h"
#include "quant/mxfp8_sfatom.h"
#include "compute/gemm_q4k.h"
#include "compute/gemm_q6k.h"
#include "compute/gemv_i8b32.h"
#include "compute/gemm_mxfp4_f16_tile.h"
#include "compute/gemm_nvfp4_f16_tile.h"
#include "compute/nvfp4_sfatom_quant.h"
#include "quant/mxfp4_sfatom.h"
#include "compute/hadamard.h"
#include "quant/quant_gemm.h"
#include "quant/dequant_gpu.h"
#include "quant/fp8_quant.h"
#include "quant/nvfp4_gemm.h"
#include "exec/smallm_policy.h"
#include "quant/nvfp4_gemm_tile.h"
#include "quant/fp8_gemm_smallm.h"
#include "quant/mxfp4_gemm.h"
#include "compute/ggml_mmvq.h"
#include "compute/gemm_q8_0_dense.h"
#include "compute/mmq_q8_imma.h"
#include "compute/hadamard.h"
#include "core/pdl.h"
#include "core/process_diag.h"
#include "compute/activation.h"
#include "compute/layernorm.h"

namespace imp {

// IMMA prefill on a GGUF source (Q8_0, Q4_K, Q6_K at 2..32 rows); false = caller dequantizes.
static bool imma_source_prefill(const WeightHandle& h, const Tensor& input, Tensor& output,
                                const GemmContext& ctx, int M, bool decode_rows) {
    // Q8_0 INT8 IMMA fast path: fused dequant on int8
    // tensor cores instead of materialize-to-FP16 -> cuBLAS. Covers beta=0 and
    // the beta=1 residual-add form; declines fall through to the dequant
    // fallback. M>=2 (was >=64): below 64 the dequant tax dominates even
    // harder (an M=9 spec-decode verify chunk re-dequantized the entire model
    // every step, #667). The IMMA kernel zero-fills M-tail rows; MoE already runs it at per-expert M~32.
    // Split-K only on decode/verify rows: a prompt row must not change with its chunk size (#2152).
    const bool imma_eligible = input.qtype == QType::F16 && output.qtype == QType::F16 && M >= 2 &&
                               input.stride[0] == h.shape[1] && output.stride[0] == h.shape[0];
    if (h.source_qtype == QType::Q8_0 && imma_eligible) {
        // q/k/v share one input: k and v skip the quantize q wrote (tag-checked in the callee).
        const bool reuse_act = ctx.act_quant_hint_matches(input.data, M, static_cast<int>(h.shape[1]));
        if (mmq_q8_imma_gemm(h.source_data, reinterpret_cast<const __half*>(input.data),
                             reinterpret_cast<__half*>(output.data), M, static_cast<int>(h.shape[0]),
                             static_cast<int>(h.shape[1]), ctx.stream, ctx.beta,
                             /*allow_splitk=*/decode_rows, reuse_act))
            return true;
    }
    if (h.source_qtype == QType::Q4_K || h.source_qtype == QType::Q5_K) {
        const Tensor w(const_cast<void*>(h.source_data), h.source_qtype, 2, h.shape, true);
        if (gemm_q45k_tile_rows(input, w, output, ctx, decode_rows))
            return true;
    }
    if (h.source_qtype == QType::Q4_K && imma_eligible) {
        if (mmq_q4k_imma_gemm(h.source_data, reinterpret_cast<const __half*>(input.data),
                              reinterpret_cast<__half*>(output.data), M, static_cast<int>(h.shape[0]),
                              static_cast<int>(h.shape[1]), ctx.stream, ctx.beta, q4k_split_ok(decode_rows)))
            return true;
    }
    // Dense Q6_K above 32 rows stays on dequant + f16-acc cuBLAS (the half-MMA split halves the
    // int8 rate: pp512 6957 vs 3747 tok/s). At 2..32 rows the per-chunk dequant dominates: IMMA.
    if (h.source_qtype == QType::Q6_K && imma_eligible && M <= 32 && !process_diag_deterministic()) {
        if (mmq_q6k_imma_gemm(h.source_data, reinterpret_cast<const __half*>(input.data),
                              reinterpret_cast<__half*>(output.data), M, static_cast<int>(h.shape[0]),
                              static_cast<int>(h.shape[1]), ctx.stream, ctx.beta))
            return true;
    }
    return false;
}

// M=1 GEMV on the quantized source (dp4a/MMVQ via the kernel registry). Not ready when the source is
// 16-bit or absent; false when the registry declines.
static bool source_gemv_ready(const WeightHandle& h, const Tensor& input, const Tensor& output,
                              const GemmContext& ctx) {
    return ctx.qscratch != nullptr && h.source_qtype != QType::NONE && h.source_qtype != QType::F16 &&
           h.source_qtype != QType::BF16 && h.source_data != nullptr && output.qtype != QType::F32 &&
           input.stride[0] == h.shape[1];
}

static bool source_gemv(const WeightHandle& h, const Tensor& input, Tensor& output, const GemmContext& ctx) {
    const auto* qs = ctx.qscratch;
    if (!source_gemv_ready(h, input, output, ctx))
        return false;
    Tensor src(const_cast<void*>(h.source_data), h.source_qtype, 2, h.shape, true);
    GemmKernelArgs args{};
    args.input = &input;
    args.output = &output;
    args.stream = ctx.stream;
    args.weight_payload = &src;
    args.q8_1_buf = qs->q8_1_buf.data();
    args.d8_buf = qs->d8_buf.data();
    args.dequant_scratch = qs->dequant.get();
    args.dequant_scratch_size = qs->dequant_size;
    args.force_mmvq = ctx.force_mmvq;
    GemmStrategy strat{StorageTier::FP16, h.source_qtype, true};
    return GemmKernelRegistry::instance().dispatch(strat, args) == GemmDispatchResult::Ok;
}

// Next-to-last route: a GGUF source with an SfAtom-less NVFP4_SFATOM entry (Phase 3 G3) has no SfAtom
// form for the M=1 beta != 0 call that lands here, so the source serves it.
static void launch_gguf_source_no_sfatom(const WeightHandle& h, const Tensor& input, Tensor& output,
                                         const GemmContext& ctx) {
    static LogOnce logged;
    if (logged.first()) {
        IMP_LOG_INFO("gemm: GGUF %s weight without SfAtom, M=%lld beta=%.0f runs on the source",
                     qtype_name(h.source_qtype), static_cast<long long>(input.shape[0]), ctx.beta);
    }
    gguf_source_fallback(h, input, output, ctx, ctx.mode.decode_rows);
}

// One NVFP4 prefill GEMM (own tile, cuBLASLt on refusal) via the kernel registry: quantizes `input`
// into the shared activation scratch (skipped when ctx says a prior dispatch on the same input
// already did) and declines on a missing SfAtom (GGUF source, Phase 3 G3), a missing scratch
// or a nonzero beta (the epilogue bakes beta=0), so the caller falls through to a beta-honouring route.
// pre_act / pre_sf: activation bytes quantized elsewhere at act_scale (gemm_nvfp4_prequant_), read instead of
// the scratch; the scratch's tag stays.
static bool dispatch_nvfp4_sfatom_prefill(const NvFP4SfAtomWeight& cw, const Tensor& input, Tensor& output,
                                          const GemmContext& ctx, int M, float act_scale = 1.0f,
                                          const void* pre_act = nullptr, const void* pre_sf = nullptr) {
    const auto* qs = ctx.qscratch;
    if (!cw.scale_factors || !qs || !qs->tile_act_data.get() || !qs->tile_act_sf.get())
        return false;
    GemmKernelArgs args{};
    args.input = &input;
    args.output = &output;
    args.stream = ctx.stream;
    args.weight_payload = &cw;
    args.tile_act_data = pre_act ? const_cast<void*>(pre_act) : qs->tile_act_data.get();
    args.tile_act_sf = pre_act ? const_cast<void*>(pre_sf) : qs->tile_act_sf.get();
    args.tile_workspace = qs->tile_workspace.get();
    args.tile_workspace_size = qs->tile_workspace_size;
    args.act_prequantized = pre_act != nullptr ||
                            ((ctx.act_quant_hint_data != nullptr && ctx.act_quant_hint_data == input.data &&
                              ctx.act_quant_hint_m == M &&
                              ctx.act_quant_hint_k == static_cast<int>(input.shape[1])) &&
                             qs->tile_act_scale == act_scale);
    args.act_scale = act_scale;
    if (!args.act_prequantized)
        qs->tile_act_scale = act_scale;  // the kernel quantizes before any refusal
    args.beta = ctx.beta;
    GemmStrategy strat{StorageTier::NVFP4_SFATOM, QType::F16, false};
    return GemmKernelRegistry::instance().dispatch(strat, args) == GemmDispatchResult::Ok;
}

static NvFP4SfAtomWeight sfatom_weight_of(const WeightHandle& h) {
    NvFP4SfAtomWeight cw;
    cw.data = h.payload.nvfp4_sfatom.weight;
    cw.scale_factors = h.payload.nvfp4_sfatom.sf;
    cw.tensor_scale = h.payload.nvfp4_sfatom.global_scale ? *h.payload.nvfp4_sfatom.global_scale : 1.0f;
    cw.N = h.shape[0];
    cw.K = h.shape[1] * 2;
    return cw;
}

void GemmRouter::gemm_nvfp4_prequant_(TensorID id, const Tensor& input, const void* act, const void* act_sf,
                                      Tensor& output, const GemmContext& ctx) {
    const auto& h = svc_.registry.handle(id);
    const int M = static_cast<int>(input.shape[0]);
    const bool ok = h.primary_tier == StorageTier::NVFP4_SFATOM && ctx.beta == 0.0f &&
                    dispatch_nvfp4_sfatom_prefill(sfatom_weight_of(h), input, output, ctx, M, h.act_scale,
                                                  act, act_sf);
    IMP_CHECK(ok, "gemm_nvfp4_prequant_: %s M=%d refused, no FP16 input to fall back on",
              tensor_kind_name(h.kind), M);
    dispatch_record::set_dense(h.kind, DensePath::NVFP4_PREQUANT);
}

// gemm.nvfp4_gdn_proj_prefill: an FP16-primary handle with an NVFP4 prefill copy (phase 3d, bound
// into h.entries; the handle's tiers stay FP16 so every other M keeps its route).
// True prefill only: M>32 keeps the batched decode rows on FP16, the spec verify chunk
// stays on the path its acceptance was measured on.
// The source is F16 with tier FP16 (FP8 decode sidecar demoted it) or Undefined (no cache
// entry at all, e.g. gdn_gate and ssm_in on Qwen3.6-35B), never a quantized one.
static bool nvfp4_prefill_copy_routes(const WeightHandle& h, int M, bool spec_verify,
                                      const QuantScratch& qs) {
    return M > 32 && !spec_verify && h.source_qtype == QType::F16 &&
           (h.primary_tier == StorageTier::FP16 || h.primary_tier == StorageTier::Undefined) &&
           h.entries.nvfp4_prefill != nullptr && qs.tile_act_data.get() != nullptr &&
           qs.tile_act_sf.get() != nullptr;
}

// One ACTIVE / DECLINED line per tensor kind and model load (log only).
static void log_nvfp4_prefill_copy_route(const WeightHandle& h, int M, float beta, bool active) {
    static LogOnce logged[256];
    const auto k = static_cast<unsigned>(h.kind) & 255u;
    if (!logged[k].first())
        return;
    IMP_LOG_INFO(
        "GDN NVFP4 prefill route %s: %s [%lld x %lld] M=%d beta=%.1f primary_tier=%d source_qtype=%d",
        active ? "ACTIVE" : "DECLINED", tensor_kind_name(h.kind), (long long)h.shape[0],
        (long long)h.shape[1], M, beta, static_cast<int>(h.primary_tier), static_cast<int>(h.source_qtype));
}

static void log_mxfp8_prefill_copy_route(const WeightHandle& h, int M, float beta, bool active) {
    static LogOnce logged[256];
    const auto k = static_cast<unsigned>(h.kind) & 255u;
    if (!logged[k].first())
        return;
    IMP_LOG_INFO(
        "GDN MXFP8 prefill route %s: %s [%lld x %lld] M=%d beta=%.1f primary_tier=%d source_qtype=%d",
        active ? "ACTIVE" : "DECLINED", tensor_kind_name(h.kind), (long long)h.shape[0],
        (long long)h.shape[1], M, beta, static_cast<int>(h.primary_tier), static_cast<int>(h.source_qtype));
}

// The MXFP8 prefill copy serves this call: F16 in/out, overwrite or residual (beta 1, the o_proj), no verify,
// 16-bit source, scratch fits.
static bool mxfp8_prefill_copy_ok(const WeightHandle& h, const Tensor& input, const Tensor& output,
                                  const GemmContext& ctx, const QuantScratch& qs) {
    const int Mp = static_cast<int>(input.shape[0]);
    const int Kp = static_cast<int>(input.shape[1]);
    return (ctx.beta == 0.0f || ctx.beta == 1.0f) && input.qtype == QType::F16 &&
           output.qtype == QType::F16 && !ctx.mode.spec_verify && h.source_qtype == QType::F16 &&
           (h.primary_tier == StorageTier::FP16 || h.primary_tier == StorageTier::Undefined) &&
           qs.mxfp8_act_data.get() != nullptr && qs.mxfp8_act_sf.get() != nullptr &&
           static_cast<size_t>(Mp) * Kp <= qs.mxfp8_act_data_size &&
           mxfp8_sfatom_size(Mp, Kp) <= qs.mxfp8_act_sf_size;
}

// gemm.i8_attn_proj on the I8B32 copy; a row's bits do not depend on M. False = refused at launch.
static bool launch_i8b32(const WeightHandle& h, const Tensor& input, Tensor& output, const GemmContext& ctx) {
    const I8B32CacheEntry* i8 = h.entries.i8b32;
    return gemv_i8b32_f16(i8->q, i8->scales, static_cast<const half*>(input.data),
                          static_cast<half*>(output.data), static_cast<int>(h.shape[0]),
                          static_cast<int>(h.shape[1]), static_cast<int>(input.shape[0]), ctx.stream);
}

// Own MXFP8 GEMM on the quantized activation (column scale fused); false on refusal (N % 8 != 0), the caller
// keeps the handle's previous route. Stream-K borrows the NVFP4 prefill workspace (same stream); none under
// runtime.deterministic.
static bool mxfp8_prefill_gemm(const QuantScratch& qs, const MxFP8SfAtomWeight& cw, void* out, int M, int K,
                               float beta, cudaStream_t stream) {
    const int N = static_cast<int>(cw.N);
    void* ws = process_diag_deterministic() ? nullptr : qs.tile_workspace.get();
    if (!gemm_mxfp8_tile(qs.mxfp8_act_data.get(), qs.mxfp8_act_sf.get(), cw.data, cw.scale_factors,
                         cw.col_scale, out, M, N, K, stream, /*variant=*/-1, ws, qs.tile_workspace_size,
                         beta))
        return false;
    static LogOnce logged;  // activity proof, once
    if (logged.first()) {
        IMP_LOG_INFO("MXFP8 prefill: own tile GEMM ACTIVE (M=%d N=%d K=%d)", M, N, K);
    }
    return true;
}

// Native MXFP4 GEMM with M > 1 (or fp32 rows): W4A16. Each weight is dequantized to FP16 into the load-time
// scratch (largest non-LM-head weight), then FP16 GEMM with the FP16 activation: Qwen3.5-4B-mxfp4 PPL
// 11.6369 vs W4A4 14.2956 (ppl_4k). The LM head, larger than the scratch, runs in N slices through
// mxfp4_slice_out and lands in its columns by a 2-D copy. The shared workspace is off limits: the SSM/GDN
// buffers are carved from its start (configure_ssm_workspace).
// The fused MXFP4 W4A16 tile decodes E2M1 per stage (bit-equal to the scratch path below) where
// it wins in situ: M <= 1024 and >= 64 128x128 tiles (Qwen3.5-4B pp2048 gate/up 316 vs 254 + 50 us; N <= 128
// 35 vs ~3 us). fp32 LM-head rows keep the scratch path.
static bool mxfp4_tile_rows(const uint8_t* w, const uint8_t* s, const Tensor& input, Tensor& output, int M,
                            int N, int K, const GemmContext& ctx) {
    const bool det = process_diag_deterministic();  // every row: tile-invariant bits, chunk-invariant
    if (output.qtype != QType::F16 || input.qtype != QType::F16 ||
        (!det && (M > 1024 || ((M + 127) / 128) * ((N + 127) / 128) < 64)) || input.stride[0] != K ||
        output.stride[0] != N ||
        !gemm_mxfp4_f16_tile(input.data, w, s, output.data, M, N, K, 1.0f, 0.0f,
                             process_diag_cublas_fp16_acc(), ctx.stream))
        return false;
    static LogOnce logged;  // activity proof, once
    if (logged.first()) {
        IMP_LOG_INFO("mxfp4_tile: fused MXFP4 W4A16 GEMM ACTIVE (M=%d N=%d K=%d)", M, N, K);
    }
    return true;
}

static void mxfp4_prefill_gemm(const QuantScratch& qs, const WeightHandle& h, const Tensor& input,
                               Tensor& output, const GemmContext& ctx) {
    const int M = static_cast<int>(input.shape[0]);
    const int K = static_cast<int>(input.shape[1]);
    const int N = static_cast<int>(h.shape[0]);
    const bool out_f32 = output.qtype == QType::F32;
    const size_t es = out_f32 ? sizeof(float) : sizeof(half);
    const size_t row_w = static_cast<size_t>(K) * sizeof(half);
    const int rows_w = static_cast<int>(qs.mxfp4_wdeq_size / row_w);
    const int whole = N <= rows_w ? N : 0;
    const int rows_o = static_cast<int>(qs.mxfp4_wdeq_size / (static_cast<size_t>(M) * es));
    const int slice = whole > 0 ? whole : (std::min(rows_w, rows_o) / 8) * 8;
    if (ctx.beta != 0.0f || (output.qtype != QType::F16 && !out_f32) || K % 32 != 0 || slice <= 0 ||
        h.payload.mxfp4.weight == nullptr || h.payload.mxfp4.linear_scales == nullptr)
        throw std::runtime_error("MXFP4 GEMM: beta=" + std::to_string(ctx.beta) +
                                 " out=" + qtype_name(output.qtype) + " M=" + std::to_string(M) +
                                 " N=" + std::to_string(N) + " K=" + std::to_string(K) +
                                 " outside the W4A16 scratch contract");
    const auto* w = static_cast<const uint8_t*>(h.payload.mxfp4.weight);
    const auto* s = static_cast<const uint8_t*>(h.payload.mxfp4.linear_scales);
    if (mxfp4_tile_rows(w, s, input, output, M, N, K, ctx))
        return;
    for (int n0 = 0; n0 < N; n0 += slice) {
        const int nr = std::min(slice, N - n0);
        dequant_mxfp4_linear_to_fp16(w + (static_cast<size_t>(n0) * (K / 2)),
                                     s + (static_cast<size_t>(n0) * (K / 32)), nr, K, qs.mxfp4_wdeq.get(),
                                     ctx.stream);
        int64_t w_shape[2] = {nr, K};
        Tensor wt(qs.mxfp4_wdeq.get(), QType::F16, 2, w_shape, true);
        if (whole > 0) {
            gemm(input, wt, output, 1.0f, 0.0f, ctx.stream);
            break;
        }
        int64_t o_shape[2] = {M, nr};
        Tensor part(qs.mxfp4_slice_out.get(), output.qtype, 2, o_shape, true);
        gemm(input, wt, part, 1.0f, 0.0f, ctx.stream);
        IMP_CUDA_CHECK_LOG(cudaMemcpy2DAsync(static_cast<char*>(output.data) + (static_cast<size_t>(n0) * es),
                                             static_cast<size_t>(N) * es, qs.mxfp4_slice_out.get(), nr * es,
                                             nr * es, M, cudaMemcpyDeviceToDevice, ctx.stream));
    }
    static LogOnce logged;  // activity proof, once
    if (logged.first()) {
        IMP_LOG_INFO("MXFP4 GEMM: W4A16 dequant scratch ACTIVE (M=%d N=%d K=%d, slice %d)", M, N, K, slice);
    }
}

// gemm.nvfp4_prompt_a16_attn: rows from min_rows (prompt_a16_min_rows) of an NVFP4_SFATOM attention
// projection read the plain NVFP4 bytes (source_data + linear E4M3 source_scales, as smallm_weight) with
// FP16 activations.
static bool prompt_a16_view_ok(const WeightHandle& h, int M, int min_rows) {
    return min_rows > 0 && M >= min_rows && h.primary_tier == StorageTier::NVFP4_SFATOM &&
           !h.source_released && h.source_data != nullptr && h.source_scales != nullptr &&
           ((h.shape[1] * 2) % 64) == 0 && (h.shape[0] % 8) == 0;
}

GemmContext GemmRouter::gemm_ctx_(cudaStream_t stream, bool verify_small_m_routes) const {
    return GemmContext::make(stream, svc_.wcache, svc_.qscratch, svc_.cur_mode,
                             svc_.model->config().overrides.gemma4.force_mmvq, verify_small_m_routes);
}

// Conservative mirror of gemm_via_handle_'s M>1 routing: true only when
// the dispatch is guaranteed to reach the NVFP4 tile prefill block
// (which quantizes input into the shared activation scratch). Every
// earlier-return route in gemm_via_handle_ must answer false here.
bool GemmRouter::prefill_routes_nvfp4_sfatom_(TensorID id, int M, const GemmMode& mode) const {
    if (id == kInvalidTensorID)
        return false;
    const auto& h = svc_.registry.handle(id);
    if (nvfp4_prefill_copy_routes(h, M, mode.spec_verify, svc_.qscratch))
        return true;
    if (h.primary_tier != StorageTier::NVFP4_SFATOM)
        return false;
    if (prompt_a16_view_ok(h, M,
                           prompt_a16_min_rows(h, svc_.model->config(),
                                               svc_.dispatch_policy().gemm.nvfp4_prompt_a16_attn)))
        return false;
    // #1055: small-M verify chunks divert to the batched NVFP4 GEMV overlay
    // (native branch in gemm_via_handle_) — no SfAtom activation quant.
    if (mode.spec_verify && M <= 4 && h.source_data != nullptr && h.source_scales != nullptr)
        return false;
    StorageTier prefill = (h.prefill_tier != StorageTier::Undefined) ? h.prefill_tier : h.primary_tier;
    // FP16 / FP8 prefill-cache hits intercept before the NVFP4 tile block.
    if (prefill == StorageTier::FP16 && h.entries.fp16 != nullptr)
        return false;
    if (prefill == StorageTier::FP8 && h.entries.fp8 != nullptr)
        return false;
    // GGUF source with NVFP4 decode overlay: prefill dequants the original
    // quant, never reaches the NVFP4 tile block.
    if (h.source_data != nullptr && dequant_gpu_supported(h.source_qtype))
        return false;
    // The NVFP4 tile block itself requires the activation scratch.
    return svc_.qscratch.tile_act_data.get() != nullptr && svc_.qscratch.tile_act_sf.get() != nullptr;
}

// gemm_via_handle_: WeightHandle dispatch for all registered weights. M>1
// routes through weight_dispatch. M=1 beta=0 routes through gemv_dispatch
// or tier-specific handlers. M=1 beta!=0 routes through weight_dispatch
// (cuBLAS with beta). Undefined tier (budget-exhausted) reconstructs the
// weight Tensor from the handle and uses the uncached dequant fallback.
void GemmRouter::offload_enter_(int layer, int n_layers, cudaStream_t stream) {
    if (!svc_.offload_mgr)
        return;
    svc_.offload_mgr->ensure_layer(layer, stream);
    if (svc_.offload_mgr->is_offloaded(layer))
        rebind_streamed_sources_(layer);
    if (layer + 1 < n_layers)
        svc_.offload_mgr->prefetch_layer(layer + 1);
}

void GemmRouter::offload_leave_(int layer, cudaStream_t stream) {
    if (!svc_.offload_mgr)
        return;
    svc_.offload_mgr->release_layer(layer, stream);
    if (svc_.offload_mgr->is_offloaded(layer))
        rebind_streamed_sources_(layer);
}

void GemmRouter::rebind_streamed_sources_(int layer) {
    // The for_each_streamable_matmul set (model/layer_host_keep.h) with its registry ids.
    const auto& L = svc_.model->layer(layer);
    const std::pair<const Tensor*, TensorID> streamed[] = {
        {&L.wq, L.wq_id},         {&L.wk, L.wk_id},     {&L.wv, L.wv_id},         {&L.wo, L.wo_id},
        {&L.w_gate, L.w_gate_id}, {&L.w_up, L.w_up_id}, {&L.w_down, L.w_down_id},
    };
    for (const auto& [w, id] : streamed) {
        if (id == kInvalidTensorID)
            continue;
        WeightHandle& h = svc_.registry.handle(id);
        h.source_data = w->data;
        bind_cache_entries(h, svc_.wcache);  // the entries the maps hold under the new pointer
    }
}

void GemmRouter::gemm_via_handle_(TensorID id, const Tensor& input, Tensor& output, const GemmContext& ctx) {
    const auto& h = svc_.registry.handle(id);
    dispatch_record::set_dense(h.kind, gemm_via_handle_(h, input, output, ctx));
}

void GemmRouter::record_dense_(std::initializer_list<TensorID> ids, DensePath p) const {
    (void)record_dense_if_(true, ids.begin(), static_cast<int>(ids.size()), p);
}

// The widest sibling launch is gemv_dp4a_multi (kDp4aMultiMaxSegs = 4 weights).
bool GemmRouter::record_dense_if_(bool ok, const TensorID* ids, int n, DensePath p) const {
    TensorKind kinds[8];
    int k = 0;
    for (int i = 0; ok && i < n && k < static_cast<int>(std::size(kinds)); ++i) {
        if (ids[i] >= 0 && ids[i] < static_cast<TensorID>(svc_.registry.size()))
            kinds[k++] = svc_.registry.handle(ids[i]).kind;
    }
    dispatch_record::set_dense_each(kinds, k, p);
    return ok;
}

// gemm_via_handle_ launchers, one per DensePath. Each launches its path and returns true, or false when the
// kernel refused at launch (dense_path_can_decline); the gates live in select_dense_path.

static bool launch_mxfp8_prefill_copy(const WeightHandle& h, const Tensor& input, Tensor& output,
                                      const GemmContext& ctx, const QuantScratch& qs) {
    // Quantizes the activation into the MXFP8 scratch on every call (ssm_in and gdn_gate share one input).
    const int Mp = static_cast<int>(input.shape[0]);
    const int Kp = static_cast<int>(input.shape[1]);
    quantize_fp16_to_mxfp8_sfatom(input.data, qs.mxfp8_act_data.get(), qs.mxfp8_act_sf.get(), Mp, Kp,
                                  ctx.stream);
    return mxfp8_prefill_gemm(qs, *h.entries.mxfp8_prefill, output.data, Mp, Kp, ctx.beta, ctx.stream);
}

// The source is the weight (Undefined tier, or an FP16 prefill tier without a cache entry): the uncached
// fallback keeps the kind (diagnosis) and the NVFP4 scale sidecars (a real dequant, never raw bytes to
// cuBLAS).
static void launch_uncached_fallback(const WeightHandle& h, const Tensor& input, Tensor& output,
                                     const GemmContext& ctx) {
    Tensor weight(const_cast<void*>(h.source_data), h.source_qtype, 2, h.shape, true);
    weight.kind = h.kind;
    weight.scales = h.source_scales;
    weight.tensor_scale = h.source_tensor_scale;
    gemm_dispatch_uncached_fallback(input, weight, output, ctx, ctx.mode.decode_rows);
}

// An F16 source runs verify and decode rows (few_step_rows) through gemv_fp16_rows (gemv_fp16_kernel order,
// one weight pass). Any other source: verify rows take one M = 1 call per row, decode rows the batched call.
static void launch_uncached_fallback_rows(const WeightHandle& h, const Tensor& input, Tensor& output,
                                          const GemmContext& ctx, int M) {
    if (few_step_rows(ctx.mode, M) && ctx.beta == 0.0f && h.source_qtype == QType::F16 &&
        h.source_data != nullptr && input.qtype == QType::F16 && output.qtype == QType::F16 &&
        input.stride[0] == h.shape[1] && output.stride[0] == h.shape[0] &&
        gemv_fp16_rows(static_cast<const half*>(h.source_data), static_cast<const half*>(input.data),
                       static_cast<half*>(output.data), static_cast<int>(h.shape[0]),
                       static_cast<int>(h.shape[1]), M, ctx.stream))
        return;
    if (!ctx.mode.spec_verify || M < 2 || M > kSpecVerifyA16MaxRows || ctx.beta != 0.0f) {
        launch_uncached_fallback(h, input, output, ctx);
        return;
    }
    for (int r = 0; r < M; ++r) {
        Tensor out_r = output.slice(r, r + 1);
        launch_uncached_fallback(h, input.slice(r, r + 1), out_r, ctx);
    }
}

// `h` runs gemv_fp16_kernel (1 row) or gemv_fp16_rows (verify rows) on its F16 source for this call.
static bool fp16_source_rows(const WeightHandle& h, const Tensor& input, const Tensor& output) {
    return h.source_qtype == QType::F16 && h.source_data != nullptr && output.qtype == QType::F16 &&
           input.stride[0] == h.shape[1] && output.stride[0] == h.shape[0];
}

bool GemmRouter::try_fp16_pair_dispatch_(TensorID id_a, TensorID id_b, const Tensor& input, Tensor& out_a,
                                         Tensor& out_b, const GemmContext& ctx) {
    const int M = static_cast<int>(input.shape[0]);
    if (svc_.calib || ctx.beta != 0.0f || input.qtype != QType::F16 || id_a == kInvalidTensorID ||
        id_b == kInvalidTensorID || (M != 1 && !few_step_rows(ctx.mode, M)))
        return false;
    const auto& a = svc_.registry.handle(id_a);
    const auto& b = svc_.registry.handle(id_b);
    if (!fp16_source_rows(a, input, out_a) || !fp16_source_rows(b, input, out_b) ||
        a.shape[0] != b.shape[0] ||
        select_dense_path(dense_facts_(a, input, out_a, ctx)) != DensePath::UNCACHED_FALLBACK ||
        select_dense_path(dense_facts_(b, input, out_b, ctx)) != DensePath::UNCACHED_FALLBACK)
        return false;
    const TensorID ids[2] = {id_a, id_b};
    return record_dense_if_(gemv_fp16_pair_rows(static_cast<const half*>(a.source_data),
                                                static_cast<const half*>(b.source_data),
                                                static_cast<const half*>(input.data),
                                                static_cast<half*>(out_a.data),
                                                static_cast<half*>(out_b.data), static_cast<int>(a.shape[0]),
                                                static_cast<int>(a.shape[1]), M, ctx.stream),
                            ids, 2, DensePath::GEMV_FP16_PAIR);
}

// The native NVFP4 source as an NVFP4 view (packed K / 2 bytes per row, linear micro-scales).
static NvFP4QuantResult native_nvfp4_view(const WeightHandle& h) {
    NvFP4QuantResult nv;
    nv.packed_data = const_cast<void*>(h.source_data);
    nv.micro_scales = h.source_scales;
    nv.tensor_scale = h.source_tensor_scale;
    nv.N = h.shape[0];
    nv.K = h.shape[1] * 2;
    return nv;
}

static void launch_gemv_nvfp4(const NvFP4QuantResult& nv, const Tensor& input, Tensor& output,
                              const GemmContext& ctx) {
    gemv_nvfp4_kpar(nv, reinterpret_cast<const half*>(input.data), reinterpret_cast<half*>(output.data),
                    static_cast<int>(nv.N), static_cast<int>(nv.K), ctx.stream);
}

// gemv_fp8 writes half; an NVFP4_SFATOM primary stores K / 2 bytes per row, the FP8 copy K.
static void launch_gemv_fp8(const WeightHandle& h, const Tensor& input, Tensor& output,
                            const GemmContext& ctx) {
    const FP8CacheEntry* fp8 = h.entries.fp8;
    int64_t wshape[2] = {h.shape[0],
                         (h.primary_tier == StorageTier::NVFP4_SFATOM) ? h.shape[1] * 2 : h.shape[1]};
    Tensor fp8_w(fp8->weight.data, QType::FP8_E4M3, 2, wshape, true);
    if (fp8->d_row_scales)
        gemv_fp8_rowscale(fp8_w, input, output, fp8->d_row_scales, ctx.stream);
    else
        gemv_fp8(fp8_w, input, output, fp8->host_scale, ctx.stream);
}

// One weight pass for all rows: 2..4 verify rows with the M=1 GEMV's bits, else 2..32 decode rows; false
// (shape outside the kernel's range) declines to the next rung.
static bool launch_gemv_fp8_rows(const WeightHandle& h, const Tensor& input, Tensor& output,
                                 const GemmContext& ctx, int M) {
    const FP8CacheEntry* fp8 = h.entries.fp8;
    const int K = static_cast<int>((h.primary_tier == StorageTier::NVFP4_SFATOM) ? h.shape[1] * 2
                                                                                 : h.shape[1]);
    const auto run = [&](auto* rows) {
        return rows(fp8->weight.data, fp8->d_row_scales, static_cast<const half*>(input.data),
                    static_cast<half*>(output.data), static_cast<int>(h.shape[0]), K, M, ctx.stream);
    };
    // K outside the decode kernel's chunking (Nemotron-3-Nano in_proj, 2688) takes the verify kernel, 2..4
    // rows.
    return (!ctx.mode.spec_verify && run(gemv_fp8_rowscale_f16)) || run(gemv_fp8_rowscale_rows);
}

// Spec-verify chunk (#998, #1055): one weight pass per MR <= 4 tile, beta = 1 accumulates (o / down
// residual). The GGUF overlay arm aligns verify argmax with decode; the native arm wins only in the
// single-tile regime.
static void launch_verify_batched(const NvFP4QuantResult& nv, const Tensor& input, Tensor& output,
                                  const GemmContext& ctx, int M) {
    auto& fn = (ctx.beta == 1.0f) ? gemm_nvfp4_batched_acc : gemm_nvfp4_batched;
    fn(nv, reinterpret_cast<const half*>(input.data), reinterpret_cast<half*>(output.data),
       static_cast<int>(nv.N), static_cast<int>(nv.K), M, ctx.stream);
}

// A16 small-M (gemm.nvfp4_smallm_a4=false): FP16 activations into the dequant+HMMA kernel (K % 128, M <= 32).
static bool launch_smallm_a16(GemmRouter& ex, const NvFP4QuantResult& nv, const Tensor& input, Tensor& output,
                              const GemmContext& ctx, int M) {
    const int N = static_cast<int>(nv.N);
    const size_t need16 = gemm_nvfp4_smallm_workspace_bytes(N);
    ex.ensure_smallm_ws_(need16, ctx.stream);
    return ex.smallm_ws_bytes_ >= need16 &&
           gemm_nvfp4_smallm(nv, reinterpret_cast<const half*>(input.data),
                             reinterpret_cast<half*>(output.data), M, N, static_cast<int>(nv.K),
                             ex.smallm_ws_.get(), ctx.stream,
                             /*accumulate=*/ctx.beta == 1.0f);
}

// A4 small-M: quantizes activation rows into the executor scratch (plain layout, unit tensor scale) and reads
// both sides packed (the FP16 variant lost to L2 eviction of its x tile). smallm_policy.h picks the kernel;
// a shape none serves, or a capture with a too-small workspace, refuses (prewarm_smallm_workspace sizes
// both).
static bool launch_smallm_a4(GemmRouter& ex, const WeightHandle& h, const NvFP4QuantResult& nv,
                             const Tensor& input, Tensor& output, const GemmContext& ctx, int M) {
    const int N = static_cast<int>(nv.N);
    const int K = static_cast<int>(nv.K);
    const SmallMKernel kern = smallm_kernel_for(kSmallMImpl, N, K);
    const size_t need = smallm_workspace_bytes(kern, N, K);
    ex.ensure_smallm_ws_(need, ctx.stream);
    const size_t xq_need = ((size_t)32 * (K / 2)) + ((size_t)32 * (K / 16));
    ex.ensure_smallm_xq_(xq_need, ctx.stream);
    if (kern == SmallMKernel::kNone || ex.smallm_ws_bytes_ < need || ex.smallm_xq_bytes_ < xq_need)
        return false;
    uint8_t* xq_packed = static_cast<uint8_t*>(ex.smallm_xq_.get());
    uint8_t* xq_scales = xq_packed + ((size_t)32 * (K / 2));
    // Shared-activation skip: the previous dispatch quantized this input (act-quant hint, or a live producer
    // stamp from a fused rmsnorm / swiglu + quantize) and the scratch tag confirms it: one quantize saved.
    const float as = h.act_scale;
    const bool tag_match = ex.smallm_xq_tag().holds(input.data, M, K, as);
    const bool hint_match = ctx.act_quant_hint_data != nullptr && ctx.act_quant_hint_data == input.data &&
                            ctx.act_quant_hint_m == M && ctx.act_quant_hint_k == K;
    if (!(tag_match && (hint_match || ex.smallm_xq_tag().producer_live()))) {
        quantize_fp16_to_nvfp4_into(input.data, M, K, xq_packed, xq_scales, /*tensor_scale=*/as, ctx.stream);
        ex.smallm_xq_tag().stamp_quantize(input.data, M, K, as);
    }
    NvFP4QuantResult xq;
    xq.packed_data = xq_packed;
    xq.micro_scales = xq_scales;
    xq.tensor_scale = as;
    xq.N = M;
    xq.K = K;
    return smallm_launch_a4(kern, nv, xq, reinterpret_cast<half*>(output.data), M, N, K, ex.smallm_ws_.get(),
                            ctx.beta, ctx.stream);
}

// dp4a dense straight from Q4_K / Q5_K blocks (0.55 vs 2.0 B/elem), weight-stationary TILE_M = 16: wins at
// M <= 64. The q8_1 / d8 prefill scratch and the smem tile (sm_120 opt-in 99 KiB, K up to ~4400) must fit.
static bool dp4a_dense_fits(const WeightHandle& h, const GemmContext& ctx, int M) {
    const auto* qs = ctx.qscratch;
    if (!qs || !qs->q8_1_prefill_buf.data() || !qs->d8_prefill_buf.data())
        return false;
    const int K = static_cast<int>(h.shape[1]);
    const size_t smem_needed = static_cast<size_t>(16) * (K / 32) * 36;
    const size_t needed_q8 = static_cast<size_t>(M) * ((K + 31) / 32) * sizeof(block_q8_1);
    const size_t needed_d8 = static_cast<size_t>(M) * ((K + 31) / 32) * sizeof(float);
    return smem_needed <= kSm120SmemOptinBytes && needed_q8 <= qs->q8_1_prefill_bytes &&
           needed_d8 <= qs->d8_prefill_bytes;
}

static void launch_dp4a_dense(const WeightHandle& h, const Tensor& input, Tensor& output,
                              const GemmContext& ctx, int M) {
    const auto* qs = ctx.qscratch;
    auto& fn = (h.source_qtype == QType::Q4_K) ? gemm_q4k_dp4a_dense : gemm_q5k_dp4a_dense;
    fn(h.source_data, reinterpret_cast<const half*>(input.data), reinterpret_cast<half*>(output.data),
       qs->q8_1_prefill_buf.data(), qs->d8_prefill_buf.data(), M, static_cast<int>(h.shape[0]),
       static_cast<int>(h.shape[1]), ctx.stream);
}

// gemm.nvfp4_prompt_a16_attn (B-85): FP16 activations on the W4A16 decode tile; alpha folds the tensor scale
// and the decoder's 2^-8 (gemm_nvfp4_f16_tile.h).
static bool launch_prompt_a16(const WeightHandle& h, const Tensor& input, Tensor& output,
                              const GemmContext& ctx, int M) {
    const NvFP4QuantResult nv = native_nvfp4_view(h);
    if (!gemm_nvfp4_f16_tile(input.data, nv.packed_data, nv.micro_scales, output.data, M,
                             static_cast<int>(nv.N), static_cast<int>(nv.K), nv.tensor_scale * 256.0f,
                             ctx.beta, false, ctx.stream))
        return false;
    static LogOnce logged;  // activity proof, once
    if (logged.first()) {
        IMP_LOG_INFO("nvfp4_prompt_a16_attn: W4A16 prompt GEMM ACTIVE (M=%d N=%lld K=%lld)", M,
                     static_cast<long long>(nv.N), static_cast<long long>(nv.K));
    }
    return true;
}

// NVFP4_SFATOM legacy FP8 companion after a tile refusal.
static void launch_sfatom_fp8(const WeightHandle& h, const Tensor& input, Tensor& output,
                              const GemmContext& ctx) {
    const FP8CacheEntry* fp8 = h.entries.fp8;
    int64_t wshape[2] = {h.shape[0], h.shape[1] * 2};
    Tensor fp8_w(fp8->weight.data, QType::FP8_E4M3, 2, wshape, true);
    gemm_cublaslt(input, fp8_w, output, 1.0f, ctx.beta, nullptr, fp8->d_scale, ctx.stream);
}

// Facts for select_dense_path. Scratch- and map-reading gates run only where their rung can be reached.
DenseGemmFacts GemmRouter::dense_facts_(const WeightHandle& h, const Tensor& input, const Tensor& output,
                                        const GemmContext& ctx) const {
    DenseGemmFacts f;
    f.M = static_cast<int>(input.shape[0]);
    f.beta = ctx.beta;
    f.in_f16 = input.qtype == QType::F16;
    f.out_f16 = output.qtype == QType::F16;
    f.out_f32 = output.qtype == QType::F32;
    f.decode_rows = ctx.mode.decode_rows;
    f.spec_verify = ctx.mode.spec_verify;
    f.spec_verify_small_m = ctx.spec_verify_small_m;
    f.verify_smallm = ctx.spec_verify_small_m && verify_smallm_rows(ctx.mode, f.M);
    f.verify_a16_rows = f.M <= kSpecVerifyA16MaxRows;
    f.primary = h.primary_tier;
    f.decode = h.decode_tier != StorageTier::Undefined ? h.decode_tier : h.primary_tier;
    f.prefill = h.prefill_tier != StorageTier::Undefined ? h.prefill_tier : h.primary_tier;
    f.source_qtype = h.source_qtype;
    f.has_source = h.source_data != nullptr;
    f.has_source_scales = h.source_scales != nullptr;
    f.source_released = h.source_released;
    f.source_dequantable = dequant_gpu_supported(h.source_qtype);
    f.has_sfatom_sf = h.payload.nvfp4_sfatom.sf != nullptr;
    f.has_mxfp8_prefill = h.entries.mxfp8_prefill != nullptr;
    f.has_nvfp4_prefill = h.entries.nvfp4_prefill != nullptr;
    f.has_i8b32 = h.entries.i8b32 != nullptr;
    f.has_nvfp4 = h.entries.nvfp4 != nullptr;
    f.has_fp8 = h.entries.fp8 != nullptr;
    f.fp8_row_scales = f.has_fp8 && h.entries.fp8->d_row_scales != nullptr;
    f.has_fp16 = h.entries.fp16 != nullptr;
    f.q8_planes_only = h.entries.q8_planes_only;
    f.mxfp8_copy_ok = f.M > 32 && f.has_mxfp8_prefill &&
                      mxfp8_prefill_copy_ok(h, input, output, ctx, svc_.qscratch);
    f.nvfp4_copy_ok = f.M > 32 && f.has_nvfp4_prefill && f.beta == 0.0f && f.in_f16 && f.out_f16 &&
                      nvfp4_prefill_copy_routes(h, f.M, ctx.mode.spec_verify, svc_.qscratch);
    f.source_gemv_ok = source_gemv_ready(h, input, output, ctx);
    if (NvFP4QuantResult nv; f.M <= 32 && smallm_weight(h, nv, ctx.mode.decode_rows)) {
        f.smallm_weight = true;
        f.smallm_k = static_cast<int>(nv.K);
    }
    f.smallm_a4 = smallm_a4_for(h, svc_.model->config(), dispatch_policy().gemm.nvfp4_smallm_a4);
    f.dp4a_fits = f.M <= 64 && (h.source_qtype == QType::Q4_K || h.source_qtype == QType::Q5_K) &&
                  dp4a_dense_fits(h, ctx, f.M);
    f.prompt_a16_ok = f.in_f16 && f.out_f16 &&
                      prompt_a16_view_ok(h, f.M,
                                         prompt_a16_min_rows(h, svc_.model->config(),
                                                             dispatch_policy().gemm.nvfp4_prompt_a16_attn)) &&
                      input.shape[1] == h.shape[1] * 2 && output.shape[1] == h.shape[0];
    return f;
}

// Launches `p`; false = its kernel refused at launch.
bool GemmRouter::run_dense_path_(DensePath p, const WeightHandle& h, const Tensor& input, Tensor& output,
                                 const GemmContext& ctx) {
    const int M = static_cast<int>(input.shape[0]);
    switch (p) {
        case DensePath::MXFP8_PREFILL_COPY:
            return launch_mxfp8_prefill_copy(h, input, output, ctx, svc_.qscratch);
        case DensePath::NVFP4_PREFILL_COPY:
            return dispatch_nvfp4_sfatom_prefill(*h.entries.nvfp4_prefill, input, output, ctx, M);
        case DensePath::GEMV_I8B32:
            return launch_i8b32(h, input, output, ctx);
        case DensePath::RELEASED_SOURCE:
            released_source_gemm_(h, input, output, ctx);
            return true;
        case DensePath::SOURCE_GEMV:
            return source_gemv(h, input, output, ctx);
        case DensePath::UNCACHED_FALLBACK:
            launch_uncached_fallback_rows(h, input, output, ctx, M);
            return true;
        case DensePath::GEMV_NVFP4:
            launch_gemv_nvfp4(*h.entries.nvfp4, input, output, ctx);
            return true;
        case DensePath::GEMV_FP8:
        case DensePath::GEMV_FP8_ROWSCALE:
            launch_gemv_fp8(h, input, output, ctx);
            return true;
        case DensePath::GEMV_FP8_ROWS:
            return launch_gemv_fp8_rows(h, input, output, ctx, M);
        case DensePath::GEMV_NVFP4_SOURCE:
            launch_gemv_nvfp4(native_nvfp4_view(h), input, output, ctx);
            return true;
        case DensePath::GEMV_DISPATCH:
            imp::gemv_dispatch(h, input, output, ctx.stream);
            return true;
        case DensePath::VERIFY_NVFP4_OVERLAY:
            launch_verify_batched(*h.entries.nvfp4, input, output, ctx, M);
            return true;
        case DensePath::VERIFY_NVFP4_SOURCE:
            launch_verify_batched(native_nvfp4_view(h), input, output, ctx, M);
            return true;
        case DensePath::SMALLM_A16:
        case DensePath::SMALLM_A4: {
            NvFP4QuantResult nv;
            if (!smallm_weight(h, nv, ctx.mode.decode_rows))
                return false;
            return p == DensePath::SMALLM_A16 ? launch_smallm_a16(*this, nv, input, output, ctx, M)
                                              : launch_smallm_a4(*this, h, nv, input, output, ctx, M);
        }
        case DensePath::GGUF_IN_PLACE: {
            const Tensor w(const_cast<void*>(h.source_data), h.source_qtype, 2, h.shape, true);
            return gemm_uncached_in_place(input, w, output, ctx, ctx.mode.decode_rows);
        }
        case DensePath::DP4A_Q4K:
        case DensePath::DP4A_Q5K:
            launch_dp4a_dense(h, input, output, ctx, M);
            return true;
        case DensePath::FP16_CACHE:
            gemm(input, *h.entries.fp16, output, 1.0f, ctx.beta, ctx.stream);
            return true;
        default:
            return run_prompt_path_(p, h, input, output, ctx);
    }
}

// The exits after the FP16 tier: the FP8 tier, prompt rows on quantized primaries and the last routes.
bool GemmRouter::run_prompt_path_(DensePath p, const WeightHandle& h, const Tensor& input, Tensor& output,
                                  const GemmContext& ctx) {
    const int M = static_cast<int>(input.shape[0]);
    switch (p) {
        case DensePath::FP8_PREFILL:
            gemm_fp8_prefill_(h, *h.entries.fp8, input, output, ctx);
            return true;
        case DensePath::IMMA_SOURCE:
            return imma_source_prefill(h, input, output, ctx, M, ctx.mode.decode_rows);
        case DensePath::GGUF_SOURCE_DEQUANT:
            gguf_source_fallback(h, input, output, ctx, ctx.mode.decode_rows);
            return true;
        case DensePath::NVFP4_PROMPT_A16:
            return launch_prompt_a16(h, input, output, ctx, M);
        case DensePath::NVFP4_TILE:
            return dispatch_nvfp4_sfatom_prefill(sfatom_weight_of(h), input, output, ctx, M, h.act_scale);
        case DensePath::NVFP4_TIER_FP8:
            launch_sfatom_fp8(h, input, output, ctx);
            return true;
        case DensePath::NVFP4_DEQUANT:
            gemm_nvfp4(native_nvfp4_view(h), input, output, ctx.stream, ctx.beta, ctx.nvfp4_dequant_ws());
            return true;
        case DensePath::MXFP4_PREFILL:
            mxfp4_prefill_gemm(svc_.qscratch, h, input, output, ctx);
            return true;
        case DensePath::GGUF_SOURCE_NO_SFATOM:
            launch_gguf_source_no_sfatom(h, input, output, ctx);
            return true;
        case DensePath::GENERIC_DISPATCH:
            imp::gemm_dispatch(nullptr, h, input, output, 1.0f, ctx.beta, svc_.ws.shared(),
                               svc_.ws.shared_size(), ctx.stream, ctx.nvfp4_dequant_ws());
            return true;
        default:
            IMP_CHECK(false, "gemm_via_handle_: %s is not a ladder exit", dense_path_name(p));
            return false;
    }
}

DensePath GemmRouter::gemm_via_handle_(const WeightHandle& h, const Tensor& input, Tensor& output,
                                       const GemmContext& ctx) {
    // Activation calibration ([calibration] enabled): the activation the weight consumes, before any tier.
    if (svc_.calib)
        svc_.calib->accumulate(svc_.cur_layer, h.kind, input, ctx.stream);

    DenseGemmFacts f = dense_facts_(h, input, output, ctx);
    DensePath p = select_dense_path(f);
    while (!run_dense_path_(p, h, input, output, ctx)) {
        IMP_CHECK(dense_path_can_decline(p), "gemm_via_handle_: %s refused but cannot decline",
                  dense_path_name(p));
        f.decline(p);
        p = select_dense_path(f);
    }
    if (f.M > 32 && f.has_mxfp8_prefill)
        log_mxfp8_prefill_copy_route(h, f.M, ctx.beta, p == DensePath::MXFP8_PREFILL_COPY);
    if (f.M > 32 && f.has_nvfp4_prefill && p != DensePath::MXFP8_PREFILL_COPY)
        log_nvfp4_prefill_copy_route(h, f.M, ctx.beta, p == DensePath::NVFP4_PREFILL_COPY);
    return p;
}

// The small-M family (scratch growth, producer fusions, sibling dispatch) lives in gemm_router_smallm.cpp,
// gemm_fp8_prefill_ and the FP8 x FP8 members in gemm_router_fp8.cpp.

}  // namespace imp
