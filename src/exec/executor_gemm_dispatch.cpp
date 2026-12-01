// executor_gemm_dispatch.cu — GEMM dispatch entry for the executor.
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
#include "exec/executor.h"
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

// Last route of gemm_via_handle_. A GGUF source with an SfAtom-less NVFP4_SFATOM entry (Phase 3 G3)
// has no SfAtom form for the M=1 beta != 0 call that lands here: the source serves it.
// M=1 GEMV on the quantized source (dp4a/MMVQ via the kernel registry). False when the source is
// 16-bit, absent, or the registry declines.
static bool source_gemv(const WeightHandle& h, const Tensor& input, Tensor& output, const GemmContext& ctx) {
    const auto* qs = ctx.qscratch;
    if (!qs || h.source_qtype == QType::NONE || h.source_qtype == QType::F16 ||
        h.source_qtype == QType::BF16 || h.source_data == nullptr || output.qtype == QType::F32 ||
        input.stride[0] != h.shape[1])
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

static DensePath gemm_handle_last_route(const WeightHandle& h, const Tensor& input, Tensor& output,
                                        const GemmContext& ctx, bool decode_rows, void* ws, size_t ws_size) {
    if (h.primary_tier == StorageTier::NVFP4_SFATOM && h.payload.nvfp4_sfatom.sf == nullptr &&
        h.source_data != nullptr && dequant_gpu_supported(h.source_qtype)) {
        static LogOnce logged;
        if (logged.first()) {
            IMP_LOG_INFO("gemm: GGUF %s weight without SfAtom, M=%lld beta=%.0f runs on the source",
                         qtype_name(h.source_qtype), static_cast<long long>(input.shape[0]), ctx.beta);
        }
        gguf_source_fallback(h, input, output, ctx, decode_rows);
        return DensePath::GGUF_SOURCE_NO_SFATOM;
    }
    imp::gemm_dispatch(nullptr, h, input, output, 1.0f, ctx.beta, ws, ws_size, ctx.stream,
                       ctx.nvfp4_dequant_ws());
    return DensePath::GENERIC_DISPATCH;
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

void GraphExecutor::gemm_nvfp4_prequant_(TensorID id, const Tensor& input, const void* act,
                                         const void* act_sf, Tensor& output, const GemmContext& ctx) {
    const auto& h = registry_.handle(id);
    const int M = static_cast<int>(input.shape[0]);
    const bool ok = h.primary_tier == StorageTier::NVFP4_SFATOM && ctx.beta == 0.0f &&
                    dispatch_nvfp4_sfatom_prefill(sfatom_weight_of(h), input, output, ctx, M, h.act_scale,
                                                  act, act_sf);
    IMP_CHECK(ok, "gemm_nvfp4_prequant_: %s M=%d refused, no FP16 input to fall back on",
              tensor_kind_name(h.kind), M);
    dispatch_record::set_dense(h.kind, DensePath::NVFP4_PREQUANT);
}

// gemm.nvfp4_gdn_proj_prefill: an FP16-primary handle with an NVFP4 prefill copy (phase 3d,
// keyed by source pointer; the handle's tiers stay FP16 so every other M keeps its route).
// True prefill only: M>32 keeps the batched decode rows on FP16, the spec verify chunk
// stays on the path its acceptance was measured on.
// The source is F16 with tier FP16 (FP8 decode sidecar demoted it) or Undefined (no cache
// entry at all, e.g. gdn_gate and ssm_in on Qwen3.6-35B), never a quantized one.
static bool nvfp4_prefill_copy_routes(const WeightHandle& h, int M, bool spec_verify, const WeightCaches& wc,
                                      const QuantScratch& qs) {
    return M > 32 && !spec_verify && h.source_qtype == QType::F16 &&
           (h.primary_tier == StorageTier::FP16 || h.primary_tier == StorageTier::Undefined) &&
           wc.nvfp4_sfatom_prefill.contains(h.source_data) && qs.tile_act_data.get() != nullptr &&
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

// The MXFP8 prefill copy serves this call: F16 in/out, overwrite, no verify, 16-bit source, scratch fits.
static bool mxfp8_prefill_copy_ok(const WeightHandle& h, const Tensor& input, const Tensor& output,
                                  const GemmContext& ctx, const QuantScratch& qs) {
    const int Mp = static_cast<int>(input.shape[0]);
    const int Kp = static_cast<int>(input.shape[1]);
    return ctx.beta == 0.0f && input.qtype == QType::F16 && output.qtype == QType::F16 &&
           !ctx.mode.spec_verify && h.source_qtype == QType::F16 &&
           (h.primary_tier == StorageTier::FP16 || h.primary_tier == StorageTier::Undefined) &&
           qs.mxfp8_act_data.get() != nullptr && qs.mxfp8_act_sf.get() != nullptr &&
           static_cast<size_t>(Mp) * Kp <= qs.mxfp8_act_data_size &&
           mxfp8_sfatom_size(Mp, Kp) <= qs.mxfp8_act_sf_size;
}

// gemm.i8_attn_proj: decode rows (M = 1, or <= 16 generated / draft rows) read the I8B32 copy; a row's bits
// do not depend on M. Prompt rows keep the 16-bit source. False = not served here.
static bool i8b32_decode(const WeightHandle& h, const Tensor& input, Tensor& output, const GemmContext& ctx) {
    const I8B32CacheEntry* i8 = h.entries.i8b32;
    const int rows = static_cast<int>(input.shape[0]);
    return i8 != nullptr && ctx.beta == 0.0f && input.qtype == QType::F16 && output.qtype == QType::F16 &&
           (rows == 1 || (rows <= 16 && ctx.mode.decode_rows)) &&
           gemv_i8b32_f16(i8->q, i8->scales, static_cast<const half*>(input.data),
                          static_cast<half*>(output.data), static_cast<int>(h.shape[0]),
                          static_cast<int>(h.shape[1]), rows, ctx.stream);
}

// Own MXFP8 GEMM on the quantized activation (column scale fused); false on refusal (N % 8 != 0), the caller
// keeps the handle's previous route. Stream-K borrows the NVFP4 prefill workspace (same stream); none under
// runtime.deterministic.
static bool mxfp8_prefill_gemm(const QuantScratch& qs, const MxFP8SfAtomWeight& cw, void* out, int M, int K,
                               cudaStream_t stream) {
    const int N = static_cast<int>(cw.N);
    void* ws = process_diag_deterministic() ? nullptr : qs.tile_workspace.get();
    if (!gemm_mxfp8_tile(qs.mxfp8_act_data.get(), qs.mxfp8_act_sf.get(), cw.data, cw.scale_factors,
                         cw.col_scale, out, M, N, K, stream, /*variant=*/-1, ws, qs.tile_workspace_size))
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

// gemm.nvfp4_prompt_a16_attn: prompt rows (M>32) of an NVFP4_SFATOM attention projection read the plain
// NVFP4 bytes (source_data + linear E4M3 source_scales, as smallm_weight_) with FP16 activations.
static bool prompt_a16_view(const WeightHandle& h, int M, bool on, NvFP4QuantResult& nv) {
    const bool attn = h.kind == TensorKind::WQ || h.kind == TensorKind::WK || h.kind == TensorKind::WV ||
                      h.kind == TensorKind::WO || h.kind == TensorKind::QKV_FUSED;
    if (!on || !attn || M <= 32 || h.primary_tier != StorageTier::NVFP4_SFATOM || h.source_released ||
        h.source_data == nullptr || h.source_scales == nullptr || ((h.shape[1] * 2) % 64) != 0 ||
        (h.shape[0] % 8) != 0)
        return false;
    nv.packed_data = const_cast<void*>(h.source_data);
    nv.micro_scales = h.source_scales;
    nv.tensor_scale = h.source_tensor_scale;
    nv.N = h.shape[0];
    nv.K = h.shape[1] * 2;
    return true;
}

GemmContext GraphExecutor::gemm_ctx_(cudaStream_t stream, bool verify_small_m_routes) const {
    return GemmContext::make(stream, wcache_, qscratch_, cur_mode_,
                             model_->config().overrides.gemma4.force_mmvq, verify_small_m_routes);
}

// Conservative mirror of gemm_via_handle_'s M>1 routing: true only when
// the dispatch is guaranteed to reach the NVFP4 tile prefill block
// (which quantizes input into the shared activation scratch). Every
// earlier-return route in gemm_via_handle_ must answer false here.
bool GraphExecutor::prefill_routes_nvfp4_sfatom_(TensorID id, int M, const GemmMode& mode) const {
    if (id == kInvalidTensorID)
        return false;
    const auto& h = registry_.handle(id);
    if (nvfp4_prefill_copy_routes(h, M, mode.spec_verify, wcache_, qscratch_))
        return true;
    if (h.primary_tier != StorageTier::NVFP4_SFATOM)
        return false;
    if (NvFP4QuantResult nv; prompt_a16_view(h, M, dispatch_policy().gemm.nvfp4_prompt_a16_attn, nv))
        return false;
    // #1055: small-M verify chunks divert to the batched NVFP4 GEMV overlay
    // (native branch in gemm_via_handle_) — no SfAtom activation quant.
    if (mode.spec_verify && M <= 4 && h.source_data != nullptr && h.source_scales != nullptr)
        return false;
    StorageTier prefill =
        (h.prefill_tier != StorageTier::Undefined) ? h.prefill_tier : h.primary_tier;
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
    return qscratch_.tile_act_data.get() != nullptr && qscratch_.tile_act_sf.get() != nullptr;
}

// gemm_via_handle_: WeightHandle dispatch for all registered weights. M>1
// routes through weight_dispatch. M=1 beta=0 routes through gemv_dispatch
// or tier-specific handlers. M=1 beta!=0 routes through weight_dispatch
// (cuBLAS with beta). Undefined tier (budget-exhausted) reconstructs the
// weight Tensor from the handle and uses the uncached dequant fallback.
void GraphExecutor::offload_enter_(int layer, int n_layers, cudaStream_t stream) {
    if (!offload_mgr_)
        return;
    offload_mgr_->ensure_layer(layer, stream);
    if (offload_mgr_->is_offloaded(layer))
        rebind_streamed_sources_(layer);
    if (layer + 1 < n_layers)
        offload_mgr_->prefetch_layer(layer + 1);
}

void GraphExecutor::offload_leave_(int layer, cudaStream_t stream) {
    if (!offload_mgr_)
        return;
    offload_mgr_->release_layer(layer, stream);
    if (offload_mgr_->is_offloaded(layer))
        rebind_streamed_sources_(layer);
}

void GraphExecutor::rebind_streamed_sources_(int layer) {
    // The for_each_streamable_matmul set (model/layer_host_keep.h) with its registry ids.
    const auto& L = model_->layer(layer);
    const std::pair<const Tensor*, TensorID> streamed[] = {
        {&L.wq, L.wq_id},         {&L.wk, L.wk_id},     {&L.wv, L.wv_id},        {&L.wo, L.wo_id},
        {&L.w_gate, L.w_gate_id}, {&L.w_up, L.w_up_id}, {&L.w_down, L.w_down_id},
    };
    for (const auto& [w, id] : streamed) {
        if (id == kInvalidTensorID)
            continue;
        WeightHandle& h = registry_.handle(id);
        h.source_data = w->data;
        bind_cache_entries(h, wcache_);  // the entries the maps hold under the new pointer
    }
}

void GraphExecutor::gemm_via_handle_(TensorID id, const Tensor& input,
                                     Tensor& output, const GemmContext& ctx) {
    const auto& h = registry_.handle(id);
    dispatch_record::set_dense(h.kind, gemm_via_handle_(h, input, output, ctx));
}

void GraphExecutor::record_dense_(std::initializer_list<TensorID> ids, DensePath p) const {
    (void)record_dense_if_(true, ids.begin(), static_cast<int>(ids.size()), p);
}

// The widest sibling launch is gemv_dp4a_multi (kDp4aMultiMaxSegs = 4 weights).
bool GraphExecutor::record_dense_if_(bool ok, const TensorID* ids, int n, DensePath p) const {
    TensorKind kinds[8];
    int k = 0;
    for (int i = 0; ok && i < n && k < static_cast<int>(std::size(kinds)); ++i) {
        if (ids[i] >= 0 && ids[i] < static_cast<TensorID>(registry_.size()))
            kinds[k++] = registry_.handle(ids[i]).kind;
    }
    dispatch_record::set_dense_each(kinds, k, p);
    return ok;
}

DensePath GraphExecutor::gemm_via_handle_(const WeightHandle& h, const Tensor& input, Tensor& output,
                                          const GemmContext& ctx) {
    // Activation calibration ([calibration] enabled). Placed before the tier
    // switch so the statistic is the activation the weight consumes, not
    // whatever a particular tier's kernel happens to materialise.
    if (calib_)
        calib_->accumulate(cur_layer_, h.kind, input, ctx.stream);

    // MXFP8 prefill copy of an F16 GDN projection (gemm.mxfp8_gdn_proj_prefill): the same
    // gate as the NVFP4 copy below, checked first. Quantizes the activation into the MXFP8
    // scratch on every call (ssm_in and gdn_gate share one input; the dedupe is a later lever).
    if (static_cast<int>(input.shape[0]) > 32 && h.entries.mxfp8_prefill != nullptr) {
        const int Mp = static_cast<int>(input.shape[0]);
        const int Kp = static_cast<int>(input.shape[1]);
        const auto& cw = *h.entries.mxfp8_prefill;
        const auto& qs = qscratch_;
        bool active = mxfp8_prefill_copy_ok(h, input, output, ctx, qs);
        if (active) {
            quantize_fp16_to_mxfp8_sfatom(input.data, qs.mxfp8_act_data.get(), qs.mxfp8_act_sf.get(), Mp, Kp,
                                          ctx.stream);
            active = mxfp8_prefill_gemm(qs, cw, output.data, Mp, Kp, ctx.stream);
        }
        log_mxfp8_prefill_copy_route(h, Mp, ctx.beta, active);
        if (active)
            return DensePath::MXFP8_PREFILL_COPY;
    }

    // NVFP4 prefill copy of an F16 GDN projection (gemm.nvfp4_gdn_proj_prefill). Ahead of the
    // tier split: on Qwen3.6-35B ssm_in and gdn_gate sit in no cache (tier Undefined) and
    // ssm_out carries the FP8 sidecar (tier FP16). Declines (beta=1, M<=32, spec verify, no
    // scratch) fall through to the route the handle had before.
    if (static_cast<int>(input.shape[0]) > 32 && h.entries.nvfp4_prefill != nullptr) {
        const int Mp = static_cast<int>(input.shape[0]);
        const bool active = ctx.beta == 0.0f && input.qtype == QType::F16 && output.qtype == QType::F16 &&
                            nvfp4_prefill_copy_routes(h, Mp, ctx.mode.spec_verify, wcache_, qscratch_) &&
                            dispatch_nvfp4_sfatom_prefill(*h.entries.nvfp4_prefill, input, output, ctx, Mp);
        log_nvfp4_prefill_copy_route(h, Mp, ctx.beta, active);
        if (active)
            return DensePath::NVFP4_PREFILL_COPY;
    }

    if (i8b32_decode(h, input, output, ctx))
        return DensePath::GEMV_I8B32;

    // Phase 4b freed the source: rebuild it from a copy, never read source_data.
    if (h.source_released) {
        released_source_gemm_(h, input, output, ctx);
        return DensePath::RELEASED_SOURCE;
    }

    if (h.primary_tier == StorageTier::Undefined) {
        // Q4_K token GEMV without an FP16 tier (Q4_K in place): the same kernel the FP16 tier runs.
        if (h.source_qtype == QType::Q4_K && input.shape[0] == 1 && ctx.beta == 0.0f &&
            source_gemv(h, input, output, ctx))
            return DensePath::SOURCE_GEMV;
        Tensor weight(const_cast<void*>(h.source_data), h.source_qtype, 2, h.shape, true);
        // Preserve semantic identity + NVFP4 scale sidecars so the uncached
        // fallback can (a) diagnose which weight leaked and (b) route packed
        // NVFP4 to a real dequant instead of feeding raw bytes to cuBLAS.
        weight.kind = h.kind;
        weight.scales = h.source_scales;
        weight.tensor_scale = h.source_tensor_scale;
        gemm_dispatch_uncached_fallback(input, weight, output, ctx, ctx.mode.decode_rows);
        return DensePath::UNCACHED_FALLBACK;
    }

    int M = static_cast<int>(input.shape[0]);

    // ---- Decode (M=1, beta=0): use decode_tier for GEMV dispatch ----
    if (M == 1 && ctx.beta == 0.0f) {
        StorageTier decode = h.decode_tier;
        if (decode == StorageTier::Undefined)
            decode = h.primary_tier;

        switch (decode) {
            case StorageTier::NVFP4_LINEAR: {
                if (const NvFP4CacheEntry* nv = h.entries.nvfp4) {
                    gemv_nvfp4_kpar(*nv, reinterpret_cast<const half*>(input.data),
                                    reinterpret_cast<half*>(output.data), static_cast<int>(nv->N),
                                    static_cast<int>(nv->K), ctx.stream);
                    return DensePath::GEMV_NVFP4;
                }
                break;
            }
            case StorageTier::FP8: {
                const FP8CacheEntry* fp8 = h.entries.fp8;
                // gemv_fp8 writes half — decline non-F16 outputs (falls back
                // to the source-tier GEMV below, matching the FP16 case).
                if (fp8 != nullptr && output.qtype == QType::F16) {
                    int64_t wshape[2] = {h.shape[0], (h.primary_tier == StorageTier::NVFP4_SFATOM)
                                                         ? h.shape[1] * 2
                                                         : h.shape[1]};
                    Tensor fp8_w(fp8->weight.data, QType::FP8_E4M3, 2, wshape, true);
                    if (fp8->d_row_scales) {
                        gemv_fp8_rowscale(fp8_w, input, output, fp8->d_row_scales, ctx.stream);
                        return DensePath::GEMV_FP8_ROWSCALE;
                    }
                    gemv_fp8(fp8_w, input, output, fp8->host_scale, ctx.stream);
                    return DensePath::GEMV_FP8;
                }
                break;
            }
            case StorageTier::NVFP4_SFATOM: {
                // Native NVFP4: use source data for GEMV (micro_scales in source_scales)
                if (h.source_data && h.source_scales) {
                    NvFP4QuantResult nv;
                    nv.packed_data = const_cast<void*>(h.source_data);
                    nv.micro_scales = h.source_scales;
                    nv.tensor_scale = h.source_tensor_scale;
                    nv.N = h.shape[0];
                    nv.K = h.shape[1] * 2;
                    gemv_nvfp4_kpar(nv,
                                    reinterpret_cast<const half*>(input.data),
                                    reinterpret_cast<half*>(output.data),
                                    static_cast<int>(nv.N),
                                    static_cast<int>(nv.K), ctx.stream);
                    return DensePath::GEMV_NVFP4_SOURCE;
                }
                break;
            }
            case StorageTier::MXFP4:
                // The MXFP4 GEMV writes fp16: fp32 rows (perplexity LM head, one-row tail) take the prefill
                // route.
                if (output.qtype == QType::F32)
                    break;
                imp::gemv_dispatch(h, input, output, ctx.stream);
                return DensePath::GEMV_DISPATCH;
            case StorageTier::FP16: {
                if (source_gemv(h, input, output, ctx))
                    return DensePath::SOURCE_GEMV;
                imp::gemv_dispatch(h, input, output, ctx.stream);
                return DensePath::GEMV_DISPATCH;
            }
            default:
                imp::gemv_dispatch(h, input, output, ctx.stream);
                return DensePath::GEMV_DISPATCH;
        }
    }

    // ---- Prefill (M>1): use prefill_tier for GEMM dispatch ----
    {
        StorageTier prefill = h.prefill_tier;
        if (prefill == StorageTier::Undefined)
            prefill = h.primary_tier;
        // Graph-captured verify steps above kSpecVerifyA16MaxRows rows take the small-M block; eager
        // verify keeps the batched GEMV (smallm there: 10.93 -> 15.02 ms per verify).
        const bool verify_smallm = ctx.spec_verify_small_m && verify_smallm_rows_(ctx.mode, M);

        // Spec-verify chunk (#998): reads the NVFP4 decode overlay in one weight
        // pass per MR<=4 tile instead of dequantizing the source (GGUF K-quants
        // with no direct small-M kernel, e.g. Q6_K, otherwise pay ~7x a decode
        // step per verify). Also aligns verify argmax with the decode path. M cap
        // = largest capture bucket (33). Scoped to dequantable GGUF sources;
        // native-ST NVFP4 weights read NVFP4 directly via the NVFP4 tile block below
        // (prefill_routes_nvfp4_sfatom_ must answer false here for those).
        // A graph-captured verify routes the chunk to the small-M block instead.
        if (ctx.spec_verify_small_m && !verify_smallm && (ctx.beta == 0.0f || ctx.beta == 1.0f) && M <= 33 &&
            input.qtype == QType::F16 && output.qtype == QType::F16 && h.source_data != nullptr &&
            dequant_gpu_supported(h.source_qtype)) {
            if (const NvFP4CacheEntry* nv = h.entries.nvfp4) {
                // beta=1 (o/down residual add, #1055): accumulate variant —
                // previously these two fell through to the per-chunk dequant
                // path the overlay exists to avoid.
                auto& fn = (ctx.beta == 1.0f) ? gemm_nvfp4_batched_acc : gemm_nvfp4_batched;
                fn(*nv, reinterpret_cast<const half*>(input.data), reinterpret_cast<half*>(output.data),
                   static_cast<int>(h.shape[0]), static_cast<int>(h.shape[1]), M, ctx.stream);
                return DensePath::VERIFY_NVFP4_OVERLAY;
            }
        }
        // #1055: native ST-NVFP4 verify chunks. The NVFP4 tile prefill block serves
        // them correctly (CUTLASS, measured then: low bandwidth at tiny M); the batched GEMV
        // reads the weight once per MR=4 tile, winning only in the single-tile regime:
        // hard cap M<=4, larger chunks stay on the tile block. Same weight + linear
        // micro-scales as the M=1 decode GEMV, but NOT the same kernel (decode
        // uses gemv_nvfp4_kpar, verify uses gemm_nvfp4_batched); no argmax parity
        // with non-speculative greedy output either way (docs/LIMITATIONS.md).
        if (ctx.spec_verify_small_m && !verify_smallm && (ctx.beta == 0.0f || ctx.beta == 1.0f) &&
            M <= kSpecVerifyA16MaxRows && input.qtype == QType::F16 && output.qtype == QType::F16 &&
            h.primary_tier == StorageTier::NVFP4_SFATOM && h.source_data != nullptr &&
            h.source_scales != nullptr && !dequant_gpu_supported(h.source_qtype)) {
            NvFP4QuantResult nv;
            nv.packed_data = const_cast<void*>(h.source_data);
            nv.micro_scales = h.source_scales;
            nv.tensor_scale = h.source_tensor_scale;
            nv.N = h.shape[0];
            nv.K = h.shape[1] * 2;
            auto& fn = (ctx.beta == 1.0f) ? gemm_nvfp4_batched_acc : gemm_nvfp4_batched;
            fn(nv, reinterpret_cast<const half*>(input.data),
               reinterpret_cast<half*>(output.data), static_cast<int>(nv.N),
               static_cast<int>(nv.K), M, ctx.stream);
            return DensePath::VERIFY_NVFP4_SOURCE;
        }

        // Small-M NVFP4 GEMM: batched decode at
        // n_seq<=32. impl 2/3 (kSmallMImpl) is the native mxf4nvf4 producer/consumer
        // pipeline on the SAME plain weight bytes the M=1 decode GEMVs read (vs
        // the CUTLASS 128x128 block-scaled tile it replaces); impl 1 keeps the
        // refuted W4A16 dequant+HMMA kernel for A/B. Spec-verify chunks keep their
        // documented paths (#1055). Weight is the native NVFP4 source or, on
        // decode rows of a GGUF source, its NVFP4 decode overlay (smallm_weight_, #1897).
        NvFP4QuantResult nv;
        if ((!ctx.spec_verify_small_m || verify_smallm) && M <= 32 &&
            (ctx.beta == 0.0f || ctx.beta == 1.0f) && input.qtype == QType::F16 &&
            output.qtype == QType::F16 && smallm_weight_(h, nv, ctx.mode.decode_rows)) {
            const int N = static_cast<int>(nv.N);
            const int K = static_cast<int>(nv.K);
            // A16 (gemm.nvfp4_smallm_a4=false): FP16 activations into the
            // dequant+HMMA kernel, no activation quantize (K%128, M<=32).
            if (!dispatch_policy().gemm.nvfp4_smallm_a4 && (K % 128) == 0) {
                const size_t need16 = gemm_nvfp4_smallm_workspace_bytes(N);
                ensure_smallm_ws_(need16, ctx.stream);
                if (smallm_ws_bytes_ >= need16 &&
                    gemm_nvfp4_smallm(nv, reinterpret_cast<const half*>(input.data),
                                      reinterpret_cast<half*>(output.data), M, N, K, smallm_ws_.get(),
                                      ctx.stream,
                                      /*accumulate=*/ctx.beta == 1.0f))
                    return DensePath::SMALLM_A16;
            }
            // smallm_policy.h: impl 3 = v2 on its single-stripe shapes, else the weight-streaming kernel
            // (ws, K % 64); impl 2 = v2 (K % 256); else the dequant+HMMA kernel on packed activations
            // (v1, K % 128). A shape no kernel serves skips the activation quantize.
            const SmallMKernel kern = smallm_kernel_for(kSmallMImpl, N, K);
            const size_t need = smallm_workspace_bytes(kern, N, K);
            const bool kernel_ok = kern != SmallMKernel::kNone;
            // Capturing with a too-small workspace falls through (the NVFP4 tile on
            // a native source, the dequant route on a GGUF one);
            // prewarm_smallm_workspace sizes both scratches at init.
            ensure_smallm_ws_(need, ctx.stream);
            // A4: quantizes activation rows into the executor scratch (plain layout,
            // unit tensor scale) and reads both sides packed. The FP16 variant lost to
            // L2 eviction of its large x tile; packed x is far smaller. Scratch sized
            // for K_max on first eager use, like the split-K workspace.
            const size_t xq_need = ((size_t)32 * (K / 2)) + ((size_t)32 * (K / 16));
            ensure_smallm_xq_(xq_need, ctx.stream);
            if (kernel_ok && smallm_ws_bytes_ >= need && smallm_xq_bytes_ >= xq_need) {
                uint8_t* xq_packed = static_cast<uint8_t*>(smallm_xq_.get());
                uint8_t* xq_scales = xq_packed + ((size_t)32 * (K / 2));
                // Shared-activation skip: the call site marked this input as already
                // quantized by the PREVIOUS dispatch (act-quant hint), and the scratch tag
                // confirms it still holds exactly that quantize. Saves one quantize launch
                // + a [M,K] FP16 read per second member of a gate/up, q/k/v or GDN in/z pair.
                const float as = h.act_scale;
                const bool tag_match = smallm_xq_tag_.holds(input.data, M, K, as);
                const bool hint_match = ctx.act_quant_hint_data != nullptr &&
                                        ctx.act_quant_hint_data == input.data &&
                                        ctx.act_quant_hint_m == M && ctx.act_quant_hint_k == K;
                // Producer fusion (fused rmsnorm/swiglu+quantize) accepts a matching tag
                // without a hint while its stamp is live: no view of the buffer handed out since.
                const bool prequant = tag_match && (hint_match || smallm_xq_tag_.producer_live());
                if (!prequant) {
                    quantize_fp16_to_nvfp4_into(input.data, M, K, xq_packed, xq_scales,
                                                /*tensor_scale=*/as, ctx.stream);
                    smallm_xq_tag_.stamp_quantize(input.data, M, K, as);
                }
                NvFP4QuantResult xq;
                xq.packed_data = xq_packed;
                xq.micro_scales = xq_scales;
                xq.tensor_scale = as;
                xq.N = M;
                xq.K = K;
                if (smallm_launch_a4(kern, nv, xq, reinterpret_cast<half*>(output.data), M, N, K,
                                     smallm_ws_.get(), ctx.beta, ctx.stream))
                    return DensePath::SMALLM_A4;
            }
        }

        // dp4a dense: computes directly from Q4_K/Q5_K blocks (0.55 B/elem)
        // instead of the FP16 cache (2.0 B/elem). Weight-stationary TILE_M=16, so
        // it re-reads the weight ceil(M/16) times; only wins at small M (<=64,
        // memory-bound). sm_120 smem cap 99 KiB fits K up to ~4400.
        // M <= 32 on a Q4_K / Q5_K source, 2..32 on the other GGUF sources: the in-place kernels read the
        // blocks once (UD-Q4_K_M pp16 Q4_K avg 137 us; the FP16 copy at verify rows: 116 us per 17408 x 5120
        // cuBLAS call). Other qtypes decline there; M = 1 keeps its route.
        const bool k_quant = h.source_qtype == QType::Q4_K || h.source_qtype == QType::Q5_K;
        if (prefill == StorageTier::FP16 && M <= 32 && (M >= 2 || k_quant) && h.source_data != nullptr &&
            !h.entries.q8_planes_only) {  // dropped Q8_0 source
            Tensor w(const_cast<void*>(h.source_data), h.source_qtype, 2, h.shape, true);
            if (gemm_uncached_in_place(input, w, output, ctx, ctx.mode.decode_rows))
                return DensePath::GGUF_IN_PLACE;
        }
        if (prefill == StorageTier::FP16 && ctx.beta == 0.0f && M <= 64) {
            const auto* qs = ctx.qscratch;
            if (qs && qs->q8_1_prefill_buf.data() && qs->d8_prefill_buf.data()) {
                int N = static_cast<int>(h.shape[0]);
                int K = static_cast<int>(h.shape[1]);
                size_t smem_needed = static_cast<size_t>(16) * (K / 32) * 36;
                size_t needed_q8 = static_cast<size_t>(M) * ((K + 31) / 32) * sizeof(block_q8_1);
                size_t needed_d8 = static_cast<size_t>(M) * ((K + 31) / 32) * sizeof(float);
                if (smem_needed <= kSm120SmemOptinBytes && needed_q8 <= qs->q8_1_prefill_bytes &&
                    needed_d8 <= qs->d8_prefill_bytes) {
                    if (h.source_qtype == QType::Q4_K) {
                        gemm_q4k_dp4a_dense(h.source_data, reinterpret_cast<const half*>(input.data),
                                            reinterpret_cast<half*>(output.data), qs->q8_1_prefill_buf.data(),
                                            qs->d8_prefill_buf.data(), M, N, K, ctx.stream);
                        return DensePath::DP4A_Q4K;
                    }
                    if (h.source_qtype == QType::Q5_K) {
                        gemm_q5k_dp4a_dense(h.source_data, reinterpret_cast<const half*>(input.data),
                                            reinterpret_cast<half*>(output.data), qs->q8_1_prefill_buf.data(),
                                            qs->d8_prefill_buf.data(), M, N, K, ctx.stream);
                        return DensePath::DP4A_Q5K;
                    }
                }
            }
        }

        if (prefill == StorageTier::FP16) {
            if (const Fp16CacheEntry* fp16 = h.entries.fp16) {
                gemm(input, *fp16, output, 1.0f, ctx.beta, ctx.stream);
                return DensePath::FP16_CACHE;
            }
            // FP16-resident or dequantable source with no cache entry: the source IS
            // the weight (e.g. only the fp8_ssm_proj decode sidecar exists). Routes
            // through the uncached fallback exactly as the pre-sidecar Undefined tier
            // did; falling further through would hand cuBLAS a null payload.
            if (h.source_data &&
                (h.source_qtype == QType::F16 || h.source_qtype == QType::BF16 ||
                 dequant_gpu_supported(h.source_qtype))) {
                Tensor weight(const_cast<void*>(h.source_data), h.source_qtype, 2, h.shape, true);
                weight.kind = h.kind;
                weight.scales = h.source_scales;
                weight.tensor_scale = h.source_tensor_scale;
                gemm_dispatch_uncached_fallback(input, weight, output, ctx, ctx.mode.decode_rows);
                return DensePath::UNCACHED_FALLBACK;
            }
        }
        if (prefill == StorageTier::FP8) {
            if (const FP8CacheEntry* fp8 = h.entries.fp8) {
                gemm_fp8_prefill_(h, *fp8, input, output, ctx);
                return DensePath::FP8_PREFILL;
            }
        }
    }

    // GGUF source with an NVFP4 decode-only overlay (mode 1 additive): for
    // prefill (M>1) must dequant the ORIGINAL Q*_K source to FP16, since
    // running prefill on the 4-bit NVFP4 overlay corrupts the prompt context
    // and degenerates output. Reached only when no FP16/FP8 prefill cache
    // exists (sm_120 disables FP8 prefill, #428). Decode rows read the NVFP4
    // cache instead (M=1 and 2..32-row small-M, #1897). Native NVFP4
    // SafeTensors models are excluded (source_qtype rejected by dequant_gpu_supported()) and use the NVFP4
    // tile path.
    if (M > 1 && h.source_data != nullptr && dequant_gpu_supported(h.source_qtype) &&
        (h.primary_tier == StorageTier::NVFP4_SFATOM || h.primary_tier == StorageTier::NVFP4_LINEAR)) {
        if (imma_source_prefill(h, input, output, ctx, M, ctx.mode.decode_rows))
            return DensePath::IMMA_SOURCE;
        gguf_source_fallback(h, input, output, ctx, ctx.mode.decode_rows);
        return DensePath::GGUF_SOURCE_DEQUANT;
    }

    // gemm.nvfp4_prompt_a16_attn (B-85): FP16 activations on the W4A16 decode tile; alpha folds the
    // tensor scale and the decoder's 2^-8 (gemm_nvfp4_f16_tile.h). Declines fall through to W4A4.
    if (NvFP4QuantResult nv; input.qtype == QType::F16 && output.qtype == QType::F16 &&
                             prompt_a16_view(h, M, dispatch_policy().gemm.nvfp4_prompt_a16_attn, nv) &&
                             input.shape[1] == nv.K && output.shape[1] == nv.N &&
                             gemm_nvfp4_f16_tile(input.data, nv.packed_data, nv.micro_scales, output.data, M,
                                                 static_cast<int>(nv.N), static_cast<int>(nv.K),
                                                 nv.tensor_scale * 256.0f, ctx.beta, false, ctx.stream)) {
        static LogOnce logged;  // activity proof, once
        if (logged.first()) {
            IMP_LOG_INFO("nvfp4_prompt_a16_attn: W4A16 prompt GEMM ACTIVE (M=%d N=%lld K=%lld)", M,
                         static_cast<long long>(nv.N), static_cast<long long>(nv.K));
        }
        return DensePath::NVFP4_PROMPT_A16;
    }

    // ---- NVFP4_SFATOM tier prefill via GemmKernelRegistry (own tile GEMM, qscratch buffers) ----
    if (M > 1 && h.primary_tier == StorageTier::NVFP4_SFATOM) {
        // Act-quant dedupe (QKV / gate-up share one normed input, see the
        // with_act_quant_hint call sites) and the beta=1 decline live in the helper.
        if (dispatch_nvfp4_sfatom_prefill(sfatom_weight_of(h), input, output, ctx, M, h.act_scale))
            return DensePath::NVFP4_TILE;
        // FP8 fallback for NVFP4_SFATOM (legacy path)
        if (const FP8CacheEntry* fp8 = h.entries.fp8) {
            int64_t wshape[2] = {h.shape[0], h.shape[1] * 2};
            Tensor fp8_w(fp8->weight.data, QType::FP8_E4M3, 2, wshape, true);
            gemm_cublaslt(input, fp8_w, output, 1.0f, ctx.beta, nullptr, fp8->d_scale, ctx.stream);
            return DensePath::NVFP4_TIER_FP8;
        }
    }

    // Native-NVFP4 prefill (M>1) safety net: dequant the packed weight to FP16
    // and run gemm() (cuBLASLt). Reached when the NVFP4 tile path declines and
    // there is no FP16/FP8 prefill companion (native source rejected by
    // dequant_gpu_supported()). Without this, dispatch falls to the generic
    // gemm(), which hands cuBLAS an unsupported FP16xINT8 GEMM
    // (CUBLAS_STATUS_NOT_SUPPORTED) -> silent repeated-token garbage + IMA
    // (hit Qwen3.6-35B-A3B-NVFP4's shared-expert gate/up). Slower than the tile GEMM but correct; only
    // fires on decline.
    if (M > 1 && h.source_data && h.source_scales &&
        (h.primary_tier == StorageTier::NVFP4_SFATOM || h.primary_tier == StorageTier::NVFP4_LINEAR) &&
        (h.source_qtype == QType::NVFP4 || h.source_qtype == QType::INT8)) {
        NvFP4QuantResult nv;
        nv.packed_data = const_cast<void*>(h.source_data);
        nv.micro_scales = h.source_scales;
        nv.tensor_scale = h.source_tensor_scale;
        nv.N = h.shape[0];
        nv.K = h.shape[1] * 2;  // packed K/2 → logical K
        gemm_nvfp4(nv, input, output, ctx.stream, ctx.beta, ctx.nvfp4_dequant_ws());
        return DensePath::NVFP4_DEQUANT;
    }

    if ((M > 1 || output.qtype == QType::F32) && h.primary_tier == StorageTier::MXFP4) {
        mxfp4_prefill_gemm(qscratch_, h, input, output, ctx);
        return DensePath::MXFP4_PREFILL;
    }

    return gemm_handle_last_route(h, input, output, ctx, ctx.mode.decode_rows, ws_.shared(),
                                  ws_.shared_size());
}

// Producer-side NVFP4 quantize fusion (batched decode): the small-M block
// quantizes its FP16 input into smallm_xq_ once per consumer GROUP (act-
// quant hint dedupes pair members); the producer fusion instead quantizes
// inside the kernel that WRITES the FP16 buffer (fused rmsnorm/swiglu),
// killing the separate launch and the [M,K] re-read. Gate mirrors the
// small-M route conditions; any failure falls back to unfused kernels.
// ensure_smallm_ws_ grows the small-M workspace/xq scratch: never
// allocates while `stream` is capturing (allocate_smallm_scratch sizes
// both from the T2 arena at init; growth past that is the lazy fallback).
// An arena slice is never freed (ViewOrOwned drops the view); it belongs to the arena.
void GraphExecutor::ensure_smallm_ws_(size_t need, cudaStream_t stream) {
    if (need <= smallm_ws_bytes_)
        return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess)
        cap = cudaStreamCaptureStatusActive;  // be conservative
    if (cap != cudaStreamCaptureStatusNone)
        return;
    // A graph captured on the old address must not replay it: the FFN and verify graph caches
    // drop on the workspace generation (I3, tools/check_graph_stability.py G1).
    const bool ws_moved = smallm_ws_.reset();  // an arena slice is dropped, a grown buffer released
    if (ws_moved)
        ws_.bump_generation();
    (void)smallm_ws_.set_owned(
        DeviceOwned<void>::allocate(vram_alloc_, need, "smallm_ws_grown", /*force=*/true));
    smallm_ws_bytes_ = smallm_ws_ ? need : 0;
}

void GraphExecutor::ensure_smallm_xq_(size_t xq_need, cudaStream_t stream) {
    if (xq_need <= smallm_xq_bytes_)
        return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess)
        cap = cudaStreamCaptureStatusActive;  // be conservative
    if (cap != cudaStreamCaptureStatusNone)
        return;
    const bool xq_moved = smallm_xq_.reset();
    if (xq_moved)
        ws_.bump_generation();  // as ensure_smallm_ws_: no replay on the old address
    (void)smallm_xq_.set_owned(
        DeviceOwned<void>::allocate(vram_alloc_, xq_need, "smallm_xq_grown", /*force=*/true));
    smallm_xq_bytes_ = smallm_xq_ ? xq_need : 0;
    smallm_xq_tag_.clear();  // fresh scratch holds nothing
}

// smallm_producer_xq_/tag_, rmsnorm/swiglu_for_smallm_ and
// try_smallm_pair_dispatch_ live in executor_gemm_smallm.cpp (2026-08-27
// split — see its header comment).

void GraphExecutor::gemm_fp8_prefill_(const WeightHandle& h, const FP8CacheEntry& e, const Tensor& input,
                                      Tensor& output, const GemmContext& ctx) {
    int64_t wshape[2] = {h.shape[0],
                         (h.primary_tier == StorageTier::NVFP4_SFATOM) ? h.shape[1] * 2 : h.shape[1]};
    Tensor fp8_w(e.weight.data, QType::FP8_E4M3, 2, wshape, true);
    // cuBLASLt has no F16 x FP8 GEMM (status 15): quantize the activation first.
    if (input.qtype == QType::F16 && e.d_scale) {
        if (const Fp8ActScale a_scale = quantize_act_fp8_(h, input, ctx.stream)) {
            Tensor fp8_in(qscratch_.fp8_act.get(), QType::FP8_E4M3, input.ndim, input.shape, true);
            gemm_fp8x8_(fp8_in, fp8_w, output, ctx.beta, a_scale, e.d_scale, ctx.mode, ctx.stream);
            return;
        }
    }
    // Native FP8 the activation scratch cannot serve: FP16 weight in the dequant scratch.
    const size_t w_f16 = static_cast<size_t>(wshape[0]) * wshape[1] * sizeof(half);
    if (e.native_source && input.qtype == QType::F16 && qscratch_.dequant.get() &&
        w_f16 <= qscratch_.dequant_size) {
        dequantize_fp8_e4m3_to_fp16(fp8_w.data, qscratch_.dequant.get(),
                                    static_cast<int>(wshape[0] * wshape[1]), e.host_scale, ctx.stream);
        Tensor w16(qscratch_.dequant.get(), QType::F16, 2, wshape, true);
        gemm(input, w16, output, 1.0f, ctx.beta, ctx.stream);
        return;
    }
    static LogOnce s_native_warned;
    if (e.native_source && s_native_warned.first())
        IMP_LOG_ERROR("native FP8 prefill: no activation or dequant scratch (N=%ld K=%ld)",
                      static_cast<long>(wshape[0]), static_cast<long>(wshape[1]));
    gemm_cublaslt(input, fp8_w, output, 1.0f, ctx.beta, nullptr, e.d_scale, ctx.stream);
}

DensePath GraphExecutor::gemm_fp8x8_(const Tensor& a8, const Tensor& w8, Tensor& out, float beta,
                                     Fp8ActScale a, const float* w_scale, const GemmMode& mode,
                                     cudaStream_t stream) {
    const int M = static_cast<int>(a8.numel() / a8.shape[a8.ndim - 1]);
    const int K = static_cast<int>(a8.shape[a8.ndim - 1]);
    const int N = static_cast<int>(w8.shape[0]);
    const bool own_ok = out.qtype == QType::F16 && a8.is_contiguous() && out.is_contiguous() && a && w_scale;
    // gemm.fp8_smallm_max_m: decode rows only (prompt rows stay on the M-invariant Lt pin, #2152).
    const int smallm_max = dispatch_policy().gemm.fp8_smallm_max_m;
    if (fp8_smallm_mode_rows(mode, fp8x8_min_rows_) && M <= smallm_max && own_ok &&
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
    void* sk_ws = (process_diag_deterministic() || a.per_row) ? nullptr : qscratch_.fp8_tile_ws.get();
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
                       .workspace_bytes = qscratch_.fp8_tile_ws_size,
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

void GraphExecutor::gemm_fp8x8_multi_(const TensorID* ids, const Tensor& a8, const Tensor* w8,
                                      Tensor* const* out, const float* const* w_scale, int count,
                                      Fp8ActScale a, const GemmMode& mode, cudaStream_t stream) {
    const int M = static_cast<int>(a8.numel() / a8.shape[a8.ndim - 1]);
    const int K = static_cast<int>(a8.shape[a8.ndim - 1]);
    const auto& g = dispatch_policy().gemm;
    bool ok = fp8_smallm_mode_rows(mode, fp8x8_min_rows_) && M <= g.fp8_smallm_max_m && a8.is_contiguous() &&
              count >= 2 && count <= kFp8SmallMMaxSiblings;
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

Fp8ActScale GraphExecutor::quantize_act_fp8_(const WeightHandle& hw, const Tensor& input,
                                             cudaStream_t stream) {
    if (!qscratch_.fp8_act.get() || !input.is_contiguous() ||
        static_cast<size_t>(input.numel()) > qscratch_.fp8_act_size)
        return {};
    if (hw.payload.fp8.d_act_scale && dispatch_policy().gemm.fp8_static_act_scale &&
        quantize_fp16_to_fp8_e4m3_dscale(input.data, qscratch_.fp8_act.get(), input.numel(),
                                         hw.payload.fp8.d_act_scale, stream))
        return {hw.payload.fp8.d_act_scale, false};
    // Per-token dynamic scales (vLLM's dynamic FP8): a row's codes and scale depend on that row only.
    // Served by the own small-M / tile GEMMs (K % 64 == 0, N % 8 == 0).
    const int K = static_cast<int>(input.shape[input.ndim - 1]);
    const int64_t M = K > 0 ? input.numel() / K : 0;
    if (qscratch_.d_act_row_scales.data() && M <= qscratch_.act_row_scales_n && K % 64 == 0 &&
        hw.shape[0] % 8 == 0 &&
        quantize_fp8_act_rows(input.data, qscratch_.fp8_act.get(), static_cast<int>(M), K,
                              qscratch_.d_act_row_scales.data(), stream)) {
        static LogOnce logged;  // activity proof, once
        if (logged.first()) {
            IMP_LOG_INFO("FP8 activations: per-token dynamic scales ACTIVE (M=%ld K=%d)",
                         static_cast<long>(M), K);
        }
        return {qscratch_.d_act_row_scales.data(), true};
    }
    // Legacy batch-wide absmax (K % 64 != 0, no row-scale scratch): a row depends on its batch.
    if (!qscratch_.d_act_scale.data())
        return {};
    static LogOnce warned;
    if (warned.first())
        IMP_LOG_WARN("FP8 activations: batch-wide absmax scale (M=%ld K=%d N=%ld), rows depend on the batch",
                     static_cast<long>(M), K, static_cast<long>(hw.shape[0]));
    Tensor fp8_in(qscratch_.fp8_act.get(), QType::FP8_E4M3, input.ndim, input.shape, true);
    quantize_fp16_to_fp8_e4m3(input, fp8_in, qscratch_.d_act_scale.data(), stream,
                              qscratch_.d_fp8_block_maxes.data(), qscratch_.d_fp8_absmax.data(),
                              qscratch_.fp8_max_grid);
    return {qscratch_.d_act_scale.data(), false};
}

}  // namespace imp
