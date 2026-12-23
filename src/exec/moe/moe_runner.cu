// MoE FFN forward pass, extracted from executor_forward.cu.
// MoeRunner::run_moe_ffn(): routing -> expert dispatch -> scatter -> residual add. The caller carves the
// moe_ phase views first (WorkspacePlanner::configure_moe_workspace).
// Dispatch paths: 1 NVFP4 decode fast (n=1); 2 TC fused (Q6K/Q4K GEMM);
// 3 scalar fused (dp4a GEMV, small experts); 4 batch (cuBLASLt / own grouped
// NVFP4 GEMM, large batches); 5 shared expert (parallel dense FFN when present).

#include "core/dispatch_policy.h"
#include "memory/device_alloc_all.h"
#include "exec/moe/moe_runner.h"
#include "exec/activation_calibrator.h"
#include "exec/gemm/gemm_router.h"
#include "exec/gemm/smallm_producers.h"
#include "exec/quant_scratch.h"
#include "exec/weight_handle.h"
#include "model/model.h"
#include "exec/executor_kernels.h"
#include "exec/moe/moe_router_route.h"
#include "exec/moe/moe_runner_internal.h"
#include "exec/moe/moe_runner_kernels.cuh"
#include "exec/gemm_context.h"
#include "exec/pre_dequant_internal.h"
#include "exec/executor_debug.h"
#include <atomic>
#include "compute/embedding.h"
#include "compute/ggml_mmvq.h"
#include "compute/layernorm.h"
#include "compute/rope.h"
#include "compute/gemm.h"
#include "compute/gemm_grouped.h"
#include "compute/gemm_moe_fused.h"
#include "compute/gemm_moe_fused_tc.h"
#include "compute/gemm_q6k.h"
#include "compute/nvfp4_sfatom_quant.h"
#include "compute/gemm_grouped_nvfp4_tile.h"
#include "compute/dispatch_record.h"  // resolved-path recording (#1205)
#include "compute/quantize_fp16_nvfp4_moe_native.h"
#include "compute/activation.h"
#include "compute/attention.h"
#include "compute/attention_cublas.h"
#include "compute/attention_paged.h"
#include "compute/moe_route_quant.h"
#include "compute/moe_routing.h"
#include "compute/sampling.h"
#include "compute/ssm.h"
#include "compute/gdn.h"
#include "quant/quant_gemm.h"
#include "quant/nvfp4_gemm.h"
#include "quant/dequant_gpu.h"
#include "quant/fp8_quant.h"
#include "quant/nvfp4_gemm.h"
#include "core/fallback_site.h"
#include "core/logging.h"
#include "memory/kv_cache.h"
#include "core/pdl.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>

namespace imp {

// Multiply each routing weight by the scale of its selected expert.
// Used by Gemma 4 to apply per-expert output scale before the routing sum.
__global__ void moe_apply_per_expert_scale_kernel(
    float* __restrict__ weights,          // [n_weights = n_tokens * top_k]
    const int32_t* __restrict__ indices,  // [n_weights]
    const __half* __restrict__ scales,    // [n_experts]
    int n_weights) {
    int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (idx >= n_weights)
        return;
    int eid = indices[idx];
    float s = __half2float(scales[eid]);
    weights[idx] *= s;
}

// Replace +/-Inf with 0 in an FP16 tensor (in-place).
// Used to sanitize FP16 GEMM outputs that overflow (e.g. Gemma 4 shared MLP at deep layers).
__global__ void sanitize_fp16_kernel(__half* __restrict__ data, int64_t n) {
    int64_t idx = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (idx >= n)
        return;
    __half v = data[idx];
    // __hisinf returns ±1 for ±inf, 0 otherwise. __hisnan returns non-zero for NaN.
    if (__hisinf(v) != 0 || __hisnan(v)) {
        data[idx] = __float2half(0.0f);
    }
}

namespace {

FallbackSite s_fb_calib_moe{"calib_moe_experts"};

// host_pool_ok lets host-resident experts through: fused decode kernels
// address base+idx*stride, and the expert cache's per-layer slot pool is
// exactly that shape, so run_moe_decode_fast can feed slot indices instead
// of expert ids. Without it, a host-resident layer drops to the serial fallback (far more kernel launches per
// layer).
// Mirrors run_moe_decode_fast: host NVFP4 route skips moe_expert_bias_glu, dp4a = both Q8_1 scratch buffers
// set.
static bool can_decode_fast(int n, const TransformerLayer& ly, void* dequant_buf, QType compute_dtype,
                            bool host_pool_ok, bool nvfp4_host_ready, bool expert_bias_glu,
                            const QuantScratch& qs) {
    if (n != 1 || compute_dtype != QType::F16)
        return false;
    // Host-resident NVFP4 experts have no packed 3-D tensor to test — the slot
    // path addresses the per-expert tensors directly. Its own predicate has
    // already checked everything this one would.
    if (nvfp4_host_ready && !expert_bias_glu)
        return true;
    const Tensor& up = ly.expert_up_packed;
    if (up.data == nullptr || dequant_buf == nullptr || !(up.on_device || host_pool_ok))
        return false;
    const bool non_gated = ly.expert_gate_packed.data == nullptr &&
                           (ly.expert_w_gate.empty() || ly.expert_w_gate[0].data == nullptr);
    // Device NVFP4 cache route reads only the cache, not the packed bytes.
    if (ly.nvfp4_moe_up_ptr != nullptr && ly.nvfp4_moe_down_ptr != nullptr &&
        (non_gated || ly.nvfp4_moe_gate_ptr != nullptr))
        return true;
    // #2444: gate, up and down each need an arm in the sub-path that runs; the dispatch throws otherwise.
    const bool dp4a = moe_decode_uses_dp4a(ly, qs.q8_1_buf.data() != nullptr && qs.d8_buf.data() != nullptr);
    auto has_arm = dp4a ? moe_dp4a_decode_supported : moe_fp16_decode_supported;
    if (!non_gated && (ly.expert_gate_packed.data == nullptr || !has_arm(ly.expert_gate_packed.qtype)))
        return false;
    return ly.expert_down_packed.data != nullptr && has_arm(up.qtype) && has_arm(ly.expert_down_packed.qtype);
}

}  // anonymous namespace

void MoeRunner::moe_ffn_phase2_state_and_norm_(int layer, cudaStream_t stream, MoeFfnContext& ctx) {
    const auto& cfg = svc_.model->config();
    const auto& prof = svc_.model->profile();
    const auto& ly = svc_.model->layer(layer);

    // Populate per-call context. Subsequent phase helpers read ctx directly.
    ctx.n = svc_.cur_n_tokens;
    ctx.d = cfg.d_model;
    ctx.ne = cfg.n_experts;
    ctx.top_k = cfg.n_experts_active;
    ctx.eff = svc_.max_expert_eff;
    ctx.eps = cfg.rms_norm_eps;
    ctx.es = dtype_size(svc_.compute_dtype);
    ctx.expanded = ctx.n * ctx.top_k;

    ctx.h = svc_.view_tokens(svc_.hidden, ctx.n);
    ctx.r = svc_.view_tokens(svc_.residual, ctx.n);
    // Retires the attention norm's small-M stamp on no: unconsumed when q/k/v took the NVFP4 tile in a
    // 2..32-row verify chunk, it let the shared expert read attention-normed rows.
    ctx.no = svc_.block_norm_view(ctx.n);

    // Save residual (skipped if the decode fast path will handle it). Gemma 4:
    // parallel branches use rmsnorm(h, pre_ffw_norm_2) for MoE experts vs
    // rmsnorm(h, ffn_norm) for the shared MLP; pick the MoE-side norm here.
    // Qwen3.5/3.6 GGUFs store FFN input norm as post_attention_norm (no
    // dedicated ffn_norm); match the same fallback chain run_ffn uses, or MoE
    // reuses the pre-attention norm and the residual stream explodes.
    const Tensor& norm_w = (prof.sandwich_norms && ly.ffn_pre_norm_2.data != nullptr) ? ly.ffn_pre_norm_2
                           : (ly.ffn_norm.data != nullptr)                            ? ly.ffn_norm
                           : (ly.post_attn_norm.data != nullptr)                      ? ly.post_attn_norm
                                                                                      : ly.attn_norm;

    // Pre-check: does NVFP4 MoE cache cover all expert tensors for this layer?
    // If so, the NVFP4 path doesn't need Q8_1 quantization (takes FP16 directly).
    if (ctx.n == 1 && svc_.compute_dtype == QType::F16) {
        bool has_up = (ly.nvfp4_moe_up_ptr != nullptr);
        bool has_down = (ly.nvfp4_moe_down_ptr != nullptr);
        ctx.nvfp4_covers_layer = has_up && has_down;
        if (ctx.nvfp4_covers_layer && ly.expert_gate_packed.data != nullptr) {
            ctx.nvfp4_covers_layer = (ly.nvfp4_moe_gate_ptr != nullptr);
        }
    }

    // Pre-check decode fast path (same logic as will_decode_fast below)
    ctx.will_skip_residual_copy =
        can_decode_fast(ctx.n, ly, svc_.moe.dequant_buf.get(), svc_.compute_dtype,
                        host_expert_pool_ready(ly.expert_up_packed, layer, svc_.expert_cache, svc_.moe,
                                               svc_.model->config().n_experts_active),
                        nvfp4_host_decode_ready(ly, layer, svc_.expert_cache, svc_.moe,
                                                svc_.model->config().n_experts_active),
                        prof.moe_expert_bias_glu, svc_.qscratch) &&
        ly.w_up_shared.data == nullptr;  // must not have shared expert for full residual fusion

    // fp32_post_attn_fused_ already wrote r = h and no = norm_w(fp32 residual) for this layer.
    const bool prenormed = gemm_.moe_take_prenorm_(norm_w, ctx);
    if (!ctx.will_skip_residual_copy && !prenormed && !svc_.hc_ledger.holds_input()) {
        // Kernel copy, not cudaMemcpyAsync: the D2D DMA submission blocked
        // the host ~165 us per call — at one residual copy per MoE layer per
        // decode step that alone was ~8 ms/step at n=16 (nsys 2026-07-12).
        device_copy_async(ctx.r.data, ctx.h.data, ctx.h.nbytes(), stream);
    }
    // Fused RMSNorm+Q8_1 is skipped for NVFP4-covered layers (NVFP4 takes
    // FP16 directly) and for Gemma-4 FP32 accum (compute norm from the FP32
    // residual, quantize to Q8_1 separately): the fused kernel's FP16 h read
    // loses precision that compounds catastrophically through 128-expert top-8 MoE routing.
    ctx.gemma4_fp32_norm = (prof.fp32_residual_norms && svc_.fp32_accum_buf.get() != nullptr);
    // When the FP32 residual accumulator is active AND post_ffn_norm exists,
    // defer the residual add to rmsnorm_fp32_accum_to_fp16_kernel (keeps
    // fp32_hidden_ in sync + applies overflow scaling). Without this,
    // moe_weighted_sum_residual adds in FP16 and the FP32 shadow goes stale, compounding drift across layers.
    ctx.moe_use_fp32_residual = (prof.fp32_residual_norms && svc_.fp32_accum_buf.get() != nullptr &&
                                 ly.post_ffn_norm.data != nullptr);
    ctx.moe_fused_norm_q8 = (ctx.n == 1 && svc_.qscratch.q8_1_buf.data() != nullptr &&
                             svc_.qscratch.d8_buf.data() != nullptr && ctx.h.qtype == QType::F16 &&
                             !ctx.nvfp4_covers_layer && !ctx.gemma4_fp32_norm);
    if (norm_w.data == nullptr) {
        // Qwen4Exp gated residual: the block input is already the mixed, hc_norm'ed stream; the
        // pre-norm is the identity (the Q8_1 decode producer is not filled on this path).
        svc_.identity_prenorm(ctx.h, ctx.no, stream);
    } else if (ctx.moe_fused_norm_q8) {
        // Fused: RMSNorm + Q8_1 (also writes FP16 norm_out for gate logits)
        rmsnorm_quantize_q8_1(static_cast<const half*>(ctx.h.data), static_cast<const half*>(norm_w.data),
                              svc_.qscratch.q8_1_buf.data(), svc_.qscratch.d8_buf.data(),
                              static_cast<half*>(ctx.no.data), ctx.d, ctx.eps, stream, svc_.norm_w_off);
    } else if (ctx.gemma4_fp32_norm) {
        // Gemma-4 FP32 accum: read FP32 residual directly to avoid FP16 round-trip.
        gemm_.moe_fp32_prenorm_(norm_w, ctx, prenormed, stream);
    } else {
        gemm_.rmsnorm_for_smallm_(ctx.h, norm_w, ctx.no, moe_norm_consumer(ly), ctx.n, ctx.eps, ctx.mode,
                                  stream, svc_.norm_w_off);
    }
}

// Gemma-4 router input, FP16: rmsnorm(h, ffn_gate_inp_scale) * 1/sqrt(d), from the FP32 residual
// when there is one. fp32_post_attn_fused_ may have written it already (ctx.router_prenormed).
Tensor MoeRunner::moe_router_in_fp16_(const TransformerLayer& ly, const MoeFfnContext& ctx,
                                      cudaStream_t stream) {
    int64_t ri_shape[2] = {static_cast<int64_t>(ctx.n), static_cast<int64_t>(ctx.d)};
    Tensor router_in(svc_.moe.scatter_out.data, svc_.compute_dtype, 2, ri_shape, true);
    if (ctx.router_prenormed)
        return router_in;
    if (svc_.fp32_accum_buf.get() != nullptr) {
        Tensor fp32_h = svc_.view_tokens(svc_.fp32_hidden, ctx.n);
        rmsnorm_fp32_to_fp16(fp32_h, ly.ffn_gate_inp_scale, router_in, ctx.eps, stream, 0.0f);
    } else {
        rmsnorm(ctx.h, ly.ffn_gate_inp_scale, router_in, ctx.eps, stream, 0.0f);
    }
    int64_t total_elems = static_cast<int64_t>(ctx.n) * ctx.d;
    int threads_s = 256;
    int blocks_s = static_cast<int>(((total_elems / 2) + threads_s - 1) / threads_s);
    float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(ctx.d));
    scale_fp16_kernel<<<blocks_s, threads_s, 0, stream>>>(static_cast<half*>(router_in.data),
                                                          __float2half(inv_sqrt_d), total_elems);
    IMP_CUDA_CHECK_LAUNCH();
    return router_in;
}

void MoeRunner::moe_ffn_phase3_route_(int layer, cudaStream_t stream, MoeFfnContext& ctx) {
    const auto& cfg = svc_.model->config();
    const auto& prof = svc_.model->profile();
    const auto& ly = svc_.model->layer(layer);

    // 3. Gate logits + top-k routing
    Tensor router_in = ctx.no;
    // Gemma-4 custom router: logits = gate_inp @ (rmsnorm_noweight(h) *
    // (1/sqrt(d)) * gate_inp_scale), matching llama.cpp's gemma4-iswa.cpp.
    // The standard router_in = rmsnorm(h, ffn_pre_norm_2) uses the wrong norm
    // weight and produces ~2x too-small logits, causing wrong expert selection.
    if (prof.scaled_router_norm && ly.ffn_gate_inp_scale.data != nullptr) {
        // Keeps router_in in FP32 to prevent precision loss that causes routing
        // instability at later layers: the FP16 intermediate loses enough
        // precision to change expert selection in the 128-expert top-8 MoE.
        if (svc_.fp32_accum_buf.get() != nullptr && ctx.n == 1) {
            // FP32 router path: rmsnorm(fp32_h, gate_inp_scale) * 1/sqrt(d) → FP32
            // Stays in FP32 all the way through gate GEMV (no FP16 truncation).
            float* fp32_router = static_cast<float*>(svc_.moe.scatter_out.data);
            Tensor fp32_h = svc_.view_tokens(svc_.fp32_hidden, ctx.n);
            float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(ctx.d));
            rmsnorm_fp32_to_fp32(fp32_h, ly.ffn_gate_inp_scale, fp32_router, ctx.n, ctx.d, ctx.eps, stream,
                                 0.0f, inv_sqrt_d);
            // Gate GEMV directly from FP32 router → FP32 logits (no FP16 truncation).
            // Writes to moe_.gate_logits — same buffer the topk gating reads from.
            {
                Tensor gate_logits_f32 = slice_rows(svc_.moe.gate_logits, ctx.n);
                gemv_gate_fp32_fp32input(static_cast<const half*>(ly.moe_gate.data), fp32_router,
                                         static_cast<float*>(gate_logits_f32.data), ctx.ne, ctx.d, stream);
            }
            ctx.fp32_gate_logits_ready = true;
        } else {
            // FP16 fallback (prefill or non-FP32-accum)
            router_in = moe_router_in_fp16_(ly, ctx, stream);
        }
    }

    const void* router_bias_ptr = ly.moe_router_bias.data;
    // Gemma-4: moe_router_bias may hold ffn_down_exps.scale (per-expert output
    // multiplier) due to GGUF name collision — NOT a router bias. Don't use it.
    if (prof.router_bias_is_expert_scale && router_bias_ptr != nullptr) {
        if (layer == 0)
            IMP_LOG_INFO("Gemma 4: ignoring moe_router_bias (likely ffn_down_exps.scale, not router bias)");
        router_bias_ptr = nullptr;
    }
    bool use_sigmoid = cfg.moe_sigmoid_gating;
    bool norm_weights = cfg.expert_weights_norm;

    ctx.up_qtype = ly.expert_up_packed.qtype;
    ctx.will_decode_fast = can_decode_fast(
        ctx.n, ly, svc_.moe.dequant_buf.get(), svc_.compute_dtype,
        host_expert_pool_ready(ly.expert_up_packed, layer, svc_.expert_cache, svc_.moe, cfg.n_experts_active),
        nvfp4_host_decode_ready(ly, layer, svc_.expert_cache, svc_.moe, cfg.n_experts_active),
        prof.moe_expert_bias_glu, svc_.qscratch);
    // Resident NVFP4 experts: the shared expert reads only ctx.no, so it runs on the side stream beside
    // routing and the routed GEMVs; phase 8 joins and adds in the serial order (bit-identical output).
    if (ctx.will_decode_fast && ly.nvfp4_moe_up_ptr != nullptr && ly.nvfp4_moe_down_ptr != nullptr)
        (void)fork_shared_expert_(layer, stream, ctx.d, ctx.no);

    // Non-gated expert FFN detection: no gate weights (Nemotron uses SiLU(up(x)) instead of SwiGLU)
    // Note: can't use expert_w_gate.empty() because loader pre-allocates the vector for all layers.
    // Instead check if gate data is actually present (packed or first unpacked entry).
    ctx.non_gated_experts = (ly.expert_gate_packed.data == nullptr &&
                             (ly.expert_w_gate.empty() || ly.expert_w_gate[0].data == nullptr));

    const bool slot_rows = device_slot_rows_ok(ly, ctx.n, ctx.top_k, svc_.compute_dtype,
                                               prof.moe_expert_bias_glu);
    ctx.slot_path = ctx.will_decode_fast || slot_rows;
    const bool rows_unsorted = slot_rows || host_decode_rows_ok_(layer, ctx.n, ctx.top_k);
    // Decode rows bound for the grouped NVFP4 path: the routing permute launch also writes its gate/up input.
    const MoeRouteQuantOut gate_up_q =
        gate_up_route_quant(svc_, layer, ctx,
                            !rows_unsorted && (svc_.dev_expert_cache.stages_in_place(layer) ||
                                               moe_grouped_will_use_device_args_(layer, ctx)));
    ctx.gate_up_quantized = compute_moe_routing(layer, stream, ctx.n, ctx.d, ctx.ne, ctx.top_k, router_in,
                                                ctx.fp32_gate_logits_ready, ctx.will_decode_fast,
                                                router_bias_ptr, use_sigmoid, norm_weights, ctx.routing,
                                                {.gate_up_q = gate_up_q.x != nullptr ? &gate_up_q : nullptr,
                                                 .unsorted = rows_unsorted,
                                                 .few_rows = route_few_rows(ctx.mode, ctx.n, ctx.d)});
    (void)fork_staged_shared_expert_(layer, stream, ctx.n, ctx.d, ctx.no);

    // Per-expert tensor views for grouped GEMM, two paths: pre-dequanted
    // (expert_w_gate[e] etc. FP16 on GPU, legacy/unquantized packed) or
    // on-the-fly dequant (expert_*_packed raw Q6_K/Q8_0/Q4_0, dequant per GEMM).
    // Packed F16 experts need no dequant: the per-expert views into the pack are the FP16 weights.
    ctx.use_packed_dequant = (ly.expert_up_packed.data != nullptr && svc_.moe.dequant_buf.get() != nullptr &&
                              ly.expert_up_packed.qtype != QType::F16);

    // Validate expert_d_ff matches packed tensor shapes (critical for buffer offsets)
    if (ctx.use_packed_dequant) {
        int64_t ref_eff = ctx.non_gated_experts ? ly.expert_up_packed.shape[1]
                                                : ly.expert_gate_packed.shape[1];
        int64_t down_eff = ly.expert_down_packed.shape[2];
        if (ref_eff != ctx.eff || down_eff != ctx.eff) {
            IMP_LOG_ERROR(
                "CRITICAL: expert_d_ff mismatch! config=%d, packed.shape=%ld, "
                "down_packed.shape[2]=%ld. Using packed tensor shapes instead.",
                ctx.eff, (long)ref_eff, (long)down_eff);
            ctx.eff = static_cast<int>(ref_eff);
        }
    }
}

// Cheap precondition mirror for the grouped NVFP4 device-args fast
// path inside try_run_moe_grouped_nvfp4_prefill_. Keep the two
// predicates in sync: if the real gate flips false at runtime while this
// returns true, the legacy fallback gathers lazily, so output stays
// correct. Path-selection order + gates are also mirrored as
// select_moe_prefill_path (moe_prefill_decision.h), pinned by test_routing_decision.cpp.
bool MoeRunner::moe_prefill_uncapturable() const {
    if (!svc_.has_moe)
        return false;
    // Mirrors try_run_moe_grouped_nvfp4_prefill_'s entry gate: without the
    // grouped NVFP4 path + packed/scale workspace, every MoE prefill
    // lands in run_moe_legacy_fallback_, whose host-args guard throws under
    // capture (moe_host_args_capture_guard).
    if (!gemm_grouped_nvfp4_moe_supports(svc_.model->config().n_experts, svc_.model->config().d_model,
                                         svc_.max_expert_eff))
        return true;
    if (!svc_.moe.grouped_packed.get() || !svc_.moe.grouped_sf.get())
        return true;
    // Host-resident NVFP4 experts stage per chunk from host memory: a captured M=512 prefill
    // faulted on replay (IMA / SIGSEGV, Qwen3-Coder-Next, Qwen3.6-35B force_host_experts, #2574).
    if (pre_dequant_internal::has_host_resident_experts(*svc_.model))
        return true;
    // F16 experts never reach the grouped NVFP4 path; a capture attempt throws and costs a forward.
    if (pre_dequant_internal::has_f16_experts(*svc_.model))
        return true;
    return false;
}

bool MoeRunner::moe_batch_decode_uncapturable() const {
    return svc_.has_moe && pre_dequant_internal::has_f16_experts(*svc_.model);
}

// [calibration] keeps the gather: the per-expert statistics read moe_.gathered. A host-expert layer read in
// place runs the grouped device-args path on its staged copy, whose gate/up quantize gathers ctx.no itself
// (quantize_fp16_to_nvfp4_sfatom_moe_gather); the cuBLAS fallbacks gather lazily (moe_gather_if_skipped).
bool MoeRunner::moe_skip_gather_(int layer, const MoeFfnContext& ctx) const {
    const bool staged = svc_.dev_expert_cache.stages_in_place(layer) &&
                        !svc_.model->profile().moe_expert_bias_glu;
    return !svc_.calib && (staged || moe_grouped_will_use_device_args_(layer, ctx));
}

bool MoeRunner::moe_grouped_will_use_device_args_(int layer, const MoeFfnContext& ctx) const {
    // gpt-oss: only the unstaged device-args path carries its bias + GLU seam (mirror of the
    // use_device_args gate in moe_runner_grouped.cpp).
    if (svc_.model->profile().moe_expert_bias_glu && ctx.staged_blocks)
        return false;
    if (!gemm_grouped_nvfp4_moe_supports(ctx.ne, ctx.d, ctx.eff))
        return false;
    if (!svc_.moe.grouped_packed.get() || !svc_.moe.grouped_sf.get())
        return false;
    if (!svc_.moe.d_M_per.data() || svc_.moe.d_M_per_count < ctx.ne)
        return false;
    if (!svc_.moe.d_sfa_offsets.data() || !svc_.moe.d_B_ptrs_cache.data() ||
        !svc_.moe.d_SFB_ptrs_cache.data() || !svc_.moe.d_alpha_full.data())
        return false;
    if (!svc_.moe.grouped_sfa_ptrs.data() || svc_.moe.grouped_sfa_ptrs_count < ctx.ne)
        return false;
    // All expert tensors must be NVFP4_SFATOM — covers_ids() in the inner
    // function. Mirrored here to avoid the upstream skip-gather firing when
    // the inner path would refuse to take this layer.
    const auto& ly = svc_.model->layer(layer);
    auto covers_ids = [&](const std::vector<TensorID>& ids) {
        if (static_cast<int>(ids.size()) < ctx.ne)
            return false;
        for (int e = 0; e < ctx.ne; ++e) {
            if (ids[e] == kInvalidTensorID)
                return false;
            if (svc_.registry.handle(ids[e]).primary_tier != StorageTier::NVFP4_SFATOM)
                return false;
        }
        return true;
    };
    if (!covers_ids(ly.expert_up_ids))
        return false;
    if (!covers_ids(ly.expert_down_ids))
        return false;
    if (!ctx.non_gated_experts && !covers_ids(ly.expert_gate_ids))
        return false;
    return true;
}

void MoeRunner::run_moe_ffn(int layer, cudaStream_t stream) {
    MoeFfnContext ctx;
    ctx.mode = gemm_.gemm_ctx_(stream).mode;

    moe_ffn_phase2_state_and_norm_(layer, stream, ctx);

    const auto& cfg = svc_.model->config();
    const auto& prof = svc_.model->profile();
    const auto& ly = svc_.model->layer(layer);

    // Local references into ctx so the remaining body reads unchanged.
    int& n = ctx.n;
    int& d = ctx.d;
    int& ne = ctx.ne;
    int& top_k = ctx.top_k;
    int& eff = ctx.eff;
    float& eps = ctx.eps;
    size_t& es = ctx.es;
    int& expanded = ctx.expanded;
    Tensor& h = ctx.h;
    Tensor& r = ctx.r;
    Tensor& no = ctx.no;
    bool& residual_fused = ctx.residual_fused;
    bool& nvfp4_covers_layer = ctx.nvfp4_covers_layer;
    bool& will_skip_residual_copy = ctx.will_skip_residual_copy;
    bool& moe_fused_norm_q8 = ctx.moe_fused_norm_q8;
    bool& moe_use_fp32_residual = ctx.moe_use_fp32_residual;

    moe_ffn_phase3_route_(layer, stream, ctx);
    QType& up_qtype = ctx.up_qtype;
    bool& will_decode_fast = ctx.will_decode_fast;
    MoeRoutingResult& routing = ctx.routing;
    bool& non_gated_experts = ctx.non_gated_experts;
    bool& use_packed_dequant = ctx.use_packed_dequant;

    // Decode fast path (n=1, device-resident packed experts): skips
    // gather/scatter + D2H sync. NVFP4 and dp4a/FP16 sub-paths handled
    // internally. Always exits via moe_after_experts.
    if (ctx.slot_path) {
        run_moe_decode_fast({.layer = layer,
                             .stream = stream,
                             .n = n,
                             .d = d,
                             .eff = eff,
                             .top_k = top_k,
                             .routing = &routing,
                             .no = &no,
                             .h = &h,
                             .r = &r,
                             .moe_use_fp32_residual = moe_use_fp32_residual,
                             .moe_fused_norm_q8 = moe_fused_norm_q8,
                             .will_skip_residual_copy = will_skip_residual_copy,
                             .residual_fused = &residual_fused});
        goto moe_after_experts;
    }
    // Host-resident NVFP4 experts, 2..8 rows (a speculative verify, n = k + 1): row by row through
    // the n == 1 host-expert path. The general path below stages whole layers over PCIe.
    if (host_decode_rows_ok_(layer, n, top_k)) {
        run_moe_decode_rows_host_(layer, stream, ctx);
        goto moe_after_experts;
    }

    // =========================================================================
    // GENERAL PATH: prefill or host-offloaded or non-Q6K/Q8_0 experts
    // =========================================================================

    // Fused Q6_K prefill path: reads Q6_K weights directly, no intermediate
    // FP16/FP8 dequant buffer. TC (WMMA 16x16x16) and scalar variants; scalar
    // reachable only with gemm.moe_imma_prefill=false.
    {
        // gemm.moe_imma_prefill (default true) skips the three per-expert arms
        // below; they stay as the --set gemm.moe_imma_prefill=false fallback for
        // an expert shape the IMMA kernel declines (see core/config/gemm.h). Each
        // arm records itself so the resolved-dispatch line names it (A1-7).
        const bool moe_imma_pref = svc_.dispatch_policy().gemm.moe_imma_prefill;
        if (!moe_imma_pref && try_run_moe_q6k_prefill(layer, stream, n, d, eff, ne, expanded,
                                                      non_gated_experts, up_qtype, routing, no)) {
            dispatch_record::set_moe_prefill_outer(MoePrefillOuter::FUSED_Q6K);
            // Falls through to scatter (step 7)
            // Q4_K/Q5_K fused dp4a prefill: wins when expert_d_ff is small enough that
            // the 3.5x bandwidth saving from reading Q4_K directly outweighs cuBLAS's
            // tiled GEMM efficiency. Threshold: eff <= 640.
        } else if (eff <= 640 && !moe_imma_pref &&
                   try_run_moe_q4k_prefill(layer, stream, n, d, eff, ne, expanded, non_gated_experts,
                                           up_qtype, routing, no)) {
            dispatch_record::set_moe_prefill_outer(MoePrefillOuter::FUSED_Q4K_DP4A);
            // Falls through to scatter (step 7)
        } else {
            // FP16 batch or FP8 batch prefill path: FP16 batch + device-grouped GEMM
            // is preferred (no D2H sync, simpler pipeline); FP8 batch is only the
            // fallback when FP16 batch isn't available.

            // Gather (reorder tokens by expert assignment) is skipped when the grouped
            // NVFP4 device-args fast path will fire: that path reads ctx.no via
            // routing.sorted_token_ids in a fused gather+quantize kernel and never
            // touches moe_.gathered. Lazy gather in the legacy fallback catches the
            // rare case where the inner gate flips false at runtime.
            if (moe_skip_gather_(layer, ctx)) {
                ctx.moe_gather_done = false;
            } else {
                int64_t gath_shape[2] = {static_cast<int64_t>(expanded), static_cast<int64_t>(d)};
                Tensor gathered(svc_.moe.gathered.data, svc_.compute_dtype, 2, gath_shape, true);
                moe_gather(no, routing, gathered, stream);
            }

            {
                // FP16 batch check: can we dequant all experts to FP16 and use device-grouped GEMM?
                size_t fp16_per_expert = static_cast<size_t>(std::max(ly.expert_up_packed.shape[1] *
                                                                          ly.expert_up_packed.shape[2],
                                                                      ly.expert_down_packed.shape[1] *
                                                                          ly.expert_down_packed.shape[2])) *
                                         sizeof(half);
                bool can_fp16_batch_nosync = svc_.moe.fp16_batch_buffer_ok(static_cast<size_t>(ne) *
                                                                           fp16_per_expert) &&
                                             svc_.moe.d_weight_ptrs.data() &&
                                             svc_.moe.d_weight_ptrs_count >= ne && ly.expert_up_packed.data &&
                                             ly.expert_up_packed.on_device && ly.expert_down_packed.data &&
                                             ly.expert_down_packed.on_device &&
                                             dequant_gpu_supported(up_qtype) &&
                                             dequant_gpu_supported(ly.expert_down_packed.qtype);
                if (can_fp16_batch_nosync && !non_gated_experts)
                    can_fp16_batch_nosync = (ly.expert_gate_packed.data && ly.expert_gate_packed.on_device &&
                                             dequant_gpu_supported(ly.expert_gate_packed.qtype));

                // FP8 batch check: fallback when FP16 batch isn't available
                size_t up_fp8_sz = static_cast<size_t>(ne) * ly.expert_up_packed.shape[1] *
                                   ly.expert_up_packed.shape[2];
                size_t down_fp8_sz = static_cast<size_t>(ne) * ly.expert_down_packed.shape[1] *
                                     ly.expert_down_packed.shape[2];
                size_t max_act_cols = std::max(static_cast<size_t>(ly.expert_up_packed.shape[2]),
                                               static_cast<size_t>(ly.expert_down_packed.shape[2]));
                size_t fp8_buf_needed = std::max(up_fp8_sz, down_fp8_sz) +
                                        (static_cast<size_t>(expanded) * max_act_cols);
                bool can_fp8_batch = (!can_fp16_batch_nosync && svc_.moe.batch_dequant_buf.get() != nullptr &&
                                      svc_.moe.batch_dequant_buf_size >= fp8_buf_needed &&
                                      ly.expert_up_packed.data && ly.expert_up_packed.on_device &&
                                      ly.expert_down_packed.data && ly.expert_down_packed.on_device &&
                                      up_qtype == QType::Q6_K && ly.expert_down_packed.qtype == QType::Q6_K &&
                                      svc_.compute_dtype == QType::F16 && ly.fp16_packed_up_cache == nullptr);
                if (can_fp8_batch && !non_gated_experts)
                    can_fp8_batch = (ly.expert_gate_packed.data && ly.expert_gate_packed.on_device &&
                                     ly.expert_gate_packed.qtype == QType::Q6_K);

                if (debug_forward_enabled() && layer == 0) {
                    int64_t gs[2] = {static_cast<int64_t>(expanded), static_cast<int64_t>(d)};
                    Tensor gv(svc_.moe.gathered.data, svc_.compute_dtype, 2, gs, true);
                    debug_tensor_stats("L0_moe_gathered", gv, stream);
                    debug_tensor_stats("L0_moe_norm_out_no", no, stream);
                }
                if (can_fp16_batch_nosync) {
                    dispatch_record::set_moe_prefill_outer(MoePrefillOuter::FP16_BATCH);
                    // Always true: failures throw (moe_host_args_ok_or_throw).
                    (void)try_run_moe_fp16_batch_prefill(layer, stream, n, d, eff, ne, expanded,
                                                         non_gated_experts, up_qtype, routing);
                    ctx.experts_sorted_fp16 = true;
                } else if (can_fp8_batch) {
                    dispatch_record::set_moe_prefill_outer(MoePrefillOuter::FP8_BATCH);
                    // Always true: failures throw (moe_host_args_ok_or_throw).
                    (void)try_run_moe_fp8_batch_prefill(layer, stream, n, d, eff, ne, expanded,
                                                        non_gated_experts, up_qtype, routing);

                    // Falls through to scatter (step 7)

                } else if (try_run_moe_grouped_nvfp4_prefill_(layer, stream, ctx)) {
                    dispatch_record::set_moe_prefill_outer(MoePrefillOuter::GROUPED_NVFP4);
                    ctx.experts_sorted_fp16 = true;
                    // Falls through to scatter (step 7)

                } else if (try_run_moe_nvfp4_dequant_batch_prefill_(layer, stream, ctx)) {
                    dispatch_record::set_moe_prefill_outer(MoePrefillOuter::NVFP4_DEQUANT);
                    ctx.experts_sorted_fp16 = true;
                    // Falls through to scatter (step 7)

                } else {
                    dispatch_record::set_moe_prefill_outer(MoePrefillOuter::LEGACY);
                    run_moe_legacy_fallback_(layer, stream, ctx);
                }
            }  // else of can_fp16/fp8_batch/legacy
        }  // FP8/FP16 prefill scope
    }  // else branch of can_fused_q6k + fused Q6_K scope

    calibrate_moe_experts_(layer, stream, ctx);
    moe_ffn_phase7_scatter_(layer, stream, ctx);

moe_after_experts:
    moe_ffn_phase8_post_(layer, stream, ctx);
}

// Reads the expert-sorted buffers after the expert GEMMs and before the shared MLP reuses
// moe_.expert_gate as scratch. The down input is recomputed into moe_.expert_swiglu (dead after
// the down GEMM) because the fused SfAtom act+quantize never materializes it.
void MoeRunner::calibrate_moe_experts_(int layer, cudaStream_t stream, const MoeFfnContext& ctx) {
    if (!svc_.calib)
        return;
    if (!ctx.experts_sorted_fp16 || svc_.compute_dtype != QType::F16 || ctx.expanded <= 0) {
        IMP_FALLBACK_WARN(s_fb_calib_moe,
                          "calibration: MoE prefill path leaves no expert-sorted FP16 buffers (layer %d): "
                          "experts get no statistic, AWQ leaves the expert sites unscaled",
                          layer);
        return;
    }
    const int32_t* d_offsets = static_cast<const int32_t*>(ctx.routing.expert_offsets.data);
    int64_t in_shape[2] = {static_cast<int64_t>(ctx.expanded), static_cast<int64_t>(ctx.d)};
    svc_.calib->accumulate(layer, TensorKind::EXPERT_UP,
                           Tensor(svc_.moe.gathered.data, QType::F16, 2, in_shape, true), stream);
    // gpt-oss adds its gate/up bias inside the fused kernel on one path and in place on the
    // others; non-gated relu^2 runs in place on some paths and fused on others. Neither buffer
    // then holds one well-defined down input, so no down statistic.
    if (svc_.model->profile().moe_expert_bias_glu || ctx.non_gated_experts)
        return;
    apply_expert_activation(svc_.moe.expert_gate.data, svc_.moe.expert_up.data, svc_.moe.expert_swiglu.data,
                            /*non_gated=*/false, ctx.expanded, ctx.eff, svc_.compute_dtype,
                            svc_.model->config().ffn_activation, stream);
    int64_t act_shape[2] = {static_cast<int64_t>(ctx.expanded), static_cast<int64_t>(ctx.eff)};
    svc_.calib->accumulate_experts(layer, TensorKind::EXPERT_DOWN,
                                   Tensor(svc_.moe.expert_swiglu.data, QType::F16, 2, act_shape, true),
                                   d_offsets, ctx.ne, stream);
}

// Phase 7: scatter expert outputs back to token positions. Fused path:
// token-centric scatter + FP16 convert (+ residual if no shared expert).
// Fallback: atomicAdd scatter into FP32 buffer + FP32->FP16 convert.
void MoeRunner::moe_ffn_phase7_scatter_(int layer, cudaStream_t stream, MoeFfnContext& ctx) {
    const auto& ly = svc_.model->layer(layer);
    // Decode rows, shared expert on the side stream: scatter + both phase-8 adds (+ hc_write) in one launch.
    auto& o = shexp_overlap_;
    if (o.pending && run_moe_post_fused(svc_, ctx, layer, o.down(), o.join, stream)) {
        o.pending = false;
        return;
    }

    bool has_shared_expert = (ly.w_up_shared.data != nullptr);
    if (ctx.routing.token_to_expanded && svc_.compute_dtype == QType::F16) {
        // Fused token-centric scatter: no atomics, no FP32 intermediate buffer.
        // If no shared expert, also fuse residual add.
        // Gemma-4 FP32 path: defer residual to post_ffn_norm (FP32 accumulator).
        const void* res_ptr = (!has_shared_expert && !ctx.residual_fused && !ctx.moe_use_fp32_residual)
                                  ? ctx.r.data
                                  : nullptr;
        {
            moe_scatter_fused_residual(svc_.moe.expert_down.data, ctx.routing.token_to_expanded,
                                       static_cast<const float*>(ctx.routing.expert_weights.data), res_ptr,
                                       ctx.h.data, ctx.n, ctx.d, ctx.top_k, stream, ctx.scatter_down_bias,
                                       static_cast<const int32_t*>(ctx.routing.expert_indices.data));
        }
        if (!has_shared_expert && !ctx.moe_use_fp32_residual)
            ctx.residual_fused = true;
    } else {
        // Fallback: atomicAdd scatter into FP32 buffer, then convert
        int64_t expert_out_shape[2] = {static_cast<int64_t>(ctx.expanded), static_cast<int64_t>(ctx.d)};
        Tensor expert_down_view(svc_.moe.expert_down.data, svc_.compute_dtype, 2, expert_out_shape, true);
        Tensor scatter_out = slice_rows(svc_.moe.scatter_out, ctx.n);
        IMP_CUDA_CHECK_LOG(
            cudaMemsetAsync(scatter_out.data, 0, static_cast<size_t>(ctx.n) * ctx.d * sizeof(float), stream));
        moe_scatter(expert_down_view, ctx.routing, scatter_out, stream);

        int64_t numel = static_cast<int64_t>(ctx.n) * ctx.d;
        int threads = 256;
        int blocks = static_cast<int>((numel + threads - 1) / threads);
        if (svc_.compute_dtype == QType::F16) {
            fp32_to_fp16_kernel<<<blocks, threads, 0, stream>>>(static_cast<const float*>(
                                                                    svc_.moe.scatter_out.data),
                                                                static_cast<half*>(ctx.h.data), numel);
            IMP_CUDA_CHECK_LAUNCH();
        } else {
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ctx.h.data, svc_.moe.scatter_out.data,
                                               static_cast<size_t>(numel) * sizeof(float),
                                               cudaMemcpyDeviceToDevice, stream));
        }
    }
}

// Phase 8: post-experts work after moe_after_experts: Gemma-4 sanitize /
// post_ffw_norm_2 / shared expert FFN / post_ffn_norm (FP32-accum or
// plain) / residual add / debug stats / free routing buffers if owned.
void MoeRunner::moe_ffn_phase8_post_(int layer, cudaStream_t stream, MoeFfnContext& ctx) {
    if (ctx.post_fused) {  // moe_post_fused added the shared expert and the residual
        // B-182 H-3: the fused post path never sums a deferred tail; one pending here would leak a layer.
        IMP_CHECK(!tail_rows_.pending, "MoE layer %d: host decode tail pending on the fused post path",
                  layer);
        return;
    }
    if (tail_rows_.pending) {
        // The host decode rows left their weighted sum here: one launch with both adds and hc_write, else
        // the sum first and the old sequence (join add, residual add) after it.
        tail_rows_.pending = false;
        auto& o = shexp_overlap_;
        if (o.pending && run_moe_post_fused(svc_, ctx, layer, o.down(), o.join, stream, tail_rows_.down,
                                            tail_rows_.weights)) {
            o.pending = false;
            return;
        }
        moe_weighted_sum_residual(tail_rows_.down, tail_rows_.weights, nullptr, ctx.h.data, ctx.d, ctx.top_k,
                                  stream, ctx.n);
    }
    const auto& ly = svc_.model->layer(layer);
    // Gemma-4 decode: the shared MLP input norm + its quantize, then one tail launch for both branch
    // post-norms, the add, post_ffn_norm, layer_out_scale and the next attn_norm
    // (gemm/gemm_router_fp32_residual.cpp).
    if (!ctx.residual_fused && !shexp_overlap_.pending && gemm_.fp32_tail_ok_(layer, ctx.n, ctx.mode)) {
        gemm_.rmsnorm_for_smallm_(ctx.r, ly.ffn_norm, ctx.no, ly.w_up_shared_id, ctx.n, ctx.eps, ctx.mode,
                                  stream, svc_.norm_w_off);
        const Tensor sd = shared_expert_core_(layer, stream, ctx.n, ctx.d, ctx.eps, ctx.no,
                                              svc_.moe.expert_gate.data, svc_.moe.expert_up.data,
                                              svc_.moe.expert_swiglu.data, svc_.moe.expert_down.data,
                                              /*raw=*/true);
        gemm_.fp32_tail_fused_(layer, ctx.h, sd, ctx.n, ctx.mode, stream);
    } else {
        moe_ffn_phase8_unfused_(layer, stream, ctx);
    }
    // 10. Routing buffers of the allocating moe_topk_gating: released with ctx.routing when
    //     run_moe_ffn returns (this is its last phase); pool buffers belong to moe_.routing_buffers.
}

void MoeRunner::moe_ffn_phase8_unfused_(int layer, cudaStream_t stream, MoeFfnContext& ctx) {
    const auto& cfg = svc_.model->config();
    const auto& prof = svc_.model->profile();
    const auto& ly = svc_.model->layer(layer);

    // Gemma 4: sanitizes inf/NaN in MoE scatter output before post-norm.
    if (prof.sanitize_ffn_fp16) {
        sanitize_fp16(static_cast<__half*>(ctx.h.data), static_cast<int64_t>(ctx.n) * ctx.d, stream);
    }

    if (debug_forward_enabled() && layer == 0) {
        debug_tensor_rows("L0_moe_scatter_out", svc_.view_tokens(ctx.h, ctx.n), stream);
    }
    // Gemma 4: apply post_ffw_norm_2 on the MoE branch output (h) BEFORE shared adds.
    if (prof.sandwich_norms && ly.ffn_post_norm_2.data != nullptr) {
        rmsnorm(ctx.h, ly.ffn_post_norm_2, ctx.h, ctx.eps, stream, svc_.norm_w_off);
    }
    if (debug_forward_enabled() && layer == 0) {
        debug_tensor_rows("L0_moe_post_norm2", svc_.view_tokens(ctx.h, ctx.n), stream);
    }

    // Gemma 4: re-derive `no` for the shared MLP from the saved residual
    // (which still holds the original hidden state) using ffn_norm — the MoE
    // branch consumed `no` produced from pre_ffw_norm_2 above.
    if (prof.sandwich_norms && ly.ffn_pre_norm_2.data != nullptr && ly.w_up_shared.data != nullptr &&
        ly.ffn_norm.data != nullptr) {
        rmsnorm(ctx.r, ly.ffn_norm, ctx.no, ctx.eps, stream, svc_.norm_w_off);
    }

    run_shared_expert_ffn(layer, stream, ctx.n, ctx.d, ctx.eps, ctx.no, ctx.h);
    if (debug_forward_enabled() && layer == 0) {
        debug_tensor_rows("L0_combined", svc_.view_tokens(ctx.h, ctx.n), stream);
    }
    if (layer == 0) {
        char buf[64];
        snprintf(buf, sizeof(buf), "L%d_combined_pre_post_ffn_norm", layer);
        debug_tensor_stats_all(buf, ctx.h, stream);
    }

    // Gemma 4: apply post_ffn_norm BEFORE residual add. If the FP32 accumulator
    // is active, fuse post_ffn_norm+residual into rmsnorm_fp32_accum_to_fp16_kernel
    // so the residual stays FP32; a plain FP16 elementwise_add here plus the
    // forced downstream sync would clobber the FP32 accum, drifting ~1-2%/layer.
    const bool moe_fp32_accum = (prof.fp32_residual_norms && ly.post_ffn_norm.data != nullptr &&
                                 svc_.fp32_accum_buf.get() != nullptr && !ctx.residual_fused);
    if (moe_fp32_accum) {
        // fp32_hidden_ holds the pre-MoE residual (written by run_attention's
        // FP32 accum path). Kernel: fp32_h += rmsnorm(h) * post_ffn_norm; h = half(fp32_h).
        Tensor fp32_h = svc_.view_tokens(svc_.fp32_hidden, ctx.n);
        rmsnorm_fp32_accum_to_fp16_kernel<<<ctx.n, 256, 0, stream>>>(
            static_cast<const half*>(ctx.h.data), static_cast<const half*>(ly.post_ffn_norm.data),
            static_cast<float*>(fp32_h.data), static_cast<half*>(ctx.h.data), cfg.d_model, ctx.eps,
            svc_.norm_w_off);
        IMP_CUDA_CHECK_LAUNCH();
        if (layer == 0) {
            char buf[64];
            snprintf(buf, sizeof(buf), "L%d_combined_post_post_ffn_norm_fp32accum", layer);
            debug_tensor_stats_all(buf, ctx.h, stream);
        }
    } else {
        if (prof.sandwich_norms && ly.post_ffn_norm.data != nullptr) {
            rmsnorm(ctx.h, ly.post_ffn_norm, ctx.h, ctx.eps, stream, svc_.norm_w_off);
        }
        if (layer == 0) {
            char buf[64];
            snprintf(buf, sizeof(buf), "L%d_combined_post_post_ffn_norm", layer);
            debug_tensor_stats_all(buf, ctx.h, stream);
        }

        // 9. Residual connection: hidden += residual
        //    Skipped when decode fast path already fused residual into weighted_sum.
        if (!ctx.residual_fused) {
            elementwise_add(ctx.h, ctx.r, stream);
        }
    }
    if (layer == 0) {
        char buf[64];
        snprintf(buf, sizeof(buf), "L%d_after_residual_pre_scale", layer);
        debug_tensor_stats_all(buf, ctx.h, stream);
    }
}

}  // namespace imp
