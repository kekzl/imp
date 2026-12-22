// Small-M NVFP4 dispatch family of GemmRouter: scratch allocation and growth, producer-side activation
// quantize, its rmsnorm/swiglu wrappers, and the sibling-pair dispatch (split from the dispatch TU,
// gemm_router_dispatch.cpp, to isolate small-M edits).

#include "exec/gemm/gemm_router.h"
#include "exec/layer_shape.h"
#include "exec/activation_calibrator.h"
#include "exec/quant_scratch.h"
#include "exec/weight_caches.h"
#include "exec/weight_handle.h"
#include "exec/workspace.h"
#include "model/model.h"
#include "core/dispatch_policy.h"
#include "exec/gemm_context.h"
#include "quant/nvfp4_gemm.h"
#include "exec/smallm_policy.h"
#include "quant/nvfp4_gemm_tile.h"
#include "quant/nvfp4_quant.h"
#include "compute/layernorm.h"
#include "exec/executor_debug.h"
#include "exec/executor_kernels.h"
#include "compute/activation.h"
#include "compute/nvfp4_sfatom_quant.h"
#include "quant/dequant_gpu.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "memory/engine_arena.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>

namespace imp {

namespace {

// Kernel for one sibling launch on the combined N: ws, or v2 in one stripe; kNone declines (v2 would split K
// per tensor, or no kernel takes the shapes).
SmallMKernel sibling_kernel(int impl, const SmallMV2Sibling* sib, int count, int K) {
    int n_total = 0;
    bool all_n64 = true;
    bool all_ws = true;
    for (int i = 0; i < count; ++i) {
        n_total += sib[i].N;
        all_n64 = all_n64 && (sib[i].N % 64) == 0;
        all_ws = all_ws && gemm_nvfp4_smallm_ws_supports(sib[i].N, K);
    }
    const SmallMKernel k = smallm_kernel_for(impl, n_total, K, all_n64, all_ws, /*siblings=*/true);
    if (k == SmallMKernel::kWs || (k == SmallMKernel::kV2 && gemm_nvfp4_smallm_v2_stripes(n_total, K) == 1))
        return k;
    return SmallMKernel::kNone;
}

}  // namespace

bool smallm_weight(const WeightHandle& h, NvFP4QuantResult& out, bool decode_rows) {
    if (h.source_data == nullptr)
        return false;
    if (dequant_gpu_supported(h.source_qtype)) {
        // GGUF source (#1897): decode rows read the NVFP4 decode overlay, the same
        // entry the M=1 decode GEMV reads. A GGUF weight with 2+ rows used to take
        // the prefill route and dequantize the whole Q*_K source per step. Prompt
        // rows never take this: the 4-bit overlay would replace full-precision prefill.
        if (!decode_rows)
            return false;
        const StorageTier decode = (h.decode_tier != StorageTier::Undefined) ? h.decode_tier : h.primary_tier;
        if (decode != StorageTier::NVFP4_LINEAR)
            return false;
        if (h.entries.nvfp4 == nullptr || (h.entries.nvfp4->K % 64) != 0)
            return false;
        // NOLINTNEXTLINE(cppcoreguidelines-slicing): the base is the view (weight_cache_entries.h)
        out = *h.entries.nvfp4;
        return true;
    }
    if (h.primary_tier != StorageTier::NVFP4_SFATOM || h.source_scales == nullptr ||
        ((h.shape[1] * 2) % 64) != 0)
        return false;
    out.packed_data = const_cast<void*>(h.source_data);
    out.micro_scales = h.source_scales;
    out.tensor_scale = h.source_tensor_scale;
    out.N = h.shape[0];
    out.K = h.shape[1] * 2;
    return true;
}

// An attention projection whose small-M rows keep FP16 activations and whose K the dequant kernel tiles.
static bool smallm_a16_attn(const ExecServices& svc, TensorID id, NvFP4QuantResult& nv, bool decode_rows) {
    if (id == kInvalidTensorID)
        return false;
    const WeightHandle& h = svc.registry.handle(id);
    return is_attn_projection(h.kind) &&
           !smallm_a4_for(h, svc.model->config(), svc.dispatch_policy().gemm.nvfp4_smallm_a4) &&
           smallm_weight(h, nv, decode_rows) && (nv.K % 128) == 0;
}

// Workspace of the largest q + k + v launch over the layers, 0 = none.
static size_t smallm_a16_qkv_bytes(const ExecServices& svc) {
    int64_t most = 0;
    for (int l = 0; l < svc.model->config().n_layers; ++l) {
        const TransformerLayer& ly = svc.model->layer(l);
        int64_t rows = 0;
        for (const TensorID id : {ly.wq_id, ly.wk_id, ly.wv_id}) {
            NvFP4QuantResult nv;
            rows += smallm_a16_attn(svc, id, nv, /*decode_rows=*/true) ? nv.N : 0;
        }
        most = std::max(most, rows);
    }
    return gemm_nvfp4_smallm_multi_workspace_bytes(static_cast<int>(most));
}

void GemmRouter::allocate_smallm_scratch(cudaStream_t stream) {
    // Size for decode rows: that is when the GGUF overlay arm is live.
    size_t ws_need = 0;
    size_t xq_need = 0;
    int n_weights = 0;
    for (size_t id = 0; id < svc_.registry.size(); ++id) {
        const WeightHandle& h = svc_.registry.handle(static_cast<TensorID>(id));
        NvFP4QuantResult nv;
        // The LM head has its own batched paths (lm_head_exec.cpp) and
        // would dominate the workspace (vocab x 32 floats).
        if (h.kind == TensorKind::LM_HEAD || !smallm_weight(h, nv, /*decode_rows=*/true))
            continue;
        const int N = static_cast<int>(nv.N);
        const int K = static_cast<int>(nv.K);
        // A16 (gemm.nvfp4_smallm_a4=false) runs the dequant+HMMA kernel at every shape; the ws kernel needs
        // no workspace.
        const SmallMKernel kern = smallm_a4_for(h, svc_.model->config(),
                                                svc_.dispatch_policy().gemm.nvfp4_smallm_a4)
                                      ? smallm_kernel_for(kSmallMImpl, N, K)
                                      : ((K % 128) == 0 ? SmallMKernel::kV1 : SmallMKernel::kNone);
        ws_need = std::max(ws_need, smallm_workspace_bytes(kern, N, K));
        xq_need = std::max(xq_need, ((size_t)32 * (K / 2)) + ((size_t)32 * (K / 16)));
        ++n_weights;
    }
    ws_need = std::max(ws_need, smallm_a16_qkv_bytes(svc_));
    ws_need = std::max<size_t>(ws_need, 256);  // a non-empty take keeps the arena path when ws needs none
    if (n_weights == 0 || smallm_ws_bytes_ >= ws_need)
        return;
    StableSpan<std::byte> ws = engine_arena().take_bytes(ws_need);
    StableSpan<std::byte> xq = ws.empty() ? ws : engine_arena().take_bytes(xq_need);
    if (ws.empty() || xq.empty()) {
        // Arena closed or under-planned: the lazy growth path (cudaMalloc
        // outside capture) still serves eager forwards; captured ones fall
        // through to their non-small-M route.
        IMP_LOG_WARN(
            "small-M NVFP4 scratch: T2 arena refused %zu + %zu bytes, falling back to lazy allocation",
            ws_need, xq_need);
        ensure_smallm_ws_(ws_need, stream);
        ensure_smallm_xq_(xq_need, stream);
        return;
    }
    // Both slices or neither. A grown buffer held before is released: its address moved.
    const bool ws_moved = smallm_ws_.set_view(ws);
    const bool xq_moved = smallm_xq_.set_view(xq);
    if (ws_moved || xq_moved)
        svc_.ws.bump_generation();
    smallm_ws_bytes_ = ws_need;
    smallm_xq_bytes_ = xq_need;
    svc_.smallm_xq_tag.clear();
    IMP_LOG_INFO(
        "small-M NVFP4 scratch: %d weights, workspace %zu KiB + activation %zu KiB from the T2 arena",
        n_weights, ws_need / 1024, xq_need / 1024);
}

void GemmRouter::release_smallm_scratch() {
    // A T2 arena slice (allocate_smallm_scratch) dies with the arena; a grown buffer is released.
    (void)smallm_ws_.reset();
    smallm_ws_bytes_ = 0;
    (void)smallm_xq_.reset();
    smallm_xq_bytes_ = 0;
}

uint8_t* GemmRouter::smallm_producer_xq_(TensorID consumer_id, int M, int K, const GemmMode& mode,
                                         cudaStream_t stream, uint8_t** scales_out, float* act_scale_out,
                                         int k_align) {
    if (M < 2 || M > 32 || K <= 0 || (K % k_align) != 0)
        return nullptr;
    if (mode.spec_verify && !verify_smallm_rows(mode, M))
        return nullptr;  // the verify consumer reads FP16 rows, nobody reads the scratch
    if (consumer_id == kInvalidTensorID ||
        !smallm_a4_for(svc_.registry.handle(consumer_id), svc_.model->config(),
                       svc_.dispatch_policy().gemm.nvfp4_smallm_a4))
        return nullptr;
    NvFP4QuantResult nv;
    if (!smallm_weight(svc_.registry.handle(consumer_id), nv, mode.decode_rows) ||
        static_cast<int>(nv.K) != K ||
        smallm_kernel_for(kSmallMImpl, static_cast<int>(nv.N), K) == SmallMKernel::kNone)
        return nullptr;
    const size_t xq_need = ((size_t)32 * (K / 2)) + ((size_t)32 * (K / 16));
    ensure_smallm_xq_(xq_need, stream);
    if (smallm_xq_bytes_ < xq_need)
        return nullptr;
    *scales_out = static_cast<uint8_t*>(smallm_xq_.get()) + ((size_t)32 * (K / 2));
    *act_scale_out = act_scale_of_(consumer_id);
    return static_cast<uint8_t*>(smallm_xq_.get());
}

float GemmRouter::act_scale_of_(TensorID id) const {
    return id == kInvalidTensorID ? 1.0f : svc_.registry.handle(id).act_scale;
}

void GemmRouter::rmsnorm_for_smallm_(const Tensor& h, const Tensor& w, Tensor& no, TensorID consumer_id,
                                     int n, float eps, const GemmMode& mode, cudaStream_t stream,
                                     float weight_offset) {
    // The producer already wrote no + the NVFP4 activations for this (no, w, n) (#2414).
    if (prenorm_matches_(w, no, n)) {
        svc_.smallm_xq_tag.adopt(no.data, svc_.prenorm.payload.xq_gen);
        svc_.prenorm.clear();
        return;
    }
    svc_.prenorm.clear();
    // No pre-norm weight: the block input is already normalised upstream (Qwen4Exp gated
    // residual hands the block a mixed, hc_norm'ed stream), so the norm is the identity.
    // Without this a null weight reaches the kernel and the process dies on an illegal access.
    if (w.data == nullptr) {
        svc_.identity_prenorm(h, no, stream);
        return;
    }
    const int K = static_cast<int>(h.shape[1]);
    uint8_t* xq_scales = nullptr;
    float as = 1.0f;
    uint8_t* xq_packed = smallm_producer_xq_(consumer_id, n, K, mode, stream, &xq_scales, &as);
    if (xq_packed != nullptr &&
        rmsnorm_nvfp4(h, w, no, xq_packed, xq_scales, eps, stream, weight_offset, as)) {
        svc_.smallm_xq_tag.stamp_producer(no.data, n, K, as);
        return;
    }
    rmsnorm(h, w, no, eps, stream, weight_offset);
    svc_.smallm_xq_tag.touch(no.data);  // new values behind a stamp taken after this op's view
}

bool GemmRouter::residual_fusion_ok_(int n) const {
    return n >= 2 && n <= 32 && svc_.lora == nullptr && svc_.looped == nullptr && svc_.cvec == nullptr &&
           svc_.sae_rows.empty() && !svc_.model->profile().gated_residual &&
           !svc_.model->config().parallel_block && svc_.fp32_accum_buf.get() == nullptr &&
           !debug_forward_enabled();
}

bool GemmRouter::add_norm_for_smallm_(const Tensor& a, Tensor& r, Tensor& h, const Tensor& w, Tensor& no,
                                      TensorID consumer_id, int n, float eps, const GemmMode& mode,
                                      cudaStream_t stream) {
    if (w.data == nullptr || !residual_fusion_ok_(n))
        return false;
    const int K = static_cast<int>(h.shape[1]);
    uint8_t* xq_scales = nullptr;
    float as = 1.0f;
    uint8_t* xq_packed = smallm_producer_xq_(consumer_id, n, K, mode, stream, &xq_scales, &as);
    if (xq_packed == nullptr ||
        !add_rmsnorm_nvfp4(a, r, h, w, no, xq_packed, xq_scales, eps, stream, svc_.norm_w_off, as))
        return false;
    svc_.smallm_xq_tag.stamp_producer(no.data, n, K, as);
    svc_.prenorm.stamp(no.data, w.data, n, {svc_.smallm_xq_tag.producer_gen, nullptr});
    return true;
}

void GemmRouter::save_residual_(Tensor& r, const Tensor& h, const Tensor& norm_w, const Tensor& no, int n,
                                cudaStream_t stream) {
    if (!prenorm_matches_(norm_w, no, n))
        device_copy_async(r.data, h.data, h.nbytes(), stream);  // kernel copy — see device_copy_async
}

void GemmRouter::ffn_residual_add_(int layer, const Tensor& fo, Tensor& r, Tensor& h, Tensor& no, int n,
                                   float eps, const GemmMode& mode, cudaStream_t stream) {
    const int nl = layer + 1;
    const bool fuse = nl < svc_.model->config().n_layers && layer_is_attention(svc_.model->layer(nl)) &&
                      !layer_is_gdn(svc_.model->layer(nl)) && !layer_is_ssm(svc_.model->layer(nl)) &&
                      svc_.model->layer(layer).layer_out_scale.data == nullptr;
    if (!(fuse && add_norm_for_smallm_(fo, r, h, svc_.model->layer(nl).attn_norm, no,
                                       svc_.model->layer(nl).wq_id, n, eps, mode, stream)))
        elementwise_add_store(fo, r, h, stream);
}

bool GemmRouter::swiglu_for_smallm_(const Tensor& go, const Tensor& uo, Tensor& so, TensorID consumer_id,
                                    int n, const GemmMode& mode, cudaStream_t stream, bool gelu) {
    if (swiglu_epi_.act != nullptr)  // the up GEMM's epilogue did it (swiglu_epi_eligible_)
        return false;
    const int K = static_cast<int>(so.shape[1]);
    // Prefill (#2470): the SfAtom down GEMM's activation quantize rides in the SwiGLU kernel;
    // so is still written, so a declining dispatch falls back on the same bytes.
    if (!gelu && n > 32 && K % 16 == 0 && so.qtype == QType::F16 &&
        prefill_routes_nvfp4_sfatom_(consumer_id, n, mode)) {
        const float as = act_scale_of_(consumer_id);
        swiglu_quantize_fp16_to_nvfp4_sfatom(go.data, uo.data, so.data, svc_.qscratch.tile_act_data.get(),
                                             svc_.qscratch.tile_act_sf.get(), n, K, stream, as);
        svc_.qscratch.tile_act_scale = as;
        return true;
    }
    uint8_t* xq_scales = nullptr;
    float as = 1.0f;
    // GeGLU: K % 64 (the ws kernel's K; Gemma-4 shared down K 2112).
    uint8_t* xq_packed = smallm_producer_xq_(consumer_id, n, K, mode, stream, &xq_scales, &as,
                                             gelu ? 64 : 256);
    if (xq_packed != nullptr &&
        (gelu ? geglu_quantize_nvfp4(go, uo, so, xq_packed, xq_scales, stream, as)
              : swiglu_quantize_nvfp4(go, uo, so, xq_packed, xq_scales, stream, as))) {
        svc_.smallm_xq_tag.stamp_producer(so.data, n, K, as);
        return false;
    }
    if (gelu)
        geglu(go, uo, so, stream);
    else
        swiglu(go, uo, so, stream);
    svc_.smallm_xq_tag.touch(so.data);
    return false;
}

// The down input in uo's buffer: packed [n, N/2], SfAtom scales from the next 128 B boundary.
static size_t swiglu_epi_sf_offset(int n, int N) {
    return ((static_cast<size_t>(n) * (N / 2)) + 127) & ~size_t(127);
}

// Eligible: SwiGLU prompt rows, gate / up / down on the NVFP4_SFATOM tile (not cuBLASLt) at this M (so the
// down takes run_ffn's plain branch), one act scale for gate and up, the down input fits uo's buffer, and
// nothing reads uo / so after the activation (LoRA, calibration, debug dumps).
bool GemmRouter::swiglu_epi_eligible_(const TransformerLayer& ly, const Tensor& no, const Tensor& go,
                                      const Tensor& uo, int n, const GemmMode& mode) const {
    if (n <= 32 || n < imp::cfg::kNvfp4TileMinM ||
        svc_.model->config().ffn_activation != FFNActivation::SWIGLU || svc_.lora != nullptr || svc_.calib ||
        mode.spec_verify || debug_forward_enabled() || go.qtype != QType::F16 || uo.qtype != QType::F16 ||
        dequant_gpu_supported(ly.w_down.qtype))
        return false;
    for (const TensorID id : {ly.w_gate_id, ly.w_up_id, ly.w_down_id}) {
        if (id == kInvalidTensorID || !prefill_routes_nvfp4_sfatom_(id, n, mode))
            return false;
        const auto& h = svc_.registry.handle(id);
        if (h.primary_tier != StorageTier::NVFP4_SFATOM || h.payload.nvfp4_sfatom.sf == nullptr ||
            h.entries.mxfp8_prefill != nullptr)
            return false;
    }
    const auto& hu = svc_.registry.handle(ly.w_up_id);
    const int N = static_cast<int>(hu.shape[0]);
    return act_scale_of_(ly.w_gate_id) == act_scale_of_(ly.w_up_id) && N % 16 == 0 && uo.shape[1] == N &&
           no.shape[1] == hu.shape[1] * 2 &&
           swiglu_epi_sf_offset(n, N) + nvfp4_sfatom_size(n, N) <= uo.nbytes();
}

void GemmRouter::gate_up_prefill_(const TransformerLayer& ly, const Tensor& no, Tensor& go, Tensor& uo, int n,
                                  const GemmContext& ctx) {
    const int K = static_cast<int>(no.shape[1]);
    // NVFP4 prefill gate / up share the normed input: gate's dispatch quantizes it into the activation
    // scratch, up skips the re-quantize (act-quant hint).
    const bool hint = n > 1 && prefill_routes_nvfp4_sfatom_(ly.w_gate_id, n, ctx.mode) &&
                      prefill_routes_nvfp4_sfatom_(ly.w_up_id, n, ctx.mode);
    const bool epi = swiglu_epi_eligible_(ly, no, go, uo, n, ctx.mode);
    gemm_via_handle_(ly.w_gate_id, no, go, ctx);
    if (epi) {
        // The registry route's alpha and workspace rule (gemm_kernel_nvfp4_sfatom.cpp): same plan, same
        // bits.
        const auto& hu = svc_.registry.handle(ly.w_up_id);
        const auto& cu = hu.payload.nvfp4_sfatom;
        const int N = static_cast<int>(hu.shape[0]);
        const float alpha = (cu.global_scale ? *cu.global_scale : 1.0f) * hu.act_scale;
        const bool no_ws = process_diag_deterministic() || !process_diag_nvfp4_prompt_streamk();
        auto* q = static_cast<uint8_t*>(uo.data);
        uint8_t* sf = q + swiglu_epi_sf_offset(n, N);
        if (gemm_nvfp4_tile_swiglu_quant({.a_data = svc_.qscratch.tile_act_data.get(),
                                          .a_sf = svc_.qscratch.tile_act_sf.get(),
                                          .w_data = cu.weight,
                                          .w_sf = cu.sf,
                                          .alpha = alpha,
                                          .gate_fp16 = go.data,
                                          .q_packed = q,
                                          .q_sf = sf,
                                          .q_act_scale = act_scale_of_(ly.w_down_id),
                                          .M = n,
                                          .N = N,
                                          .K = K,
                                          .stream = ctx.stream,
                                          .workspace = no_ws ? nullptr : svc_.qscratch.tile_workspace.get(),
                                          .workspace_bytes = svc_.qscratch.tile_workspace_size})) {
            static LogOnce logged;  // activity proof, once
            if (logged.first()) {
                IMP_LOG_INFO(
                    "swiglu_quant_epilogue: SwiGLU + down NVFP4 quantize in the up GEMM ACTIVE "
                    "(M=%d N=%d K=%d)",
                    n, N, K);
            }
            swiglu_epi_ = {q, sf};
            record_dense_({ly.w_up_id}, DensePath::NVFP4_TILE_SWIGLU_QUANT);
            return;
        }
    }
    gemm_via_handle_(ly.w_up_id, no, uo, hint ? ctx.with_act_quant_hint(no.data, n, K) : ctx);
}

void GemmRouter::ffn_down_gemm_(TensorID id, const Tensor& so, Tensor& fo, const GemmContext& ctx) {
    if (swiglu_epi_.act != nullptr)
        gemm_nvfp4_prequant_(id, so, swiglu_epi_.act, swiglu_epi_.sf, fo, ctx);
    else
        gemm_via_handle_(id, so, fo, ctx);
}

bool GemmRouter::try_smallm_pair_dispatch_(TensorID id_a, TensorID id_b, const Tensor& input, Tensor& out_a,
                                           Tensor& out_b, const GemmContext& ctx) {
    const TensorID ids[2] = {id_a, id_b};
    Tensor* outs[2] = {&out_a, &out_b};
    return try_smallm_multi_dispatch_(ids, outs, 2, input, ctx);
}

// Verify rows off the small-M block (up to kSpecVerifyA16MaxRows): their single GEMMs keep the one-row step's
// bits.
static bool verify_rows_apart(const GemmContext& ctx, int M) {
    return ctx.spec_verify_small_m && !verify_smallm_rows(ctx.mode, M);
}

// W4A16 q|k|v on the FP16 activation in one launch. Attention only: allocate_smallm_scratch plans the
// workspace for a layer's q + k + v rows.
bool GemmRouter::try_smallm_a16_multi_(const TensorID* ids, Tensor* const* outs, int count,
                                       const Tensor& input, const GemmContext& ctx) {
    if (verify_rows_apart(ctx, static_cast<int>(input.shape[0])) || ctx.beta != 0.0f ||
        count > kSmallMV2MaxSiblings || input.qtype != QType::F16)
        return false;
    const int M = static_cast<int>(input.shape[0]);
    const int K = static_cast<int>(input.shape[1]);
    NvFP4QuantResult nv[kSmallMV2MaxSiblings];
    SmallMV2Sibling sib[kSmallMV2MaxSiblings];
    int rows = 0;
    for (int i = 0; i < count; ++i) {
        if (outs[i] == nullptr || outs[i]->qtype != QType::F16 ||
            !smallm_a16_attn(svc_, ids[i], nv[i], ctx.mode.decode_rows) || nv[i].K != K ||
            outs[i]->shape[1] != nv[i].N)
            return false;
        sib[i] = {&nv[i], static_cast<half*>(outs[i]->data), static_cast<int>(nv[i].N)};
        rows += sib[i].N;
    }
    const size_t need = gemm_nvfp4_smallm_multi_workspace_bytes(rows);
    ensure_smallm_ws_(need, ctx.stream);
    return smallm_ws_bytes_ >= need &&
           record_dense_if_(gemm_nvfp4_smallm_multi(sib, count, static_cast<const half*>(input.data), M, K,
                                                    smallm_ws_.get(), ctx.stream),
                            ids, count, DensePath::SMALLM_MULTI_A16);
}

bool GemmRouter::try_smallm_multi_dispatch_(const TensorID* ids, Tensor* const* outs, int count,
                                            const Tensor& input, const GemmContext& ctx) {
    // Mirror of the single-tensor smallm eligibility in gemm_via_handle_, applied to EVERY weight,
    // plus: same K, smallm_kernel_for() on the combined N (v2 only when single-stripe), fresh outputs
    // only. Every decline is a plain false; the caller issues the single dispatches.
    if (verify_rows_apart(ctx, static_cast<int>(input.shape[0])) || ctx.beta != 0.0f || count < 2 ||
        count > kSmallMV2MaxSiblings)
        return false;
    const int M = static_cast<int>(input.shape[0]);
    // M==1 stays on the fused decode GEMVs; M>32 is prefill.
    if (M < 2 || M > 32 || input.qtype != QType::F16)
        return false;
    NvFP4QuantResult nv[kSmallMV2MaxSiblings];
    SmallMV2Sibling sib[kSmallMV2MaxSiblings];
    int K = 0;
    for (int i = 0; i < count; ++i) {
        if (ids[i] == kInvalidTensorID || outs[i] == nullptr || outs[i]->qtype != QType::F16)
            return false;
        if (!smallm_a4_for(svc_.registry.handle(ids[i]), svc_.model->config(),
                           svc_.dispatch_policy().gemm.nvfp4_smallm_a4) ||
            !smallm_weight(svc_.registry.handle(ids[i]), nv[i], ctx.mode.decode_rows))
            return false;
        const int N = static_cast<int>(nv[i].N);
        if (i == 0)
            K = static_cast<int>(nv[i].K);
        // Output row stride must be N: the kernel writes y[m * N + n].
        if (static_cast<int>(nv[i].K) != K || outs[i]->shape[1] != N)
            return false;
        sib[i] = {&nv[i], reinterpret_cast<half*>(outs[i]->data), N};
    }
    const SmallMKernel kern = sibling_kernel(kSmallMImpl, sib, count, K);
    if (kern == SmallMKernel::kNone)
        return false;
    const size_t xq_need = ((size_t)32 * (K / 2)) + ((size_t)32 * (K / 16));
    ensure_smallm_xq_(xq_need, ctx.stream);
    if (smallm_xq_bytes_ < xq_need)
        return false;
    // Same statistic the single path records: every weight consumes `input`.
    if (svc_.calib) {
        for (int i = 0; i < count; ++i)
            svc_.calib->accumulate(svc_.cur_layer, svc_.registry.handle(ids[i]).kind, input, ctx.stream);
    }
    uint8_t* xq_packed = static_cast<uint8_t*>(smallm_xq_.get());
    uint8_t* xq_scales = xq_packed + ((size_t)32 * (K / 2));
    // One activation quantize serves every sibling: siblings share one act scale (merged at load).
    const float as = act_scale_of_(ids[0]);
    // Quantize dedupe — identical contract to the single-tensor block: a
    // matching scratch tag plus either the caller's act-quant hint or a
    // producer-side tag skips the re-quantize.
    const bool tag_match = svc_.smallm_xq_tag.holds(input.data, M, K, as);
    const bool hint_match = ctx.act_quant_hint_data != nullptr && ctx.act_quant_hint_data == input.data &&
                            ctx.act_quant_hint_m == M && ctx.act_quant_hint_k == K;
    if (!(tag_match && (hint_match || svc_.smallm_xq_tag.producer_live()))) {
        quantize_fp16_to_nvfp4_into(input.data, M, K, xq_packed, xq_scales, /*tensor_scale=*/as, ctx.stream);
        svc_.smallm_xq_tag.stamp_quantize(input.data, M, K, as);
    }
    NvFP4QuantResult xq;
    xq.packed_data = xq_packed;
    xq.micro_scales = xq_scales;
    xq.tensor_scale = as;
    xq.N = M;
    xq.K = K;
    if (kern == SmallMKernel::kWs)
        return record_dense_if_(gemm_nvfp4_smallm_ws_multi(sib, count, xq, M, K, ctx.stream), ids, count,
                                DensePath::SMALLM_MULTI_WS);
    return record_dense_if_(gemm_nvfp4_smallm_v2_multi_a4(sib, count, xq, M, K, ctx.stream), ids, count,
                            DensePath::SMALLM_MULTI_V2);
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
void GemmRouter::ensure_smallm_ws_(size_t need, cudaStream_t stream) {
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
        svc_.ws.bump_generation();
    (void)smallm_ws_.set_owned(
        DeviceOwned<void>::allocate(svc_.vram, need, "smallm_ws_grown", /*force=*/true));
    smallm_ws_bytes_ = smallm_ws_ ? need : 0;
}

void GemmRouter::ensure_smallm_xq_(size_t xq_need, cudaStream_t stream) {
    if (xq_need <= smallm_xq_bytes_)
        return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) != cudaSuccess)
        cap = cudaStreamCaptureStatusActive;  // be conservative
    if (cap != cudaStreamCaptureStatusNone)
        return;
    const bool xq_moved = smallm_xq_.reset();
    if (xq_moved)
        svc_.ws.bump_generation();  // as ensure_smallm_ws_: no replay on the old address
    (void)smallm_xq_.set_owned(
        DeviceOwned<void>::allocate(svc_.vram, xq_need, "smallm_xq_grown", /*force=*/true));
    smallm_xq_bytes_ = smallm_xq_ ? xq_need : 0;
    svc_.smallm_xq_tag.clear();  // fresh scratch holds nothing
}

}  // namespace imp
