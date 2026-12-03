// Pass 1 of the weight upload: per-layer non-expert weights (GPTQ/AWQ dequant, attention, FFN,
// SSM/GDN with the decode input packs). weight_upload.cpp calls upload_pass1_layers.

#include "model/weight_upload_internal.h"
#include "core/fp_bits.h"
#include "core/logging.h"
#include "memory/mem_account.h"
#include "model/host_expert_fit.h"
#include "model/layer_host_keep.h"
#include "model/weight_upload_traits.h"
#include "quant/dequant_awq.h"
#include "quant/dequant_gpu.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

namespace imp::wupload::detail {

// UPLOAD_OR_FAIL / UPLOAD_UNQUANT_OR_FAIL: reduces the per-weight boilerplate of
// upload_weight() + error log + early return.
#define UPLOAD_OR_FAIL(tensor, qtype, msg, layer_idx, ctx)                                               \
    do {                                                                                                 \
        if (!upload_weight((tensor), (qtype), (ctx).compute_dtype, (ctx).stream, (ctx).gpu_allocs, true, \
                           0.0f, (msg), (layer_idx))) {                                                  \
            IMP_LOG_ERROR("Failed to upload " msg " for layer %d", (layer_idx));                         \
            return false;                                                                                \
        }                                                                                                \
    } while (0)

// A dense layer weight Phase 4c may free (Q8_0) uploads into its own
// release-on-free pool: the default pool kept 2336 of 7038 freed MiB on Qwen3-8B-Q8_0.
#define UPLOAD_DENSE_OR_FAIL(tensor, msg, layer_idx, ctx)            \
    do {                                                             \
        std::optional<ReleasePoolScope> q8_scope;                    \
        if ((tensor).qtype == QType::Q8_0)                           \
            q8_scope.emplace(ReleasePool::Q8Sources);                \
        UPLOAD_OR_FAIL(tensor, (tensor).qtype, msg, layer_idx, ctx); \
    } while (0)

#define UPLOAD_OR_FAIL_RAW(tensor, qtype, raw, msg, layer_idx, ctx)                                       \
    do {                                                                                                  \
        if (!upload_weight((tensor), (qtype), (ctx).compute_dtype, (ctx).stream, (ctx).gpu_allocs, (raw), \
                           0.0f, (msg), (layer_idx))) {                                                   \
            IMP_LOG_ERROR("Failed to upload " msg " for layer %d", (layer_idx));                          \
            return false;                                                                                 \
        }                                                                                                 \
    } while (0)

#define UPLOAD_UNQUANT_OR_FAIL(tensor, msg, layer_idx, ctx)                                          \
    do {                                                                                             \
        if ((tensor).data && !(tensor).on_device) {                                                  \
            if (!upload_unquantized_weight((tensor), QType::NONE, (ctx).compute_dtype, (ctx).stream, \
                                           (ctx).gpu_allocs, true, (msg), (layer_idx))) {            \
                IMP_LOG_ERROR("Failed to upload " msg " for layer %d", (layer_idx));                 \
                return false;                                                                        \
            }                                                                                        \
        }                                                                                            \
    } while (0)

// GPTQ staging copy status: false + ERROR naming the buffer.
static bool gptq_h2d_ok(cudaError_t e, const char* what) {
    if (e == cudaSuccess)
        return true;
    IMP_LOG_ERROR("GPTQ: H2D copy of %s failed: %s", what, cudaGetErrorString(e));
    return false;
}

// upload_gptq_weight: dequantizes a GPTQ- or AWQ-packed (awq_gemm) weight to FP16 on GPU. Uploads
// qweight/qzeros/scales/g_idx to temporary GPU buffers, runs the dequant kernel, frees the
// temporaries, and sets the output tensor to the resulting FP16 GPU weight.
static bool upload_gptq_weight(const TransformerLayer::GPTQWeight& gptq, Tensor& output, cudaStream_t stream,
                               WeightSet& gpu_allocs) {
    if (!gptq.qweight.data || !gptq.scales.data)
        return false;
    if (gptq.bits != 4 || gptq.zero_offset < 0 || !gptq.qzeros.data) {
        IMP_LOG_ERROR("GPTQ: projection not validated at load (bits=%d zero_offset=%d, qzeros required)",
                      gptq.bits, gptq.zero_offset);
        return false;
    }

    // qweight: GPTQ [K/8, N], AWQ GEMM [K, N/8] (shapes checked at load); 8 nibbles per INT32.
    const int64_t d0 = gptq.qweight.shape[0], d1 = gptq.qweight.shape[1];
    const int K = static_cast<int>(gptq.awq_gemm ? d0 : d0 * 8);
    const int N = static_cast<int>(gptq.awq_gemm ? d1 * 8 : d1);

    // Owners of the 4 staging buffers, freed on `stream`. Declared in reverse so every early
    // return frees qweight, qzeros, scales, g_idx in that order.
    WeightOwned own_g_idx, own_scales, own_qzeros, own_qweight;

    // 1. Upload qweight to GPU
    size_t qw_bytes = static_cast<size_t>(d0) * d1 * sizeof(int32_t);
    int32_t* d_qweight = nullptr;
    if (checked_cuda_malloc(reinterpret_cast<void**>(&d_qweight), qw_bytes, stream) != cudaSuccess ||
        !d_qweight) {
        IMP_LOG_ERROR("GPTQ: failed to allocate qweight (%zu bytes)", qw_bytes);
        return false;
    }
    own_qweight = WeightOwned::adopt(d_qweight, qw_bytes, stream);
    // Staging status (copies + g_idx alloc); checked at step 5 so one path frees every temporary.
    bool staged_ok = gptq_h2d_ok(h2d_copy(d_qweight, gptq.qweight.data, qw_bytes, stream), "qweight");

    // 2. Upload qzeros to GPU (required, checked at load)
    int32_t* d_qzeros = nullptr;
    size_t qz_bytes = static_cast<size_t>(gptq.qzeros.shape[0]) * gptq.qzeros.shape[1] * sizeof(int32_t);
    if (checked_cuda_malloc(reinterpret_cast<void**>(&d_qzeros), qz_bytes, stream) != cudaSuccess ||
        !d_qzeros) {
        IMP_LOG_ERROR("GPTQ: failed to allocate qzeros");
        return false;
    }
    own_qzeros = WeightOwned::adopt(d_qzeros, qz_bytes, stream);
    staged_ok &= gptq_h2d_ok(h2d_copy(d_qzeros, gptq.qzeros.data, qz_bytes, stream), "qzeros");

    // 3. Upload scales to GPU
    size_t sc_bytes = static_cast<size_t>(gptq.scales.shape[0]) * gptq.scales.shape[1] * sizeof(half);
    half* d_scales = nullptr;
    if (checked_cuda_malloc(reinterpret_cast<void**>(&d_scales), sc_bytes, stream) != cudaSuccess ||
        !d_scales) {
        IMP_LOG_ERROR("GPTQ: failed to allocate scales");
        return false;
    }
    own_scales = WeightOwned::adopt(d_scales, sc_bytes, stream);
    staged_ok &= gptq_h2d_ok(h2d_copy(d_scales, gptq.scales.data, sc_bytes, stream), "scales");

    // 4. Upload g_idx to GPU (optional, for desc_act reordering)
    int32_t* d_g_idx = nullptr;
    if (gptq.g_idx.data) {
        size_t gi_bytes = static_cast<size_t>(K) * sizeof(int32_t);
        if (checked_cuda_malloc(reinterpret_cast<void**>(&d_g_idx), gi_bytes, stream) != cudaSuccess ||
            !d_g_idx) {
            // #2253: no sequential-group fallback; fails through the step-5 cleanup below.
            IMP_LOG_ERROR("GPTQ: failed to allocate g_idx (%zu bytes)", gi_bytes);
            staged_ok = false;
        } else {
            own_g_idx = WeightOwned::adopt(d_g_idx, gi_bytes, stream);
            staged_ok &= gptq_h2d_ok(h2d_copy(d_g_idx, gptq.g_idx.data, gi_bytes, stream), "g_idx");
        }
    }
    // desc_act=true without g_idx is refused at load (gptq_refuses, #2253).

    // 5. Allocate FP16 output [N, K]
    size_t out_bytes = static_cast<size_t>(N) * K * sizeof(half);
    half* d_out = nullptr;
    if (!staged_ok ||
        checked_cuda_malloc(reinterpret_cast<void**>(&d_out), out_bytes, stream) != cudaSuccess || !d_out) {
        if (staged_ok)
            IMP_LOG_ERROR("GPTQ: failed to allocate output (%zu bytes)", out_bytes);
        return false;
    }

    // 6. Run dequantization kernel
    dequant_packed4(gptq.awq_gemm, d_out, d_qweight, d_qzeros, d_scales, d_g_idx, N, K, gptq.group_size,
                    static_cast<gptq::ZeroFormat>(gptq.zero_offset), stream);

    // 7. Sync and free temporary GPU buffers
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
    IMP_CUDA_CHECK_LOG(own_qweight.reset());
    IMP_CUDA_CHECK_LOG(own_qzeros.reset());
    IMP_CUDA_CHECK_LOG(own_scales.reset());
    IMP_CUDA_CHECK_LOG(own_g_idx.reset());

    // 8. Set output tensor
    int64_t out_shape[4] = {N, K, 0, 0};
    output = Tensor(d_out, QType::F16, 2, out_shape, true);
    gpu_allocs.adopt(d_out, out_bytes);

    return true;
}

// ---------------------------------------------------------------------------
// upload_layer_attention_weights: wq/wk/wv/wo + norms + biases for one layer
// ---------------------------------------------------------------------------
// MLA (DeepSeek-V2/V3, GLM) RMSNorms on the latent after kv_a_proj and q_a_proj: uploaded with NO
// offset (DeepSeek stores plain gamma, not the Qwen3.5/3.6 1+W delta). No-op for non-MLA layers.
static bool upload_mla_latent_norms(TransformerLayer& L, int i, const UploadCtx& ctx) {
    for (auto [norm, label] : {std::pair<Tensor*, const char*>{&L.kv_a_layernorm, "kv_a_layernorm"},
                               {&L.q_a_layernorm, "q_a_layernorm"}}) {
        if (norm->data && !norm->on_device &&
            !upload_weight(*norm, QType::NONE, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs, true, 0.0f,
                           label, i)) {
            IMP_LOG_ERROR("Failed to upload %s for layer %d", label, i);
            return false;
        }
    }
    return true;
}

static bool upload_layer_attention_weights(TransformerLayer& L, int i, const UploadCtx& ctx) {
    // Attention weights — try regular upload first, fall back to GPTQ dequant
    std::optional<ReleasePoolScope> attn_scope;  // Phase 4b may free 16-bit q/k/v/o
    if (L.wq.qtype == QType::F16 || L.wq.qtype == QType::BF16)
        attn_scope.emplace(ReleasePool::AttnSources);
    UPLOAD_DENSE_OR_FAIL(L.wq, "wq", i, ctx);
    UPLOAD_DENSE_OR_FAIL(L.wk, "wk", i, ctx);
    UPLOAD_DENSE_OR_FAIL(L.wv, "wv", i, ctx);
    UPLOAD_DENSE_OR_FAIL(L.wo, "wo", i, ctx);
    attn_scope.reset();
    // MLA (DeepSeek-V2/V3) latent-attention projections. UPLOAD_OR_FAIL no-ops when
    // tensor.data==nullptr (non-MLA layers) or already on device, so safe to call
    // unconditionally for every architecture. kv_a_layernorm uploads separately (QK-norm section).
    UPLOAD_OR_FAIL(L.kv_a_proj, L.kv_a_proj.qtype, "kv_a_proj", i, ctx);
    UPLOAD_OR_FAIL(L.kv_b_proj, L.kv_b_proj.qtype, "kv_b_proj", i, ctx);
    UPLOAD_OR_FAIL(L.q_a_proj, L.q_a_proj.qtype, "q_a_proj", i, ctx);

    // GPTQ fallback: if regular weight is missing but GPTQ tensors are present
    struct {
        Tensor& w;
        TransformerLayer::GPTQWeight& gptq;
        const char* name;
    } attn_gptq[] = {
        {L.wq, L.gptq_q, "q_proj"},
        {L.wk, L.gptq_k, "k_proj"},
        {L.wv, L.gptq_v, "v_proj"},
        {L.wo, L.gptq_o, "o_proj"},
    };
    for (auto& [w, gptq, name] : attn_gptq) {
        if (!w.on_device && gptq.qweight.data) {
            if (!upload_gptq_weight(gptq, w, ctx.stream, ctx.gpu_allocs)) {
                IMP_LOG_ERROR("Failed to dequant GPTQ %s for layer %d", name, i);
                return false;
            }
            IMP_LOG_DEBUG("GPTQ dequant %s layer %d -> [%lld, %lld] FP16", name, i, (long long)w.shape[0],
                          (long long)w.shape[1]);
        }
    }

    // Attention norm (typically F32/F16, unquantized). For Qwen3.5/3.6 SafeTensors the BF16
    // weight stores W (delta from 1.0); ctx.arch_norm_offset bakes the +1 in during BF16->FP16.
    // GGUF F32 norms already carry the offset and are unaffected.
    if (L.attn_norm.data && !L.attn_norm.on_device) {
        if (!upload_weight(L.attn_norm, QType::NONE, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs, true,
                           ctx.arch_norm_offset, "attn_norm", i)) {
            IMP_LOG_ERROR("Failed to upload attn_norm for layer %d", i);
            return false;
        }
    }

    // QK-norm weights (Qwen3-style per-head RMSNorm, F32 [head_dim]).
    // Qwen3.5/3.6 also use the `1 + W` convention here.
    if (L.attn_q_norm.data && !L.attn_q_norm.on_device) {
        if (!upload_weight(L.attn_q_norm, QType::NONE, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs, true,
                           ctx.arch_norm_offset, "attn_q_norm", i)) {
            IMP_LOG_ERROR("Failed to upload attn_q_norm for layer %d", i);
            return false;
        }
    }
    if (L.attn_k_norm.data && !L.attn_k_norm.on_device) {
        if (!upload_weight(L.attn_k_norm, QType::NONE, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs, true,
                           ctx.arch_norm_offset, "attn_k_norm", i)) {
            IMP_LOG_ERROR("Failed to upload attn_k_norm for layer %d", i);
            return false;
        }
    }
    if (!upload_mla_latent_norms(L, i, ctx))
        return false;
    // Qwen4Exp gated residual: eight BF16 tensors per layer, uploaded with NO offset. hc_norm is
    // the (1 + W) delta like the other Qwen norms, but hc_grouped_rmsnorm applies the +1 itself.
    {
        struct HcSlot {
            Tensor* t;
            const char* name;
        };
        const HcSlot hc_slots[] = {
            {&L.hc_attn_norm, "hc_attn_norm"}, {&L.hc_attn_down, "hc_attn_down"},
            {&L.hc_attn_up, "hc_attn_up"},     {&L.hc_attn_inject, "hc_attn_inject"},
            {&L.hc_mlp_norm, "hc_mlp_norm"},   {&L.hc_mlp_down, "hc_mlp_down"},
            {&L.hc_mlp_up, "hc_mlp_up"},       {&L.hc_mlp_inject, "hc_mlp_inject"},
        };
        for (const auto& s : hc_slots) {
            if (s.t->data && !s.t->on_device) {
                if (!upload_weight(*s.t, QType::NONE, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs, true,
                                   0.0f, s.name, i)) {
                    IMP_LOG_ERROR("Failed to upload %s for layer %d", s.name, i);
                    return false;
                }
            }
        }
        // PLE (one layer) and QSA indexer (attention layers): BF16 tensors go up, no offset (the
        // norms apply 1 + W in the kernel). The I64 hash buffers and the F8 table scale stay on the host.
        const HcSlot ple_slots[] = {
            {&L.ple_key_proj, "ple_key_proj"},
            {&L.ple_value_proj, "ple_value_proj"},
            {&L.ple_conv1d, "ple_conv1d"},
            {&L.ple_norm_key, "ple_norm_key"},
            {&L.ple_norm_query, "ple_norm_query"},
            {&L.ple_norm_conv, "ple_norm_conv"},
            {&L.qsa_index_qk, "qsa_index_qk"},
            {&L.qsa_index_q_norm, "qsa_index_q_norm"},
            {&L.qsa_index_k_norm, "qsa_index_k_norm"},
        };
        for (const auto& s : ple_slots) {
            if (s.t->data && !s.t->on_device) {
                if (!upload_weight(*s.t, QType::NONE, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs, true,
                                   0.0f, s.name, i)) {
                    IMP_LOG_ERROR("Failed to upload %s for layer %d", s.name, i);
                    return false;
                }
            }
        }
    }

    // Attention biases (Qwen2-style Q/K/V biases, F32)
    struct NamedTensor {
        Tensor* t;
        const char* name;
    };
    const NamedTensor biases[] = {
        {&L.q_bias, "q_bias"},
        {&L.k_bias, "k_bias"},
        {&L.v_bias, "v_bias"},
        {&L.o_bias, "o_bias"},
        {&L.attn_sinks, "attn_sinks"},
        {&L.router_bias, "router_bias"},
        {&L.expert_gate_bias, "expert_gate_bias"},
        {&L.expert_up_bias, "expert_up_bias"},
        {&L.expert_down_bias, "expert_down_bias"},
    };
    for (const auto& [bias, name] : biases) {
        if (bias->data && !bias->on_device) {
            if (!upload_unquantized_weight(*bias, QType::NONE, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs,
                                           true, name, i)) {
                IMP_LOG_ERROR("Failed to upload attention bias for layer %d", i);
                return false;
            }
        }
    }

    // Post-layer norms (Gemma-3/4)
    const NamedTensor post_norms[] = {
        {&L.post_attn_norm, "post_attn_norm"},
        {&L.post_ffn_norm, "post_ffn_norm"},
        {&L.post_attn_norm_bias, "post_attn_norm_bias"},
        {&L.post_ffn_norm_bias, "post_ffn_norm_bias"},
        {&L.ffn_pre_norm_2, "ffn_pre_norm_2"},
        {&L.ffn_post_norm_1, "ffn_post_norm_1"},
        {&L.ffn_post_norm_2, "ffn_post_norm_2"},
        {&L.ffn_gate_inp_scale, "ffn_gate_inp_scale"},
        {&L.layer_out_scale, "layer_out_scale"},
        {&L.expert_down_scale, "expert_down_scale"},
        {&L.pli_gate, "pli_gate"},
        {&L.pli_proj, "pli_proj"},
        {&L.pli_norm, "pli_norm"},
    };
    for (const auto& [norm, name] : post_norms) {
        if (norm->data && !norm->on_device) {
            if (!upload_unquantized_weight(*norm, QType::NONE, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs,
                                           true, name, i)) {
                IMP_LOG_ERROR("Failed to upload post-layer norm for layer %d", i);
                return false;
            }
        }
    }

    // rope_freqs: upload as raw FP32 (NOT converted to FP16).
    // The RoPE kernel reads these as float* — FP16 conversion would corrupt them.
    if (L.rope_freqs.data && !L.rope_freqs.on_device && L.rope_freqs.qtype == QType::F32) {
        IMP_LOG_INFO("Layer %d: uploading rope_freqs as raw FP32 (%lld elements)", i,
                     (long long)L.rope_freqs.numel());
        size_t bytes = L.rope_freqs.nbytes();
        void* d_data = nullptr;
        IMP_CUDA_CHECK_LOG(weights_alloc(&d_data, bytes, ctx.stream, /*in_scope=*/false));
        if (!d_data) {
            IMP_LOG_ERROR("Failed to allocate GPU memory for rope_freqs layer %d", i);
            return false;
        }
        IMP_CUDA_CHECK_LOG(
            cudaMemcpyAsync(d_data, L.rope_freqs.data, bytes, cudaMemcpyHostToDevice, ctx.stream));
        ctx.gpu_allocs.adopt(d_data, bytes);
        L.rope_freqs.data = d_data;
        L.rope_freqs.on_device = true;
    }

    return true;
}

// upload_layer_ffn_weights: w_gate/w_up/w_down + norms + MoE routing + shared experts for
// one layer.
static bool upload_layer_ffn_weights(TransformerLayer& L, int i, const UploadCtx& ctx) {
    // FFN weights (dense path)
    UPLOAD_DENSE_OR_FAIL(L.w_gate, "w_gate", i, ctx);
    UPLOAD_DENSE_OR_FAIL(L.w_up, "w_up", i, ctx);
    UPLOAD_DENSE_OR_FAIL(L.w_down, "w_down", i, ctx);

    // GPTQ fallback for FFN weights
    struct {
        Tensor& w;
        TransformerLayer::GPTQWeight& gptq;
        const char* name;
    } ffn_gptq[] = {
        {L.w_gate, L.gptq_gate, "gate_proj"},
        {L.w_up, L.gptq_up, "up_proj"},
        {L.w_down, L.gptq_down, "down_proj"},
    };
    for (auto& [w, gptq, name] : ffn_gptq) {
        if (!w.on_device && gptq.qweight.data) {
            if (!upload_gptq_weight(gptq, w, ctx.stream, ctx.gpu_allocs)) {
                IMP_LOG_ERROR("Failed to dequant GPTQ %s for layer %d", name, i);
                return false;
            }
            IMP_LOG_DEBUG("GPTQ dequant %s layer %d -> [%lld, %lld] FP16", name, i, (long long)w.shape[0],
                          (long long)w.shape[1]);
        }
    }

    // FFN norm (typically F32/F16, no quant). Qwen3.5/3.6 SafeTensors stores
    // it as delta `W` (actual gamma = 1 + W); ctx.arch_norm_offset adds the +1
    // during BF16→FP16 conversion. GGUF F32 norms unaffected.
    if (L.ffn_norm.data && !L.ffn_norm.on_device) {
        if (!upload_weight(L.ffn_norm, QType::NONE, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs, true,
                           ctx.arch_norm_offset)) {
            IMP_LOG_ERROR("Failed to upload ffn_norm for layer %d", i);
            return false;
        }
    }

    // MoE gate (routing weights, typically F32/F16)
    UPLOAD_UNQUANT_OR_FAIL(L.moe_gate, "moe_gate", i, ctx);
    UPLOAD_UNQUANT_OR_FAIL(L.attn_head_gate, "attn_head_gate", i, ctx);

    // Router bias (Nemotron MoE)
    UPLOAD_UNQUANT_OR_FAIL(L.moe_router_bias, "moe_router_bias", i, ctx);

    // Shared expert weights (Nemotron/DeepSeek style)
    if (L.w_up_shared.data && !L.w_up_shared.on_device) {
        UPLOAD_DENSE_OR_FAIL(L.w_up_shared, "w_up_shared", i, ctx);
    }
    if (L.w_down_shared.data && !L.w_down_shared.on_device) {
        UPLOAD_DENSE_OR_FAIL(L.w_down_shared, "w_down_shared", i, ctx);
    }
    if (L.w_gate_shared.data && !L.w_gate_shared.on_device) {
        UPLOAD_DENSE_OR_FAIL(L.w_gate_shared, "w_gate_shared", i, ctx);
    }
    // Qwen3-Next / Qwen3.6 shared-expert input gate (FP32 [d_model]).
    if (L.shared_expert_gate_inp.data && !L.shared_expert_gate_inp.on_device) {
        UPLOAD_OR_FAIL(L.shared_expert_gate_inp, QType::F32, "shared_expert_gate_inp", i, ctx);
    }

    return true;
}

// ---------------------------------------------------------------------------
// upload_layer_ssm_weights: SSM weights for one layer (Mamba2/Nemotron-H)
// ---------------------------------------------------------------------------
// ssm_in / ssm_out and the FP16 conv1d / norm tensors.
static bool upload_ssm_projections_(TransformerLayer& L, int i, const UploadCtx& ctx) {
    // SSM weights (Mamba2)
    if (L.ssm_in.data && !L.ssm_in.on_device) {
        ReleasePoolScope scope(ReleasePool::GdnSources);
        UPLOAD_OR_FAIL(L.ssm_in, L.ssm_in.qtype, "ssm_in", i, ctx);
    }
    if (L.ssm_out.data && !L.ssm_out.on_device) {
        ReleasePoolScope scope(ReleasePool::GdnSources);
        UPLOAD_OR_FAIL(L.ssm_out, L.ssm_out.qtype, "ssm_out", i, ctx);
    }
    // SSM tensors that convert to compute_dtype (FP16): conv1d weights, norm
    struct NamedSsm {
        Tensor* t;
        const char* name;
    };
    const NamedSsm ssm_fp16[] = {
        {&L.ssm_conv1d_w, "ssm_conv1d_w"},
        {&L.ssm_conv1d_b, "ssm_conv1d_b"},
        {&L.ssm_norm_w, "ssm_norm_w"},
    };
    for (const auto& [t, name] : ssm_fp16) {
        if (t->data && !t->on_device) {
            if (!upload_unquantized_weight(*t, QType::NONE, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs,
                                           true, name, i)) {
                IMP_LOG_ERROR("Failed to upload SSM tensor for layer %d", i);
                return false;
            }
        }
    }
    return true;
}

// Host FP32 copy of one SSM scalar tensor (F32/NONE, BF16 or F16 source); false + ERROR otherwise.
static bool ssm_scalar_to_fp32_(const Tensor* t, std::vector<float>& h_fp32, int64_t n_elem,
                                size_t fp32_bytes, int i) {
    if (t->qtype == QType::F32 || t->qtype == QType::NONE) {
        std::memcpy(h_fp32.data(), t->data, fp32_bytes);
    } else if (t->qtype == QType::BF16) {
        const uint16_t* src = static_cast<const uint16_t*>(t->data);
        for (int64_t k = 0; k < n_elem; ++k)
            h_fp32[k] = bf16_to_float(src[k]);
    } else if (t->qtype == QType::F16) {
        const uint16_t* src = static_cast<const uint16_t*>(t->data);
        for (int64_t k = 0; k < n_elem; ++k) {
            h_fp32[k] = fp16_to_float(src[k]);
        }
    } else {
        IMP_LOG_ERROR("SSM scalar tensor has unexpected qtype %u (layer %d)", std::to_underlying(t->qtype),
                      i);
        return false;
    }
    return true;
}

// One SSM scalar tensor (t is L.ssm_a, L.ssm_d or L.ssm_dt_b) to FP32 on device.
static bool upload_ssm_scalar_(TransformerLayer& L, Tensor* t, int i, const UploadCtx& ctx) {
    const int64_t n_elem = t->numel();
    const size_t fp32_bytes = static_cast<size_t>(n_elem) * sizeof(float);
    void* d_data = nullptr;
    checked_cuda_malloc(&d_data, fp32_bytes, ctx.stream);
    if (!d_data) {
        IMP_LOG_ERROR("Failed to allocate GPU memory for SSM F32 tensor in layer %d", i);
        return false;
    }

    std::vector<float> h_fp32(static_cast<size_t>(n_elem));
    if (!ssm_scalar_to_fp32_(t, h_fp32, n_elem, fp32_bytes, i))
        return false;

    // Deciding the HF-to-GGUF A_log transform (-exp()) from dtype alone doesn't work: an HF
    // checkpoint may store A_log as F32 too (Qwen3.5-4B does), and skipping the transform then
    // fed the scan a positive decay rate that grew the state to inf (#1282). Decide from
    // VALUES instead: -exp(x) is strictly negative for any real x, so any value >=0 can only be
    // raw HF A_log. dtype is kept as an OR since BF16/F16 storage is HF-only regardless of sign.
    const bool has_nonnegative = std::any_of(h_fp32.begin(), h_fp32.end(), [](float v) { return v >= 0.0f; });
    const bool is_ssm_a_hf = (t == &L.ssm_a) &&
                             (t->qtype == QType::BF16 || t->qtype == QType::F16 || has_nonnegative);
    if (is_ssm_a_hf) {
        for (int64_t k = 0; k < n_elem; ++k) {
            h_fp32[k] = -std::exp(h_fp32[k]);
        }
        if (i == 0) {
            IMP_LOG_INFO(
                "HF GDN A_log: applied -exp() transform to ssm_a (layer 0 first 4 values: %.4f %.4f %.4f "
                "%.4f)",
                h_fp32[0], h_fp32[1], h_fp32[2], h_fp32[3]);
        }
    }
    if (const cudaError_t e = h2d_copy(d_data, h_fp32.data(), fp32_bytes, ctx.stream); e != cudaSuccess) {
        IMP_LOG_ERROR("SSM F32 tensor H2D copy failed (layer %d): %s", i, cudaGetErrorString(e));
        ctx.gpu_allocs.adopt(d_data, fp32_bytes);  // owner frees it with the rest of the failed load
        return false;
    }

    ctx.gpu_allocs.adopt(d_data, fp32_bytes);
    t->data = d_data;
    t->qtype = QType::F32;
    t->on_device = true;
    return true;
}

// SSM scalars (A_log, D, dt_bias) must end up FP32 on device: the GDN/Mamba scan kernels
// read them as const float*. GGUF emits F32 directly; SafeTensors BF16-model checkpoints
// emit BF16, and h2d-copying the bytes verbatim let the kernel reinterpret BF16 as F32
// (wrong sign/exponent/mantissa), producing NaN in the first GDN layer - convert on host
// first. ssm_a additionally needs -exp() (HF stores the raw pre-transform A_log; GGUF/imp's
// kernel expects the post-transform value): verified GGUF[i] == -exp(HF_A_log[perm(i)]).
static bool upload_ssm_scalars_(TransformerLayer& L, int i, const UploadCtx& ctx) {
    for (Tensor* t : {&L.ssm_a, &L.ssm_d, &L.ssm_dt_b}) {
        if (!t->data || t->on_device)
            continue;
        if (!upload_ssm_scalar_(L, t, i, ctx))
            return false;
    }
    return true;
}

// GDN alpha/beta upload via gemm_dispatch like every quantized weight. Pre-dequanting to
// FP16 on host (raw_quant=false) left L.gdn_*_qtype at Q8_0 after conversion, so
// gemm_dispatch re-interpreted the FP16 bytes as Q8_0 blocks (~80x too-large values,
// immediate state collapse). Upload raw Q8_0 instead so the qtype stays consistent with the
// on-device bytes.
static bool upload_gdn_gates_(TransformerLayer& L, int i, const UploadCtx& ctx) {
    if (L.gdn_gate.data && !L.gdn_gate.on_device) {
        ReleasePoolScope scope(ReleasePool::GdnSources);
        UPLOAD_OR_FAIL(L.gdn_gate, L.gdn_gate.qtype, "gdn_gate", i, ctx);
    }
    if (L.gdn_alpha.data && !L.gdn_alpha.on_device) {
        UPLOAD_OR_FAIL(L.gdn_alpha, L.gdn_alpha.qtype, "gdn_alpha", i, ctx);
    }
    if (L.gdn_beta.data && !L.gdn_beta.on_device) {
        UPLOAD_OR_FAIL(L.gdn_beta, L.gdn_beta.qtype, "gdn_beta", i, ctx);
    }
    // Kimi-Linear KDA (null elsewhere, UPLOAD_OR_FAIL no-ops on them).
    UPLOAD_OR_FAIL(L.kda_k_proj, L.kda_k_proj.qtype, "kda_k_proj", i, ctx);
    UPLOAD_OR_FAIL(L.kda_v_proj, L.kda_v_proj.qtype, "kda_v_proj", i, ctx);
    UPLOAD_OR_FAIL(L.kda_f_a, L.kda_f_a.qtype, "kda_f_a", i, ctx);
    UPLOAD_OR_FAIL(L.kda_g_a, L.kda_g_a.qtype, "kda_g_a", i, ctx);
    return true;
}

// ssm_in, gdn_gate, gdn_alpha, gdn_beta all on device, 2-D, one FP16 or BF16 dtype, same d_model,
// alpha and beta the same head count: the 4-way pack applies.
static bool gdn_four_way_ok_(const Tensor& a, const Tensor& b, const Tensor& c, const Tensor& d) {
    auto fp_uniform = [](QType q, QType expect) {
        return q == expect && (q == QType::F16 || q == QType::BF16);
    };

    return a.data && a.on_device && b.data && b.on_device && c.data && c.on_device && d.data && d.on_device &&
           a.ndim == 2 && b.ndim == 2 && c.ndim == 2 && d.ndim == 2 &&
           (a.qtype == QType::F16 || a.qtype == QType::BF16) && fp_uniform(b.qtype, a.qtype) &&
           fp_uniform(c.qtype, a.qtype) && fp_uniform(d.qtype, a.qtype) && a.shape[1] == b.shape[1] &&
           a.shape[1] == c.shape[1] && a.shape[1] == d.shape[1] && c.shape[0] == d.shape[0];
}

// GDN input projection fusion (M=1 decode GEMV): tries the full 4-way pack (ssm_in+
// gdn_gate+gdn_alpha+gdn_beta -> one weight) first, falls back to the alpha+beta-only 2-way
// pack if ssm_in/gdn_gate aren't FP16/BF16 (raw-quant Q*_K, NVFP4 prequant). Originals stay
// live for prefill's unchanged 4-call path; decode opts in via the executor at n==1.
static void pack_gdn_input_four_way_(TransformerLayer& L, int i, const UploadCtx& ctx) {
    auto& a = L.ssm_in;
    auto& b = L.gdn_gate;
    auto& c = L.gdn_alpha;
    auto& d = L.gdn_beta;

    if (gdn_four_way_ok_(a, b, c, d)) {
        int64_t conv_channels = a.shape[0];
        int64_t inner = b.shape[0];
        int64_t n_heads = c.shape[0];
        int64_t d_model = a.shape[1];
        int64_t total_out = conv_channels + inner + (2 * n_heads);
        size_t es = 2;  // F16 / BF16 = 2 bytes
        size_t total_bytes = static_cast<size_t>(total_out) * d_model * es;
        void* d_packed = nullptr;
        ReleasePoolScope pack_scope(ReleasePool::GdnPacks);  // Phase 4b frees it (default pool kept 1137 MiB)
        if (weights_alloc(&d_packed, total_bytes, ctx.stream) == cudaSuccess && d_packed) {
            ctx.gpu_allocs.adopt(d_packed, total_bytes);
            char* base = static_cast<char*>(d_packed);
            // Concat in N (rows): each weight is a contiguous [out, d_model] block,
            // so plain cudaMemcpyAsync into the packed buffer's row range is the
            // entire pack op.
            size_t bytes_a = static_cast<size_t>(conv_channels) * d_model * es;
            size_t bytes_b = static_cast<size_t>(inner) * d_model * es;
            size_t bytes_c = static_cast<size_t>(n_heads) * d_model * es;
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(base, a.data, bytes_a, cudaMemcpyDeviceToDevice, ctx.stream));
            IMP_CUDA_CHECK_LOG(
                cudaMemcpyAsync(base + bytes_a, b.data, bytes_b, cudaMemcpyDeviceToDevice, ctx.stream));
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(base + bytes_a + bytes_b, c.data, bytes_c,
                                               cudaMemcpyDeviceToDevice, ctx.stream));
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(base + bytes_a + bytes_b + bytes_c, d.data, bytes_c,
                                               cudaMemcpyDeviceToDevice, ctx.stream));
            int64_t packed_shape[2] = {total_out, d_model};
            L.gdn_input_packed = Tensor(d_packed, a.qtype, 2, packed_shape, true);
            L.gdn_packed_conv_channels = static_cast<int>(conv_channels);
            L.gdn_packed_inner = static_cast<int>(inner);
            L.gdn_packed_n_heads = static_cast<int>(n_heads);
            IMP_LOG_DEBUG("  layer %d: gdn_input_packed [%lld, %lld] %.2f MiB", i, (long long)total_out,
                          (long long)d_model, total_bytes / (1024.0 * 1024.0));
        } else {
            IMP_LOG_WARN(
                "layer %d: gdn_input_packed alloc failed (%zu bytes), falling back to 2-way / 4-call", i,
                total_bytes);
        }
    }
}

// Step-1 fallback: alpha+beta only (decode 2-way fusion). Skipped if
// gdn_input_packed already covers the same case.
static void pack_gdn_alpha_beta_(TransformerLayer& L, int i, const UploadCtx& ctx) {
    auto& c = L.gdn_alpha;
    auto& d = L.gdn_beta;
    if (!L.gdn_input_packed.data && c.data && c.on_device && d.data && d.on_device && c.ndim == 2 &&
        d.ndim == 2 && c.qtype == d.qtype && (c.qtype == QType::F16 || c.qtype == QType::BF16) &&
        c.shape[0] == d.shape[0] && c.shape[1] == d.shape[1]) {
        // Weights are [out, in] = [n_heads, d_model]: the pack is the row concat [2 * n_heads,
        // d_model], alpha rows first. A column interleave ([n_heads, 2 * d_model]) leaves beta unwritten.
        int64_t n_heads = c.shape[0];
        int64_t d_model = c.shape[1];
        size_t es = 2;
        size_t half_bytes = static_cast<size_t>(n_heads) * static_cast<size_t>(d_model) * es;
        size_t total_bytes = 2 * half_bytes;
        void* d_packed = nullptr;
        if (weights_alloc(&d_packed, total_bytes, ctx.stream, /*in_scope=*/false) == cudaSuccess &&
            d_packed) {
            ctx.gpu_allocs.adopt(d_packed, total_bytes);
            IMP_CUDA_CHECK_LOG(
                cudaMemcpyAsync(d_packed, c.data, half_bytes, cudaMemcpyDeviceToDevice, ctx.stream));
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(static_cast<char*>(d_packed) + half_bytes, d.data, half_bytes,
                                               cudaMemcpyDeviceToDevice, ctx.stream));
            int64_t packed_shape[2] = {2 * n_heads, d_model};
            L.gdn_alpha_beta_packed = Tensor(d_packed, c.qtype, 2, packed_shape, true);
            IMP_LOG_DEBUG("  layer %d: gdn_alpha_beta_packed [%lld, %lld] %.2f KiB (Step-1 fallback)", i,
                          (long long)(2 * n_heads), (long long)d_model, total_bytes / 1024.0);
        }
    }
}

// Phases in upload order: projections, FP32 scalars, GDN gates + KDA, then the two decode packs.
static bool upload_layer_ssm_weights(TransformerLayer& L, int i, const UploadCtx& ctx) {
    if (!upload_ssm_projections_(L, i, ctx) || !upload_ssm_scalars_(L, i, ctx) ||
        !upload_gdn_gates_(L, i, ctx))
        return false;
    pack_gdn_input_four_way_(L, i, ctx);
    pack_gdn_alpha_beta_(L, i, ctx);
    return true;
}

// Pass 1: non-expert per-layer weights. model.upload_host_layers_ (--gpu-layers) layers keep their
// verbatim matmuls on host, pinned when the whole set fits host RAM (layer_host_keep.h).
bool upload_pass1_layers(Model& model, const UploadCtx& ctx) {
    const bool pin_ok = host_ram_holds(host_keep_bytes(model, &dequant_gpu_supported));
    auto pin = [&](size_t bytes) -> void* {
        PinnedBuffer buf = pin_ok ? PinnedBuffer::acquire(cuda_host_pinned_allocator(), bytes)
                                  : PinnedBuffer();
        void* p = buf.data();
        if (p)
            ctx.host_pinned_allocs.push_back(std::move(buf));
        return p;
    };
    return upload_pass1_keeping_host(model, &dequant_gpu_supported, pin, [&](TransformerLayer& L, int i) {
        return upload_layer_attention_weights(L, i, ctx) && upload_layer_ffn_weights(L, i, ctx) &&
               upload_layer_ssm_weights(L, i, ctx);
    });
}

#undef UPLOAD_OR_FAIL
#undef UPLOAD_OR_FAIL_RAW
#undef UPLOAD_UNQUANT_OR_FAIL

}  // namespace imp::wupload::detail
