// One MTP draft step (mtp_draft_step): fusion of token embedding and hidden row, attention, MLP / MoE,
// LM head and argmax. Kernels: mtp_kernels.cu.
#include "compute/mtp_forward.h"
#include "compute/mtp_forward_internal.h"
#include "compute/mtp_draft_rows.h"
#include "compute/rowwise_topm.h"  // rowwise_top2_probe (diagnostics.mtp_alt_probe)
#include "compute/activation.h"    // swiglu, shared_expert_gate_scale
#include "compute/embedding.h"     // embedding_lookup (handles quantized tables)
#include "compute/gemm.h"
#include "compute/layernorm.h"
#include "compute/moe_routing.h"
#include "compute/rope.h"  // qknorm_rope_fused
#include "compute/ssm.h"   // relu_sqr_inplace
#include "core/logging.h"
#include "memory/device_alloc_all.h"
#include "memory/device_owned.h"
#include "quant/nvfp4_gemm.h"  // gemv_nvfp4_kpar_fp32 (NVFP4 chain lm_head)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>

namespace imp {

// Body weight w (mtp_body_weights order) applied to `in`: the NVFP4 copy at <= 32 rows, else FP16 gemm.
void mtp_body_proj(const MtpDraftWorkspace& ws, int w, const Tensor& in, const Tensor& W, Tensor& out,
                   cudaStream_t stream) {
    const int rows = static_cast<int>(in.shape[0]);
    if (ws.nv_p[w] != nullptr && (rows == 1 || (rows <= 32 && ws.d_nv_ws != nullptr))) {
        NvFP4QuantResult nv;
        nv.packed_data = const_cast<void*>(ws.nv_p[w]);
        nv.micro_scales = const_cast<void*>(ws.nv_m[w]);
        nv.tensor_scale = ws.nv_ts[w];
        nv.N = W.shape[0];
        nv.K = W.shape[1];
        const auto* x = static_cast<const half*>(in.data);
        auto* y = static_cast<half*>(out.data);
        if (rows == 1) {
            gemv_nvfp4_kpar(nv, x, y, static_cast<int>(nv.N), static_cast<int>(nv.K), stream);
            return;
        }
        if (gemm_nvfp4_smallm(nv, x, y, rows, static_cast<int>(nv.N), static_cast<int>(nv.K), ws.d_nv_ws,
                              stream))
            return;
    }
    imp::gemm(in, W, out, 1.0f, 0.0f, stream);
}

// ---------------------------------------------------------------------------
// Draft step
// ---------------------------------------------------------------------------
// Gated one-row attention over the MTP KV cache: ws.d_input_norm -> ws.d_attn_residual (o_proj
// output), appends this row's K/V at ws.mtp_pos and advances it. Shared by every layout.
bool mtp_attention_row(const MtpHead& mtp, MtpDraftWorkspace& ws, int hidden_dim, cudaStream_t stream) {
    const int hd = hidden_dim;
    const int nh = ws.num_heads;
    const int nkv = ws.num_kv_heads;
    const int hdh = ws.head_dim;
    // 5.A.2 — Q (full, including gate): q_proj @ d_input_norm → [2 * nh * hdh]
    {
        int64_t in_shape[2] = {1, hd};
        int64_t out_shape[2] = {1, int64_t{2} * nh * hdh};
        Tensor in_view(ws.d_input_norm, QType::F16, 2, in_shape, true);
        Tensor out_view(ws.d_q_full, QType::F16, 2, out_shape, true);
        mtp_body_proj(ws, 1, in_view, mtp.q_proj, out_view, stream);
    }
    // 5.A.3 — K, V: k_proj/v_proj @ d_input_norm → [nkv * hdh] each
    if (ws.d_k_proj && nkv > 0) {
        int64_t in_shape[2] = {1, hd};
        int64_t out_shape[2] = {1, static_cast<int64_t>(nkv) * hdh};
        Tensor in_view(ws.d_input_norm, QType::F16, 2, in_shape, true);
        Tensor out_view(ws.d_k_proj, QType::F16, 2, out_shape, true);
        mtp_body_proj(ws, 2, in_view, mtp.k_proj, out_view, stream);
    }
    if (ws.d_v_proj && nkv > 0) {
        int64_t in_shape[2] = {1, hd};
        int64_t out_shape[2] = {1, static_cast<int64_t>(nkv) * hdh};
        Tensor in_view(ws.d_input_norm, QType::F16, 2, in_shape, true);
        Tensor out_view(ws.d_v_proj, QType::F16, 2, out_shape, true);
        mtp_body_proj(ws, 3, in_view, mtp.v_proj, out_view, stream);
    }

    // Attention path: with a KV ring present, extract Q per-head, apply fused qk-norm+RoPE,
    // append rotated K+V at mtp_pos, run softmax attention over its window (mtp_ring_lo),
    // apply silu(gate). Else fall back to the M=1 broadcast MVP.
    bool use_kv_scan = (ws.d_k_cache != nullptr && ws.d_v_cache != nullptr && ws.max_seq_len > 0);
    if (use_kv_scan) {
        // Extract Q (no gate) from q_full[h,0..head_dim). Layout per head: [q(head_dim),
        // gate(head_dim)] when attn_output_gate=True (Qwen3.6). Nemotron has no gate half:
        // its q_full is already contiguous Q, so this strided copy must not run for it.
        const size_t q_src_pitch = static_cast<size_t>(mtp.attn_output_gate ? 2 * hdh : hdh) * sizeof(__half);
        if (cudaMemcpy2DAsync(
                /*dst=*/ws.d_q_attn,
                /*dpitch=*/static_cast<size_t>(hdh) * sizeof(__half),
                /*src=*/ws.d_q_full,
                /*spitch=*/q_src_pitch,
                /*width=*/static_cast<size_t>(hdh) * sizeof(__half),
                /*height=*/static_cast<size_t>(nh), cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
            return false;  // before mtp_pos advances: the position is not consumed
        // Per-head RMSNorm on Q and K (Qwen3-style): reshape to [n_heads,head_dim], apply
        // rmsnorm with arch_norm_offset for Qwen3.5/3.6's gamma=1+W convention.
        // Independent of RoPE.
        if (mtp.q_norm.data) {
            int64_t q_shape[2] = {nh, hdh};
            Tensor q_view(ws.d_q_attn, QType::F16, 2, q_shape, /*on_device=*/true);
            imp::rmsnorm(q_view, mtp.q_norm, q_view, ws.rms_norm_eps, stream, ws.arch_norm_offset);
        }
        if (mtp.k_norm.data) {
            int64_t k_shape[2] = {nkv, hdh};
            Tensor k_view(ws.d_k_proj, QType::F16, 2, k_shape, /*on_device=*/true);
            imp::rmsnorm(k_view, mtp.k_norm, k_view, ws.rms_norm_eps, stream, ws.arch_norm_offset);
        }
        // mrope-aware Q/K rotation; text-only tokens reduce all 3 mrope positions to mtp_pos
        // (standard partial-rope). NeoX pairing only.
        // Skipped on NoPE heads (Nemotron-H): main-model attention carries no position either
        // (Mamba layers do); rotating here would put the draft in a different frame, costing
        // accept rate, not correctness.
        if (mtp.attn_rope && ws.rope_dim > 0 &&
            ws.mrope_sec0 + ws.mrope_sec1 + ws.mrope_sec2 == ws.rope_dim / 2) {
            // RoPE-scaling params mirrored from the main forward (issue #897):
            // inv_scaling = 1/freq_scale; ext_factor>0 → YaRN. Defaults leave
            // the base (unscaled) rope unchanged. Text-only → single position.
            mtp_apply_mrope({.d_q = ws.d_q_attn,
                             .n_heads = nh,
                             .d_k = ws.d_k_proj,
                             .n_kv_heads = nkv,
                             .head_dim = hdh,
                             .rope_dim = ws.rope_dim,
                             .theta = ws.rope_theta,
                             .sec0 = ws.mrope_sec0,
                             .sec1 = ws.mrope_sec1,
                             .sec2 = ws.mrope_sec2,
                             .pos = ws.mtp_pos,
                             .inv_scaling = 1.0f / ws.rope_freq_scale,
                             .ext_factor = ws.yarn_ext_factor,
                             .attn_factor = ws.yarn_attn_factor,
                             .corr_dim_0 = ws.yarn_corr_dim_0,
                             .corr_dim_1 = ws.yarn_corr_dim_1,
                             .stream = stream});
        }
        const int pos = ws.mtp_pos;
        mtp_kv_append_rows(ws, ws.d_k_proj, ws.d_v_proj, 1, stream);  // 5.A.4.a - k_step, v_step at pos
        // Softmax attention scan over [0,pos+1); scores in dynamic smem (opted in at workspace allocate).
        mtp_attn_scan(ws.d_q_attn, ws.d_k_cache, ws.d_v_cache, ws.d_attn_out, /*base_ctx=*/pos, 1, nh, nkv,
                      hdh, stream, ws.d_scan_part, ws.max_seq_len, mtp_active_hi(ws));
        // 5.A.4.c — sigmoid(gate) * attn_out (in-place). Only when the head
        // actually has a gate half; without one this would multiply the
        // output by a sigmoid of Q itself.
        if (mtp.attn_output_gate) {
            mtp_gate_attn_out(ws.d_attn_out, ws.d_q_full, nh, hdh, /*n_rows=*/1, stream);
        }
        ws.mtp_pos = pos + 1;
    } else if (mtp.attn_output_gate) {
        // MVP fallback: sigmoid(gate) * V_broadcast
        mtp_gated_v_broadcast(ws.d_q_full, ws.d_v_proj, ws.d_attn_out, nh, nkv, hdh, stream);
    } else {
        // Same fallback without a gate: softmax over one token is identity,
        // so attn_out[h] is just V broadcast across the GQA group.
        const int group = (nkv > 0) ? (nh / nkv) : 1;
        for (int h = 0; h < nh; ++h) {
            const int kv = (group > 0) ? (h / group) : 0;
            if (cudaMemcpyAsync(static_cast<__half*>(ws.d_attn_out) + (static_cast<size_t>(h) * hdh),
                                static_cast<const __half*>(ws.d_v_proj) + (static_cast<size_t>(kv) * hdh),
                                static_cast<size_t>(hdh) * sizeof(__half), cudaMemcpyDeviceToDevice,
                                stream) != cudaSuccess)
                return false;
        }
    }
    // 5.A.5 — o_proj @ d_attn_out → d_attn_residual
    {
        int64_t in_shape[2] = {1, static_cast<int64_t>(nh) * hdh};
        int64_t out_shape[2] = {1, hd};
        Tensor in_view(ws.d_attn_out, QType::F16, 2, in_shape, true);
        Tensor out_view(ws.d_attn_residual, QType::F16, 2, out_shape, true);
        mtp_body_proj(ws, 4, in_view, mtp.o_proj, out_view, stream);
    }
    return true;
}

// GGUF lm_head types gemv_dp4a_fp32_batched serves (Q8_0 is its default arm).
static bool mtp_dp4a_lm_head(QType q) {
    switch (q) {
        case QType::Q8_0:
        case QType::Q6_K:
        case QType::Q5_K:
        case QType::Q4_K:
        case QType::Q4_0:
        case QType::Q3_K:
        case QType::Q2_K:
        case QType::IQ4_NL:
        case QType::IQ4_XS:
        case QType::IQ3_S:
            return true;
        default:
            return false;
    }
}

// lm_head GEMV of ws.d_h_final: FP8 / NVFP4 / GGUF dp4a -> d_logits_f32, FP16 / BF16 -> d_logits.
// False (ERROR logged) when the FP8 GEMV refuses its shape or the head has no route: the logits were never
// written. A Q6_K head without an NVFP4 cache entry went to gemm(), which refused it, and the argmax of the
// stale logits fed an out-of-range token to the next draft (illegal address, Qwen3.8-27B-UD-Q4_K_M).
static bool mtp_lm_head_logits(MtpDraftWorkspace& ws, const Tensor& main_lm_head, int hidden_dim,
                               int vocab_size, cudaStream_t stream, const NvFP4QuantResult* lm_head_nvfp4,
                               const void* lm_head_fp8, const float* lm_head_fp8_scales, bool& f32_lm) {
    const bool fp8_lm = lm_head_fp8 != nullptr && lm_head_fp8_scales != nullptr && ws.d_logits_f32 != nullptr;
    const bool nvfp4_lm = !fp8_lm && lm_head_nvfp4 != nullptr && ws.d_logits_f32 != nullptr;
    const bool dp4a_lm = !fp8_lm && !nvfp4_lm && ws.d_logits_f32 != nullptr && ws.d_q8_1 != nullptr &&
                         hidden_dim % 32 == 0 && mtp_dp4a_lm_head(main_lm_head.qtype);
    f32_lm = fp8_lm || nvfp4_lm || dp4a_lm;
    if (fp8_lm) {
        if (gemv_fp8_rowscale_fp32(lm_head_fp8, lm_head_fp8_scales, static_cast<const half*>(ws.d_h_final),
                                   static_cast<float*>(ws.d_logits_f32), vocab_size, hidden_dim, 1, stream))
            return true;
        IMP_LOG_ERROR("mtp: FP8 lm_head GEMV refused its shape (vocab=%d hidden=%d)", vocab_size, hidden_dim);
        return false;
    }
    if (nvfp4_lm) {
        gemv_nvfp4_kpar_fp32(*lm_head_nvfp4, static_cast<const half*>(ws.d_h_final),
                             static_cast<float*>(ws.d_logits_f32), vocab_size, hidden_dim, stream);
        return true;
    }
    if (dp4a_lm) {
        auto* q8 = static_cast<block_q8_1*>(ws.d_q8_1);
        auto* d8 = static_cast<float*>(ws.d_d8);
        quantize_fp16_to_q8_1(static_cast<const half*>(ws.d_h_final), q8, d8, hidden_dim, stream);
        gemv_dp4a_fp32_batched(main_lm_head.qtype, main_lm_head.data, q8, d8,
                               static_cast<float*>(ws.d_logits_f32), vocab_size, hidden_dim, 1,
                               hidden_dim / 32, stream);
        return true;
    }
    if (main_lm_head.qtype != QType::F16 && main_lm_head.qtype != QType::BF16) {
        IMP_LOG_ERROR("mtp: lm_head %s has no draft GEMV (no NVFP4 / FP8 form, no dp4a kernel)",
                      qtype_name(main_lm_head.qtype));
        return false;
    }
    int64_t h_final_shape[2] = {1, hidden_dim};
    int64_t logits_shape[2] = {1, vocab_size};
    Tensor h_final_view(ws.d_h_final, QType::F16, 2, h_final_shape, true);
    Tensor logits_view(ws.d_logits, QType::F16, 2, logits_shape, true);
    imp::gemm(h_final_view, main_lm_head, logits_view, 1.0f, 0.0f, stream);
    return true;
}

// Logits of ws.d_h_final, then argmax into the caller's slot (see mtp_draft_step).
bool mtp_emit_token(MtpDraftWorkspace& ws, const Tensor& main_lm_head, int hidden_dim, int vocab_size,
                    int* out_token_id, cudaStream_t stream, const NvFP4QuantResult* lm_head_nvfp4,
                    int32_t* d_out_token, const void* lm_head_fp8, const float* lm_head_fp8_scales,
                    int32_t* d_top2) {
    const GemmDraftPins pins;
    // Feed-only step (prefill / verify catch-up): the KV append above is the
    // whole point — skip the lm_head GEMV, argmax and stream sync.
    if (out_token_id == nullptr && d_out_token == nullptr)
        return true;

    // logits = lm_head @ h_final. Prefer the NVFP4 decode-cache view of lm_head when
    // available: full-vocab weight read dominates per-draft cost (~2.5 GB FP16 on Qwen3.6's
    // 248k vocab); NVFP4 reads ~4x less. Draft-only precision; verification stays lossless.
    // FP8 head (gemm.nvfp4_lm_head=fp8) first: its source head may be freed after load.
    // An NVFP4 draft copy over a head prefix (speculative.mtp_draft_vocab) scores rows [0, N) only.
    if (lm_head_nvfp4 != nullptr && lm_head_nvfp4->N > 0 && ws.d_logits_f32 != nullptr &&
        (lm_head_fp8 == nullptr || lm_head_fp8_scales == nullptr))
        vocab_size = mtp_draft_pass_rows(vocab_size, lm_head_nvfp4->N, /*fp8=*/false, /*draft_vocab=*/0);
    bool f32_lm = false;
    if (!mtp_lm_head_logits(ws, main_lm_head, hidden_dim, vocab_size, stream, lm_head_nvfp4, lm_head_fp8,
                            lm_head_fp8_scales, f32_lm))
        return false;
    rowwise_top2_probe(f32_lm ? static_cast<const float*>(ws.d_logits_f32) : nullptr, 1, vocab_size, d_top2,
                       0, stream);

    // argmax straight into caller's device slot: no D2H, no sync (caller drains in one copy).
    if (d_out_token != nullptr) {
        mtp_argmax_logits(ws, f32_lm, vocab_size, d_out_token, stream);
        return true;
    }

    // Step 8: argmax -> device int -> D2H.
    // Host path: persistent argmax scratch (ws.d_argmax) — a per-draft
    // cudaMallocAsync/cudaFreeAsync pair costs host time on the chain.
    int* d_idx = ws.d_argmax;
    DeviceOwned<int> idx_own;  // holds the per-call scratch only (no ws.d_argmax)
    if (d_idx == nullptr) {
        if (device_alloc_all_async(stream, dev_req(d_idx, sizeof(int))) != cudaSuccess) {
            IMP_LOG_ERROR("mtp_draft_step: argmax scratch alloc failed");
            return false;
        }
        idx_own.adopt_async(d_idx, sizeof(int), stream);
    }
    mtp_argmax_logits(ws, f32_lm, vocab_size, d_idx, stream);
    if (cudaMemcpyAsync(out_token_id, d_idx, sizeof(int), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        idx_own.reset();
        return false;
    }
    idx_own.reset();
    return cudaStreamSynchronize(stream) == cudaSuccess;  // false: *out_token_id not valid
}

// Attention sub-block gate of mtp_draft_step; Qwen4Exp runs its own layer.
static bool mtp_has_attention(const MtpHead& mtp, const MtpDraftWorkspace& ws) {
    return mtp.layout != MtpLayout::Qwen4Exp && ws.num_heads > 0 && ws.head_dim > 0 &&
           mtp.input_layernorm.data && mtp.q_proj.data && mtp.k_proj.data && mtp.v_proj.data &&
           mtp.o_proj.data;
}

// mtp_attention_row offsets d_v_proj per KV head; num_kv_heads == 0 leaves it unallocated (#2288).
static bool mtp_attention_v_missing(const MtpHead& mtp, const MtpDraftWorkspace& ws) {
    return mtp_has_attention(mtp, ws) && (ws.num_kv_heads <= 0 || ws.d_v_proj == nullptr);
}

// First failure wins (#2211).
static void keep_first(cudaError_t& first, cudaError_t err) {
    if (first == cudaSuccess)
        first = err;
}

bool mtp_draft_step(const MtpDraftStepArgs& a) {
    const GemmDraftPins pins;
    const auto& [prev_token_id, d_h_prev, mtp_p, main_tok_emb_p, main_lm_head_p, ws_p, hidden_dim, vocab_size,
                 out_token_id, stream, lm_head_nvfp4, d_prev_token, d_out_token, lm_head_fp8,
                 lm_head_fp8_scales, d_top2] = a;
    const MtpHead& mtp = *mtp_p;
    const Tensor& main_tok_emb = *main_tok_emb_p;
    const Tensor& main_lm_head = *main_lm_head_p;
    MtpDraftWorkspace& ws = *ws_p;
    if (!mtp.loaded) {
        IMP_LOG_ERROR("mtp_draft_step: MTP head not loaded");
        return false;
    }
    if (!d_h_prev)
        return false;  // out_token_id == nullptr → feed-only step
    if (!ws.d_emb_norm || !ws.d_h_norm || !ws.d_fc_in || !ws.d_fc_out || !ws.d_h_final || !ws.d_logits) {
        IMP_LOG_ERROR("mtp_draft_step: workspace not allocated");
        return false;
    }
    if (main_tok_emb.data == nullptr || main_lm_head.data == nullptr) {
        IMP_LOG_ERROR("mtp_draft_step: main embedding or lm_head not on GPU");
        return false;
    }
    if (d_prev_token == nullptr && (prev_token_id < 0 || prev_token_id >= vocab_size)) {
        IMP_LOG_ERROR("mtp_draft_step: token_id %d out of range [0,%d)", prev_token_id, vocab_size);
        return false;
    }
    if (mtp_attention_v_missing(mtp, ws)) {
        IMP_LOG_ERROR("mtp_draft_step: attention weights without a V projection buffer (num_kv_heads=%d)",
                      ws.num_kv_heads);
        return false;
    }

    // CRITICAL: main model's embedding table is NVFP4-quantized on Qwen3.6-NVFP4 (lm_head
    // is the only ignored module); reading raw FP16 yields the same bit pattern for every
    // token, locking MTP to one prediction. imp::embedding_lookup dispatches by qtype.
    if (d_prev_token != nullptr) {
        // Device-chain input: the previous step's argmax already lives on
        // device — no upload, no scratch.
        int64_t out_shape[2] = {1, hidden_dim};
        Tensor out_view(ws.d_fc_in, QType::F16, 2, out_shape, /*on_device=*/true);
        imp::embedding_lookup(main_tok_emb, d_prev_token, /*n_tokens=*/1, out_view, main_tok_emb.qtype,
                              stream);
    } else {
        // Upload prev_token_id to the workspace's persistent token-id slot for embedding_lookup's
        // dispatch signature (graph-friendly _from_device overload also exists).
        // Persistent (not per-step): see ws.d_tok in the header; allocated once by mtp_workspace_allocate.
        if (ws.d_tok == nullptr) {
            IMP_LOG_ERROR("mtp_draft_step: token-id scratch not allocated");
            return false;
        }
        int32_t h_tok = static_cast<int32_t>(prev_token_id);
        if (cudaMemcpyAsync(ws.d_tok, &h_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return false;
        int64_t out_shape[2] = {1, hidden_dim};
        Tensor out_view(ws.d_fc_in, QType::F16, 2, out_shape, /*on_device=*/true);
        imp::embedding_lookup(main_tok_emb, ws.d_tok, /*n_tokens=*/1, out_view, main_tok_emb.qtype, stream);
    }

    // Qwen4Exp: hyper-connection layer (compute/mtp_forward_qwen4exp.cu) on the embedding in d_fc_in.
    if (mtp.layout == MtpLayout::Qwen4Exp) {
        if (!mtp_qwen4exp_layer(d_h_prev, mtp, ws, hidden_dim, stream))
            return false;
        return mtp_emit_token(ws, main_lm_head, hidden_dim, vocab_size, out_token_id, stream, lm_head_nvfp4,
                              d_out_token, lm_head_fp8, lm_head_fp8_scales, d_top2);
    }
    cudaError_t copy_err = cudaSuccess;  // first failed D2D copy below; checked before emitting a token

    // emb_norm = RMSNorm(emb, pre_fc_norm_embedding). imp::rmsnorm reads shape[0]=rows,
    // shape[1]=d_model and early-returns when d_model==0; a 1D [hidden_dim] tensor would be
    // misread as rows=hidden_dim, d_model=0 (no-op, uninitialized output). MUST use [1,hidden_dim].
    int64_t shape_2d[2] = {1, hidden_dim};
    Tensor emb_view(ws.d_fc_in, QType::F16, 2, shape_2d, /*on_device=*/true);
    Tensor h_view(const_cast<void*>(d_h_prev), QType::F16, 2, shape_2d, true);
    Tensor emb_n(ws.d_emb_norm, QType::F16, 2, shape_2d, true);
    Tensor h_n(ws.d_h_norm, QType::F16, 2, shape_2d, true);
    imp::rmsnorm(emb_view, mtp.pre_fc_norm_embedding, emb_n, 1e-6f, stream);
    imp::rmsnorm(h_view, mtp.pre_fc_norm_hidden, h_n, 1e-6f, stream);

    // Step 3: concat(emb_n, h_n) into d_fc_in (overwrites the temp emb storage).
    mtp_concat_rows(ws.d_emb_norm, ws.d_h_norm, ws.d_fc_in, hidden_dim, /*n_rows=*/1, stream);

    // Step 4: fc_out = fc @ fc_in  ([hidden_dim, 2*hidden_dim] x [2*hidden_dim] = [hidden_dim])
    {
        int64_t fc_in_shape[2] = {1, int64_t{2} * hidden_dim};
        int64_t fc_out_shape[2] = {1, hidden_dim};
        Tensor fc_in_view(ws.d_fc_in, QType::F16, 2, fc_in_shape, true);
        Tensor fc_out_view(ws.d_fc_out, QType::F16, 2, fc_out_shape, true);
        mtp_body_proj(ws, 0, fc_in_view, mtp.fc, fc_out_view, stream);
    }

    // Attention (Qwen3.6 MTP attn_output_gate=True, vllm Qwen3NextAttention): q_proj ->
    // [num_heads,2*head_dim] split per-head into (q,gate); GQA attention -> out[h], then
    // out *= sigmoid(gate) before o_proj. M=1 MVP (no MTP KV history): softmax over one token
    // is identity, so attn_out[h]=V[h//GQA_group] (broadcast); K computed but unused.
    if (mtp_has_attention(mtp, ws)) {
        const int hd = hidden_dim;

        // 5.A.1 — input_layernorm(fc_out) → d_input_norm
        {
            int64_t hd1[2] = {1, hd};
            Tensor fc_out_view(ws.d_fc_out, QType::F16, 2, hd1, true);
            Tensor in_view(ws.d_input_norm, QType::F16, 2, hd1, true);
            imp::rmsnorm(fc_out_view, mtp.input_layernorm, in_view, 1e-6f, stream);
        }
        if (!mtp_attention_row(mtp, ws, hidden_dim, stream))  // 5.A.2 - 5.A.5
            return false;
        // 5.A.6 — residual: fc_out += attn_residual
        mtp_add_inplace(ws.d_fc_out, ws.d_attn_residual, hd, stream);
    }

    // MLP block, two checkpoint variants: MoE (Qwen3.6-35B sidecar) 256-expert top-8 +
    // shared expert with sigmoid gating; Dense (Qwen3.6-27B embedded head) plain SwiGLU MLP
    // loaded onto shared_expert fields, no router/gate, runs as residual+shared path only.
    const bool mtp_has_moe = ws.n_experts > 0 && ws.top_k > 0 && ws.expert_d_ff > 0 &&
                             mtp.router.data != nullptr;
    const bool mtp_has_dense_mlp = !mtp_has_moe && ws.shared_d_ff > 0 &&
                                   mtp.shared_expert_gate_proj.data != nullptr &&
                                   mtp.shared_expert_up_proj.data != nullptr &&
                                   mtp.shared_expert_down_proj.data != nullptr;
    if (mtp_has_moe || mtp_has_dense_mlp) {
        const int hd = hidden_dim;
        const int d_ff_e = ws.expert_d_ff;
        const int d_ff_s = ws.shared_d_ff;
        const int top_k = ws.top_k;
        const int ne = ws.n_experts;

        // 5.B.1 — post_attention_layernorm(fc_out) → d_post_norm
        {
            int64_t hd1[2] = {1, hd};
            Tensor fc_out_view(ws.d_fc_out, QType::F16, 2, hd1, true);
            Tensor pn_view(ws.d_post_norm, QType::F16, 2, hd1, true);
            imp::rmsnorm(fc_out_view, mtp.post_attention_layernorm, pn_view, 1e-6f, stream);
        }

        if (mtp_has_moe) {
            // 5.B.2 — Router + top-k. moe_gate_topk_fused: router @ post_norm,
            //         softmax, top-k. Writes into ws.routing_buf.
            MoeRoutingResult routing{};
            // Nemotron adds a DeepSeek-style additive bias to the router logits
            // before top-k (`e_score_correction_bias`). Null on the Qwen layout, so
            // that path is unchanged.
            imp::moe_gate_topk_fused(mtp.router.data, ws.d_post_norm, ne, hd, top_k, ws.routing_buf, routing,
                                     stream,
                                     /*use_sigmoid=*/false, /*normalize_weights=*/true,
                                     /*score_bias=*/mtp.router_score_bias.data);

            // D2H copy of expert indices+weights for host-loop per-expert GEMV dispatch.
            // Device-side path (Nemotron, experts restacked at upload): GEMV reads expert id from
            // device memory, so routing never reaches the host - the difference between a
            // capturable draft and one that stalls the pipeline per draft token via a host round trip.
            const bool device_side_experts = mtp.experts_up_stacked.data != nullptr &&
                                             mtp.experts_down_stacked.data != nullptr;
            if (device_side_experts) {
                const int32_t* d_idx = static_cast<const int32_t*>(ws.routing_buf.expert_indices);
                const size_t up_stride = static_cast<size_t>(d_ff_e) * hd;
                const size_t dn_stride = static_cast<size_t>(hd) * d_ff_e;
                // up: y[k] = W_up[e_k] @ post_norm  (shared input → x_stride 0)
                imp::gemv_f16_moe_decode(mtp.experts_up_stacked.data, d_idx,
                                         static_cast<const __half*>(ws.d_post_norm),
                                         static_cast<__half*>(ws.d_expert_gate_up), d_ff_e, hd, up_stride,
                                         /*x_stride=*/0, top_k, stream);
                // act = relu(up)^2 over all top_k slots at once.
                {
                    int64_t act_shape[2] = {top_k, d_ff_e};
                    Tensor act_t(ws.d_expert_gate_up, QType::F16, 2, act_shape, true);
                    imp::relu_sqr_inplace(act_t, stream);
                }
                // down: y[k] = W_down[e_k] @ act[k]  (per-expert input → x_stride d_ff_e)
                imp::gemv_f16_moe_decode(mtp.experts_down_stacked.data, d_idx,
                                         static_cast<const __half*>(ws.d_expert_gate_up),
                                         static_cast<__half*>(ws.d_expert_outputs), hd, d_ff_e, dn_stride,
                                         /*x_stride=*/d_ff_e, top_k, stream);
            } else {
                cudaError_t rb = cudaMemcpyAsync(ws.h_expert_indices.as<int>(), ws.routing_buf.expert_indices,
                                                 top_k * sizeof(int), cudaMemcpyDeviceToHost, stream);
                keep_first(rb, cudaMemcpyAsync(ws.h_expert_weights.as<float>(), ws.routing_buf.expert_weights,
                                               top_k * sizeof(float), cudaMemcpyDeviceToHost, stream));
                keep_first(rb, cudaStreamSynchronize(stream));
                if (rb != cudaSuccess)
                    return false;  // host expert ids not valid: no GEMV indexes by them

                // Per chosen expert: GEMV gate_up_packed[e]@post_norm, swiglu, GEMV down_packed[e]@act,
                // store to d_expert_outputs[k].
                // experts_gate_up_packed: [ne,2*d_ff_e,hd] FP16; experts_down_packed: [ne,hd,d_ff_e] FP16.
                const size_t gu_per_expert_bytes = static_cast<size_t>(2) * d_ff_e * hd * sizeof(__half);
                const size_t dn_per_expert_bytes = static_cast<size_t>(hd) * d_ff_e * sizeof(__half);

                int64_t gu_shape[2] = {int64_t{2} * d_ff_e, hd};
                int64_t dn_shape[2] = {hd, d_ff_e};

                for (int k = 0; k < top_k; ++k) {
                    int e_idx = ws.h_expert_indices.as<int>()[k];
                    if (e_idx < 0 || e_idx >= ne) {
                        IMP_LOG_WARN("mtp MoE: invalid expert index %d (top_k=%d)", e_idx, k);
                        continue;
                    }

                    // Two layouts. Qwen: one packed [ne, 2*d_ff_e, hd] stack, addressed
                    // by offset, gate+up → SwiGLU. Nemotron: per-expert 2-D tensors and
                    // no gate half at all — squared ReLU, exactly like its main FFN.
                    const bool non_gated = mtp.experts_non_gated;
                    Tensor gu_view, dn_view;
                    if (non_gated) {
                        gu_view = mtp.experts_up[static_cast<size_t>(e_idx)];
                        dn_view = mtp.experts_down[static_cast<size_t>(e_idx)];
                    } else {
                        char* gu_base = static_cast<char*>(mtp.experts_gate_up_packed.data) +
                                        (static_cast<size_t>(e_idx) * gu_per_expert_bytes);
                        char* dn_base = static_cast<char*>(mtp.experts_down_packed.data) +
                                        (static_cast<size_t>(e_idx) * dn_per_expert_bytes);
                        gu_view = Tensor(gu_base, QType::F16, 2, gu_shape, true);
                        dn_view = Tensor(dn_base, QType::F16, 2, dn_shape, true);
                    }

                    // gate_up = gu_view @ post_norm  (width 2*d_ff_e gated, d_ff_e not)
                    {
                        int64_t in_shape[2] = {1, hd};
                        int64_t out_shape[2] = {1, non_gated ? d_ff_e : 2 * d_ff_e};
                        Tensor in_view(ws.d_post_norm, QType::F16, 2, in_shape, true);
                        Tensor out_view(ws.d_expert_gate_up, QType::F16, 2, out_shape, true);
                        imp::gemm(in_view, gu_view, out_view, 1.0f, 0.0f, stream);
                    }
                    if (non_gated) {
                        // act = relu(up)^2, in place — then copied to the act buffer the
                        // down projection reads, keeping the two paths' plumbing identical.
                        int64_t act_shape[2] = {1, d_ff_e};
                        Tensor up_t(ws.d_expert_gate_up, QType::F16, 2, act_shape, true);
                        imp::relu_sqr_inplace(up_t, stream);
                        keep_first(copy_err, cudaMemcpyAsync(ws.d_expert_act, ws.d_expert_gate_up,
                                                             static_cast<size_t>(d_ff_e) * sizeof(__half),
                                                             cudaMemcpyDeviceToDevice, stream));
                    } else {
                        // swiglu: gate = first half, up = second half → act = silu(gate)*up
                        int64_t half_shape[2] = {1, d_ff_e};
                        Tensor gate_view(ws.d_expert_gate_up, QType::F16, 2, half_shape, true);
                        Tensor up_view(static_cast<char*>(ws.d_expert_gate_up) + (d_ff_e * sizeof(__half)),
                                       QType::F16, 2, half_shape, true);
                        Tensor act_view(ws.d_expert_act, QType::F16, 2, half_shape, true);
                        imp::swiglu(gate_view, up_view, act_view, stream);
                    }
                    // down = dn_view @ act → write directly into d_expert_outputs[k * hd]
                    {
                        int64_t in_shape[2] = {1, d_ff_e};
                        int64_t out_shape[2] = {1, hd};
                        Tensor in_view(ws.d_expert_act, QType::F16, 2, in_shape, true);
                        __half* out_base = static_cast<__half*>(ws.d_expert_outputs) +
                                           (static_cast<ptrdiff_t>(k) * hd);
                        Tensor out_view(out_base, QType::F16, 2, out_shape, true);
                        imp::gemm(in_view, dn_view, out_view, 1.0f, 0.0f, stream);
                    }
                }
            }  // device_side_experts ? ... : host-loop

            // 5.B.5 — Weighted sum + residual: moe_out = fc_out + Σ_k w[k]*expert_outputs[k]
            // Reads expert_weights straight from device memory, so it needs no host
            // copy either — true for both paths above.
            imp::moe_weighted_sum_residual(
                /*expert_outputs=*/ws.d_expert_outputs,
                /*expert_weights=*/ws.routing_buf.expert_weights,
                /*residual=*/ws.d_fc_out,
                /*output=*/ws.d_moe_out,
                /*d_model=*/hd,
                /*top_k=*/top_k, stream);
        } else {
            // Dense variant: no experts — the accumulator starts as the pure
            // residual and the "shared" path below IS the MLP.
            keep_first(copy_err, cudaMemcpyAsync(ws.d_moe_out, ws.d_fc_out, hd * sizeof(__half),
                                                 cudaMemcpyDeviceToDevice, stream));
        }

        // Shared expert / dense MLP: silu(gate_proj*x) * (up_proj*x), optionally scaled by
        // sigmoid(shared_expert_gate*x) (MoE checkpoints only), added to moe_out.
        // Nemotron shared expert is non-gated (up_proj+down_proj only): null gate_proj must not
        // disable it the way it does for a Qwen dense-MLP head.
        const bool shared_non_gated = mtp.experts_non_gated;
        if (d_ff_s > 0 && (mtp.shared_expert_gate_proj.data || shared_non_gated) &&
            mtp.shared_expert_up_proj.data && mtp.shared_expert_down_proj.data) {
            // shared_gate = shared_expert_gate_proj @ post_norm  → [d_ff_s]
            if (!shared_non_gated) {
                int64_t in_shape[2] = {1, hd};
                int64_t out_shape[2] = {1, d_ff_s};
                Tensor in_view(ws.d_post_norm, QType::F16, 2, in_shape, true);
                Tensor out_view(ws.d_shared_gate, QType::F16, 2, out_shape, true);
                mtp_body_proj(ws, 5, in_view, mtp.shared_expert_gate_proj, out_view, stream);
            }
            // shared_up = shared_expert_up_proj @ post_norm  → [d_ff_s]
            {
                int64_t in_shape[2] = {1, hd};
                int64_t out_shape[2] = {1, d_ff_s};
                Tensor in_view(ws.d_post_norm, QType::F16, 2, in_shape, true);
                Tensor out_view(ws.d_shared_up, QType::F16, 2, out_shape, true);
                mtp_body_proj(ws, 6, in_view, mtp.shared_expert_up_proj, out_view, stream);
            }
            // shared_act = silu(shared_gate) * shared_up, or relu(up)^2 when the
            // checkpoint has no gate half.
            {
                int64_t s_shape[2] = {1, d_ff_s};
                if (shared_non_gated) {
                    Tensor up_t(ws.d_shared_up, QType::F16, 2, s_shape, true);
                    imp::relu_sqr_inplace(up_t, stream);
                    keep_first(copy_err, cudaMemcpyAsync(ws.d_shared_act, ws.d_shared_up,
                                                         static_cast<size_t>(d_ff_s) * sizeof(__half),
                                                         cudaMemcpyDeviceToDevice, stream));
                } else {
                    Tensor gate_view(ws.d_shared_gate, QType::F16, 2, s_shape, true);
                    Tensor up_view(ws.d_shared_up, QType::F16, 2, s_shape, true);
                    Tensor act_view(ws.d_shared_act, QType::F16, 2, s_shape, true);
                    imp::swiglu(gate_view, up_view, act_view, stream);
                }
            }
            // shared_out = shared_expert_down_proj @ shared_act  → [hd]
            {
                int64_t in_shape[2] = {1, d_ff_s};
                int64_t out_shape[2] = {1, hd};
                Tensor in_view(ws.d_shared_act, QType::F16, 2, in_shape, true);
                Tensor out_view(ws.d_shared_out, QType::F16, 2, out_shape, true);
                mtp_body_proj(ws, 7, in_view, mtp.shared_expert_down_proj, out_view, stream);
            }
            // Apply sigmoid(shared_expert_gate · post_norm) scalar to shared_out
            // in-place via the existing fused kernel. MoE checkpoints only —
            // the dense-MLP variant has no gate tensor and is unscaled.
            if (mtp.shared_expert_gate.data != nullptr) {
                imp::shared_expert_gate_scale(
                    /*x_fp16=*/ws.d_post_norm,
                    /*W_fp16=*/mtp.shared_expert_gate.data,
                    /*y_fp16_inout=*/ws.d_shared_out,
                    /*n=*/1,
                    /*d_model=*/hd,
                    /*d=*/hd, stream);
            }

            // moe_out += shared_out → write back into d_fc_out for downstream
            mtp_add_inplace(ws.d_moe_out, ws.d_shared_out, hd, stream);
        }
        // Copy d_moe_out -> d_fc_out (overwrite) so downstream RMSNorm reads the post-transformer
        // hidden state; moe_weighted_sum_residual already added fc_out as residual into d_moe_out.
        keep_first(copy_err, cudaMemcpyAsync(ws.d_fc_out, ws.d_moe_out, hd * sizeof(__half),
                                             cudaMemcpyDeviceToDevice, stream));
    }
    // else: legacy reduced forward (Phase 2.1 behavior) — d_fc_out unchanged.

    // Step 6: h_final = RMSNorm(fc_out, final_norm)
    {
        int64_t hd1_shape[2] = {1, hidden_dim};
        Tensor fc_out_view(ws.d_fc_out, QType::F16, 2, hd1_shape, true);
        Tensor h_final_view(ws.d_h_final, QType::F16, 2, hd1_shape, true);
        imp::rmsnorm(fc_out_view, mtp.final_norm, h_final_view, 1e-6f, stream);
    }
    if (copy_err != cudaSuccess) {
        IMP_LOG_ERROR("mtp_draft_step: device copy failed: %s", cudaGetErrorString(copy_err));
        return false;
    }

    return mtp_emit_token(ws, main_lm_head, hidden_dim, vocab_size, out_token_id, stream, lm_head_nvfp4,
                          d_out_token, lm_head_fp8, lm_head_fp8_scales, d_top2);
}

}  // namespace imp
