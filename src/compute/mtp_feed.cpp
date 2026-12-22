// Batched feed of the dense MTP head: prefill rows of one slot (mtp_feed_batch) and one row per slot of a
// batched verify (mtp_feed_rows_multislot[_dev]).
#include "compute/mtp_forward.h"
#include "compute/mtp_forward_internal.h"
#include "compute/activation.h"  // swiglu
#include "compute/embedding.h"   // embedding_lookup
#include "compute/gemm.h"
#include "compute/layernorm.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <utility>

namespace imp {

namespace {

// Dense-MLP + attention + KV cache only: mirror of the alloc-time gate.
bool mtp_feed_dense_supported(const MtpHead& mtp, const MtpDraftWorkspace& ws) {
    const bool dense_mlp = ws.n_experts == 0 && ws.shared_d_ff > 0 &&
                           mtp.shared_expert_gate_proj.data != nullptr &&
                           mtp.shared_expert_up_proj.data != nullptr &&
                           mtp.shared_expert_down_proj.data != nullptr;
    if (!dense_mlp || ws.num_heads <= 0 || ws.num_kv_heads <= 0 || ws.head_dim <= 0)
        return false;
    return mtp.input_layernorm.data && mtp.q_proj.data && mtp.k_proj.data && mtp.v_proj.data &&
           mtp.o_proj.data && mtp.post_attention_layernorm.data;
}

// Steps 2-6 of the dense feed over n rows: pre-fc norms, concat, fc and K/V for all n; Q, attention, o_proj
// and SwiGLU MLP for the last m rows only (1 = prefill feed, only the last h_final is read).
// kv_attn() appends the n K/V rows and fills ws.d_b_attn_out for the m rows; RoPE rotates row r at rope_pos +
// r or d_rope_pos[r]. No allocation, sync or host read.
template <typename KvAttnFn>
bool mtp_feed_dense_rows(const MtpHead& mtp, MtpDraftWorkspace& ws, Tensor& emb_view, const Tensor& h_view,
                         int H, int n, int m, int rope_pos, const int* d_rope_pos, cudaStream_t stream,
                         KvAttnFn&& kv_attn) {
    const int nh = ws.num_heads;
    const int nkv = ws.num_kv_heads;
    const int hdh = ws.head_dim;
    const int dff = ws.shared_d_ff;
    int64_t nH[2] = {n, H};

    // 2 - twin pre-fc norms (emb in place, hidden into scratch)
    Tensor h_n(ws.d_b_h_norm, QType::F16, 2, nH, true);
    imp::rmsnorm(emb_view, mtp.pre_fc_norm_embedding, emb_view, 1e-6f, stream);
    imp::rmsnorm(h_view, mtp.pre_fc_norm_hidden, h_n, 1e-6f, stream);

    // 3 - row-wise concat -> d_b_fc_in [n, 2H]
    mtp_concat_rows(ws.d_b_emb, ws.d_b_h_norm, ws.d_b_fc_in, H, n, stream);

    // 4 - fc: [n, 2H] -> [n, H]
    {
        int64_t in_s[2] = {n, int64_t{2} * H};
        Tensor in_v(ws.d_b_fc_in, QType::F16, 2, in_s, true);
        Tensor out_v(ws.d_b_fc_out, QType::F16, 2, nH, true);
        mtp_body_proj(ws, 0, in_v, mtp.fc, out_v, stream);
    }

    // 5 - attention block. K/V of all n rows; Q, attention, o_proj and the MLP only for the last m rows
    // (the rows whose output is read), written in place at row offset n - m.
    const int off = n - m;
    int64_t mH[2] = {m, H};
    auto rows_at = [&](void* base, int width) {
        return static_cast<void*>(static_cast<char*>(base) +
                                  (static_cast<size_t>(off) * width * sizeof(__half)));
    };
    {
        Tensor fc_v(ws.d_b_fc_out, QType::F16, 2, nH, true);
        Tensor in_v(ws.d_b_norm, QType::F16, 2, nH, true);
        imp::rmsnorm(fc_v, mtp.input_layernorm, in_v, 1e-6f, stream);
        const int q_out = static_cast<int>(mtp.q_proj.shape[0]);
        {
            int64_t out_s[2] = {m, q_out};
            Tensor in_m(rows_at(ws.d_b_norm, H), QType::F16, 2, mH, true);
            Tensor out_v(ws.d_b_q_full, QType::F16, 2, out_s, true);
            mtp_body_proj(ws, 1, in_m, mtp.q_proj, out_v, stream);
        }
        {
            int64_t out_s[2] = {n, static_cast<int64_t>(nkv) * hdh};
            Tensor k_v(ws.d_b_k, QType::F16, 2, out_s, true);
            Tensor v_v(ws.d_b_v, QType::F16, 2, out_s, true);
            mtp_body_proj(ws, 2, in_v, mtp.k_proj, k_v, stream);
            mtp_body_proj(ws, 3, in_v, mtp.v_proj, v_v, stream);
        }
        // Q extract: per-head [q | gate] -> contiguous Q rows; one 2D copy of height m*nh.
        const size_t q_src_pitch = static_cast<size_t>(mtp.attn_output_gate ? 2 * hdh : hdh) * sizeof(__half);
        if (cudaMemcpy2DAsync(ws.d_b_q_attn, static_cast<size_t>(hdh) * sizeof(__half), ws.d_b_q_full,
                              q_src_pitch, static_cast<size_t>(hdh) * sizeof(__half),
                              static_cast<size_t>(m) * nh, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
            return false;
        if (mtp.q_norm.data) {
            int64_t q_s[2] = {static_cast<int64_t>(m) * nh, hdh};
            Tensor q_v(ws.d_b_q_attn, QType::F16, 2, q_s, true);
            imp::rmsnorm(q_v, mtp.q_norm, q_v, ws.rms_norm_eps, stream, ws.arch_norm_offset);
        }
        if (mtp.k_norm.data) {
            int64_t k_s[2] = {static_cast<int64_t>(n) * nkv, hdh};
            Tensor k_v(ws.d_b_k, QType::F16, 2, k_s, true);
            imp::rmsnorm(k_v, mtp.k_norm, k_v, ws.rms_norm_eps, stream, ws.arch_norm_offset);
        }
        if (mtp.attn_rope && ws.rope_dim > 0 &&
            ws.mrope_sec0 + ws.mrope_sec1 + ws.mrope_sec2 == ws.rope_dim / 2) {
            mtp_apply_mrope({.d_q = nullptr,
                             .n_heads = nh,
                             .d_k = ws.d_b_k,
                             .n_kv_heads = nkv,
                             .head_dim = hdh,
                             .rope_dim = ws.rope_dim,
                             .theta = ws.rope_theta,
                             .sec0 = ws.mrope_sec0,
                             .sec1 = ws.mrope_sec1,
                             .sec2 = ws.mrope_sec2,
                             .pos = rope_pos,
                             .inv_scaling = 1.0f / ws.rope_freq_scale,
                             .ext_factor = ws.yarn_ext_factor,
                             .attn_factor = ws.yarn_attn_factor,
                             .corr_dim_0 = ws.yarn_corr_dim_0,
                             .corr_dim_1 = ws.yarn_corr_dim_1,
                             .stream = stream,
                             .n_rows = n,
                             .d_row_pos = d_rope_pos});
            mtp_apply_mrope({.d_q = ws.d_b_q_attn,
                             .n_heads = nh,
                             .d_k = nullptr,
                             .n_kv_heads = nkv,
                             .head_dim = hdh,
                             .rope_dim = ws.rope_dim,
                             .theta = ws.rope_theta,
                             .sec0 = ws.mrope_sec0,
                             .sec1 = ws.mrope_sec1,
                             .sec2 = ws.mrope_sec2,
                             .pos = rope_pos + off,
                             .inv_scaling = 1.0f / ws.rope_freq_scale,
                             .ext_factor = ws.yarn_ext_factor,
                             .attn_factor = ws.yarn_attn_factor,
                             .corr_dim_0 = ws.yarn_corr_dim_0,
                             .corr_dim_1 = ws.yarn_corr_dim_1,
                             .stream = stream,
                             .n_rows = m,
                             .d_row_pos = d_rope_pos != nullptr ? d_rope_pos + off : nullptr});
        }
        std::forward<KvAttnFn>(kv_attn)();
        if (mtp.attn_output_gate)
            mtp_gate_attn_out(ws.d_b_attn_out, ws.d_b_q_full, nh, hdh, m, stream);
        // o_proj + residual into fc_out
        {
            int64_t in_s[2] = {m, static_cast<int64_t>(nh) * hdh};
            Tensor in_a(ws.d_b_attn_out, QType::F16, 2, in_s, true);
            Tensor out_v(ws.d_b_res, QType::F16, 2, mH, true);
            mtp_body_proj(ws, 4, in_a, mtp.o_proj, out_v, stream);
            mtp_add_inplace(rows_at(ws.d_b_fc_out, H), ws.d_b_res, m * H, stream);
        }
    }

    // 6 - dense SwiGLU MLP + residual (the per-pair path's 5.B dense arm), last m rows
    {
        Tensor fc_v(rows_at(ws.d_b_fc_out, H), QType::F16, 2, mH, true);
        Tensor pn_v(ws.d_b_norm, QType::F16, 2, mH, true);
        imp::rmsnorm(fc_v, mtp.post_attention_layernorm, pn_v, 1e-6f, stream);
        int64_t ff_s[2] = {m, dff};
        Tensor gate_v(ws.d_b_gate, QType::F16, 2, ff_s, true);
        Tensor up_v(ws.d_b_up, QType::F16, 2, ff_s, true);
        Tensor act_v(ws.d_b_act, QType::F16, 2, ff_s, true);
        mtp_body_proj(ws, 5, pn_v, mtp.shared_expert_gate_proj, gate_v, stream);
        mtp_body_proj(ws, 6, pn_v, mtp.shared_expert_up_proj, up_v, stream);
        imp::swiglu(gate_v, up_v, act_v, stream);
        Tensor down_v(ws.d_b_res, QType::F16, 2, mH, true);
        mtp_body_proj(ws, 7, act_v, mtp.shared_expert_down_proj, down_v, stream);
        mtp_add_inplace(rows_at(ws.d_b_fc_out, H), ws.d_b_res, m * H, stream);
    }
    return true;
}

}  // namespace

// Batched prefill feed (dense heads): same math as mtp_draft_step at M=n_rows instead of
// n_rows M=1 passes. Reading the whole head's weights once per token made prefill
// prohibitively slow; here every GEMM runs once per batch.
bool mtp_feed_batch(const int32_t* h_tokens, const void* d_hidden_rows, int n_rows, const MtpHead& mtp,
                    const Tensor& main_tok_emb, MtpDraftWorkspace& ws, int hidden_dim, cudaStream_t stream) {
    const GemmDraftPins pins;
    if (!mtp.loaded || n_rows <= 0 || n_rows > ws.feed_rows_cap)
        return false;
    if (h_tokens == nullptr || d_hidden_rows == nullptr || main_tok_emb.data == nullptr)
        return false;
    if (ws.d_k_cache == nullptr || ws.d_v_cache == nullptr || ws.max_seq_len <= 0 || n_rows > ws.max_seq_len)
        return false;
    if (mtp.layout == MtpLayout::Qwen4Exp)
        return mtp_qwen4exp_feed_rows(h_tokens, d_hidden_rows, n_rows, mtp, main_tok_emb, ws, hidden_dim,
                                      stream);
    if (!mtp_feed_dense_supported(mtp, ws))
        return false;

    const int H = hidden_dim;
    const int n = n_rows;
    const int nh = ws.num_heads;
    const int nkv = ws.num_kv_heads;
    const int hdh = ws.head_dim;
    const int base = ws.mtp_pos;

    // 1 - token ids H2D + batched embedding lookup -> d_b_emb [n, H]
    if (cudaMemcpyAsync(ws.d_feed_tokens, h_tokens, static_cast<size_t>(n) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return false;
    int64_t nH[2] = {n, H};
    Tensor emb_view(ws.d_b_emb, QType::F16, 2, nH, /*on_device=*/true);
    imp::embedding_lookup(main_tok_emb, ws.d_feed_tokens, n, emb_view, main_tok_emb.qtype, stream);
    Tensor h_view(const_cast<void*>(d_hidden_rows), QType::F16, 2, nH, true);

    // KV append at base..base+n, then the last row's scan (the only output mtp_feed_batch reads)
    auto kv_attn = [&] {
        mtp_kv_append_rows(ws, ws.d_b_k, ws.d_b_v, n, stream);
        mtp_attn_scan(ws.d_b_q_attn, ws.d_k_cache, ws.d_v_cache, ws.d_b_attn_out, /*base_ctx=*/base + n - 1,
                      1, nh, nkv, hdh, stream, ws.d_scan_part, ws.max_seq_len, mtp_active_hi(ws));
    };
    if (!mtp_feed_dense_rows(mtp, ws, emb_view, h_view, H, n, /*m=*/1, /*rope_pos=*/base,
                             /*d_rope_pos=*/nullptr, stream, kv_attn))
        return false;

    // 7 - final_norm of the LAST row -> ws.d_h_final, mirroring what the
    // per-pair loop leaves behind (the chain reads it when it continues).
    {
        int64_t one[2] = {1, H};
        Tensor last(static_cast<char*>(ws.d_b_fc_out) + (static_cast<size_t>(n - 1) * H * sizeof(__half)),
                    QType::F16, 2, one, true);
        Tensor h_final(ws.d_h_final, QType::F16, 2, one, true);
        imp::rmsnorm(last, mtp.final_norm, h_final, 1e-6f, stream);
    }

    ws.mtp_pos = base + n;
    return true;
}

namespace {
bool mtp_feed_multislot_ready(const MtpHead& mtp, const MtpDraftWorkspace& ws, int n_rows,
                              const void* d_hidden_all, const Tensor& main_tok_emb) {
    if (!mtp.loaded || n_rows <= 0 || n_rows > ws.feed_rows_cap || d_hidden_all == nullptr ||
        main_tok_emb.data == nullptr || !mtp_feed_dense_supported(mtp, ws))
        return false;
    return ws.d_k_cache_base != nullptr && ws.d_v_cache_base != nullptr && ws.d_row_slots != nullptr &&
           ws.d_b_gather != nullptr && ws.d_b_h_final != nullptr;
}
}  // namespace

bool mtp_feed_rows_multislot(const MtpFeedRowsArgs& a) {
    const GemmDraftPins pins;
    const auto& [h_tokens, d_hidden_all, h_src_rows, n_rows, h_slots, h_pos, mtp_p, emb_p, ws_p, hidden_dim,
                 stream, post_norm, post_norm_eps, post_norm_offset] = a;
    const MtpHead& mtp = *mtp_p;
    const Tensor& main_tok_emb = *emb_p;
    MtpDraftWorkspace& ws = *ws_p;
    int max_pos = 0;
    if (h_tokens == nullptr || h_src_rows == nullptr || h_slots == nullptr || h_pos == nullptr ||
        !mtp_feed_multislot_ready(mtp, ws, n_rows, d_hidden_all, main_tok_emb) ||
        !mtp_feed_tables_valid(ws, h_slots, h_pos, n_rows, &max_pos) ||
        !mtp_commit_slots(ws, h_slots, n_rows))
        return false;
    const size_t bytes = static_cast<size_t>(n_rows) * sizeof(int);
    if (cudaMemcpyAsync(ws.d_feed_tokens, h_tokens, bytes, cudaMemcpyDefault, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_row_slots, h_slots, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_row_pos, h_pos, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_row_src, h_src_rows, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return false;
    return mtp_feed_rows_multislot_dev({.d_tokens = ws.d_feed_tokens,
                                        .d_hidden_all = d_hidden_all,
                                        .d_src_rows = ws.d_row_src,
                                        .n_rows = n_rows,
                                        .d_slots = ws.d_row_slots,
                                        .d_pos = ws.d_row_pos,
                                        .max_pos = max_pos,
                                        .mtp = mtp_p,
                                        .main_tok_emb = emb_p,
                                        .ws = ws_p,
                                        .hidden_dim = hidden_dim,
                                        .stream = stream,
                                        .post_norm = post_norm,
                                        .post_norm_eps = post_norm_eps,
                                        .post_norm_offset = post_norm_offset});
}

bool mtp_feed_rows_multislot_dev(const MtpFeedRowsDevArgs& a) {
    const GemmDraftPins pins;
    const auto& [d_tokens, d_hidden_all, d_src_rows, n_rows, d_slots, d_pos, max_pos, mtp_p, emb_p, ws_p,
                 hidden_dim, stream, post_norm, post_norm_eps, post_norm_offset] = a;
    const MtpHead& mtp = *mtp_p;
    const Tensor& main_tok_emb = *emb_p;
    MtpDraftWorkspace& ws = *ws_p;
    if (d_tokens == nullptr || d_src_rows == nullptr || d_slots == nullptr || d_pos == nullptr ||
        !mtp_feed_multislot_ready(mtp, ws, n_rows, d_hidden_all, main_tok_emb))
        return false;
    const int H = hidden_dim;
    const int n = n_rows;
    const int nh = ws.num_heads;
    const int nkv = ws.num_kv_heads;
    const int hdh = ws.head_dim;

    // 1 - gather the hidden rows, batched embedding lookup
    mtp_gather_rows(d_hidden_all, d_src_rows, ws.d_b_gather, H, n, stream);
    int64_t nH[2] = {n, H};
    Tensor emb_view(ws.d_b_emb, QType::F16, 2, nH, /*on_device=*/true);
    imp::embedding_lookup(main_tok_emb, d_tokens, n, emb_view, main_tok_emb.qtype, stream);

    // Target's final norm on the gathered rows when asked, before the pre-fc norms
    Tensor h_view(ws.d_b_gather, QType::F16, 2, nH, true);
    if (post_norm != nullptr && post_norm->data != nullptr)
        imp::rmsnorm(h_view, *post_norm, h_view, post_norm_eps, stream, post_norm_offset);

    // KV append and scan at per-row slot and position
    auto kv_attn = [&] {
        mtp_kv_append_slot_rows(ws, d_slots, d_pos, n, stream);
        mtp_attn_scan_slots({.q = ws.d_b_q_attn,
                             .k_base = ws.d_k_cache_base,
                             .v_base = ws.d_v_cache_base,
                             .out = ws.d_b_attn_out,
                             .d_slots = d_slots,
                             .d_pos = d_pos,
                             .slot_elems = static_cast<int64_t>(ws.kv_slot_elems),
                             .max_pos = max_pos,
                             .n_rows = n,
                             .num_heads = nh,
                             .num_kv_heads = nkv,
                             .head_dim = hdh,
                             .stream = stream,
                             .ring = ws.max_seq_len,
                             .d_hi = ws.d_slot_hi,
                             .split_part = ws.d_scan_part});
    };
    if (!mtp_feed_dense_rows(mtp, ws, emb_view, h_view, H, n, /*m=*/n, /*rope_pos=*/0, d_pos, stream,
                             kv_attn))
        return false;

    // 7 - final_norm of every row (the chain input / LM head input per row)
    {
        Tensor fc_v(ws.d_b_fc_out, QType::F16, 2, nH, true);
        Tensor hf_v(ws.d_b_h_final, QType::F16, 2, nH, true);
        imp::rmsnorm(fc_v, mtp.final_norm, hf_v, 1e-6f, stream);
    }
    return true;
}

}  // namespace imp
