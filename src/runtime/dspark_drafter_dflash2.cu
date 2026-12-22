// DFlash2 block drafter (architectures DFlash2DraftModel, e.g. RadixArk/Qwen4-35B-A3B-Dflash2):
// sliding-window layers (is_causal false: every block row sees the whole block), a grouped dynamic 2-tap conv
// around every sublayer, and a rank-`selector_rank` chain selector over the top-16 logits of each row.
// Reference: SGLang srt/models/dflash.py (c19e9c7d).

#include "runtime/dspark_drafter_impl.h"

#include "compute/activation.h"
#include "compute/dflash2_ops.h"
#include "compute/dspark_attention.h"
#include "compute/gemm.h"
#include "compute/rms_norm_rows.h"
#include "core/logging.h"
#include "model/json_util.h"

#include <algorithm>
#include <cmath>

namespace imp {

namespace {

constexpr int kHeadDim = kDsparkHeadDim;

double num_or(const JValue& obj, const char* key, double dflt) {
    const JValue* v = jobj_find(obj, key);
    return (v && v->type == JType::NUMBER) ? v->num_val : dflt;
}

bool flag(const JValue& obj, const char* key) {
    const JValue* v = jobj_find(obj, key);
    return v && v->type == JType::NUMBER && v->num_val != 0.0;  // the parser stores true as 1
}

}  // namespace

// "" for another layout or a DFlash2 config this file serves; a reason otherwise.
std::string DSparkDrafter::Impl::parse_dflash2(const JValue& cfg, Impl& p) {
    const JValue* a = jobj_find(cfg, "architectures");
    if (!a || a->type != JType::ARRAY || a->arr.empty() || a->arr[0].type != JType::STRING ||
        a->arr[0].str_val != "DFlash2DraftModel")
        return "";
    const JValue* sub = jobj_find(cfg, "dflash_config");
    if (!sub || sub->type != JType::OBJECT)
        return "DFlash2DraftModel without dflash_config";
    p.dflash2 = true;
    p.conv_group = static_cast<int>(num_or(*sub, "conv_group_size", 0));
    p.sel_rank = static_cast<int>(num_or(*sub, "selector_rank", 0));
    const int sw = flag(cfg, "use_sliding_window") ? static_cast<int>(num_or(cfg, "sliding_window", 0)) : 0;
    p.window = sw > 1 ? sw - 1 : 0;  // the window counts the query row itself
    if (const JValue* m = jobj_find(*sub, "attention_mode");
        m && (m->type != JType::STRING || m->str_val != "gqa"))
        return "DFlash2: only attention_mode gqa is served";
    // is_causal wins; without it a sliding layer is causal (SGLang _get_dflash_layer_attention_params).
    p.causal = jobj_find(cfg, "is_causal") ? flag(cfg, "is_causal") : p.window > 0;
    if (static_cast<int>(num_or(*sub, "conv_kernel_size", 0)) != kDflash2Taps ||
        static_cast<int>(num_or(*sub, "selector_top_k", 0)) != kDflash2TopK || p.conv_group <= 0 ||
        p.d % p.conv_group || p.sel_rank <= 0 || p.sel_rank > kDflash2MaxRank ||
        num_or(*sub, "output_multiplier", 1.0) != 1.0)
        return "DFlash2: needs conv_kernel_size 2, selector_top_k 16, selector_rank <= 256 "
               "and output_multiplier 1";
    return "";
}

std::string DSparkDrafter::Impl::upload_dflash2(const std::map<std::string, const RawTensor*>& by_name) {
    if (!dflash2)
        return "";
    const int64_t dd = d, coef_cols = static_cast<int64_t>(2) * kDflash2Taps * (d / conv_group);
    const int64_t base_elems = static_cast<int64_t>(2) * kDflash2Taps * dd;
    attn_conv.resize(layers.size());
    mlp_conv.resize(layers.size());
    for (size_t l = 0; l < layers.size(); ++l) {
        const std::string pre = "layers." + std::to_string(l) + ".";
        attn_conv[l].base = upload(by_name, pre + "attention_conv.base_kernel", base_elems);
        attn_conv[l].proj = upload(by_name, pre + "attention_conv.kernel_projection.weight", coef_cols * dd);
        mlp_conv[l].base = upload(by_name, pre + "mlp_conv.base_kernel", base_elems);
        mlp_conv[l].proj = upload(by_name, pre + "mlp_conv.kernel_projection.weight", coef_cols * dd);
        if (!attn_conv[l].base || !attn_conv[l].proj || !mlp_conv[l].base || !mlp_conv[l].proj)
            return "layer " + std::to_string(l) + ": attention_conv / mlp_conv missing or mis-shaped";
    }
    sel_proj = upload(by_name, "candidate_selector.hidden_projection.weight", sel_rank * dd);
    sel_pred = upload(by_name, "candidate_selector.predecessor_codebook",
                      static_cast<int64_t>(vocab) * sel_rank);
    sel_succ = upload(by_name, "candidate_selector.successor_codebook",
                      static_cast<int64_t>(vocab) * sel_rank);
    if (!sel_proj || !sel_pred || !sel_succ)
        return "candidate_selector tensors missing, mis-shaped, or out of VRAM";
    return "";
}

std::string DSparkDrafter::Impl::alloc_dflash2() {
    const size_t b = static_cast<size_t>(block);
    coef = dev<half>(b * 2 * kDflash2Taps * (d / conv_group));
    u = dev<half>(b * d);
    t = dev<half>(b * d);
    hs_proj = dev<half>(b * sel_rank);
    h32 = dev<float>(b * d);
    f32 = dev<float>(b * d);
    top_vals = dev<float>(b * kDflash2TopK);
    top_ids = dev<int32_t>(b * kDflash2TopK);
    part_vals = dev<float>(b * kDflash2TopkSegs * kDflash2TopK);
    part_ids = dev<int32_t>(b * kDflash2TopkSegs * kDflash2TopK);
    d_anchor = dev<int32_t>(1);
    pin_anchor_id = PinnedBuffer::acquire(cuda_host_pinned_allocator(), sizeof(int32_t));
    h_anchor_id = pin_anchor_id.as<int32_t>();
    if (!h32 || !f32 || !coef || !u || !t || !hs_proj || !top_vals || !top_ids || !part_vals || !part_ids ||
        !d_anchor || !h_anchor_id)
        return "DFlash2 scratch allocation failed";
    return "";
}

// Keeps the last `window` rows at the front when `incoming` more rows and one block would pass `cap`.
void DSparkDrafter::Impl::compact_window(int incoming, cudaStream_t st_) {
    const int rows = static_cast<int>(ctx_pos.size());
    if (rows + incoming + block <= cap)
        return;
    const int keep = std::min(rows, window);
    if (rows - keep < keep) {  // source and destination overlap: only a context below 2 x window
        ctx_pos.clear();
        return;
    }
    const size_t row_b = static_cast<size_t>(kv_dim()) * sizeof(half);
    for (Layer& L : layers) {
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(L.k_cache,
                                           L.k_cache + (static_cast<size_t>(rows - keep) * kv_dim()),
                                           keep * row_b, cudaMemcpyDeviceToDevice, st_));
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(L.v_cache,
                                           L.v_cache + (static_cast<size_t>(rows - keep) * kv_dim()),
                                           keep * row_b, cudaMemcpyDeviceToDevice, st_));
    }
    ctx_pos.erase(ctx_pos.begin(), ctx_pos.end() - keep);
}

// h32 = FP32 residual stream [block, d]; every sublayer is conv_out(f(conv_in(norm(h)))) with both
// coefficient sets from one projection of the normed input. Fixed pointers only: graph-capturable.
void DSparkDrafter::Impl::enqueue_propose_dflash2(cudaStream_t st_) {
    const int b = block;
    const int qd = nh * kHeadDim;
    const int kvd = kv_dim();
    const int coef_cols = 2 * kDflash2Taps * (d / conv_group);
    const int* d_row = d_params + 1;    // cache row of the block's first K / V row
    const int* d_first = d_params + 2;  // the launch's key 0
    const int* d_ctx = d_params + 3;    // context keys in the launch
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d_params, h_params, 4 * sizeof(int), cudaMemcpyHostToDevice, st_));
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d_anchor, h_anchor_id, sizeof(int32_t), cudaMemcpyHostToDevice, st_));
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(h, h_anchor, d * sizeof(half), cudaMemcpyHostToDevice, st_));
    for (int r = 1; r < b; ++r)
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(h + (static_cast<size_t>(r) * d), mask_emb, d * sizeof(half),
                                           cudaMemcpyDeviceToDevice, st_));
    dflash2_widen(h, h32, b * d, st_);
    dspark_iota_dev(d_pos, d_params, b, st_);
    Tensor xt = dspark_t2(xn, b, d);
    Tensor ut = dspark_t2(u, b, d);
    Tensor ct = dspark_t2(coef, b, coef_cols);
    Tensor ft = dspark_t2(f32, b, d, QType::F32);
    Tensor gt = dspark_t2(gate, b, ff);
    Tensor upt = dspark_t2(up, b, ff);
    Tensor at = dspark_t2(act, b, ff);
    Tensor kt = dspark_t2(kb, b, kvd);
    Tensor vt = dspark_t2(vb, b, kvd);
    const float scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
    const int kv_elems = b * kvd;
    for (size_t l = 0; l < layers.size(); ++l) {
        Layer& L = layers[l];
        const Conv& ca = attn_conv[l];
        const Conv& cm = mlp_conv[l];
        // Attention sublayer.
        rms_norm_rows(h32, L.in_norm, nullptr, xn, b, d, eps, st_);
        gemm(xt, dspark_t2(ca.proj, coef_cols, d), ct, 1.0f, 0.0f, st_);
        dflash2_conv_in(xn, coef, ca.base, u, b, d, conv_group, st_);
        if (nv4) {
            nv_qkv(l, u, st_);
        } else {
            proj(u, d, L.wq, L.q8, q, qd, false, st_);
            gemm(ut, dspark_t2(L.wk, kvd, d), kt, 1.0f, 0.0f, st_);
            gemm(ut, dspark_t2(L.wv, kvd, d), vt, 1.0f, 0.0f, st_);
        }
        head_norm_rope(q, b, qd, nh, L.qn, st_);
        head_norm_rope(kb, b, kvd, nkv, L.kn, st_);
        dspark_store_rows(L.k_cache, kb, d_row, kvd, kv_elems, st_);
        dspark_store_rows(L.v_cache, vb, d_row, kvd, kv_elems, st_);
        IMP_CUDA_CHECK_LOG(dspark_attention_dev({.q = q,
                                                 .k = L.k_cache,
                                                 .v = L.v_cache,
                                                 .o = o,
                                                 .work = s,
                                                 .rows = b,
                                                 .n_heads = nh,
                                                 .n_kv_heads = nkv,
                                                 .d_ctx = d_ctx,
                                                 .max_kv_len = cap,
                                                 .scale = scale,
                                                 .stream = st_,
                                                 .d_first = d_first,
                                                 .causal = causal}));
        if (nv4)
            nv_out32(nv[l].o, o, f32, b, st_);
        else
            gemm(dspark_t2(o, b, qd), dspark_t2(L.wo, d, qd), ft, 1.0f, 0.0f, st_);
        dflash2_conv_out(f32, coef, ca.base + (static_cast<size_t>(kDflash2Taps) * d), h32, b, d, conv_group,
                         st_);
        // MLP sublayer.
        rms_norm_rows(h32, L.post_norm, nullptr, xn, b, d, eps, st_);
        gemm(xt, dspark_t2(cm.proj, coef_cols, d), ct, 1.0f, 0.0f, st_);
        dflash2_conv_in(xn, coef, cm.base, u, b, d, conv_group, st_);
        if (nv4) {
            nv_gate_up(l, u, st_);
        } else {
            proj(u, d, L.gate, L.gate8, gate, ff, false, st_);
            proj(u, d, L.up, L.up8, up, ff, false, st_);
        }
        swiglu(gt, upt, at, st_);
        if (nv4)
            nv_out32(nv[l].down, act, f32, b, st_);
        else
            gemm(at, dspark_t2(L.down, d, ff), ft, 1.0f, 0.0f, st_);
        dflash2_conv_out(f32, coef, cm.base + (static_cast<size_t>(kDflash2Taps) * d), h32, b, d, conv_group,
                         st_);
    }
    rms_norm_rows(h32, norm, nullptr, xn, b, d, eps, st_);
    if (nv4)
        nv_logits(xn, st_);
    else
        proj(xn, d, lm_head, head8, logits, vocab, false, st_);
    dflash2_topk(logits, b, vocab, top_vals, top_ids, part_vals, part_ids, st_);
    Tensor pt = dspark_t2(hs_proj, b, sel_rank);
    gemm(xt, dspark_t2(sel_proj, sel_rank, d), pt, 1.0f, 0.0f, st_);
    dflash2_selector_walk(top_vals, top_ids, hs_proj, sel_pred, sel_succ, d_anchor, b, sel_rank, vocab, d_ids,
                          st_);
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(h_ids, d_ids, sizeof(int32_t) * b, cudaMemcpyDeviceToHost, st_));
}

}  // namespace imp
