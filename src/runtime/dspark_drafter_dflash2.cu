// DFlash2 block drafter (architectures DFlash2DraftModel, e.g. RadixArk/Qwen4-35B-A3B-Dflash2):
// sliding-window layers (is_causal false: every block row sees the whole block), a grouped dynamic 2-tap conv
// around every sublayer, and a rank-`selector_rank` chain selector over the top-16 logits of each row.
// Reference: SGLang srt/models/dflash.py (c19e9c7d).

#include "runtime/dspark_drafter_impl.h"

#include "compute/activation.h"
#include "compute/dflash2_ops.h"
#include "compute/gemm.h"
#include "compute/rms_norm_rows.h"
#include "core/logging.h"
#include "model/json_util.h"

#include <algorithm>

namespace imp {

namespace {

constexpr int kHeadDim = kDsparkHeadDim;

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
    p.conv_group = jobj_num_or<int>(*sub, "conv_group_size", 0);
    p.sel_rank = jobj_num_or<int>(*sub, "selector_rank", 0);
    const int sw = jobj_flag_or(cfg, "use_sliding_window", false) ? jobj_num_or<int>(cfg, "sliding_window", 0)
                                                                  : 0;
    p.window = sw > 1 ? sw - 1 : 0;  // the window counts the query row itself
    if (const JValue* m = jobj_find(*sub, "attention_mode");
        m && (m->type != JType::STRING || m->str_val != "gqa"))
        return "DFlash2: only attention_mode gqa is served";
    // is_causal wins; without it a sliding layer is causal (SGLang _get_dflash_layer_attention_params).
    p.causal = jobj_find(cfg, "is_causal") ? jobj_flag_or(cfg, "is_causal", false) : p.window > 0;
    if (jobj_num_or<int>(*sub, "conv_kernel_size", 0) != kDflash2Taps ||
        jobj_num_or<int>(*sub, "selector_top_k", 0) != kDflash2TopK || p.conv_group <= 0 ||
        p.d % p.conv_group || p.sel_rank <= 0 || p.sel_rank > kDflash2MaxRank ||
        jobj_num_or<double>(*sub, "output_multiplier", 1.0) != 1.0)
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
    const size_t n_seq = seqs.size(), b = n_seq * block;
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
    d_anchor = dev<int32_t>(n_seq);
    pin_anchor_id = PinnedBuffer::acquire(cuda_host_pinned_allocator(), n_seq * sizeof(int32_t));
    h_anchor_id = pin_anchor_id.as<int32_t>();
    if (!h32 || !f32 || !coef || !u || !t || !hs_proj || !top_vals || !top_ids || !part_vals || !part_ids ||
        !d_anchor || !h_anchor_id)
        return "DFlash2 scratch allocation failed";
    if (lattice) {
        const size_t n = n_seq * pair_elems();
        pair = dev<float>(n);
        pin_lattice = PinnedBuffer::acquire(cuda_host_pinned_allocator(),
                                            (n * sizeof(float)) + (b * kDflash2TopK * sizeof(int32_t)));
        if (!pair || pin_lattice.empty())
            return "DFlash2 lattice allocation failed";
    }
    return "";
}

// Keeps the last `window` rows at the front when `incoming` more rows and one block would pass `cap`.
void DSparkDrafter::Impl::compact_window(int incoming, cudaStream_t st_) {
    std::vector<int>& ctx_pos = cur().ctx_pos;
    const int rows = static_cast<int>(ctx_pos.size());
    if (rows + incoming + block <= cap)
        return;
    const int keep = std::min(rows, window);
    if (rows - keep < keep) {  // source and destination overlap: only a context below 2 x window
        ctx_pos.clear();
        return;
    }
    const size_t row_b = static_cast<size_t>(kv_dim()) * sizeof(half);
    for (const std::vector<half*>* side : {&cur().k, &cur().v})
        for (half* cache : *side)
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(cache, cache + (static_cast<size_t>(rows - keep) * kv_dim()),
                                               keep * row_b, cudaMemcpyDeviceToDevice, st_));
    ctx_pos.erase(ctx_pos.begin(), ctx_pos.end() - keep);
}

// h32 = FP32 residual stream [block, d]; every sublayer is conv_out(f(conv_in(norm(h)))) with both
// coefficient sets from one projection of the normed input. Fixed pointers only: graph-capturable.
void DSparkDrafter::Impl::enqueue_propose_dflash2(cudaStream_t st_) {
    const int b = run_rows();
    const int qd = nh * kHeadDim;
    const int kvd = kv_dim();
    const int coef_cols = 2 * kDflash2Taps * (d / conv_group);
    enqueue_block_inputs(st_);
    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(d_anchor, h_anchor_id, run.size() * sizeof(int32_t), cudaMemcpyHostToDevice, st_));
    dflash2_widen(h, h32, b * d, st_);
    Tensor xt = dspark_t2(xn, b, d);
    Tensor ut = dspark_t2(u, b, d);
    Tensor ct = dspark_t2(coef, b, coef_cols);
    Tensor ft = dspark_t2(f32, b, d, QType::F32);
    Tensor gt = dspark_t2(gate, b, ff);
    Tensor upt = dspark_t2(up, b, ff);
    Tensor at = dspark_t2(act, b, ff);
    Tensor kt = dspark_t2(kb, b, kvd);
    Tensor vt = dspark_t2(vb, b, kvd);
    for (size_t l = 0; l < layers.size(); ++l) {
        Layer& L = layers[l];
        const Conv& ca = attn_conv[l];
        const Conv& cm = mlp_conv[l];
        // Attention sublayer.
        rms_norm_rows(h32, L.in_norm, nullptr, xn, b, d, eps, st_);
        gemm(xt, dspark_t2(ca.proj, coef_cols, d), ct, 1.0f, 0.0f, st_);
        dflash2_conv_in(xn, coef, ca.base, u, b, d, conv_group, st_, block);
        if (nv4) {
            nv_qkv(l, u, st_);
        } else {
            proj(u, d, L.wq, L.q8, q, qd, false, st_);
            gemm(ut, dspark_t2(L.wk, kvd, d), kt, 1.0f, 0.0f, st_);
            gemm(ut, dspark_t2(L.wv, kvd, d), vt, 1.0f, 0.0f, st_);
        }
        store_and_attend(l, st_);
        if (nv4)
            nv_out32(nv[l].o, o, f32, b, st_);
        else
            gemm(dspark_t2(o, b, qd), dspark_t2(L.wo, d, qd), ft, 1.0f, 0.0f, st_);
        dflash2_conv_out(f32, coef, ca.base + (static_cast<size_t>(kDflash2Taps) * d), h32, b, d, conv_group,
                         st_, block);
        // MLP sublayer.
        rms_norm_rows(h32, L.post_norm, nullptr, xn, b, d, eps, st_);
        gemm(xt, dspark_t2(cm.proj, coef_cols, d), ct, 1.0f, 0.0f, st_);
        dflash2_conv_in(xn, coef, cm.base, u, b, d, conv_group, st_, block);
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
                         st_, block);
    }
    rms_norm_rows(h32, norm, nullptr, xn, b, d, eps, st_);
    if (nv4)
        nv_logits(xn, st_);
    else
        proj(xn, d, lm_head, head8, logits, vocab, false, st_);
    dflash2_topk(logits, b, vocab, top_vals, top_ids, part_vals, part_ids, st_);
    Tensor pt = dspark_t2(hs_proj, b, sel_rank);
    gemm(xt, dspark_t2(sel_proj, sel_rank, d), pt, 1.0f, 0.0f, st_);
    for (size_t i = 0; i < run.size(); ++i) {
        const size_t row = i * static_cast<size_t>(block);
        const float* const vals = top_vals + (row * kDflash2TopK);
        const int32_t* const ids = top_ids + (row * kDflash2TopK);
        const half* const hp = hs_proj + (row * sel_rank);
        dflash2_selector_walk(vals, ids, hp, sel_pred, sel_succ, d_anchor + i, block, sel_rank, vocab,
                              d_ids + row, st_);
        if (pair)
            dflash2_pair_scores(vals, ids, hp, sel_pred, sel_succ, d_anchor + i, block, sel_rank, vocab,
                                pair + (i * pair_elems()), st_);
    }
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(h_ids, d_ids, sizeof(int32_t) * b, cudaMemcpyDeviceToHost, st_));
    if (pair) {
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(pin_lattice.as<float>(), pair,
                                           run.size() * pair_elems() * sizeof(float), cudaMemcpyDeviceToHost,
                                           st_));
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(pin_lattice.as<float>() + (seqs.size() * pair_elems()), top_ids,
                                           sizeof(int32_t) * b * kDflash2TopK, cudaMemcpyDeviceToHost, st_));
    }
}

}  // namespace imp
