// WorkspacePlanner: what the allocated attention scratch serves (S-matrix skip, chunk clamp, verify-chunk
// capture). The engine's prefill planners and the capture gate read these.

#include "exec/workspace/workspace_planner.h"

#include "compute/gemm_grouped_nvfp4_tile.h"
#include "core/dispatch_policy.h"
#include "exec/attention/attention_runner.h"
#include "exec/attention_dispatch_rules.h"
#include "exec/layer_shape.h"
#include "exec/moe/moe_runner.h"
#include "exec/moe_workspace.h"
#include "exec/weight_handle.h"
#include "model/model.h"

#include <algorithm>
#include <cmath>
#include <vector>

namespace imp {

bool WorkspacePlanner::attn_shapes_uniform() const {
    const auto& cfg = svc_.model->config();
    auto uniform = [](const std::vector<int>& v) {
        int ref = 0;
        for (int x : v) {
            if (x <= 0)
                continue;  // zeros mark non-attention layers (GDN/Mamba2 hybrids)
            if (ref == 0)
                ref = x;
            else if (x != ref)
                return false;
        }
        return true;
    };
    return uniform(cfg.head_dim_per_layer) && uniform(cfg.n_kv_heads_per_layer);
}

bool WorkspacePlanner::fa2_serves_all_prefill() const {
    const auto& cfg = svc_.model->config();
    int hd_for_attn = cfg.head_dim > 0 ? cfg.head_dim : (cfg.d_model / cfg.n_heads);
    for (int x : cfg.head_dim_per_layer) {
        if (x > 0) {
            hd_for_attn = x;  // hybrids: first attention layer's head_dim
            break;
        }
    }
    // hd=64 and learned sinks ride FA2 too (try_fa2_fp16qk_prefill passes sinks): gpt-oss 378 MiB.
    return fa2_serves_head_dim(hd_for_attn) && attn_shapes_uniform();
}

int WorkspacePlanner::max_safe_prefill_chunk(int offset, int desired, int kv_bs) const {
    const int s_cap = attention_.attn_scores_cap();
    // No S-matrix allocated: the chunked path is served by the O(n) FA2/FMHA
    // family (fa2_serves_all_prefill) — no capacity constraint applies here.
    if (s_cap <= 0 || desired <= 0)
        return desired;
    const auto& cfg = svc_.model->config();
    const bool sinks = svc_.model->profile().learned_attn_sinks;
    const bool uniform = attn_shapes_uniform();
    const auto& att = svc_.dispatch_policy().attention;
    // Uniform attention head_dim (first nonzero per-layer value, else global).
    int hd_u = cfg.head_dim > 0 ? cfg.head_dim : (cfg.n_heads > 0 ? cfg.d_model / cfg.n_heads : 0);
    for (int x : cfg.head_dim_per_layer) {
        if (x > 0) {
            hd_u = x;
            break;
        }
    }
    // #1675: a sink model routes straight to the FP16 WMMA FMHA tier
    // (attention_dispatch.cpp:65-71) since #992, and that tier needs no
    // S-matrix. All three no-clamp returns below excluded sinks, so gpt-oss
    // took the quadratic clamp for a reason the dispatch stopped having - the
    // chunk collapsing with offset, at no benefit. The condition mirrors the
    // dispatch exactly: if the tier declines, the dispatch throws rather than
    // falling back to something that would need the S-matrix.
    if (sinks && uniform && fmha_serves_head_dim(hd_u))
        return desired;
    // Mirrors the chunked dispatch in executor_attention_prefill.cu:
    // FP16-QK FA2 serves every hd=128 chunk with no S-matrix.
    if (uniform && !sinks && hd_u == 128)
        return desired;
    // Tiled FMHA dispatch serves chunks whose ctx_len crosses the threshold (or that the
    // S-matrix cannot hold) with no S-matrix, but only for head dims it covers. Without this
    // check, an unclamped head_dim (e.g. MLA's 192) reaches the cuBLAS fallback and aborts on
    // its own S-matrix bound. See attention_dispatch_rules.h.
    if (uniform && !sinks && fmha_serves_head_dim(hd_u) && att.fmha_prefill_threshold > 0 &&
        offset + desired >= att.fmha_prefill_threshold)
        return desired;
    // Heterogeneous per-layer shapes (e.g. Gemma-4 dual head_dim 256/512): every layer is
    // served at any chunk x ctx (hd 128/256 via FA2 per-layer, hd=512 via cuBLAS in
    // workspace-sized q-row slices, tiled FMHA covers the rest), so no global clamp is needed.
    // A global clamp would shrink every layer's chunk to the smallest S-matrix capacity.
    if (!uniform && !sinks) {
        bool all_served = true;
        for (int x : cfg.head_dim_per_layer) {
            if (x <= 0)
                continue;  // non-attention layers (GDN/Mamba2 hybrids)
            const bool fa2 = fa2_serves_head_dim(x);
            const bool fmha = fmha_serves_head_dim(x);
            if (!fa2 && !fmha) {
                all_served = false;
                break;
            }
        }
        if (all_served)
            return desired;
    }
    // cuBLAS serves this chunk: n × (offset + n) ≤ s_cap² and n ≤ s_cap.
    // Solve the quadratic for n; floor to a KV-block multiple.
    const double cap2 = static_cast<double>(s_cap) * s_cap;
    const double disc = (static_cast<double>(offset) * offset) + (4.0 * cap2);
    int n_max = static_cast<int>((std::sqrt(disc) - offset) / 2.0);
    n_max = std::min(n_max, s_cap);
    if (kv_bs > 0)
        n_max = (n_max / kv_bs) * kv_bs;
    return std::min(desired, n_max);
}

bool WorkspacePlanner::chunk_capture_supported() const {
    const Model& model = *svc_.model;
    const auto& cfg = model.config();
    if (cfg.is_mla())
        return false;  // absorbed-decode latent cache writes are host-parameterized
    if (model.profile().learned_attn_sinks)
        return false;  // learned sinks — cuBLAS-only chunked attention
    if (svc_.longrope_short_freqs.get() != nullptr)
        return false;  // host branch on max_context_len picks the freq table
    if (!attn_shapes_uniform())
        return false;
    int hd_u = cfg.head_dim > 0 ? cfg.head_dim : (cfg.n_heads > 0 ? cfg.d_model / cfg.n_heads : 0);
    for (int x : cfg.head_dim_per_layer) {
        if (x > 0) {
            hd_u = x;
            break;
        }
    }
    // FP16-QK FA2 is the only device-length chunked attention kernel. hd=256 rides the #930
    // port (d_kv_len is a runtime kernel arg); GDN/Mamba2 recurrent kernels stop state
    // updates at the device chunk length, so hd=256 hybrids are capture-eligible.
    if (hd_u != 128 && hd_u != 256)
        return false;
    // MoE: only the grouped NVFP4 device-args path records into a graph without
    // host-side routing reads; every other MoE prefill path does a D2H+sync per layer to size
    // expert GEMMs (capture-illegal, guarded by moe_host_args_capture_guard). Require static
    // device-args conditions for every MoE layer; models with experts outside the NVFP4_SFATOM
    // tier fall out here until a device-args grouped GEMM exists for that layout (#847).
    bool any_moe = false;
    for (int i = 0; i < cfg.n_layers && !any_moe; ++i)
        any_moe = layer_is_moe(model.layer(i));
    // moe.skip (debug) removes the MoE pass from eager and capture alike —
    // the recorded graph stays consistent, so it does not block capture.
    if (any_moe && !svc_.dispatch_policy().moe.skip) {
        if (moe_.moe_host_rows_capture_max() > 0)
            return true;  // per-row device expert cache path; the engine caps the chunk rows
        if (!gemm_grouped_nvfp4_moe_supports(cfg.n_experts, cfg.d_model, svc_.max_expert_eff))
            return false;
        const int ne = cfg.n_experts;
        const MoEWorkspace& moe = svc_.moe;
        if (!moe.grouped_packed.get() || !moe.grouped_sf.get() || !moe.d_M_per || moe.d_M_per_count < ne ||
            !moe.d_sfa_offsets || !moe.d_B_ptrs_cache || !moe.d_SFB_ptrs_cache || !moe.d_alpha_full ||
            !moe.grouped_sfa_ptrs || moe.grouped_sfa_ptrs_count < ne)
            return false;
        auto covers = [&](const std::vector<TensorID>& ids) {
            if (static_cast<int>(ids.size()) < ne)
                return false;
            for (int e = 0; e < ne; ++e) {
                if (ids[e] == kInvalidTensorID)
                    return false;
                if (svc_.registry.handle(ids[e]).primary_tier != StorageTier::NVFP4_SFATOM)
                    return false;
            }
            return true;
        };
        for (int i = 0; i < cfg.n_layers; ++i) {
            if (!layer_is_moe(model.layer(i)))
                continue;
            const auto& ly = model.layer(i);
            const bool gated = !(ly.expert_gate_packed.data == nullptr &&
                                 (ly.expert_w_gate.empty() || ly.expert_w_gate[0].data == nullptr));
            // Require the per-layer da_cache: without it dispatch_device
            // falls back to per-call H2D from stack vectors, which is not
            // graph-capturable (#860; the fallback also guards itself).
            if (i >= static_cast<int>(moe.per_layer_da_cache.size()) || !moe.per_layer_da_cache[i].ready)
                return false;
            if (!covers(ly.expert_up_ids) || !covers(ly.expert_down_ids) ||
                (gated && !covers(ly.expert_gate_ids)))
                return false;
        }
    }
    return true;
}

}  // namespace imp
