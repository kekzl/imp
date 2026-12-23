// WorkspacePlanner: the workspace estimate, the phase carvers and the gemm_nvfp4 dequant workspace.

#include "exec/workspace/workspace_planner.h"

#include "core/logging.h"
#include "exec/dequant_cap.h"
#include "exec/executor_helpers.h"
#include "exec/layer_shape.h"
#include "exec/moe_workspace.h"
#include "exec/quant_scratch.h"
#include "exec/weight_caches.h"
#include "exec/workspace.h"
#include "exec/workspace_sizes.h"
#include "memory/engine_arena.h"
#include "model/model.h"
#include "quant/nvfp4_dequant_ws.h"
#include "quant/nvfp4_gemm.h"

#include <cuda_fp16.h>

#include <algorithm>

namespace imp {

size_t WorkspacePlanner::workspace_estimate() const {
    return svc_.ws.workspace_estimate(/*include_attn_scores=*/!fa2_serves_all_prefill());
}

// ---------------------------------------------------------------------------
// Shared workspace configuration (pure pointer arithmetic, no allocation)
// ---------------------------------------------------------------------------

void WorkspacePlanner::configure_ffn_workspace(int max_tokens) {
    const auto& cfg = svc_.model->config();
    int d = cfg.d_model;
    int ff = cfg.d_ff;
    const QType dt = svc_.compute_dtype;
    size_t es = dtype_size(dt);

    char* ptr = static_cast<char*>(svc_.ws.shared());

    svc_.gate_out = make_workspace_tensor(ptr, dt, max_tokens, ff,
                                          align256(static_cast<size_t>(max_tokens) * ff * es));
    svc_.up_out = make_workspace_tensor(ptr, dt, max_tokens, ff,
                                        align256(static_cast<size_t>(max_tokens) * ff * es));
    svc_.swiglu_out = make_workspace_tensor(ptr, dt, max_tokens, ff,
                                            align256(static_cast<size_t>(max_tokens) * ff * es));
    svc_.ffn_out = make_workspace_tensor(ptr, dt, max_tokens, d,
                                         align256(static_cast<size_t>(max_tokens) * d * es));
    svc_.ws.check_shared_carve(ptr, "ffn");
}

void WorkspacePlanner::configure_moe_workspace(int max_tokens) {
    const auto& cfg = svc_.model->config();
    int d = cfg.d_model;
    int ne = cfg.n_experts;
    int top_k = cfg.n_experts_active;
    int eff = svc_.max_expert_eff;
    const QType dt = svc_.compute_dtype;
    size_t es = dtype_size(dt);
    int expanded = max_tokens * top_k;

    char* ptr = static_cast<char*>(svc_.ws.shared());
    MoEWorkspace& moe = svc_.moe;

    // gate_logits: FP32
    moe.gate_logits = make_workspace_tensor(ptr, QType::F32, max_tokens, ne,
                                            align256(static_cast<size_t>(max_tokens) * ne * sizeof(float)));

    moe.gathered = make_workspace_tensor(ptr, dt, expanded, d,
                                         align256(static_cast<size_t>(expanded) * d * es));
    moe.expert_gate = make_workspace_tensor(ptr, dt, expanded, eff,
                                            align256(static_cast<size_t>(expanded) * eff * es));
    moe.expert_up = make_workspace_tensor(ptr, dt, expanded, eff,
                                          align256(static_cast<size_t>(expanded) * eff * es));
    moe.expert_swiglu = make_workspace_tensor(ptr, dt, expanded, eff,
                                              align256(static_cast<size_t>(expanded) * eff * es));
    moe.expert_down = make_workspace_tensor(ptr, dt, expanded, d,
                                            align256(static_cast<size_t>(expanded) * d * es));
    moe.scatter_out = make_workspace_tensor(ptr, QType::F32, max_tokens, d,
                                            align256(static_cast<size_t>(max_tokens) * d * sizeof(float)));
    svc_.ws.check_shared_carve(ptr, "moe");
}

void WorkspacePlanner::configure_ssm_workspace(int max_tokens) {
    const auto& cfg = svc_.model->config();
    int d = cfg.d_model;
    int inner = cfg.ssm_inner_size;
    int n_heads = cfg.ssm_dt_rank;
    int conv_channels = cfg.ssm_conv_channels();
    int ssm_in_dim = cfg.ssm_proj_dim();
    const QType dt = svc_.compute_dtype;
    size_t es = dtype_size(dt);
    const bool has_gdn = svc_.facts.has_gdn;

    char* ptr = static_cast<char*>(svc_.ws.shared());

    // GDN layers need FP32 intermediate (4 bytes/elem) for numerical precision.
    // Non-GDN SSM layers only need FP16 (es bytes/elem).
    size_t proj_elem_size = has_gdn ? sizeof(float) : es;
    svc_.ssm_proj_buf = make_workspace_tensor(ptr, dt, max_tokens, ssm_in_dim,
                                              exec_ssm_proj_bytes(max_tokens, ssm_in_dim, proj_elem_size));
    svc_.ssm_xBC_buf = make_workspace_tensor(ptr, dt, max_tokens, conv_channels,
                                             align256(static_cast<size_t>(max_tokens) * conv_channels * es));
    svc_.ssm_y_buf = make_workspace_tensor(ptr, dt, max_tokens, inner,
                                           align256(static_cast<size_t>(max_tokens) * inner * es));
    // The attention output gate borrows this buffer, so it is sized for the
    // wider of the two tenants (exec_ssm_z_cols) — not for `inner` alone.
    const int z_cols = svc_.facts.ssm_z_cols > 0 ? svc_.facts.ssm_z_cols : inner;
    svc_.ssm_z_buf = make_workspace_tensor(ptr, dt, max_tokens, z_cols,
                                           align256(static_cast<size_t>(max_tokens) * z_cols * es));
    svc_.ssm_out_buf = make_workspace_tensor(ptr, dt, max_tokens, d,
                                             align256(static_cast<size_t>(max_tokens) * d * es));
    // GDN layers store BOTH alpha and beta projections in ssm_dt_buf (sequentially).
    // Allocate 2x n_heads to fit both. Non-GDN SSM only uses 1x (dt projection).
    size_t dt_multiplier = has_gdn ? 2 : 1;
    svc_.ssm_dt_buf = make_workspace_tensor(ptr, dt, max_tokens, n_heads * dt_multiplier,
                                            has_gdn
                                                ? exec_gdn_dt_bytes(max_tokens, n_heads, es)
                                                : align256(static_cast<size_t>(max_tokens) * n_heads * es));
    // Output buffer for the fused GDN input projection (4-way: ssm_in + gdn_gate +
    // gdn_alpha + gdn_beta concatenated along N). Only sized on has_gdn models.
    int fused_total_out = conv_channels + inner + (2 * n_heads);
    size_t fused_bytes = has_gdn ? align256(static_cast<size_t>(max_tokens) * fused_total_out * es)
                                 : align256(0);
    svc_.gdn_fused_proj_buf = make_workspace_tensor(ptr, dt, max_tokens, fused_total_out, fused_bytes);
    svc_.ws.check_shared_carve(ptr, "ssm");
}

// ---------------------------------------------------------------------------
// gemm_nvfp4 dequant workspace
// ---------------------------------------------------------------------------

bool WorkspacePlanner::allocate_nvfp4_dequant_workspace() {
    // Largest single dequant target across NVFP4 weight caches: gemm_nvfp4 dequantizes one
    // weight at a time to FP16, so the workspace only needs to fit the largest single weight
    // (N x K x 2 bytes). Weights above kCap (512 MiB) get no workspace; track the covered
    // maximum separately so one oversized tensor doesn't disable the workspace for every
    // other weight (#855).
    constexpr size_t kCap = kNvfp4DequantCapBytes;
    size_t max_bytes = 0;                          // largest ELIGIBLE dequant target
    size_t covered_bytes = 0;                      // largest target we will actually cover
    size_t lm_head_bytes = 0;                      // the excluded plane, for the log
    const Model* model = svc_.model;
    const WeightCaches& wcache = svc_.wcache;
    // LM head is not a candidate for the fallback this cap guards: at M > 1 it is served by
    // the smallm v2 kernel, the NVFP4 tile GEMM, or the batched K-par GEMV, none of which
    // dequantizes the weight. Counting it would let one oversized plane disable prefill graph
    // capture for every plane that can use it. See exec/dequant_cap.h.
    const void* lm_head_ptr = model ? model->output_proj().data : nullptr;
    auto consider = [&](int64_t N, int64_t K) {
        size_t bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(half);
        max_bytes = std::max(max_bytes, bytes);
        if (bytes <= kCap && bytes > covered_bytes)
            covered_bytes = bytes;
    };
    auto consider_plane = [&](const void* ptr, int64_t N, int64_t K) {
        const size_t bytes = static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(half);
        if (ptr != nullptr && ptr == lm_head_ptr) {
            lm_head_bytes = std::max(lm_head_bytes, bytes);
            return;
        }
        consider(N, K);
    };
    for (const auto& [ptr, qr] : wcache.nvfp4)
        consider_plane(ptr, qr.N, qr.K);
    for (const auto& [ptr, moe] : wcache.nvfp4_moe)
        consider_plane(ptr, moe.N, moe.K);  // single-expert dequant slice
    for (const auto& [ptr, cw] : wcache.nvfp4_sfatom)
        consider_plane(ptr, cw.N, cw.K);
    // SafeTensors NVFP4 prequant: per-tensor/per-expert NVFP4 storage lives on the Layer
    // struct (qtype=NVFP4 with scales sidecar), not in wcache. gemm_nvfp4 fallback
    // constructs a synthetic NvFP4QuantResult with N=t.shape[0], K=t.shape[1]*2 (logical,
    // since shape[1] is FP4-packed). Iterate every NVFP4 tensor on the layer for the largest.
    if (model != nullptr) {
        const int n_layers = model->n_layers();
        for (int li = 0; li < n_layers; ++li) {
            const auto& L = model->layer(li);
            auto consider_t = [&](const Tensor& t) {
                if (t.qtype != QType::NVFP4 || t.data == nullptr || t.ndim < 2)
                    return;
                // 2D dense weight [N, K_packed] → dequant target N × K_logical
                // 3D MoE packed [n_experts, N, K_packed] → per-expert N × K_logical
                int64_t N = (t.ndim == 2) ? t.shape[0] : t.shape[1];
                int64_t K_packed = (t.ndim == 2) ? t.shape[1] : t.shape[2];
                consider(N, K_packed * 2);
            };
            // Attention weights
            consider_t(L.wq);
            consider_t(L.wk);
            consider_t(L.wv);
            consider_t(L.wo);
            // Dense MLP (used for shared experts in MoE models like Gemma-4)
            consider_t(L.w_gate);
            consider_t(L.w_up);
            consider_t(L.w_down);
            consider_t(L.w_gate_shared);
            consider_t(L.w_up_shared);
            consider_t(L.w_down_shared);
            // MoE per-expert vectors
            for (const auto& t : L.expert_w_gate)
                consider_t(t);
            for (const auto& t : L.expert_w_up)
                consider_t(t);
            for (const auto& t : L.expert_w_down)
                consider_t(t);
            // MoE packed 3D
            consider_t(L.expert_gate_packed);
            consider_t(L.expert_up_packed);
            consider_t(L.expert_down_packed);
        }
    }
    if (max_bytes == 0 && lm_head_bytes == 0) {
        // No NVFP4 weights — nothing to do. The fallback won't fire.
        return true;
    }

    // Weights beyond the workspace stay on the lazy-cudaMalloc fallback on
    // non-captured streams; hitting one of them under capture now throws
    // (gemm_nvfp4) and the capture fails cleanly.
    DequantCapInputs cap_in;
    cap_in.max_eligible_bytes = max_bytes;
    cap_in.max_excluded_bytes = lm_head_bytes;
    cap_in.cap_bytes = kCap;
    const DequantCapDecision cap = dequant_cap_decide(cap_in);
    IMP_LOG_INFO(
        "prefill dequant cap: %.0f MiB of eligible planes vs %.0f MiB cap -> graph %s "
        "(LM head %.0f MiB excluded, it never takes the M>1 dequant fallback; covered %.0f MiB)",
        max_bytes / (1024.0 * 1024.0), kCap / (1024.0 * 1024.0),
        cap.graph_capture_ok ? "capturable" : "disabled", lm_head_bytes / (1024.0 * 1024.0),
        covered_bytes / (1024.0 * 1024.0));
    if (cap.over_cap) {
        IMP_LOG_WARN(
            "gemm_nvfp4 dequant workspace: largest eligible NVFP4 weight is %.2f MiB > %.0f MiB cap "
            "(covered: %.2f MiB) — prefill graph capture disabled (a captured M>1 fallback "
            "on the oversized weight fails loud).",
            max_bytes / (1024.0 * 1024.0), kCap / (1024.0 * 1024.0), covered_bytes / (1024.0 * 1024.0));
    }
    if (!cap.graph_capture_ok)
        nvfp4_dequant_uncapturable_ = true;  // scheduler will skip prefill-graph capture
    if (covered_bytes == 0)
        return !nvfp4_dequant_uncapturable_;

    // T2 engine arena, deferred to first use when the arena is lazy (acquire_nvfp4_dequant_ws_ below).
    if (!acquire_nvfp4_dequant_ws_(covered_bytes)) {
        IMP_LOG_WARN(
            "gemm_nvfp4 dequant workspace: alloc failed (%zu bytes) — prefill graph "
            "capture disabled (M>1 fallback runs eager).",
            covered_bytes);
        nvfp4_dequant_ws_size_ = 0;
        nvfp4_dequant_uncapturable_ = true;
        return false;
    }
    IMP_LOG_INFO(
        "gemm_nvfp4 dequant workspace: %.2f MiB (graph-safe M>1 fallback; "
        "covers dense=%zu, moe=%zu, sfatom=%zu cache entries + per-layer "
        "SafeTensors NVFP4 expert tensors)",
        covered_bytes / (1024.0 * 1024.0), wcache.nvfp4.size(), wcache.nvfp4_moe.size(),
        wcache.nvfp4_sfatom.size());
    return !nvfp4_dequant_uncapturable_;
}

// Engine-arena scratch a model may never use: taken at first use when the arena is lazy (it commits
// as takes reach it), at init otherwise. docs/VRAM_AUDIT.md "Insurance buffers taken at first use".

// The gemm_nvfp4 M>1 fallback workspace of covered_bytes: deferred, or from the arena, or (arena
// closed or short: bare tests) a direct allocation. False: none.
bool WorkspacePlanner::acquire_nvfp4_dequant_ws_(size_t covered_bytes) {
    nvfp4_dequant_ws_size_ = covered_bytes;
    if (engine_arena().lazy() && engine_arena().remaining() >= covered_bytes) {
        nvfp4_dequant_ws_deferred_ = true;
        svc_.nvfp4_dequant_ws = {.size = covered_bytes,
                                 .provide = &WorkspacePlanner::provide_nvfp4_dequant_ws_,
                                 .ctx = this};
        svc_.qscratch.nvfp4_dequant = &svc_.nvfp4_dequant_ws;
        IMP_LOG_INFO(
            "gemm_nvfp4 dequant workspace: %.2f MiB reserved in the engine arena, taken at the "
            "first M>1 fallback",
            covered_bytes / (1024.0 * 1024.0));
        return true;
    }
    // No graph epoch bump stands at these setters today: their address report is dropped.
    (void)nvfp4_dequant_ws_buf_.set_view(engine_arena().take_bytes(covered_bytes));
    if (!nvfp4_dequant_ws_buf_) {
        (void)nvfp4_dequant_ws_buf_.set_owned(
            DeviceOwned<void>::allocate(svc_.vram, covered_bytes, "nvfp4_dequant"));
        if (nvfp4_dequant_ws_buf_)
            IMP_LOG_WARN(
                "nvfp4_dequant: engine arena could not supply %.2f MiB (remaining %.2f MiB) — "
                "fell back to a direct allocation",
                covered_bytes / (1024.0 * 1024.0), engine_arena().remaining() / (1024.0 * 1024.0));
    }
    if (!nvfp4_dequant_ws_buf_)
        return false;
    svc_.nvfp4_dequant_ws = {.buf = nvfp4_dequant_ws_buf_.get(), .size = covered_bytes};
    svc_.qscratch.nvfp4_dequant = &svc_.nvfp4_dequant_ws;
    return true;
}

void WorkspacePlanner::release_nvfp4_dequant_ws() {
    if (!nvfp4_dequant_ws_buf_ && !nvfp4_dequant_ws_deferred_)
        return;
    svc_.nvfp4_dequant_ws = {};  // drops a provider still pointing at this planner
    svc_.qscratch.nvfp4_dequant = nullptr;
    // I5: releases a private allocation, drops an arena view.
    (void)nvfp4_dequant_ws_buf_.reset();
    nvfp4_dequant_ws_size_ = 0;
    nvfp4_dequant_ws_deferred_ = false;
}

void* WorkspacePlanner::provide_nvfp4_dequant_ws_(void* self) {
    auto* wp = static_cast<WorkspacePlanner*>(self);
    (void)wp->nvfp4_dequant_ws_buf_.set_view(engine_arena().take_bytes(wp->nvfp4_dequant_ws_size_));
    if (wp->nvfp4_dequant_ws_buf_)
        IMP_LOG_INFO("gemm_nvfp4 dequant workspace: %.2f MiB taken from the engine arena at first use",
                     wp->nvfp4_dequant_ws_size_ / (1024.0 * 1024.0));
    else
        IMP_LOG_WARN("gemm_nvfp4 dequant workspace: the engine arena could not supply %.2f MiB at first use",
                     wp->nvfp4_dequant_ws_size_ / (1024.0 * 1024.0));
    return wp->nvfp4_dequant_ws_buf_.get();
}

}  // namespace imp
