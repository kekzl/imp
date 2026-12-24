#pragma once

// Phase-2b FP8 E4M3 decode sidecar: which full-precision weights get a per-row-scale copy that the
// M = 1 decode GEMV reads (gemv_fp8_rowscale), and the bytes it charges. Pure, so the unit lane pins
// the route selection (gemm.fp8_ssm_proj, fp8_attn_proj, fp8_ffn_proj) and the VRAM charge without a GPU.

#include "model/model_config.h"

#include <array>
#include <cstddef>
#include <string>
#include <unordered_set>
#include <vector>

namespace imp {

struct Fp8SidecarScope {
    bool attn_qo = false;  // q / o projections
    bool attn_kv = false;  // k / v projections
    bool ffn = false;      // dense FFN: w_gate / w_up / w_down and the shared-expert trio (gemm.fp8_ffn_proj)
    bool attn_i8 = false;  // q / k / v / o on the I8B32 copy instead (gemm.i8_attn_proj): no FP8 attention
    bool ffn_i8 = false;   // the FFN trio on the I8B32 copy instead (gemm.i8_ffn_proj): no FP8 FFN
    bool ssm = true;       // GDN / Mamba in, gate, out (gemm.fp8_ssm_proj)
};

// attn_proj: "auto" (profile decides), "qo", "on", "off". ffn_proj, i8_proj: "auto" (profile decides), "on",
// "off". i8_proj on takes q / k / v / o away from the FP8 sidecar, i8_ffn on the FFN trio.
[[nodiscard]] inline Fp8SidecarScope fp8_sidecar_scope(const std::string& attn_proj, bool profile_attn_full,
                                                       const std::string& ffn_proj, bool profile_ffn,
                                                       const std::string& i8_proj = "off",
                                                       bool profile_i8 = false,
                                                       const std::string& i8_ffn = "off",
                                                       bool profile_i8_ffn = false) {
    const bool i8 = i8_proj == "on" || (i8_proj == "auto" && profile_i8);
    const bool full = !i8 && (attn_proj == "on" || (attn_proj == "auto" && profile_attn_full));
    const bool ffn_i8 = i8_ffn == "on" || (i8_ffn == "auto" && profile_i8_ffn);
    const bool ffn = !ffn_i8 && (ffn_proj == "on" || (ffn_proj == "auto" && profile_ffn));
    return {.attn_qo = full || (!i8 && attn_proj == "qo"),
            .attn_kv = full,
            .ffn = ffn,
            .attn_i8 = i8,
            .ffn_i8 = ffn_i8};
}

// Candidates of one layer, nullptr = not a target. SSM rows (s.ssm): at decode the fused
// GDN input pack replaces ssm_in where it exists; without a pack ssm_in and gdn_gate run separately.
[[nodiscard]] inline std::array<const Tensor*, 13> fp8_sidecar_candidates(const TransformerLayer& L,
                                                                          const Fp8SidecarScope& s) {
    const bool pack = L.gdn_input_packed.data != nullptr;
    return {!s.ssm ? nullptr
            : pack ? &L.gdn_input_packed
                   : &L.ssm_in,
            !s.ssm || pack ? nullptr : &L.gdn_gate,
            s.ssm ? &L.ssm_out : nullptr,
            s.attn_qo ? &L.wq : nullptr,
            s.attn_kv ? &L.wk : nullptr,
            s.attn_kv ? &L.wv : nullptr,
            s.attn_qo ? &L.wo : nullptr,
            s.ffn ? &L.w_gate : nullptr,
            s.ffn ? &L.w_up : nullptr,
            s.ffn ? &L.w_down : nullptr,
            s.ffn ? &L.w_gate_shared : nullptr,
            s.ffn ? &L.w_up_shared : nullptr,
            s.ffn ? &L.w_down_shared : nullptr};
}

// F16 device residents only (BF16 converted at upload; the calibration kernel reads __half), K % 16 == 0.
[[nodiscard]] inline bool fp8_sidecar_eligible(const Tensor& w) {
    return w.data != nullptr && w.on_device && w.qtype == QType::F16 && w.ndim == 2 && w.shape[0] > 0 &&
           w.shape[1] > 0 && (w.shape[1] % 16) == 0;
}

struct Fp8SidecarEntry {
    const void* ptr;
    size_t n_elems;
    int rows;
    int cols;
};

// bytes: the FP8 slab (1 byte per element, VRAMAllocator tag "fp8_ssm_sidecar"); rows: fp32 scales.
struct Fp8SidecarPlan {
    std::vector<Fp8SidecarEntry> entries;
    size_t bytes = 0;
    size_t rows = 0;
};

// cached(ptr): the weight already has an FP8 / NVFP4 entry and needs no sidecar. A shared pointer is
// planned once.
template <class LayerAt, class Cached>
[[nodiscard]] Fp8SidecarPlan plan_fp8_sidecar(int n_layers, const LayerAt& layer_at, const Fp8SidecarScope& s,
                                              const Cached& cached) {
    Fp8SidecarPlan plan;
    std::unordered_set<const void*> seen;
    for (int i = 0; i < n_layers; ++i) {
        for (const Tensor* w : fp8_sidecar_candidates(layer_at(i), s)) {
            if (w == nullptr || !fp8_sidecar_eligible(*w) || cached(w->data) || !seen.insert(w->data).second)
                continue;
            const size_t n = static_cast<size_t>(w->shape[0]) * static_cast<size_t>(w->shape[1]);
            plan.entries.push_back(
                {w->data, n, static_cast<int>(w->shape[0]), static_cast<int>(w->shape[1])});
            plan.bytes += n;
            plan.rows += static_cast<size_t>(w->shape[0]);
        }
    }
    return plan;
}

// I8B32 decode copy (gemm.i8_attn_proj): int8 codes [rows, K] then one fp16 scale per 32 values, one slab.
// gemv_i8b32_f16 needs K % 256 == 0 (Gemma-4-26B: 2816, 4096, 8192). bytes = codes; scale_bytes = K / 16
// per row. Same cached / shared-pointer rules as plan_fp8_sidecar.
template <class LayerAt, class Cached>
[[nodiscard]] Fp8SidecarPlan plan_i8b32_sidecar(int n_layers, const LayerAt& layer_at,
                                                const Fp8SidecarScope& s, const Cached& cached,
                                                size_t* scale_bytes) {
    Fp8SidecarPlan plan;
    *scale_bytes = 0;
    if (!s.attn_i8 && !s.ffn_i8)
        return plan;
    std::unordered_set<const void*> seen;
    for (int i = 0; i < n_layers; ++i) {
        const TransformerLayer& L = layer_at(i);
        const bool a = s.attn_i8, f = s.ffn_i8;
        for (const Tensor* w :
             {a ? &L.wq : nullptr, a ? &L.wk : nullptr, a ? &L.wv : nullptr, a ? &L.wo : nullptr,
              f ? &L.w_gate : nullptr, f ? &L.w_up : nullptr, f ? &L.w_down : nullptr,
              f ? &L.w_gate_shared : nullptr, f ? &L.w_up_shared : nullptr, f ? &L.w_down_shared : nullptr}) {
            if (w == nullptr || !fp8_sidecar_eligible(*w) || (w->shape[1] % 256) != 0 || cached(w->data) ||
                !seen.insert(w->data).second)
                continue;
            const size_t n = static_cast<size_t>(w->shape[0]) * static_cast<size_t>(w->shape[1]);
            plan.entries.push_back(
                {w->data, n, static_cast<int>(w->shape[0]), static_cast<int>(w->shape[1])});
            plan.bytes += n;
            plan.rows += static_cast<size_t>(w->shape[0]);
            *scale_bytes += (n / 32) * 2;
        }
    }
    return plan;
}

}  // namespace imp
