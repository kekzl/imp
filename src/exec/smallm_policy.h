#pragma once

#include "exec/weight_handle.h"
#include "model/model_config.h"
#include "quant/nvfp4_gemm.h"

namespace imp {

[[nodiscard]] inline bool is_attn_projection(TensorKind k) {
    return k == TensorKind::WQ || k == TensorKind::WK || k == TensorKind::WV || k == TensorKind::WO ||
           k == TensorKind::QKV_FUSED;
}

// Attention projection of a checkpoint that declares its attention W4A16: FP16 activations at every row
// count.
[[nodiscard]] inline bool attn_a16_declared(const WeightHandle& h, const ModelConfig& cfg) {
    return cfg.nvfp4_attn_a16 && is_attn_projection(h.kind);
}

// Small-M activations packed to 4 bit for this weight (policy_a4: gemm.nvfp4_smallm_a4).
[[nodiscard]] inline bool smallm_a4_for(const WeightHandle& h, const ModelConfig& cfg, bool policy_a4) {
    return policy_a4 && !attn_a16_declared(h, cfg);
}

// First row count the W4A16 prompt GEMM (gemm_nvfp4_f16_tile) serves, 0 = never. A declared W4A16 projection
// takes it from 2 rows: spec-verify chunks the small-M block refuses would reach the 4-bit activation tile.
[[nodiscard]] inline int prompt_a16_min_rows(const WeightHandle& h, const ModelConfig& cfg, bool policy_a16) {
    if (attn_a16_declared(h, cfg))
        return 2;
    return policy_a16 && is_attn_projection(h.kind) ? 33 : 0;
}

// The plain-NVFP4 weight the small-M GEMM reads for `h`: the native
// NVFP4_SFATOM source, or on decode rows (#1897) the NVFP4 decode overlay
// of a dequantable GGUF source. False when neither exists; prompt rows on
// a GGUF source keep the full-precision dequant route. Single gate shared
// by the dispatch block, sibling-pair dispatch and producer fusion.
[[nodiscard]] bool smallm_weight(const WeightHandle& h, NvFP4QuantResult& out, bool decode_rows);

// Which small-M NVFP4 kernel serves a weight (or a sibling set of combined N_total, all of one K) on A4
// decode rows, by shape only: a row's bits never depend on M. impl 3: the weight-streaming kernel (ws) where
// v2 splits K 4+ ways (+ reduce launch), cannot fuse the siblings in one stripe, or refuses K % 256 (Gemma-4
// down 2816 x 2112); v2 elsewhere. Qwen3-8B o / down (3 stripes, 64-row ws CTAs) on ws: conc 16 -5.9 %.
enum class SmallMKernel { kNone, kV1, kV2, kWs };

inline constexpr int kSmallMWsMinStripes = 4;
// Production small-M impl (former gemm.nvfp4_smallm_impl): 1 = W4A16 dequant+HMMA, 2 = v2 only, 3 = v2 / ws
// as above. smallm_kernel_for keeps 1 and 2 for the A16 instrument and the kernel tests.
inline constexpr int kSmallMImpl = 3;

inline SmallMKernel smallm_kernel_for(int impl, int N_total, int K, bool all_n64, bool all_ws,
                                      bool siblings) {
    const bool v2_ok = (K % 256) == 0 && all_n64;
    if (impl == 3) {
        const int stripes = v2_ok ? gemm_nvfp4_smallm_v2_stripes(N_total, K) : 0;
        if (v2_ok && (stripes == 1 || (!siblings && stripes < kSmallMWsMinStripes)))
            return SmallMKernel::kV2;
        if (all_ws)
            return SmallMKernel::kWs;
        if (v2_ok)
            return SmallMKernel::kV2;
    } else if (impl == 2 && v2_ok) {
        return SmallMKernel::kV2;
    }
    return (K % 128) == 0 ? SmallMKernel::kV1 : SmallMKernel::kNone;
}

// Split-K workspace bytes the chosen kernel reads (ws and refusals: none).
inline size_t smallm_workspace_bytes(SmallMKernel k, int N, int K) {
    switch (k) {
        case SmallMKernel::kV2:
            return gemm_nvfp4_smallm_v2_workspace_bytes(N, K);
        case SmallMKernel::kV1:
            return gemm_nvfp4_smallm_workspace_bytes(N);
        default:
            return 0;
    }
}

// One small-M launch on already-quantized activations; beta 0 or 1. False: the kernel refused.
[[nodiscard]] inline bool smallm_launch_a4(SmallMKernel k, const NvFP4QuantResult& w,
                                           const NvFP4QuantResult& xq, half* y, int M, int N, int K, void* ws,
                                           float beta, cudaStream_t stream) {
    switch (k) {
        case SmallMKernel::kWs:
            return gemm_nvfp4_smallm_ws(w, xq, y, M, N, K, beta, stream);
        case SmallMKernel::kV2:
            return gemm_nvfp4_smallm_v2_a4(w, xq, y, M, N, K, ws, stream, /*accumulate=*/beta == 1.0f);
        case SmallMKernel::kV1:
            return gemm_nvfp4_smallm_a4(w, xq, y, M, N, K, ws, stream, /*accumulate=*/beta == 1.0f);
        default:
            return false;
    }
}

inline SmallMKernel smallm_kernel_for(int impl, int N, int K) {
    return smallm_kernel_for(impl, N, K, (N % 64) == 0, gemm_nvfp4_smallm_ws_supports(N, K),
                             /*siblings=*/false);
}

}  // namespace imp
