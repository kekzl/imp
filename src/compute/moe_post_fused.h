#pragma once

// MoE tail of decode rows in one launch, bit-identical per row to the 3-4 launches it replaces:
//   moe_scatter_fused_residual(residual = null) -> elementwise_add(h, shared) -> elementwise_add(h, r)
//   [-> hc_write(hc_hidden, h, hc_mixed, hc_inj)]
// Every FP16 rounding stays where the old sequence has it (FP32 weighted sum, half, +shared, +r).

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace imp {

struct MoePostFusedArgs {
    const half* expert_output = nullptr;         // [expanded, d], the down GEMM output
    const int32_t* token_to_expanded = nullptr;  // [n * top_k]; null: row t * top_k + k (n = 1 decode order)
    const float* expert_weights = nullptr;       // [n * top_k]
    const half* shared = nullptr;                // [n, d], shared expert output
    const half* residual = nullptr;              // [n, d]
    half* out = nullptr;                         // [n, d], h
    // Gated residual (Qwen4Exp), all three or none: hc_hidden[t, s*d + j] += half(out - mixed)[t, j] *
    // inj[t, s], the hc_write kernel's math.
    half* hc_hidden = nullptr;       // [n, hc * d]
    const half* hc_mixed = nullptr;  // [n, d]
    const half* hc_inj = nullptr;    // [n, hc]
    int n = 0;
    int d = 0;
    int top_k = 0;
    int hc = 0;
};

// Shape and alignment the kernel serves: n >= 1, 1 <= top_k <= 8, d % 8 == 0, 16-byte aligned rows,
// hc in [1, 8] when the hc pointers are set.
[[nodiscard]] bool moe_post_fused_supported(const MoePostFusedArgs& a);

// Launches (PDL); a supported() == false argument set throws.
void moe_post_fused(const MoePostFusedArgs& a, cudaStream_t stream);

}  // namespace imp
