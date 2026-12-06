#pragma once

// MoE decode rows: the routing permute, the per-launch imbalance counters, the gate/up SFA offsets and the
// gate/up NVFP4 SfAtom quantize in one launch. Replaces moe_permute (hist + scatter), moe_imbalance_kernel,
// compute_M_per_and_sfa_offsets_device and quantize_fp16_to_nvfp4_sfatom_moe_gather with the same bytes.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace imp {

// Gate/up input quantize of the grouped NVFP4 decode GEMM (moe_runner_grouped.cpp GateUpInput, no zero pass).
struct MoeRouteQuantOut {
    const half* x = nullptr;         // [n_tokens, K] FP16 rows in token order
    uint8_t* packed = nullptr;       // [n_tokens * top_k, K / 2] expert-sorted FP4 rows
    uint8_t* sf_base = nullptr;      // SfAtom slabs, expert e at sf_base + sfa_offsets[e]
    uint8_t** sfa_bases = nullptr;   // [n_experts] sf_base + sfa_offsets[e]
    int32_t* M_per = nullptr;        // [n_experts]
    int64_t* sfa_offsets = nullptr;  // [n_experts + 1]
    int K = 0;                       // multiple of 16
    float act_scale = 1.0f;          // MoEWorkspace::ActScales::gu
};

struct MoeRoutePermuteArgs {
    const int32_t* expert_indices = nullptr;  // [n_tokens * top_k], topk output
    int n_tokens = 0;
    int top_k = 0;
    int n_experts = 0;
    int32_t* sorted_token_ids = nullptr;   // [n_tokens * top_k]
    int32_t* sorted_flat_idx = nullptr;    // [n_tokens * top_k]
    int32_t* expert_offsets = nullptr;     // [n_experts + 1]
    int32_t* token_to_expanded = nullptr;  // [n_tokens * top_k]
    unsigned int* imb_slot = nullptr;      // this layer's 4 moe_imbalance counters, or null
    MoeRouteQuantOut q;
};

// Caps of the one-pass smem permute: n_tokens * top_k <= 1024, n_experts <= 512.
[[nodiscard]] bool moe_route_permute_quant_supported(int n_tokens, int top_k, int n_experts, int K);

// One PDL launch (waits on the topk grid). false = refused before any launch: run the 4-kernel chain.
[[nodiscard]] bool moe_route_permute_quant(const MoeRoutePermuteArgs& a, cudaStream_t stream);

}  // namespace imp
