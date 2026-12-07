#pragma once

// Phase 0 of expert_cache_resolve_kernel: one decode row's router top-k with topk_gating_kernel's code
// (moe_topk_block.cuh: softmax, or sigmoid with a selection-only bias), then expert_weights_scale as
// scale_fp32_kernel applies it. Block-wide, BLOCK_SIZE threads; s_scores holds n_experts floats, twice
// with a bias (<= kDevRouteMaxScores). Kimi-Linear-48B-A3B decode: 3.54 + 0.5 us of separate launches per
// layer.

#include "compute/moe_topk_block.cuh"
#include "exec/expert_cache_device.h"

namespace imp {

__device__ __forceinline__ void resolve_route_row(const DevRouteTopk& rt, int n_experts, int top_k,
                                                  float* s_scores, float* s_warp, int* s_idx, float* s_topv) {
    float* s_sel = rt.score_bias ? s_scores + n_experts : s_scores;  // selection scores
    if (rt.sigmoid)
        gating_sigmoid_probs(rt.logits, n_experts, rt.score_bias, s_scores, s_sel);
    else
        gating_softmax_probs(rt.logits, n_experts, s_scores, s_warp);
    __syncthreads();
    topk_select_block(s_sel, rt.score_bias ? s_scores : nullptr, n_experts, top_k, s_idx, s_topv);
    if (threadIdx.x == 0) {
        gating_write_topk(s_idx, s_topv, top_k, rt.normalize, rt.indices, rt.weights);
        for (int j = 0; rt.scale != 1.0f && j < top_k; ++j)
            rt.weights[j] *= rt.scale;  // scale_fp32_kernel's expression, after the normalisation
    }
}

}  // namespace imp
