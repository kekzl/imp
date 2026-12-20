#pragma once

// Phase 0 of expert_cache_resolve_kernel: one decode row's router top-k with topk_gating_kernel's code
// (moe_topk_block.cuh: softmax, or sigmoid with a selection-only bias), then expert_weights_scale as
// scale_fp32_kernel applies it. Block-wide, BLOCK_SIZE threads; s_scores holds n_experts floats, twice
// with a bias (<= kDevRouteMaxScores). Kimi-Linear-48B-A3B decode: 3.54 + 0.5 us of separate launches per
// layer.

#include "compute/moe_topk_block.cuh"
#include "exec/expert_cache_device.h"

namespace imp {

// The scores, ending on a barrier. The resolve kernel issues its table loads after it: a warp's loads
// return in order, so a cold table load issued first held the logits back (softmax 768 -> 1216 ns).
__device__ __forceinline__ void resolve_route_probs(const DevRouteTopk& rt, int n_experts, float* s_scores,
                                                    float* s_warp) {
    float* s_sel = rt.score_bias ? s_scores + n_experts : s_scores;  // selection scores
    if (rt.sigmoid)
        gating_sigmoid_probs(rt.logits, n_experts, rt.score_bias, s_scores, s_sel);
    else
        gating_softmax_probs(rt.logits, n_experts, s_scores, s_warp);
    __syncthreads();
}

// The picks and the row write: gating_write_topk + scale_fp32_kernel, one thread per pick (same sum
// order, same bits).
__device__ __forceinline__ void resolve_route_pick(const DevRouteTopk& rt, int n_experts, int top_k,
                                                   float* s_scores, int* s_idx, float* s_topv) {
    float* s_sel = rt.score_bias ? s_scores + n_experts : s_scores;
    topk_select_block(s_sel, rt.score_bias ? s_scores : nullptr, n_experts, top_k, s_idx, s_topv);
    const int j = static_cast<int>(threadIdx.x);
    if (j < top_k) {
        float multiplier = 1.0f;
        if (rt.normalize) {
            float norm = 0.0f;
            for (int q = 0; q < top_k; ++q)
                norm += s_topv[q];
            multiplier = (norm > 0.0f) ? (1.0f / norm) : 1.0f;
        }
        float w = s_topv[j] * multiplier;
        if (rt.scale != 1.0f)
            w *= rt.scale;  // after the normalisation
        rt.indices[j] = s_idx[j];
        rt.weights[j] = w;
    }
}

__device__ __forceinline__ void resolve_route_row(const DevRouteTopk& rt, int n_experts, int top_k,
                                                  float* s_scores, float* s_warp, int* s_idx, float* s_topv) {
    resolve_route_probs(rt, n_experts, s_scores, s_warp);
    resolve_route_pick(rt, n_experts, top_k, s_scores, s_idx, s_topv);
}

}  // namespace imp
