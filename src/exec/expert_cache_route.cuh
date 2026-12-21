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

// Verify rows: the softmax top-k of n_rows routers with n_experts <= BLOCK_SIZE, bitwise resolve_route_row
// per row. The rows share every barrier; warp r runs row r's block-wide reductions.
struct RouteRowsProbs {
    float p[kDevRouteMaxRows];  // this thread's expert, per row
};

__device__ __forceinline__ RouteRowsProbs resolve_route_rows_probs(const DevRouteTopk& rt, int n_experts,
                                                                   int n_rows) {
    constexpr int kWarps = BLOCK_SIZE / WARP_SIZE;
    __shared__ float s_part[kDevRouteMaxRows][kWarps];
    __shared__ float s_max[kDevRouteMaxRows];
    __shared__ float s_sum[kDevRouteMaxRows];
    const int tid = static_cast<int>(threadIdx.x), warp = tid / WARP_SIZE, lane = tid % WARP_SIZE;
    const bool mine = tid < n_experts;
    RouteRowsProbs out;
#pragma unroll
    for (int r = 0; r < kDevRouteMaxRows; ++r)
        out.p[r] = mine && r < n_rows ? rt.logits[(r * n_experts) + tid] : -FLT_MAX;
#pragma unroll
    for (int r = 0; r < kDevRouteMaxRows; ++r) {
        const float m = warp_reduce_max(fmaxf(-FLT_MAX, out.p[r]));
        if (lane == 0)
            s_part[r][warp] = m;
    }
    __syncthreads();
    if (warp < n_rows) {
        const float m = warp_reduce_max(lane < kWarps ? s_part[warp][lane] : -FLT_MAX);
        if (lane == 0)
            s_max[warp] = m;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < kDevRouteMaxRows; ++r) {
        out.p[r] = mine && r < n_rows ? expf(out.p[r] - s_max[r]) : 0.0f;
        const float s = warp_reduce_sum(out.p[r]);
        if (lane == 0)
            s_part[r][warp] = s;
    }
    __syncthreads();
    if (warp < n_rows) {
        const float s = warp_reduce_sum(lane < kWarps ? s_part[warp][lane] : 0.0f);
        if (lane == 0)
            s_sum[warp] = s;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < kDevRouteMaxRows; ++r)
        if (r < n_rows)
            out.p[r] *= 1.0f / s_sum[r];
    return out;
}

// topk_select_rank's picks for every row at once (n_rows * 8 * top_k <= BLOCK_SIZE candidates), then
// resolve_route_pick's normalised weights. s_idx [n_rows * top_k].
__device__ __forceinline__ void resolve_route_rows_pick(const DevRouteTopk& rt, const RouteRowsProbs& pr,
                                                        int n_experts, int top_k, int n_rows, int* s_idx) {
    __shared__ unsigned long long s_cand[BLOCK_SIZE];
    __shared__ int s_cand_e[BLOCK_SIZE];
    __shared__ float s_topv[kDevExpertMaxTopK * kDevRouteMaxRows];
    const int tid = static_cast<int>(threadIdx.x), warp = tid / WARP_SIZE, lane = tid % WARP_SIZE;
    const int n_cand = (BLOCK_SIZE / WARP_SIZE) * top_k;  // per row
#pragma unroll
    for (int r = 0; r < kDevRouteMaxRows; ++r) {
        if (r >= n_rows)
            break;
        const uint32_t ord = tid < n_experts ? topk_rank_ord(pr.p[r]) : 0u;
        const int rank = topk_warp_rank(ord, lane);
        if (rank < top_k) {
            const int c = (r * n_cand) + (warp * top_k) + rank;
            s_cand[c] = topk_rank_word(ord, tid);
            s_cand_e[c] = tid;
        }
    }
    __syncthreads();
    const int r = tid / n_cand;
    if (r < n_rows) {
        const unsigned long long* row = s_cand + (static_cast<ptrdiff_t>(r) * n_cand);
        const unsigned long long wc = s_cand[tid];
        int g = 0;
        for (int q = 0; q < n_cand; ++q)
            g += static_cast<int>(row[q] > wc);
        const int e = s_cand_e[tid];
        if (g < top_k && e < n_experts) {
            s_idx[(r * top_k) + g] = e;
            // topk_rank_ord of a probability (>= 0) is its bits with the sign set.
            s_topv[(r * top_k) + g] = __uint_as_float(static_cast<uint32_t>(wc >> 32) & 0x7fffffffu);
        }
    }
    __syncthreads();
    if (tid < n_rows * top_k) {
        const float* topv = s_topv + (static_cast<ptrdiff_t>(tid / top_k) * top_k);
        float multiplier = 1.0f;
        if (rt.normalize) {
            float norm = 0.0f;
            for (int q = 0; q < top_k; ++q)
                norm += topv[q];
            multiplier = (norm > 0.0f) ? (1.0f / norm) : 1.0f;
        }
        float w = s_topv[tid] * multiplier;
        if (rt.scale != 1.0f)
            w *= rt.scale;
        rt.indices[tid] = s_idx[tid];
        rt.weights[tid] = w;
    }
}

}  // namespace imp
