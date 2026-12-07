// Router softmax / sigmoid + top-k per token (topk_gating_kernel, moved verbatim from moe_routing.cu) and its
// one-warp form for routers up to BLOCK_SIZE experts without group limits (topk_gating_warp_kernel).
#include "compute/moe_group_limit.h"
#include "compute/moe_routing.h"
#include "compute/moe_routing_internal.cuh"
#include "compute/moe_topk_block.cuh"
#include "compute/warp_reduce.cuh"
#include "core/logging.h"
#include "core/pdl_device.cuh"
#include "core/pdl_launch.cuh"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>

namespace imp {

// Top-k gating: one block per token, processes gate_logits[n_experts], softmax, top-k
// select, normalize weights.
// expert_indices[token*top_k+j] = j-th selected expert; expert_weights[...] = its normalized weight.

// Group-limited routing: experts of groups outside the topk_group best leave the selection scores.
// Block-uniform; the launcher has validated the group geometry.
__device__ void apply_group_limit(float* sel, int n_experts, MoeGroupLimit grp) {
    __shared__ unsigned char s_keep[kMoeMaxGroups];
    if (threadIdx.x == 0)
        (void)moe_group_limit_mask(sel, n_experts, grp, s_keep);
    __syncthreads();
    const int gs = n_experts / grp.n_group;
    for (int i = threadIdx.x; i < n_experts; i += blockDim.x)
        if (!s_keep[i / gs])
            sel[i] = -FLT_MAX;
    __syncthreads();
}

template <class LogitT>
__global__ void topk_gating_kernel(const LogitT* __restrict__ gate_logits, int n_experts, int top_k,
                                   int32_t* __restrict__ expert_indices, float* __restrict__ expert_weights,
                                   bool use_sigmoid, bool normalize_weights,
                                   const half* __restrict__ score_bias, MoeGroupLimit grp) {
    const int token = blockIdx.x;
    const int tid = threadIdx.x;
    const LogitT* logits = gate_logits + (static_cast<int64_t>(token) * n_experts);
    pdl_wait();  // gate_logits is the router GEMV's output

    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    __shared__ float s_warp[NUM_WARPS];

    extern __shared__ char smem_raw[];
    float* s_probs = reinterpret_cast<float*>(smem_raw);
    // When using score_bias, we need a second array for selection scores
    // s_probs holds unbiased scores (used for weight values)
    // s_sel_probs holds biased scores (used for top-k selection)
    float* s_sel_probs = s_probs + (score_bias ? n_experts : 0);
    float* s_topk_val = s_probs + (score_bias ? 2 * n_experts : n_experts);
    int32_t* s_topk_idx = reinterpret_cast<int32_t*>(s_topk_val + top_k);

    if (use_sigmoid) {
        // --- Sigmoid gating (Nemotron-H): prob_i = sigmoid(logit_i) ---
        for (int i = tid; i < n_experts; i += blockDim.x) {
            float p = 1.0f / (1.0f + expf(-gating_logit(logits[i])));
            s_probs[i] = p;
            if (score_bias) {
                // Bias is added to sigmoid outputs for selection only
                s_sel_probs[i] = p + __half2float(score_bias[i]);
            }
        }
    } else {
        gating_softmax_probs(logits, n_experts, s_probs, s_warp);
    }
    __syncthreads();
    if (grp.active())
        apply_group_limit(score_bias ? s_sel_probs : s_probs, n_experts, grp);

    // With score_bias: select on biased scores (s_sel_probs) but weight values use UNBIASED scores (s_probs).
    topk_select_block(score_bias ? s_sel_probs : s_probs, score_bias ? s_probs : nullptr, n_experts, top_k,
                      s_topk_idx, s_topk_val);
    const ptrdiff_t row = static_cast<ptrdiff_t>(token) * top_k;
    if (tid == 0)
        gating_write_topk(s_topk_idx, s_topk_val, top_k, normalize_weights, expert_indices + row,
                          expert_weights + row);
}

// topk_gating_kernel from one warp (no block barrier): n_experts <= BLOCK_SIZE, no group limit. Same bits
// (gating_softmax_probs_warp, topk_select_warp). Gemma-4-26B-A4B decode, 128 experts: the block form took
// 4.75 us per layer.
template <class LogitT>
__global__ void __launch_bounds__(WARP_SIZE) topk_gating_warp_kernel(const LogitT* __restrict__ gate_logits,
                                                                     int n_experts, int top_k,
                                                                     int32_t* __restrict__ expert_indices,
                                                                     float* __restrict__ expert_weights,
                                                                     bool use_sigmoid, bool normalize_weights,
                                                                     const half* __restrict__ score_bias) {
    const int token = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const LogitT* logits = gate_logits + (static_cast<int64_t>(token) * n_experts);
    pdl_wait();  // gate_logits is the router GEMV's output

    extern __shared__ char smem_raw[];
    float* s_probs = reinterpret_cast<float*>(smem_raw);
    float* s_sel_probs = s_probs + (score_bias ? n_experts : 0);
    float* s_topk_val = s_probs + (score_bias ? 2 * n_experts : n_experts);
    int32_t* s_topk_idx = reinterpret_cast<int32_t*>(s_topk_val + top_k);

    if (use_sigmoid) {
        for (int i = lane; i < n_experts; i += WARP_SIZE) {
            float p = 1.0f / (1.0f + expf(-gating_logit(logits[i])));
            s_probs[i] = p;
            if (score_bias)
                s_sel_probs[i] = p + __half2float(score_bias[i]);
        }
    } else {
        gating_softmax_probs_warp(logits, n_experts, s_probs);
    }
    __syncwarp();
    topk_select_warp(score_bias ? s_sel_probs : s_probs, score_bias ? s_probs : nullptr, n_experts, top_k,
                     s_topk_idx, s_topk_val);
    const ptrdiff_t row = static_cast<ptrdiff_t>(token) * top_k;
    if (lane == 0)
        gating_write_topk(s_topk_idx, s_topk_val, top_k, normalize_weights, expert_indices + row,
                          expert_weights + row);
}

namespace {
template <class LogitT>
void launch_topk_gating(const TopkGatingLaunch& a, size_t smem, cudaStream_t stream, bool block_form) {
    const auto* logits = static_cast<const LogitT*>(a.logits);
    const auto* bias = static_cast<const half*>(a.score_bias);
    if (!block_form && !a.grp.active() && a.n_experts <= BLOCK_SIZE) {
        pdl::enable_kernel(topk_gating_warp_kernel<LogitT>);
        pdl::launch(topk_gating_warp_kernel<LogitT>, dim3(a.n_tokens), dim3(WARP_SIZE), smem, stream, logits,
                    a.n_experts, a.top_k, a.expert_indices, a.expert_weights, a.use_sigmoid,
                    a.normalize_weights, bias);
    } else {
        pdl::enable_kernel(topk_gating_kernel<LogitT>);
        pdl::launch(topk_gating_kernel<LogitT>, dim3(a.n_tokens), dim3(BLOCK_SIZE), smem, stream, logits,
                    a.n_experts, a.top_k, a.expert_indices, a.expert_weights, a.use_sigmoid,
                    a.normalize_weights, bias, a.grp);
    }
    IMP_CUDA_CHECK_LAUNCH();
}
}  // namespace

void topk_gating_launch(const TopkGatingLaunch& a, cudaStream_t stream, bool block_form) {
    const size_t smem = (static_cast<size_t>(a.n_experts) * (a.score_bias ? 2 : 1) * sizeof(float)) +
                        (static_cast<size_t>(a.top_k) * sizeof(float)) +
                        (static_cast<size_t>(a.top_k) * sizeof(int32_t));
    if (a.logits_f16)
        launch_topk_gating<half>(a, smem, stream, block_form);
    else
        launch_topk_gating<float>(a, smem, stream, block_form);
}

}  // namespace imp
