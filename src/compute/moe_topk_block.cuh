#pragma once

// One block's softmax + top-k of one router row (BLOCK_SIZE threads): the code topk_gating_kernel runs,
// shared with the device expert cache resolve kernel (expert_cache_device.cu), which routes a decode row
// itself so the top-k launch drops out (B-59). One source, so both produce the same bits.

#include "compute/moe_routing_internal.cuh"
#include "compute/warp_reduce.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cfloat>
#include <cstdint>

namespace imp {

// Router logit as fp32: an fp16 logit widens exactly, so fp16 and fp16_to_fp32'd input give the same bits.
__device__ __forceinline__ float gating_logit(float v) { return v; }
__device__ __forceinline__ float gating_logit(half v) { return __half2float(v); }

// Softmax gating (Mixtral, DeepSeek, etc.) into s_probs; s_warp holds BLOCK_SIZE / WARP_SIZE floats.
template <class LogitT>
__device__ __forceinline__ void gating_softmax_probs(const LogitT* __restrict__ logits, int n_experts,
                                                     float* s_probs, float* s_warp) {
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;
    // Step 1: Find max for numerical stability
    float local_max = -FLT_MAX;
    for (int i = tid; i < n_experts; i += blockDim.x) {
        local_max = fmaxf(local_max, gating_logit(logits[i]));
    }
    local_max = warp_reduce_max(local_max);

    if (lane_id == 0)
        s_warp[warp_id] = local_max;
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane_id < NUM_WARPS) ? s_warp[lane_id] : -FLT_MAX;
        val = warp_reduce_max(val);
        if (lane_id == 0)
            s_warp[0] = val;
    }
    __syncthreads();
    float gmax = s_warp[0];
    // Every warp must read the max before warp 0 overwrites slot 0 with its partial sum:
    // without this barrier a late warp took a sum as the max and top-k picked wrong experts.
    __syncthreads();

    // Step 2: Compute exp and sum for softmax
    float local_sum = 0.0f;
    for (int i = tid; i < n_experts; i += blockDim.x) {
        local_sum += expf(gating_logit(logits[i]) - gmax);
    }
    local_sum = warp_reduce_sum(local_sum);

    if (lane_id == 0)
        s_warp[warp_id] = local_sum;
    __syncthreads();
    if (warp_id == 0) {
        float val = (lane_id < NUM_WARPS) ? s_warp[lane_id] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane_id == 0)
            s_warp[0] = val;
    }
    __syncthreads();
    float inv_sum = 1.0f / s_warp[0];

    // Step 3: Compute softmax probabilities
    for (int i = tid; i < n_experts; i += blockDim.x) {
        s_probs[i] = expf(gating_logit(logits[i]) - gmax) * inv_sum;
    }
}

// Sigmoid gating (Nemotron-H, Kimi-Linear) into s_probs; with a selection-only score bias also
// s_sel[i] = s_probs[i] + bias[i] (the weights stay unbiased). Strided over the launching block or warp.
template <class LogitT>
__device__ __forceinline__ void gating_sigmoid_probs(const LogitT* __restrict__ logits, int n_experts,
                                                     const half* __restrict__ score_bias, float* s_probs,
                                                     float* s_sel) {
    for (int i = static_cast<int>(threadIdx.x); i < n_experts; i += static_cast<int>(blockDim.x)) {
        const float p = 1.0f / (1.0f + expf(-gating_logit(logits[i])));
        s_probs[i] = p;
        if (score_bias)
            s_sel[i] = p + __half2float(score_bias[i]);
    }
}

// gating_softmax_probs from one warp for n_experts <= BLOCK_SIZE: lane l stands in for thread 32 w + l of
// every block warp w, each block reduction runs as the same xor butterfly over the same 32 inputs, so the
// probabilities carry the block form's bits without a block barrier.
template <class LogitT>
__device__ __forceinline__ void gating_softmax_probs_warp(const LogitT* __restrict__ logits, int n_experts,
                                                          float* s_probs) {
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    const int lane = static_cast<int>(threadIdx.x);
    float lg[NUM_WARPS];
#pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        const int e = lane + (w * WARP_SIZE);
        lg[w] = e < n_experts ? gating_logit(logits[e]) : 0.0f;
    }
    float part = -FLT_MAX;
#pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        const float m = warp_reduce_max(lane + (w * WARP_SIZE) < n_experts ? fmaxf(-FLT_MAX, lg[w])
                                                                           : -FLT_MAX);
        if (lane == w)
            part = m;
    }
    const float gmax = warp_reduce_max(part);
    part = 0.0f;
#pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        float ls = 0.0f;
        if (lane + (w * WARP_SIZE) < n_experts)
            ls += expf(lg[w] - gmax);
        const float s = warp_reduce_sum(ls);
        if (lane == w)
            part = s;
    }
    const float inv_sum = 1.0f / warp_reduce_sum(part);
#pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
        const int e = lane + (w * WARP_SIZE);
        if (e < n_experts)
            s_probs[e] = expf(lg[w] - gmax) * inv_sum;
    }
}
// Experts per lane of the one-warp top-k: routers up to 32 * 16 = 512 experts take it.
inline constexpr int kWarpTopkSlots = 16;
static_assert(BLOCK_SIZE == 8 * WARP_SIZE && kWarpTopkSlots == 16,
              "slot order below assumes 8 warps, j < 16");

// The block form's pick order: larger score first; a tie goes by (warp, lane, j / 8) of the owning thread
// (tid = e % BLOCK_SIZE, warp = j % 8 for e = lane + 32 * j). An xor butterfly keeps its own side on a
// tie, so warps and lanes rank by their 5-bit reversed index; owned slots scan j / 8 upwards.
// Lane slot q holds j = bitrev4(q): inside one lane that order is ascending, so the lane scan needs `>`
// only and the key rides the butterfly.
__device__ __forceinline__ int topk_slot_j(int q) {
    return static_cast<int>(__brev(static_cast<unsigned>(q)) >> 28);
}
__device__ __forceinline__ int topk_rev5(int x) {
    return static_cast<int>(__brev(static_cast<unsigned>(x)) >> 27);
}

// topk_select_block's picks from warp 0 alone: no block barrier per round, same total order, so the same
// indices and values.
__device__ __forceinline__ void topk_select_warp(const float* sel, const float* unbiased, int n_experts,
                                                 int top_k, int32_t* s_topk_idx, float* s_topk_val) {
    if (threadIdx.x < WARP_SIZE) {
        const int lane = static_cast<int>(threadIdx.x);
        const int lane_key = topk_rev5(lane) << 4;
        float v[kWarpTopkSlots];
#pragma unroll
        for (int q = 0; q < kWarpTopkSlots; ++q) {
            const int e = lane + (topk_slot_j(q) * WARP_SIZE);
            v[q] = e < n_experts ? sel[e] : -FLT_MAX;
        }
        for (int k = 0; k < top_k; ++k) {
            float bv = v[0];
            int bq = 0;
#pragma unroll
            for (int q = 1; q < kWarpTopkSlots; ++q) {
                if (v[q] > bv) {
                    bv = v[q];
                    bq = q;
                }
            }
            const int j = topk_slot_j(bq);
            int bk = (topk_rev5(j % 8) << 9) | lane_key | (j / 8);
#pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFF, bv, off);
                const int ok = __shfl_xor_sync(0xFFFFFFFF, bk, off);
                if (ov > bv || (ov == bv && ok < bk)) {
                    bv = ov;
                    bk = ok;
                }
            }
            const int win_lane = topk_rev5((bk >> 4) & 31);
            const int e = win_lane + (WARP_SIZE * topk_rev5(bk >> 9)) + (BLOCK_SIZE * (bk & 15));
            if (lane == 0) {
                s_topk_idx[k] = e;
                s_topk_val[k] = unbiased ? unbiased[e] : bv;
            }
            if (lane == win_lane) {
#pragma unroll
                for (int q = 0; q < kWarpTopkSlots; ++q)
                    if (q == bq)
                        v[q] = -FLT_MAX;
            }
        }
    }
    __syncthreads();
}

// The block form (every round a block argmax and two barriers): routers wider than the warp form.
__device__ __forceinline__ void topk_select_block_wide(const float* sel, const float* unbiased, int n_experts,
                                                       int top_k, int32_t* s_topk_idx, float* s_topk_val) {
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    __shared__ float s_warp_max[NUM_WARPS];
    __shared__ int s_warp_argmax[NUM_WARPS];
    const int tid = threadIdx.x;
    const int warp_id = tid / WARP_SIZE;
    const int lane_id = tid % WARP_SIZE;

    // Strided ownership tid + j*BLOCK_SIZE (moe_routing_internal.cuh): one expert per thread
    // capped the search at 255 on the 512-expert Qwen3.8-Flash-Next router.
    float my_vals[kTopkSlotsPerThread];
    topk_load_slots(sel, n_experts, tid, my_vals);

    for (int k = 0; k < top_k; k++) {
        float wmax;
        int widx;
        topk_owned_argmax(my_vals, tid, wmax, widx);
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            float other_val = __shfl_xor_sync(0xFFFFFFFF, wmax, off);
            int other_idx = __shfl_xor_sync(0xFFFFFFFF, widx, off);
            if (other_val > wmax) {
                wmax = other_val;
                widx = other_idx;
            }
        }

        // Write per-warp results
        if (lane_id == 0) {
            s_warp_max[warp_id] = wmax;
            s_warp_argmax[warp_id] = widx;
        }
        __syncthreads();

        // First warp reduces across all warps
        if (warp_id == 0) {
            float v = (lane_id < NUM_WARPS) ? s_warp_max[lane_id] : -FLT_MAX;
            int ix = (lane_id < NUM_WARPS) ? s_warp_argmax[lane_id] : -1;
#pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFF, v, off);
                int oi = __shfl_xor_sync(0xFFFFFFFF, ix, off);
                if (ov > v) {
                    v = ov;
                    ix = oi;
                }
            }
            if (lane_id == 0) {
                s_topk_idx[k] = ix;
                s_topk_val[k] = unbiased ? unbiased[ix] : v;
            }
        }
        __syncthreads();

        // Mask out the selected expert so it won't be picked again
        topk_clear_slot(my_vals, s_topk_idx[k], tid);
    }
}

// Score bits made monotonic, -0 counted as +0 (as `>` does); 0 is left for lanes past n_experts.
__device__ __forceinline__ uint32_t topk_rank_ord(float v) {
    const uint32_t b = __float_as_uint(v == 0.0f ? 0.0f : v);
    return max((b & 0x80000000u) ? ~b : (b | 0x80000000u), 1u);
}

// The warp form's total order as one 64-bit word per expert e = lane + 32 * j, larger = picked first:
// topk_rank_ord, then the inverted butterfly key.
__device__ __forceinline__ unsigned long long topk_rank_word(uint32_t ord, int e) {
    const int lane = e % WARP_SIZE;
    const int j = e / WARP_SIZE;
    const int key = (topk_rev5(j % 8) << 9) | (topk_rev5(lane) << 4) | (j / 8);
    return (static_cast<unsigned long long>(ord) << 32) | static_cast<uint32_t>(0xFFFF - key);
}

// In-warp rank of this lane's order word. One warp shares j: a tie goes by the reversed lane alone, so the
// partner lane ^ o wins it when this lane has a 1 at the lowest set bit of o (the first bit the reversal
// compares).
__device__ __forceinline__ int topk_warp_rank(uint32_t ord, int lane) {
    int r = 0;
#pragma unroll
    for (int o = 1; o < WARP_SIZE; ++o) {
        const uint32_t oo = __shfl_xor_sync(0xFFFFFFFF, ord, o);
        r += static_cast<int>(oo > ord || (oo == ord && (lane & (o & -o)) != 0));
    }
    return r;
}

// topk_select_warp's picks by rank instead of top_k serial rounds (Qwen4-35B-A3B router, 256 experts,
// top-8: 2.2 us -> one barrier): a warp keeps its top_k by in-warp rank, the 8 * top_k candidates count
// who beats them. Same order, same indices and values. n_experts <= BLOCK_SIZE, top_k <= WARP_SIZE.
__device__ __forceinline__ void topk_select_rank(const float* sel, const float* unbiased, int n_experts,
                                                 int top_k, int32_t* s_topk_idx, float* s_topk_val) {
    constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
    __shared__ unsigned long long s_cand[NUM_WARPS * WARP_SIZE];
    __shared__ int s_cand_e[NUM_WARPS * WARP_SIZE];
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % WARP_SIZE;
    const uint32_t ord = tid < n_experts ? topk_rank_ord(sel[tid]) : 0u;
    const int r = topk_warp_rank(ord, lane);
    if (r < top_k) {
        s_cand[((tid / WARP_SIZE) * top_k) + r] = topk_rank_word(ord, tid);
        s_cand_e[((tid / WARP_SIZE) * top_k) + r] = tid;
    }
    __syncthreads();
    const int n_cand = NUM_WARPS * top_k;
    constexpr int kParts = 4;  // threads per candidate while n_cand <= BLOCK_SIZE / kParts
    if (n_cand * kParts <= BLOCK_SIZE) {
        const int c = tid / kParts;
        int g = 0;
        unsigned long long wc = 0;
        if (c < n_cand) {
            wc = s_cand[c];
            for (int q = tid % kParts; q < n_cand; q += kParts)
                g += static_cast<int>(s_cand[q] > wc);
        }
        g += __shfl_xor_sync(0xFFFFFFFF, g, 1);
        g += __shfl_xor_sync(0xFFFFFFFF, g, 2);
        const int e = c < n_cand ? s_cand_e[c] : n_experts;
        if (tid % kParts == 0 && g < top_k && e < n_experts) {
            s_topk_idx[g] = e;
            s_topk_val[g] = unbiased ? unbiased[e] : sel[e];
        }
    } else if (tid < n_cand) {
        const unsigned long long wc = s_cand[tid];
        int g = 0;
        for (int q = 0; q < n_cand; ++q)
            g += static_cast<int>(s_cand[q] > wc);
        const int e = s_cand_e[tid];
        if (g < top_k && e < n_experts) {
            s_topk_idx[g] = e;
            s_topk_val[g] = unbiased ? unbiased[e] : sel[e];
        }
    }
    __syncthreads();
}

// Parallel top-k over sel[n_experts] (shared memory, written before a barrier): block-wide argmax,
// record, mask out, top_k times. s_topk_val[k] = unbiased[idx] when unbiased is set (score_bias:
// select on biased scores, weight with unbiased ones), else the selected score. Up to 256 experts
// (top_k <= 32) topk_select_rank picks, up to 512 topk_select_warp.
__device__ __forceinline__ void topk_select_block(const float* sel, const float* unbiased, int n_experts,
                                                  int top_k, int32_t* s_topk_idx, float* s_topk_val) {
    if (n_experts <= BLOCK_SIZE && top_k <= WARP_SIZE) {
        topk_select_rank(sel, unbiased, n_experts, top_k, s_topk_idx, s_topk_val);
        return;
    }
    if (n_experts <= WARP_SIZE * kWarpTopkSlots) {
        topk_select_warp(sel, unbiased, n_experts, top_k, s_topk_idx, s_topk_val);
        return;
    }
    topk_select_block_wide(sel, unbiased, n_experts, top_k, s_topk_idx, s_topk_val);
}

// Thread 0: normalise the selected weights and write one token's row.
__device__ __forceinline__ void gating_write_topk(const int32_t* s_topk_idx, const float* s_topk_val,
                                                  int top_k, bool normalize_weights, int32_t* indices_row,
                                                  float* weights_row) {
    float multiplier = 1.0f;
    if (normalize_weights) {
        float norm = 0.0f;
        for (int j = 0; j < top_k; ++j)
            norm += s_topk_val[j];
        multiplier = (norm > 0.0f) ? (1.0f / norm) : 1.0f;
    }
    for (int j = 0; j < top_k; ++j) {
        indices_row[j] = s_topk_idx[j];
        weights_row[j] = s_topk_val[j] * multiplier;
    }
}

}  // namespace imp
