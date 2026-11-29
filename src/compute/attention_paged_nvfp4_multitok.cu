// NVFP4 (E2M1 + UE4M3 group scales) paged decode, 4 tokens/warp iteration. Unlike the scalar
// kernel (fully dependent chain), a warp issues K words + scales for 4 tokens before reducing,
// takes 4 independent dots, one max/rescale per group, then issues the 4 V words together.
// Unnormalized (m,l,o), one division at the end. HD=64 / 128 / 256 / 512 (1 byte / ushort / word /
// uint2 per lane), E4M3 (NVFP4) or UE8M0 (MXFP4_KV) scales; other shapes use the scalar kernel.
#include "compute/attention_paged.h"
#include "compute/attention_paged_common.cuh"
#include "core/pdl_device.cuh"
#include "compute/attention_paged_nvfp4_multitok.cuh"
#include "core/logging.h"
#include "core/process_diag.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cfloat>
#include <cstring>

namespace imp {
namespace {

using nvfp4_mt::fp4_pair_to_half2;
using nvfp4_mt::kv_scale_to_float;
using nvfp4_mt::load_packed;
using nvfp4_mt::load_q_half2;
using nvfp4_mt::packed_byte;
using nvfp4_mt::packed_row_t;

// Walk the tokens [first_tok, n_tok) of one block for this warp, TOK at a time.
// Updates the unnormalised (m_w, l_w, o_reg).
template <int HEAD_DIM, int TOK, ScaleDtype S>
__device__ __forceinline__ void nvfp4_block_multitok(
    const uint8_t* __restrict__ K_block, const uint8_t* __restrict__ V_block,
    const uint8_t* __restrict__ K_sc_block, const uint8_t* __restrict__ V_sc_block, int first_tok, int n_tok,
    int kv_slot_stride, int sc_slot_stride, int kv_head_bytes, int sc_groups, int kv_head, int lane_offset,
    int lane_group, const half2* q_h2, float scale, float softcap, float& m_w, float& l_w, float* o_reg) {
    constexpr int ELEMS = HEAD_DIM / WARP_SIZE;
    constexpr int PACK = ELEMS / 2;  // packed bytes per lane per token
    // #2218 bounded: kv_head * kv_head_bytes <= kMaxHeads * 256 = 2^20, kv_head * sc_groups <= kMaxHeads
    // * 32 = 2^17 (model_limits.h:24; callers pass HEAD_DIM / 2, / 16; HEAD_DIM <= 512 by refusal).
    // 2 * b < 2 * PACK = HEAD_DIM / 32 <= 16 (register array).
    const uint8_t* K_lane = K_block + static_cast<ptrdiff_t>(kv_head * kv_head_bytes) + (lane_offset / 2);
    const uint8_t* V_lane = V_block + static_cast<ptrdiff_t>(kv_head * kv_head_bytes) + (lane_offset / 2);
    const uint8_t* K_sc_lane = K_sc_block + static_cast<ptrdiff_t>(kv_head * sc_groups) + lane_group;
    const uint8_t* V_sc_lane = V_sc_block + static_cast<ptrdiff_t>(kv_head * sc_groups) + lane_group;
    for (int t = first_tok; t < n_tok; t += TOK) {
        packed_row_t<PACK> kw[TOK];
        uint8_t ks[TOK];
#pragma unroll
        for (int i = 0; i < TOK; i++) {
            const int ti = (t + i < n_tok) ? (t + i) : (n_tok - 1);  // clamped, masked below
            kw[i] = load_packed<PACK>(K_lane + (static_cast<int64_t>(ti) * kv_slot_stride));
            ks[i] = __ldg(K_sc_lane + (static_cast<int64_t>(ti) * sc_slot_stride));
        }
        float dot[TOK];
#pragma unroll
        for (int i = 0; i < TOK; i++) {
            // The lane's PACK pairs share one UE4M3 group scale: dot the raw
            // E2M1 values (exact in fp16) and apply the scale once.
            half2 acc = __hmul2(q_h2[0], fp4_pair_to_half2(packed_byte(kw[i], 0)));
#pragma unroll
            for (int b = 1; b < PACK; b++)
                acc = __hfma2(q_h2[b], fp4_pair_to_half2(packed_byte(kw[i], b)), acc);
            const float2 pr = __half22float2(acc);
            dot[i] = (pr.x + pr.y) * kv_scale_to_float<S>(ks[i]);
        }
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
#pragma unroll
            for (int i = 0; i < TOK; i++)
                dot[i] += __shfl_xor_sync(0xffffffffu, dot[i], off);
        }
        float m_new = m_w;
#pragma unroll
        for (int i = 0; i < TOK; i++) {
            dot[i] = apply_softcap(dot[i] * scale, softcap);
            if (t + i >= n_tok)
                dot[i] = -FLT_MAX;
            m_new = fmaxf(m_new, dot[i]);
        }
        const float alpha = expf(m_w - m_new);
        float p[TOK];
        float p_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < TOK; i++) {
            p[i] = (t + i < n_tok) ? expf(dot[i] - m_new) : 0.0f;
            p_sum += p[i];
        }
        l_w = (alpha * l_w) + p_sum;
        m_w = m_new;
        packed_row_t<PACK> vw[TOK];
        uint8_t vs[TOK];
#pragma unroll
        for (int i = 0; i < TOK; i++) {
            const int ti = (t + i < n_tok) ? (t + i) : (n_tok - 1);
            vw[i] = load_packed<PACK>(V_lane + (static_cast<int64_t>(ti) * kv_slot_stride));
            vs[i] = __ldg(V_sc_lane + (static_cast<int64_t>(ti) * sc_slot_stride));
        }
#pragma unroll
        for (int e = 0; e < ELEMS; e++)
            o_reg[e] *= alpha;
#pragma unroll
        for (int i = 0; i < TOK; i++) {
            const float w = p[i] * kv_scale_to_float<S>(vs[i]);
#pragma unroll
            for (int b = 0; b < PACK; b++) {
                const float2 vf = __half22float2(fp4_pair_to_half2(packed_byte(vw[i], b)));
                o_reg[static_cast<ptrdiff_t>(2 * b)] += w * vf.x;
                o_reg[(2 * b) + 1] += w * vf.y;
            }
        }
    }
}

template <int HEAD_DIM, ScaleDtype S>
__global__ void __launch_bounds__(BLOCK_THREADS) paged_attention_decode_nvfp4_multitok_kernel(
    const half* __restrict__ Q, const uint8_t* __restrict__ K_cache, const uint8_t* __restrict__ V_cache,
    const uint8_t* __restrict__ K_scales, const uint8_t* __restrict__ V_scales, half* __restrict__ O,
    const int* __restrict__ block_tables, const int* __restrict__ context_lens, int n_heads, int n_kv_heads,
    int block_size, float scale, int max_num_blocks, int sliding_window, float softcap,
    const half* __restrict__ attn_sinks) {
    constexpr int ELEMS = HEAD_DIM / WARP_SIZE;
    const int batch_idx = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int kv_head = head_idx / (n_heads / n_kv_heads);
    const int ctx_len = context_lens[batch_idx];
    if (ctx_len <= 0)
        return;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int lane_offset = lane_id * ELEMS;
    const int lane_group = lane_offset / 16;
    half2 q_h2[ELEMS / 2];
    load_q_half2<HEAD_DIM>(Q, batch_idx, head_idx, n_heads, lane_offset, q_h2);

    const int* bt = block_tables + ((int64_t)batch_idx * max_num_blocks);
    const int kv_head_bytes = HEAD_DIM / 2;
    const int kv_slot_stride = n_kv_heads * kv_head_bytes;
    const int kv_block_stride = block_size * kv_slot_stride;
    const int sc_groups = HEAD_DIM / 16;
    const int sc_slot_stride = n_kv_heads * sc_groups;
    const int sc_block_stride = block_size * sc_slot_stride;

    float m_w = -FLT_MAX, l_w = 0.0f;
    float o_reg[ELEMS];
#pragma unroll
    for (int i = 0; i < ELEMS; i++)
        o_reg[i] = 0.0f;
    int effective_start = 0;
    if (sliding_window > 0 && ctx_len > sliding_window)
        effective_start = ctx_len - sliding_window;
    const int first_block = effective_start / block_size;
    const int num_ctx_blocks = (ctx_len + block_size - 1) / block_size;
    for (int blk = first_block + warp_id; blk < num_ctx_blocks; blk += NUM_WARPS) {
        const int phys = bt[blk];
        if (phys < 0)
            continue;
        const int tok_start = blk * block_size;
        int n_tok = block_size;
        if (tok_start + n_tok > ctx_len)
            n_tok = ctx_len - tok_start;
        const int first_tok = (tok_start < effective_start) ? (effective_start - tok_start) : 0;
        nvfp4_block_multitok<HEAD_DIM, 4, S>(K_cache + ((int64_t)phys * kv_block_stride),
                                             V_cache + ((int64_t)phys * kv_block_stride),
                                             K_scales + ((int64_t)phys * sc_block_stride),
                                             V_scales + ((int64_t)phys * sc_block_stride), first_tok, n_tok,
                                             kv_slot_stride, sc_slot_stride, kv_head_bytes, sc_groups,
                                             kv_head, lane_offset, lane_group, q_h2, scale, softcap, m_w, l_w,
                                             o_reg);
    }
    if (l_w > 0.0f) {
        const float inv_l = 1.0f / l_w;
#pragma unroll
        for (int e = 0; e < ELEMS; e++)
            o_reg[e] *= inv_l;
    }
    pdl_trigger();  // KV walk done; the dependent o_proj may be scheduled during the reduce + O store
    extern __shared__ char smem_nvfp4_mt[];
    __syncthreads();
    crosswarp_reduce_and_write<HEAD_DIM>(reinterpret_cast<float*>(smem_nvfp4_mt), m_w, l_w, o_reg, warp_id,
                                         lane_id, lane_offset, O, batch_idx, n_heads, head_idx, attn_sinks);
}

template <int HEAD_DIM, ScaleDtype S>
__global__ void __launch_bounds__(BLOCK_THREADS) paged_attention_splitk_nvfp4_multitok_kernel(
    const half* __restrict__ Q, const uint8_t* __restrict__ K_cache, const uint8_t* __restrict__ V_cache,
    const uint8_t* __restrict__ K_scales, const uint8_t* __restrict__ V_scales,
    float* __restrict__ partial_out, const int* __restrict__ block_tables,
    const int* __restrict__ context_lens, int n_heads, int n_kv_heads, int block_size, float scale,
    int max_num_blocks, int num_splits, int sliding_window, float softcap) {
    constexpr int ELEMS = HEAD_DIM / WARP_SIZE;
    const int batch_idx = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int split_idx = blockIdx.z;
    const int kv_head = head_idx / (n_heads / n_kv_heads);
    const int ctx_len = context_lens[batch_idx];
    if (ctx_len <= 0)
        return;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int lane_offset = lane_id * ELEMS;
    const int lane_group = lane_offset / 16;
    half2 q_h2[ELEMS / 2];
    load_q_half2<HEAD_DIM>(Q, batch_idx, head_idx, n_heads, lane_offset, q_h2);

    int effective_start = 0;
    if (sliding_window > 0 && ctx_len > sliding_window)
        effective_start = ctx_len - sliding_window;
    const int first_block = effective_start / block_size;
    const int num_ctx_blocks = (ctx_len + block_size - 1) / block_size;
    const int total_blocks = num_ctx_blocks - first_block;
    const int blocks_per_split = (total_blocks + num_splits - 1) / num_splits;
    const int split_start = first_block + (split_idx * blocks_per_split);
    int split_end = split_start + blocks_per_split;
    split_end = std::min(split_end, num_ctx_blocks);
    if (split_start >= split_end) {
        write_empty_split_sentinel<HEAD_DIM>(partial_out, batch_idx, n_heads, head_idx, num_splits, split_idx,
                                             lane_offset);
        return;
    }
    const int* bt = block_tables + ((int64_t)batch_idx * max_num_blocks);
    const int kv_head_bytes = HEAD_DIM / 2;
    const int kv_slot_stride = n_kv_heads * kv_head_bytes;
    const int kv_block_stride = block_size * kv_slot_stride;
    const int sc_groups = HEAD_DIM / 16;
    const int sc_slot_stride = n_kv_heads * sc_groups;
    const int sc_block_stride = block_size * sc_slot_stride;

    float m_w = -FLT_MAX, l_w = 0.0f;
    float o_reg[ELEMS];
#pragma unroll
    for (int i = 0; i < ELEMS; i++)
        o_reg[i] = 0.0f;
    for (int blk = split_start + warp_id; blk < split_end; blk += NUM_WARPS) {
        const int phys = bt[blk];
        if (phys < 0)
            continue;
        const int tok_start = blk * block_size;
        int n_tok = block_size;
        if (tok_start + n_tok > ctx_len)
            n_tok = ctx_len - tok_start;
        const int first_tok = (tok_start < effective_start) ? (effective_start - tok_start) : 0;
        nvfp4_block_multitok<HEAD_DIM, 4, S>(K_cache + ((int64_t)phys * kv_block_stride),
                                             V_cache + ((int64_t)phys * kv_block_stride),
                                             K_scales + ((int64_t)phys * sc_block_stride),
                                             V_scales + ((int64_t)phys * sc_block_stride), first_tok, n_tok,
                                             kv_slot_stride, sc_slot_stride, kv_head_bytes, sc_groups,
                                             kv_head, lane_offset, lane_group, q_h2, scale, softcap, m_w, l_w,
                                             o_reg);
    }
    if (l_w > 0.0f) {
        const float inv_l = 1.0f / l_w;
#pragma unroll
        for (int e = 0; e < ELEMS; e++)
            o_reg[e] *= inv_l;
    }
    pdl_trigger();  // KV walk done; the dependent may be scheduled during the reduce + partial store
    extern __shared__ char smem_sk_nvfp4_mt[];
    __syncthreads();
    crosswarp_reduce_splitk<HEAD_DIM>(reinterpret_cast<float*>(smem_sk_nvfp4_mt), m_w, l_w, o_reg, warp_id,
                                      lane_id, lane_offset, partial_out, batch_idx, n_heads, head_idx,
                                      num_splits, split_idx);
}

template <int HEAD_DIM, ScaleDtype S>
void launch_multitok(const PagedDecodeArgs& a, const uint8_t* K_cache, const uint8_t* V_cache) {
    const size_t smem_bytes = (NUM_WARPS * sizeof(float) * 2) +
                              (static_cast<int64_t>(NUM_WARPS) * HEAD_DIM * sizeof(float));
    dim3 block(BLOCK_THREADS);
    if (a.num_splits > 1) {
        dim3 grid(a.batch_size, a.n_heads, a.num_splits);
        paged_attention_splitk_nvfp4_multitok_kernel<HEAD_DIM, S>
            <<<grid, block, smem_bytes, a.stream>>>(a.Q, K_cache, V_cache, a.K_scales, a.V_scales, a.partial,
                                                    a.block_tables, a.context_lens, a.n_heads, a.n_kv_heads,
                                                    a.block_size, a.scale, a.max_num_blocks, a.num_splits,
                                                    a.sliding_window, a.softcap);
        IMP_CUDA_CHECK_LAUNCH();
    } else {
        dim3 grid(a.batch_size, a.n_heads);
        paged_attention_decode_nvfp4_multitok_kernel<HEAD_DIM, S>
            <<<grid, block, smem_bytes, a.stream>>>(a.Q, K_cache, V_cache, a.K_scales, a.V_scales, a.O,
                                                    a.block_tables, a.context_lens, a.n_heads, a.n_kv_heads,
                                                    a.block_size, a.scale, a.max_num_blocks, a.sliding_window,
                                                    a.softcap, a.attn_sinks);
        IMP_CUDA_CHECK_LAUNCH();
    }
}

template <ScaleDtype S>
bool launch_multitok_hd(const PagedDecodeArgs& a) {
    const auto* K_cache = static_cast<const uint8_t*>(a.K_cache);
    const auto* V_cache = static_cast<const uint8_t*>(a.V_cache);
    switch (a.head_dim) {
        case 64:
            launch_multitok<64, S>(a, K_cache, V_cache);
            return true;
        case 128:
            launch_multitok<128, S>(a, K_cache, V_cache);
            return true;
        case 256:
            launch_multitok<256, S>(a, K_cache, V_cache);
            return true;
        case 512:
            launch_multitok<512, S>(a, K_cache, V_cache);
            return true;
        default:
            return false;
    }
}

}  // namespace

// Launch for head_dim 64 / 128 / 256 / 512, E4M3 or UE8M0 (a.ue8m0_scales) scales. Returns false
// for other shapes so the caller falls back to the scalar kernels. num_splits > 1 launches the
// split-K kernel into `partial` (the caller runs the reduce).
bool paged_attention_decode_nvfp4_multitok_launch(const PagedDecodeArgs& a) {
    if (a.head_dim != 64 && a.head_dim != 128 && a.head_dim != 256 && a.head_dim != 512)
        return false;
    // Q-head grouping (attention_paged_nvfp4_multitok_gqa.cu): a CTA converts
    // each K/V row once for up to four Q heads of its KV head. 1 forces the
    // per-head kernels below (tests, A/B).
    PagedDecodeArgs grouped = a;
    grouped.heads_per_cta = process_diag_paged_nvfp4_hpc();
    if (grouped.heads_per_cta != 1 && paged_attention_nvfp4_multitok_gqa_launch(grouped))
        return true;
    return a.ue8m0_scales ? launch_multitok_hd<ScaleDtype::UE8M0>(a)
                          : launch_multitok_hd<ScaleDtype::E4M3>(a);
}

}  // namespace imp
