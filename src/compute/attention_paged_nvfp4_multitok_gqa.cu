// NVFP4 paged decode, 4 tokens/warp, HPC Q heads/CTA sharing each dequantized K/V row (vs the
// multitok kernel's one CTA per Q head re-reading/re-dequantizing the same nibbles). A CTA
// holds HPC Q heads of one KV head: loads/converts the K row once, dots against HPC q vectors,
// converts V once, accumulates into HPC outputs. Grid (batch, n_kv_heads*groups[,splits]).
// Unnormalized (m,l,o) per head, one division at the end. HD=64/128/256/512, E4M3 (NVFP4) or UE8M0
// (MXFP4_KV) scales.
#include "compute/attention_paged.h"
#include "compute/attention_paged_common.cuh"
#include "core/pdl_device.cuh"
#include "compute/attention_paged_nvfp4_multitok.cuh"
#include "core/logging.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cfloat>

namespace imp {

namespace {

using nvfp4_mt::fp4_pair_to_half2;
using nvfp4_mt::kv_scale_to_float;
using nvfp4_mt::load_packed;
using nvfp4_mt::load_q_half2;
using nvfp4_mt::packed_byte;
using nvfp4_mt::packed_row_t;

template <int HEAD_DIM, int HPC>
struct GqaState {
    static constexpr int ELEMS = HEAD_DIM / WARP_SIZE;
    float m[HPC];
    float l[HPC];
    float o[HPC][ELEMS];
    __device__ __forceinline__ void init() {
#pragma unroll
        for (int h = 0; h < HPC; h++) {
            m[h] = -FLT_MAX;
            l[h] = 0.0f;
#pragma unroll
            for (int e = 0; e < ELEMS; e++)
                o[h][e] = 0.0f;
        }
    }
    __device__ __forceinline__ void normalise() {
#pragma unroll
        for (int h = 0; h < HPC; h++) {
            if (l[h] > 0.0f) {
                const float inv_l = 1.0f / l[h];
#pragma unroll
                for (int e = 0; e < ELEMS; e++)
                    o[h][e] *= inv_l;
            }
        }
    }
};

// V words + scales of tokens [t, t + TOK), clamped to n_tok - 1 (masked by p = 0 downstream).
template <int TOK, int PACK>
__device__ __forceinline__ void load_v_tokens(const uint8_t* __restrict__ V_lane,
                                              const uint8_t* __restrict__ V_sc_lane, int t, int n_tok,
                                              int kv_slot_stride, int sc_slot_stride,
                                              packed_row_t<PACK> (&vw)[TOK], uint8_t (&vs)[TOK]) {
#pragma unroll
    for (int i = 0; i < TOK; i++) {
        const int ti = (t + i < n_tok) ? (t + i) : (n_tok - 1);
        vw[i] = load_packed<PACK>(V_lane + (static_cast<int64_t>(ti) * kv_slot_stride));
        vs[i] = __ldg(V_sc_lane + (static_cast<int64_t>(ti) * sc_slot_stride));
    }
}

// Tokens [first_tok, n_tok) of one block for this warp, TOK at a time, for
// HPC heads. K/V nibbles and scales are loaded and converted once per token.
template <int HEAD_DIM, int TOK, int HPC, ScaleDtype S>
__device__ __forceinline__ void nvfp4_block_multitok_gqa(
    const uint8_t* __restrict__ K_block, const uint8_t* __restrict__ V_block,
    const uint8_t* __restrict__ K_sc_block, const uint8_t* __restrict__ V_sc_block, int first_tok, int n_tok,
    int kv_slot_stride, int sc_slot_stride, int kv_head_bytes, int sc_groups, int kv_head, int lane_offset,
    int lane_group, const half2 (&q_h2)[HPC][HEAD_DIM / WARP_SIZE / 2], float scale, float softcap,
    GqaState<HEAD_DIM, HPC>& st) {
    constexpr int ELEMS = HEAD_DIM / WARP_SIZE;
    constexpr int PACK = ELEMS / 2;
    // #2218 bounded: kv_head * kv_head_bytes <= kMaxHeads * 256 = 2^20, kv_head * sc_groups <= kMaxHeads
    // * 32 = 2^17 (model_limits.h:24; callers pass HEAD_DIM / 2, / 16; HEAD_DIM <= 512 by refusal).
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
        packed_row_t<PACK> vw[TOK];
        uint8_t vs[TOK];
        auto load_v = [&]() {
            load_v_tokens<TOK, PACK>(V_lane, V_sc_lane, t, n_tok, kv_slot_stride, sc_slot_stride, vw, vs);
        };
        // V does not depend on the softmax: issue its loads with K's (one memory latency per step) where
        // ptxas keeps it frame-free; HPC*ELEMS < 24 instances spill (24 B stack) and load V after the
        // softmax.
        constexpr bool kEarlyV = HPC * ELEMS >= 24;
        if constexpr (kEarlyV)
            load_v();
        float dot[HPC][TOK];
#pragma unroll
        for (int i = 0; i < TOK; i++) {
            // The lane's PACK pairs share one UE4M3 group scale: dot the raw
            // E2M1 values (exact in fp16) and apply the scale once per head.
            const float ksc = kv_scale_to_float<S>(ks[i]);
            half2 kh2[PACK];
#pragma unroll
            for (int b = 0; b < PACK; b++)
                kh2[b] = fp4_pair_to_half2(packed_byte(kw[i], b));
#pragma unroll
            for (int h = 0; h < HPC; h++) {
                half2 acc = __hmul2(q_h2[h][0], kh2[0]);
#pragma unroll
                for (int b = 1; b < PACK; b++)
                    acc = __hfma2(q_h2[h][b], kh2[b], acc);
                const float2 pr = __half22float2(acc);
                dot[h][i] = (pr.x + pr.y) * ksc;
            }
        }
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
#pragma unroll
            for (int h = 0; h < HPC; h++)
#pragma unroll
                for (int i = 0; i < TOK; i++)
                    dot[h][i] += __shfl_xor_sync(0xffffffffu, dot[h][i], off);
        }
        float p[HPC][TOK];
        float alpha[HPC];
#pragma unroll
        for (int h = 0; h < HPC; h++) {
            float m_new = st.m[h];
#pragma unroll
            for (int i = 0; i < TOK; i++) {
                dot[h][i] = apply_softcap(dot[h][i] * scale, softcap);
                if (t + i >= n_tok)
                    dot[h][i] = -FLT_MAX;
                m_new = fmaxf(m_new, dot[h][i]);
            }
            alpha[h] = expf(st.m[h] - m_new);
            float p_sum = 0.0f;
#pragma unroll
            for (int i = 0; i < TOK; i++) {
                p[h][i] = (t + i < n_tok) ? expf(dot[h][i] - m_new) : 0.0f;
                p_sum += p[h][i];
            }
            st.l[h] = alpha[h] * st.l[h] + p_sum;
            st.m[h] = m_new;
        }
        if constexpr (!kEarlyV)
            load_v();
#pragma unroll
        for (int h = 0; h < HPC; h++)
#pragma unroll
            for (int e = 0; e < ELEMS; e++)
                st.o[h][e] *= alpha[h];
#pragma unroll
        for (int i = 0; i < TOK; i++) {
            const float vsc = kv_scale_to_float<S>(vs[i]);
            float vf[ELEMS];
#pragma unroll
            for (int b = 0; b < PACK; b++) {
                const float2 f = __half22float2(fp4_pair_to_half2(packed_byte(vw[i], b)));
                vf[2 * b] = f.x;
                vf[(2 * b) + 1] = f.y;
            }
#pragma unroll
            for (int h = 0; h < HPC; h++) {
                const float w = p[h][i] * vsc;
#pragma unroll
                for (int e = 0; e < ELEMS; e++)
                    st.o[h][e] = fmaf(w, vf[e], st.o[h][e]);
            }
        }
    }
}

template <int HEAD_DIM, int HPC, ScaleDtype S>
__global__ void __launch_bounds__(BLOCK_THREADS) paged_attention_decode_nvfp4_multitok_gqa_kernel(
    const half* __restrict__ Q, const uint8_t* __restrict__ K_cache, const uint8_t* __restrict__ V_cache,
    const uint8_t* __restrict__ K_scales, const uint8_t* __restrict__ V_scales, half* __restrict__ O,
    const int* __restrict__ block_tables, const int* __restrict__ context_lens, int n_heads, int n_kv_heads,
    int n_q_per_kv, int block_size, float scale, int max_num_blocks, int sliding_window, float softcap,
    const half* __restrict__ attn_sinks) {
    constexpr int ELEMS = HEAD_DIM / WARP_SIZE;
    const int batch_idx = blockIdx.x;
    const int groups_per_kv = n_q_per_kv / HPC;
    const int kv_head = blockIdx.y / groups_per_kv;
    const int head0 = (kv_head * n_q_per_kv) + ((blockIdx.y % groups_per_kv) * HPC);
    const int ctx_len = context_lens[batch_idx];
    if (ctx_len <= 0)
        return;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int lane_offset = lane_id * ELEMS;
    const int lane_group = lane_offset / 16;

    half2 q_h2[HPC][ELEMS / 2];
#pragma unroll
    for (int h = 0; h < HPC; h++)
        load_q_half2<HEAD_DIM>(Q, batch_idx, head0 + h, n_heads, lane_offset, q_h2[h]);

    const int* bt = block_tables + ((int64_t)batch_idx * max_num_blocks);
    const int kv_head_bytes = HEAD_DIM / 2;
    const int kv_slot_stride = n_kv_heads * kv_head_bytes;
    const int kv_block_stride = block_size * kv_slot_stride;
    const int sc_groups = HEAD_DIM / 16;
    const int sc_slot_stride = n_kv_heads * sc_groups;
    const int sc_block_stride = block_size * sc_slot_stride;

    GqaState<HEAD_DIM, HPC> st;
    st.init();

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
        nvfp4_block_multitok_gqa<HEAD_DIM, 4, HPC, S>(K_cache + ((int64_t)phys * kv_block_stride),
                                                      V_cache + ((int64_t)phys * kv_block_stride),
                                                      K_scales + ((int64_t)phys * sc_block_stride),
                                                      V_scales + ((int64_t)phys * sc_block_stride), first_tok,
                                                      n_tok, kv_slot_stride, sc_slot_stride, kv_head_bytes,
                                                      sc_groups, kv_head, lane_offset, lane_group, q_h2,
                                                      scale, softcap, st);
    }

    pdl_trigger();  // KV walk done; the dependent o_proj may be scheduled during the reduce + O store
    st.normalise();
    extern __shared__ char smem_nvfp4_gqa[];
#pragma unroll
    for (int h = 0; h < HPC; h++) {
        __syncthreads();
        crosswarp_reduce_and_write<HEAD_DIM>(reinterpret_cast<float*>(smem_nvfp4_gqa), st.m[h], st.l[h],
                                             st.o[h], warp_id, lane_id, lane_offset, O, batch_idx, n_heads,
                                             head0 + h, attn_sinks);
    }
}

template <int HEAD_DIM, int HPC, ScaleDtype S>
__global__ void __launch_bounds__(BLOCK_THREADS) paged_attention_splitk_nvfp4_multitok_gqa_kernel(
    const half* __restrict__ Q, const uint8_t* __restrict__ K_cache, const uint8_t* __restrict__ V_cache,
    const uint8_t* __restrict__ K_scales, const uint8_t* __restrict__ V_scales,
    float* __restrict__ partial_out, const int* __restrict__ block_tables,
    const int* __restrict__ context_lens, int n_heads, int n_kv_heads, int n_q_per_kv, int block_size,
    float scale, int max_num_blocks, int num_splits, int sliding_window, float softcap) {
    constexpr int ELEMS = HEAD_DIM / WARP_SIZE;
    const int batch_idx = blockIdx.x;
    const int groups_per_kv = n_q_per_kv / HPC;
    const int kv_head = blockIdx.y / groups_per_kv;
    const int head0 = (kv_head * n_q_per_kv) + ((blockIdx.y % groups_per_kv) * HPC);
    const int split_idx = blockIdx.z;
    const int ctx_len = context_lens[batch_idx];
    if (ctx_len <= 0)
        return;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int lane_offset = lane_id * ELEMS;
    const int lane_group = lane_offset / 16;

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
#pragma unroll
        for (int h = 0; h < HPC; h++)
            write_empty_split_sentinel<HEAD_DIM>(partial_out, batch_idx, n_heads, head0 + h, num_splits,
                                                 split_idx, lane_offset);
        return;
    }

    half2 q_h2[HPC][ELEMS / 2];
#pragma unroll
    for (int h = 0; h < HPC; h++)
        load_q_half2<HEAD_DIM>(Q, batch_idx, head0 + h, n_heads, lane_offset, q_h2[h]);

    const int* bt = block_tables + ((int64_t)batch_idx * max_num_blocks);
    const int kv_head_bytes = HEAD_DIM / 2;
    const int kv_slot_stride = n_kv_heads * kv_head_bytes;
    const int kv_block_stride = block_size * kv_slot_stride;
    const int sc_groups = HEAD_DIM / 16;
    const int sc_slot_stride = n_kv_heads * sc_groups;
    const int sc_block_stride = block_size * sc_slot_stride;

    GqaState<HEAD_DIM, HPC> st;
    st.init();

    for (int blk = split_start + warp_id; blk < split_end; blk += NUM_WARPS) {
        const int phys = bt[blk];
        if (phys < 0)
            continue;
        const int tok_start = blk * block_size;
        int n_tok = block_size;
        if (tok_start + n_tok > ctx_len)
            n_tok = ctx_len - tok_start;
        const int first_tok = (tok_start < effective_start) ? (effective_start - tok_start) : 0;
        nvfp4_block_multitok_gqa<HEAD_DIM, 4, HPC, S>(K_cache + ((int64_t)phys * kv_block_stride),
                                                      V_cache + ((int64_t)phys * kv_block_stride),
                                                      K_scales + ((int64_t)phys * sc_block_stride),
                                                      V_scales + ((int64_t)phys * sc_block_stride), first_tok,
                                                      n_tok, kv_slot_stride, sc_slot_stride, kv_head_bytes,
                                                      sc_groups, kv_head, lane_offset, lane_group, q_h2,
                                                      scale, softcap, st);
    }

    pdl_trigger();  // KV walk done; the dependent may be scheduled during the reduce + partial store
    st.normalise();
    extern __shared__ char smem_nvfp4_sk_gqa[];
#pragma unroll
    for (int h = 0; h < HPC; h++) {
        __syncthreads();
        crosswarp_reduce_splitk<HEAD_DIM>(reinterpret_cast<float*>(smem_nvfp4_sk_gqa), st.m[h], st.l[h],
                                          st.o[h], warp_id, lane_id, lane_offset, partial_out, batch_idx,
                                          n_heads, head0 + h, num_splits, split_idx);
    }
}

template <int HEAD_DIM, int HPC, ScaleDtype S>
void launch_gqa(const half* Q, const uint8_t* K_cache, const uint8_t* V_cache, const uint8_t* K_scales,
                const uint8_t* V_scales, half* O, float* partial, const int* block_tables,
                const int* context_lens, int batch_size, int n_heads, int n_kv_heads, int n_q_per_kv,
                int block_size, float scale, int max_num_blocks, int num_splits, int sliding_window,
                float softcap, const half* attn_sinks, cudaStream_t stream) {
    const size_t smem_bytes = (NUM_WARPS * sizeof(float) * 2) +
                              (static_cast<int64_t>(NUM_WARPS) * HEAD_DIM * sizeof(float));
    dim3 block(BLOCK_THREADS);
    const int groups = n_kv_heads * (n_q_per_kv / HPC);
    if (num_splits > 1) {
        dim3 grid(batch_size, groups, num_splits);
        paged_attention_splitk_nvfp4_multitok_gqa_kernel<HEAD_DIM, HPC, S>
            <<<grid, block, smem_bytes, stream>>>(Q, K_cache, V_cache, K_scales, V_scales, partial,
                                                  block_tables, context_lens, n_heads, n_kv_heads, n_q_per_kv,
                                                  block_size, scale, max_num_blocks, num_splits,
                                                  sliding_window, softcap);
        IMP_CUDA_CHECK_LAUNCH();
    } else {
        dim3 grid(batch_size, groups);
        paged_attention_decode_nvfp4_multitok_gqa_kernel<HEAD_DIM, HPC, S>
            <<<grid, block, smem_bytes, stream>>>(Q, K_cache, V_cache, K_scales, V_scales, O, block_tables,
                                                  context_lens, n_heads, n_kv_heads, n_q_per_kv, block_size,
                                                  scale, max_num_blocks, sliding_window, softcap, attn_sinks);
        IMP_CUDA_CHECK_LAUNCH();
    }
}

template <int HD, int HPC, ScaleDtype S>
void launch_gqa_args(const PagedDecodeArgs& a, int n_q_per_kv) {
    launch_gqa<HD, HPC, S>(a.Q, static_cast<const uint8_t*>(a.K_cache),
                           static_cast<const uint8_t*>(a.V_cache), a.K_scales, a.V_scales, a.O, a.partial,
                           a.block_tables, a.context_lens, a.batch_size, a.n_heads, a.n_kv_heads, n_q_per_kv,
                           a.block_size, a.scale, a.max_num_blocks, a.num_splits, a.sliding_window, a.softcap,
                           a.attn_sinks, a.stream);
}

// hpc as resolved by paged_attention_nvfp4_multitok_heads_per_cta (HD=512: 2 only, HD=64: 4 / 2).
template <int HD, ScaleDtype S>
void launch_gqa_hpc(const PagedDecodeArgs& a, int n_q_per_kv, int hpc) {
    if constexpr (HD == 512) {
        launch_gqa_args<HD, 2, S>(a, n_q_per_kv);
    } else if constexpr (HD == 64) {
        if (hpc == 4)
            launch_gqa_args<HD, 4, S>(a, n_q_per_kv);
        else
            launch_gqa_args<HD, 2, S>(a, n_q_per_kv);
    } else {
        if (hpc == 4)
            launch_gqa_args<HD, 4, S>(a, n_q_per_kv);
        else if (hpc == 3)
            launch_gqa_args<HD, 3, S>(a, n_q_per_kv);
        else
            launch_gqa_args<HD, 2, S>(a, n_q_per_kv);
    }
}

template <ScaleDtype S>
void launch_gqa_hd(const PagedDecodeArgs& a, int n_q_per_kv, int hpc) {
    switch (a.head_dim) {
        case 64:
            launch_gqa_hpc<64, S>(a, n_q_per_kv, hpc);
            break;
        case 128:
            launch_gqa_hpc<128, S>(a, n_q_per_kv, hpc);
            break;
        case 256:
            launch_gqa_hpc<256, S>(a, n_q_per_kv, hpc);
            break;
        default:
            launch_gqa_hpc<512, S>(a, n_q_per_kv, hpc);
            break;
    }
}

}  // namespace

int paged_attention_nvfp4_multitok_heads_per_cta(int head_dim, int n_q_per_kv, int requested) {
    if (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != 512)
        return 0;
    if (n_q_per_kv < 2 || n_q_per_kv > 16)
        return 0;
    // HD=512: 2 heads per CTA (16 fp32 accumulators per head and lane), 0 for odd ratios.
    if (head_dim == 512)
        return (n_q_per_kv % 2 == 0) ? 2 : 0;
    // The largest of 4 / 3 / 2 dividing the GQA ratio (Qwen3.8 24/4 = 6 -> 3,
    // Qwen3-14B 40/8 = 5 -> 0: no grouping), or the caller's choice when it
    // divides. 1 = the per-head kernels.
    int hpc = requested;
    if (hpc != 2 && hpc != 3 && hpc != 4)
        hpc = 0;
    if (hpc == 0 || n_q_per_kv % hpc != 0) {
        hpc = (n_q_per_kv % 4 == 0) ? 4 : (n_q_per_kv % 3 == 0) ? 3 : (n_q_per_kv % 2 == 0) ? 2 : 0;
    }
    // HD=64: no 3-head instance (ptxas: 16 B stack frame); ratio 6 takes 2, ratio 3 the per-head kernel.
    if (head_dim == 64 && hpc == 3)
        hpc = (n_q_per_kv % 2 == 0) ? 2 : 0;
    return hpc;
}

bool paged_attention_nvfp4_multitok_gqa_launch(const PagedDecodeArgs& a) {
    const int n_q_per_kv = (a.n_kv_heads > 0) ? a.n_heads / a.n_kv_heads : 0;
    const int hpc = paged_attention_nvfp4_multitok_heads_per_cta(a.head_dim, n_q_per_kv, a.heads_per_cta);
    if (hpc == 0)
        return false;
    if (a.ue8m0_scales)
        launch_gqa_hd<ScaleDtype::UE8M0>(a, n_q_per_kv, hpc);
    else
        launch_gqa_hd<ScaleDtype::E4M3>(a, n_q_per_kv, hpc);
    return true;
}

}  // namespace imp
