#pragma once
// KV walk shared by the F16 multi-token decode kernels (attention_paged_f16_multitok.cu) and the draft-tree
// kernel (attention_paged_f16_tree.cu).

#include "compute/attention_paged_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>

namespace imp {

namespace {

template <int ELEMS>
struct LaneVec;
template <>
struct LaneVec<2> {
    using type = uint32_t;
};
template <>
struct LaneVec<4> {
    using type = uint2;
};
template <>
struct LaneVec<8> {
    using type = uint4;
};
// HD=512: 16 halves per lane as two 16-byte loads.
struct alignas(16) Uint4x2 {
    uint4 a, b;
};
template <>
struct LaneVec<16> {
    using type = Uint4x2;
};

template <typename Vec>
__device__ __forceinline__ Vec ldcs_lane(const Vec* p) {
    return __ldcs(p);
}
template <>
__device__ __forceinline__ Uint4x2 ldcs_lane<Uint4x2>(const Uint4x2* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    return Uint4x2{__ldcs(q), __ldcs(q + 1)};
}

template <int ELEMS>
__device__ __forceinline__ void lane_vec_to_float(const typename LaneVec<ELEMS>::type& v, float* out) {
    const half2* h2 = reinterpret_cast<const half2*>(&v);
#pragma unroll
    for (int i = 0; i < ELEMS / 2; i++) {
        const float2 f = __half22float2(h2[i]);
        // #2218 bounded: 2 * i < ELEMS <= 16 (LaneVec<ELEMS> defined for 2 / 4 / 8 / 16 only, :22-52).
        out[static_cast<ptrdiff_t>(2 * i)] = f.x;
        out[(2 * i) + 1] = f.y;
    }
}

// Per-warp softmax state for HPC heads.
template <int HEAD_DIM, int HPC>
struct HeadState {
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
    // Divide o by l once so the shared merges (which expect per-warp o
    // already normalised, weight = exp(m - gmax) * l) are unchanged.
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

// One TOK-token group already in registers: valid rows [0, n_valid), the rest are clamped
// duplicates masked to p = 0. Arithmetic and order are those of the former per-block loop.
// TREE: bit i of tree_bits says whether row i is attended.
template <int HEAD_DIM, int TOK, int HPC, bool TREE = false>
__device__ __forceinline__ void f16_group_multitok(
    const typename LaneVec<HEAD_DIM / WARP_SIZE>::type (&kp)[TOK],
    const typename LaneVec<HEAD_DIM / WARP_SIZE>::type (&vp)[TOK], int n_valid,
    const float (&q_reg)[HPC][HEAD_DIM / WARP_SIZE], float scale, float softcap, HeadState<HEAD_DIM, HPC>& st,
    uint32_t tree_bits = 0) {
    constexpr int ELEMS = HEAD_DIM / WARP_SIZE;
    const auto attended = [&](int i) {
        if constexpr (TREE)
            return i < n_valid && ((tree_bits >> i) & 1u) != 0;
        else
            return i < n_valid;
    };
    float dot[HPC][TOK];
#pragma unroll
    for (int i = 0; i < TOK; i++) {
        float kf[ELEMS];
        lane_vec_to_float<ELEMS>(kp[i], kf);
#pragma unroll
        for (int h = 0; h < HPC; h++) {
            float d = 0.0f;
#pragma unroll
            for (int e = 0; e < ELEMS; e++)
                d = fmaf(q_reg[h][e], kf[e], d);
            dot[h][i] = d;
        }
    }
    // HPC x TOK independent warp reductions; the shuffle chains interleave.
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
            if (!attended(i))
                dot[h][i] = -FLT_MAX;
            m_new = fmaxf(m_new, dot[h][i]);
        }
        alpha[h] = expf(st.m[h] - m_new);
        float p_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < TOK; i++) {
            p[h][i] = attended(i) ? expf(dot[h][i] - m_new) : 0.0f;
            p_sum += p[h][i];
        }
        st.l[h] = alpha[h] * st.l[h] + p_sum;
        st.m[h] = m_new;
    }
#pragma unroll
    for (int h = 0; h < HPC; h++)
#pragma unroll
        for (int e = 0; e < ELEMS; e++)
            st.o[h][e] *= alpha[h];
#pragma unroll
    for (int i = 0; i < TOK; i++) {
        float vf[ELEMS];
        lane_vec_to_float<ELEMS>(vp[i], vf);
#pragma unroll
        for (int h = 0; h < HPC; h++)
#pragma unroll
            for (int e = 0; e < ELEMS; e++)
                st.o[h][e] = fmaf(p[h][i], vf[e], st.o[h][e]);
    }
}

// A warp's position in its block walk: blocks blk_begin + warp_id + k * NUM_WARPS, rows
// [t, n_tok) of the current one. bt_chunk holds 32 of the warp's physical ids, one per lane.
struct WalkPos {
    int k;         // warp-local block ordinal
    int t;         // first row of the current group
    int n_tok;     // rows in the current block
    int64_t base;  // element offset of the current physical block
};

// Advances to the first block at ordinal >= pos.k with a row left; false = walk done.
// tok_end: one past the last row the walk reads (ctx_len); tok_begin: sliding-window start.
__device__ __forceinline__ bool walk_seek(WalkPos& pos, int& bt_chunk, int& chunk_k0,
                                          const int* __restrict__ bt, int blk0, int n_blk, int block_size,
                                          int tok_begin, int tok_end, int64_t kv_block_stride, int lane_id) {
    for (; pos.k < n_blk; pos.k++) {
        if (pos.k >= chunk_k0 + WARP_SIZE) {
            chunk_k0 = pos.k;
            const int kk = chunk_k0 + lane_id;
            bt_chunk = (kk < n_blk) ? bt[blk0 + (kk * NUM_WARPS)] : -1;
        }
        const int phys = __shfl_sync(0xffffffffu, bt_chunk, pos.k - chunk_k0);
        if (phys < 0)
            continue;  // StreamingLLM sentinel, same guard as the plain kernels
        const int tok_start = (blk0 + (pos.k * NUM_WARPS)) * block_size;
        pos.n_tok = min(block_size, tok_end - tok_start);
        pos.t = (tok_start < tok_begin) ? (tok_begin - tok_start) : 0;
        pos.base = static_cast<int64_t>(phys) * kv_block_stride;
        if (pos.t < pos.n_tok)
            return true;
    }
    return false;
}

template <int TOK, typename Vec>
__device__ __forceinline__ void walk_load(Vec (&kp)[TOK], Vec (&vp)[TOK], const half* __restrict__ K,
                                          const half* __restrict__ V, const WalkPos& pos,
                                          int kv_slot_stride) {
#pragma unroll
    for (int i = 0; i < TOK; i++) {
        const int ti = (pos.t + i < pos.n_tok) ? (pos.t + i) : (pos.n_tok - 1);
        const int64_t off = pos.base + (static_cast<int64_t>(ti) * kv_slot_stride);
        kp[i] = ldcs_lane(reinterpret_cast<const Vec*>(K + off));
        vp[i] = ldcs_lane(reinterpret_cast<const Vec*>(V + off));
    }
}

// One warp's KV walk over blocks [blk_begin + warp_id, blk_end) step NUM_WARPS, rows
// [tok_begin, tok_end). K and V of the next TOK-row group load while the current one
// computes; group order per warp is unchanged, so the result is bit-identical.
// K, V: cache base + kv_head * HEAD_DIM + lane offset.
// TREE: slots from tree_base on are attended where tree_mask has their bit.
template <int HEAD_DIM, int TOK, int HPC, bool TREE = false>
__device__ __forceinline__ void f16_walk_multitok(
    const half* __restrict__ K, const half* __restrict__ V, const int* __restrict__ bt, int blk_begin,
    int blk_end, int block_size, int tok_begin, int tok_end, int64_t kv_block_stride, int kv_slot_stride,
    int warp_id, int lane_id, const float (&q_reg)[HPC][HEAD_DIM / WARP_SIZE], float scale, float softcap,
    HeadState<HEAD_DIM, HPC>& st, int tree_base = 0, uint32_t tree_mask = 0) {
    using Vec = typename LaneVec<HEAD_DIM / WARP_SIZE>::type;
    const int blk0 = blk_begin + warp_id;
    const int n_blk = (blk0 < blk_end) ? ((blk_end - blk0 + NUM_WARPS - 1) / NUM_WARPS) : 0;
    int bt_chunk = -1;
    int chunk_k0 = -WARP_SIZE;
    WalkPos cur{0, 0, 0, 0};
    if (!walk_seek(cur, bt_chunk, chunk_k0, bt, blk0, n_blk, block_size, tok_begin, tok_end, kv_block_stride,
                   lane_id))
        return;
    Vec kc[TOK], vc[TOK];
    walk_load<TOK>(kc, vc, K, V, cur, kv_slot_stride);
    while (true) {
        WalkPos nxt = cur;
        nxt.t += TOK;
        bool more = nxt.t < nxt.n_tok;
        if (!more) {
            nxt.k++;
            more = walk_seek(nxt, bt_chunk, chunk_k0, bt, blk0, n_blk, block_size, tok_begin, tok_end,
                             kv_block_stride, lane_id);
        }
        Vec kn[TOK], vn[TOK];
        if (more)
            walk_load<TOK>(kn, vn, K, V, nxt, kv_slot_stride);
        uint32_t bits = 0;
        if constexpr (TREE) {
            const int rel = ((blk0 + (cur.k * NUM_WARPS)) * block_size) + cur.t - tree_base;
#pragma unroll
            for (int i = 0; i < TOK; i++)
                bits |= (rel + i < 0 || (rel + i < 32 && ((tree_mask >> (rel + i)) & 1u) != 0)) ? 1u << i
                                                                                                : 0u;
        }
        f16_group_multitok<HEAD_DIM, TOK, HPC, TREE>(kc, vc, cur.n_tok - cur.t, q_reg, scale, softcap, st,
                                                     bits);
        if (!more)
            break;
#pragma unroll
        for (int i = 0; i < TOK; i++) {
            kc[i] = kn[i];
            vc[i] = vn[i];
        }
        cur = nxt;
    }
}

template <int HEAD_DIM, int HPC>
__device__ __forceinline__ void load_q_heads(const half* __restrict__ Q, int batch_idx, int n_heads,
                                             int head0, int lane_offset,
                                             float (&q_reg)[HPC][HEAD_DIM / WARP_SIZE]) {
    constexpr int ELEMS = HEAD_DIM / WARP_SIZE;
    using Vec = typename LaneVec<ELEMS>::type;
#pragma unroll
    for (int h = 0; h < HPC; h++) {
        const Vec qv = *reinterpret_cast<const Vec*>(Q + ((int64_t)batch_idx * n_heads * HEAD_DIM) +
                                                     ((int64_t)(head0 + h) * HEAD_DIM) + lane_offset);
        lane_vec_to_float<ELEMS>(qv, q_reg[h]);
    }
}

}  // namespace

}  // namespace imp
