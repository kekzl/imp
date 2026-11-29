// FP8 E4M3 paged decode, TOK tokens/warp iteration (process_diag_paged_fp8_multitok). The plain
// kernel serializes one token per warp iteration (K row, 5-shuffle reduce, softmax, V row); here
// a warp issues K rows of TOK tokens before reducing any, so TOK*2 loads are in flight per warp
// instead of two. Softmax state is unnormalized (m,l,o), divided by l once at the end so the
// cross-warp merge is unchanged. HD/32 FP8 bytes per lane, one load each (HD 64/128/256/512).
#include "compute/attention_paged.h"
#include "compute/attention_paged_common.cuh"
#include "core/pdl_device.cuh"
#include "core/logging.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cfloat>
#include <cstring>

namespace imp {
namespace {

// Converts four packed e4m3 bytes to two half2 with two cvt instructions (e4m3x2->f16x2)
// instead of four byte extractions and four scalar conversions (issue-bound, not memory-bound).
__device__ __forceinline__ void fp8x4_to_half2x2(uint32_t packed, half2& lo, half2& hi) {
    __half2_raw r0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed & 0xFFFFu),
                                                __NV_E4M3);
    __half2_raw r1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(packed >> 16), __NV_E4M3);
    lo = half2(r0);
    hi = half2(r1);
}

// The lane's ELEMS e4m3 bytes of one row: one 2/4/8/16-byte streaming load, converted to
// ELEMS/2 half2.
template <int ELEMS>
struct Fp8LaneRow;
template <>
struct Fp8LaneRow<2> {
    using Vec = unsigned short;
    static __device__ __forceinline__ void to_half2(Vec v, half2 (&h)[1]) {
        h[0] = half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(v), __NV_E4M3));
    }
};
template <>
struct Fp8LaneRow<4> {
    using Vec = uint32_t;
    static __device__ __forceinline__ void to_half2(Vec v, half2 (&h)[2]) { fp8x4_to_half2x2(v, h[0], h[1]); }
};
template <>
struct Fp8LaneRow<8> {
    using Vec = uint2;
    static __device__ __forceinline__ void to_half2(Vec v, half2 (&h)[4]) {
        fp8x4_to_half2x2(v.x, h[0], h[1]);
        fp8x4_to_half2x2(v.y, h[2], h[3]);
    }
};
template <>
struct Fp8LaneRow<16> {
    using Vec = uint4;
    static __device__ __forceinline__ void to_half2(Vec v, half2 (&h)[8]) {
        fp8x4_to_half2x2(v.x, h[0], h[1]);
        fp8x4_to_half2x2(v.y, h[2], h[3]);
        fp8x4_to_half2x2(v.z, h[4], h[5]);
        fp8x4_to_half2x2(v.w, h[6], h[7]);
    }
};

// The lane's slice of q . k: fp16 products, each pair summed in fp32, the pair sums added left
// to right.
template <int NH2>
__device__ __forceinline__ float lane_dot(const half2 (&q)[NH2], const half2 (&k)[NH2]) {
    const float2 p0 = __half22float2(__hmul2(q[0], k[0]));
    float d = p0.x + p0.y;
#pragma unroll
    for (int j = 1; j < NH2; j++) {
        const float2 pj = __half22float2(__hmul2(q[j], k[j]));
        d = d + (pj.x + pj.y);
    }
    return d;
}

// o += w * v over the lane's 2 * NH2 dims.
template <int NH2>
__device__ __forceinline__ void lane_accumulate(float (&o)[2 * NH2], float w, const half2 (&v)[NH2]) {
#pragma unroll
    for (int j = 0; j < NH2; j++) {
        const float2 f = __half22float2(v[j]);
        o[2 * j] += w * f.x;
        o[(2 * j) + 1] += w * f.y;
    }
}

// HEAD_DIM 64/128/256/512: Fp8LaneRow<HEAD_DIM / 32> exists for exactly these.
template <int HEAD_DIM, int TOK>
__global__ void __launch_bounds__(BLOCK_THREADS) paged_attention_decode_fp8_multitok_kernel(
    const half* __restrict__ Q, const uint8_t* __restrict__ K_cache, const uint8_t* __restrict__ V_cache,
    half* __restrict__ O, const int* __restrict__ block_tables, const int* __restrict__ context_lens,
    int n_heads, int n_kv_heads, int block_size, float scale, float kv_scale, int max_num_blocks,
    int sliding_window, float softcap, const half* __restrict__ attn_sinks) {
    constexpr int ELEMS = HEAD_DIM / WARP_SIZE;
    constexpr int NH2 = ELEMS / 2;
    using Lane = Fp8LaneRow<ELEMS>;

    const int batch_idx = blockIdx.x;
    const int head_idx = blockIdx.y;
    const int kv_head = head_idx / (n_heads / n_kv_heads);
    const int ctx_len = context_lens[batch_idx];
    if (ctx_len <= 0)
        return;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int lane_offset = lane_id * ELEMS;

    half2 q_h2[NH2];  // the lane's ELEMS q elements as half2
    {
        const half2* Q_ptr2 = reinterpret_cast<const half2*>(Q + ((int64_t)batch_idx * n_heads * HEAD_DIM) +
                                                             ((int64_t)head_idx * HEAD_DIM) + lane_offset);
#pragma unroll
        for (int i = 0; i < NH2; i++)
            q_h2[i] = Q_ptr2[i];
    }

    const int* bt = block_tables + ((int64_t)batch_idx * max_num_blocks);
    const int kv_block_stride = block_size * n_kv_heads * HEAD_DIM;
    const int kv_slot_stride = n_kv_heads * HEAD_DIM;
    const float fused_scale = scale * kv_scale;

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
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
        const int phys_block = bt[blk];
        if (phys_block < 0)
            continue;  // StreamingLLM sentinel, same guard as the plain kernel
        // #2218 bounded: kv_head * HEAD_DIM <= kMaxHeads * 512 (Fp8LaneRow<16> :55) = 2^21
        // (model_limits.h:24)
        const uint8_t* K_block = K_cache + ((int64_t)phys_block * kv_block_stride) +
                                 static_cast<ptrdiff_t>(kv_head * HEAD_DIM) + lane_offset;
        const uint8_t* V_block = V_cache + ((int64_t)phys_block * kv_block_stride) +
                                 static_cast<ptrdiff_t>(kv_head * HEAD_DIM) + lane_offset;
        const int tok_start = blk * block_size;
        int n_tok = block_size;
        if (tok_start + n_tok > ctx_len)
            n_tok = ctx_len - tok_start;
        int first_tok = 0;
        if (tok_start < effective_start)
            first_tok = effective_start - tok_start;

        for (int t = first_tok; t < n_tok; t += TOK) {
            // K rows of TOK tokens in flight before any reduction. Out-of-range
            // tokens of a partial group load a valid row (clamped) and are
            // masked to p = 0 below.
            typename Lane::Vec kp[TOK];
#pragma unroll
            for (int i = 0; i < TOK; i++) {
                const int ti = (t + i < n_tok) ? (t + i) : (n_tok - 1);
                kp[i] = __ldcs(reinterpret_cast<const typename Lane::Vec*>(
                    K_block + (static_cast<int64_t>(ti) * kv_slot_stride)));
            }
            float dot[TOK];
#pragma unroll
            for (int i = 0; i < TOK; i++) {
                half2 kh[NH2];
                Lane::to_half2(kp[i], kh);
                dot[i] = lane_dot<NH2>(q_h2, kh);
            }
            // TOK independent warp reductions (the shuffle chains interleave).
#pragma unroll
            for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
#pragma unroll
                for (int i = 0; i < TOK; i++)
                    dot[i] += __shfl_xor_sync(0xffffffffu, dot[i], off);
            }
            float m_new = m_w;
#pragma unroll
            for (int i = 0; i < TOK; i++) {
                dot[i] = apply_softcap(dot[i] * fused_scale, softcap);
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
            // V rows of the group in flight together; the invalid ones carry p = 0.
            typename Lane::Vec vp[TOK];
#pragma unroll
            for (int i = 0; i < TOK; i++) {
                const int ti = (t + i < n_tok) ? (t + i) : (n_tok - 1);
                vp[i] = __ldcs(reinterpret_cast<const typename Lane::Vec*>(
                    V_block + (static_cast<int64_t>(ti) * kv_slot_stride)));
            }
#pragma unroll
            for (int e = 0; e < ELEMS; e++)
                o_reg[e] *= alpha;
#pragma unroll
            for (int i = 0; i < TOK; i++) {
                const float w = p[i] * kv_scale;
                half2 vh[NH2];
                Lane::to_half2(vp[i], vh);
                lane_accumulate<NH2>(o_reg, w, vh);
            }
        }
    }

    // Normalise once so the shared merge (which expects per-warp o already
    // divided by l, weight = exp(m - gmax) * l) is unchanged.
    if (l_w > 0.0f) {
        const float inv_l = 1.0f / l_w;
#pragma unroll
        for (int e = 0; e < ELEMS; e++)
            o_reg[e] *= inv_l;
    }
    pdl_trigger();  // KV walk done; the dependent o_proj may be scheduled during the reduce + O store
    extern __shared__ char smem_fp8_mt[];
    __syncthreads();
    crosswarp_reduce_and_write<HEAD_DIM>(reinterpret_cast<float*>(smem_fp8_mt), m_w, l_w, o_reg, warp_id,
                                         lane_id, lane_offset, O, batch_idx, n_heads, head_idx, attn_sinks);
}

template <int HEAD_DIM>
void launch_multitok(const PagedDecodeArgs& a) {
    const size_t smem_bytes = (NUM_WARPS * sizeof(float) * 2) +
                              (static_cast<int64_t>(NUM_WARPS) * HEAD_DIM * sizeof(float));
    dim3 grid(a.batch_size, a.n_heads);
    dim3 block(BLOCK_THREADS);
    // TOK=4. An 8-token instance measured 94.2 vs 91.7 us at 32 x 1100 and
    // 327.9 vs 328.8 at 4096 (2026-09-03): the extra registers cost what the
    // extra loads in flight bought.
    paged_attention_decode_fp8_multitok_kernel<HEAD_DIM, 4>
        <<<grid, block, smem_bytes, a.stream>>>(a.Q, static_cast<const uint8_t*>(a.K_cache),
                                                static_cast<const uint8_t*>(a.V_cache), a.O, a.block_tables,
                                                a.context_lens, a.n_heads, a.n_kv_heads, a.block_size,
                                                a.scale, a.kv_scale, a.max_num_blocks, a.sliding_window,
                                                a.softcap, a.attn_sinks);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace

bool paged_attention_decode_fp8_multitok(const PagedDecodeArgs& a) {
    switch (a.head_dim) {
        case 64:
            launch_multitok<64>(a);
            return true;
        case 128:
            launch_multitok<128>(a);
            return true;
        case 256:
            launch_multitok<256>(a);
            return true;
        case 512:
            launch_multitok<512>(a);
            return true;
        default:
            return false;
    }
}

}  // namespace imp
