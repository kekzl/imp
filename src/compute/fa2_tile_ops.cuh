#pragma once

// Register and shared-memory helpers of the FA2 register-resident prefill kernel (fmha_sm120_fa2_body in
// attention_fmha_sm120.cu, its only includer): f16 packing, ldmatrix fetches, quad reductions and the
// cp.async K/V tile loaders. Moved verbatim out of that TU (file-size gate).

#include "compute/attention_paged_common.cuh"

#include <cstdint>
#include <cuda_fp16.h>

namespace imp {

__device__ __forceinline__ uint32_t pack2_f2h(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return static_cast<uint32_t>(__half_as_ushort(__low2half(h))) |
           (static_cast<uint32_t>(__half_as_ushort(__high2half(h))) << 16);
}
// ldsm_x4: one warp instruction loads four 8x8 b16 tiles from smem, replacing several scalar
// LDS per MMA operand fetch. Non-trans form delivers fragments in MMA A/B register order;
// .trans transposes each 8x8 during delivery - the V[kv][hd]->B[k][n] turn PV needs, killing
// strided 2-byte V loads and pack2 PRMTs.
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                        const half* smem_row) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_row));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
#else
    r0 = r1 = r2 = r3 = 0;
    (void)smem_row;
#endif
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                              const half* smem_row) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(smem_row));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
#else
    r0 = r1 = r2 = r3 = 0;
    (void)smem_row;
#endif
}
__device__ __forceinline__ float quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFF, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFF, v, 2));
    return v;
}
__device__ __forceinline__ float quad_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFF, v, 1);
    v += __shfl_xor_sync(0xFFFFFFFF, v, 2);
    return v;
}

// cp.async primitives (cp_async_cg_16 / cp_async_commit / cp_async_wait_group)
// come from compute/attention_paged_common.cuh (included above).

// Prefetch Bkv x HD KV tile (raw f16) via cp.async into double-buffer slots. Bank-conflict
// padding: head_dim=128 row stride is exactly 32 banks, aliasing every row onto the same banks.
//   K/V (halfs): +8B -> stride 136B (preserves 16B cp.async alignment), cuts wide reads to ~2-way.
constexpr int FA2_KV_PAD = 8;  // extra halfs per K/V row (16 B, cp.async-aligned)

// Out-of-range rows: K left stale (masked out in the score step), V zero-filled
// (P=0 for those cols, but 0*NaN=NaN would poison O, so V must be finite).
template <int HD, int BKV = 64>
__device__ __forceinline__ void prefetch_kv_tile(half* K_dst, half* V_dst, const half* K_ptr,
                                                 const half* V_ptr, int kv_start, int seq_kv,
                                                 int64_t kv_row_stride, int tid, int nthreads) {
    constexpr int Bkv = BKV;
    constexpr int VEC = 8;                  // 8 halfs = 16 B per cp.async
    constexpr int vecs_per_row = HD / VEC;  // 16
    constexpr int total_vecs = Bkv * vecs_per_row;
    constexpr int KVS = HD + FA2_KV_PAD;  // padded smem row stride (halfs)
    for (int vi = tid; vi < total_vecs; vi += nthreads) {
        int r = vi / vecs_per_row;
        int c = (vi % vecs_per_row) * VEC;
        if (kv_start + r < seq_kv) {
            const half* ks = K_ptr + ((int64_t)(kv_start + r) * kv_row_stride) + c;
            const half* vs = V_ptr + ((int64_t)(kv_start + r) * kv_row_stride) + c;
            cp_async_cg_16(&K_dst[(r * KVS) + c], ks);
            cp_async_cg_16(&V_dst[(r * KVS) + c], vs);
        } else {
            *reinterpret_cast<uint4*>(&V_dst[(r * KVS) + c]) = make_uint4(0, 0, 0, 0);
        }
    }
}

// Split K/V loaders for the TWOSLOT pipeline: K and V of a tile load in
// different phases (V under QK compute, next K under PV compute), so each
// needs its own issue point. Same OOR policy as the combined loader.
template <int HD, int BKV = 64>
__device__ __forceinline__ void prefetch_k_tile(half* K_dst, const half* K_ptr, int kv_start, int seq_kv,
                                                int64_t kv_row_stride, int tid, int nthreads) {
    constexpr int VEC = 8;
    constexpr int vecs_per_row = HD / VEC;
    constexpr int total_vecs = BKV * vecs_per_row;
    constexpr int KVS = HD + FA2_KV_PAD;
    for (int vi = tid; vi < total_vecs; vi += nthreads) {
        int r = vi / vecs_per_row;
        int c = (vi % vecs_per_row) * VEC;
        if (kv_start + r < seq_kv)
            cp_async_cg_16(&K_dst[(r * KVS) + c], K_ptr + ((int64_t)(kv_start + r) * kv_row_stride) + c);
    }
}

template <int HD, int BKV = 64>
__device__ __forceinline__ void prefetch_v_tile(half* V_dst, const half* V_ptr, int kv_start, int seq_kv,
                                                int64_t kv_row_stride, int tid, int nthreads) {
    constexpr int VEC = 8;
    constexpr int vecs_per_row = HD / VEC;
    constexpr int total_vecs = BKV * vecs_per_row;
    constexpr int KVS = HD + FA2_KV_PAD;
    for (int vi = tid; vi < total_vecs; vi += nthreads) {
        int r = vi / vecs_per_row;
        int c = (vi % vecs_per_row) * VEC;
        if (kv_start + r < seq_kv) {
            cp_async_cg_16(&V_dst[(r * KVS) + c], V_ptr + ((int64_t)(kv_start + r) * kv_row_stride) + c);
        } else {
            *reinterpret_cast<uint4*>(&V_dst[(r * KVS) + c]) = make_uint4(0, 0, 0, 0);
        }
    }
}

}  // namespace imp
