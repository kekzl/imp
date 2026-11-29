// Shared device helpers of the FP4 KV multitok decode kernels (NVFP4: E4M3 group scales,
// MXFP4_KV: UE8M0; attention_paged_nvfp4_multitok.cu, attention_paged_nvfp4_multitok_gqa.cu).
#pragma once

#include "compute/attention_paged_common.cuh"
#include "quant/turboquant_fp4.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <cstring>

namespace imp {

// Scale byte format of the FP4 KV caches (same packing and 16-element groups): NVFP4 = E4M3,
// MXFP4_KV = UE8M0 (a power of two, design memo 3.1.2).
enum class ScaleDtype : int { E4M3 = 0, UE8M0 = 1 };

namespace nvfp4_mt {

__device__ __forceinline__ float ue4m3_scale_to_float(uint8_t bits) {
    __nv_fp8_e4m3 v;
    memcpy(&v, &bits, 1);
    return static_cast<float>(v);
}

template <ScaleDtype S>
__device__ __forceinline__ float kv_scale_to_float(uint8_t bits) {
    if constexpr (S == ScaleDtype::E4M3)
        return ue4m3_scale_to_float(bits);
    else
        return tq_fp4_ue8m0_to_float(bits);
}

// One packed FP4 byte (low nibble = .x, high nibble = .y) -> half2 via
// cvt.rn.f16x2.e2m1x2 (sm_120, CUDA 13.2+).
__device__ __forceinline__ half2 fp4_pair_to_half2(uint32_t byte_val) {
    uint32_t fp16x2;
    asm("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }" : "=r"(fp16x2) : "r"(byte_val));
    return *reinterpret_cast<half2*>(&fp16x2);
}

// A lane's PACK = HEAD_DIM / 64 packed bytes of one row: a word for PACK <= 4, uint2 for PACK = 8.
template <int PACK>
struct PackedRow {
    using type = uint32_t;
};
template <>
struct PackedRow<8> {
    using type = uint2;
};
template <int PACK>
using packed_row_t = typename PackedRow<PACK>::type;

// The lane's PACK packed bytes as one load (8: uint2, 4: word, 2: ushort, 1: byte).
// __ldg, not .cs: cross-head re-reads are L2 hits worth keeping (#1785).
template <int PACK>
__device__ __forceinline__ packed_row_t<PACK> load_packed(const uint8_t* __restrict__ p) {
    if constexpr (PACK == 8)
        return __ldg(reinterpret_cast<const uint2*>(p));
    else if constexpr (PACK == 4)
        return __ldg(reinterpret_cast<const uint32_t*>(p));
    else if constexpr (PACK == 2)
        return static_cast<uint32_t>(__ldg(reinterpret_cast<const unsigned short*>(p)));
    else
        return static_cast<uint32_t>(__ldg(p));
}

// Byte b (compile-time after unrolling) of a packed row.
__device__ __forceinline__ uint32_t packed_byte(uint32_t w, int b) { return (w >> (8 * b)) & 0xFF; }
__device__ __forceinline__ uint32_t packed_byte(uint2 w, int b) {
    return ((b < 4 ? w.x : w.y) >> (8 * (b & 3))) & 0xFF;
}

template <int HEAD_DIM>
__device__ __forceinline__ void load_q_half2(const half* __restrict__ Q, int batch_idx, int head_idx,
                                             int n_heads, int lane_offset, half2* q_h2) {
    constexpr int ELEMS = HEAD_DIM / WARP_SIZE;
    const half2* Q_ptr2 = reinterpret_cast<const half2*>(Q + (int64_t)batch_idx * n_heads * HEAD_DIM +
                                                         (int64_t)head_idx * HEAD_DIM + lane_offset);
#pragma unroll
    for (int i = 0; i < ELEMS / 2; i++)
        q_h2[i] = Q_ptr2[i];
}

}  // namespace nvfp4_mt
}  // namespace imp
