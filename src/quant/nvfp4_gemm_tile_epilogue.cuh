#pragma once

// Operands, ring geometry and epilogues of the own dense tile GEMM (nvfp4_gemm_tile.cu, its only includer):
// staged 16 B stores, direct fragment stores, stmatrix + TMA store. sm_120a.

#include "quant/nvfp4_gemm_tile_core.cuh"
#include "quant/nvfp4_sfatom_act.cuh"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace imp::nvfp4_tile {

struct TileArgs {
    const uint8_t* a;
    const uint8_t* a_sf;
    const uint8_t* w;
    const uint8_t* w_sf;
    half* d;
    float alpha;
    int M, N, K;
    // Stream-K (Cfg::kSk): one fp32 partial tile per CTA (workspace); each CTA owns units
    // [b * sk_per, (b + 1) * sk_per) of tiles * KT. Arrival flags: g_sk_flags.
    float* sk_parts;
    int sk_per;
    const float* col_scale;  // MXFP8 only: D column n *= col_scale[n] (FP8 row-scale view), may be null
    // FP8 only: alpha *= *a_scale * *w_scale (device scalars, graph-capturable).
    const float* a_scale;
    const float* w_scale;
    float beta;  // FP8 / MXFP8: D = alpha AW^T + beta D (one fp32 rounding); 4-bit formats ignore it
    int ldd;  // D row stride in elements (0: N); a column block of a wider D
    // Stream-K hybrid plan (sk_split > 0): CTA b runs whole tiles b, b + grid, ... below sk_dp, then piece
    // b % sk_split of tail tile sk_dp + b / sk_split (piece 0 finishes it). sk_split 0: sk_per units each.
    int sk_dp;
    int sk_split;
    float* d32;  // non-null: fp32 D (row stride ldd) instead of d, stored per fragment (LM head logits)
    bool a_per_row;  // FP8 only: a_scale holds M per-token scales, D row m uses a_scale[m]
};

// Cfg::kSq: D is the up projection; writes quantize(swiglu(gate, D)) at scale as packed [M, N/2] + SfAtom
// scales (K = N) instead of D; gate [M, N] fp16, row stride N. Passed in the kernel's store-map slot (no TMA
// store), so TileArgs and every other kernel's parameters stay as they were.
struct SqArgs {
    const half* gate;
    uint8_t* packed;
    uint8_t* sf;
    float scale;
};
static_assert(sizeof(SqArgs) <= sizeof(CUtensorMap), "SqArgs rides in the store map");

// alpha, times col_scale[col], col + 1 for the MXFP8 row-scale view, times the FP8 tensor scales.
template <class C>
__device__ __forceinline__ float2 out_scale(const TileArgs& p, int col) {
    if constexpr (C::kF8) {
        const float s = p.alpha * __ldg(p.a_scale) * __ldg(p.w_scale);
        return make_float2(s, s);
    }
    if constexpr (C::kMx8)
        if (p.col_scale != nullptr && col < p.N)  // N % 8 == 0: col + 1 < N too
            return make_float2(p.alpha * p.col_scale[col], p.alpha * p.col_scale[col + 1]);
    return make_float2(p.alpha, p.alpha);
}

// out_scale for D row `row`: FP8 per-token scales replace *a_scale by a_scale[row] (same product order);
// every other case returns sc. Rows past M read row M - 1, their stores are clipped.
template <class C>
__device__ __forceinline__ float2 row_scale(const TileArgs& p, float2 sc, int row) {
    if constexpr (C::kF8)
        if (p.a_per_row) {
            const float s = p.alpha * __ldg(p.a_scale + min(row, p.M - 1)) * __ldg(p.w_scale);
            return make_float2(s, s);
        }
    return sc;
}

// Per-CTA ring geometry shared by the mainloops and the epilogue.
struct Ring {
    uint8_t* smem;  // 1024-aligned generic base
    uint32_t s0;    // same, shared-window address
    uint32_t bars;  // full[s] at s*8, empty[s] after
    int m0, n0, KT, warp, lane, wm, wn;
};

// The SwiGLU-quant epilogue's clipped-scale flag (#1544): nvfp4_gemm_tile.cu is this header's only includer.
__device__ unsigned int g_sq_clipped = 0;

// Cfg::kSq: the CTA's rows of the gate tile into L2 while the mainloop runs (one bulk prefetch per row);
// a no-op for other configs or !on.
template <class C>
__device__ __forceinline__ void sq_prefetch(const TileArgs& p, const CUtensorMap* md, int m0, int n0,
                                            bool on) {
    if constexpr (C::kSq) {
        const int r = static_cast<int>(threadIdx.x);
        if (on && r < kBM && m0 + r < p.M && n0 < p.N)
            prefetch_l2(reinterpret_cast<const SqArgs*>(md)->gate + (static_cast<size_t>(m0 + r) * p.N) + n0,
                        static_cast<uint32_t>(min(C::kBN, p.N - n0)) * 2u);
    }
}

// Cfg::kSq epilogue on the fp16 tile staged by store_tma (boxes of 64 columns, 128B swizzle at g.s0): one
// item per (row, 16 columns), all gate loads first; bytes of swiglu_quantize_fp16_nvfp4_sfatom_kernel.
template <class C>
__device__ __forceinline__ void store_swiglu_quant(const Ring& g, const TileArgs& p, const SqArgs& sq) {
    constexpr int kMb = C::kBN / 16;
    constexpr int kItems = (kBM * kMb) / kMmaThreads;
    static_assert((kBM * kMb) % kMmaThreads == 0, "whole items per thread");
    const int n_k_tiles = (p.N + 63) / 64;
    float4 gv[kItems][2];
#pragma unroll
    for (int it = 0; it < kItems; ++it) {
        const int i = static_cast<int>(threadIdx.x) + (it * kMmaThreads);
        const int row = g.m0 + (i / kMb);
        const int col = g.n0 + ((i % kMb) * 16);
        if (row < p.M && col < p.N) {
            const auto* src = reinterpret_cast<const float4*>(sq.gate + (static_cast<size_t>(row) * p.N) +
                                                              col);
            gv[it][0] = __ldcs(src);
            gv[it][1] = __ldcs(src + 1);
        }
    }
#pragma unroll
    for (int it = 0; it < kItems; ++it) {
        const int i = static_cast<int>(threadIdx.x) + (it * kMmaThreads);
        const int r = i / kMb;
        const int c = (i % kMb) * 16;  // tile column
        const int row = g.m0 + r;
        const int col = g.n0 + c;
        if (row >= p.M || col >= p.N)
            continue;
        const uint32_t box = g.s0 + ((c >> 6) * (kBM * 128)) + (r * 128);
        const int ch = (c & 63) >> 3;  // even 16 B chunk of the box row
        const uint4 u0 = lds128(box + ((ch ^ (r & 7)) * 16));
        const uint4 u1 = lds128(box + (((ch + 1) ^ (r & 7)) * 16));
        const float4 uv[2] = {*reinterpret_cast<const float4*>(&u0), *reinterpret_cast<const float4*>(&u1)};
        float vals[16];
        float4 ov[2];
        const float amax = swiglu_block16(gv[it], uv, vals, ov);
        uint8_t ue;
        uint8_t q[8];
        if (nvfp4_quant_block16(vals, amax, sq.scale, &ue, q))
            g_sq_clipped = 1u;
        uint2 packed;
        packed.x = q[0] | (q[1] << 8) | (q[2] << 16) | (static_cast<uint32_t>(q[3]) << 24);
        packed.y = q[4] | (q[5] << 8) | (q[6] << 16) | (static_cast<uint32_t>(q[7]) << 24);
        *reinterpret_cast<uint2*>(sq.packed + (static_cast<size_t>(row) * (p.N / 2)) + (col / 2)) = packed;
        sq.sf[sfatom_offset(row, col / 16, n_k_tiles)] = ue;
    }
}

template <class C>
__device__ __forceinline__ void store_direct(const float (&acc)[4][C::kNF][4], const TileArgs& p, int m0,
                                             int n0, int wm, int wn, int lane) {
    const int T0 = lane & 3;
    const int T1 = lane >> 2;
#pragma unroll
    for (int mf = 0; mf < 4; ++mf)
#pragma unroll
        for (int nf = 0; nf < C::kNF; ++nf) {
            const int col = n0 + C::ncol(wn, nf) + T0 * 2;
            const float2 sc = out_scale<C>(p, col);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm + mf * 16 + T1 + h * 8;
                if (row >= p.M || col >= p.N)
                    continue;
                const float2 s = row_scale<C>(p, sc, row);
                float2 v = make_float2(acc[mf][nf][h * 2] * s.x, acc[mf][nf][(h * 2) + 1] * s.y);
                if (p.d32 != nullptr) {
                    *reinterpret_cast<float2*>(p.d32 + (static_cast<size_t>(row) * p.ldd) + col) = v;
                    continue;
                }
                __half2* dst = reinterpret_cast<__half2*>(p.d + (static_cast<size_t>(row) * p.ldd) + col);
                if constexpr (C::kB8)
                    if (p.beta != 0.0f) {
                        const float2 old = __half22float2(*dst);
                        v = make_float2(fmaf(p.beta, old.x, v.x), fmaf(p.beta, old.y, v.y));
                    }
                *dst = __floats2half2_rn(v.x, v.y);
            }
        }
}

// alpha, fp16, staged in so (stride kOS) for 16 B row-contiguous stores (256 MMA threads). 8-bit beta != 0
// stores per fragment: alpha AW^T + beta D in fp32, one rounding.
template <class C>
__device__ __forceinline__ void store_tile(const float (&acc)[4][C::kNF][4], half* so, int m0, int n0, int wm,
                                           int wn, int lane, const TileArgs& p) {
    if (p.d32 != nullptr) {  // fp32 D: per fragment
        store_direct<C>(acc, p, m0, n0, wm, wn, lane);
        return;
    }
    if constexpr (C::kB8)
        if (p.beta != 0.0f) {
            store_direct<C>(acc, p, m0, n0, wm, wn, lane);
            return;
        }
    asm volatile("bar.sync 1, %0;" ::"n"(kMmaThreads));  // every warp left the ring / the last store loop
    const int T0 = lane & 3;
    const int T1 = lane >> 2;
#pragma unroll
    for (int mf = 0; mf < 4; ++mf)
#pragma unroll
        for (int nf = 0; nf < C::kNF; ++nf) {
            const float2 sc = out_scale<C>(p, n0 + C::ncol(wn, nf) + T0 * 2);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float2 s = row_scale<C>(p, sc, m0 + wm + mf * 16 + T1 + h * 8);
                *reinterpret_cast<__half2*>(so + ((wm + mf * 16 + T1 + h * 8) * C::kOS) + C::ncol(wn, nf) +
                                            T0 * 2) = __floats2half2_rn(acc[mf][nf][h * 2] * s.x,
                                                                        acc[mf][nf][h * 2 + 1] * s.y);
            }
        }
    asm volatile("bar.sync 1, %0;" ::"n"(kMmaThreads));
    for (int i = threadIdx.x; i < kBM * (C::kBN / 8); i += kMmaThreads) {
        const int r = i / (C::kBN / 8);
        const int c = (i % (C::kBN / 8)) * 8;
        const int row = m0 + r;
        const int col = n0 + c;
        if (row < p.M && col < p.N)
            *reinterpret_cast<uint4*>(p.d + (static_cast<size_t>(row) * p.ldd) +
                                      col) = *reinterpret_cast<const uint4*>(so + (r * C::kOS) + c);
    }
}

__device__ __forceinline__ uint32_t pack_half2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// FP8 beta != 0: alpha AW^T in fp32 staged in buf, CW columns at a time (rows XOR-swizzled by 8 columns),
// then 4 columns per thread, D = acc + beta * D in fp32 with one rounding, 8 B loads and stores. Bit-equal to
// store_direct; M=512 N=4096 K=4096 data-parallel 48.4 -> 40.2 us (cuBLASLt 33.8).
template <class C, int CW>
__device__ __forceinline__ void store_beta_staged(const float (&acc)[4][C::kNF][4], float* buf, const Ring& g,
                                                  const TileArgs& p) {
    static_assert(C::kBN % CW == 0 && CW % 64 == 0, "whole 64-column chunks");
    const int T0 = g.lane & 3;
    const int T1 = g.lane >> 2;
#pragma unroll
    for (int c0 = 0; c0 < C::kBN; c0 += CW) {
        asm volatile("bar.sync 1, %0;" ::"n"(kMmaThreads));  // the ring / the previous chunk is free
#pragma unroll
        for (int mf = 0; mf < 4; ++mf)
#pragma unroll
            for (int nf = 0; nf < C::kNF; ++nf) {
                const int col = C::ncol(g.wn, nf) + T0 * 2;
                if (col < c0 || col >= c0 + CW)
                    continue;
                const float2 sc = out_scale<C>(p, g.n0 + col);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int row = g.wm + mf * 16 + T1 + h * 8;
                    const float2 s = row_scale<C>(p, sc, g.m0 + row);
                    // NOLINTNEXTLINE(bugprone-implicit-widening-of-multiplication-result): smem < 64 KB
                    *reinterpret_cast<float2*>(buf + (row * CW) + ((col - c0) ^ ((row & 7) << 3))) =
                        make_float2(acc[mf][nf][h * 2] * s.x, acc[mf][nf][(h * 2) + 1] * s.y);
                }
            }
        asm volatile("bar.sync 1, %0;" ::"n"(kMmaThreads));
        for (int i = static_cast<int>(threadIdx.x); i < kBM * (CW / 4); i += kMmaThreads) {
            const int r = i / (CW / 4);
            const int c = (i % (CW / 4)) * 4;
            const int row = g.m0 + r;
            const int col = g.n0 + c0 + c;
            if (row >= p.M || col >= p.N)  // N % 8 == 0: col + 3 < N too
                continue;
            // NOLINTNEXTLINE(bugprone-implicit-widening-of-multiplication-result): smem < 64 KB
            const float4 v = *reinterpret_cast<const float4*>(buf + (r * CW) + (c ^ ((r & 7) << 3)));
            uint2* dst = reinterpret_cast<uint2*>(p.d + (static_cast<size_t>(row) * p.ldd) + col);
            uint2 d = *dst;
            const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&d.x));
            const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&d.y));
            const __half2 o0 = __floats2half2_rn(fmaf(p.beta, lo.x, v.x), fmaf(p.beta, lo.y, v.y));
            const __half2 o1 = __floats2half2_rn(fmaf(p.beta, hi.x, v.z), fmaf(p.beta, hi.y, v.w));
            d.x = *reinterpret_cast<const uint32_t*>(&o0);
            d.y = *reinterpret_cast<const uint32_t*>(&o1);
            *dst = d;
        }
    }
}

// FP8 beta != 0 in the TMA epilogue: data-parallel tiles stage in the dead ring, stream-K in the buffer
// behind the barriers (the producer still fills the ring), both in the widest chunk that fits.
template <class C>
__device__ __forceinline__ void store_beta(const float (&acc)[4][C::kNF][4], const Ring& g,
                                           const TileArgs& p) {
    constexpr int kCap = C::kSk ? 128 + (kBM * C::kOS * 2) - 1024 : C::kStages * C::kStageBytes;
    constexpr int kCW = (C::kBN >= 128 && kBM * 128 * 4 <= kCap) ? 128 : 64;
    if constexpr (kBM * kCW * 4 > kCap) {  // 128x64 stream-K: 17.5 KB behind the barriers, per fragment
        store_direct<C>(acc, p, g.m0, g.n0, g.wm, g.wn, g.lane);
    } else {
        float* buf = reinterpret_cast<float*>(g.smem + (C::kSk ? (C::kStages * C::kStageBytes) + 1024 : 0));
        store_beta_staged<C, kCW>(acc, buf, g, p);
    }
}

// TMA epilogue: alpha, fp16, stmatrix into kBN / 64 boxes of 128 rows x 128 B (128B swizzle) in the ring,
// one TMA store per box; rows / columns past M / N clip in the TMA unit. 8-bit beta != 0: store_beta_staged.
template <class C>
__device__ __forceinline__ void store_tma(const float (&acc)[4][C::kNF][4], const Ring& g, const TileArgs& p,
                                          const CUtensorMap* md) {
    static_assert(C::kStages * C::kStageBytes >= (C::kBN / 64) * kBM * 128, "boxes must fit the ring");
    if (p.d32 != nullptr) {  // fp32 D: per fragment
        store_direct<C>(acc, p, g.m0, g.n0, g.wm, g.wn, g.lane);
        return;
    }
    if constexpr (C::kB8)
        if (p.beta != 0.0f) {
            store_beta<C>(acc, g, p);
            return;
        }
    asm volatile("bar.sync 1, %0;" ::"n"(kMmaThreads));  // every warp left the ring
    const int j = g.lane >> 3;                           // matrix this lane addresses: (h, nf + 1)
    const int T0 = g.lane & 3;
#pragma unroll
    for (int mf = 0; mf < 4; ++mf)
#pragma unroll
        for (int nf = 0; nf < C::kNF; nf += 2) {
            const float2 s0 = out_scale<C>(p, g.n0 + C::ncol(g.wn, nf) + T0 * 2);
            const float2 s1 = out_scale<C>(p, g.n0 + C::ncol(g.wn, nf + 1) + T0 * 2);
            // Fragment rows: c0/c1 at r0, c2/c3 at r0 + 8 (FP8 per-token scales differ between them).
            const int r0 = g.m0 + g.wm + mf * 16 + (g.lane >> 2);
            const float2 s0a = row_scale<C>(p, s0, r0), s0b = row_scale<C>(p, s0, r0 + 8);
            const float2 s1a = row_scale<C>(p, s1, r0), s1b = row_scale<C>(p, s1, r0 + 8);
            const int row = g.wm + mf * 16 + ((j & 1) * 8) + (g.lane & 7);
            const int col = C::ncol(g.wn, nf + (j >> 1));
            stsm_x4(g.s0 + ((col >> 6) * (kBM * 128)) + (row * 128) + ((((col & 63) >> 3) ^ (row & 7)) * 16),
                    pack_half2(acc[mf][nf][0] * s0a.x, acc[mf][nf][1] * s0a.y),
                    pack_half2(acc[mf][nf][2] * s0b.x, acc[mf][nf][3] * s0b.y),
                    pack_half2(acc[mf][nf + 1][0] * s1a.x, acc[mf][nf + 1][1] * s1a.y),
                    pack_half2(acc[mf][nf + 1][2] * s1b.x, acc[mf][nf + 1][3] * s1b.y));
        }
    if constexpr (C::kSq) {
        asm volatile("bar.sync 1, %0;" ::"n"(kMmaThreads));
        store_swiglu_quant<C>(g, p, *reinterpret_cast<const SqArgs*>(md));
        return;
    }
    fence_async_smem();
    asm volatile("bar.sync 1, %0;" ::"n"(kMmaThreads));
    if (threadIdx.x == 0) {
#pragma unroll
        for (int b = 0; b < C::kBN / 64; ++b)
            if (g.n0 + (b * 64) < p.N)
                tma_store_2d(md, g.s0 + (b * kBM * 128), g.n0 + (b * 64), g.m0);
        bulk_commit();
        bulk_wait_read();  // the boxes live in shared memory until the TMA unit has read them
    }
}

}  // namespace imp::nvfp4_tile
