// I8B32 projection kernel template (gemv_i8b32.cu; tests/bench/test_i8b32_proj_bench.cu times its instances):
// the streamed split-K scheme of gemv_fp8_rowscale_f16.cu (warp w = K quarter w, cp.async ring of whole
// weight lines) with int8 weights scaled per 32-k block before the MMA. Every instance runs the same
// per-warp MMA chain and reduce, so all of them write the same bits.
#pragma once

#include "compute/gemv_fp8_rowscale_mma.cuh"
#include "core/pdl_device.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace imp::i8b32 {

using fp8_rowscale::add_partials;
using fp8_rowscale::cp_async16;
using fp8_rowscale::cp_async_commit;
using fp8_rowscale::cp_async_wait;
using fp8_rowscale::kThreads;
using fp8_rowscale::kWarps;
using fp8_rowscale::mma_16816;
using fp8_rowscale::stash_partials;
using fp8_rowscale::word;

// Up to three projections of one activation (q | k | v), one launch: CTA b < blk_end[0] serves matrix 0,
// then 1, then 2. n = 1 is a plain projection.
struct ProjSet {
    const uint8_t* W[3];
    const half* scales[3];
    half* y[3];
    int M[3];
    int blk_end[3];
    int n;
};

// Two int8 (low 16 bits) -> half2, times the block scale.
__device__ __forceinline__ uint32_t i8x2_scaled(uint32_t two, __half2 s2) {
    const float lo = static_cast<float>(static_cast<int8_t>(two & 0xffu));
    const float hi = static_cast<float>(static_cast<int8_t>((two >> 8) & 0xffu));
    const __half2 h = __hmul2(__floats2half2_rn(lo, hi), s2);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// One 64-wide K chunk. Lane t holds weights 16 t .. 16 t + 15 of the chunk: the first 32-k block for
// t < 2, the second otherwise (sw = the two block scales of the lane's weight row, per tile).
template <int MT, int kNT>
__device__ __forceinline__ void mma_chunk_i8(float (&acc)[MT][kNT][4], const uint4 (&wr)[kNT],
                                             const uint32_t (&sw)[kNT], const uint4 (&xr)[MT][2][2], int t) {
    __half2 s2[kNT];
#pragma unroll
    for (int j = 0; j < kNT; ++j) {
        const uint32_t one = t < 2 ? (sw[j] & 0xffffu) : (sw[j] >> 16);
        const uint32_t both = one | (one << 16);
        s2[j] = *reinterpret_cast<const __half2*>(&both);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        uint32_t b0[kNT], b1[kNT];
#pragma unroll
        for (int j = 0; j < kNT; ++j) {
            const uint32_t wv = word(wr[j], s);
            b0[j] = i8x2_scaled(wv & 0xffffu, s2[j]);
            b1[j] = i8x2_scaled(wv >> 16, s2[j]);
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const uint4& lo0 = xr[mt][0][s >> 1];
            const uint4& lo1 = xr[mt][1][s >> 1];
            const int w0 = (2 * s) & 3;
            const uint32_t a0 = word(lo0, w0), a2 = word(lo0, w0 + 1);
            const uint32_t a1 = word(lo1, w0), a3 = word(lo1, w0 + 1);
#pragma unroll
            for (int j = 0; j < kNT; ++j)
                mma_16816(acc[mt][j], a0, a1, a2, a3, b0[j], b1[j]);
        }
    }
}

// Accumulators -> fp16 rows (no row scale: the block scales went into the weights).
template <int MT, int kNT>
__device__ __forceinline__ void store_plain(const float (&acc)[MT][kNT][4], half* __restrict__ y, int M,
                                            int n_rows, int n_base, int g, int t) {
#pragma unroll
    for (int j = 0; j < kNT; ++j)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int col = n_base + (8 * j) + (2 * t) + e;
            if (col >= M)
                continue;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int r0 = (mt * 16) + g;
                if (r0 < n_rows)
                    y[(static_cast<int64_t>(r0) * M) + col] = __float2half(acc[mt][j][e]);
                if (r0 + 8 < n_rows)
                    y[(static_cast<int64_t>(r0 + 8) * M) + col] = __float2half(acc[mt][j][2 + e]);
            }
        }
}

__device__ __forceinline__ void cp_async4(uint32_t smem, const void* gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem), "l"(gmem) : "memory");
}

// load_x_chunk with ld.global.cg: x is the predecessor's output, and a PDL grid runs while that grid still
// writes it, which breaks the read-only contract of __ldg (texts diverged run to run).
template <int MT>
__device__ __forceinline__ void load_x_chunk_cg(uint4 (&xr)[MT][2][2], const uint4* const (&xp)[MT][2],
                                                const bool (&x_ok)[MT][2], int k0, int t) {
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint4* p = xp[mt][h] + (k0 >> 3) + (2 * t);
            xr[mt][h][0] = x_ok[mt][h] ? __ldcg(p) : zero;
            xr[mt][h][1] = x_ok[mt][h] ? __ldcg(p + 1) : zero;
        }
}

// Per-warp smem of the ring: kS slots of kR weight lines, S bytes each at a pitch of 1.5 S (rows g, g + 1
// in opposite bank halves).
template <int kNT, int kS, int S>
constexpr int ring_bytes() {
    return kS * kNT * 8 * (S + (S / 2));
}
// Block scales of the warp's K quarter, kNT * 8 rows of K / 64 bytes, pitch + 4 against bank conflicts.
__host__ __device__ constexpr int sc_pitch(int K) { return (K / 64) + 4; }

// Dynamic smem: kWarps rings, then kWarps scale tiles, then (kXRing) kWarps x kS slots of 2 S bytes of x.
template <int kNT, int kS, int S, bool kXRing>
__host__ __device__ constexpr int smem_bytes(int K) {
    return (kWarps * ring_bytes<kNT, kS, S>()) + (kWarps * kNT * 8 * sc_pitch(K)) +
           (kXRing ? kWarps * kS * 2 * S : 0);
}

// The CTA's matrix of the set and its first weight row.
struct Tile {
    const uint8_t* W;
    const half* scales;
    half* y;
    int M;
    int n_base;
};

template <int kR>
__device__ __forceinline__ Tile pick_tile(const ProjSet& set) {
    int blk = static_cast<int>(blockIdx.x);
    int m = 0;
    if (set.n > 1 && blk >= set.blk_end[0])
        m = blk >= set.blk_end[1] ? 2 : 1;
    if (m == 1)
        return {set.W[1], set.scales[1], set.y[1], set.M[1], (blk - set.blk_end[0]) * kR};
    if (m == 2)
        return {set.W[2], set.scales[2], set.y[2], set.M[2], (blk - set.blk_end[1]) * kR};
    return {set.W[0], set.scales[0], set.y[0], set.M[0], blk * kR};
}

// The warp's block scales (kR rows x K / 256 words, row r = global row min(n_base + r, M - 1)) to smem.
template <int kR>
__device__ __forceinline__ void copy_scales(uint32_t sc_smem, const Tile& tl, int K, int k_begin, int lane) {
    const int wpr = K / 256;
    const int scp = sc_pitch(K);
    for (int i = lane; i < kR * wpr; i += 32) {
        const int row = i / wpr;
        const int w = i - (row * wpr);
        const int64_t r = min(tl.n_base + row, tl.M - 1);
        const int64_t src = (r * (K / 32)) + (k_begin / 32) + static_cast<int64_t>(2 * w);
        cp_async4(sc_smem + (row * scp) + (4 * w), tl.scales + src);
    }
}

// One warp's cp.async plan for its kR weight lines of S bytes per stage.
template <int kNT, int S>
struct LinePlan {
    static constexpr int kLanes = S / 16;  // lanes per weight row of a load
    static constexpr int kRowsPerLoad = 32 / kLanes;
    static constexpr int kLoads = (kNT * 8) / kRowsPerLoad;
    static constexpr int kPitch = S + (S / 2);
    const uint8_t* src[kLoads];
    uint32_t dst[kLoads];

    __device__ __forceinline__ LinePlan(const Tile& tl, int K, int k_begin, int lane) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int row = (i * kRowsPerLoad) + (lane / kLanes);
            const int64_t r = min(tl.n_base + row, tl.M - 1);  // clamped rows are never stored
            const int64_t off = (r * K) + k_begin + static_cast<int64_t>((lane % kLanes) * 16);
            src[i] = tl.W + off;
            dst[i] = (row * kPitch) + ((lane % kLanes) * 16);
        }
    }
    __device__ __forceinline__ void issue(uint32_t slot, int st) const {
#pragma unroll
        for (int i = 0; i < kLoads; ++i)
            cp_async16(slot + dst[i], src[i] + (static_cast<int64_t>(st) * S));
    }
};

// Fragment rows of x for the ldcg path: lane rows g and g + 8 of each m16 tile, zero past n_rows.
template <int MT>
__device__ __forceinline__ void x_rows(const uint4* (&xp)[MT][2], bool (&x_ok)[MT][2], const half* x, int K,
                                       int n_rows, int g) {
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = (mt * 16) + (h * 8) + g;
            x_ok[mt][h] = r < n_rows;
            xp[mt][h] = reinterpret_cast<const uint4*>(x + (static_cast<int64_t>(x_ok[mt][h] ? r : 0) * K));
        }
}

// kXRing: the stage's x chunks from its ring slot; lanes g == 0 hold row 0, every other fragment row is
// zero as in load_x_chunk_cg with n_rows == 1.
template <int MT, int kC>
__device__ __forceinline__ void x_from_ring(uint4 (&xc)[kC][MT][2][2], const uint8_t* s_x, int g, int t) {
    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int cc = 0; cc < kC; ++cc) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h)
                xc[cc][mt][h][0] = xc[cc][mt][h][1] = zero;
        const int off = 2 * ((cc * 64) + (16 * t));
        const uint4* p = reinterpret_cast<const uint4*>(s_x + off);
        if (g == 0) {
            xc[cc][0][0][0] = p[0];
            xc[cc][0][0][1] = p[1];
        }
    }
}

template <int kC, int kNT>
__device__ __forceinline__ void scales_of_stage(uint32_t (&sc)[kC][kNT], const uint8_t* s_sc, int scp, int st,
                                                int g) {
#pragma unroll
    for (int cc = 0; cc < kC; ++cc)
#pragma unroll
        for (int j = 0; j < kNT; ++j) {
            const int off = (((8 * j) + g) * scp) + (4 * ((st * kC) + cc));
            sc[cc][j] = *reinterpret_cast<const uint32_t*>(s_sc + off);
        }
}

template <int MT, int kNT, int kC, int kPitch>
__device__ __forceinline__ void mma_stage(float (&acc)[MT][kNT][4], const uint8_t* slot,
                                          const uint32_t (&sc)[kC][kNT], const uint4 (&xc)[kC][MT][2][2],
                                          int g, int t) {
#pragma unroll
    for (int cc = 0; cc < kC; ++cc) {
        uint4 wr[kNT];
#pragma unroll
        for (int j = 0; j < kNT; ++j) {
            const int off = (((8 * j) + g) * kPitch) + (cc * 64) + (16 * t);
            wr[j] = *reinterpret_cast<const uint4*>(slot + off);
        }
        mma_chunk_i8<MT, kNT>(acc, wr, sc[cc], xc[cc], t);
    }
}

// Block scales go to smem with the first weight stage. kXRing (n_rows == 1): x rides in the ring with each
// stage's weights (cp.async.cg reads through L2, so after pdl_wait it sees the predecessor's x; an __ldg read
// stale x); else x comes one stage ahead by __ldcg. kPdl: launched as a programmatic dependent (no trigger),
// weights and scales issued before pdl_wait (immutable), x after it.
template <int MT, int kNT, int kS, int S, bool kXRing, bool kPdl>
__global__ void __launch_bounds__(kThreads) i8_proj_kernel(ProjSet set, const half* x, int K, int n_rows) {
    constexpr int kC = S / 64;  // MMA chunks per stage
    constexpr int kR = kNT * 8;
    using Plan = LinePlan<kNT, S>;
    constexpr int kSlot = kR * Plan::kPitch;
    constexpr int kRing = ring_bytes<kNT, kS, S>();
    __shared__ float s_red[kWarps - 1][MT * kNT * 4][32];
    extern __shared__ __align__(16) uint8_t ring_smem[];
    const Tile tl = pick_tile<kR>(set);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int k_begin = warp * (K / kWarps);
    const int n_stages = K / (kWarps * S);
    const int scp = sc_pitch(K);
    const int ring_off = warp * kRing;
    const int sc_off = (kWarps * kRing) + (warp * kR * scp);
    const int x_off = (kWarps * kRing) + (kWarps * kR * scp) + (warp * kS * 2 * S);
    const uint32_t smem0 = static_cast<uint32_t>(__cvta_generic_to_shared(ring_smem));
    const Plan plan(tl, K, k_begin, lane);
    auto issue = [&](int st, bool with_x) {
        if (st < n_stages) {
            plan.issue(smem0 + ring_off + ((st % kS) * kSlot), st);
            const int xk = k_begin + (st * S) + (8 * lane);  // halves
            if (with_x && lane < S / 8)
                cp_async16(smem0 + x_off + ((st % kS) * 2 * S) + (16 * lane), x + xk);
        }
    };
    copy_scales<kR>(smem0 + sc_off, tl, K, k_begin, lane);
    issue(0, false);  // group 0: scales + stage 0 weights (+ stage 0 x after the wait)
    if constexpr (!kXRing) {
        cp_async_commit();
#pragma unroll
        for (int s = 1; s < kS - 1; ++s) {
            issue(s, false);
            cp_async_commit();
        }
    }
    if constexpr (kPdl)
        pdl_wait();  // x is the predecessor's output
    if constexpr (kXRing) {
        const int xk = k_begin + (8 * lane);
        if (lane < S / 8)
            cp_async16(smem0 + x_off + (16 * lane), x + xk);
        cp_async_commit();
#pragma unroll
        for (int s = 1; s < kS - 1; ++s) {
            issue(s, true);
            cp_async_commit();
        }
    }

    const uint4* xp[MT][2];
    bool x_ok[MT][2];
    x_rows<MT>(xp, x_ok, x, K, n_rows, g);
    float acc[MT][kNT][4] = {};
    uint4 xn[kC][MT][2][2];
    if constexpr (!kXRing) {
#pragma unroll
        for (int cc = 0; cc < kC; ++cc)
            load_x_chunk_cg<MT>(xn[cc], xp, x_ok, k_begin + (cc * 64), t);
    }
    for (int st = 0; st < n_stages; ++st) {
        uint4 xc[kC][MT][2][2];
        if constexpr (!kXRing) {
#pragma unroll
            for (int cc = 0; cc < kC; ++cc) {
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        xc[cc][mt][h][0] = xn[cc][mt][h][0];
                        xc[cc][mt][h][1] = xn[cc][mt][h][1];
                    }
                if (st + 1 < n_stages)
                    load_x_chunk_cg<MT>(xn[cc], xp, x_ok, k_begin + ((st + 1) * S) + (cc * 64), t);
            }
        }
        cp_async_wait<kS - 2>();
        __syncwarp();
        issue(st + kS - 1, kXRing);  // refills the slot consumed by stage st - 1
        cp_async_commit();
        const int slot_off = ring_off + ((st % kS) * kSlot);
        const int x_slot_off = x_off + ((st % kS) * 2 * S);
        if constexpr (kXRing)
            x_from_ring<MT, kC>(xc, ring_smem + x_slot_off, g, t);
        uint32_t sc[kC][kNT];
        scales_of_stage<kC, kNT>(sc, ring_smem + sc_off, scp, st, g);
        mma_stage<MT, kNT, kC, Plan::kPitch>(acc, ring_smem + slot_off, sc, xc, g, t);
        __syncwarp();
    }
    cp_async_wait<0>();

    if (warp > 0)
        stash_partials<MT, kNT>(acc, s_red[warp - 1], lane);
    __syncthreads();
    if (warp != 0)
        return;
    add_partials<MT, kNT>(acc, s_red, lane);
    store_plain<MT, kNT>(acc, tl.y, tl.M, n_rows, tl.n_base, g, t);
}

}  // namespace imp::i8b32
