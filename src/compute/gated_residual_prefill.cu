// Qwen4Exp gated residual, prefill rows (n > 1). Math in gated_residual.h.
//
// hc_norm_inject_kernel: grouped RMSNorm + the N = hc inject projection per row (the [n, hc*d] x
// [hc, hc*d]^T GEMM read normed a second time for 4 outputs per row).
// hc_up_mix_kernel: mixw = low @ up^T on FP16 MMA with hc_mix as the epilogue, so the [n, hc*d]
// mixw never reaches memory (written by the up GEMM, read back by hc_mix before).

#include "compute/gated_residual.h"

#include <cuda_fp16.h>

#include <cstdint>

#include "core/logging.h"
#include "quant/nvfp4_gemm_tile_ptx.cuh"

namespace imp {

namespace {

// Local cp.async helpers with "memory" clobbers (smem is read right after the wait).
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes)
                 : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
using nvfp4_tile::ldsm_x4;

constexpr int kHc = 4;
constexpr int kThreads = 256;
constexpr int kStep = kThreads * 8;  // halves per normalize step

__device__ __forceinline__ float sigmoid_(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

// hc_write of one staged row (buffer: x [K], h [d], mixed [d]), hc_write_kernel's expression,
// back to smem and to x in global.
template <int STEPS>
__device__ __forceinline__ void write_row_(half* sx, half* xrow, const half* g_row, int d) {
    constexpr int K = STEPS * kStep;
#pragma unroll
    for (int i = 0; i < STEPS; ++i) {
        const int j = static_cast<int>(threadIdx.x * 8) + (i * kStep);
        const int s = j / d;
        const int jj = j - (s * d);
        const float g = __half2float(g_row[s]);
        float4 xv = *reinterpret_cast<const float4*>(sx + j);
        const float4 hv = *reinterpret_cast<const float4*>(sx + K + jj);
        const float4 mv = *reinterpret_cast<const float4*>(sx + K + d + jj);
        half* xh = reinterpret_cast<half*>(&xv);
        const half* hh = reinterpret_cast<const half*>(&hv);
        const half* mh = reinterpret_cast<const half*>(&mv);
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const half out = __float2half(__half2float(hh[q]) - __half2float(mh[q]));
            const float o = __half2float(out);
            xh[q] = __float2half(__half2float(xh[q]) + (o * g));
        }
        *reinterpret_cast<float4*>(sx + j) = xv;
        *reinterpret_cast<float4*>(xrow + j) = xv;
    }
    __syncthreads();
}

// inv[s] = 1 / rms of stream s of the staged row, hc_grouped_rmsnorm_kernel's order (thread t:
// j = t, t + 256, ...; xor tree; warp 0 over the warp sums).
__device__ __forceinline__ void row_inv_rms_(const half* sx, int d, float eps,
                                             float (&red)[kHc][kThreads / 32], float (&inv)[kHc]) {
    const int warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31);
    float part[kHc] = {};
    for (int j = static_cast<int>(threadIdx.x); j < d; j += kThreads) {
        float v[kHc];
#pragma unroll
        for (int s = 0; s < kHc; ++s)
            v[s] = __half2float(sx[(static_cast<size_t>(s) * d) + j]);
#pragma unroll
        for (int s = 0; s < kHc; ++s)
            part[s] += v[s] * v[s];
    }
#pragma unroll
    for (int s = 0; s < kHc; ++s) {
        for (int off = 16; off > 0; off >>= 1)
            part[s] += __shfl_xor_sync(0xffffffffu, part[s], off);
        if (lane == 0)
            red[s][warp] = part[s];
    }
    __syncthreads();
    if (warp == 0)
#pragma unroll
        for (int s = 0; s < kHc; ++s) {
            float v = (lane < kThreads / 32) ? red[s][lane] : 0.0f;
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0)
                inv[s] = rsqrtf((v / static_cast<float>(d)) + eps);
        }
    __syncthreads();
}

// normed row out of the staged x; INJ: this thread's partial inject dots in dot[].
template <int STEPS, bool INJ>
__device__ __forceinline__ void normalize_row_(const half* sx, half* orow, const float4 (&wv)[STEPS],
                                               const float4 (&iv)[INJ ? STEPS : 1][INJ ? kHc : 1],
                                               const float (&inv)[kHc], int d, float (&dot)[kHc]) {
#pragma unroll
    for (int i = 0; i < STEPS; ++i) {
        const int j = static_cast<int>(threadIdx.x * 8) + (i * kStep);
        const float sc = inv[j / d];
        const float4 xv = *reinterpret_cast<const float4*>(sx + j);
        const half* xh = reinterpret_cast<const half*>(&xv);
        const half* wh = reinterpret_cast<const half*>(&wv[i]);
        float4 ov;
        half* oh = reinterpret_cast<half*>(&ov);
#pragma unroll
        for (int q = 0; q < 8; ++q)
            oh[q] = __float2half(__half2float(xh[q]) * sc * (1.0f + __half2float(wh[q])));
        *reinterpret_cast<float4*>(orow + j) = ov;
        if constexpr (INJ) {
#pragma unroll
            for (int r = 0; r < kHc; ++r) {
                const half* ih = reinterpret_cast<const half*>(&iv[i][r]);
#pragma unroll
                for (int q = 0; q < 8; ++q)
                    dot[r] = fmaf(__half2float(oh[q]), __half2float(ih[q]), dot[r]);
            }
        }
    }
}

// Block sum of dot[r], then inj = 2 * sigmoid(half(y) / hc) as hc_inject_weights on the GEMM output.
__device__ __forceinline__ void inject_out_(float (&dot)[kHc], float (&red)[kHc][kThreads / 32],
                                            half* inj_row, float inv_hc) {
    const int warp = static_cast<int>(threadIdx.x >> 5), lane = static_cast<int>(threadIdx.x & 31);
    __syncthreads();  // red reused
#pragma unroll
    for (int r = 0; r < kHc; ++r) {
        for (int off = 16; off > 0; off >>= 1)
            dot[r] += __shfl_xor_sync(0xffffffffu, dot[r], off);
        if (lane == 0)
            red[r][warp] = dot[r];
    }
    __syncthreads();
    if (warp == 0 && lane < kHc) {
        float y = 0.0f;
#pragma unroll
        for (int q = 0; q < kThreads / 32; ++q)
            y += red[lane][q];
        const float g = __half2float(__float2half(y)) * inv_hc;
        inj_row[lane] = __float2half(2.0f * sigmoid_(g));
    }
}

struct NormInjectArgs {
    half* x;
    const half* w;
    const half* inject;
    half* normed;
    half* inj;
    const half* h;      // WR: the block's h = mixed + out rows
    const half* mixed;  // WR
    int n, d;
    float eps, inv_hc;
};

// ROWS rows per block, 256 threads, the row staged in smem (double buffer, next row in flight).
// normed is bit-identical to hc_grouped_rmsnorm. The inject weights of this thread's 8-half slots
// stay in registers for all rows. WR: hc_write of the previous block first (x += half(h - mixed) *
// inj, inj = that block's gates), x written back; h and mixed rows are staged with x.
template <int STEPS, int ROWS, bool INJ, bool WR>
__global__ void __launch_bounds__(kThreads) hc_norm_inject_kernel(NormInjectArgs a) {
    constexpr int K = STEPS * kStep;
    const int d = a.d;
    const int BS = WR ? K + (2 * d) : K;         // halves per buffer: x row [, h row, mixed row]
    extern __shared__ __align__(16) half s_x[];  // [2][BS]
    __shared__ float red[kHc][kThreads / 32];
    __shared__ float inv[kHc];
    const int row0 = static_cast<int>(blockIdx.x) * ROWS;

    float4 wv[STEPS];
    [[maybe_unused]] float4 iv[INJ ? STEPS : 1][INJ ? kHc : 1];
#pragma unroll
    for (int i = 0; i < STEPS; ++i) {
        const int j = static_cast<int>(threadIdx.x * 8) + (i * kStep);
        wv[i] = *reinterpret_cast<const float4*>(a.w + j);
        if constexpr (INJ) {
#pragma unroll
            for (int r = 0; r < kHc; ++r)
                iv[i][r] = *reinterpret_cast<const float4*>(a.inject + (static_cast<size_t>(r) * K) + j);
        }
    }
    auto stage = [&](int row, int buf) {
        const half* src = a.x + (static_cast<size_t>(row) * K);
        half* dst = s_x + (static_cast<size_t>(buf) * BS);
#pragma unroll
        for (int i = 0; i < STEPS; ++i) {
            const int j = static_cast<int>(threadIdx.x * 8) + (i * kStep);
            cp_async16(smem_u32(dst + j), src + j, 16);
        }
        // Braces required: nvcc 13.5 dropped the commit after an unbraced `if constexpr (false) for {}`
        // (no cp.async.commit_group in the PTX, the first row of each block read unfinished smem).
        if constexpr (WR) {
            for (int j = static_cast<int>(threadIdx.x * 8); j < d; j += kStep) {
                cp_async16(smem_u32(dst + K + j), a.h + (static_cast<size_t>(row) * d) + j, 16);
                cp_async16(smem_u32(dst + K + d + j), a.mixed + (static_cast<size_t>(row) * d) + j, 16);
            }
        }
        cp_async_commit();
    };
    stage(row0, 0);

    for (int rr = 0; rr < ROWS && row0 + rr < a.n; ++rr) {
        const int row = row0 + rr;
        half* sx = s_x + (static_cast<size_t>(rr & 1) * BS);
        if (rr + 1 < ROWS && row + 1 < a.n) {
            stage(row + 1, (rr + 1) & 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        if constexpr (WR)
            write_row_<STEPS>(sx, a.x + (static_cast<size_t>(row) * K),
                              a.inj + (static_cast<size_t>(row) * kHc), d);
        row_inv_rms_(sx, d, a.eps, red, inv);
        float dot[kHc] = {};
        normalize_row_<STEPS, INJ>(sx, a.normed + (static_cast<size_t>(row) * K), wv, iv, inv, d, dot);
        if constexpr (INJ)
            inject_out_(dot, red, a.inj + (static_cast<size_t>(row) * kHc), a.inv_hc);
        __syncthreads();  // red / inv and this buffer are rewritten by the next row
    }
}

// Up GEMM + mix. CTA: BM rows x BJ columns j of every stream (BN = 4 * BJ up rows), 4 warps as
// 2 (rows) x 2 (j), warp tile 32 rows x 16 j x 4 streams, so a thread holds all 4 streams of its
// (row, j) pairs and the mix runs on the accumulators. K in BK = 64 steps through a 2-stage
// cp.async ring on XOR-swizzled 128 B rows; each step accumulates FP16 (full-rate MMA; FP32
// accumulate runs at 1/4 on sm_120) and is added into FP32. normed is loaded at entry, under the MMA.
namespace upmix {
constexpr int kBM = 64;
constexpr int kBJ = 32;
constexpr int kBN = kHc * kBJ;
constexpr int kBK = 64;
constexpr int kCtaThreads = 128;
constexpr int kABytes = kBM * kBK * 2;
constexpr int kStageBytes = kABytes + (kBN * kBK * 2);
constexpr int kSmem = 2 * kStageBytes;  // 48 KiB: two CTAs per SM
}  // namespace upmix

__device__ __forceinline__ void mma16_(uint32_t (&d)[2], const uint32_t a[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// kSilu: x = silu(x / hc) over one A stage in smem, then a barrier: hc_silu_div_kernel's math and fp16
// rounding. Every thread of the CTA calls it.
template <bool kSilu>
__device__ __forceinline__ void silu_stage_(uint8_t* stage, int tid, int hc) {
    if constexpr (!kSilu)
        return;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    using namespace upmix;
    auto* a = reinterpret_cast<uint4*>(stage);
#pragma unroll
    for (int i = tid; i < kABytes / 16; i += kCtaThreads) {
        uint4 v = a[i];
        auto* p = reinterpret_cast<__half2*>(&v);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float x0 = __low2float(p[e]) * inv_hc, x1 = __high2float(p[e]) * inv_hc;
            p[e] = __halves2half2(__float2half(x0 * sigmoid_(x0)), __float2half(x1 * sigmoid_(x1)));
        }
        a[i] = v;
    }
    __syncthreads();
}

// kSilu: low holds the down GEMM output; each A stage gets x = silu(x / hc) in smem first, the math and
// fp16 rounding of hc_silu_div_kernel, so the result is bit-identical to hc_silu_div + hc_up_mix.
template <bool kSilu>
__global__ void __launch_bounds__(upmix::kCtaThreads) hc_up_mix_kernel(
    const half* __restrict__ low, const half* __restrict__ up, const half* __restrict__ normed,
    half* __restrict__ out, half* __restrict__ out2, half* __restrict__ out3, int n, int d, int R, int hc) {
    using namespace upmix;
    extern __shared__ __align__(128) uint8_t smem[];
    const uint32_t sbase = smem_u32(smem);
    const int m0 = static_cast<int>(blockIdx.y) * kBM;
    const int j0 = static_cast<int>(blockIdx.x) * kBJ;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = (warp & 1) * 32;
    const int wj = (warp >> 1) * 16;
    const int T0 = lane & 3, T1 = lane >> 2, lr = lane & 7, lm = lane >> 3;
    const size_t K = static_cast<size_t>(kHc) * d;

    // normed of this thread's outputs: [mf][h][q][s] half2 at (row, s*d + j .. j+1).
    uint32_t nv[2][2][2][kHc];
#pragma unroll
    for (int mf = 0; mf < 2; ++mf)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int row = m0 + wm + (mf * 16) + T1 + (q * 8);
                const int j = j0 + wj + (h * 8) + (T0 * 2);
#pragma unroll
                for (int s = 0; s < kHc; ++s)
                    nv[mf][h][q][s] = row < n ? *reinterpret_cast<const uint32_t*>(
                                                    normed + (row * K) + (static_cast<size_t>(s) * d) + j)
                                              : 0u;
            }

    auto load_stage = [&](int st, int kt) {
        const uint32_t base = sbase + (st * kStageBytes);
#pragma unroll
        for (int i = 0; i < (kBM * 8) / kCtaThreads; ++i) {
            const int c = tid + (i * kCtaThreads);
            const int r = c >> 3, ch = c & 7;
            const int grow = m0 + r;
            const half* src = low + (static_cast<size_t>(grow < n ? grow : n - 1) * R) +
                              (static_cast<size_t>(kt) * kBK) + (static_cast<size_t>(ch) * 8);
            cp_async16(base + (r * 128) + ((ch ^ (r & 7)) * 16), src, grow < n ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < (kBN * 8) / kCtaThreads; ++i) {
            const int c = tid + (i * kCtaThreads);
            const int r = c >> 3, ch = c & 7;
            const int grow = ((r / kBJ) * d) + j0 + (r % kBJ);
            const half* src = up + (static_cast<size_t>(grow) * R) + (static_cast<size_t>(kt) * kBK) +
                              (static_cast<size_t>(ch) * 8);
            cp_async16(base + kABytes + (r * 128) + ((ch ^ (r & 7)) * 16), src, 16);
        }
        cp_async_commit();
    };

    float acc[2][2 * kHc][4] = {};
    const int KT = R / kBK;
    load_stage(0, 0);
    for (int kt = 0; kt < KT; ++kt) {
        if (kt + 1 < KT) {
            load_stage((kt + 1) & 1, kt + 1);
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();
        silu_stage_<kSilu>(smem + static_cast<ptrdiff_t>((kt & 1) * kStageBytes), tid, hc);
        const uint32_t sa = sbase + ((kt & 1) * kStageBytes);
        uint32_t t[2][2 * kHc][2] = {};
#pragma unroll
        for (int c = 0; c < kBK / 16; ++c) {
            uint32_t af[2][4];
#pragma unroll
            for (int mf = 0; mf < 2; ++mf) {
                const int r = wm + (mf * 16) + lr + ((lm & 1) * 8);
                ldsm_x4(af[mf], sa + (r * 128) + ((((c * 2) + (lm >> 1)) ^ (r & 7)) * 16));
            }
#pragma unroll
            for (int s = 0; s < kHc; ++s) {
                uint32_t bf[4];
                const int r = (s * kBJ) + wj + ((lm >> 1) * 8) + lr;
                ldsm_x4(bf, sa + kABytes + (r * 128) + ((((c * 2) + (lm & 1)) ^ (r & 7)) * 16));
#pragma unroll
                for (int mf = 0; mf < 2; ++mf) {
                    const int n0 = s * 2;
                    mma16_(t[mf][n0], af[mf], bf[0], bf[1]);
                    mma16_(t[mf][n0 + 1], af[mf], bf[2], bf[3]);
                }
            }
        }
#pragma unroll
        for (int mf = 0; mf < 2; ++mf)
#pragma unroll
            for (int nf = 0; nf < 2 * kHc; ++nf) {
                const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&t[mf][nf][0]));
                const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&t[mf][nf][1]));
                acc[mf][nf][0] += lo.x;
                acc[mf][nf][1] += lo.y;
                acc[mf][nf][2] += hi.x;
                acc[mf][nf][3] += hi.y;
            }
        __syncthreads();  // the next iteration's load overwrites this stage
    }

    // hc_mix on the accumulators: mixw rounded to FP16 as the GEMM output was, streams in order.
#pragma unroll
    for (int mf = 0; mf < 2; ++mf)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int row = m0 + wm + (mf * 16) + T1 + (q * 8);
                if (row >= n)
                    continue;
                const int j = j0 + wj + (h * 8) + (T0 * 2);
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
                for (int s = 0; s < kHc; ++s) {
                    const float2 nf = __half22float2(*reinterpret_cast<const __half2*>(&nv[mf][h][q][s]));
                    const int nf_i = (s * 2) + h, e0 = q * 2;
                    const float y0 = __half2float(__float2half(acc[mf][nf_i][e0]));
                    const float y1 = __half2float(__float2half(acc[mf][nf_i][e0 + 1]));
                    a0 += sigmoid_(y0) * nf.x;
                    a1 += sigmoid_(y1) * nf.y;
                }
                const __half2 r = __floats2half2_rn(a0 / static_cast<float>(hc), a1 / static_cast<float>(hc));
                const size_t o = (static_cast<size_t>(row) * d) + j;
                *reinterpret_cast<__half2*>(out + o) = r;
                if (out2)
                    *reinterpret_cast<__half2*>(out2 + o) = r;
                if (out3)
                    *reinterpret_cast<__half2*>(out3 + o) = r;
            }
}

template <int STEPS, int ROWS, bool INJ, bool WR>
bool launch_norm_inject_rows(const NormInjectArgs& a, cudaStream_t stream) {
    auto* kern = hc_norm_inject_kernel<STEPS, ROWS, INJ, WR>;
    // Two row buffers: 32 KiB (K = 8192) .. 60 KiB (WR, K = 10240).
    const size_t smem = 2 * static_cast<size_t>((STEPS * kStep) + (WR ? 2 * a.d : 0)) * sizeof(half);
    static const bool smem_ok = cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                     64 * 1024) == cudaSuccess;
    if (!smem_ok || smem > size_t{64} * 1024)
        return false;
    kern<<<(a.n + ROWS - 1) / ROWS, kThreads, smem, stream>>>(a);
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

// 4 rows per block share the register-held weights; below 512 rows one row per block keeps the
// grid wide (per-row math is the same, so a row's bits do not depend on the choice).
template <int STEPS, bool INJ, bool WR>
bool launch_norm_inject(const NormInjectArgs& a, cudaStream_t stream) {
    return a.n >= 512 ? launch_norm_inject_rows<STEPS, 4, INJ, WR>(a, stream)
                      : launch_norm_inject_rows<STEPS, 1, INJ, WR>(a, stream);
}

template <int STEPS>
bool launch_norm_inject_steps(const NormInjectArgs& a, cudaStream_t stream) {
    if (a.h != nullptr)
        return launch_norm_inject<STEPS, true, true>(a, stream);
    return a.inject != nullptr ? launch_norm_inject<STEPS, true, false>(a, stream)
                               : launch_norm_inject<STEPS, false, false>(a, stream);
}

bool a16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

// Shapes and alignment hc_norm_inject_kernel needs (16 B rows, K = 4 or 5 normalize steps).
bool norm_inject_ok(const Tensor& x, const Tensor& w, const Tensor* inject, const Tensor& normed, int hc,
                    int d) {
    const int64_t K = static_cast<int64_t>(hc) * d;
    const int64_t steps = K / kStep;
    const bool shape = hc == kHc && x.shape[0] >= 1 && K % kStep == 0 && (steps == 4 || steps == 5) &&
                       x.shape[1] == K && d % 8 == 0;
    const bool types = x.qtype == QType::F16 && w.qtype == QType::F16 && normed.qtype == QType::F16;
    const bool inj_ok = inject == nullptr || (inject->qtype == QType::F16 && inject->shape[0] == hc &&
                                              inject->shape[1] == K && a16(inject->data));
    return shape && types && inj_ok && a16(x.data) && a16(w.data) && a16(normed.data);
}

}  // namespace

bool hc_norm_inject(const Tensor& x, const Tensor& w, const Tensor* inject, Tensor& normed, Tensor& inj,
                    int hc, int d, float eps, cudaStream_t stream, const Tensor* write_h,
                    const Tensor* write_mixed) {
    const bool wr = write_h != nullptr;
    if (!norm_inject_ok(x, w, inject, normed, hc, d) ||
        (wr &&
         (inject == nullptr || write_mixed == nullptr || !a16(write_h->data) || !a16(write_mixed->data))))
        return false;
    const NormInjectArgs a{static_cast<half*>(x.data),
                           static_cast<const half*>(w.data),
                           inject ? static_cast<const half*>(inject->data) : nullptr,
                           static_cast<half*>(normed.data),
                           inject ? static_cast<half*>(inj.data) : nullptr,
                           wr ? static_cast<const half*>(write_h->data) : nullptr,
                           wr ? static_cast<const half*>(write_mixed->data) : nullptr,
                           static_cast<int>(x.shape[0]),
                           d,
                           eps,
                           1.0f / static_cast<float>(hc)};
    return (static_cast<int64_t>(hc) * d) / kStep == 4 ? launch_norm_inject_steps<4>(a, stream)
                                                       : launch_norm_inject_steps<5>(a, stream);
}

bool hc_up_mix(const Tensor& low, const Tensor& up, const Tensor& normed, Tensor& out, int hc, int d,
               cudaStream_t stream, Tensor* out2, Tensor* out3, bool silu_low) {
    const int n = static_cast<int>(low.shape[0]);
    const int R = static_cast<int>(low.shape[1]);
    if (hc != kHc || n < 1 || d % upmix::kBJ != 0 || R % upmix::kBK != 0 || up.shape[1] != R ||
        up.shape[0] != static_cast<int64_t>(hc) * d || up.qtype != QType::F16 || low.qtype != QType::F16 ||
        normed.qtype != QType::F16 || !a16(low.data) || !a16(up.data) || !a16(normed.data) ||
        !a16(out.data) || (out2 && !a16(out2->data)) || (out3 && !a16(out3->data)))
        return false;
    auto* const kernel = silu_low ? hc_up_mix_kernel<true> : hc_up_mix_kernel<false>;
    static const bool carve_ok = cudaFuncSetAttribute(hc_up_mix_kernel<false>,
                                                      cudaFuncAttributePreferredSharedMemoryCarveout,
                                                      cudaSharedmemCarveoutMaxShared) == cudaSuccess &&
                                 cudaFuncSetAttribute(hc_up_mix_kernel<true>,
                                                      cudaFuncAttributePreferredSharedMemoryCarveout,
                                                      cudaSharedmemCarveoutMaxShared) == cudaSuccess;
    (void)carve_ok;
    const dim3 grid(d / upmix::kBJ, (n + upmix::kBM - 1) / upmix::kBM);
    kernel<<<grid, upmix::kCtaThreads, upmix::kSmem, stream>>>(
        static_cast<const half*>(low.data), static_cast<const half*>(up.data),
        static_cast<const half*>(normed.data), static_cast<half*>(out.data),
        out2 ? static_cast<half*>(out2->data) : nullptr, out3 ? static_cast<half*>(out3->data) : nullptr, n,
        d, R, hc);
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

}  // namespace imp
