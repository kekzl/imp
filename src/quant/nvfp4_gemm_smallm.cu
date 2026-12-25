// Small-M NVFP4 GEMM: y[m,n] = W_nvfp4[n,:] @ x[m,:] for M<=32, W in PLAIN layout (packed
// nibbles + linear FP8 micro-scales), x FP16. W4A16, Marlin recipe: dequantizes the weight
// tile to FP16 in shared memory (scales folded in) and runs plain FP16 tensor-core MMA, no
// block-scaled MMA so no 128-row SF atom constraint on tile shape.
// Block layout: 128 threads (4 warps), block tile M(32)xNR(32), each warp owns one 16x16
// sub-tile; per K-tile the block stages x[32,kKT] and the dequantized weight[NR,kKT] (FP16)
// in shared memory, kKT/16 MMAs per warp. Weight bytes read from DRAM exactly once per
// GEMM; x re-reads from L2 per block; global loads for tile t+1 prefetch during tile t's
// MMA stream (double buffering).

#include "quant/nvfp4_gemm.h"
#include "quant/nvfp4_gemm_internal.cuh"
#include "quant/fp8_utils.cuh"
#include "core/logging.h"

#include <algorithm>
#include <cuda_fp16.h>
#include <mma.h>

namespace imp {
namespace {

using namespace nvcuda;

// x is re-read by every block from L2 (the whole [M,K] tile is ~327 KiB of a 96 MiB L2);
// its loads are marked evict-last so the once-only weight stream cannot push it out
// (complementary to the __ldcs on weights). Blackwell's evict_last needs 256-bit vectors
// (v8.b32/v4.b64).
__device__ __forceinline__ void ldg_evict_last_256(const void* p, uint4& a, uint4& b) {
    asm volatile("ld.global.L2::evict_last.v4.b64 {%0,%1,%2,%3}, [%4];"
                 : "=l"(*reinterpret_cast<unsigned long long*>(&a.x)),
                   "=l"(*reinterpret_cast<unsigned long long*>(&a.z)),
                   "=l"(*reinterpret_cast<unsigned long long*>(&b.x)),
                   "=l"(*reinterpret_cast<unsigned long long*>(&b.z))
                 : "l"(p));
}

constexpr int kSmM = 32;        // activation rows per launch (M tile)
constexpr int kNR = 32;         // weight rows per block (N tile)
constexpr int kKT = 128;        // K elements per tile (8 micro-blocks/row)
constexpr int kThreads = 128;   // 4 warps = 4 16x16 output sub-tiles
constexpr int kMbPerTile = kKT / kMicroBlockSize;  // 16
constexpr int kXPad = 8;        // pads keep uint4 stores aligned; wmma ldm
constexpr int kWPad = 8;        // takes the stride either way
constexpr int kSplitK = 3;      // grid.y: K-range splits. 160 blocks starved
                                // 170 SMs at 8.4% occupancy (ncu 2026-08-25);
                                // 640 fill them. Deterministic two-kernel
                                // reduction, not atomics.
// Sibling launch. Muse-Glimmer-1.5-30B, 4 streams: 3 / 4 / 6 / 8 splits 325.5 / 330.0 / 332.7 / 333.7 tok/s.
constexpr int kMultiSplitK = 6;

// smem: x tile 32*136*2=8.5 KiB, w tile 32*136*2=8.5 KiB, output staging 32*32*2=2 KiB
// (~19 KiB, 2+ blocks/SM). kAQuant: A side reads PACKED NVFP4 activations (+ linear
// micro-scales, x_ts=activation tensor scale) instead of FP16 - the FP16 variant's loss
// traced to L2 (every block re-reads the 327 KiB x tile and the GDN scan evicts it, 45.8 us
// real-step vs 23.9 isolated); packed x is ~92 KiB, small enough to survive without an
// access-policy window.
// CTA of row tile n_base and K split blockIdx.y; partials go to column col0 + n of planes [kSmM, ws_cols].
template <bool kAQuant>
__device__ __forceinline__ void smallm_v1_cta_body(
    const uint8_t* __restrict__ packed_data, const uint8_t* __restrict__ micro_scales, float tensor_scale,
    const half* __restrict__ x, const uint8_t* __restrict__ xq_packed, const uint8_t* __restrict__ xq_scales,
    float x_ts, float* __restrict__ ws_partials, int M, int N_out, int K, int n_base, int col0, int ws_cols) {
    const int split = blockIdx.y;
    const int splits = gridDim.y;
    const int tid = threadIdx.x;
    const int warp = tid / 32;

    // #2218 bounded: mb * kMicroBlockSize < kMbPerTile * 16 = kKT = 128 (mb = i % kMbPerTile, :39,41);
    // warp_m, warp_n <= 1 (kThreads = 128 -> 4 warps, kNR / 16 = 2, :38,40): warp_m/warp_n * 16 <= 16
    __shared__ half s_x[kSmM][kKT + kXPad];
    __shared__ half s_w[kNR][kKT + kWPad];
    __shared__ half s_out[kSmM][kNR];

    // Warp -> 16x16 output sub-tile.
    const int warp_m = warp / (kNR / 16);
    const int warp_n = warp % (kNR / 16);

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);

    const int n_tiles = K / kKT;
    const int per_split = (n_tiles + splits - 1) / splits;
    const int kt0 = split * per_split;
    const int kt1 = min(n_tiles, kt0 + per_split);
    // Register prefetch for the NEXT tile (v4 double buffering).
    constexpr int kXVecs = (kSmM * kKT / 8) / kThreads;   // uint4 x-loads per thread
    constexpr int kWMbs = (kNR * kMbPerTile) / kThreads;  // micro-blocks per thread
    constexpr int kXMbs = (kSmM * kMbPerTile) / kThreads;  // A4: x micro-blocks/thread
    uint4 px[kXVecs];
    uint2 pw[kWMbs];
    float pcs[kWMbs];
    uint2 pxq[kXMbs > 0 ? kXMbs : 1];
    float pxs[kXMbs > 0 ? kXMbs : 1];
    auto fetch = [&](int t) {
        const int k_base = t * kKT;
        if (kAQuant) {
#pragma unroll
            for (int v = 0; v < kXMbs; ++v) {
                const int xi = tid + (v * kThreads);
                const int m = xi / kMbPerTile;
                const int mi = (k_base / kMicroBlockSize) + (xi % kMbPerTile);
                if (m < M) {
                    pxq[v] = *reinterpret_cast<const uint2*>(xq_packed + ((int64_t)m * (K / 2)) +
                                                             ((int64_t)mi * 8));
                    pxs[v] = x_ts *
                             fp8_e4m3_to_float_fast(xq_scales[((int64_t)m * (K / kMicroBlockSize)) + mi]);
                } else {
                    pxq[v] = uint2{0, 0};
                    pxs[v] = 0.0f;
                }
            }
        } else {
#pragma unroll
        for (int v = 0; v < kXVecs; v += 2) {
            // 32 B per thread (evict_last's minimum on this arch): thread
            // tid owns vectors 2*tid and 2*tid+1 of round v/2 — adjacent, so
            // one 256-bit load covers both.
            const int i = (tid * 2) + ((v / 2) * kThreads * 2);
            const int m = i / (kKT / 8);
            const int kv = (i % (kKT / 8)) * 8;
            if (m < M) {
                ldg_evict_last_256(x + ((int64_t)m * K) + k_base + kv, px[v], px[v + 1]);
            } else {
                px[v] = uint4{0, 0, 0, 0};
                px[v + 1] = uint4{0, 0, 0, 0};
            }
        }
        }
#pragma unroll
        for (int v = 0; v < kWMbs; ++v) {
            const int wi = tid + (v * kThreads);
            const int n = n_base + (wi / kMbPerTile);
            const int mi = (k_base / kMicroBlockSize) + (wi % kMbPerTile);
            if (n < N_out) {
                // Streaming load (evict-first): weight bytes are read exactly once, letting them age
                // normally in L2 would evict the x tile every block re-reads (measured bimodal 23/59 us
                // kernel until this hint went in).
                pw[v] = __ldcs(
                    reinterpret_cast<const uint2*>(packed_data + ((int64_t)n * (K / 2)) + ((int64_t)mi * 8)));
                pcs[v] = tensor_scale *
                         fp8_e4m3_to_float_fast(micro_scales[((int64_t)n * (K / kMicroBlockSize)) + mi]);
            } else {
                pw[v] = uint2{0, 0};
                pcs[v] = 0.0f;
            }
        }
    };
    auto stage = [&]() {
        if (kAQuant) {
#pragma unroll
            for (int v = 0; v < kXMbs; ++v) {
                const int xi = tid + (v * kThreads);
                const int m = xi / kMbPerTile;
                const int mb = xi % kMbPerTile;
                const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pxq[v]);
                const half2 cs2 = __float2half2_rn(pxs[v]);
                half2* dst = reinterpret_cast<half2*>(&s_x[m][static_cast<ptrdiff_t>(mb * kMicroBlockSize)]);
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    uint32_t w_fp16x2;
                    asm("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }"
                        : "=r"(w_fp16x2)
                        : "r"(static_cast<uint32_t>(pb[b])));
                    dst[b] = __hmul2(*reinterpret_cast<const half2*>(&w_fp16x2), cs2);
                }
            }
        } else {
#pragma unroll
        for (int v = 0; v < kXVecs; v += 2) {
            const int i = (tid * 2) + ((v / 2) * kThreads * 2);
            const int m = i / (kKT / 8);
            const int kv = (i % (kKT / 8)) * 8;
            *reinterpret_cast<uint4*>(&s_x[m][kv]) = px[v];
            *reinterpret_cast<uint4*>(&s_x[m][kv + 8]) = px[v + 1];
        }
        }
#pragma unroll
        for (int v = 0; v < kWMbs; ++v) {
            const int wi = tid + (v * kThreads);
            const int row = wi / kMbPerTile;
            const int mb = wi % kMbPerTile;
            const uint8_t* pb = reinterpret_cast<const uint8_t*>(&pw[v]);
            const half2 cs2 = __float2half2_rn(pcs[v]);
            half2* dst = reinterpret_cast<half2*>(&s_w[row][static_cast<ptrdiff_t>(mb * kMicroBlockSize)]);
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                uint32_t w_fp16x2;
                asm("{ .reg .b8 t; cvt.u8.u32 t, %1; cvt.rn.f16x2.e2m1x2 %0, t; }"
                    : "=r"(w_fp16x2)
                    : "r"(static_cast<uint32_t>(pb[b])));
                dst[b] = __hmul2(*reinterpret_cast<const half2*>(&w_fp16x2), cs2);
            }
        }
    };

    // A split past the last tile (n_tiles 1, 2 or 4: K 128/256/512) stores a zero plane and loads
    // nothing: fetch(kt0) there read 32 B past x (compute-sanitizer memcheck, NvFP4SmallMTest).
    if (kt0 < kt1)
        fetch(kt0);
    for (int t = kt0; t < kt1; ++t) {
        stage();
        __syncthreads();
        if (t + 1 < kt1)
            fetch(t + 1);  // globals for t+1 fly over the MMAs below
        // y[m, n] = sum_k x[m, k] * w[n, k]: A = s_x row_major; s_w's
        // row-major [n, k] IS B[k][n] col_major with ld = the row stride.
#pragma unroll
        for (int k0 = 0; k0 < kKT; k0 += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
            wmma::load_matrix_sync(a, &s_x[static_cast<ptrdiff_t>(warp_m * 16)][k0], kKT + kXPad);
            wmma::load_matrix_sync(b, &s_w[static_cast<ptrdiff_t>(warp_n * 16)][k0], kKT + kWPad);
            wmma::mma_sync(acc, a, b, acc);
        }
        __syncthreads();
    }

    // FP32 partials, one [kSmM, N_out] plane per split: y-tile exclusive per
    // (block.x, split), so the reduction is deterministic — no atomics.
    {
        __shared__ float s_acc[kSmM][kNR];
        wmma::store_matrix_sync(
            &s_acc[static_cast<ptrdiff_t>(warp_m * 16)][static_cast<ptrdiff_t>(warp_n * 16)], acc, kNR,
            wmma::mem_row_major);
        __syncthreads();
        // Streaming stores: each partial is written once and read once by the reduce kernel;
        // letting it age normally in L2 knocks out sets the weight stream needs (split-K
        // bimodality: identical configs read 26 vs 63 us depending on where cudaMalloc landed ws).
        float* plane = ws_partials + ((size_t)split * kSmM * ws_cols);
        for (int i = tid; i < kSmM * kNR; i += kThreads) {
            const int m = i / kNR;
            const int n = i % kNR;
            const int gn = n_base + n;
            if (gn < N_out && m < M)  // one split writes the caller's M rows directly
                __stcs(&plane[((int64_t)m * ws_cols) + col0 + gn], s_acc[m][n]);
        }
    }
    (void)s_out;
}

template <bool kAQuant>
__global__ void __launch_bounds__(kThreads) gemm_nvfp4_smallm_kernel(
    const uint8_t* __restrict__ packed_data, const uint8_t* __restrict__ micro_scales, float tensor_scale,
    const half* __restrict__ x, const uint8_t* __restrict__ xq_packed, const uint8_t* __restrict__ xq_scales,
    float x_ts, float* __restrict__ ws_partials, int M, int N_out, int K) {
    smallm_v1_cta_body<kAQuant>(packed_data, micro_scales, tensor_scale, x, xq_packed, xq_scales, x_ts,
                                ws_partials, M, N_out, K, blockIdx.x * kNR, /*col0=*/0, /*ws_cols=*/N_out);
}

// Siblings on one FP16 activation (q|k|v): grid.x walks their row tiles back to back, planes are
// [kSmM, sum N]. end[i]: inclusive prefix sums of N; an unused third sibling repeats the second.
struct SmallMA16MultiArgs {
    const uint8_t* w[kSmallMV2MaxSiblings];
    const uint8_t* s[kSmallMV2MaxSiblings];
    half* y[kSmallMV2MaxSiblings];
    float ts[kSmallMV2MaxSiblings];
    int end[kSmallMV2MaxSiblings];
};

__global__ void __launch_bounds__(kThreads) gemm_nvfp4_smallm_a16_multi_kernel(
    SmallMA16MultiArgs a, const half* __restrict__ x, float* __restrict__ ws_partials, int M, int K) {
    const int col = blockIdx.x * kNR;
    const bool t1 = col >= a.end[0], t2 = col >= a.end[1];
    const int col0 = t2 ? a.end[1] : (t1 ? a.end[0] : 0);
    const int N = (t2 ? a.end[2] : (t1 ? a.end[1] : a.end[0])) - col0;
    smallm_v1_cta_body<false>(t2 ? a.w[2] : (t1 ? a.w[1] : a.w[0]), t2 ? a.s[2] : (t1 ? a.s[1] : a.s[0]),
                              t2 ? a.ts[2] : (t1 ? a.ts[1] : a.ts[0]), x, nullptr, nullptr, 1.0f, ws_partials,
                              M, N, K, col - col0, col0, /*ws_cols=*/a.end[2]);
}

// Reduce the kSplitK partial planes into the FP16 output. kAcc adds onto
// the existing y (the o_proj/down residual-add call sites use beta=1).
__global__ void smallm_splitk_reduce_multi_kernel(SmallMA16MultiArgs a, const float* __restrict__ ws_partials,
                                                  int M) {
    const int cols = a.end[2];
    const int i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i >= M * cols)
        return;
    const int m = i / cols, c = i % cols;
    float acc = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kMultiSplitK; ++sp)
        acc += __ldcs(&ws_partials[((size_t)sp * kSmM * cols) + ((int64_t)m * cols) + c]);
    const bool t1 = c >= a.end[0], t2 = c >= a.end[1];
    const int col0 = t2 ? a.end[1] : (t1 ? a.end[0] : 0);
    const int N = (t2 ? a.end[2] : (t1 ? a.end[1] : a.end[0])) - col0;
    (t2 ? a.y[2] : (t1 ? a.y[1] : a.y[0]))[((int64_t)m * N) + (c - col0)] = __float2half(acc);
}

template <bool kAcc>
__global__ void smallm_splitk_reduce_kernel(const float* __restrict__ ws_partials,
                                            half* __restrict__ y, int M, int N_out) {
    const int i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i >= M * N_out)
        return;
    const int m = i / N_out, n = i % N_out;
    float acc = kAcc ? __half2float(y[((int64_t)m * N_out) + n]) : 0.0f;
#pragma unroll
    for (int sp = 0; sp < kSplitK; ++sp)
        acc += __ldcs(&ws_partials[((size_t)sp * kSmM * N_out) + ((int64_t)m * N_out) + n]);
    y[((int64_t)m * N_out) + n] = __float2half(acc);
}

__global__ void smallm_splitk_reduce_f32_kernel(const float* __restrict__ ws_partials, float* __restrict__ y,
                                                int M, int N_out) {
    const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (i >= M * N_out)
        return;
    float acc = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kMultiSplitK; ++sp)
        acc += __ldcs(&ws_partials[(static_cast<size_t>(sp) * kSmM * N_out) + i]);
    y[i] = acc;
}

}  // namespace

size_t gemm_nvfp4_smallm_workspace_bytes(int N_out) {
    return (size_t)kSplitK * kSmM * N_out * sizeof(float);
}

size_t gemm_nvfp4_smallm_multi_workspace_bytes(int n_total) {
    return (size_t)kMultiSplitK * kSmM * n_total * sizeof(float);
}

// y[m, n] = W[n, :] @ x[m, :], W plain NVFP4, x FP16 [M, K] row-major,
// y FP16 [M, N] row-major. M <= 32; K must be a multiple of 128.
// d_workspace: gemm_nvfp4_smallm_workspace_bytes(N_out) of device scratch.
bool gemm_nvfp4_smallm(const NvFP4QuantResult& W, const half* x, half* y, int M, int N_out, int K,
                       void* d_workspace, cudaStream_t stream, bool accumulate) {
    if (M <= 0 || M > kSmM || (K % kKT) != 0)
        return false;
    if (W.packed_data == nullptr || W.micro_scales == nullptr || d_workspace == nullptr)
        return false;
    const dim3 grid((N_out + kNR - 1) / kNR, kSplitK);
    gemm_nvfp4_smallm_kernel<false><<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(W.packed_data), reinterpret_cast<const uint8_t*>(W.micro_scales),
        W.tensor_scale, x, nullptr, nullptr, 1.0f, static_cast<float*>(d_workspace), M, N_out, K);
    IMP_CUDA_CHECK_LAUNCH();
    const int total = M * N_out;
    if (accumulate)
        smallm_splitk_reduce_kernel<true><<<(total + 255) / 256, 256, 0, stream>>>(
            static_cast<const float*>(d_workspace), y, M, N_out);
    else
        smallm_splitk_reduce_kernel<false><<<(total + 255) / 256, 256, 0, stream>>>(
            static_cast<const float*>(d_workspace), y, M, N_out);
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

// q|k|v in one launch, kMultiSplitK partial planes. N % 32 == 0; d_workspace:
// gemm_nvfp4_smallm_multi_workspace_bytes(sum N).
bool gemm_nvfp4_smallm_multi(const SmallMV2Sibling* t, int count, const half* x, int M, int K,
                             void* d_workspace, cudaStream_t stream) {
    if (M <= 0 || M > kSmM || (K % kKT) != 0 || count < 2 || count > kSmallMV2MaxSiblings || !d_workspace)
        return false;
    SmallMA16MultiArgs a{};
    int cols = 0;
    for (int i = 0; i < kSmallMV2MaxSiblings; ++i) {
        const SmallMV2Sibling& s = t[std::min(i, count - 1)];
        if (s.N <= 0 || s.N % kNR != 0 || !s.y || !s.w->packed_data || !s.w->micro_scales)
            return false;
        cols += i < count ? s.N : 0;
        a.w[i] = reinterpret_cast<const uint8_t*>(s.w->packed_data);
        a.s[i] = reinterpret_cast<const uint8_t*>(s.w->micro_scales);
        a.ts[i] = s.w->tensor_scale;
        a.y[i] = s.y;
        a.end[i] = cols;
    }
    auto* ws = static_cast<float*>(d_workspace);
    gemm_nvfp4_smallm_a16_multi_kernel<<<dim3(cols / kNR, kMultiSplitK), kThreads, 0, stream>>>(a, x, ws, M,
                                                                                                K);
    IMP_CUDA_CHECK_LAUNCH();
    smallm_splitk_reduce_multi_kernel<<<((M * cols) + 255) / 256, 256, 0, stream>>>(a, ws, M);
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

bool gemm_nvfp4_smallm_f32(const NvFP4QuantResult& W, const half* x, float* y, int M, int N_out, int K,
                           void* d_workspace, cudaStream_t stream) {
    if (M <= 0 || M > kSmM || (K % kKT) != 0 || !W.packed_data || !W.micro_scales)
        return false;
    auto* ws = d_workspace ? static_cast<float*>(d_workspace) : y;
    gemm_nvfp4_smallm_kernel<false>
        <<<dim3((N_out + kNR - 1) / kNR, d_workspace ? kMultiSplitK : 1), kThreads, 0, stream>>>(
            static_cast<const uint8_t*>(W.packed_data), static_cast<const uint8_t*>(W.micro_scales),
            W.tensor_scale, x, nullptr, nullptr, 1.0f, ws, M, N_out, K);
    IMP_CUDA_CHECK_LAUNCH();
    if (!d_workspace)
        return true;
    smallm_splitk_reduce_f32_kernel<<<((M * N_out) + 255) / 256, 256, 0, stream>>>(ws, y, M, N_out);
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

// A4 entry: both sides packed NVFP4 with linear micro-scales. x_ts is the activation-side
// tensor scale (fixed 1.0 when the caller quantizes with a unit global scale). Drops the A
// side's working set from 327 KiB to ~92 KiB, which is the whole point of this kernel.
bool gemm_nvfp4_smallm_a4(const NvFP4QuantResult& W, const NvFP4QuantResult& Xq, half* y, int M,
                          int N_out, int K, void* d_workspace, cudaStream_t stream, bool accumulate) {
    if (M <= 0 || M > kSmM || (K % kKT) != 0)
        return false;
    if (W.packed_data == nullptr || W.micro_scales == nullptr || Xq.packed_data == nullptr ||
        Xq.micro_scales == nullptr || d_workspace == nullptr)
        return false;
    const dim3 grid((N_out + kNR - 1) / kNR, kSplitK);
    gemm_nvfp4_smallm_kernel<true><<<grid, kThreads, 0, stream>>>(
        reinterpret_cast<const uint8_t*>(W.packed_data), reinterpret_cast<const uint8_t*>(W.micro_scales),
        W.tensor_scale, nullptr, reinterpret_cast<const uint8_t*>(Xq.packed_data),
        reinterpret_cast<const uint8_t*>(Xq.micro_scales), Xq.tensor_scale,
        static_cast<float*>(d_workspace), M, N_out, K);
    IMP_CUDA_CHECK_LAUNCH();
    const int total = M * N_out;
    if (accumulate)
        smallm_splitk_reduce_kernel<true><<<(total + 255) / 256, 256, 0, stream>>>(
            static_cast<const float*>(d_workspace), y, M, N_out);
    else
        smallm_splitk_reduce_kernel<false><<<(total + 255) / 256, 256, 0, stream>>>(
            static_cast<const float*>(d_workspace), y, M, N_out);
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

}  // namespace imp
