// Looped Qwen3.8 hook kernels (compute/looped_kernels.h). Rank-down: split-K partials over the grid
// summed in a fixed order (deterministic). Rank-up: t rows staged in shared memory, the transposed
// B [r, d] read coalesced once per 8 rows, the combine fused into the epilogue.

#include "compute/looped_kernels.h"

#include "core/logging.h"

#include <cstdint>

namespace imp {

namespace {

constexpr int kThreads = 256;
constexpr int kRanksPerBlock = 4;  // rank-down: ranks per block
constexpr int kRowsPerBlock = 8;   // rank-up: rows sharing one pass over B
constexpr int kMaxRank = 128;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Block-wide sum of two values (kThreads threads), returned to every thread.
__device__ __forceinline__ float2 block_sum2(float a, float b) {
    __shared__ float2 part[kThreads / 32];
    a = warp_sum(a);
    b = warp_sum(b);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0)
        part[w] = make_float2(a, b);
    __syncthreads();
    float2 s = make_float2(0.0f, 0.0f);
#pragma unroll
    for (int i = 0; i < kThreads / 32; ++i) {
        s.x += part[i].x;
        s.y += part[i].y;
    }
    __syncthreads();
    return s;
}

// Entry inputs, one block per row: cat = [norm_s(s) | norm_a(a)], row_scale = rms(a) / rms(norm_s(s)).
__global__ void looped_entry_prep_k(const half* __restrict__ a, const half* __restrict__ s,
                                    const float* __restrict__ ws, const float* __restrict__ wa, int d,
                                    float* __restrict__ cat, float* __restrict__ row_scale) {
    const size_t row = blockIdx.x;
    const half* ar = a + (row * d);
    const half* sr = s + (row * d);
    float ss = 0.0f, sa = 0.0f;
    for (int c = threadIdx.x; c < d; c += kThreads) {
        const float sv = __half2float(sr[c]), av = __half2float(ar[c]);
        ss += sv * sv;
        sa += av * av;
    }
    const float2 t = block_sum2(ss, sa);
    const float inv_s = rsqrtf((t.x / d) + 1e-5f), inv_a = rsqrtf((t.y / d) + 1e-5f);
    float* cr = cat + (row * 2 * d);
    float sn = 0.0f;
    for (int c = threadIdx.x; c < d; c += kThreads) {
        const float ns = __half2float(sr[c]) * inv_s * ws[c];
        cr[c] = ns;
        cr[d + c] = __half2float(ar[c]) * inv_a * wa[c];
        sn += ns * ns;
    }
    const float2 u = block_sum2(sn, 0.0f);
    if (threadIdx.x == 0)
        row_scale[row] = sqrtf((t.y / d) + 1e-6f) / sqrtf((u.x / d) + 1e-6f);
}

// Mixer input, one block per row: u = norm(m) (eps 1e-5) into cat [n, d].
__global__ void looped_norm_k(const half* __restrict__ m, const float* __restrict__ w, int d,
                              float* __restrict__ out) {
    const size_t row = blockIdx.x;
    const half* mr = m + (row * d);
    float ss = 0.0f;
    for (int c = threadIdx.x; c < d; c += kThreads) {
        const float v = __half2float(mr[c]);
        ss += v * v;
    }
    const float inv = rsqrtf((block_sum2(ss, 0.0f).x / d) + 1e-5f);
    for (int c = threadIdx.x; c < d; c += kThreads)
        out[(row * d) + c] = __half2float(mr[c]) * inv * w[c];
}

// partial[s][row][j] = sum over K slice s of X[row, k] * A[j, k]; block = (rank group, slice),
// 4 warps over the rows, lanes over k.
__global__ void looped_rank_down_k(const float* __restrict__ X, const float* __restrict__ A, int n, int K,
                                   int r, float* __restrict__ partial) {
    const int j0 = blockIdx.x * kRanksPerBlock;
    const int k0 = blockIdx.y * kLoopedKSlice;
    const int k1 = min(K, k0 + kLoopedKSlice);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    for (int row = w; row < n; row += kThreads / 32) {
        float acc[kRanksPerBlock] = {};
        const float* xr = X + (static_cast<size_t>(row) * K);
        for (int k = k0 + l; k < k1; k += 32) {
            const float x = xr[k];
#pragma unroll
            for (int j = 0; j < kRanksPerBlock; ++j)
                acc[j] += x * A[(static_cast<size_t>(j0 + j) * K) + k];
        }
#pragma unroll
        for (int j = 0; j < kRanksPerBlock; ++j) {
            const float v = warp_sum(acc[j]);
            if (l == 0)
                partial[((static_cast<size_t>(blockIdx.y) * n + row) * r) + j0 + j] = v;
        }
    }
}

// t[row][j] = sum_s partial[s][row][j], slices in order.
__global__ void looped_rank_reduce_k(const float* __restrict__ partial, int splits, int n, int r,
                                     float* __restrict__ t) {
    const int i = (blockIdx.x * kThreads) + threadIdx.x;
    if (i >= n * r)
        return;
    float v = 0.0f;
    for (int s = 0; s < splits; ++s)
        v += partial[(static_cast<size_t>(s) * n * r) + i];
    t[i] = v;
}

enum class Combine : uint8_t { ENTRY, MIXER };

// delta[row][c] = sum_j t[row][j] * Bt[j][c]; ENTRY: out = a + gs*(ns*rs - a) + gm*delta,
// MIXER: x += dk*x + g*delta. Block = 64 columns x 4 rank slices (j = slice mod 4) x 8 rows, slices
// summed in order 0..3: 80 blocks at d 5120 (256 columns per block: 20 blocks, 27.9 us per call).
constexpr int kUpCols = 64;
constexpr int kUpSlices = kThreads / kUpCols;

template <Combine C>
__global__ void looped_rank_up_k(const float* __restrict__ t, const float* __restrict__ Bt, int n, int d,
                                 int r, const float* __restrict__ g1, const float* __restrict__ g2,
                                 const half* __restrict__ anchor, const float* __restrict__ cat,
                                 const float* __restrict__ row_scale, half* __restrict__ out) {
    __shared__ float ts[kRowsPerBlock][kMaxRank];
    __shared__ float red[kUpSlices][kRowsPerBlock][kUpCols];
    const int row0 = blockIdx.y * kRowsPerBlock;
    const int rows = min(kRowsPerBlock, n - row0);
    for (int i = threadIdx.x; i < rows * r; i += kThreads)
        ts[i / r][i % r] = t[(static_cast<size_t>(row0 + (i / r)) * r) + (i % r)];
    __syncthreads();
    const int lc = threadIdx.x % kUpCols, sl = threadIdx.x / kUpCols;
    const int c = (blockIdx.x * kUpCols) + lc;
    float acc[kRowsPerBlock] = {};
    if (c < d) {
#pragma unroll 8
        for (int j = sl; j < r; j += kUpSlices) {
            const float b = Bt[(static_cast<size_t>(j) * d) + c];
#pragma unroll
            for (int q = 0; q < kRowsPerBlock; ++q)
                acc[q] += ts[q][j] * b;
        }
    }
#pragma unroll
    for (int q = 0; q < kRowsPerBlock; ++q)
        red[sl][q][lc] = acc[q];
    __syncthreads();
    if (c >= d)
        return;
    const float ga = g1[c], gb = g2[c];
    for (int q = sl; q < rows; q += kUpSlices) {
        float delta = 0.0f;
#pragma unroll
        for (int s = 0; s < kUpSlices; ++s)
            delta += red[s][q][lc];
        const size_t o = (static_cast<size_t>(row0 + q) * d) + c;
        if constexpr (C == Combine::ENTRY) {
            const float av = __half2float(anchor[o]);
            const float s_hat = cat[(static_cast<size_t>(row0 + q) * 2 * d) + c] * row_scale[row0 + q];
            out[o] = __float2half(av + (ga * (s_hat - av)) + (gb * delta));
        } else {
            const float xv = __half2float(out[o]);
            out[o] = __float2half(xv + (gb * xv) + (ga * delta));
        }
    }
}

// LoopCD-Hidden, one block per row: h = m + omega*(m - ref), m <- h * rms(m) / rms(h).
__global__ void looped_cd_k(half* __restrict__ m, const half* __restrict__ ref, float omega, int d) {
    const size_t row = blockIdx.x;
    half* mr = m + (row * d);
    const half* rr = ref + (row * d);
    float sm = 0.0f, sh = 0.0f;
    for (int c = threadIdx.x; c < d; c += kThreads) {
        const float mv = __half2float(mr[c]);
        const float hv = mv + (omega * (mv - __half2float(rr[c])));
        sm += mv * mv;
        sh += hv * hv;
    }
    const float2 t = block_sum2(sm, sh);
    const float scale = sqrtf((t.x / d) + 1e-6f) / sqrtf((t.y / d) + 1e-6f);
    for (int c = threadIdx.x; c < d; c += kThreads) {
        const float mv = __half2float(mr[c]);
        mr[c] = __float2half((mv + (omega * (mv - __half2float(rr[c])))) * scale);
    }
}

void rank_down(const float* X, const float* A, int n, int K, int r, const LoopedScratch& s, cudaStream_t st) {
    const int splits = looped_k_splits(K);
    looped_rank_down_k<<<dim3(r / kRanksPerBlock, splits), kThreads, 0, st>>>(X, A, n, K, r, s.partial);
    IMP_CUDA_CHECK_LAUNCH();
    looped_rank_reduce_k<<<((n * r) + kThreads - 1) / kThreads, kThreads, 0, st>>>(s.partial, splits, n, r,
                                                                                   s.t);
    IMP_CUDA_CHECK_LAUNCH();
}

void check_rank(int r) {
    if (r <= 0 || r > kMaxRank || r % kRanksPerBlock != 0)
        throw_runtime_error("looped: rank %d unsupported (multiple of %d, at most %d)", r, kRanksPerBlock,
                            kMaxRank);
}

}  // namespace

LoopedScratch looped_scratch_carve(float* base, int n_max, int d, int r) {
    LoopedScratch s;
    const size_t nn = static_cast<size_t>(n_max);
    s.cat = base;
    s.partial = s.cat + (nn * 2 * d);
    s.t = s.partial + (static_cast<size_t>(looped_k_splits(2 * d)) * nn * r);
    s.row_scale = s.t + (nn * r);
    return s;
}

void looped_entry(const LoopedEntryArgs& a, const LoopedScratch& s, cudaStream_t stream) {
    check_rank(a.r);
    if (a.n <= 0)
        return;
    looped_entry_prep_k<<<a.n, kThreads, 0, stream>>>(a.anchor, a.s_prev, a.norm_s, a.norm_a, a.d, s.cat,
                                                      s.row_scale);
    IMP_CUDA_CHECK_LAUNCH();
    rank_down(s.cat, a.A, a.n, 2 * a.d, a.r, s, stream);
    const dim3 grid((a.d + kUpCols - 1) / kUpCols, (a.n + kRowsPerBlock - 1) / kRowsPerBlock);
    looped_rank_up_k<Combine::ENTRY><<<grid, kThreads, 0, stream>>>(s.t, a.B, a.n, a.d, a.r, a.gs, a.gm,
                                                                    a.anchor, s.cat, s.row_scale, a.out);
    IMP_CUDA_CHECK_LAUNCH();
}

void looped_mixer(const LoopedMixerArgs& a, const LoopedScratch& s, cudaStream_t stream) {
    check_rank(a.r);
    if (a.n <= 0)
        return;
    looped_norm_k<<<a.n, kThreads, 0, stream>>>(a.m_prev, a.norm, a.d, s.cat);
    IMP_CUDA_CHECK_LAUNCH();
    rank_down(s.cat, a.A, a.n, a.d, a.r, s, stream);
    const dim3 grid((a.d + kUpCols - 1) / kUpCols, (a.n + kRowsPerBlock - 1) / kRowsPerBlock);
    looped_rank_up_k<Combine::MIXER>
        <<<grid, kThreads, 0, stream>>>(s.t, a.B, a.n, a.d, a.r, a.g, a.dk, nullptr, nullptr, nullptr, a.x);
    IMP_CUDA_CHECK_LAUNCH();
}

void looped_cd(half* m, const half* ref, float omega, int n, int d, cudaStream_t stream) {
    if (n <= 0 || omega == 0.0f)
        return;
    looped_cd_k<<<n, kThreads, 0, stream>>>(m, ref, omega, d);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp
