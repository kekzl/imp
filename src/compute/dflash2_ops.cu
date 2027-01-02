#include "compute/dflash2_ops.h"

#include "core/logging.h"

#include <cfloat>
#include <cmath>

namespace imp {

namespace {

__device__ inline float ld(half v) { return __half2float(v); }
__device__ inline float ld(float v) { return v; }
__device__ inline void st(half* p, float v) { *p = __float2half(v); }
__device__ inline void st(float* p, float v) { *p = v; }

template <typename TX, typename TY>
__global__ void dflash2_conv_kernel(const TX* __restrict__ x, const half* __restrict__ coef,
                                    const half* __restrict__ base, TY* __restrict__ y, int rows, int d,
                                    int group, int block, int side, bool accumulate) {
    const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (i >= rows * d)
        return;
    const int t = i / d;
    const int c = i % d;
    const int groups = d / group;
    const half* cf = coef + (static_cast<size_t>(t) * 2 * kDflash2Taps * groups) +
                     (static_cast<size_t>(side) * kDflash2Taps * groups) + (c / group);
    float v = (__half2float(base[c]) + __half2float(cf[0])) * ld(x[i]);
    if (t % block >= 1)
        v += (__half2float(base[d + c]) + __half2float(cf[groups])) * ld(x[i - d]);
    if (accumulate)
        v += ld(y[i]);
    st(y + i, v);
}

__global__ void dflash2_widen_kernel(const half* __restrict__ x, float* __restrict__ y, int n) {
    const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (i < n)
        y[i] = __half2float(x[i]);
}

// (value, index) order of the top-k: larger value first, lower index on ties.
__device__ inline bool topk_before(float v, int i, float w, int j) { return v > w || (v == w && i < j); }

// Block-wide best (value, index) from every thread's own best; thread 0 gets the result.
__device__ inline void topk_block_best(float& best, int& idx, float* sb, int* si) {
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (topk_before(ob, oi, best, idx)) {
            best = ob;
            idx = oi;
        }
    }
    if ((threadIdx.x & 31) == 0) {
        sb[threadIdx.x >> 5] = best;
        si[threadIdx.x >> 5] = idx;
    }
    __syncthreads();
    if (threadIdx.x == 0)
        for (int k = 1; k < static_cast<int>(blockDim.x >> 5); ++k)
            if (topk_before(sb[k], si[k], best, idx)) {
                best = sb[k];
                idx = si[k];
            }
}

// Stage 1, one CTA per (row, segment): the kDflash2TopK largest finite logits of the segment, each pass
// the largest below the last pick. One CTA per row kept 8 of 170 SMs busy (0.82 ms for 8 x 248320).
__global__ void dflash2_topk_seg_kernel(const half* __restrict__ logits, int vocab, float* __restrict__ pv,
                                        int32_t* __restrict__ pi) {
    const int row = blockIdx.x / kDflash2TopkSegs;
    const int seg = blockIdx.x % kDflash2TopkSegs;
    const int len = (vocab + kDflash2TopkSegs - 1) / kDflash2TopkSegs;
    const int j0 = seg * len;
    const int j1 = min(vocab, j0 + len);
    const half* r = logits + (static_cast<size_t>(row) * vocab);
    __shared__ float sb[32];
    __shared__ int si[32];
    __shared__ float last_v;
    __shared__ int last_i;
    if (threadIdx.x == 0) {
        last_v = INFINITY;
        last_i = -1;
    }
    __syncthreads();
    for (int pass = 0; pass < kDflash2TopK; ++pass) {
        const float lv = last_v;
        const int li = last_i;
        float best = -INFINITY;
        int idx = 0x7fffffff;
        for (int j = j0 + threadIdx.x; j < j1; j += blockDim.x) {
            const float v = __half2float(r[j]);
            if (isfinite(v) && topk_before(lv, li, v, j) && topk_before(v, j, best, idx)) {
                best = v;
                idx = j;
            }
        }
        topk_block_best(best, idx, sb, si);
        if (threadIdx.x == 0) {
            pv[(blockIdx.x * kDflash2TopK) + pass] = best;
            pi[(blockIdx.x * kDflash2TopK) + pass] = idx;
            last_v = best;
            last_i = idx;
        }
        __syncthreads();
    }
}

// Stage 2, one CTA per row, one thread per stage-1 candidate: the same selection over the candidates.
__global__ void dflash2_topk_merge_kernel(const float* __restrict__ pv, const int32_t* __restrict__ pi,
                                          float* __restrict__ vals, int32_t* __restrict__ ids) {
    const size_t at = (static_cast<size_t>(blockIdx.x) * kDflash2TopkSegs * kDflash2TopK) + threadIdx.x;
    const float v = pv[at];
    const int j = pi[at];
    __shared__ float sb[32];
    __shared__ int si[32];
    __shared__ float last_v;
    __shared__ int last_i;
    if (threadIdx.x == 0) {
        last_v = INFINITY;
        last_i = -1;
    }
    __syncthreads();
    for (int pass = 0; pass < kDflash2TopK; ++pass) {
        // An unset stage-1 slot is (-inf, INT_MAX): it loses to every candidate and to itself.
        const bool live = v > -INFINITY && topk_before(last_v, last_i, v, j);
        float best = live ? v : -INFINITY;
        int idx = live ? j : 0x7fffffff;
        topk_block_best(best, idx, sb, si);
        if (threadIdx.x == 0) {
            vals[(blockIdx.x * kDflash2TopK) + pass] = best;
            ids[(blockIdx.x * kDflash2TopK) + pass] = idx;
            last_v = best;
            last_i = idx;
        }
        __syncthreads();
    }
}

// One CTA, kDflash2TopK warps: warp c scores candidate c of the current row, lane = rank stride.
__global__ void dflash2_walk_kernel(const float* __restrict__ vals, const int32_t* __restrict__ ids,
                                    const half* __restrict__ hs_proj, const half* __restrict__ pred,
                                    const half* __restrict__ succ, const int32_t* __restrict__ anchor,
                                    int rows, int rank, int vocab, int32_t* __restrict__ out) {
    __shared__ float score[kDflash2TopK];
    __shared__ int prev;
    const int c = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (threadIdx.x == 0)
        prev = *anchor;
    __syncthreads();
    for (int e = 1; e < rows; ++e) {
        const int cand = ids[(e * kDflash2TopK) + c];
        const half* a = pred + (static_cast<size_t>(prev) * rank);
        const half* h = hs_proj + (static_cast<size_t>(e) * rank);
        float acc = 0.f;
        // An id the top-k left unset (fewer than 16 finite logits) never wins: its value is -inf. A row
        // of non-finite logits leaves prev outside the vocabulary: the host cuts the draft there.
        if (cand >= 0 && cand < vocab && prev >= 0 && prev < vocab) {
            const half* b = succ + (static_cast<size_t>(cand) * rank);
            for (int k = lane; k < rank; k += 32)
                acc += __half2float(a[k]) * __half2float(h[k]) * __half2float(b[k]);
        }
        for (int o = 16; o > 0; o >>= 1)
            acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0)
            score[c] = vals[(e * kDflash2TopK) + c] + acc;
        __syncthreads();
        if (threadIdx.x == 0) {
            int best = 0;
            for (int k = 1; k < kDflash2TopK; ++k)
                if (score[k] > score[best])
                    best = k;
            prev = ids[(e * kDflash2TopK) + best];
            out[e] = prev;
        }
        __syncthreads();
    }
}

// CTA = (block row, predecessor candidate); warp c scores candidate c, lane = rank stride.
__global__ void dflash2_pair_kernel(const float* __restrict__ vals, const int32_t* __restrict__ ids,
                                    const half* __restrict__ hs_proj, const half* __restrict__ pred,
                                    const half* __restrict__ succ, const int32_t* __restrict__ anchor,
                                    int rank, int vocab, float* __restrict__ out) {
    const int e = blockIdx.x + 1, p = blockIdx.y;
    if (e == 1 && p > 0)
        return;
    const int prev = e == 1 ? *anchor : ids[((e - 1) * kDflash2TopK) + p];
    const int c = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int cand = ids[(e * kDflash2TopK) + c];
    const bool live = cand >= 0 && cand < vocab && prev >= 0 && prev < vocab;
    float acc = 0.f;
    if (live) {
        const half* a = pred + (static_cast<size_t>(prev) * rank);
        const half* h = hs_proj + (static_cast<size_t>(e) * rank);
        const half* b = succ + (static_cast<size_t>(cand) * rank);
        for (int k = lane; k < rank; k += 32)
            acc += __half2float(a[k]) * __half2float(h[k]) * __half2float(b[k]);
    }
    for (int o = 16; o > 0; o >>= 1)
        acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0)
        out[((((e - 1) * kDflash2TopK) + p) * kDflash2TopK) + c] = live ? vals[(e * kDflash2TopK) + c] + acc
                                                                        : -INFINITY;
}

}  // namespace

void dflash2_conv_in(const half* x, const half* coef, const half* base, half* y, int rows, int d, int group,
                     cudaStream_t stream, int block) {
    const int n = rows * d;
    dflash2_conv_kernel<half, half><<<(n + 255) / 256, 256, 0, stream>>>(x, coef, base, y, rows, d, group,
                                                                         block > 0 ? block : rows, 0, false);
    IMP_CUDA_CHECK_LAUNCH();
}

void dflash2_conv_out(const float* x, const half* coef, const half* base, float* y, int rows, int d,
                      int group, cudaStream_t stream, int block) {
    const int n = rows * d;
    dflash2_conv_kernel<float, float><<<(n + 255) / 256, 256, 0, stream>>>(x, coef, base, y, rows, d, group,
                                                                           block > 0 ? block : rows, 1, true);
    IMP_CUDA_CHECK_LAUNCH();
}

void dflash2_widen(const half* x, float* y, int n, cudaStream_t stream) {
    dflash2_widen_kernel<<<(n + 255) / 256, 256, 0, stream>>>(x, y, n);
    IMP_CUDA_CHECK_LAUNCH();
}

void dflash2_topk(const half* logits, int rows, int vocab, float* vals, int32_t* ids, float* part_vals,
                  int32_t* part_ids, cudaStream_t stream) {
    static_assert(kDflash2TopkSegs * kDflash2TopK == 1024, "stage 2 runs one thread per candidate");
    dflash2_topk_seg_kernel<<<rows * kDflash2TopkSegs, 256, 0, stream>>>(logits, vocab, part_vals, part_ids);
    IMP_CUDA_CHECK_LAUNCH();
    dflash2_topk_merge_kernel<<<rows, kDflash2TopkSegs * kDflash2TopK, 0, stream>>>(part_vals, part_ids, vals,
                                                                                    ids);
    IMP_CUDA_CHECK_LAUNCH();
}

void dflash2_selector_walk(const float* vals, const int32_t* ids, const half* hs_proj, const half* pred,
                           const half* succ, const int32_t* anchor, int rows, int rank, int vocab,
                           int32_t* out, cudaStream_t stream) {
    dflash2_walk_kernel<<<1, kDflash2TopK * 32, 0, stream>>>(vals, ids, hs_proj, pred, succ, anchor, rows,
                                                             rank, vocab, out);
    IMP_CUDA_CHECK_LAUNCH();
}

void dflash2_pair_scores(const float* vals, const int32_t* ids, const half* hs_proj, const half* pred,
                         const half* succ, const int32_t* anchor, int rows, int rank, int vocab, float* out,
                         cudaStream_t stream) {
    dflash2_pair_kernel<<<dim3(rows - 1, kDflash2TopK), kDflash2TopK * 32, 0, stream>>>(vals, ids, hs_proj,
                                                                                        pred, succ, anchor,
                                                                                        rank, vocab, out);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp
