#include "compute/mla_latent.h"

#include "core/logging.h"

#include <algorithm>

namespace imp {
namespace {

// NOLINTBEGIN(bugprone-implicit-widening-of-multiplication-result): in-block offsets below 1024

constexpr int kLora = kMlaLora;
constexpr int kRope = kMlaRope;
constexpr int kWidth = kLora + kRope;
constexpr int kHalf = kWidth / 2;
constexpr int kThreads = kMlaThreads;
constexpr int kInFlight = kMlaInFlight;
constexpr int kHeadsPerBlock = kMlaHeadsPerBlock;
constexpr int kTile = 32;                 // keys staged in shared memory at once
constexpr int kPitch = (kWidth / 2) + 1;  // odd: 32 lanes on 32 keys hit 32 banks
constexpr int kPartial = kMlaPartial;
constexpr int kStrips = kThreads / kTile;
constexpr int kGatherRows = 16;  // rows one block copies

// q [pe|nope] -> [q_nope W_UK | q_pe]: the query in the cache row's own basis.
__global__ void fold_query_k(const __half* __restrict__ q, const __half* __restrict__ kv_b,
                             float* __restrict__ out, int n_heads, int rope, int nope, int vdim) {
    const int row = blockIdx.y, h = blockIdx.x, t = threadIdx.x;
    const __half* qh = q + ((static_cast<size_t>(row) * n_heads + h) * (rope + nope));
    float* o = out + ((static_cast<size_t>(row) * n_heads + h) * kWidth);
    const auto* w = reinterpret_cast<const __half2*>(kv_b + (static_cast<size_t>(h) * (nope + vdim) * kLora));
    float2 acc = make_float2(0.0f, 0.0f);
    __shared__ float qn[256];
    if (t < nope)
        qn[t] = __half2float(qh[rope + t]);
    __syncthreads();
    for (int r = 0; r < nope; r += kInFlight) {
        __half2 x[kInFlight];
#pragma unroll
        for (int i = 0; i < kInFlight; ++i)
            x[i] = w[(static_cast<size_t>(r + i) * (kLora / 2)) + t];
#pragma unroll
        for (int i = 0; i < kInFlight; ++i) {
            const float2 y = __half22float2(x[i]);
            acc.x = fmaf(qn[r + i], y.x, acc.x);
            acc.y = fmaf(qn[r + i], y.y, acc.y);
        }
    }
    o[2 * t] = acc.x;
    o[(2 * t) + 1] = acc.y;
    if (t < rope)
        o[kLora + t] = __half2float(qh[t]);
}

// Strips 0-3 write their partial scores, strips 4-7 add to the same slots. Ends on a barrier.
__device__ __forceinline__ void put_strip_scores(float (&score)[kHeadsPerBlock][kStrips / 2][kTile],
                                                 const float (&s4)[kHeadsPerBlock], int strip, int key) {
    if (strip < kStrips / 2)
        for (int h = 0; h < kHeadsPerBlock; ++h)
            score[h][strip][key] = s4[h];
    __syncthreads();
    if (strip >= kStrips / 2)
        for (int h = 0; h < kHeadsPerBlock; ++h)
            score[h][strip - (kStrips / 2)][key] += s4[h];
    __syncthreads();
}

// One split of the context for four heads: online softmax over tiles of kTile keys.
__global__ void __launch_bounds__(kThreads) attend_split_k(
    const float* __restrict__ q, const __half2* __restrict__ kc, const __half2* __restrict__ vc,
    const int* __restrict__ tables, const int* __restrict__ ctx_lens, float* __restrict__ part, int n_heads,
    int max_blocks, int block_size, int splits, float scale) {
    __shared__ __half2 keys[kTile][kPitch];
    // Two strips share a slot: 48768 B of shared memory, the sm_120 PTX fallback allows 49152.
    __shared__ float score[kHeadsPerBlock][kStrips / 2][kTile];
    __shared__ float prob[kHeadsPerBlock][kTile];
    __shared__ float qs[kHeadsPerBlock][kWidth];
    const int row = blockIdx.z, h0 = blockIdx.y * kHeadsPerBlock, sp = blockIdx.x, t = threadIdx.x;
    const int ctx = ctx_lens[row];
    const int per = ((ctx + splits - 1) / splits + kTile - 1) / kTile * kTile;
    const int lo = min(sp * per, ctx), hi = min(lo + per, ctx);
    const float* qr = q + ((static_cast<size_t>(row) * n_heads + h0) * kWidth);
    for (int i = t; i < kHeadsPerBlock * kWidth; i += kThreads)
        qs[i / kWidth][i % kWidth] = qr[i];
    const int* bt = tables + (static_cast<size_t>(row) * max_blocks);

    // Score lane: key t % kTile, one of 8 strips of 72 values. Value lane: latent pair t.
    const int key = t % kTile, strip = t / kTile;
    float mx[kHeadsPerBlock], den[kHeadsPerBlock];
    float2 acc[kHeadsPerBlock];
#pragma unroll
    for (int h = 0; h < kHeadsPerBlock; ++h) {
        mx[h] = -1e30f;
        den[h] = 0.0f;
        acc[h] = make_float2(0.0f, 0.0f);
    }
    // Thread t holds pairs strip * 36 .. + 35 of key `pos`: 9 loads of 16 bytes.
    uint4 r[9];
    auto load = [&](int base) {
        const int pos = base + key;
        if (pos >= hi)
            return;
        const size_t slot = (static_cast<size_t>(bt[pos / block_size]) * block_size) + (pos % block_size);
        const auto* src = reinterpret_cast<const uint4*>((strip < 4 ? kc : vc) + (slot * (kHalf / 2)) +
                                                         ((strip & 3) * 36));
#pragma unroll
        for (int i = 0; i < 9; ++i)
            r[i] = src[i];
    };
    load(lo);
    for (int base = lo; base < hi; base += kTile) {
        const int n = min(kTile, hi - base);
        if (key < n) {
            auto* dst = reinterpret_cast<uint32_t*>(&keys[key][strip * 36]);
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                dst[4 * i] = r[i].x;
                dst[(4 * i) + 1] = r[i].y;
                dst[(4 * i) + 2] = r[i].z;
                dst[(4 * i) + 3] = r[i].w;
            }
        }
        load(base + kTile);  // the next tile travels while this one computes
        __syncthreads();
        float s4[kHeadsPerBlock] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (key < n) {
#pragma unroll
            for (int i = 0; i < 36; ++i) {
                const float2 k = __half22float2(keys[key][(strip * 36) + i]);
#pragma unroll
                for (int h = 0; h < kHeadsPerBlock; ++h) {
                    s4[h] = fmaf(k.x, qs[h][(strip * 72) + (2 * i)], s4[h]);
                    s4[h] = fmaf(k.y, qs[h][(strip * 72) + (2 * i) + 1], s4[h]);
                }
            }
        }
        put_strip_scores(score, s4, strip, key);
        // 128 threads sum the strips of one (head, key).
        if (t < kHeadsPerBlock * kTile) {
            const int h = t / kTile;
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < kStrips / 2; ++i)
                s += score[h][i][key];
            prob[h][key] = key < n ? s * scale : -1e30f;
        }
        __syncthreads();
#pragma unroll
        for (int h = 0; h < kHeadsPerBlock; ++h) {
            float m = mx[h];
#pragma unroll
            for (int i = 0; i < kTile; ++i)
                m = fmaxf(m, prob[h][i]);
            const float re = expf(mx[h] - m);
            den[h] *= re;
            acc[h].x *= re;
            acc[h].y *= re;
            mx[h] = m;
        }
        __syncthreads();
        if (t < kHeadsPerBlock * kTile)
            prob[t / kTile][key] = expf(prob[t / kTile][key] - mx[t / kTile]);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kTile; ++i) {
            if (i < n) {
                const float2 v = __half22float2(keys[i][t]);
#pragma unroll
                for (int h = 0; h < kHeadsPerBlock; ++h) {
                    const float p = prob[h][i];
                    den[h] += p;
                    acc[h].x = fmaf(p, v.x, acc[h].x);
                    acc[h].y = fmaf(p, v.y, acc[h].y);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < kHeadsPerBlock; ++h) {
        float* o = part + ((((static_cast<size_t>(row) * n_heads) + h0 + h) * splits + sp) * kPartial);
        o[2 * t] = acc[h].x;
        o[(2 * t) + 1] = acc[h].y;
        if (t == 0) {
            o[kLora] = mx[h];
            o[kLora + 1] = den[h];
        }
    }
}

// Merge the splits, then out = W_UV (weighted latent).
__global__ void merge_out_k(const float* __restrict__ part, const __half* __restrict__ kv_b,
                            __half* __restrict__ out, int n_heads, int nope, int vdim, int splits) {
    __shared__ float lat[kLora];
    __shared__ float red[kThreads];
    const int row = blockIdx.y, h = blockIdx.x, t = threadIdx.x;
    const float* p = part + (((static_cast<size_t>(row) * n_heads) + h) * splits * kPartial);
    float m = -1e30f;
    for (int s = 0; s < splits; ++s)
        m = fmaxf(m, p[(static_cast<size_t>(s) * kPartial) + kLora]);
    float d = 0.0f;
    float2 a = make_float2(0.0f, 0.0f);
    for (int s = 0; s < splits; ++s) {
        const float* ps = p + (static_cast<size_t>(s) * kPartial);
        if (ps[kLora + 1] <= 0.0f)
            continue;  // a split past the row's context
        const float w = expf(ps[kLora] - m);
        d = fmaf(w, ps[kLora + 1], d);
        a.x = fmaf(w, ps[2 * t], a.x);
        a.y = fmaf(w, ps[(2 * t) + 1], a.y);
    }
    const float inv = d > 0.0f ? 1.0f / d : 0.0f;
    lat[2 * t] = a.x * inv;
    lat[(2 * t) + 1] = a.y * inv;
    __syncthreads();
    // Two threads per output value at v = 128, each half of the latent.
    const int parts = kThreads / vdim, o = t % vdim, seg = t / vdim;
    const int len = kLora / 2 / parts;
    const auto* w = reinterpret_cast<const __half2*>(
                        kv_b + (((static_cast<size_t>(h) * (nope + vdim)) + nope + o) * kLora)) +
                    (seg * len);
    float s = 0.0f;
    if (seg < parts) {
        for (int i = 0; i < len; i += kInFlight) {
            uint4 r[kInFlight / 4];
#pragma unroll
            for (int j = 0; j < kInFlight / 4; ++j)
                r[j] = reinterpret_cast<const uint4*>(w + i)[j];
            const float* l = lat + (2 * ((seg * len) + i));
#pragma unroll
            for (int j = 0; j < kInFlight; ++j) {
                const uint32_t word = (&r[j / 4].x)[j % 4];
                const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&word));
                s = fmaf(x.x, l[2 * j], s);
                s = fmaf(x.y, l[(2 * j) + 1], s);
            }
        }
    }
    red[t] = s;
    __syncthreads();
    if (t < vdim) {
        for (int i = 1; i < parts; ++i)
            s += red[t + (i * vdim)];
        out[((static_cast<size_t>(row) * n_heads + h) * vdim) + t] = __float2half(s);
    }
}

__global__ void write_k(const __half* __restrict__ latent, const __half* __restrict__ rope_key,
                        int rope_stride, const int* __restrict__ positions, __half* __restrict__ kc,
                        __half* __restrict__ vc, const int* __restrict__ tables, int max_blocks,
                        int block_size, int per_row) {
    const int row = blockIdx.x;
    const int pos = positions[row];
    const int* bt = tables + (per_row ? static_cast<size_t>(row) * max_blocks : 0);
    const int block = bt[pos / block_size];
    if (block < 0)
        return;
    const size_t slot = (static_cast<size_t>(block) * block_size) + (pos % block_size);
    for (int i = threadIdx.x; i < kWidth; i += blockDim.x) {
        const __half x = i < kLora ? latent[(static_cast<size_t>(row) * kLora) + i]
                                   : rope_key[(static_cast<size_t>(row) * rope_stride) + i - kLora];
        (i < kHalf ? kc : vc)[(slot * kHalf) + (i % kHalf)] = x;
    }
}

__global__ void gather_k(const __half* __restrict__ kc, const __half* __restrict__ vc,
                         const int* __restrict__ table, int block_size, int first, int n,
                         __half* __restrict__ latent, __half* __restrict__ rope_key) {
    // 144 threads x 4 halfs = one row over both planes.
    const int t = threadIdx.x;
    for (int i = 0; i < kGatherRows; ++i) {
        const int row = (blockIdx.x * kGatherRows) + i;
        if (row >= n)
            return;
        const int pos = first + row;
        const size_t slot = (static_cast<size_t>(table[pos / block_size]) * block_size) + (pos % block_size);
        const int at = t * 4;  // of kWidth
        const auto* src = reinterpret_cast<const uint2*>((at < kHalf ? kc : vc) + (slot * kHalf) +
                                                         (at % kHalf));
        __half* dst = at < kLora ? latent + (static_cast<size_t>(row) * kLora) + at
                                 : rope_key + (static_cast<size_t>(row) * kRope) + at - kLora;
        *reinterpret_cast<uint2*>(dst) = *src;
    }
}

// NOLINTEND(bugprone-implicit-widening-of-multiplication-result)

}  // namespace

void mla_latent_write(const half* latent, const half* rope_key, int rope_stride, const int* positions, int n,
                      bool tables_per_row, const MlaLatentShape& s, const MlaLatentCacheView& c,
                      cudaStream_t stream) {
    if (n <= 0 || !mla_latent_supported(s))
        return;
    write_k<<<n, 192, 0, stream>>>(reinterpret_cast<const __half*>(latent),
                                   reinterpret_cast<const __half*>(rope_key), rope_stride, positions,
                                   reinterpret_cast<__half*>(c.k), reinterpret_cast<__half*>(c.v),
                                   c.block_tables, c.max_blocks, c.block_size, tables_per_row ? 1 : 0);
    IMP_CUDA_CHECK_LAUNCH();
}

void mla_latent_gather(const MlaLatentCacheView& c, int first, int n, half* latent, half* rope_key,
                       const MlaLatentShape& s, cudaStream_t stream) {
    if (n <= 0 || !mla_latent_supported(s))
        return;
    gather_k<<<(n + kGatherRows - 1) / kGatherRows, kWidth / 4, 0, stream>>>(
        reinterpret_cast<const __half*>(c.k), reinterpret_cast<const __half*>(c.v), c.block_tables,
        c.block_size, first, n, reinterpret_cast<__half*>(latent), reinterpret_cast<__half*>(rope_key));
    IMP_CUDA_CHECK_LAUNCH();
}

void mla_latent_decode(const MlaLatentDecodeArgs& a, const MlaLatentShape& s) {
    if (a.rows <= 0 || !mla_latent_supported(s))
        return;
    const int splits = mla_latent_splits(a.rows, a.max_context);
    auto* q = static_cast<float*>(a.scratch);
    float* part = q + (static_cast<size_t>(a.rows) * s.n_heads * kWidth);
    const auto* kv_b = reinterpret_cast<const __half*>(a.kv_b);
    const dim3 heads(s.n_heads, a.rows);
    fold_query_k<<<heads, kThreads, 0, a.stream>>>(reinterpret_cast<const __half*>(a.q), kv_b, q, s.n_heads,
                                                   s.rope_dim, s.nope_dim, s.v_dim);
    IMP_CUDA_CHECK_LAUNCH();
    attend_split_k<<<dim3(splits, s.n_heads / kHeadsPerBlock, a.rows), kThreads, 0, a.stream>>>(
        q, reinterpret_cast<const __half2*>(a.cache.k), reinterpret_cast<const __half2*>(a.cache.v),
        a.cache.block_tables, a.context_lens, part, s.n_heads, a.cache.max_blocks, a.cache.block_size, splits,
        a.scale);
    IMP_CUDA_CHECK_LAUNCH();
    merge_out_k<<<heads, kThreads, 0, a.stream>>>(part, kv_b, reinterpret_cast<__half*>(a.out), s.n_heads,
                                                  s.nope_dim, s.v_dim, splits);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp
