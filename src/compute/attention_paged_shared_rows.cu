// Paged split-K decode for rows of ONE sequence (a verify chunk): a CTA stages each K/V tile once in smem
// and every row's Q heads read it there. One warp = 16 queries (row x Q head of one KV head), m16n8k16 for
// S = Q K^T and O += P V. Partials go to the shared reduce. head_dim 128; F16 or NVFP4 (E4M3 scales) KV.
#include "compute/attention_paged.h"
#include "compute/attention_paged_common.cuh"
#include "compute/attention_paged_mma.cuh"
#include "core/logging.h"
#include "core/pdl_device.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cfloat>
#include <cstdint>
#include <stdexcept>

namespace imp {

namespace {

constexpr int kHD = 128;
constexpr int kSub = 16;          // tokens per softmax step = one k16 PV step
constexpr int kMaxThreads = 512;  // 16 warps
constexpr int kRowH = kHD + 8;    // smem row stride in halves (272 B: 8 ldmatrix rows on 32 banks)
constexpr int kStages = 2;
// P is stored in fp16 times 2^15: keeps weights down to 2^-29 normal (a 90k context has p ~ 1e-5).
constexpr float kPScale = 32768.0f;
constexpr int kLaneFloats = 4 + 64;  // m, l, o of one lane in the warp-pair merge

constexpr int stage_halves(int tb) { return 2 * tb * kSub * kRowH; }  // K rows, then V rows
// Behind the stages: a ring of 4 tiles of block rows, then the packed NVFP4 units of one tile (16 B + 4 B).
constexpr int ids_offset(int tb) { return static_cast<int>(sizeof(half)) * kStages * stage_halves(tb); }
constexpr int raw_offset(int tb) { return ids_offset(tb) + 64; }
constexpr int shared_rows_smem(int tb, bool raw) {
    return raw_offset(tb) + (raw ? 2 * tb * kSub * 4 * 20 : 0);
}

struct SharedRowsArgs {
    const half* q;
    const uint8_t *k, *v, *ks, *vs;  // F16 halves or packed FP4 + E4M3 group scales
    float* partial;
    const int *bt, *lens;
    const int* tree;  // PagedDecodeTensorArgs::tree, TREE instances only
    int batch, n_heads, n_kv, n_q, block_size, splits, window;
    int pair;  // 1, or 2 warps per 16 queries on alternating 16-token steps
    float scale, softcap;
};

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src, int bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(bytes));
}
__device__ __forceinline__ void ldsm_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t (&r)[4], uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// Physical start row (block id x block_size + offset) of one 16-token step; -1 = hole or past the context.
__device__ __forceinline__ int step_row(const SharedRowsArgs& a, int step, int ctx) {
    const int tok = step * kSub;
    const bool in = tok < ctx;
    const int phys = a.bt[(in ? tok : 0) / a.block_size];
    return (in && phys >= 0) ? (phys * a.block_size) + (tok % a.block_size) : -1;  // KV slots < 2^31
}

// F16: cp.async straight into the stage, holes and rows past the context zero-filled.
template <int TB>
struct LoadF16 {
    static constexpr bool kRaw = false;
    __device__ static __forceinline__ void issue(const SharedRowsArgs& a, const int* row, int tile, int ctx,
                                                 int kvh, uint32_t stage, uint32_t /*raw*/) {
        constexpr int kChunks = kHD / 8;
        constexpr int kHalfTile = TB * kSub * kChunks;
        for (int i = static_cast<int>(threadIdx.x); i < 2 * kHalfTile; i += static_cast<int>(blockDim.x)) {
            const int r = i / kChunks;  // K rows, then V rows
            const int c = i % kChunks;
            const int t = r % (TB * kSub);
            const int base = row[t / kSub];
            const bool ok = base >= 0 && (tile * TB * kSub) + t < ctx;
            const int64_t slot = (static_cast<int64_t>((ok ? base : 0) + (t % kSub)) * a.n_kv) + kvh;
            cp_async16(stage + (2 * ((r * kRowH) + (c * 8))),
                       (i < kHalfTile ? a.k : a.v) + (slot * kHD * 2) + (static_cast<ptrdiff_t>(c) * 16),
                       ok ? 16 : 0);
        }
        cp_async_commit();
    }
    __device__ static __forceinline__ void finish(uint32_t /*stage*/, uint32_t /*raw*/) {
        cp_async_wait_group<0>();
    }
};

// NVFP4: 32 dims per unit, 16 B + the 4 B word holding its two scale bytes, cp.async into the raw area; the
// same thread converts its units into the stage after the compute of the previous tile.
template <int TB>
struct LoadNvfp4 {
    static constexpr bool kRaw = true;
    static constexpr int kHalfTile = TB * kSub * 4;
    __device__ static __forceinline__ void issue(const SharedRowsArgs& a, const int* row, int tile, int ctx,
                                                 int kvh, uint32_t /*stage*/, uint32_t raw) {
        for (int i = static_cast<int>(threadIdx.x); i < 2 * kHalfTile; i += static_cast<int>(blockDim.x)) {
            const int r = i / 4, c = i % 4;
            const int t = r % (TB * kSub);
            const int base = row[t / kSub];
            const bool ok = base >= 0 && (tile * TB * kSub) + t < ctx;
            const int64_t slot = (static_cast<int64_t>((ok ? base : 0) + (t % kSub)) * a.n_kv) + kvh;
            const bool is_k = i < kHalfTile;
            cp_async16(raw + (16 * i),
                       (is_k ? a.k : a.v) + (slot * (kHD / 2)) + (static_cast<ptrdiff_t>(c) * 16),
                       ok ? 16 : 0);
            cp_async4(raw + (32 * kHalfTile) + (4 * i),
                      (is_k ? a.ks : a.vs) + (slot * (kHD / 16)) + (static_cast<ptrdiff_t>(c / 2) * 4),
                      ok ? 4 : 0);  // scale 0 = zero row
        }
        cp_async_commit();
    }
    __device__ static __forceinline__ void finish(uint32_t stage, uint32_t raw) {
        cp_async_wait_group<0>();
        for (int i = static_cast<int>(threadIdx.x); i < 2 * kHalfTile; i += static_cast<int>(blockDim.x)) {
            uint32_t w[4], sc;
            asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(w[0]), "=r"(w[1]), "=r"(w[2]), "=r"(w[3])
                         : "r"(raw + (16 * i)));
            asm volatile("ld.shared.b32 %0, [%1];" : "=r"(sc) : "r"(raw + (32 * kHalfTile) + (4 * i)));
            sc >>= (i & 1) * 16;
            const uint32_t s0 = e4m3x2_to_h2(__byte_perm(sc, 0, 0x00));
            const uint32_t s1 = e4m3x2_to_h2(__byte_perm(sc, 0, 0x11));
            const uint32_t dst = stage + (2 * (((i / 4) * kRowH) + ((i % 4) * 32)));
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t h[4];
                e2m1x8_to_h2(w[j], h);
                const uint32_t s = j < 2 ? s0 : s1;
                asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(dst + (16 * j)),
                             "r"(hmul2_u32(h[0], s)), "r"(hmul2_u32(h[1], s)), "r"(hmul2_u32(h[2], s)),
                             "r"(hmul2_u32(h[3], s)));
            }
        }
    }
};

// One lane's share of a warp's 16 queries: query g (index 0) and g + 8 (index 1), g = lane / 4.
struct LaneState {
    uint32_t q[8][4];  // A fragments of S = Q K^T, one per k16 step
    float o[16][4];    // O, 16 n8 tiles of dims
    float m[2], l[2];
    int len[2];
    int start[2];      // TREE: first slot of the window, which counts attended tokens
    uint32_t mask[2];  // TREE: attended chunk rows, bit 0 = slot base
    int base;
};

// Slots a tree row attends: every one below the tree and its own ancestors.
__device__ __forceinline__ int tree_attended(const SharedRowsArgs& a, int r) {
    return min(a.lens[r], a.tree[0] + __popc(static_cast<uint32_t>(a.tree[1 + r])));
}

// Context walked by the CTA: [lo, hi) over the rows. A row of length 1 beside longer ones is padding
// (spec_verify_capture.cpp), its output is not read, so it does not pull lo to 0.
template <bool TREE>
__device__ __forceinline__ void chunk_range(const SharedRowsArgs& a, int lane, int& lo, int& hi) {
    hi = 0;
    lo = INT32_MAX;
    for (int r = lane; r < a.batch; r += WARP_SIZE) {
        const int len = a.lens[r];
        hi = max(hi, len);
        if (len > 1)
            lo = min(lo, a.window > 0 ? max((TREE ? tree_attended(a, r) : len) - a.window, 0) : 0);
    }
#pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        hi = max(hi, __shfl_xor_sync(0xffffffffu, hi, off));
        lo = min(lo, __shfl_xor_sync(0xffffffffu, lo, off));
    }
    if (lo == INT32_MAX)
        lo = 0;
}

template <bool TREE>
__device__ __forceinline__ void load_queries(LaneState& st, const SharedRowsArgs& a, int q0, int kvh, int t) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int qi = q0 + (8 * i);
        const int r = qi / a.n_q;
        const bool live = r < a.batch;
        st.len[i] = live ? a.lens[r] : 0;
        if constexpr (TREE) {
            st.base = a.tree[0];
            st.mask[i] = live ? static_cast<uint32_t>(a.tree[1 + r]) : 0u;
            st.start[i] = (live && a.window > 0) ? max(tree_attended(a, r) - a.window, 0) : 0;
        }
        st.m[i] = -FLT_MAX;
        st.l[i] = 0.0f;
        const half* src = a.q + ((((static_cast<int64_t>(live ? r : 0) * a.n_heads) +
                                   (static_cast<int64_t>(kvh) * a.n_q) + (qi % a.n_q)) *
                                  kHD) +
                                 (static_cast<ptrdiff_t>(2) * t));
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t lo = __ldg(
                reinterpret_cast<const uint32_t*>(src + (static_cast<ptrdiff_t>(16) * ks)));
            const uint32_t hi = __ldg(
                reinterpret_cast<const uint32_t*>(src + (static_cast<ptrdiff_t>(16) * ks) + 8));
            st.q[ks][i] = live ? lo : 0u;
            st.q[ks][2 + i] = live ? hi : 0u;
        }
    }
#pragma unroll
    for (int nt = 0; nt < 16; ++nt)
        st.o[nt][0] = st.o[nt][1] = st.o[nt][2] = st.o[nt][3] = 0.0f;
}

// 16 staged tokens starting at context position tok0: scores, online softmax, O += P V.
template <bool TREE>
__device__ __forceinline__ void step16(LaneState& st, uint32_t sk, uint32_t sv, int tok0, bool hole,
                                       int window, float scale, float softcap, int lane) {
    const int t = lane & 3, lr = lane & 7, lm = lane >> 3;
    float s[2][4] = {};
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int ks = 0; ks < 8; ks += 2) {
            uint32_t b[4];
            ldsm_x4(b, sk + (2 * ((((nt * 8) + lr) * kRowH) + (ks * 16) + (lm * 8))));
            mma_16816(s[nt], st.q[ks][0], st.q[ks][1], st.q[ks][2], st.q[ks][3], b[0], b[1]);
            mma_16816(s[nt], st.q[ks + 1][0], st.q[ks + 1][1], st.q[ks + 1][2], st.q[ks + 1][3], b[2], b[3]);
        }
    float mx[2] = {st.m[0], st.m[1]};
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = i >> 1;
            const int tok = tok0 + (nt * 8) + (2 * t) + (i & 1);
            bool on = !hole && tok < st.len[r];
            if constexpr (TREE) {
                const int rel = tok - st.base;
                on = on && tok >= st.start[r] && (rel < 0 || (rel < 32 && ((st.mask[r] >> rel) & 1u) != 0));
            } else {
                on = on && (window <= 0 || tok >= st.len[r] - window);
            }
            s[nt][i] = on ? apply_softcap(s[nt][i] * scale, softcap) : -FLT_MAX;
            mx[r] = fmaxf(mx[r], s[nt][i]);
        }
    float alpha[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 1));
        mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffffu, mx[r], 2));
        alpha[r] = expf(st.m[r] - mx[r]);
        st.m[r] = mx[r];
        st.l[r] *= alpha[r];
    }
    uint32_t p[4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float* const sr = s[nt] + (static_cast<ptrdiff_t>(r) * 2);
            const float p0 = sr[0] > -FLT_MAX ? expf(sr[0] - mx[r]) : 0.0f;
            const float p1 = sr[1] > -FLT_MAX ? expf(sr[1] - mx[r]) : 0.0f;
            st.l[r] += p0 + p1;
            p[(2 * nt) + r] = pack_h2(p0 * kPScale, p1 * kPScale);
        }
    if (!__all_sync(0xffffffffu, alpha[0] == 1.0f && alpha[1] == 1.0f)) {
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            st.o[nt][0] *= alpha[0];
            st.o[nt][1] *= alpha[0];
            st.o[nt][2] *= alpha[1];
            st.o[nt][3] *= alpha[1];
        }
    }
#pragma unroll
    for (int nt = 0; nt < 16; nt += 2) {
        uint32_t b[4];  // {dims 0-7: tokens 0-7, 8-15; dims 8-15: tokens 0-7, 8-15}
        ldsm_x4_t(b, sv + (2 * (((((lm & 1) * 8) + lr) * kRowH) + (nt * 8) + ((lm >> 1) * 8))));
        mma_16816(st.o[nt], p[0], p[1], p[2], p[3], b[0], b[1]);
        mma_16816(st.o[nt + 1], p[0], p[1], p[2], p[3], b[2], b[3]);
    }
}

// pair == 2: the second warp of a pair hands (m, l, o) over in smem, the first merges.
__device__ __forceinline__ void merge_pair(LaneState& st, float* smem, int slot, bool giver, int lane) {
    float* f = smem + (static_cast<ptrdiff_t>(slot) * kLaneFloats * WARP_SIZE) + lane;
    if (giver) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            f[static_cast<ptrdiff_t>(r) * WARP_SIZE] = st.m[r];
            f[static_cast<ptrdiff_t>(2 + r) * WARP_SIZE] = st.l[r];
        }
#pragma unroll
        for (int i = 0; i < 64; ++i)
            f[static_cast<ptrdiff_t>(4 + i) * WARP_SIZE] = st.o[i >> 2][i & 3];
    }
    __syncthreads();
    if (giver)
        return;
    float mine[2], theirs[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float m2 = f[static_cast<ptrdiff_t>(r) * WARP_SIZE];
        const float gm = fmaxf(st.m[r], m2);
        mine[r] = expf(st.m[r] - gm);
        theirs[r] = expf(m2 - gm);
        st.m[r] = gm;
        st.l[r] = (mine[r] * st.l[r]) + (theirs[r] * f[static_cast<ptrdiff_t>(2 + r) * WARP_SIZE]);
    }
#pragma unroll
    for (int i = 0; i < 64; ++i) {
        const int r = (i & 3) >> 1;
        st.o[i >> 2][i & 3] = (mine[r] * st.o[i >> 2][i & 3]) +
                              (theirs[r] * f[static_cast<ptrdiff_t>(4 + i) * WARP_SIZE]);
    }
}

__device__ __forceinline__ void store_partials(const LaneState& st, const SharedRowsArgs& a, int q0, int kvh,
                                               int split, int t) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float l = st.l[i];
        l += __shfl_xor_sync(0xffffffffu, l, 1);
        l += __shfl_xor_sync(0xffffffffu, l, 2);
        const int qi = q0 + (8 * i);
        const int r = qi / a.n_q;
        if (r >= a.batch)
            continue;
        const int64_t head = (static_cast<int64_t>(r) * a.n_heads) + (static_cast<int64_t>(kvh) * a.n_q) +
                             (qi % a.n_q);
        float* out = a.partial + (((head * a.splits) + split) * (2 + kHD));
        if (t == 0) {
            out[0] = st.m[i];
            out[1] = l;
        }
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const ptrdiff_t d = 2 + (static_cast<ptrdiff_t>(nt) * 8) + (static_cast<ptrdiff_t>(t) * 2);
            out[d] = st.o[nt][static_cast<ptrdiff_t>(i) * 2] * (1.0f / kPScale);
            out[d + 1] = st.o[nt][(2 * i) + 1] * (1.0f / kPScale);
        }
    }
}

// Grid (splits, KV heads, row groups). TB = 16-token steps per staged tile.
template <template <int> class Loader, int TB, bool TREE>
__global__ void __launch_bounds__(kMaxThreads, 1) paged_attention_shared_rows_kernel(SharedRowsArgs a) {
    extern __shared__ __align__(128) uint8_t smem[];
    const uint32_t s0 = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    constexpr uint32_t kStageB = stage_halves(TB) * sizeof(half);
    const int warp = static_cast<int>(threadIdx.x) / WARP_SIZE;
    const int lane = static_cast<int>(threadIdx.x) % WARP_SIZE;
    const int q_warps = static_cast<int>(blockDim.x) / WARP_SIZE / a.pair;
    const int slot = warp % q_warps, phase = warp / q_warps;
    const int split = static_cast<int>(blockIdx.x), kvh = static_cast<int>(blockIdx.y);
    const int q0 = (((static_cast<int>(blockIdx.z) * q_warps) + slot) * 16) + (lane >> 2);

    LaneState st;
    load_queries<TREE>(st, a, q0, kvh, lane & 3);
    int lo, hi;
    chunk_range<TREE>(a, lane, lo, hi);
    constexpr int kTileTok = TB * kSub;
    const int first = lo / kTileTok;
    const int n_tiles = ((hi + kTileTok - 1) / kTileTok) - first;
    const int per = (n_tiles + a.splits - 1) / a.splits;
    const int begin = first + (split * per);
    const int end = min(begin + per, first + n_tiles);

    if (begin < end) {
        // Block rows of tile j at ids[(j - begin) % 4], read two tiles ahead so no load waits for its table.
        int* const ids = reinterpret_cast<int*>(smem + ids_offset(TB));
        const uint32_t raw = s0 + raw_offset(TB);
        const int tid = static_cast<int>(threadIdx.x);
        if (tid < 2 * TB)
            ids[tid] = step_row(a, (begin * TB) + tid, hi);
        __syncthreads();
        Loader<TB>::issue(a, ids, begin, hi, kvh, s0, raw);
        Loader<TB>::finish(s0, raw);
        for (int j = begin; j < end; ++j) {
            const int n = j - begin;
            const uint32_t stage = s0 + ((n % kStages) * kStageB);
            const uint32_t next_stage = s0 + (((n + 1) % kStages) * kStageB);
            const bool more = j + 1 < end;
            __syncthreads();  // stage j written, every warp left the stage tile j + 1 goes to
            int ahead = 0;
            if (more) {
                if (tid < TB)
                    ahead = step_row(a, ((j + 2) * TB) + tid, hi);
                Loader<TB>::issue(a, ids + (static_cast<ptrdiff_t>((n + 1) % 4) * TB), j + 1, hi, kvh,
                                  next_stage, raw);
            }
            for (int b = phase; b < TB; b += a.pair) {
                const uint32_t sk = stage + (static_cast<size_t>(b) * kSub * kRowH * sizeof(half));
                step16<TREE>(st, sk, sk + (kStageB / 2), ((j * TB) + b) * kSub, ids[((n % 4) * TB) + b] < 0,
                             a.window, a.scale, a.softcap, lane);
            }
            if (more) {
                Loader<TB>::finish(next_stage, raw);
                if (tid < TB)
                    ids[(((n + 2) % 4) * TB) + tid] = ahead;
            }
        }
    }
    pdl_trigger();  // KV walk done; the reduce may be scheduled during the merge and the partial stores
    if (a.pair == 2) {
        __syncthreads();
        merge_pair(st, reinterpret_cast<float*>(smem), slot, phase == 1, lane);
        if (phase == 1)
            return;
    }
    store_partials(st, a, q0, kvh, split, lane & 3);
}

template <template <int> class Loader, int TB, bool TREE>
bool launch_shared_rows(const SharedRowsArgs& a, dim3 grid, int threads, cudaStream_t stream) {
    constexpr int kSmem = shared_rows_smem(TB, Loader<TB>::kRaw);
    static const bool smem_ok = cudaFuncSetAttribute(paged_attention_shared_rows_kernel<Loader, TB, TREE>,
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                     kSmem) == cudaSuccess;
    if (!smem_ok)
        return false;
    paged_attention_shared_rows_kernel<Loader, TB, TREE><<<grid, threads, kSmem, stream>>>(a);
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

template <bool TREE>
bool launch_shared_rows(const SharedRowsArgs& a, const SharedRowsPlan& p, bool nvfp4, cudaStream_t stream) {
    const dim3 grid(p.splits, a.n_kv, p.groups);
    if (p.tile_steps == 2)
        return nvfp4 ? launch_shared_rows<LoadNvfp4, 2, TREE>(a, grid, p.threads, stream)
                     : launch_shared_rows<LoadF16, 2, TREE>(a, grid, p.threads, stream);
    return nvfp4 ? launch_shared_rows<LoadNvfp4, 4, TREE>(a, grid, p.threads, stream)
                 : launch_shared_rows<LoadF16, 4, TREE>(a, grid, p.threads, stream);
}

}  // namespace

SharedRowsPlan paged_shared_rows_plan(int rows, int n_heads, int n_kv_heads, int max_context_len, int window,
                                      int num_sms, int split_cap) {
    SharedRowsPlan p;
    const int n_q = n_heads / n_kv_heads;
    const int q_warps = ((rows * n_q) + 15) / 16;
    p.groups = (q_warps + 15) / 16;
    const int per_group = (q_warps + p.groups - 1) / p.groups;
    p.pair = per_group <= 8 ? 2 : 1;
    p.threads = per_group * p.pair * WARP_SIZE;
    p.tile_steps = per_group <= 4 ? 2 : 4;
    const int tile_tok = p.tile_steps * kSub;
    const int span = window > 0 ? std::min(max_context_len, window + rows) : max_context_len;
    const int tiles = std::max(((span + tile_tok - 1) / tile_tok) + (window > 0 ? 1 : 0), 1);
    // One wave: 512 threads hold an SM's registers, <= 256 threads at 2-step tiles (35 KB) run twice.
    const int per_sm = p.tile_steps == 2 ? 2 : 1;
    const int budget = std::clamp((per_sm * num_sms) / (n_kv_heads * p.groups), 1, 256);
    const int s = std::max(std::min({budget, tiles, split_cap}), 1);
    const int per = (tiles + s - 1) / s;
    p.splits = (tiles + per - 1) / per;
    return p;
}

bool paged_attention_decode_shared_rows(const PagedDecodeTensorArgs& a, bool nvfp4) {
    const int rows = static_cast<int>(a.Q->shape[0]), n_heads = static_cast<int>(a.Q->shape[2]);
    const int hd = static_cast<int>(a.Q->shape[3]), n_kv = static_cast<int>(a.K_cache->shape[2]);
    const bool served = a.tree != nullptr
                            ? paged_attention_tree_served(hd, n_heads, n_kv, a.block_size)
                            : paged_attention_shared_rows_served(rows, hd, n_heads, n_kv, a.block_size);
    if (!served || a.n_sinks > 0 || a.splitk.ptr == nullptr || (a.v_head_dim > 0 && a.v_head_dim != hd))
        return false;
    const size_t one_split = paged_splitk_bytes(rows, n_heads, hd, 1);
    if (a.splitk.size < one_split)
        return false;
    static const int num_sms = kpar_n_sms();
    const SharedRowsPlan p = paged_shared_rows_plan(rows, n_heads, n_kv, a.max_context_len, a.sliding_window,
                                                    num_sms, static_cast<int>(a.splitk.size / one_split));
    auto* partial = static_cast<float*>(a.splitk.ptr);
    const SharedRowsArgs k{.q = static_cast<const half*>(a.Q->data),
                           .k = static_cast<const uint8_t*>(a.K_cache->data),
                           .v = static_cast<const uint8_t*>(a.V_cache->data),
                           .ks = static_cast<const uint8_t*>(a.K_scales),
                           .vs = static_cast<const uint8_t*>(a.V_scales),
                           .partial = partial,
                           .bt = a.block_tables,
                           .lens = a.context_lens,
                           .tree = a.tree,
                           .batch = rows,
                           .n_heads = n_heads,
                           .n_kv = n_kv,
                           .n_q = n_heads / n_kv,
                           .block_size = a.block_size,
                           .splits = p.splits,
                           .window = a.sliding_window,
                           .pair = p.pair,
                           .scale = a.scale,
                           .softcap = a.softcap};
    if (!(a.tree != nullptr ? launch_shared_rows<true>(k, p, nvfp4, a.stream)
                            : launch_shared_rows<false>(k, p, nvfp4, a.stream)))
        return false;
    paged_attention_launch_reduce(partial, static_cast<half*>(a.O->data), rows, n_heads, hd, p.splits,
                                  a.stream, static_cast<const half*>(a.attn_sinks), a.q8_epi);
    return true;
}

bool paged_attention_decode_verify_rows(const PagedDecodeTensorArgs& a, bool nvfp4) {
    if (a.tree == nullptr)
        return a.shared_rows && paged_attention_decode_shared_rows(a, nvfp4);
    if (!paged_attention_decode_shared_rows(a, nvfp4))
        throw std::runtime_error("paged attention: draft-tree rows not served for this shape");
    return true;
}

}  // namespace imp
