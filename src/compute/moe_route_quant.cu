// MoE decode rows: routing permute + imbalance counters + gate/up SFA offsets + gate/up NVFP4 SfAtom quantize
// in one launch (moe_route_quant.h). Every CTA rebuilds the permutation of <= 1024 assignments in smem and
// quantizes its micro-blocks; CTA 0 publishes the routing arrays. Layout = moe_permute's stable rule.

#include "compute/moe_route_quant.h"
#include "compute/nvfp4_sfatom_quant.h"
#include "core/logging.h"
#include "core/pdl_device.cuh"
#include "core/pdl_launch.cuh"
#include "quant/nvfp4_sfatom_act.cuh"

#include <cstddef>
#include <cstdint>

namespace imp {
namespace {

constexpr int kThreads = 256;
constexpr int kLanes = 32;
constexpr int kWarps = kThreads / kLanes;
constexpr int kMaxAssign = 1024;
constexpr int kMaxExperts = 512;
constexpr int kSfVec = 16;
// SfAtom: 128 rows x 64 K-elems per 512 B atom (nvfp4_sfatom_quant.cu kAtomRows / kAtomKElems / kAtomSize).
constexpr int kAtomRows = 128;
constexpr int kAtomKElems = 64;
constexpr int kAtomSize = 512;

// Clip flag of this TU's quantize (#1544), read by nvfp4_report_scale_clipping.
__device__ unsigned int g_route_quant_clipped = 0;

struct RouteSmem {
    int32_t idx[kMaxAssign];           // flat idx -> expert
    int32_t row_tok[kMaxAssign];       // expert-sorted row -> token
    int32_t row_exp[kMaxAssign];       // expert-sorted row -> expert
    int32_t cur[kWarps][kMaxExperts];  // per-warp counts, then each warp's first slot per expert
    int32_t off[kMaxExperts + 1];      // row offsets
    int32_t tiles[kMaxExperts + 1];    // SfAtom 128-row tile offsets (SFA offset = tiles * k_tiles * 512)
    int32_t wsum[kWarps][2];
    int max_m;
    int total_m;
};

// Warp w owns the contiguous flat range [beg, end): warps in index order, 32-multiple sub-ranges.
__device__ __forceinline__ void warp_range(int total, int warp, int& beg, int& end) {
    const int sub = ((total + (kWarps * kLanes) - 1) / (kWarps * kLanes)) * kLanes;
    beg = min(warp * sub, total);
    end = min(beg + sub, total);
}

__device__ void route_count(const int32_t* ids, int total, RouteSmem& s) {
    const int tid = static_cast<int>(threadIdx.x);
    int32_t* cur = &s.cur[0][0];
    for (int i = tid; i < kWarps * kMaxExperts; i += kThreads)
        cur[i] = 0;
    for (int i = tid; i < total; i += kThreads)
        s.idx[i] = ids[i];
    if (tid == 0) {
        s.max_m = 0;
        s.total_m = 0;
    }
    __syncthreads();
    int beg = 0, end = 0;
    const int warp = tid / kLanes;
    warp_range(total, warp, beg, end);
    for (int i = beg + (tid % kLanes); i < end; i += kLanes)
        atomicAdd(&s.cur[warp][s.idx[i]], 1);
    __syncthreads();
}

// Exclusive scans of rows and SfAtom row tiles per expert; per-warp cursors; imbalance max / total.
__device__ void route_scan(int ne, RouteSmem& s) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % kLanes, warp = tid / kLanes;
    const int per = (ne + kThreads - 1) / kThreads;
    const int e0 = min(tid * per, ne), e1 = min(e0 + per, ne);
    int m_loc = 0, t_loc = 0;
    for (int e = e0; e < e1; ++e) {
        int m = 0;
        for (int w = 0; w < kWarps; ++w)
            m += s.cur[w][e];
        m_loc += m;
        t_loc += (m + kAtomRows - 1) / kAtomRows;
    }
    int m_inc = m_loc, t_inc = t_loc;
#pragma unroll
    for (int o = 1; o < kLanes; o <<= 1) {
        const int vm = __shfl_up_sync(0xffffffffu, m_inc, o);
        const int vt = __shfl_up_sync(0xffffffffu, t_inc, o);
        if (lane >= o) {
            m_inc += vm;
            t_inc += vt;
        }
    }
    if (lane == kLanes - 1) {
        s.wsum[warp][0] = m_inc;
        s.wsum[warp][1] = t_inc;
    }
    __syncthreads();
    int m_run = m_inc - m_loc, t_run = t_inc - t_loc;
    for (int w = 0; w < warp; ++w) {
        m_run += s.wsum[w][0];
        t_run += s.wsum[w][1];
    }
    for (int e = e0; e < e1; ++e) {
        int r = m_run;
        for (int w = 0; w < kWarps; ++w) {
            const int c = s.cur[w][e];
            s.cur[w][e] = r;
            r += c;
        }
        const int m = r - m_run;
        s.off[e] = m_run;
        s.tiles[e] = t_run;
        atomicMax(&s.max_m, m);
        atomicAdd(&s.total_m, m);
        m_run = r;
        t_run += (m + kAtomRows - 1) / kAtomRows;
    }
    if (tid == kThreads - 1) {
        s.off[ne] = m_run;
        s.tiles[ne] = t_run;
    }
    __syncthreads();
}

// CTA 0: expert offsets, M_per, SFA offsets + bases (compute_sfa_offsets_kernel), imbalance counters.
__device__ void route_publish(const MoeRoutePermuteArgs& a, int n_k_tiles, const RouteSmem& s) {
    const int ne = a.n_experts;
    const int64_t atom_row_bytes = static_cast<int64_t>(n_k_tiles) * kAtomSize;
    for (int e = static_cast<int>(threadIdx.x); e <= ne; e += kThreads) {
        const int64_t so = s.tiles[e] * atom_row_bytes;
        a.expert_offsets[e] = s.off[e];
        a.q.sfa_offsets[e] = so;
        if (e < ne) {
            a.q.M_per[e] = s.off[e + 1] - s.off[e];
            a.q.sfa_bases[e] = a.q.sf_base + so;
        }
    }
    if (threadIdx.x == 0 && a.imb_slot != nullptr) {
        atomicMax(&a.imb_slot[0], static_cast<unsigned int>(s.max_m));
        atomicAdd(&a.imb_slot[1], static_cast<unsigned int>(s.max_m));
        atomicAdd(&a.imb_slot[2], static_cast<unsigned int>(s.total_m));
        atomicAdd(&a.imb_slot[3], 1u);
    }
}

// Slot = warp cursor + rank among equal lower lanes (moe_permute_scatter_kernel's walk).
__device__ void route_walk(const MoeRoutePermuteArgs& a, int total, bool cta0, RouteSmem& s) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid % kLanes, warp = tid / kLanes;
    int beg = 0, end = 0;
    warp_range(total, warp, beg, end);
    int32_t* cursor = s.cur[warp];
    const unsigned lower = (1u << lane) - 1u;
    for (int b = beg; b < end; b += kLanes) {
        const int i = b + lane;
        const bool valid = i < end;
        const int e = valid ? s.idx[i] : -1;
        const unsigned peers = __match_any_sync(0xffffffffu, e);
        const int rank = __popc(peers & lower);
        if (valid) {
            const int dest = cursor[e] + rank;
            s.row_tok[dest] = i / a.top_k;
            s.row_exp[dest] = e;
            if (cta0) {
                a.sorted_token_ids[dest] = i / a.top_k;
                a.sorted_flat_idx[dest] = i;
                if (a.token_to_expanded)
                    a.token_to_expanded[i] = dest;
            }
        }
        __syncwarp();
        if (valid && rank == 0)
            cursor[e] += __popc(peers);
        __syncwarp();
    }
    __syncthreads();
}

// One micro-block per thread, quantize_fp16_nvfp4_sfatom_moe_kernel's bytes (same load, block quantizer).
__device__ void route_quantize(const MoeRouteQuantOut& q, int total, int n_k_tiles, const RouteSmem& s) {
    const int k_groups = q.K / kSfVec;
    const int mb = (static_cast<int>(blockIdx.x) * kThreads) + static_cast<int>(threadIdx.x);
    if (mb >= total * k_groups)
        return;
    const int row = mb / k_groups;
    const int kg = mb % k_groups;
    const int e = s.row_exp[row];
    float vals[kSfVec];
    const half* src = q.x + (static_cast<int64_t>(s.row_tok[row]) * q.K) +
                      (static_cast<int64_t>(kg) * kSfVec);
    const float amax = nvfp4_load_block16_fp16(src, vals);
    uint8_t ue = 0;
    uint8_t qb[kSfVec / 2];
    if (nvfp4_quant_block16(vals, amax, q.act_scale, &ue, qb))
        g_route_quant_clipped = 1u;
    uint8_t* sfa = q.sf_base + (static_cast<int64_t>(s.tiles[e]) * n_k_tiles * kAtomSize);
    sfa[sfatom_offset(row - s.off[e], kg, n_k_tiles)] = ue;
    uint8_t* dst = q.packed + (static_cast<int64_t>(row) * (q.K / 2)) +
                   (static_cast<int64_t>(kg) * (kSfVec / 2));
#pragma unroll
    for (int i = 0; i < kSfVec / 2; ++i)
        dst[i] = qb[i];
}

__global__ void __launch_bounds__(kThreads) moe_route_permute_quant_kernel(MoeRoutePermuteArgs a) {
    __shared__ RouteSmem s;
    pdl_wait();  // expert_indices is the topk grid's output
    const int total = a.n_tokens * a.top_k;
    const bool cta0 = blockIdx.x == 0;
    const int n_k_tiles = (a.q.K + kAtomKElems - 1) / kAtomKElems;
    route_count(a.expert_indices, total, s);
    route_scan(a.n_experts, s);
    if (cta0)
        route_publish(a, n_k_tiles, s);
    route_walk(a, total, cta0, s);
    route_quantize(a.q, total, n_k_tiles, s);
}

}  // namespace

bool moe_route_permute_quant_supported(int n_tokens, int top_k, int n_experts, int K) {
    return n_tokens > 0 && top_k > 0 && n_tokens <= kMaxAssign && n_tokens * top_k <= kMaxAssign &&
           n_experts > 0 && n_experts <= kMaxExperts && K > 0 && K % kSfVec == 0;
}

bool moe_route_permute_quant(const MoeRoutePermuteArgs& a, cudaStream_t stream) {
    const MoeRouteQuantOut& q = a.q;
    if (!moe_route_permute_quant_supported(a.n_tokens, a.top_k, a.n_experts, q.K) || !a.expert_indices ||
        !a.sorted_token_ids || !a.sorted_flat_idx || !a.expert_offsets || !q.x || !q.packed || !q.sf_base ||
        !q.sfa_bases || !q.M_per || !q.sfa_offsets || (reinterpret_cast<uintptr_t>(q.x) & 3) != 0)
        return false;
    const int micro_blocks = a.n_tokens * a.top_k * (q.K / kSfVec);
    const int blocks = (micro_blocks + kThreads - 1) / kThreads;
    pdl::enable_kernel(moe_route_permute_quant_kernel);
    pdl::launch(moe_route_permute_quant_kernel, dim3(blocks), dim3(kThreads), 0, stream, a);
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

bool moe_route_quant_scale_clipped() {
    unsigned int v = 0;
    if (cudaMemcpyFromSymbol(&v, g_route_quant_clipped, sizeof(v)) != cudaSuccess)
        return false;
    return v != 0;
}

}  // namespace imp
