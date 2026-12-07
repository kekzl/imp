// MoE decode-row tail in one launch. See moe_post_fused.h; the per-element arithmetic copies
// moe_scatter_fused_residual_kernel, elementwise_add_fp16_kernel and hc_write_kernel.

#include "compute/moe_post_fused.h"

#include <cuda_fp16.h>

#include <cstdint>

#include "core/logging.h"
#include "core/pdl_device.cuh"
#include "core/pdl_launch.cuh"

namespace imp {

namespace {

constexpr int kThreads = 32;  // one warp, 8 columns per thread: d = 2048 at 32 rows = 256 CTAs
constexpr int kVec = 8;
constexpr int kMaxTopK = 8;
constexpr int kMaxHc = 8;

struct H8 {
    uint4 u;
    __device__ __forceinline__ half* h() { return reinterpret_cast<half*>(&u); }
    __device__ __forceinline__ const half* h() const { return reinterpret_cast<const half*>(&u); }
    __device__ __forceinline__ half2* h2() { return reinterpret_cast<half2*>(&u); }
    __device__ __forceinline__ const half2* h2() const { return reinterpret_cast<const half2*>(&u); }
};

__device__ __forceinline__ H8 load8(const half* p) {
    H8 v{};
    v.u = __ldcg(reinterpret_cast<const uint4*>(p));
    return v;
}

// grid (ceil(d / 8 / kThreads), n): thread = 8 adjacent columns of one row.
template <bool kHc>
__global__ __launch_bounds__(kThreads) void moe_post_fused_kernel(const MoePostFusedArgs a) {
    const int t = static_cast<int>(blockIdx.y);
    const int j = ((static_cast<int>(blockIdx.x) * kThreads) + static_cast<int>(threadIdx.x)) * kVec;
    pdl_wait();  // every input is written by an earlier grid (down GEMM, shared expert, hc_read)
    pdl_trigger();
    if (j >= a.d)
        return;
    const int base = t * a.top_k;
    int rows[kMaxTopK] = {};
    float w[kMaxTopK] = {};
#pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
        if (k < a.top_k) {
            rows[k] = a.token_to_expanded != nullptr ? a.token_to_expanded[base + k] : base + k;
            w[k] = a.expert_weights[base + k];
        }
    }
    H8 x[kMaxTopK];
#pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
        x[k].u = make_uint4(0, 0, 0, 0);
        if (k < a.top_k)
            x[k] = load8(a.expert_output + (static_cast<int64_t>(rows[k]) * a.d) + j);
    }
    // moe_scatter_fused_residual_kernel: FP32 sum in k order, one rounding to half.
    float sum[kVec];
#pragma unroll
    for (int i = 0; i < kVec; ++i)
        sum[i] = 0.0f;
#pragma unroll
    for (int k = 0; k < kMaxTopK; ++k) {
        if (k < a.top_k) {
#pragma unroll
            for (int i = 0; i < kVec; ++i)
                sum[i] += w[k] * __half2float(x[k].h()[i]);
        }
    }
    const int64_t off = (static_cast<int64_t>(t) * a.d) + j;
    const H8 sh = load8(a.shared + off);
    const H8 r = load8(a.residual + off);
    // hc_write inputs loaded before the first store: the stores could alias them for the compiler, which
    // then left 5 dependent round trips (mixed, 4 streams) behind the out store (2.85 us per call at n = 1).
    H8 m{};
    H8 xs[kHc ? kMaxHc : 1];
    float g[kHc ? kMaxHc : 1] = {};
    if constexpr (kHc) {
        m = load8(a.hc_mixed + off);
#pragma unroll
        for (int s = 0; s < kMaxHc; ++s) {
            if (s < a.hc) {
                xs[s] = load8(a.hc_hidden + ((((static_cast<int64_t>(t) * a.hc) + s) * a.d) + j));
                g[s] = __half2float(a.hc_inj[(static_cast<int64_t>(t) * a.hc) + s]);
            }
        }
    }
    H8 h{};
#pragma unroll
    for (int i = 0; i < kVec / 2; ++i) {
        const half2 s2 = __floats2half2_rn(sum[i + i], sum[i + i + 1]);
        h.h2()[i] = __hadd2(__hadd2(s2, sh.h2()[i]), r.h2()[i]);  // elementwise_add x2: shared, then r
    }
    *reinterpret_cast<uint4*>(a.out + off) = h.u;
    if constexpr (kHc) {
        // hc_write_kernel per element: out = half(h - mixed), hidden = half(hidden + float(out) * g).
        float o[kVec];
#pragma unroll
        for (int i = 0; i < kVec; ++i)
            o[i] = __half2float(__float2half(__half2float(h.h()[i]) - __half2float(m.h()[i])));
#pragma unroll
        for (int s = 0; s < kMaxHc; ++s) {
            if (s < a.hc) {
#pragma unroll
                for (int i = 0; i < kVec; ++i)
                    xs[s].h()[i] = __float2half(__half2float(xs[s].h()[i]) + (o[i] * g[s]));
                *reinterpret_cast<uint4*>(a.hc_hidden +
                                          ((((static_cast<int64_t>(t) * a.hc) + s) * a.d) + j)) = xs[s].u;
            }
        }
    }
}

bool a16(const void* p) { return (reinterpret_cast<uintptr_t>(p) % 16) == 0; }

}  // namespace

bool moe_post_fused_supported(const MoePostFusedArgs& a) {
    const bool hc_any = a.hc_hidden != nullptr || a.hc_mixed != nullptr || a.hc_inj != nullptr;
    const bool hc_ok = !hc_any || (a.hc_hidden != nullptr && a.hc_mixed != nullptr && a.hc_inj != nullptr &&
                                   a.hc >= 1 && a.hc <= kMaxHc && a16(a.hc_hidden) && a16(a.hc_mixed));
    return hc_ok && a.n >= 1 && a.top_k >= 1 && a.top_k <= kMaxTopK && a.d > 0 && a.d % kVec == 0 &&
           a.expert_weights != nullptr && a16(a.expert_output) && a16(a.shared) && a16(a.residual) &&
           a16(a.out) && a.expert_output != nullptr && a.shared != nullptr && a.residual != nullptr &&
           a.out != nullptr;
}

void moe_post_fused(const MoePostFusedArgs& a, cudaStream_t stream) {
    IMP_CHECK(moe_post_fused_supported(a),
              "moe_post_fused: unsupported arguments (n %d, d %d, top_k %d, hc %d or a misaligned row)", a.n,
              a.d, a.top_k, a.hc);
    const dim3 grid(((a.d / kVec) + kThreads - 1) / kThreads, a.n);
    static const bool registered = [] {
        pdl::enable_kernel(moe_post_fused_kernel<true>);
        pdl::enable_kernel(moe_post_fused_kernel<false>);
        return true;
    }();
    (void)registered;
    auto* kernel = a.hc_hidden != nullptr ? moe_post_fused_kernel<true> : moe_post_fused_kernel<false>;
    pdl::launch(kernel, grid, dim3(kThreads), size_t(0), stream, a);
}

}  // namespace imp
