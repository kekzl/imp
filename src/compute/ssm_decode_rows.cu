// Mamba2 decode of several sequences straight from the projection rows (ssm_decode_rows.h).
// Nemotron-3-Nano, 2 streams: the column copies cut the graph's PDL chain, 160 us idle per step.
#include "compute/ssm_decode_rows.h"

#include "core/logging.h"
#include "core/pdl_device.cuh"
#include "core/pdl_launch.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace imp {
namespace {

constexpr int kConvThreads = 256;

// Grid (channels / 256, n_seq). Same expressions and roundings as ssm_conv1d_decode_silu_k4_kernel.
__global__ void ssm_conv_rows_kernel(const half* __restrict__ x_in, int64_t pitch,
                                     const half* __restrict__ weight, const half* __restrict__ bias,
                                     float* __restrict__ pool, const int* __restrict__ seq_slots,
                                     int64_t slot_stride, half* __restrict__ out, int channels) {
    const int ch = static_cast<int>((blockIdx.x * kConvThreads) + threadIdx.x);
    if (ch >= channels)
        return;
    const int64_t seq = blockIdx.y;
    const int64_t slot = seq_slots ? seq_slots[seq] : seq;
    float* state = pool + (slot * slot_stride) + (static_cast<int64_t>(ch) * 4);
    asm volatile("prefetch.global.L2 [%0];" ::"l"(state));
    const uint2 wraw = *reinterpret_cast<const uint2*>(weight + (static_cast<int64_t>(ch) * 4));
    const half b = bias ? bias[ch] : __float2half(0.0f);
    pdl_wait();  // x_in is the projection output; the state is this layer's own (last step)
    pdl_trigger();
    float4 s = *reinterpret_cast<const float4*>(state);
    s = make_float4(s.y, s.z, s.w, __half2float(x_in[(seq * pitch) + ch]));
    *reinterpret_cast<float4*>(state) = s;
    const half2 w01 = *reinterpret_cast<const half2*>(&wraw.x);
    const half2 w23 = *reinterpret_cast<const half2*>(&wraw.y);
    float sum = fmaf(s.w, __high2float(w23),
                     fmaf(s.z, __low2float(w23), fmaf(s.y, __high2float(w01), s.x * __low2float(w01))));
    if (bias)
        sum += __half2float(b);
    float val = __half2float(__float2half(sum));
    val = val / (1.0f + expf(-val));
    out[(seq * channels) + ch] = __float2half(val);
}

struct ScanRows {
    const half* proj;
    const half* xbc;
    const float* A_log;
    const float* D;
    const float* dt_bias;
    char* h_pool;
    size_t h_slot_stride_bytes;
    half* y;
    const int* seq_slots;
    int n_heads, head_dim, n_groups;
};

__device__ __forceinline__ float half_of(const uint4* v, int i) {
    return __half2float(reinterpret_cast<const half*>(v)[i]);
}

// One token of ssm_scan_reg_kernel (same chunking, contraction and reduction tree, same bits). Warp = state
// chunk, lane = head column: every state load and store is a full 128 B line (8-column blocks read 32 B
// pieces: 32 streams 2840 -> 2365 tok/s). Grid (n_heads, head_dim / 32, n_seq).
template <bool H_FP16, int S_TILES, int SPT>
__global__ void ssm_scan_rows_kernel(const ScanRows a) {
    using HState = std::conditional_t<H_FP16, half, float>;
    constexpr int kState = S_TILES * SPT;
    const int h = blockIdx.x;
    const int64_t seq = blockIdx.z;
    const int s_tid = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    const int d = (blockIdx.y * 32) + lane;
    __shared__ float s_part[S_TILES][32];
    const int inner = a.n_heads * a.head_dim;
    const int bc = a.n_groups * kState;
    const int col = (h * a.head_dim) + d;  // #2218 bounded: < inner
    const half* row = a.proj + (seq * ((2 * inner) + (2 * bc) + a.n_heads));
    const half* xbc = a.xbc + (seq * (inner + (2 * bc)));

    const size_t slot = a.seq_slots ? a.seq_slots[seq] : seq;
    HState* hp = reinterpret_cast<HState*>(a.h_pool + (slot * a.h_slot_stride_bytes)) +
                 (static_cast<int64_t>(h) * kState * a.head_dim) + d;
    float hs[SPT];
#pragma unroll
    for (int i = 0; i < SPT; ++i) {
        const HState v = hp[static_cast<int64_t>((s_tid * SPT) + i) * a.head_dim];
        if constexpr (H_FP16)
            hs[i] = __half2float(v);
        else
            hs[i] = v;
    }
    const float a_log = a.A_log[h];
    const float d_skip = a.D[h];
    // The projection finished before the conv launch triggered: dt and z load ahead of the wait.
    float dt = __half2float(row[(2 * inner) + (2 * bc) + h]) + a.dt_bias[h];
    float gate = __half2float(row[col]);
    dt = (dt > 20.0f) ? dt : logf(1.0f + expf(dt));
    const float a_bar = expf(dt * a_log);
    gate = gate / (1.0f + expf(-gate));
    pdl_wait();  // xbc, the conv output
    pdl_trigger();

    const int g = h / (a.n_heads / a.n_groups);
    const half* b_row = xbc + inner + (static_cast<ptrdiff_t>(g) * kState) +
                        (static_cast<ptrdiff_t>(s_tid) * SPT);
    uint4 b[SPT / 8], c[SPT / 8];
#pragma unroll
    for (int v = 0; v < SPT / 8; ++v) {
        b[v] = reinterpret_cast<const uint4*>(b_row)[v];
        c[v] = reinterpret_cast<const uint4*>(b_row + bc)[v];
    }
    const float x = __half2float(xbc[col]);
    const float dtx = __fmul_rn(x, dt);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < SPT; ++i) {
        const float hn = __fmaf_rn(dtx, half_of(b, i), __fmul_rn(a_bar, hs[i]));
        sum = __fmaf_rn(half_of(c, i), hn, sum);
        HState* dst = hp + (static_cast<int64_t>((s_tid * SPT) + i) * a.head_dim);
        if constexpr (H_FP16)
            *dst = __float2half(hn);
        else
            *dst = hn;
    }
    s_part[s_tid][lane] = sum;
    __syncthreads();
    if (s_tid != 0)
        return;
    float p[S_TILES];
#pragma unroll
    for (int i = 0; i < S_TILES; ++i)
        p[i] = s_part[i][lane];
#pragma unroll
    for (int off = S_TILES / 2; off > 0; off >>= 1)
#pragma unroll
        for (int i = 0; i < off; ++i)
            p[i] += p[i + off];
    a.y[(seq * inner) + col] = __float2half((p[0] + (d_skip * x)) * gate);
}

template <bool H_FP16, int S_TILES, int SPT>
void launch_scan(const SsmDecodeRowsArgs& a) {
    const ScanRows r{a.proj,
                     a.xbc,
                     a.A_log,
                     a.D,
                     a.dt_bias,
                     static_cast<char*>(a.h_pool),
                     a.h_slot_stride_bytes,
                     a.y,
                     a.seq_slots,
                     a.n_heads,
                     a.head_dim,
                     a.n_groups};
    pdl::enable_kernel(ssm_scan_rows_kernel<H_FP16, S_TILES, SPT>);
    pdl::launch(ssm_scan_rows_kernel<H_FP16, S_TILES, SPT>, dim3(a.n_heads, a.head_dim / 32, a.n_seq),
                dim3(S_TILES * 32), size_t(0), a.stream, r);
    IMP_CUDA_CHECK_LAUNCH();
}

// The state chunking of ssm_scan_decode for its two served shapes: (head_dim, state) (64, 128), (128, 128).
bool shape_served(const SsmDecodeRowsArgs& a) {
    const int inner = a.n_heads * a.head_dim;
    return a.n_seq > 0 && a.state_size == 128 && (a.head_dim == 64 || a.head_dim == 128) && a.n_groups > 0 &&
           a.n_heads % a.n_groups == 0 && inner % 8 == 0 &&
           (reinterpret_cast<uintptr_t>(a.xbc) & 15u) == 0;  // 16-byte B / C loads
}

}  // namespace

bool ssm_decode_rows(const SsmDecodeRowsArgs& a) {
    if (!shape_served(a))
        return false;
    const int inner = a.n_heads * a.head_dim;
    const int channels = inner + (2 * a.n_groups * a.state_size);
    pdl::enable_kernel(ssm_conv_rows_kernel);
    pdl::launch(ssm_conv_rows_kernel, dim3((channels + kConvThreads - 1) / kConvThreads, a.n_seq),
                dim3(kConvThreads), size_t(0), a.stream, a.proj + inner,
                static_cast<int64_t>(inner) + channels + a.n_heads, a.conv_w, a.conv_b, a.conv_pool,
                a.seq_slots, a.conv_slot_stride, a.xbc, channels);
    IMP_CUDA_CHECK_LAUNCH();
    if (a.head_dim == 64)
        a.h_fp16 ? launch_scan<true, 16, 8>(a) : launch_scan<false, 16, 8>(a);
    else
        a.h_fp16 ? launch_scan<true, 8, 16>(a) : launch_scan<false, 8, 16>(a);
    return true;
}

}  // namespace imp
