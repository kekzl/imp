// gdn_gated_norm.cu: the RMSNormGated + SiLU kernel (FP16). Split out of gdn.cu (one
// logical unit per TU; the hard-review size gate was the trigger). Kernels moved VERBATIM.
#include "compute/gdn.h"
#include "core/logging.h"
#include "core/log_once.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "core/pdl_device.cuh"
#include "core/pdl_launch.cuh"

namespace imp {

// Fused RMSNormGated + SiLU: y[t,h,:] = rmsnorm(y[t,h,:], weight) * silu(gate[t,h,:]).
// Grid (n_tokens, n_heads), block (head_dim).
__global__ void gdn_rmsnorm_gated_silu_kernel(
    half* __restrict__ y,             // [n_tokens, n_heads * head_dim] in/out
    const half* __restrict__ gate,    // [n_tokens, n_heads * head_dim]
    const half* __restrict__ weight,  // [head_dim] shared norm weight
    float eps, int n_heads, int head_dim, int gate_act) {
    const int t = blockIdx.x;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= head_dim)
        return;

    const int inner = n_heads * head_dim;
    const int base = (t * inner) + (h * head_dim);

    // Load y value
    pdl_wait();
    float val = __half2float(y[base + d]);

    // Parallel sum-of-squares for RMSNorm
    extern __shared__ float s_buf[];
    s_buf[d] = val * val;
    __syncthreads();
    for (int stride = head_dim / 2; stride > 0; stride >>= 1) {
        if (d < stride)
            s_buf[d] += s_buf[d + stride];
        __syncthreads();
    }
    float inv_rms = rsqrtf((s_buf[0] / static_cast<float>(head_dim)) + eps);

    // RMSNorm: normalize and scale by weight
    float normed = val * inv_rms * __half2float(weight[d]);

    // SiLU on gate and multiply
    float g = __half2float(gate[base + d]);
    // gate_act 0: SiLU (Qwen3.5/3.6 hidden_act), 1: sigmoid (Qwen4Exp output_gate_type). Uniform branch.
    float silu_g = gate_act ? 1.0f / (1.0f + expf(-g)) : g / (1.0f + expf(-g));
    pdl_trigger();

    y[base + d] = __float2half(normed * silu_g);
}

// head_dim 128 as one warp per (token, head), 8 rows per block: lane l holds d = l + 32 i. The block
// kernel's smem tree (stride 64 .. 1, s[d] += s[d + stride] over rounded squares) runs as strides 64
// and 32 inside the lane, then shfl_down 16 .. 1: the same pairs, so the same sum. The block form spent
// 241 us per 8192-row chunk of Qwen4-35B-A3B (32 heads) on its 7 barriers, the bytes need ~124.
constexpr int kWarpRows = 8;

__global__ void __launch_bounds__(kWarpRows * 32) gdn_rmsnorm_gated_silu_warp_kernel(
    half* __restrict__ y, const half* __restrict__ gate, const half* __restrict__ weight, float eps,
    int n_rows, int gate_act) {
    constexpr int kHd = 128;
    const int row = static_cast<int>((blockIdx.x * kWarpRows) + (threadIdx.x >> 5));
    const int lane = static_cast<int>(threadIdx.x & 31);
    pdl_wait();
    if (row >= n_rows)
        return;
    const int64_t base = static_cast<int64_t>(row) * kHd;
    float v[4], g[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane + (32 * i);
        v[i] = __half2float(y[base + d]);
        g[i] = __half2float(gate[base + d]);
    }
    // s[l] after stride 64 and 32: (sq0 + sq2) + (sq1 + sq3), squares rounded as the smem stores were.
    float s = __fadd_rn(__fadd_rn(__fmul_rn(v[0], v[0]), __fmul_rn(v[2], v[2])),
                        __fadd_rn(__fmul_rn(v[1], v[1]), __fmul_rn(v[3], v[3])));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        s = __fadd_rn(s, __shfl_down_sync(0xffffffffu, s, off));
    s = __shfl_sync(0xffffffffu, s, 0);
    const float inv_rms = rsqrtf((s / static_cast<float>(kHd)) + eps);
    pdl_trigger();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane + (32 * i);
        const float normed = v[i] * inv_rms * __half2float(weight[d]);
        const float silu_g = gate_act ? 1.0f / (1.0f + expf(-g[i])) : g[i] / (1.0f + expf(-g[i]));
        y[base + d] = __float2half(normed * silu_g);
    }
}

// Fused RMSNormGated + SiLU
void gdn_rmsnorm_gated_silu(half* y, const half* gate, const half* weight, float eps, int n_tokens,
                            int n_heads, int head_dim, cudaStream_t stream, bool sigmoid_gate,
                            bool block_form) {
    if (head_dim == 128 && !block_form) {
        const int n_rows = n_tokens * n_heads;
        pdl::enable_kernel(gdn_rmsnorm_gated_silu_warp_kernel);
        pdl::launch(gdn_rmsnorm_gated_silu_warp_kernel, dim3((n_rows + kWarpRows - 1) / kWarpRows),
                    dim3(kWarpRows * 32), 0, stream, y, gate, weight, eps, n_rows, sigmoid_gate ? 1 : 0);
        IMP_CUDA_CHECK_LAUNCH();
        return;
    }
    static LogOnce s_block_form;
    if (!block_form && s_block_form.first())  // B-183: every local GDN model has head_dim 128 (warp form)
        IMP_LOG_WARN("gdn gated rmsnorm: block form for head_dim %d: the warp kernel serves 128 only",
                     head_dim);
    size_t smem = head_dim * sizeof(float);
    dim3 grid(n_tokens, n_heads);
    pdl::enable_kernel(gdn_rmsnorm_gated_silu_kernel);
    pdl::launch(gdn_rmsnorm_gated_silu_kernel, grid, dim3(head_dim), smem, stream, y, gate, weight, eps, n_heads,
                head_dim, sigmoid_gate ? 1 : 0);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp
