// gemv_gate_fp32_rows: MoE router logits of 2-4 spec-verify rows on one weight read, each row bitwise equal
// to its gemv_gate_fp32 launch (gemm_moe_gemv.cu). Own TU: gemm_moe_gemv.cu sits at the 600-line kernel gate.
#include "compute/gemm.h"
#include "compute/gemm_internal_device.cuh"
#include "core/logging.h"
#include "core/pdl_device.cuh"
#include "core/pdl_launch.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace imp {

// 64 = gemv_gate_fp32_reg_kernel's block: one warp per logit row, 32 lanes in the same order.
constexpr int kGateRowsThreads = 64;

// n rows (<= kGateRowsMax) on one weight read: row r adds in gemv_gate_fp32_reg_kernel's per-lane order,
// so each row's logits equal the n = 1 launch bit for bit (spec verify rows vs the decode step).
template <int kNI, int R>
__global__ void __launch_bounds__(kGateRowsThreads) gemv_gate_fp32_rows_reg_kernel(const half* __restrict__ W,
                                                                                   const half* __restrict__ X,
                                                                                   float* __restrict__ Y,
                                                                                   int M) {
    const int row = (blockIdx.x * (kGateRowsThreads / 32)) + (threadIdx.x / 32);
    const int lane = threadIdx.x % 32;
    half2 w[kNI];
    if (row < M) {
        const half2* W2 = reinterpret_cast<const half2*>(W + (static_cast<size_t>(row) * kNI * 64));
#pragma unroll
        for (int u = 0; u < kNI; ++u)
            w[u] = W2[lane + (32 * u)];
    }
    pdl_wait();
    pdl_trigger();
    if (row >= M)
        return;
    // Every row's loads are in flight before the first sum: one L2 round trip for the R rows, not R.
    half2 x[R][kNI];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const half2* x2 = reinterpret_cast<const half2*>(X + (static_cast<size_t>(r) * kNI * 64));
#pragma unroll
        for (int u = 0; u < kNI; ++u)
            x[r][u] = __ldcg(x2 + (lane + (32 * u)));
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float sum = 0.0f;
#pragma unroll
        for (int u = 0; u < kNI; ++u) {
            sum += __half2float(w[u].x) * __half2float(x[r][u].x);
            sum += __half2float(w[u].y) * __half2float(x[r][u].y);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0)
            Y[(static_cast<size_t>(r) * M) + row] = sum;
    }
}

template <int kNI, int R>
static void launch_gate_rows_r(const half* W, const half* X, float* Y, int M, cudaStream_t stream) {
    static const bool registered = [] {
        pdl::enable_kernel(gemv_gate_fp32_rows_reg_kernel<kNI, R>);
        return true;
    }();
    (void)registered;
    const int blocks = (M + (kGateRowsThreads / 32) - 1) / (kGateRowsThreads / 32);
    pdl::launch(gemv_gate_fp32_rows_reg_kernel<kNI, R>, dim3(blocks), dim3(kGateRowsThreads), size_t(0),
                stream, W, X, Y, M);
    IMP_CUDA_CHECK_LAUNCH();
}

template <int kNI>
static void launch_gate_rows_reg(const half* W, const half* X, float* Y, int M, int n, cudaStream_t stream) {
    static_assert(kGateRowsMax == 4);
    if (n == 2)
        launch_gate_rows_r<kNI, 2>(W, X, Y, M, stream);
    else if (n == 3)
        launch_gate_rows_r<kNI, 3>(W, X, Y, M, stream);
    else
        launch_gate_rows_r<kNI, 4>(W, X, Y, M, stream);
}

void gemv_gate_fp32_rows(const half* W, const half* X, float* Y, int n, int M, int K, cudaStream_t stream) {
    if (gemv_gate_rows_one_read(n, K)) {
        switch (K / 64) {
            case 32:
                launch_gate_rows_reg<32>(W, X, Y, M, n, stream);
                return;
            case 36:
                launch_gate_rows_reg<36>(W, X, Y, M, n, stream);
                return;
            case 42:
                launch_gate_rows_reg<42>(W, X, Y, M, n, stream);
                return;
            default:
                IMP_CHECK(false, "gemv_gate_fp32_rows: width %d passed gemv_gate_rows_one_read, no kernel",
                          K);
        }
    }
    for (int r = 0; r < n; ++r)
        gemv_gate_fp32(W, X + (static_cast<size_t>(r) * K), Y + (static_cast<size_t>(r) * M), M, K, stream);
}

}  // namespace imp
