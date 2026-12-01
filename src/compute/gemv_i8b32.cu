// I8B32 projection for calls of up to 16 rows (gemv_i8b32.h); kernel template in gemv_i8b32_kernel.cuh. PDL
// consumer: weights and block scales stream in before griddepcontrol.wait, x after it.

#include "compute/gemv_i8b32.h"

#include "compute/gemv_i8b32_kernel.cuh"
#include "core/logging.h"
#include "core/pdl_launch.cuh"

#include <cstdint>

namespace imp {

namespace {

using i8b32::ProjSet;

__global__ void quantize_i8b32_k(const half* w, int8_t* q, half* scales, size_t blocks) {
    const size_t b = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (b >= blocks)
        return;
    const half* p = w + (b * 32);
    float mx = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i)
        mx = fmaxf(mx, fabsf(__half2float(p[i])));
    const half sh = __float2half(mx / 127.0f);
    const float sc = __half2float(sh);
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    scales[b] = sh;
#pragma unroll
    for (int i = 0; i < 32; ++i)
        q[(b * 32) + i] = static_cast<int8_t>(fminf(fmaxf(rintf(__half2float(p[i]) * inv), -127.0f), 127.0f));
}

// Ring depth (tests/bench/test_i8b32_proj_bench.cu, cold): 2 slots; a single 1-row launch of 64-byte stages 6
// (2048 x 2816: 6.14 -> 5.18 us).
constexpr int kStages = 2;
constexpr int kStages64Single = 6;

template <int kNT, int kS, int S, bool kXRing>
bool launch_i8(const ProjSet& set, int blocks, const half* x, int K, int n_rows, cudaStream_t stream) {
    auto* fn = i8b32::i8_proj_kernel<1, kNT, kS, S, kXRing, true>;
    constexpr int kMaxSmem = 96 * 1024;  // under the 99 KB sm_120 block limit with the static s_red
    static const bool ok = [fn] {
        pdl::enable_kernel(fn);
        return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kMaxSmem) == cudaSuccess;
    }();
    const int smem = i8b32::smem_bytes<kNT, kS, S, kXRing>(K);
    if (!ok || smem > kMaxSmem)
        return false;
    pdl::launch(fn, dim3(blocks), dim3(i8b32::kThreads), static_cast<size_t>(smem), stream, set, x, K,
                n_rows);
    return true;
}

}  // namespace

void quantize_i8b32(const half* w, int8_t* q, half* scales, size_t rows, int K, cudaStream_t stream) {
    const size_t blocks = rows * static_cast<size_t>(K / 32);
    quantize_i8b32_k<<<static_cast<unsigned>((blocks + 255) / 256), 256, 0, stream>>>(w, q, scales, blocks);
    IMP_CUDA_CHECK_LAUNCH();
}

bool gemv_i8b32_multi_f16(const I8B32Proj* p, int n, const half* x, int K, int n_rows, cudaStream_t stream) {
    if (!p || n < 1 || n > 3 || !x || reinterpret_cast<uintptr_t>(x) % 16 != 0 || K <= 0 || K % 256 != 0 ||
        n_rows < 1 || n_rows > 16)
        return false;
    const int kR = n_rows <= 8 ? 8 : 16;
    ProjSet set{};
    int blocks = 0;
    for (int i = 0; i < n; ++i) {
        if (!p[i].q || !p[i].scales || !p[i].y || p[i].M <= 0 ||
            reinterpret_cast<uintptr_t>(p[i].q) % 16 != 0 ||
            reinterpret_cast<uintptr_t>(p[i].scales) % 4 != 0)
            return false;
        set.W[i] = reinterpret_cast<const uint8_t*>(p[i].q);
        set.scales[i] = p[i].scales;
        set.y[i] = p[i].y;
        set.M[i] = p[i].M;
        blocks += (p[i].M + kR - 1) / kR;
        set.blk_end[i] = blocks;
    }
    set.n = n;
    const bool wide = K % 512 == 0;  // whole 128-byte stages per K quarter
    if (n_rows > 8)
        return wide ? launch_i8<2, kStages, 128, false>(set, blocks, x, K, n_rows, stream)
                    : launch_i8<2, kStages, 64, false>(set, blocks, x, K, n_rows, stream);
    if (n_rows > 1)
        return wide ? launch_i8<1, kStages, 128, false>(set, blocks, x, K, n_rows, stream)
                    : launch_i8<1, kStages, 64, false>(set, blocks, x, K, n_rows, stream);
    // One row: x rides in the cp.async ring.
    if (wide)
        return launch_i8<1, kStages, 128, true>(set, blocks, x, K, n_rows, stream);
    return n == 1 ? launch_i8<1, kStages64Single, 64, true>(set, blocks, x, K, n_rows, stream)
                  : launch_i8<1, kStages, 64, true>(set, blocks, x, K, n_rows, stream);
}

bool gemv_i8b32_f16(const int8_t* q, const half* scales, const half* x, half* y, int M, int K, int n_rows,
                    cudaStream_t stream) {
    const I8B32Proj p{q, scales, y, M};
    return gemv_i8b32_multi_f16(&p, 1, x, K, n_rows, stream);
}

}  // namespace imp
