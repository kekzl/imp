// Fused MXFP8 W8A16 GEMM: the weight-decode tile (gemm_wdq_f16_tile.cuh) with W read as E4M3 + exponent bytes
// (gemm_mxfp8_wdq_dec.cuh). User: the Muse Glimmer vision tower (vision/muse_encoder.cpp).

#include "compute/gemm_mxfp8_f16_tile.h"

#include "compute/gemm_mxfp8_wdq_dec.cuh"

#include <cuda_fp16.h>
#include <cmath>
#include <cstdint>

namespace imp {

bool gemm_mxfp8_f16_tile(const void* a, const void* w_e4m3, const void* exponents, int max_exp, void* d,
                         int M, int N, int K, float alpha, float beta, bool acc_fp16, cudaStream_t stream) {
    using namespace wdq_tile;  // NOLINT(google-build-using-namespace): the shared decode-tile skeleton
    if (M <= 0 || N <= 0 || K <= 0 || K % 64 != 0 || N % 8 != 0 || a == nullptr || w_e4m3 == nullptr ||
        exponents == nullptr || d == nullptr || max_exp < 0 || max_exp > 254 ||
        reinterpret_cast<uintptr_t>(a) % 16 != 0 || reinterpret_cast<uintptr_t>(w_e4m3) % 16 != 0 ||
        reinterpret_cast<uintptr_t>(d) % 16 != 0)
        return false;
    const int bias = max_exp - 6;
    const Mx8Args p{{static_cast<half*>(d), std::ldexp(alpha, bias - 127), beta, M, N, K},
                    static_cast<const uint8_t*>(w_e4m3),
                    static_cast<const uint8_t*>(exponents),
                    bias};
    return launch_auto<Mx8Dec>(p, a, acc_fp16, /*variant=*/1, stream);
}

}  // namespace imp
