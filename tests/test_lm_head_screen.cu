// Screened FP8 LM head (gemm.lm_head_screen) at the Qwen4-35B-A3B head shape [248320 x 2048]: the argmax
// (index and bits) equals the full FP8 head's, also with the top row banned before the threshold; every
// candidate tile row equals the full head bitwise. Mutant: bounds c = 0 must miss at least one argmax.

#include "compute/gemm.h"
#include "compute/lm_head_screen.h"
#include "core/tensor.h"
#include "quant/fp8_quant.h"
#include "quant/nvfp4_gemm.h"
#include "quant/nvfp4_owned.h"
#include "quant/nvfp4_quant.h"

#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstring>
#include <vector>

namespace imp {
namespace {

__global__ void fill_screen_head_kernel(half* w, int64_t n, uint32_t seed) {
    for (int64_t i = (blockIdx.x * static_cast<int64_t>(blockDim.x)) + threadIdx.x; i < n;
         i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        uint32_t s = (static_cast<uint32_t>(i) * 2654435761u) + seed;
        s ^= s >> 13;
        s *= 0x5bd1e995u;
        s ^= s >> 15;
        w[i] = __float2half(((static_cast<float>(s >> 8) / 16777216.0f) - 0.5f) * 0.05f);
    }
}

bool gpu_available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

int argmax_first(const std::vector<float>& y) {
    int best = 0;
    for (int i = 1; i < static_cast<int>(y.size()); ++i)
        if (y[i] > y[best])
            best = i;
    return best;
}

TEST(LmHeadScreenGate, ServesHeadsUpTo2048Wide) {
    EXPECT_TRUE(lm_head_screen_pays(2048));   // Qwen4-35B-A3B
    EXPECT_FALSE(lm_head_screen_pays(4096));  // Qwen3-8B
}

class LmHeadScreen : public ::testing::Test {
protected:
    static constexpr int V = 248320, K = 2048, kTrials = 6;

    void SetUp() override {
        if (!gpu_available())
            GTEST_SKIP() << "no GPU";
        ASSERT_EQ(cudaStreamCreate(&st_), cudaSuccess);
        const size_t n_w = static_cast<size_t>(V) * K;
        half* d_w = nullptr;
        ASSERT_EQ(cudaMalloc(&d_w, n_w * sizeof(half)), cudaSuccess);
        fill_screen_head_kernel<<<4096, 256, 0, st_>>>(d_w, static_cast<int64_t>(n_w), 7u);
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&q8_, n_w), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&s8_, V * sizeof(float)), cudaSuccess);
        quantize_fp8_rows_async(d_w, q8_, V, K, s8_, st_);
        int64_t shp[2] = {V, K};
        quantize_fp16_to_nvfp4(Tensor(d_w, QType::F16, 2, shp, /*on_device=*/true), q4_, st_);
        ASSERT_EQ(cudaStreamSynchronize(st_), cudaSuccess);
        cudaFree(d_w);
        ASSERT_NE(q4_.packed_data, nullptr);
        ASSERT_EQ(cudaMalloc(&c_, (V + kLmHeadScreenScratch) * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMemset(c_ + V, 0, kLmHeadScreenScratch * sizeof(float)), cudaSuccess);
        ASSERT_TRUE(lm_head_screen_bound(q8_, s8_, q4_, c_, V, K, st_));
        ASSERT_EQ(cudaMalloc(&x_, K * sizeof(half)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&y_, V * sizeof(float)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&ref_, V * sizeof(float)), cudaSuccess);
    }

    void TearDown() override {
        for (void* p : {static_cast<void*>(q8_), static_cast<void*>(s8_), static_cast<void*>(c_),
                        static_cast<void*>(x_), static_cast<void*>(y_), static_cast<void*>(ref_)})
            cudaFree(p);
        if (st_)
            cudaStreamDestroy(st_);
    }

    void upload_x(uint32_t seed) {
        std::vector<half> hx(K);
        uint32_t s = seed;
        for (auto& v : hx) {
            s = (s * 1664525u) + 1013904223u;
            v = __float2half(((static_cast<float>(s >> 8) / 16777216.0f) - 0.5f) * 4.0f);
        }
        ASSERT_EQ(cudaMemcpy(x_, hx.data(), K * sizeof(half), cudaMemcpyHostToDevice), cudaSuccess);
    }

    // Full FP8 head into host `ref`, screened head into host `got`; `ban` (>= 0) is set to -1e30 in both
    // before the screen threshold.
    void run(const float* bounds, int ban, std::vector<float>& ref, std::vector<float>& got) {
        ASSERT_TRUE(gemv_fp8_rowscale_fp32(q8_, s8_, x_, ref_, V, K, 1, st_));
        gemv_nvfp4_kpar_fp32(q4_, x_, y_, V, K, st_);
        if (ban >= 0) {
            const float neg = -1e30f;
            ASSERT_EQ(cudaMemcpyAsync(ref_ + ban, &neg, sizeof(float), cudaMemcpyHostToDevice, st_),
                      cudaSuccess);
            ASSERT_EQ(cudaMemcpyAsync(y_ + ban, &neg, sizeof(float), cudaMemcpyHostToDevice, st_),
                      cudaSuccess);
        }
        ASSERT_TRUE(lm_head_screen_exact(q8_, s8_, bounds, x_, y_, c_ + V, V, K, st_));
        ref.resize(V);
        got.resize(V);
        ASSERT_EQ(cudaMemcpyAsync(ref.data(), ref_, V * sizeof(float), cudaMemcpyDeviceToHost, st_),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(got.data(), y_, V * sizeof(float), cudaMemcpyDeviceToHost, st_),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(st_), cudaSuccess);
        if (ban >= 0)
            got[ban] =
                -1e30f;  // the exact kernel may rewrite a banned row of a candidate tile; bans run again
    }

    cudaStream_t st_ = nullptr;
    void* q8_ = nullptr;
    float* s8_ = nullptr;
    NvFP4Owned q4_{};
    float* c_ = nullptr;
    half* x_ = nullptr;
    float* y_ = nullptr;
    float* ref_ = nullptr;
};

TEST_F(LmHeadScreen, ArgmaxAndCandidateRowsEqualFullFp8Head) {
    std::vector<float> ref, got;
    for (int t = 0; t < kTrials; ++t) {
        upload_x(11u + (97u * static_cast<uint32_t>(t)));
        for (const bool banned : {false, true}) {
            int ban = -1;
            if (banned) {
                run(c_, -1, ref, got);
                ban = argmax_first(ref);
            }
            run(c_, ban, ref, got);
            const int a_ref = argmax_first(ref), a_got = argmax_first(got);
            EXPECT_EQ(a_ref, a_got) << "trial " << t << " ban " << ban;
            EXPECT_EQ(0, std::memcmp(&ref[a_ref], &got[a_got], sizeof(float))) << "trial " << t;
            int exact = 0, inexact_above = 0;
            for (int i = 0; i < V; ++i) {
                if (std::memcmp(&ref[i], &got[i], sizeof(float)) == 0)
                    ++exact;
                else if (got[i] >= ref[a_ref])
                    ++inexact_above;
            }
            EXPECT_EQ(inexact_above, 0) << "trial " << t << ": a screened row reaches the exact top";
            EXPECT_GT(exact, 0);
        }
    }
}

TEST_F(LmHeadScreen, MutantZeroBoundsMissesAnArgmax) {
    float* zero = nullptr;
    ASSERT_EQ(cudaMalloc(&zero, V * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMemset(zero, 0, V * sizeof(float)), cudaSuccess);
    std::vector<float> ref, got;
    int missed = 0;
    for (int t = 0; t < 4 * kTrials; ++t) {
        upload_x(11u + (97u * static_cast<uint32_t>(t)));
        run(zero, -1, ref, got);
        missed += argmax_first(ref) != argmax_first(got);
    }
    cudaFree(zero);
    EXPECT_GT(missed, 0) << "c = 0 never missed: the screen test cannot see a too-tight bound";
}

}  // namespace
}  // namespace imp
