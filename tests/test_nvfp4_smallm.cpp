// Small-M NVFP4 GEMM: correctness vs per-element dequant reference (W4A16 family, same as
// M=1 decode GEMVs); bandwidth must beat CUTLASS's measured 41.4us/19% of weight floor at
// M=32,N=5120,K=5120 (docs/archive/plans/2026-08-24-qwen38-port.md).
// Bandwidth cases (above 40% of floor): tests/bench/test_nvfp4_smallm_bench.cpp.

#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <random>
#include <string>
#include <vector>
#include <algorithm>

#include "quant/nvfp4_gemm.h"
#include "quant/nvfp4_owned.h"
#include "quant/nvfp4_quant.h"
#include "core/tensor.h"
#include "test_nvfp4_smallm_util.cuh"

namespace {

// Host dequant of one weight element from the packed buffers.
float host_dequant(const std::vector<uint8_t>& packed, const std::vector<uint8_t>& scales, float tensor_scale,
                   int n, int k, int K) {
    static const float lut[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
    uint8_t byte = packed[(size_t)n * (K / 2) + k / 2];
    uint8_t nib = (k & 1) ? (byte >> 4) : (byte & 0xF);
    uint8_t se = scales[(size_t)n * (K / 16) + k / 16];
    // FP8 E4M3 decode
    int sign = (se >> 7) ? -1 : 1;
    int exp = (se >> 3) & 0xF;
    int mant = se & 0x7;
    float sf = (exp == 0) ? sign * (mant / 8.0f) * std::pow(2.0f, -6.0f)
                          : sign * (1.0f + mant / 8.0f) * std::pow(2.0f, exp - 7);
    return lut[nib] * sf * tensor_scale;
}

TEST_F(NvFP4SmallMTest, MatchesHostReference) {
    const int M = 19, N = 48, K = 512;  // deliberately not tile-aligned in N/M
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Random FP16 source weight, quantized on device by the shipping quantizer.
    std::vector<__half> w_h((size_t)N * K);
    for (auto& v : w_h)
        v = __float2half(dist(rng));
    void* d_w = nullptr;
    ASSERT_EQ(cudaMalloc(&d_w, w_h.size() * sizeof(__half)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_w, w_h.data(), w_h.size() * sizeof(__half), cudaMemcpyHostToDevice), cudaSuccess);
    imp::NvFP4Owned q{};
    {
        int64_t shp[2] = {N, K};
        imp::Tensor wt(d_w, imp::QType::F16, 2, shp, /*on_device=*/true);
        imp::quantize_fp16_to_nvfp4(wt, q, nullptr);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        ASSERT_NE(q.packed_data, nullptr);
    }

    std::vector<__half> x_h((size_t)M * K);
    for (auto& v : x_h)
        v = __float2half(dist(rng));
    void *d_x = nullptr, *d_y = nullptr;
    ASSERT_EQ(cudaMalloc(&d_x, x_h.size() * sizeof(__half)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_y, (size_t)M * N * sizeof(__half)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(d_x, x_h.data(), x_h.size() * sizeof(__half), cudaMemcpyHostToDevice), cudaSuccess);

    void* d_ws = nullptr;
    ASSERT_EQ(cudaMalloc(&d_ws, imp::gemm_nvfp4_smallm_workspace_bytes(N)), cudaSuccess);
    ASSERT_TRUE(imp::gemm_nvfp4_smallm(q, static_cast<const half*>(d_x), static_cast<half*>(d_y), M, N, K,
                                       d_ws, nullptr));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<__half> y_h((size_t)M * N);
    ASSERT_EQ(cudaMemcpy(y_h.data(), d_y, y_h.size() * sizeof(__half), cudaMemcpyDeviceToHost), cudaSuccess);

    // Host reference from the ACTUAL quantized buffers.
    std::vector<uint8_t> packed((size_t)N * K / 2), scales((size_t)N * K / 16);
    ASSERT_EQ(cudaMemcpy(packed.data(), q.packed_data, packed.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(scales.data(), q.micro_scales, scales.size(), cudaMemcpyDeviceToHost), cudaSuccess);

    double max_rel = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k)
                ref += host_dequant(packed, scales, q.tensor_scale, n, k, K) *
                       __half2float(x_h[(size_t)m * K + k]);
            double got = __half2float(y_h[(size_t)m * N + n]);
            double rel = std::abs(got - ref) / std::max(1.0, std::abs(ref));
            max_rel = std::max(max_rel, rel);
        }
    }
    // FP16 accumulation inside a 256-element tile + FP32 across tiles: a few
    // e-3 relative against the FP64 host walk is the expected envelope.
    EXPECT_LT(max_rel, 2e-2) << "max relative error " << max_rel;

    cudaFree(d_w);
    cudaFree(d_x);
    cudaFree(d_y);
}

// The q|k|v launch against one gemm_nvfp4_smallm per weight. K 384 = 3 tiles: both split one tile per CTA
// and add the same partials, so the bits are equal; K 2304 fills all six splits and sums in another order.
TEST_F(NvFP4SmallMTest, SiblingLaunchMatchesSingles) {
    const int rows[3] = {160, 32, 64};
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const auto device = [](size_t halves) {
        void* p = nullptr;
        EXPECT_EQ(cudaMalloc(&p, halves * sizeof(__half)), cudaSuccess);
        return static_cast<half*>(p);
    };
    const auto noise = [&](size_t n) {
        std::vector<__half> h(n);
        for (auto& v : h)
            v = __float2half(dist(rng));
        half* d = device(n);
        EXPECT_EQ(cudaMemcpy(d, h.data(), n * sizeof(__half), cudaMemcpyHostToDevice), cudaSuccess);
        return d;
    };
    for (const int K : {384, 2304})
        for (const int count : {2, 3})
            for (const int M : {2, 19, 32}) {
                SCOPED_TRACE("K=" + std::to_string(K) + " count=" + std::to_string(count) +
                             " M=" + std::to_string(M));
                half* x = noise(static_cast<size_t>(M) * K);
                imp::NvFP4Owned q[3];
                half *y[3] = {}, *want[3] = {}, *w[3] = {};
                imp::SmallMV2Sibling sib[3];
                int total = 0;
                for (int i = 0; i < count; ++i) {
                    w[i] = noise(static_cast<size_t>(rows[i]) * K);
                    int64_t shape[2] = {rows[i], K};
                    imp::quantize_fp16_to_nvfp4(imp::Tensor(w[i], imp::QType::F16, 2, shape, true), q[i],
                                                nullptr);
                    q[i].tensor_scale *= static_cast<float>(1 << i);  // one scale per weight
                    y[i] = device(static_cast<size_t>(M) * rows[i]);
                    want[i] = device(static_cast<size_t>(M) * rows[i]);
                    sib[i] = {&q[i], y[i], rows[i]};
                    total += rows[i];
                }
                void* ws = nullptr;
                ASSERT_EQ(cudaMalloc(&ws, imp::gemm_nvfp4_smallm_multi_workspace_bytes(total)), cudaSuccess);
                ASSERT_TRUE(imp::gemm_nvfp4_smallm_multi(sib, count, x, M, K, ws, nullptr));
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                for (int i = 0; i < count; ++i) {
                    ASSERT_TRUE(imp::gemm_nvfp4_smallm(q[i], x, want[i], M, rows[i], K, ws, nullptr));
                    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                    const size_t n = static_cast<size_t>(M) * rows[i];
                    std::vector<__half> a(n), b(n);
                    ASSERT_EQ(cudaMemcpy(a.data(), y[i], n * 2, cudaMemcpyDeviceToHost), cudaSuccess);
                    ASSERT_EQ(cudaMemcpy(b.data(), want[i], n * 2, cudaMemcpyDeviceToHost), cudaSuccess);
                    double worst = 0.0, size = 0.0;
                    for (size_t j = 0; j < n; ++j) {
                        const double g = __half2float(a[j]), r = __half2float(b[j]);
                        worst = std::max(worst, std::abs(g - r));
                        size = std::max(size, std::abs(r));
                    }
                    EXPECT_GT(size, 1.0) << "weight " << i;
                    EXPECT_LE(worst, K == 384 ? 0.0 : size * 2e-3) << "weight " << i;
                }
                cudaFree(ws);
                cudaFree(x);
                for (int i = 0; i < count; ++i)
                    for (half* p : {w[i], y[i], want[i]})
                        cudaFree(p);
            }
}

TEST_F(NvFP4SmallMTest, A4MatchesHostReference) {
    const int M = 19, N = 48, K = 512;
    std::mt19937 rng(21);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<__half> w_h((size_t)N * K), x_h((size_t)M * K);
    for (auto& v : w_h)
        v = __float2half(dist(rng));
    for (auto& v : x_h)
        v = __float2half(dist(rng));
    QuantBuf W, X;
    W.quantize(w_h, N, K);
    X.quantize(x_h, M, K);

    void* d_y = nullptr;
    ASSERT_EQ(cudaMalloc(&d_y, (size_t)M * N * sizeof(__half)), cudaSuccess);
    void* d_ws = nullptr;
    ASSERT_EQ(cudaMalloc(&d_ws, imp::gemm_nvfp4_smallm_workspace_bytes(N)), cudaSuccess);
    ASSERT_TRUE(imp::gemm_nvfp4_smallm_a4(W.q, X.q, static_cast<half*>(d_y), M, N, K, d_ws, nullptr));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<__half> y_h((size_t)M * N);
    ASSERT_EQ(cudaMemcpy(y_h.data(), d_y, y_h.size() * sizeof(__half), cudaMemcpyDeviceToHost), cudaSuccess);

    std::vector<uint8_t> wp((size_t)N * K / 2), wsc((size_t)N * K / 16);
    std::vector<uint8_t> xp((size_t)M * K / 2), xsc((size_t)M * K / 16);
    ASSERT_EQ(cudaMemcpy(wp.data(), W.q.packed_data, wp.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(wsc.data(), W.q.micro_scales, wsc.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(xp.data(), X.q.packed_data, xp.size(), cudaMemcpyDeviceToHost), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(xsc.data(), X.q.micro_scales, xsc.size(), cudaMemcpyDeviceToHost), cudaSuccess);

    double max_rel = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k)
                ref += host_dequant(xp, xsc, X.q.tensor_scale, m, k, K) *
                       host_dequant(wp, wsc, W.q.tensor_scale, n, k, K);
            double got = __half2float(y_h[(size_t)m * N + n]);
            double rel = std::abs(got - ref) / std::max(1.0, std::abs(ref));
            max_rel = std::max(max_rel, rel);
        }
    }
    EXPECT_LT(max_rel, 2e-2) << "max relative error " << max_rel;
    cudaFree(d_y);
    cudaFree(d_ws);
}

// FP32 output, more K splits: the FP16 kernel's values, and no overflow past 65504.
TEST_F(NvFP4SmallMTest, Fp32OutputMatchesFp16AndKeepsLargeSums) {
    constexpr int M = 19, N = 160, K = 2304;
    std::vector<__half> hw(static_cast<size_t>(N) * K), hx(static_cast<size_t>(M) * K);
    std::mt19937 rng(11);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : hw)
        v = __float2half(dist(rng));
    for (auto& v : hx)
        v = __float2half(dist(rng));
    void *w = nullptr, *x = nullptr, *y16 = nullptr, *y32 = nullptr, *ws = nullptr;
    ASSERT_EQ(cudaMalloc(&w, hw.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&x, hx.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&y16, static_cast<size_t>(M) * N * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&y32, static_cast<size_t>(M) * N * 4), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&ws, imp::gemm_nvfp4_smallm_multi_workspace_bytes(N)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    int64_t shape[2] = {N, K};
    imp::NvFP4Owned q;
    imp::quantize_fp16_to_nvfp4(imp::Tensor(w, imp::QType::F16, 2, shape, true), q, nullptr);
    ASSERT_TRUE(
        imp::gemm_nvfp4_smallm(q, static_cast<half*>(x), static_cast<half*>(y16), M, N, K, ws, nullptr));
    const auto f32 = [&] {
        EXPECT_TRUE(imp::gemm_nvfp4_smallm_f32(q, static_cast<half*>(x), static_cast<float*>(y32), M, N, K,
                                               ws, nullptr));
        std::vector<float> out(static_cast<size_t>(M) * N);
        EXPECT_EQ(cudaMemcpy(out.data(), y32, out.size() * 4, cudaMemcpyDeviceToHost), cudaSuccess);
        return out;
    };
    const std::vector<float> a = f32();
    std::vector<__half> b(a.size());
    ASSERT_EQ(cudaMemcpy(b.data(), y16, b.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
    q.tensor_scale *= 64.0f;  // the largest sum passes 65504 only with the second factor on x
    for (auto& v : hx)
        v = __float2half(__half2float(v) * 1024.0f);
    ASSERT_EQ(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    const std::vector<float> big = f32();
    float size = 0.0f, worst = 0.0f, worst_big = 0.0f, size_big = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        size = std::max(size, std::abs(a[i]));
        worst = std::max(worst, std::abs(a[i] - __half2float(b[i])));
        size_big = std::max(size_big, std::abs(big[i]));
        worst_big = std::max(worst_big, std::abs((big[i] / 65536.0f) - a[i]));
    }
    EXPECT_GT(size, 1.0f);
    EXPECT_LE(worst, size * 2e-3f);
    EXPECT_GT(size_big, 65504.0f);
    EXPECT_LE(worst_big, size * 2e-3f);
    for (void* p : {w, x, y16, y32, ws})
        cudaFree(p);
}

// The verify LM head: one GEMM pass above 4 rows gives the GEMV's logits and writes no row past the last.
TEST_F(NvFP4SmallMTest, HeadRowsMatchTheGemvAndStayInBounds) {
    constexpr int N = 4096, K = 2304, kMax = 35;
    std::vector<__half> hw(static_cast<size_t>(N) * K), hx(static_cast<size_t>(kMax) * K);
    std::mt19937 rng(5);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (auto& v : hw)
        v = __float2half(dist(rng));
    for (auto& v : hx)
        v = __float2half(dist(rng));
    const size_t cells = static_cast<size_t>(kMax + 1) * N;
    void *w = nullptr, *x = nullptr, *y = nullptr;
    ASSERT_EQ(cudaMalloc(&w, hw.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&x, hx.size() * 2), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&y, cells * 4), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice), cudaSuccess);
    int64_t shape[2] = {N, K};
    imp::NvFP4Owned q;
    imp::quantize_fp16_to_nvfp4(imp::Tensor(w, imp::QType::F16, 2, shape, true), q, nullptr);
    const auto run = [&](int rows, bool head) {
        const std::vector<float> guard(cells, 12345.0f);
        EXPECT_EQ(cudaMemcpy(y, guard.data(), cells * 4, cudaMemcpyHostToDevice), cudaSuccess);
        (head ? imp::nvfp4_head_rows_fp32 : imp::gemv_nvfp4_kpar_batched_fp32)(q, static_cast<half*>(x),
                                                                               static_cast<float*>(y), N, K,
                                                                               rows, nullptr);
        std::vector<float> out(cells);
        EXPECT_EQ(cudaMemcpy(out.data(), y, cells * 4, cudaMemcpyDeviceToHost), cudaSuccess);
        return out;
    };
    for (const int rows : {1, 4, 5, 8, 16, 17, 32, 35}) {
        const std::vector<float> ref = run(rows, false), got = run(rows, true);
        const size_t used = static_cast<size_t>(rows) * N;
        float size = 0.0f, worst = 0.0f;
        for (size_t i = 0; i < used; ++i) {
            size = std::max(size, std::abs(ref[i]));
            worst = std::max(worst, std::abs(ref[i] - got[i]));
        }
        EXPECT_GT(size, 1.0f);
        EXPECT_LE(worst, rows <= 4 ? 0.0f : size * 2e-3f) << rows << " rows";
        for (size_t i = used; i < cells; ++i)
            ASSERT_EQ(got[i], 12345.0f) << rows << " rows, cell " << i;
    }
    for (void* p : {w, x, y})
        cudaFree(p);
}

}  // namespace
