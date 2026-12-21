// gemv_fp8_residual_rows (GDN out-projection of 2-4 spec-verify rows, one weight pass): every row equals its
// own gemv_fp8_residual launch (the decode step's M = 1 epilogue: one rounding of dot + h) bitwise at
// M x K 2048 x 4096 (Qwen4-35B-A3B ssm_out) and 1000 x 2064. Mutant: the reference reads row 0 for the last
// row. VerifyRowsGdnScan: the BF16-state verify scan rounds the state per row like the M = 1 step.

#include "compute/gdn.h"
#include "quant/fp8_gemv_fold.h"

#include <gtest/gtest.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <vector>

namespace imp {
namespace {

bool gpu_available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

uint32_t mix(uint32_t s) {
    s ^= s >> 13;
    s *= 0x5bd1e995u;
    s ^= s >> 15;
    return s;
}

half rnd_half(uint32_t i) { return __float2half((static_cast<float>(mix(i) >> 8) / 16777216.0f) - 0.5f); }

// Rows 2..4 of the residual-rows kernel against per-row gemv_fp8_residual; returns the differing halves.
size_t diff_vs_single(int M, int K, int rows, bool mutate) {
    std::vector<uint8_t> h_w(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_w.size(); ++i) {
        uint8_t b = static_cast<uint8_t>(mix(static_cast<uint32_t>(i) * 2654435761u + 7u) >> 9);
        if ((b & 0x7F) == 0x7F)
            b &= 0xFE;  // no E4M3 NaN
        h_w[i] = b;
    }
    std::vector<float> h_s(M);
    for (int i = 0; i < M; ++i)
        h_s[i] = 1e-3f * static_cast<float>(1 + (mix(static_cast<uint32_t>(i) + 3u) % 89));
    std::vector<half> h_x(static_cast<size_t>(rows) * K), h_h(static_cast<size_t>(rows) * M);
    for (size_t i = 0; i < h_x.size(); ++i)
        h_x[i] = rnd_half(static_cast<uint32_t>(i) + 101u);
    for (size_t i = 0; i < h_h.size(); ++i)
        h_h[i] = rnd_half(static_cast<uint32_t>(i) + 7001u);

    uint8_t* d_w = nullptr;
    float* d_s = nullptr;
    half *d_x = nullptr, *d_rows = nullptr, *d_ref = nullptr;
    EXPECT_EQ(cudaMalloc(&d_w, h_w.size()), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_s, M * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_x, h_x.size() * sizeof(half)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_rows, h_h.size() * sizeof(half)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_ref, h_h.size() * sizeof(half)), cudaSuccess);
    cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s, h_s.data(), M * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rows, h_h.data(), h_h.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ref, h_h.data(), h_h.size() * sizeof(half), cudaMemcpyHostToDevice);

    for (int r = 0; r < rows; ++r) {
        const int xr = (mutate && r == rows - 1) ? 0 : r;
        gemv_fp8_residual(d_w, 1.0f, d_s, d_x + (static_cast<int64_t>(xr) * K),
                          d_ref + (static_cast<int64_t>(r) * M), M, K, NvFP4NormFoldOut{}, nullptr);
    }
    EXPECT_TRUE(gemv_fp8_residual_rows(d_w, 1.0f, d_s, d_x, d_rows, M, K, rows, nullptr));
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    std::vector<uint16_t> a(h_h.size()), b(h_h.size());
    cudaMemcpy(a.data(), d_rows, a.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(b.data(), d_ref, b.size() * 2, cudaMemcpyDeviceToHost);
    size_t diff = 0;
    for (size_t i = 0; i < a.size(); ++i)
        diff += a[i] != b[i];
    cudaFree(d_w);
    cudaFree(d_s);
    cudaFree(d_x);
    cudaFree(d_rows);
    cudaFree(d_ref);
    return diff;
}

struct Case {
    int M, K;
};

class VerifyRowsGdnOut : public ::testing::TestWithParam<Case> {
protected:
    void SetUp() override {
        if (!gpu_available())
            GTEST_SKIP() << "no GPU";
    }
};

TEST_P(VerifyRowsGdnOut, EveryRowEqualsTheM1ResidualGemvBitwise) {
    const Case c = GetParam();
    for (int rows = 2; rows <= 4; ++rows)
        EXPECT_EQ(diff_vs_single(c.M, c.K, rows, false), 0u)
            << "M=" << c.M << " K=" << c.K << " rows=" << rows;
}

TEST_P(VerifyRowsGdnOut, MutantShiftedRowDiffers) {
    const Case c = GetParam();
    EXPECT_GT(diff_vs_single(c.M, c.K, 3, true), 0u);
}

INSTANTIATE_TEST_SUITE_P(Shapes, VerifyRowsGdnOut, ::testing::Values(Case{2048, 4096}, Case{1000, 2064}));

TEST(VerifyRowsGdnOutRange, RefusesOneAndFiveRows) {
    EXPECT_FALSE(gemv_fp8_residual_rows(nullptr, 1.0f, nullptr, nullptr, nullptr, 8, 16, 1, nullptr));
    EXPECT_FALSE(gemv_fp8_residual_rows(nullptr, 1.0f, nullptr, nullptr, nullptr, 8, 16, 5, nullptr));
}

// BF16-state GDN scan of 4 verify rows (h_snap set) against 4 M = 1 scans that store and reload the state:
// y of every row and the committed state bitwise equal. A 4-row prompt scan (no h_snap, BF16 only at the
// end) differs, so the rows-rounding is what the test sees. Qwen4-35B-A3B head shape 128 x 128.
struct ScanRun {
    std::vector<half> y;
    std::vector<__nv_bfloat16> h;
};

ScanRun gdn_bf16_scan(int rows, int per_call, bool snap) {
    constexpr int kH = 4, kG = 2, kD = 128;
    const int conv_ch = (2 * kG * kD) + (kH * kD);
    const size_t h_elems = static_cast<size_t>(kH) * kD * kD;
    std::vector<float> conv(static_cast<size_t>(rows) * conv_ch);
    std::vector<half> a(static_cast<size_t>(rows) * kH), b(a.size());
    std::vector<__nv_bfloat16> h0(h_elems);
    for (size_t i = 0; i < conv.size(); ++i)
        conv[i] = 2.0f * __half2float(rnd_half(static_cast<uint32_t>(i) + 7u));
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = rnd_half(static_cast<uint32_t>(i) + 1000003u);
        b[i] = rnd_half(static_cast<uint32_t>(i) + 2000003u);
    }
    for (size_t i = 0; i < h_elems; ++i)
        h0[i] = __float2bfloat16(__half2float(rnd_half(static_cast<uint32_t>(i) + 3000017u)));
    const std::vector<float> a_log(kH, -1.0f), dt_b(kH, 0.5f);
    float *d_conv, *d_alog, *d_dtb;
    half *d_a, *d_b, *d_y;
    __nv_bfloat16 *d_h, *d_snap;
    int* d_snap_n;
    const int one = 1;
    cudaMalloc(&d_conv, conv.size() * sizeof(float));
    cudaMalloc(&d_alog, kH * sizeof(float));
    cudaMalloc(&d_dtb, kH * sizeof(float));
    cudaMalloc(&d_a, a.size() * sizeof(half));
    cudaMalloc(&d_b, b.size() * sizeof(half));
    cudaMalloc(&d_y, static_cast<size_t>(rows) * kH * kD * sizeof(half));
    cudaMalloc(&d_h, h_elems * sizeof(__nv_bfloat16));
    cudaMalloc(&d_snap, h_elems * sizeof(__nv_bfloat16));
    cudaMalloc(&d_snap_n, sizeof(int));
    cudaMemcpy(d_conv, conv.data(), conv.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_alog, a_log.data(), kH * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_dtb, dt_b.data(), kH * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, a.data(), a.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, b.data(), b.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_h, h0.data(), h_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_snap_n, &one, sizeof(int), cudaMemcpyHostToDevice);
    for (int r0 = 0; r0 < rows; r0 += per_call)
        gdn_scan_fused_bf16({.conv_f32 = d_conv + (static_cast<size_t>(r0) * conv_ch),
                             .conv_channels = conv_ch,
                             .alpha = d_a + (static_cast<size_t>(r0) * kH),
                             .beta = d_b + (static_cast<size_t>(r0) * kH),
                             .A_log = d_alog,
                             .dt_bias = d_dtb,
                             .h_state = d_h,
                             .y = d_y + (static_cast<size_t>(r0) * kH * kD),
                             .n_tokens = per_call,
                             .n_heads = kH,
                             .head_dim_ssm = kD,
                             .state_size = kD,
                             .n_groups = kG,
                             .stream = nullptr,
                             .grouped_layout = 1,
                             .d_real_n = nullptr,
                             .h_snap = snap ? d_snap : nullptr,
                             .d_snap_n = snap ? d_snap_n : nullptr});
    ScanRun out{std::vector<half>(static_cast<size_t>(rows) * kH * kD), std::vector<__nv_bfloat16>(h_elems)};
    cudaMemcpy(out.y.data(), d_y, out.y.size() * sizeof(half), cudaMemcpyDeviceToHost);
    cudaMemcpy(out.h.data(), d_h, h_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    for (void* p : {static_cast<void*>(d_conv), static_cast<void*>(d_alog), static_cast<void*>(d_dtb),
                    static_cast<void*>(d_a), static_cast<void*>(d_b), static_cast<void*>(d_y),
                    static_cast<void*>(d_h), static_cast<void*>(d_snap), static_cast<void*>(d_snap_n)})
        cudaFree(p);
    return out;
}

TEST(VerifyRowsGdnScan, Bf16StateRowsEqualTheM1StepsBitwise) {
    if (!gpu_available())
        GTEST_SKIP() << "no CUDA device";
    const ScanRun step = gdn_bf16_scan(4, 1, false);
    const ScanRun verify = gdn_bf16_scan(4, 4, true);
    const ScanRun prompt = gdn_bf16_scan(4, 4, false);
    ASSERT_EQ(cudaGetLastError(), cudaSuccess);
    EXPECT_EQ(memcmp(verify.y.data(), step.y.data(), step.y.size() * sizeof(half)), 0)
        << "verify y != step y";
    EXPECT_EQ(memcmp(verify.h.data(), step.h.data(), step.h.size() * sizeof(__nv_bfloat16)), 0)
        << "verify state != step state";
    EXPECT_NE(memcmp(prompt.y.data(), step.y.data(), step.y.size() * sizeof(half)), 0)
        << "a prompt scan matched the steps: the test cannot see the per-row rounding";
}

}  // namespace
}  // namespace imp
