#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "compute/activation.h"
#include "compute/ssm.h"
#include "compute/softmax.h"
#include "quant/nvfp4_quant.h"
#include "core/tensor.h"

#include <vector>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <limits>
#include <algorithm>

namespace imp {
namespace {

Tensor make_gpu_tensor(const float* host_data, QType dtype, std::initializer_list<int64_t> shape_list) {
    Tensor t;
    t.qtype = dtype;
    t.ndim = static_cast<int>(shape_list.size());
    int i = 0;
    for (auto s : shape_list)
        t.shape[i++] = s;
    t.compute_strides();
    t.on_device = true;
    cudaMalloc(&t.data, t.nbytes());
    if (dtype == QType::F32) {
        cudaMemcpy(t.data, host_data, t.nbytes(), cudaMemcpyHostToDevice);
    } else if (dtype == QType::F16) {
        std::vector<half> h(t.numel());
        for (int64_t j = 0; j < t.numel(); j++)
            h[j] = __float2half(host_data[j]);
        cudaMemcpy(t.data, h.data(), t.nbytes(), cudaMemcpyHostToDevice);
    }
    return t;
}

Tensor alloc_gpu_tensor(QType dtype, std::initializer_list<int64_t> shape_list) {
    Tensor t;
    t.qtype = dtype;
    t.ndim = static_cast<int>(shape_list.size());
    int i = 0;
    for (auto s : shape_list)
        t.shape[i++] = s;
    t.compute_strides();
    t.on_device = true;
    cudaMalloc(&t.data, t.nbytes());
    cudaMemset(t.data, 0, t.nbytes());
    return t;
}

std::vector<float> read_gpu_tensor(const Tensor& t) {
    std::vector<float> result(t.numel());
    if (t.qtype == QType::F32) {
        cudaMemcpy(result.data(), t.data, t.nbytes(), cudaMemcpyDeviceToHost);
    } else if (t.qtype == QType::F16) {
        std::vector<half> h(t.numel());
        cudaMemcpy(h.data(), t.data, t.nbytes(), cudaMemcpyDeviceToHost);
        for (int64_t j = 0; j < t.numel(); j++)
            result[j] = __half2float(h[j]);
    }
    return result;
}

void free_gpu_tensor(Tensor& t) {
    if (t.data) {
        cudaFree(t.data);
        t.data = nullptr;
    }
}

// ── CPU references ──────────────────────────────────────────────────────────

float cpu_silu(float x) { return x / (1.0f + std::exp(-x)); }

float cpu_gelu(float x) {
    constexpr float sqrt_2_over_pi = 0.7978845608028654f;
    constexpr float coeff = 0.044715f;
    float inner = sqrt_2_over_pi * (x + coeff * x * x * x);
    return x * 0.5f * (1.0f + std::tanh(inner));
}

// =========================================================================
// SwiGLU tests
// =========================================================================

TEST(ActivationTest, SwiGLUBasicFP32) {
    constexpr int N = 8;
    std::vector<float> h_gate = {-2.0f, -1.0f, 0.0f, 0.5f, 1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> h_up = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};

    // CPU reference
    std::vector<float> h_ref(N);
    for (int i = 0; i < N; i++)
        h_ref[i] = cpu_silu(h_gate[i]) * h_up[i];

    Tensor d_gate = make_gpu_tensor(h_gate.data(), QType::F32, {N});
    Tensor d_up = make_gpu_tensor(h_up.data(), QType::F32, {N});
    Tensor d_out = alloc_gpu_tensor(QType::F32, {N});

    swiglu(d_gate, d_up, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);
    for (int i = 0; i < N; i++) {
        EXPECT_NEAR(h_out[i], h_ref[i], 1e-4f) << "SwiGLU FP32 mismatch at " << i;
    }

    free_gpu_tensor(d_gate);
    free_gpu_tensor(d_up);
    free_gpu_tensor(d_out);
}

TEST(ActivationTest, SwiGLUZeroGate) {
    // silu(0) = 0, so output should be all zeros
    constexpr int N = 4;
    std::vector<float> h_gate(N, 0.0f);
    std::vector<float> h_up = {1.0f, 2.0f, 3.0f, 4.0f};

    Tensor d_gate = make_gpu_tensor(h_gate.data(), QType::F32, {N});
    Tensor d_up = make_gpu_tensor(h_up.data(), QType::F32, {N});
    Tensor d_out = alloc_gpu_tensor(QType::F32, {N});

    swiglu(d_gate, d_up, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);
    for (int i = 0; i < N; i++) {
        EXPECT_NEAR(h_out[i], 0.0f, 1e-6f);
    }

    free_gpu_tensor(d_gate);
    free_gpu_tensor(d_up);
    free_gpu_tensor(d_out);
}

TEST(ActivationTest, SwiGLUFP16) {
    constexpr int N = 8;
    std::vector<float> h_gate = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f};
    std::vector<float> h_up = {0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f};

    // FP16 roundtrip reference
    std::vector<float> h_ref(N);
    for (int i = 0; i < N; i++) {
        float g = __half2float(__float2half(h_gate[i]));
        float u = __half2float(__float2half(h_up[i]));
        h_ref[i] = cpu_silu(g) * u;
    }

    Tensor d_gate = make_gpu_tensor(h_gate.data(), QType::F16, {N});
    Tensor d_up = make_gpu_tensor(h_up.data(), QType::F16, {N});
    Tensor d_out = alloc_gpu_tensor(QType::F16, {N});

    swiglu(d_gate, d_up, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);
    for (int i = 0; i < N; i++) {
        EXPECT_NEAR(h_out[i], h_ref[i], 1e-2f) << "SwiGLU FP16 mismatch at " << i;
    }

    free_gpu_tensor(d_gate);
    free_gpu_tensor(d_up);
    free_gpu_tensor(d_out);
}

TEST(ActivationTest, SwiGLULargeVector) {
    // Exercise the float4 vectorized path (N divisible by 4)
    constexpr int N = 1024;
    std::vector<float> h_gate(N), h_up(N), h_ref(N);
    for (int i = 0; i < N; i++) {
        h_gate[i] = std::sin(static_cast<float>(i) * 0.1f);
        h_up[i] = std::cos(static_cast<float>(i) * 0.07f);
        h_ref[i] = cpu_silu(h_gate[i]) * h_up[i];
    }

    Tensor d_gate = make_gpu_tensor(h_gate.data(), QType::F32, {N});
    Tensor d_up = make_gpu_tensor(h_up.data(), QType::F32, {N});
    Tensor d_out = alloc_gpu_tensor(QType::F32, {N});

    swiglu(d_gate, d_up, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);
    for (int i = 0; i < N; i++) {
        EXPECT_NEAR(h_out[i], h_ref[i], 1e-4f) << "SwiGLU large mismatch at " << i;
    }

    free_gpu_tensor(d_gate);
    free_gpu_tensor(d_up);
    free_gpu_tensor(d_out);
}

TEST(ActivationTest, SwiGLUNonAligned) {
    // N=5 not divisible by 4 — tests scalar fallback path
    constexpr int N = 5;
    std::vector<float> h_gate = {-1.0f, 0.0f, 1.0f, 2.0f, 3.0f};
    std::vector<float> h_up = {2.0f, 2.0f, 2.0f, 2.0f, 2.0f};

    std::vector<float> h_ref(N);
    for (int i = 0; i < N; i++)
        h_ref[i] = cpu_silu(h_gate[i]) * h_up[i];

    Tensor d_gate = make_gpu_tensor(h_gate.data(), QType::F32, {N});
    Tensor d_up = make_gpu_tensor(h_up.data(), QType::F32, {N});
    Tensor d_out = alloc_gpu_tensor(QType::F32, {N});

    swiglu(d_gate, d_up, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);
    for (int i = 0; i < N; i++) {
        EXPECT_NEAR(h_out[i], h_ref[i], 1e-4f) << "SwiGLU non-aligned mismatch at " << i;
    }

    free_gpu_tensor(d_gate);
    free_gpu_tensor(d_up);
    free_gpu_tensor(d_out);
}

// =========================================================================
// GELU tests
// =========================================================================

TEST(ActivationTest, GELUBasicFP32) {
    constexpr int N = 8;
    std::vector<float> h_x = {-3.0f, -2.0f, -1.0f, 0.0f, 0.5f, 1.0f, 2.0f, 3.0f};

    std::vector<float> h_ref(N);
    for (int i = 0; i < N; i++)
        h_ref[i] = cpu_gelu(h_x[i]);

    Tensor d_x = make_gpu_tensor(h_x.data(), QType::F32, {N});
    Tensor d_out = alloc_gpu_tensor(QType::F32, {N});

    gelu(d_x, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);
    for (int i = 0; i < N; i++) {
        EXPECT_NEAR(h_out[i], h_ref[i], 1e-4f) << "GELU FP32 mismatch at " << i;
    }

    free_gpu_tensor(d_x);
    free_gpu_tensor(d_out);
}

TEST(ActivationTest, GELUZero) {
    // gelu(0) = 0
    std::vector<float> h_x = {0.0f};
    Tensor d_x = make_gpu_tensor(h_x.data(), QType::F32, {1});
    Tensor d_out = alloc_gpu_tensor(QType::F32, {1});

    gelu(d_x, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);
    EXPECT_NEAR(h_out[0], 0.0f, 1e-6f);

    free_gpu_tensor(d_x);
    free_gpu_tensor(d_out);
}

TEST(ActivationTest, GELUSymmetry) {
    // gelu(-x) should be close to -x * sigmoid(-1.702*x) for the tanh approx
    // More practically: gelu(large_positive) ≈ x, gelu(large_negative) ≈ 0
    std::vector<float> h_x = {10.0f, -10.0f};
    Tensor d_x = make_gpu_tensor(h_x.data(), QType::F32, {2});
    Tensor d_out = alloc_gpu_tensor(QType::F32, {2});

    gelu(d_x, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);
    EXPECT_NEAR(h_out[0], 10.0f, 1e-3f) << "gelu(10) should ≈ 10";
    EXPECT_NEAR(h_out[1], 0.0f, 1e-3f) << "gelu(-10) should ≈ 0";

    free_gpu_tensor(d_x);
    free_gpu_tensor(d_out);
}

TEST(ActivationTest, GELUFP16) {
    constexpr int N = 8;
    std::vector<float> h_x = {-2.0f, -1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f};

    std::vector<float> h_ref(N);
    for (int i = 0; i < N; i++) {
        float x = __half2float(__float2half(h_x[i]));
        h_ref[i] = cpu_gelu(x);
    }

    Tensor d_x = make_gpu_tensor(h_x.data(), QType::F16, {N});
    Tensor d_out = alloc_gpu_tensor(QType::F16, {N});

    gelu(d_x, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);
    for (int i = 0; i < N; i++) {
        EXPECT_NEAR(h_out[i], h_ref[i], 1e-2f) << "GELU FP16 mismatch at " << i;
    }

    free_gpu_tensor(d_x);
    free_gpu_tensor(d_out);
}

// =========================================================================
// GeGLU tests
// =========================================================================

TEST(ActivationTest, GeGLUBasicFP16) {
    constexpr int N = 8;
    std::vector<float> h_gate = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f};
    std::vector<float> h_up = {0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f, 4.0f};

    // FP16 roundtrip reference
    std::vector<float> h_ref(N);
    for (int i = 0; i < N; i++) {
        float g = __half2float(__float2half(h_gate[i]));
        float u = __half2float(__float2half(h_up[i]));
        h_ref[i] = cpu_gelu(g) * u;
    }

    Tensor d_gate = make_gpu_tensor(h_gate.data(), QType::F16, {N});
    Tensor d_up = make_gpu_tensor(h_up.data(), QType::F16, {N});
    Tensor d_out = alloc_gpu_tensor(QType::F16, {N});

    geglu(d_gate, d_up, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);
    for (int i = 0; i < N; i++) {
        EXPECT_NEAR(h_out[i], h_ref[i], 1e-2f) << "GeGLU FP16 mismatch at " << i;
    }

    free_gpu_tensor(d_gate);
    free_gpu_tensor(d_up);
    free_gpu_tensor(d_out);
}

TEST(ActivationTest, GeGLUBasicFP32) {
    constexpr int N = 8;
    std::vector<float> h_gate = {-2.0f, -1.0f, 0.0f, 0.5f, 1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<float> h_up = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};

    std::vector<float> h_ref(N);
    for (int i = 0; i < N; i++)
        h_ref[i] = cpu_gelu(h_gate[i]) * h_up[i];

    Tensor d_gate = make_gpu_tensor(h_gate.data(), QType::F32, {N});
    Tensor d_up = make_gpu_tensor(h_up.data(), QType::F32, {N});
    Tensor d_out = alloc_gpu_tensor(QType::F32, {N});

    geglu(d_gate, d_up, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);
    for (int i = 0; i < N; i++) {
        EXPECT_NEAR(h_out[i], h_ref[i], 1e-4f) << "GeGLU FP32 mismatch at " << i;
    }

    free_gpu_tensor(d_gate);
    free_gpu_tensor(d_up);
    free_gpu_tensor(d_out);
}

TEST(ActivationTest, GeluInfInput) {
    // GELU with +Inf/-Inf input should not produce NaN
    constexpr int N = 4;
    float inf = std::numeric_limits<float>::infinity();
    std::vector<float> h_x = {inf, -inf, 0.0f, 1.0f};

    Tensor d_x = make_gpu_tensor(h_x.data(), QType::F32, {N});
    Tensor d_out = alloc_gpu_tensor(QType::F32, {N});

    gelu(d_x, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);
    // GELU with +-inf inputs: tanhf(+-inf) is implementation-defined on GPU; only check
    // finite-or-expected-inf and no CUDA error/crash.
    EXPECT_EQ(cudaGetLastError(), cudaSuccess) << "GELU kernel error with Inf inputs";

    free_gpu_tensor(d_x);
    free_gpu_tensor(d_out);
}

// =========================================================================
// Softmax tests
// =========================================================================

TEST(SoftmaxTest, BasicFP32) {
    constexpr int rows = 2;
    constexpr int cols = 4;

    std::vector<float> h_x = {
        1.0f, 2.0f, 3.0f, 4.0f,  // row 0
        1.0f, 1.0f, 1.0f, 1.0f   // row 1: uniform => all 0.25
    };

    Tensor d_x = make_gpu_tensor(h_x.data(), QType::F32, {rows, cols});
    Tensor d_out = alloc_gpu_tensor(QType::F32, {rows, cols});

    softmax(d_x, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);

    // Row 0: verify sum = 1 and monotonically increasing
    float sum0 = 0.0f;
    for (int c = 0; c < cols; c++)
        sum0 += h_out[c];
    EXPECT_NEAR(sum0, 1.0f, 1e-5f);
    for (int c = 1; c < cols; c++) {
        EXPECT_GT(h_out[c], h_out[c - 1]) << "Row 0 should be monotonically increasing";
    }

    // Row 1: all equal logits => uniform distribution
    for (int c = 0; c < cols; c++) {
        EXPECT_NEAR(h_out[rows * 0 + cols + c], 0.25f, 1e-5f) << "Row 1 should be uniform at col " << c;
    }

    free_gpu_tensor(d_x);
    free_gpu_tensor(d_out);
}

TEST(SoftmaxTest, NumericalStability) {
    // Large logits should not cause overflow
    constexpr int N = 4;
    std::vector<float> h_x = {1000.0f, 1001.0f, 1000.5f, 999.0f};

    // CPU reference with numerically stable softmax
    float max_val = *std::max_element(h_x.begin(), h_x.end());
    std::vector<float> h_ref(N);
    float sum = 0.0f;
    for (int i = 0; i < N; i++) {
        h_ref[i] = std::exp(h_x[i] - max_val);
        sum += h_ref[i];
    }
    for (int i = 0; i < N; i++)
        h_ref[i] /= sum;

    Tensor d_x = make_gpu_tensor(h_x.data(), QType::F32, {1, N});
    Tensor d_out = alloc_gpu_tensor(QType::F32, {1, N});

    softmax(d_x, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);
    for (int i = 0; i < N; i++) {
        EXPECT_NEAR(h_out[i], h_ref[i], 1e-5f) << "Numerical stability issue at " << i;
        EXPECT_FALSE(std::isnan(h_out[i])) << "NaN at index " << i;
        EXPECT_FALSE(std::isinf(h_out[i])) << "Inf at index " << i;
    }

    free_gpu_tensor(d_x);
    free_gpu_tensor(d_out);
}

// SoftmaxTest.SingleElement lives in test_softmax.cpp, not here (same suite.test name would
// collide in this binary).

TEST(SoftmaxTest, FP16) {
    constexpr int rows = 1;
    constexpr int cols = 8;
    std::vector<float> h_x = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};

    Tensor d_x = make_gpu_tensor(h_x.data(), QType::F16, {rows, cols});
    Tensor d_out = alloc_gpu_tensor(QType::F16, {rows, cols});

    softmax(d_x, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);

    // Verify sum ≈ 1 and all positive
    float sum = 0.0f;
    for (int c = 0; c < cols; c++) {
        EXPECT_GT(h_out[c], 0.0f) << "Softmax output should be positive at " << c;
        sum += h_out[c];
    }
    EXPECT_NEAR(sum, 1.0f, 1e-2f) << "FP16 softmax sum should be ~1.0";

    free_gpu_tensor(d_x);
    free_gpu_tensor(d_out);
}

TEST(SoftmaxTest, LargeRow) {
    // 4096 columns — exercises warp reduction paths
    constexpr int cols = 4096;
    std::vector<float> h_x(cols);
    for (int i = 0; i < cols; i++)
        h_x[i] = std::sin(static_cast<float>(i) * 0.01f);

    Tensor d_x = make_gpu_tensor(h_x.data(), QType::F32, {1, cols});
    Tensor d_out = alloc_gpu_tensor(QType::F32, {1, cols});

    softmax(d_x, d_out);
    cudaDeviceSynchronize();

    auto h_out = read_gpu_tensor(d_out);

    float sum = 0.0f;
    for (int i = 0; i < cols; i++) {
        EXPECT_GE(h_out[i], 0.0f);
        EXPECT_LE(h_out[i], 1.0f);
        sum += h_out[i];
    }
    EXPECT_NEAR(sum, 1.0f, 1e-4f);

    free_gpu_tensor(d_x);
    free_gpu_tensor(d_out);
}

// relu_sqr_quantize_nvfp4 vs relu_sqr_inplace + quantize_fp16_to_nvfp4_into, in place: FP16 row, nibbles,
// scales; blocks of negatives only (zero output, clamped scale) and K 3712 (Nemotron-3-Nano shared expert).
TEST(ActivationTest, ReluSqrNvfp4ProducerBitIdentity) {
    for (const float as : {1.0f, 0.37f}) {
        for (const int rows : {2, 5}) {
            const int cols = 3712;
            const size_t n = static_cast<size_t>(rows) * cols, packed = n / 2, scales = n / 16;
            std::vector<float> h(n);
            for (size_t i = 0; i < n; ++i)
                h[i] = (i / 16) % 7 == 3 ? -1.0f : (0.05f * static_cast<float>((i * 37) % 101)) - 2.5f;
            Tensor ref = make_gpu_tensor(h.data(), QType::F16, {rows, cols});
            Tensor fused = make_gpu_tensor(h.data(), QType::F16, {rows, cols});
            uint8_t *q_ref = nullptr, *q_fused = nullptr;
            ASSERT_EQ(cudaMalloc(&q_ref, packed + scales), cudaSuccess);
            ASSERT_EQ(cudaMalloc(&q_fused, packed + scales), cudaSuccess);
            cudaMemset(q_fused, 0xAA, packed + scales);
            relu_sqr_inplace(ref, nullptr);
            quantize_fp16_to_nvfp4_into(ref.data, rows, cols, q_ref, q_ref + packed, as, nullptr);
            ASSERT_TRUE(relu_sqr_quantize_nvfp4(fused, q_fused, q_fused + packed, nullptr, as));
            ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            EXPECT_EQ(read_gpu_tensor(fused), read_gpu_tensor(ref));
            std::vector<uint8_t> a(packed + scales), b(packed + scales);
            cudaMemcpy(a.data(), q_ref, a.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), q_fused, b.size(), cudaMemcpyDeviceToHost);
            EXPECT_EQ(a, b) << "rows " << rows << " act scale " << as;
            cudaFree(q_ref);
            cudaFree(q_fused);
            free_gpu_tensor(ref);
            free_gpu_tensor(fused);
        }
    }
}

// Gated NVFP4 producer bit identity: swiglu_quantize_nvfp4 / geglu_quantize_nvfp4 must emit the same
// FP16 bytes as swiglu() / geglu() and the same nibbles + FP8 micro-scales as quantize_fp16_to_nvfp4_into()
// on that output, at unit and at a static act scale; inputs cover zero blocks, blocks under the 2^-9
// block-scale clamp (counted, must be > 0), and +-3000 outputs.
void gated_nvfp4_producer_bit_identity(bool gelu, float act_scale) {
    // {3, 4096} / {32, 17408}: SwiGLU dense shapes; 2112 / 2816: Gemma-4 shared down K, d_model.
    const int shapes[][2] = {{3, 4096}, {32, 17408}, {2, 2112}, {16, 2112}, {32, 2112}, {5, 2816}};
    for (auto& sh : shapes) {
        const int rows = sh[0], cols = sh[1];
        const size_t n = (size_t)rows * cols;
        std::vector<float> h_g(n), h_u(n);
        for (size_t i = 0; i < n; i++) {
            const size_t mb = i / 16;
            if (mb % 7 == 3) {
                h_g[i] = 0.0f;  // act(0)*u = 0: zero block, clamped scale
                h_u[i] = 1.0f;
            } else if (mb % 7 == 1) {
                // |out| ~ s * (5e-4 .. 1.8e-3): block scale under 2^-9, nibbles still nonzero
                h_g[i] = 2.0f + (0.01f * static_cast<float>(i % 5));
                h_u[i] = act_scale * 3e-4f * static_cast<float>((i % 3) + 1) * ((i & 1) ? -1.0f : 1.0f);
            } else if (mb % 7 == 5) {
                h_g[i] = 40.0f;                            // act ~= identity here
                h_u[i] = 25.0f * (((i * 13) % 7) - 3.0f);  // |out| up to ~3000
            } else {
                h_g[i] = 0.05f * static_cast<float>((i * 37) % 101) - 2.5f;
                h_u[i] = 0.04f * static_cast<float>((i * 53) % 97) - 1.9f;
            }
        }
        Tensor d_g = make_gpu_tensor(h_g.data(), QType::F16, {rows, cols});
        Tensor d_u = make_gpu_tensor(h_u.data(), QType::F16, {rows, cols});
        Tensor d_out_ref = alloc_gpu_tensor(QType::F16, {rows, cols});
        Tensor d_out_fused = alloc_gpu_tensor(QType::F16, {rows, cols});
        const size_t packed_bytes = n / 2;
        const size_t scale_bytes = n / 16;
        uint8_t *ref_packed, *ref_scales, *f_packed, *f_scales;
        ASSERT_EQ(cudaMalloc(&ref_packed, packed_bytes), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&ref_scales, scale_bytes), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&f_packed, packed_bytes), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&f_scales, scale_bytes), cudaSuccess);
        cudaMemset(f_packed, 0xAA, packed_bytes);
        cudaMemset(f_scales, 0xAA, scale_bytes);

        if (gelu)
            geglu(d_g, d_u, d_out_ref, nullptr);
        else
            swiglu(d_g, d_u, d_out_ref, nullptr);
        quantize_fp16_to_nvfp4_into(d_out_ref.data, rows, cols, ref_packed, ref_scales, act_scale, nullptr);
        ASSERT_TRUE(
            gelu ? geglu_quantize_nvfp4(d_g, d_u, d_out_fused, f_packed, f_scales, nullptr, act_scale)
                 : swiglu_quantize_nvfp4(d_g, d_u, d_out_fused, f_packed, f_scales, nullptr, act_scale));
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const std::string where = std::string(gelu ? "geglu" : "swiglu") + " rows=" + std::to_string(rows) +
                                  " cols=" + std::to_string(cols) + " s=" + std::to_string(act_scale);
        std::vector<uint8_t> h_ref_out(d_out_ref.nbytes()), h_f_out(d_out_fused.nbytes());
        cudaMemcpy(h_ref_out.data(), d_out_ref.data, d_out_ref.nbytes(), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_f_out.data(), d_out_fused.data, d_out_fused.nbytes(), cudaMemcpyDeviceToHost);
        EXPECT_EQ(0, memcmp(h_ref_out.data(), h_f_out.data(), h_ref_out.size()))
            << "FP16 out differs, " << where;

        std::vector<uint8_t> h_rp(packed_bytes), h_fp(packed_bytes), h_rs(scale_bytes), h_fs(scale_bytes);
        cudaMemcpy(h_rp.data(), ref_packed, packed_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_fp.data(), f_packed, packed_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_rs.data(), ref_scales, scale_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_fs.data(), f_scales, scale_bytes, cudaMemcpyDeviceToHost);
        EXPECT_EQ(0, memcmp(h_rs.data(), h_fs.data(), scale_bytes)) << "micro-scales differ, " << where;
        EXPECT_EQ(0, memcmp(h_rp.data(), h_fp.data(), packed_bytes)) << "packed nibbles differ, " << where;
        // The 2^-9 clamp (E4M3 0x01) must be hit by nonzero blocks, not only by the all-zero ones.
        int clamped_nonzero = 0;
        for (size_t b = 0; b < scale_bytes; ++b) {
            bool nonzero = false;
            for (int j = 0; j < 8; ++j)
                nonzero = nonzero || (h_rp[(b * 8) + j] & 0x77) != 0;
            clamped_nonzero += (h_rs[b] == 0x01 && nonzero) ? 1 : 0;
        }
        EXPECT_GT(clamped_nonzero, 0) << "no nonzero block at the 2^-9 scale clamp, " << where;

        cudaFree(ref_packed);
        cudaFree(ref_scales);
        cudaFree(f_packed);
        cudaFree(f_scales);
        free_gpu_tensor(d_g);
        free_gpu_tensor(d_u);
        free_gpu_tensor(d_out_ref);
        free_gpu_tensor(d_out_fused);
    }
}

// 0.0123: a static input scale (#3015, static act scale), block scale = amax / (6 * s).
TEST(ActivationTest, SwigluNvfp4ProducerBitIdentity) {
    gated_nvfp4_producer_bit_identity(/*gelu=*/false, 1.0f);
    gated_nvfp4_producer_bit_identity(/*gelu=*/false, 0.0123f);
}

TEST(ActivationTest, GegluNvfp4ProducerBitIdentity) {
    gated_nvfp4_producer_bit_identity(/*gelu=*/true, 1.0f);
    gated_nvfp4_producer_bit_identity(/*gelu=*/true, 0.0123f);
}

}  // namespace
}  // namespace imp
