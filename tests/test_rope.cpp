#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "core/tensor.h"
#include "compute/rope.h"
#include "compute/mtp_forward.h"
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdlib>
#include <numeric>

namespace imp {
namespace {

// ---------------------------------------------------------------------------
// CUDA helpers
// ---------------------------------------------------------------------------

#define CUDA_CHECK(call)                                                          \
    do {                                                                          \
        cudaError_t err = (call);                                                 \
        ASSERT_EQ(err, cudaSuccess) << "CUDA error: " << cudaGetErrorString(err); \
    } while (0)

// Allocate device memory and copy host data to it.  Returns device pointer.
template <typename T>
T* to_device(const T* host, size_t count) {
    T* dev = nullptr;
    cudaMalloc(&dev, count * sizeof(T));
    cudaMemcpy(dev, host, count * sizeof(T), cudaMemcpyHostToDevice);
    return dev;
}

// Copy device data back to a host vector.
template <typename T>
std::vector<T> to_host(const T* dev, size_t count) {
    std::vector<T> host(count);
    cudaMemcpy(host.data(), dev, count * sizeof(T), cudaMemcpyDeviceToHost);
    return host;
}

// Build a contiguous 4-D Tensor descriptor on the device.
Tensor make_device_tensor(void* dev_ptr, QType dtype, int64_t d0, int64_t d1, int64_t d2, int64_t d3) {
    int64_t shape[4] = {d0, d1, d2, d3};
    return Tensor(dev_ptr, dtype, 4, shape, /*on_device=*/true);
}

// ---------------------------------------------------------------------------
// CPU reference for RoPE (operates on FP32 arrays)
// ---------------------------------------------------------------------------
void cpu_rope(float* q, float* k, const int* positions, int batch, int seq_len, int n_heads, int n_kv_heads,
              int head_dim, float theta, float scaling) {
    for (int b = 0; b < batch; b++) {
        for (int s = 0; s < seq_len; s++) {
            int pos = positions[b * seq_len + s];
            // --- Q heads ---
            for (int h = 0; h < n_heads; h++) {
                float* qh = q + (((int64_t)b * seq_len + s) * n_heads + h) * head_dim;
                for (int i = 0; i < head_dim / 2; i++) {
                    float freq = 1.0f / (powf(theta, (2.0f * i) / head_dim) * scaling);
                    float angle = pos * freq;
                    float cos_a = cosf(angle);
                    float sin_a = sinf(angle);
                    float q0 = qh[2 * i];
                    float q1 = qh[2 * i + 1];
                    qh[2 * i] = q0 * cos_a - q1 * sin_a;
                    qh[2 * i + 1] = q0 * sin_a + q1 * cos_a;
                }
            }
            // --- K heads ---
            for (int h = 0; h < n_kv_heads; h++) {
                float* kh = k + (((int64_t)b * seq_len + s) * n_kv_heads + h) * head_dim;
                for (int i = 0; i < head_dim / 2; i++) {
                    float freq = 1.0f / (powf(theta, (2.0f * i) / head_dim) * scaling);
                    float angle = pos * freq;
                    float cos_a = cosf(angle);
                    float sin_a = sinf(angle);
                    float k0 = kh[2 * i];
                    float k1 = kh[2 * i + 1];
                    kh[2 * i] = k0 * cos_a - k1 * sin_a;
                    kh[2 * i + 1] = k0 * sin_a + k1 * cos_a;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Deterministic pseudo-random fill (no external dependencies)
// ---------------------------------------------------------------------------
void fill_linear(std::vector<float>& v) {
    for (size_t i = 0; i < v.size(); i++) {
        // Values in [-1, 1] that are reproducible
        v[i] = sinf(static_cast<float>(i) * 0.7f + 0.3f);
    }
}

// Small tensor (1 batch, 2 seq, 2 heads, 4 head_dim), FP32: GPU output vs CPU reference
// within FP32 tolerance.
TEST(RoPETest, RopeBasicFP32) {
    const int batch = 1;
    const int seq_len = 2;
    const int n_heads = 2;
    const int n_kv_heads = 2;
    const int head_dim = 4;
    const float theta = 10000.0f;
    const float scaling = 1.0f;

    const int64_t q_count = (int64_t)batch * seq_len * n_heads * head_dim;
    const int64_t k_count = (int64_t)batch * seq_len * n_kv_heads * head_dim;

    // Prepare host data
    std::vector<float> q_host(q_count), k_host(k_count);
    fill_linear(q_host);
    fill_linear(k_host);

    // Positions: token 0 -> pos 0, token 1 -> pos 5
    std::vector<int> pos_host = {0, 5};

    // CPU reference
    std::vector<float> q_ref(q_host), k_ref(k_host);
    cpu_rope(q_ref.data(), k_ref.data(), pos_host.data(), batch, seq_len, n_heads, n_kv_heads, head_dim,
             theta, scaling);

    // Upload to GPU
    float* q_dev = to_device(q_host.data(), q_count);
    float* k_dev = to_device(k_host.data(), k_count);
    int* pos_dev = to_device(pos_host.data(), pos_host.size());

    Tensor Q = make_device_tensor(q_dev, QType::F32, batch, seq_len, n_heads, head_dim);
    Tensor K = make_device_tensor(k_dev, QType::F32, batch, seq_len, n_kv_heads, head_dim);

    rope_forward(
        {.Q = &Q, .K = &K, .positions = pos_dev, .head_dim = head_dim, .theta = theta, .scaling = scaling});
    CUDA_CHECK(cudaDeviceSynchronize());

    // Read back
    auto q_out = to_host(q_dev, q_count);
    auto k_out = to_host(k_dev, k_count);

    // Compare
    const float tol = 1e-4f;
    for (int64_t i = 0; i < q_count; i++) {
        EXPECT_NEAR(q_out[i], q_ref[i], tol) << "Q mismatch at index " << i;
    }
    for (int64_t i = 0; i < k_count; i++) {
        EXPECT_NEAR(k_out[i], k_ref[i], tol) << "K mismatch at index " << i;
    }

    cudaFree(q_dev);
    cudaFree(k_dev);
    cudaFree(pos_dev);
}

// #1316: pos*freq formed in float and fed to fast intrinsics, drift growing with position
// (2.3e-4 at 2000, 1.0e-2 at 131071) on the lowest-frequency rotary pair carrying long-range
// position info. Oracle is DOUBLE, not float32 (float32 vs float32 can't tell who drifted);
// sweeps to 131071. Post-fix kernel tracks double truth to 1.9e-4 at the limit, tighter than
// the float32 CPU reference (5.8e-4); kTol set from that.
TEST(RoPETest, LongContextPositionsMatchDoubleReference) {
    const int batch = 1, seq_len = 1, n_heads = 1, n_kv_heads = 1, head_dim = 8;
    const float theta = 10000.0f, scaling = 1.0f;
    constexpr float kTol = 5e-4f;
    const std::vector<int> positions = {0, 40, 500, 1000, 2000, 4000, 8000, 16000, 32768, 131071};

    for (int pos : positions) {
        const int64_t n = (int64_t)batch * seq_len * n_heads * head_dim;
        std::vector<float> q_host(n), k_host(n);
        fill_linear(q_host);
        fill_linear(k_host);

        // Double-precision truth: angle and trig both in double.
        std::vector<float> q_ref(q_host), k_ref(k_host);
        for (int i = 0; i < head_dim / 2; i++) {
            const double freq = 1.0 / std::pow((double)theta, (2.0 * i) / head_dim);
            const double angle = (double)pos * freq;
            const double ca = std::cos(angle), sa = std::sin(angle);
            for (auto* v : {&q_ref, &k_ref}) {
                const float a = (*v)[2 * i], b = (*v)[2 * i + 1];
                (*v)[2 * i] = (float)(a * ca - b * sa);
                (*v)[2 * i + 1] = (float)(a * sa + b * ca);
            }
        }

        std::vector<int> pos_host = {pos};
        float* q_dev = to_device(q_host.data(), n);
        float* k_dev = to_device(k_host.data(), n);
        int* pos_dev = to_device(pos_host.data(), pos_host.size());
        Tensor Q = make_device_tensor(q_dev, QType::F32, batch, seq_len, n_heads, head_dim);
        Tensor K = make_device_tensor(k_dev, QType::F32, batch, seq_len, n_kv_heads, head_dim);
        rope_forward({.Q = &Q,
                      .K = &K,
                      .positions = pos_dev,
                      .head_dim = head_dim,
                      .theta = theta,
                      .scaling = scaling});
        CUDA_CHECK(cudaDeviceSynchronize());

        auto q_out = to_host(q_dev, n);
        auto k_out = to_host(k_dev, n);
        for (int64_t i = 0; i < n; i++) {
            EXPECT_NEAR(q_out[i], q_ref[i], kTol) << "Q drifted from double truth at pos=" << pos;
            EXPECT_NEAR(k_out[i], k_ref[i], kTol) << "K drifted from double truth at pos=" << pos;
        }

        cudaFree(q_dev);
        cudaFree(k_dev);
        cudaFree(pos_dev);
    }
}

// #1316's angle-reduction fix covered two of rope_forward's three branches; YaRN still
// called __sinf/__cosf on an unreduced angle (default ext_factor=0.0 means the test above
// can't reach this path). Oracle mirrors rope_yarn() (ramp, blend, mscale) in double.
TEST(RoPETest, YarnLongContextPositionsMatchDoubleReference) {
    const int batch = 1, seq_len = 1, n_heads = 1, n_kv_heads = 1, head_dim = 8;
    const float theta = 10000.0f;
    const float ext_factor = 1.0f;  // YaRN on
    const float attn_factor = 1.0f;
    const float scaling = 0.25f;  // 4x context extension: inv_scaling in the kernel
    constexpr float kTol = 5e-4f;
    const std::vector<int> positions = {0, 40, 500, 2000, 8000, 32768, 131071};

    float corr[2];
    imp::rope_yarn_corr_dims(head_dim, /*n_ctx_orig=*/32768, theta, /*beta_fast=*/32.0f,
                             /*beta_slow=*/1.0f, corr);

    auto ramp = [](double low, double high, int i0) {
        double y = (i0 / 2.0 - low) / std::max(0.001, high - low);
        return 1.0 - std::min(1.0, std::max(0.0, y));
    };

    for (int pos : positions) {
        const int64_t n = (int64_t)batch * seq_len * n_heads * head_dim;
        std::vector<float> q_host(n), k_host(n);
        fill_linear(q_host);
        fill_linear(k_host);

        std::vector<float> q_ref(q_host), k_ref(k_host);
        for (int i = 0; i < head_dim / 2; i++) {
            // The kernel passes inv_scaling = 1/scaling as rope_yarn's freq_scale
            // (rope.cu:160, :93), so the oracle must too.
            const double inv_scaling = 1.0 / (double)scaling;
            const double theta_extrap = (double)pos / std::pow((double)theta, (2.0 * i) / head_dim);
            const double theta_interp = inv_scaling * theta_extrap;
            const double ramp_mix = ramp(corr[0], corr[1], 2 * i) * (double)ext_factor;
            const double angle = theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix;
            const double mscale = (double)attn_factor * (1.0 + 0.1 * std::log(1.0 / inv_scaling));
            const double ca = std::cos(angle) * mscale, sa = std::sin(angle) * mscale;
            for (auto* v : {&q_ref, &k_ref}) {
                const float a = (*v)[2 * i], b = (*v)[2 * i + 1];
                (*v)[2 * i] = (float)(a * ca - b * sa);
                (*v)[2 * i + 1] = (float)(a * sa + b * ca);
            }
        }

        std::vector<int> pos_host = {pos};
        float* q_dev = to_device(q_host.data(), n);
        float* k_dev = to_device(k_host.data(), n);
        int* pos_dev = to_device(pos_host.data(), pos_host.size());
        Tensor Q = make_device_tensor(q_dev, QType::F32, batch, seq_len, n_heads, head_dim);
        Tensor K = make_device_tensor(k_dev, QType::F32, batch, seq_len, n_kv_heads, head_dim);
        // corr_dims is read on the HOST (rope.cu:162), so this is a host array.
        rope_forward({.Q = &Q,
                      .K = &K,
                      .positions = pos_dev,
                      .head_dim = head_dim,
                      .theta = theta,
                      .scaling = scaling,
                      .rope_dim = 0,
                      .neox = false,
                      .ext_factor = ext_factor,
                      .attn_factor = attn_factor,
                      .corr_dims = corr});
        CUDA_CHECK(cudaDeviceSynchronize());

        auto q_out = to_host(q_dev, n);
        auto k_out = to_host(k_dev, n);
        for (int64_t i = 0; i < n; i++) {
            EXPECT_NEAR(q_out[i], q_ref[i], kTol) << "Q drifted from double truth at pos=" << pos;
            EXPECT_NEAR(k_out[i], k_ref[i], kTol) << "K drifted from double truth at pos=" << pos;
        }

        cudaFree(q_dev);
        cudaFree(k_dev);
        cudaFree(pos_dev);
    }
}

TEST(RoPETest, RopeBasicFP16) {
    const int batch = 1;
    const int seq_len = 2;
    const int n_heads = 2;
    const int n_kv_heads = 2;
    const int head_dim = 4;
    const float theta = 10000.0f;
    const float scaling = 1.0f;

    const int64_t q_count = (int64_t)batch * seq_len * n_heads * head_dim;
    const int64_t k_count = (int64_t)batch * seq_len * n_kv_heads * head_dim;

    // Prepare host data in FP32 for the reference
    std::vector<float> q_fp32(q_count), k_fp32(k_count);
    fill_linear(q_fp32);
    fill_linear(k_fp32);

    // Convert to half on host
    std::vector<__half> q_half(q_count), k_half(k_count);
    for (int64_t i = 0; i < q_count; i++)
        q_half[i] = __float2half(q_fp32[i]);
    for (int64_t i = 0; i < k_count; i++)
        k_half[i] = __float2half(k_fp32[i]);

    // For the CPU reference, use the FP16-rounded values so we compare apples to apples
    std::vector<float> q_ref(q_count), k_ref(k_count);
    for (int64_t i = 0; i < q_count; i++)
        q_ref[i] = __half2float(q_half[i]);
    for (int64_t i = 0; i < k_count; i++)
        k_ref[i] = __half2float(k_half[i]);

    std::vector<int> pos_host = {0, 5};
    cpu_rope(q_ref.data(), k_ref.data(), pos_host.data(), batch, seq_len, n_heads, n_kv_heads, head_dim,
             theta, scaling);

    // Upload FP16 data to GPU
    __half* q_dev = to_device(q_half.data(), q_count);
    __half* k_dev = to_device(k_half.data(), k_count);
    int* pos_dev = to_device(pos_host.data(), pos_host.size());

    Tensor Q = make_device_tensor(q_dev, QType::F16, batch, seq_len, n_heads, head_dim);
    Tensor K = make_device_tensor(k_dev, QType::F16, batch, seq_len, n_kv_heads, head_dim);

    rope_forward(
        {.Q = &Q, .K = &K, .positions = pos_dev, .head_dim = head_dim, .theta = theta, .scaling = scaling});
    CUDA_CHECK(cudaDeviceSynchronize());

    // Read back FP16 and convert to float for comparison
    auto q_half_out = to_host(q_dev, q_count);
    auto k_half_out = to_host(k_dev, k_count);

    const float tol = 1e-2f;
    for (int64_t i = 0; i < q_count; i++) {
        float val = __half2float(q_half_out[i]);
        EXPECT_NEAR(val, q_ref[i], tol) << "Q FP16 mismatch at index " << i;
    }
    for (int64_t i = 0; i < k_count; i++) {
        float val = __half2float(k_half_out[i]);
        EXPECT_NEAR(val, k_ref[i], tol) << "K FP16 mismatch at index " << i;
    }

    cudaFree(q_dev);
    cudaFree(k_dev);
    cudaFree(pos_dev);
}

// At position 0, angle=0 for every frequency (cos=1,sin=0), so output must equal input exactly.
TEST(RoPETest, RopePositionInvariance) {
    const int batch = 2;
    const int seq_len = 3;
    const int n_heads = 4;
    const int n_kv_heads = 4;
    const int head_dim = 8;

    const int64_t q_count = (int64_t)batch * seq_len * n_heads * head_dim;
    const int64_t k_count = (int64_t)batch * seq_len * n_kv_heads * head_dim;

    std::vector<float> q_host(q_count), k_host(k_count);
    fill_linear(q_host);
    fill_linear(k_host);

    // All positions are 0
    std::vector<int> pos_host(batch * seq_len, 0);

    // Keep copies of the original data
    std::vector<float> q_orig(q_host), k_orig(k_host);

    // Upload
    float* q_dev = to_device(q_host.data(), q_count);
    float* k_dev = to_device(k_host.data(), k_count);
    int* pos_dev = to_device(pos_host.data(), pos_host.size());

    Tensor Q = make_device_tensor(q_dev, QType::F32, batch, seq_len, n_heads, head_dim);
    Tensor K = make_device_tensor(k_dev, QType::F32, batch, seq_len, n_kv_heads, head_dim);

    rope_forward(
        {.Q = &Q, .K = &K, .positions = pos_dev, .head_dim = head_dim, .theta = 10000.0f, .scaling = 1.0f});
    CUDA_CHECK(cudaDeviceSynchronize());

    auto q_out = to_host(q_dev, q_count);
    auto k_out = to_host(k_dev, k_count);

    // With position 0, output must equal input (identity rotation)
    const float tol = 1e-5f;
    for (int64_t i = 0; i < q_count; i++) {
        EXPECT_NEAR(q_out[i], q_orig[i], tol) << "Q position-0 invariance broken at index " << i;
    }
    for (int64_t i = 0; i < k_count; i++) {
        EXPECT_NEAR(k_out[i], k_orig[i], tol) << "K position-0 invariance broken at index " << i;
    }

    cudaFree(q_dev);
    cudaFree(k_dev);
    cudaFree(pos_dev);
}

// Different theta values (10000 vs 1000000) must produce different rotations at non-zero
// positions.
TEST(RoPETest, RopeThetaScaling) {
    const int batch = 1;
    const int seq_len = 2;
    const int n_heads = 2;
    const int n_kv_heads = 2;
    const int head_dim = 8;

    const int64_t q_count = (int64_t)batch * seq_len * n_heads * head_dim;
    const int64_t k_count = (int64_t)batch * seq_len * n_kv_heads * head_dim;

    std::vector<float> q_host(q_count), k_host(k_count);
    fill_linear(q_host);
    fill_linear(k_host);

    // Use a non-zero position so the rotation is not identity
    std::vector<int> pos_host = {3, 7};

    // --- Run with theta = 10000 ---
    float* q_dev1 = to_device(q_host.data(), q_count);
    float* k_dev1 = to_device(k_host.data(), k_count);
    int* pos_dev = to_device(pos_host.data(), pos_host.size());

    Tensor Q1 = make_device_tensor(q_dev1, QType::F32, batch, seq_len, n_heads, head_dim);
    Tensor K1 = make_device_tensor(k_dev1, QType::F32, batch, seq_len, n_kv_heads, head_dim);

    rope_forward(
        {.Q = &Q1, .K = &K1, .positions = pos_dev, .head_dim = head_dim, .theta = 10000.0f, .scaling = 1.0f});
    CUDA_CHECK(cudaDeviceSynchronize());

    auto q_out1 = to_host(q_dev1, q_count);
    auto k_out1 = to_host(k_dev1, k_count);

    // --- Run with theta = 1000000 ---
    float* q_dev2 = to_device(q_host.data(), q_count);
    float* k_dev2 = to_device(k_host.data(), k_count);

    Tensor Q2 = make_device_tensor(q_dev2, QType::F32, batch, seq_len, n_heads, head_dim);
    Tensor K2 = make_device_tensor(k_dev2, QType::F32, batch, seq_len, n_kv_heads, head_dim);

    rope_forward({.Q = &Q2,
                  .K = &K2,
                  .positions = pos_dev,
                  .head_dim = head_dim,
                  .theta = 1000000.0f,
                  .scaling = 1.0f});
    CUDA_CHECK(cudaDeviceSynchronize());

    auto q_out2 = to_host(q_dev2, q_count);
    auto k_out2 = to_host(k_dev2, k_count);

    // The two outputs must differ for at least some elements.
    // We check that the maximum absolute difference is non-trivial.
    float max_q_diff = 0.0f;
    float max_k_diff = 0.0f;
    for (int64_t i = 0; i < q_count; i++) {
        max_q_diff = std::max(max_q_diff, std::fabs(q_out1[i] - q_out2[i]));
    }
    for (int64_t i = 0; i < k_count; i++) {
        max_k_diff = std::max(max_k_diff, std::fabs(k_out1[i] - k_out2[i]));
    }

    EXPECT_GT(max_q_diff, 1e-4f) << "Q outputs should differ for different theta values";
    EXPECT_GT(max_k_diff, 1e-4f) << "K outputs should differ for different theta values";

    cudaFree(q_dev1);
    cudaFree(k_dev1);
    cudaFree(q_dev2);
    cudaFree(k_dev2);
    cudaFree(pos_dev);
}

// head_dim=128 (typical LLM size) exercises the full kernel with many rotation pairs
// (64 threads) vs CPU reference.
TEST(RoPETest, RopeLargerDim) {
    const int batch = 2;
    const int seq_len = 4;
    const int n_heads = 8;
    const int n_kv_heads = 2;  // GQA-style: fewer KV heads
    const int head_dim = 128;
    const float theta = 10000.0f;
    const float scaling = 1.0f;

    const int64_t q_count = (int64_t)batch * seq_len * n_heads * head_dim;
    const int64_t k_count = (int64_t)batch * seq_len * n_kv_heads * head_dim;

    std::vector<float> q_host(q_count), k_host(k_count);
    fill_linear(q_host);
    fill_linear(k_host);

    // Diverse positions across two batches of 4 tokens each
    std::vector<int> pos_host = {0, 1, 2, 3, 10, 20, 30, 40};

    // CPU reference
    std::vector<float> q_ref(q_host), k_ref(k_host);
    cpu_rope(q_ref.data(), k_ref.data(), pos_host.data(), batch, seq_len, n_heads, n_kv_heads, head_dim,
             theta, scaling);

    // GPU
    float* q_dev = to_device(q_host.data(), q_count);
    float* k_dev = to_device(k_host.data(), k_count);
    int* pos_dev = to_device(pos_host.data(), pos_host.size());

    Tensor Q = make_device_tensor(q_dev, QType::F32, batch, seq_len, n_heads, head_dim);
    Tensor K = make_device_tensor(k_dev, QType::F32, batch, seq_len, n_kv_heads, head_dim);

    rope_forward(
        {.Q = &Q, .K = &K, .positions = pos_dev, .head_dim = head_dim, .theta = theta, .scaling = scaling});
    CUDA_CHECK(cudaDeviceSynchronize());

    auto q_out = to_host(q_dev, q_count);
    auto k_out = to_host(k_dev, k_count);

    // The GPU kernel uses __cosf/__sinf (fast math intrinsics) which have
    // lower precision than the host cosf/sinf, so we relax the tolerance
    // slightly for larger positions and higher-frequency pairs.
    const float tol = 5e-4f;
    for (int64_t i = 0; i < q_count; i++) {
        EXPECT_NEAR(q_out[i], q_ref[i], tol) << "Q large-dim mismatch at index " << i;
    }
    for (int64_t i = 0; i < k_count; i++) {
        EXPECT_NEAR(k_out[i], k_ref[i], tol) << "K large-dim mismatch at index " << i;
    }

    cudaFree(q_dev);
    cudaFree(k_dev);
    cudaFree(pos_dev);
}

// Qwen3.5/3.6/3.8 convention: head_dim 256, rope_dim 64, NeoX pairs (i, i+32). Used to test
// the INTERLEAVED default and call it Qwen3.5-style; both conventions leave [rope_dim,
// head_dim) untouched and rotate 64 dims, so every shape assertion passed either way while
// the pair layout - what #503 broke on Phi-4 - was never checked.
// Positions include 0, 1, and values past float mantissa precision at these frequencies
// (#1630); 262143=2^18-1 is beyond any served context, included because a wrong angle is
// still a plausible number.
TEST(RoPETest, PartialRoPE) {
    const int batch = 1;
    const int n_heads = 2;
    const int n_kv_heads = 2;
    const int head_dim = 256;
    const int rope_dim = 64;
    const int rope_pairs = rope_dim / 2;  // 32: the NeoX split point
    const float theta = 10000.0f;
    const float scaling = 1.0f;

    const std::vector<int> pos_host = {0, 1, 1023, 65535, 262143};
    const int seq_len = static_cast<int>(pos_host.size());

    const int64_t q_count = (int64_t)batch * seq_len * n_heads * head_dim;
    const int64_t k_count = (int64_t)batch * seq_len * n_kv_heads * head_dim;

    std::vector<float> q_host(q_count), k_host(k_count);
    fill_linear(q_host);
    fill_linear(k_host);
    const std::vector<float> q_orig(q_host), k_orig(k_host);

    // Host reference: NeoX pairs (i, i + rope_pairs) over the first rope_dim
    // dims only, angle in double - the kernel's linear branch does the same,
    // because at pos 262143 the float product loses its low bits outright.
    auto rotate = [&](std::vector<float>& ref, int heads) {
        for (int s = 0; s < seq_len; s++) {
            const int pos = pos_host[s];
            for (int h = 0; h < heads; h++) {
                float* x = ref.data() + ((int64_t)s * heads + h) * head_dim;
                for (int i = 0; i < rope_pairs; i++) {
                    const float freq = (1.0f / powf(theta, (2.0f * i) / static_cast<float>(rope_dim))) *
                                       scaling;
                    const double angle = static_cast<double>(pos) * static_cast<double>(freq);
                    const float c = static_cast<float>(cos(angle));
                    const float sn = static_cast<float>(sin(angle));
                    const float x0 = x[i], x1 = x[i + rope_pairs];
                    x[i] = x0 * c - x1 * sn;
                    x[i + rope_pairs] = x0 * sn + x1 * c;
                }
            }
        }
    };
    std::vector<float> q_ref(q_host), k_ref(k_host);
    rotate(q_ref, n_heads);
    rotate(k_ref, n_kv_heads);

    float* q_dev = to_device(q_host.data(), q_count);
    float* k_dev = to_device(k_host.data(), k_count);
    int* pos_dev = to_device(pos_host.data(), pos_host.size());

    Tensor Q = make_device_tensor(q_dev, QType::F32, batch, seq_len, n_heads, head_dim);
    Tensor K = make_device_tensor(k_dev, QType::F32, batch, seq_len, n_kv_heads, head_dim);

    rope_forward({.Q = &Q,
                  .K = &K,
                  .positions = pos_dev,
                  .head_dim = head_dim,
                  .theta = theta,
                  .scaling = scaling,
                  .rope_dim = rope_dim,
                  .neox = true});
    CUDA_CHECK(cudaDeviceSynchronize());

    auto q_out = to_host(q_dev, q_count);
    auto k_out = to_host(k_dev, k_count);

    // Kernel computes pair frequency in float (device powf, 4 ulp), position product in double
    // (#1630); host reference uses 1-ulp powf. At pos 262143 the ulp difference times position
    // hits 0.013 rad (26x base tolerance), measured as 0.0058 on a 0.40 value. Budget: 8 ulp of
    // freq * pos * rotation sensitivity (|x0|+|x1|<=2); dims past rope_dim keep base tolerance.
    const float tol = 5e-4f;
    auto tol_at = [&](int pos, int d) {
        if (d >= rope_dim)
            return tol;
        const int i = d % rope_pairs;
        const float freq = (1.0f / powf(theta, (2.0f * i) / static_cast<float>(rope_dim))) * scaling;
        return tol + 2.0f * static_cast<float>(pos) * freq * 8.0f * 1.1920929e-7f;
    };
    for (int64_t i = 0; i < q_count; i++) {
        const int s = static_cast<int>(i / ((int64_t)n_heads * head_dim));
        const int d = static_cast<int>(i % head_dim);
        EXPECT_NEAR(q_out[i], q_ref[i], tol_at(pos_host[s], d))
            << "Q NeoX partial RoPE mismatch at index " << i << " (pos " << pos_host[s] << ", dim " << d
            << ")";
    }
    for (int64_t i = 0; i < k_count; i++) {
        const int s = static_cast<int>(i / ((int64_t)n_kv_heads * head_dim));
        const int d = static_cast<int>(i % head_dim);
        EXPECT_NEAR(k_out[i], k_ref[i], tol_at(pos_host[s], d))
            << "K NeoX partial RoPE mismatch at index " << i << " (pos " << pos_host[s] << ", dim " << d
            << ")";
    }

    // Dims [rope_dim, head_dim) must be BIT-identical, not merely close: the
    // kernel may not touch them at all. That is 192 of the 256 dims here.
    for (int s = 0; s < seq_len; s++) {
        for (int h = 0; h < n_heads; h++) {
            const int64_t base = ((int64_t)s * n_heads + h) * head_dim;
            for (int d = rope_dim; d < head_dim; d++)
                EXPECT_EQ(q_out[base + d], q_orig[base + d])
                    << "Q dim " << d << " (pos " << pos_host[s] << ") must be untouched";
        }
        for (int h = 0; h < n_kv_heads; h++) {
            const int64_t base = ((int64_t)s * n_kv_heads + h) * head_dim;
            for (int d = rope_dim; d < head_dim; d++)
                EXPECT_EQ(k_out[base + d], k_orig[base + d])
                    << "K dim " << d << " (pos " << pos_host[s] << ") must be untouched";
        }
    }

    // Control: the interleaved layout must NOT reproduce this answer. Without
    // it the test passes under either convention, which is how it passed while
    // asserting the wrong one.
    {
        std::vector<float> interleaved(q_orig);
        for (int s = 0; s < seq_len; s++) {
            const int pos = pos_host[s];
            for (int h = 0; h < n_heads; h++) {
                float* x = interleaved.data() + ((int64_t)s * n_heads + h) * head_dim;
                for (int i = 0; i < rope_pairs; i++) {
                    const float freq = (1.0f / powf(theta, (2.0f * i) / static_cast<float>(rope_dim))) *
                                       scaling;
                    const double angle = static_cast<double>(pos) * static_cast<double>(freq);
                    const float c = static_cast<float>(cos(angle));
                    const float sn = static_cast<float>(sin(angle));
                    const float x0 = x[2 * i], x1 = x[2 * i + 1];
                    x[2 * i] = x0 * c - x1 * sn;
                    x[2 * i + 1] = x0 * sn + x1 * c;
                }
            }
        }
        bool differs = false;
        for (int64_t i = 0; i < q_count && !differs; i++)
            differs = std::fabs(interleaved[i] - q_ref[i]) > tol;
        EXPECT_TRUE(differs) << "the NeoX and interleaved references agree on this input, so this "
                                "test cannot tell the two conventions apart";
    }

    cudaFree(q_dev);
    cudaFree(k_dev);
    cudaFree(pos_dev);
}

// #897: MTP draft head must rotate Q/K identically to the main forward on a YaRN model.
// Runs shared rope_forward and mtp_apply_mrope with the SAME YaRN params at an extended
// position and asserts agreement - the drift the old inline plain-RoPE caused.
TEST(RoPETest, MtpMropeMatchesMainYarn) {
    const int n_heads = 2, n_kv_heads = 2;
    const int head_dim = 256, rope_dim = 64;  // Qwen3.x partial rope
    const float theta = 1000000.0f;
    const float freq_scale = 4.0f;  // rope-scaled (YaRN)
    const float ext_factor = 1.0f;  // YaRN on
    const float attn_factor = 1.0f;
    const int pos = 6000;  // extended position (> n_ctx_orig)

    // YaRN correction dims, exactly as the engine/executor compute them.
    float corr[2] = {0.0f, 0.0f};
    rope_yarn_corr_dims(rope_dim, /*n_ctx_orig=*/2048, theta, /*beta_fast=*/32.0f, /*beta_slow=*/1.0f, corr);

    // Identical FP16 Q/K for both paths (single token).
    const int64_t qn = (int64_t)n_heads * head_dim;
    const int64_t kn = (int64_t)n_kv_heads * head_dim;
    std::vector<float> qf(qn), kf(kn);
    fill_linear(qf);
    fill_linear(kf);
    std::vector<__half> qh(qn), kh(kn);
    for (int64_t i = 0; i < qn; i++)
        qh[i] = __float2half(qf[i]);
    for (int64_t i = 0; i < kn; i++)
        kh[i] = __float2half(kf[i]);

    // --- Main forward path (verifier): neox, YaRN ---
    __half* q_main = to_device(qh.data(), qn);
    __half* k_main = to_device(kh.data(), kn);
    int pos_arr = pos;
    int* pos_dev = to_device(&pos_arr, 1);
    Tensor Qm = make_device_tensor(q_main, QType::F16, 1, 1, n_heads, head_dim);
    Tensor Km = make_device_tensor(k_main, QType::F16, 1, 1, n_kv_heads, head_dim);
    rope_forward({.Q = &Qm,
                  .K = &Km,
                  .positions = pos_dev,
                  .head_dim = head_dim,
                  .theta = theta,
                  .scaling = freq_scale,
                  .rope_dim = rope_dim,
                  .neox = true,
                  .ext_factor = ext_factor,
                  .attn_factor = attn_factor,
                  .corr_dims = corr,
                  .stream = nullptr,
                  .longrope_inv_freqs = nullptr});
    CUDA_CHECK(cudaDeviceSynchronize());
    auto q_main_out = to_host(q_main, qn);
    auto k_main_out = to_host(k_main, kn);

    // --- MTP draft path: same params, Qwen3.6 mrope section split [11,11,10] ---
    __half* q_mtp = to_device(qh.data(), qn);
    __half* k_mtp = to_device(kh.data(), kn);
    mtp_apply_mrope({.d_q = q_mtp,
                     .n_heads = n_heads,
                     .d_k = k_mtp,
                     .n_kv_heads = n_kv_heads,
                     .head_dim = head_dim,
                     .rope_dim = rope_dim,
                     .theta = theta,
                     .sec0 = 11,
                     .sec1 = 11,
                     .sec2 = 10,
                     .pos = pos,
                     .inv_scaling = 1.0f / freq_scale,
                     .ext_factor = ext_factor,
                     .attn_factor = attn_factor,
                     .corr_dim_0 = corr[0],
                     .corr_dim_1 = corr[1],
                     .stream = nullptr});
    CUDA_CHECK(cudaDeviceSynchronize());
    auto q_mtp_out = to_host(q_mtp, qn);
    auto k_mtp_out = to_host(k_mtp, kn);

    // --- Parity: MTP must match the verifier within FP16 tolerance ---
    const float tol = 3e-3f;
    for (int64_t i = 0; i < qn; i++) {
        EXPECT_NEAR(__half2float(q_mtp_out[i]), __half2float(q_main_out[i]), tol)
            << "Q mismatch at " << i << " (MTP draft rope drifted from verifier)";
    }
    for (int64_t i = 0; i < kn; i++) {
        EXPECT_NEAR(__half2float(k_mtp_out[i]), __half2float(k_main_out[i]), tol) << "K mismatch at " << i;
    }

    // --- Guard: the YaRN scaling must actually change the result, else the
    // parity above could pass trivially (both silently ignoring the params).
    __half* q_plain = to_device(qh.data(), qn);
    __half* k_plain = to_device(kh.data(), kn);
    mtp_apply_mrope({.d_q = q_plain,
                     .n_heads = n_heads,
                     .d_k = k_plain,
                     .n_kv_heads = n_kv_heads,
                     .head_dim = head_dim,
                     .rope_dim = rope_dim,
                     .theta = theta,
                     .sec0 = 11,
                     .sec1 = 11,
                     .sec2 = 10,
                     .pos = pos,
                     .inv_scaling = 1.0f,
                     .ext_factor = 0.0f,
                     .attn_factor = 1.0f,
                     .corr_dim_0 = 0.0f,
                     .corr_dim_1 = 0.0f,
                     .stream = nullptr});
    CUDA_CHECK(cudaDeviceSynchronize());
    auto q_plain_out = to_host(q_plain, qn);
    float max_diff = 0.0f;
    for (int64_t i = 0; i < qn; i++)
        max_diff = std::fmax(max_diff, std::fabs(__half2float(q_mtp_out[i]) - __half2float(q_plain_out[i])));
    EXPECT_GT(max_diff, 1e-2f) << "YaRN scaling had no effect vs plain RoPE — params ignored?";

    cudaFree(q_main);
    cudaFree(k_main);
    cudaFree(pos_dev);
    cudaFree(q_mtp);
    cudaFree(k_mtp);
    cudaFree(q_plain);
    cudaFree(k_plain);
}

// LongRoPE's cos/sin factor (Phi-4-mini 1.19): f times the factor-1 rotation, and only f.
TEST(RoPETest, LongRopeAppliesTheAttentionFactor) {
    constexpr int kHeads = 2, kDim = 64;
    constexpr int64_t kN = static_cast<int64_t>(kHeads) * kDim;
    std::vector<__half> in(kN);
    for (int64_t i = 0; i < kN; i++)
        in[i] = __float2half(0.25f + (0.01f * static_cast<float>(i)));
    std::vector<float> freqs(kDim / 2);
    for (int p = 0; p < kDim / 2; p++)
        freqs[p] = std::pow(1e4f, -2.0f * static_cast<float>(p) / kDim) / 1.3f;
    const int pos = 77;
    int* d_pos = to_device(&pos, 1);
    float* d_freqs = to_device(freqs.data(), kDim / 2);
    std::vector<__half> out[2];
    for (const int a : {0, 1}) {
        __half* q = to_device(in.data(), kN);
        __half* k = to_device(in.data(), kN);
        Tensor Q = make_device_tensor(q, QType::F16, 1, 1, kHeads, kDim);
        Tensor K = make_device_tensor(k, QType::F16, 1, 1, kHeads, kDim);
        rope_forward({.Q = &Q,
                      .K = &K,
                      .positions = d_pos,
                      .head_dim = kDim,
                      .theta = 1e4f,
                      .scaling = 1.0f,
                      .rope_dim = kDim,
                      .neox = true,
                      .ext_factor = 0.0f,
                      .attn_factor = a == 0 ? 1.0f : 1.19f,
                      .corr_dims = nullptr,
                      .stream = nullptr,
                      .longrope_inv_freqs = d_freqs});
        CUDA_CHECK(cudaDeviceSynchronize());
        out[a] = to_host(q, kN);
        cudaFree(q);
        cudaFree(k);
    }
    for (int64_t i = 0; i < kN; i++)
        EXPECT_NEAR(__half2float(out[1][i]), 1.19f * __half2float(out[0][i]), 3e-3f) << i;
    cudaFree(d_pos);
    cudaFree(d_freqs);
}

}  // namespace
}  // namespace imp

// Llama-4 query temperature (#2411): q *= 1 + beta ln(1 + floor(pos / floor_len)), HF
// get_llama_4_attn_scale; positions below floor_len unchanged bit for bit.
TEST(RoPETest, QueryTemperatureMatchesHfFormula) {
    const int n_heads = 2, hd = 8, row = n_heads * hd, floor_len = 8192;
    const std::vector<int> pos = {0, 8191, 8192, 16383, 24576, 131071};
    const int n = static_cast<int>(pos.size());
    std::vector<__half> h(static_cast<size_t>(n) * row);
    for (size_t i = 0; i < h.size(); ++i)
        h[i] = __float2half(0.5f + 0.01f * static_cast<float>(i % 37));
    __half* dq = nullptr;
    int* dp = nullptr;
    ASSERT_EQ(cudaMalloc(&dq, h.size() * sizeof(__half)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&dp, pos.size() * sizeof(int)), cudaSuccess);
    cudaMemcpy(dq, h.data(), h.size() * sizeof(__half), cudaMemcpyHostToDevice);
    cudaMemcpy(dp, pos.data(), pos.size() * sizeof(int), cudaMemcpyHostToDevice);
    imp::q_position_temperature(dq, dp, n, n_heads, hd, 0.1f, floor_len, nullptr);
    std::vector<__half> out(h.size());
    cudaMemcpy(out.data(), dq, out.size() * sizeof(__half), cudaMemcpyDeviceToHost);
    cudaFree(dq);
    cudaFree(dp);
    for (int t = 0; t < n; ++t) {
        const double m = 1.0 + 0.1 * std::log(1.0 + std::floor(static_cast<double>(pos[t]) / floor_len));
        for (int i = 0; i < row; ++i) {
            const size_t k = static_cast<size_t>(t) * row + i;
            const double want = static_cast<double>(__half2float(h[k])) * m;
            if (pos[t] < floor_len)
                EXPECT_EQ(__half_as_ushort(out[k]), __half_as_ushort(h[k])) << "pos " << pos[t];
            else
                EXPECT_NEAR(__half2float(out[k]), want, 2e-3) << "pos " << pos[t] << " i " << i;
        }
    }
}
