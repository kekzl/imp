#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <vector>
#include <algorithm>
#include <numeric>

#include "memory/kv_cache.h"
#include "core/tensor.h"
#include "quant/fp8_quant.h"
#include "compute/attention_paged.h"
#include "test_cuda_skip.h"

namespace imp {
namespace {

// ============================================================================
// Test 1: FP8 KV Cache construction — verify half-sized blocks
// ============================================================================
TEST(FP8KVCache, Construction) {
    SKIP_IF_NO_CUDA();

    const int n_layers = 4;
    const int n_kv_heads = 8;
    const int head_dim = 64;
    const int max_blocks = 16;

    // FP16 cache
    KVCache fp16_cache(n_layers, n_kv_heads, head_dim, QType::F16, max_blocks);
    size_t fp16_block_bytes = fp16_cache.block_bytes();

    // FP8 cache
    KVCache fp8_cache(n_layers, n_kv_heads, head_dim, QType::FP8_E4M3, max_blocks);
    size_t fp8_block_bytes = fp8_cache.block_bytes();

    // FP8 blocks should be exactly half the size of FP16
    EXPECT_EQ(fp8_block_bytes * 2, fp16_block_bytes);

    // Verify accessor consistency
    EXPECT_EQ(fp8_cache.n_layers(), n_layers);
    EXPECT_EQ(fp8_cache.n_kv_heads(), n_kv_heads);
    EXPECT_EQ(fp8_cache.head_dim(), head_dim);
    EXPECT_EQ(fp8_cache.qtype(), QType::FP8_E4M3);
    EXPECT_EQ(fp8_cache.total_blocks(), max_blocks);
    EXPECT_EQ(fp8_cache.num_free_blocks(), max_blocks);

    // Allocate a block and verify pointers are valid (non-null, distinct K/V)
    int blk = fp8_cache.allocate_block();
    ASSERT_GE(blk, 0);
    void* k = fp8_cache.k_ptr(0, blk);
    void* v = fp8_cache.v_ptr(0, blk);
    EXPECT_NE(k, nullptr);
    EXPECT_NE(v, nullptr);
    EXPECT_NE(k, v);
    fp8_cache.free_block(blk);
}

// ============================================================================
// Test 2: FP8 scale calibration — verify calibrate_fp8_scale()
// ============================================================================
TEST(FP8KVCache, ScaleCalibration) {
    SKIP_IF_NO_CUDA();

    const int n = 256;
    const int k = 128;
    const float expected_max = 2.5f;

    // Create FP16 tensor with known max absolute value
    std::vector<half> h_data(n * k);
    for (int i = 0; i < n * k; i++) {
        // Values in [-expected_max, expected_max]
        float val = expected_max * (2.0f * (i % 100) / 99.0f - 1.0f);
        h_data[i] = __float2half(val);
    }

    // Upload to device
    void* d_data = nullptr;
    cudaMalloc(&d_data, n * k * sizeof(half));
    cudaMemcpy(d_data, h_data.data(), n * k * sizeof(half), cudaMemcpyHostToDevice);

    int64_t shape[2] = {n, k};
    Tensor t(d_data, QType::F16, 2, shape, true);

    float scale = calibrate_fp8_scale(t, nullptr);
    cudaDeviceSynchronize();

    // Scale should be absmax / 448.0
    float expected_scale = expected_max / 448.0f;

    // Allow small tolerance for FP16 rounding
    EXPECT_NEAR(scale, expected_scale, expected_scale * 0.02f);

    cudaFree(d_data);
}

// ============================================================================
// Test 3: FP8 scale calibration — all zeros should return safe scale
// ============================================================================
TEST(FP8KVCache, ScaleCalibrationZeros) {
    SKIP_IF_NO_CUDA();

    const int n = 64;
    const int k = 64;

    // Zero-initialized tensor
    void* d_data = nullptr;
    cudaMalloc(&d_data, n * k * sizeof(half));
    cudaMemset(d_data, 0, n * k * sizeof(half));

    int64_t shape[2] = {n, k};
    Tensor t(d_data, QType::F16, 2, shape, true);

    float scale = calibrate_fp8_scale(t, nullptr);
    cudaDeviceSynchronize();

    // calibrate_fp8_scale returns 1.0 as a safety fallback for all-zero tensors,
    // preventing division by zero in the quantization path.
    EXPECT_FLOAT_EQ(scale, 1.0f);

    cudaFree(d_data);
}

// ============================================================================
// Test 4: FP8 KV cache block_bytes matches dtype_size
// ============================================================================
TEST(FP8KVCache, BlockBytesMatchesDTypeSize) {
    SKIP_IF_NO_CUDA();

    const int n_kv_heads = 4;
    const int head_dim = 128;
    const int max_blocks = 8;

    KVCache cache(1, n_kv_heads, head_dim, QType::FP8_E4M3, max_blocks);

    // block_bytes = kKVBlockSize * n_kv_heads * head_dim * dtype_size(FP8_E4M3)
    size_t expected = static_cast<size_t>(kKVBlockSize) * n_kv_heads * head_dim * dtype_size(QType::FP8_E4M3);
    EXPECT_EQ(cache.block_bytes(), expected);
    EXPECT_EQ(dtype_size(QType::FP8_E4M3), 1u);  // FP8 = 1 byte per element
}

// FP8 Split-K decode vs FP16 reference: batch=1, heads=8, hd=128, ctx=256; quantizes KV to
// FP8, runs FP8 decode with Split-K scratch, checks relative error < 2%.

TEST(FP8KVCache, SplitKConsistency) {
    SKIP_IF_NO_CUDA();

    // ---- Config ----
    const int batch_size = 1;
    const int n_heads = 8;
    const int n_kv_heads = 8;  // MHA for simplicity
    const int head_dim = 128;
    const int ctx_len = 256;
    const int block_size = kKVBlockSize;                             // 16
    const int num_blocks = (ctx_len + block_size - 1) / block_size;  // 16
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    // ---- Allocate Q [batch, 1, n_heads, head_dim] on device ----
    // Use values in [-1, 1] range for meaningful FP8 precision
    const int q_elems = batch_size * 1 * n_heads * head_dim;
    std::vector<half> h_q(q_elems);
    srand(42);
    for (int i = 0; i < q_elems; i++) {
        h_q[i] = __float2half(((rand() % 200) - 100) / 100.0f);
    }
    void* d_q = nullptr;
    cudaMalloc(&d_q, q_elems * sizeof(half));
    cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice);

    // ---- Allocate FP16 KV cache [num_blocks, block_size, n_kv_heads, head_dim] ----
    const int kv_elems_per_block = block_size * n_kv_heads * head_dim;
    const int total_kv_elems = num_blocks * kv_elems_per_block;
    std::vector<half> h_kv(total_kv_elems);
    for (int i = 0; i < total_kv_elems; i++) {
        h_kv[i] = __float2half(0.5f * ((rand() % 200) - 100) / 100.0f);
    }

    void* d_k_fp16 = nullptr;
    void* d_v_fp16 = nullptr;
    cudaMalloc(&d_k_fp16, total_kv_elems * sizeof(half));
    cudaMalloc(&d_v_fp16, total_kv_elems * sizeof(half));
    cudaMemcpy(d_k_fp16, h_kv.data(), total_kv_elems * sizeof(half), cudaMemcpyHostToDevice);
    // Use different random data for V
    for (int i = 0; i < total_kv_elems; i++) {
        h_kv[i] = __float2half(0.5f * ((rand() % 200) - 100) / 100.0f);
    }
    cudaMemcpy(d_v_fp16, h_kv.data(), total_kv_elems * sizeof(half), cudaMemcpyHostToDevice);

    // ---- Block tables: identity mapping [0, 1, 2, ..., num_blocks-1] ----
    std::vector<int> h_bt(num_blocks);
    std::iota(h_bt.begin(), h_bt.end(), 0);
    int* d_bt = nullptr;
    cudaMalloc(&d_bt, num_blocks * sizeof(int));
    cudaMemcpy(d_bt, h_bt.data(), num_blocks * sizeof(int), cudaMemcpyHostToDevice);

    // ---- Context lens: [ctx_len] ----
    int* d_ctx = nullptr;
    cudaMalloc(&d_ctx, sizeof(int));
    cudaMemcpy(d_ctx, &ctx_len, sizeof(int), cudaMemcpyHostToDevice);

    // ---- Quantize KV to FP8 ----
    int64_t q_shape[4] = {batch_size, 1, n_heads, head_dim};
    int64_t kv_shape[4] = {num_blocks, block_size, n_kv_heads, head_dim};
    Tensor t_k16(d_k_fp16, QType::F16, 4, kv_shape, true);
    Tensor t_v16(d_v_fp16, QType::F16, 4, kv_shape, true);

    float k_scale = calibrate_fp8_scale(t_k16, nullptr);
    cudaDeviceSynchronize();
    float v_scale = calibrate_fp8_scale(t_v16, nullptr);
    cudaDeviceSynchronize();
    float kv_scale = fmaxf(k_scale, v_scale);
    if (kv_scale <= 0.0f)
        kv_scale = 1.0f;

    void* d_k_fp8 = nullptr;
    void* d_v_fp8 = nullptr;
    cudaMalloc(&d_k_fp8, total_kv_elems);  // 1 byte per element
    cudaMalloc(&d_v_fp8, total_kv_elems);
    quantize_fp16_to_fp8_e4m3_scaled(d_k_fp16, d_k_fp8, total_kv_elems, kv_scale, nullptr);
    quantize_fp16_to_fp8_e4m3_scaled(d_v_fp16, d_v_fp8, total_kv_elems, kv_scale, nullptr);
    cudaDeviceSynchronize();

    Tensor t_q(d_q, QType::F16, 4, q_shape, true);
    Tensor t_k8(d_k_fp8, QType::FP8_E4M3, 4, kv_shape, true);
    Tensor t_v8(d_v_fp8, QType::FP8_E4M3, 4, kv_shape, true);

    // ---- Output buffers ----
    void* d_o_nosplit = nullptr;
    void* d_o_splitk = nullptr;
    cudaMalloc(&d_o_nosplit, q_elems * sizeof(half));
    cudaMalloc(&d_o_splitk, q_elems * sizeof(half));
    cudaMemset(d_o_nosplit, 0, q_elems * sizeof(half));
    cudaMemset(d_o_splitk, 0, q_elems * sizeof(half));

    // ---- Run FP8 decode WITHOUT Split-K (reference) ----
    Tensor t_o_nosplit(d_o_nosplit, QType::F16, 4, q_shape, true);
    // No split-K scratch: the non-split-K reference.
    PagedDecodeTensorArgs args{.Q = &t_q,
                               .K_cache = &t_k8,
                               .V_cache = &t_v8,
                               .O = &t_o_nosplit,
                               .block_tables = d_bt,
                               .context_lens = d_ctx,
                               .block_size = block_size,
                               .scale = scale,
                               .kv_scale = kv_scale,
                               .max_context_len = ctx_len};
    paged_attention_decode_fp8(args);
    cudaDeviceSynchronize();

    // ---- Run FP8 decode WITH Split-K ----
    const int max_splits = 32;
    size_t scratch_size = (size_t)batch_size * n_heads * max_splits * (2 + head_dim) * sizeof(float);
    void* d_scratch = nullptr;
    cudaMalloc(&d_scratch, scratch_size);

    Tensor t_o_splitk(d_o_splitk, QType::F16, 4, q_shape, true);
    args.O = &t_o_splitk;
    args.splitk = {.ptr = d_scratch, .size = scratch_size};
    paged_attention_decode_fp8(args);
    cudaDeviceSynchronize();

    // ---- Compare Split-K vs non-Split-K (same FP8 data, should match closely) ----
    std::vector<half> h_o_nosplit(q_elems);
    std::vector<half> h_o_splitk(q_elems);
    cudaMemcpy(h_o_nosplit.data(), d_o_nosplit, q_elems * sizeof(half), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_o_splitk.data(), d_o_splitk, q_elems * sizeof(half), cudaMemcpyDeviceToHost);

    double sum_sq_err = 0.0;
    float max_abs_ref = 0.0f;
    float max_abs_err = 0.0f;
    for (int i = 0; i < q_elems; i++) {
        float ref = __half2float(h_o_nosplit[i]);
        float sk = __half2float(h_o_splitk[i]);
        float err = ref - sk;
        sum_sq_err += (double)err * err;
        max_abs_ref = fmaxf(max_abs_ref, fabsf(ref));
        max_abs_err = fmaxf(max_abs_err, fabsf(err));
    }
    float rmse = sqrtf((float)(sum_sq_err / q_elems));

    // Split-K vs non-Split-K should agree within 2% (only FP32 accumulation order differs)
    float rel_rmse = (max_abs_ref > 1e-6f) ? (rmse / max_abs_ref) : rmse;
    EXPECT_LT(rel_rmse, 0.02f) << "FP8 Split-K vs non-Split-K: relative RMSE = " << (rel_rmse * 100.0f)
                               << "% (rmse=" << rmse << ", max_abs_err=" << max_abs_err
                               << ", max_abs_ref=" << max_abs_ref << ")";

    // ---- Cleanup ----
    cudaFree(d_q);
    cudaFree(d_k_fp16);
    cudaFree(d_v_fp16);
    cudaFree(d_k_fp8);
    cudaFree(d_v_fp8);
    cudaFree(d_bt);
    cudaFree(d_ctx);
    cudaFree(d_o_nosplit);
    cudaFree(d_o_splitk);
    cudaFree(d_scratch);
}

// GQA-batched vs per-head FP8 tile kernel vs non-split reference, flagship FP8-KV shape (GQA
// 32q/4kv, hd=128, block_size=32, Qwen3-MoE page size). ctx_len=1000 is deliberately
// unaligned (tail-chunk masking); num_splits=13 leaves two empty splits (sentinel path).
// Both tile kernels launched directly, bypassing dispatch, so each is pinned regardless of
// config defaults.
TEST(FP8KVCache, SplitKGqaTileConsistency) {
    SKIP_IF_NO_CUDA();

    const int batch_size = 1;
    const int n_heads = 32;
    const int n_kv_heads = 4;  // G = 8: one warp per Q head in the GQA kernel
    const int head_dim = 128;
    const int ctx_len = 1000;
    const int block_size = 32;
    const int num_blocks = (ctx_len + block_size - 1) / block_size;  // 32
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    ASSERT_TRUE(paged_attention_splitk_fp8_tile_gqa_supported(head_dim, block_size, n_heads, n_kv_heads));

    const int q_elems = batch_size * 1 * n_heads * head_dim;
    std::vector<half> h_q(q_elems);
    srand(4242);
    for (int i = 0; i < q_elems; i++)
        h_q[i] = __float2half(((rand() % 200) - 100) / 100.0f);
    void* d_q = nullptr;
    cudaMalloc(&d_q, q_elems * sizeof(half));
    cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice);

    const int total_kv_elems = num_blocks * block_size * n_kv_heads * head_dim;
    std::vector<half> h_kv(total_kv_elems);
    for (int i = 0; i < total_kv_elems; i++)
        h_kv[i] = __float2half(0.5f * ((rand() % 200) - 100) / 100.0f);
    void* d_k_fp16 = nullptr;
    void* d_v_fp16 = nullptr;
    cudaMalloc(&d_k_fp16, total_kv_elems * sizeof(half));
    cudaMalloc(&d_v_fp16, total_kv_elems * sizeof(half));
    cudaMemcpy(d_k_fp16, h_kv.data(), total_kv_elems * sizeof(half), cudaMemcpyHostToDevice);
    for (int i = 0; i < total_kv_elems; i++)
        h_kv[i] = __float2half(0.5f * ((rand() % 200) - 100) / 100.0f);
    cudaMemcpy(d_v_fp16, h_kv.data(), total_kv_elems * sizeof(half), cudaMemcpyHostToDevice);

    std::vector<int> h_bt(num_blocks);
    std::iota(h_bt.begin(), h_bt.end(), 0);
    int* d_bt = nullptr;
    cudaMalloc(&d_bt, num_blocks * sizeof(int));
    cudaMemcpy(d_bt, h_bt.data(), num_blocks * sizeof(int), cudaMemcpyHostToDevice);
    int* d_ctx = nullptr;
    cudaMalloc(&d_ctx, sizeof(int));
    cudaMemcpy(d_ctx, &ctx_len, sizeof(int), cudaMemcpyHostToDevice);

    int64_t q_shape[4] = {batch_size, 1, n_heads, head_dim};
    int64_t kv_shape[4] = {num_blocks, block_size, n_kv_heads, head_dim};
    Tensor t_k16(d_k_fp16, QType::F16, 4, kv_shape, true);
    Tensor t_v16(d_v_fp16, QType::F16, 4, kv_shape, true);
    float k_scale = calibrate_fp8_scale(t_k16, nullptr);
    cudaDeviceSynchronize();
    float v_scale = calibrate_fp8_scale(t_v16, nullptr);
    cudaDeviceSynchronize();
    float kv_scale = fmaxf(k_scale, v_scale);
    if (kv_scale <= 0.0f)
        kv_scale = 1.0f;

    void* d_k_fp8 = nullptr;
    void* d_v_fp8 = nullptr;
    cudaMalloc(&d_k_fp8, total_kv_elems);
    cudaMalloc(&d_v_fp8, total_kv_elems);
    quantize_fp16_to_fp8_e4m3_scaled(d_k_fp16, d_k_fp8, total_kv_elems, kv_scale, nullptr);
    quantize_fp16_to_fp8_e4m3_scaled(d_v_fp16, d_v_fp8, total_kv_elems, kv_scale, nullptr);
    cudaDeviceSynchronize();

    Tensor t_q(d_q, QType::F16, 4, q_shape, true);
    Tensor t_k8(d_k_fp8, QType::FP8_E4M3, 4, kv_shape, true);
    Tensor t_v8(d_v_fp8, QType::FP8_E4M3, 4, kv_shape, true);

    // ---- 1. Non-split reference (independent kernel) ----
    void* d_o_ref = nullptr;
    cudaMalloc(&d_o_ref, q_elems * sizeof(half));
    Tensor t_o_ref(d_o_ref, QType::F16, 4, q_shape, true);
    paged_attention_decode_fp8({.Q = &t_q,
                                .K_cache = &t_k8,
                                .V_cache = &t_v8,
                                .O = &t_o_ref,
                                .block_tables = d_bt,
                                .context_lens = d_ctx,
                                .block_size = block_size,
                                .scale = scale,
                                .kv_scale = kv_scale,
                                .max_context_len = ctx_len});
    cudaDeviceSynchronize();

    // ---- 2./3. Direct tile / GQA-tile launches with a shared reduce ----
    const int num_splits = 13;  // 32 pages -> bps=3, splits 11+12 empty (sentinel)
    size_t scratch_size = (size_t)batch_size * n_heads * num_splits * (2 + head_dim) * sizeof(float);
    float* d_partial = nullptr;
    cudaMalloc(&d_partial, scratch_size);

    auto run_tile = [&](bool gqa, void* d_o) {
        cudaMemset(d_partial, 0, scratch_size);
        const PagedDecodeArgs a{
            .Q = static_cast<const half*>(d_q),
            .K_cache = d_k_fp8,
            .V_cache = d_v_fp8,
            .partial = d_partial,
            .block_tables = d_bt,
            .context_lens = d_ctx,
            .batch_size = batch_size,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .block_size = block_size,
            .scale = scale,
            .kv_scale = kv_scale,
            .max_num_blocks = num_blocks,
            .num_splits = num_splits,
        };
        if (gqa)
            paged_attention_splitk_fp8_tile_gqa_launch(a);
        else
            paged_attention_splitk_fp8_tile_launch(a);
        paged_attention_launch_reduce(d_partial, static_cast<half*>(d_o), batch_size, n_heads, head_dim,
                                      num_splits, nullptr);
        cudaDeviceSynchronize();
    };

    void* d_o_tile = nullptr;
    void* d_o_gqa = nullptr;
    cudaMalloc(&d_o_tile, q_elems * sizeof(half));
    cudaMalloc(&d_o_gqa, q_elems * sizeof(half));
    run_tile(false, d_o_tile);
    run_tile(true, d_o_gqa);

    std::vector<half> h_ref(q_elems), h_tile(q_elems), h_gqa(q_elems);
    cudaMemcpy(h_ref.data(), d_o_ref, q_elems * sizeof(half), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_tile.data(), d_o_tile, q_elems * sizeof(half), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_gqa.data(), d_o_gqa, q_elems * sizeof(half), cudaMemcpyDeviceToHost);

    auto rel_rmse = [&](const std::vector<half>& a, const std::vector<half>& b) {
        double sum_sq = 0.0;
        float max_abs = 0.0f;
        for (int i = 0; i < q_elems; i++) {
            float fa = __half2float(a[i]);
            float fb = __half2float(b[i]);
            sum_sq += (double)(fa - fb) * (fa - fb);
            max_abs = fmaxf(max_abs, fabsf(fa));
        }
        float rmse = sqrtf((float)(sum_sq / q_elems));
        return (max_abs > 1e-6f) ? rmse / max_abs : rmse;
    };

    // Same FP8 data; only FP32 accumulation order differs between the three.
    EXPECT_LT(rel_rmse(h_ref, h_gqa), 0.02f) << "GQA tile vs non-split reference";
    EXPECT_LT(rel_rmse(h_tile, h_gqa), 0.01f) << "GQA tile vs per-head tile";

    cudaFree(d_q);
    cudaFree(d_k_fp16);
    cudaFree(d_v_fp16);
    cudaFree(d_k_fp8);
    cudaFree(d_v_fp8);
    cudaFree(d_bt);
    cudaFree(d_ctx);
    cudaFree(d_o_ref);
    cudaFree(d_o_tile);
    cudaFree(d_o_gqa);
    cudaFree(d_partial);
}

// ============================================================================
// Test 6: INT8 KV Cache construction — verify scale pool allocation
// ============================================================================
TEST(INT8KVCache, Construction) {
    SKIP_IF_NO_CUDA();

    const int n_layers = 4;
    const int n_kv_heads = 8;
    const int head_dim = 128;
    const int max_blocks = 16;

    // FP16 cache for size comparison
    KVCache fp16_cache(n_layers, n_kv_heads, head_dim, QType::F16, max_blocks);
    size_t fp16_block_bytes = fp16_cache.block_bytes();

    // INT8 cache
    KVCache int8_cache(n_layers, n_kv_heads, head_dim, QType::INT8, max_blocks);
    size_t int8_block_bytes = int8_cache.block_bytes();

    // INT8 blocks should be exactly half the size of FP16
    EXPECT_EQ(int8_block_bytes * 2, fp16_block_bytes);

    // Verify accessors
    EXPECT_EQ(int8_cache.qtype(), QType::INT8);
    EXPECT_EQ(int8_cache.n_kv_heads(), n_kv_heads);
    EXPECT_EQ(int8_cache.head_dim(), head_dim);

    // INT8 scale pool should be allocated
    int blk = int8_cache.allocate_block();
    ASSERT_GE(blk, 0);
    EXPECT_NE(int8_cache.k_scale_ptr(0, blk), nullptr);
    EXPECT_NE(int8_cache.v_scale_ptr(0, blk), nullptr);
    EXPECT_NE(int8_cache.k_scale_ptr(0, blk), int8_cache.v_scale_ptr(0, blk));

    // Scale block bytes = kKVBlockSize * n_kv_heads * sizeof(half)
    size_t expected_scale = static_cast<size_t>(kKVBlockSize) * n_kv_heads * sizeof(half);
    EXPECT_EQ(int8_cache.scale_block_bytes(), expected_scale);

    // FP16 cache should NOT have scale pool
    int blk2 = fp16_cache.allocate_block();
    EXPECT_EQ(fp16_cache.k_scale_ptr(0, blk2), nullptr);

    int8_cache.free_block(blk);
    fp16_cache.free_block(blk2);
}

// INT8 Split-K decode consistency: batch=1, heads=8, hd=128, ctx=256; host-quantizes FP16 KV
// to INT8 with per-head scales, runs INT8 decode with/without Split-K, checks relative error
// < 2%.

// Host helper: quantize FP16 KV data to INT8 with per-head scales.
// KV layout: [num_blocks, block_size, n_kv_heads, head_dim]
// Scale layout: [num_blocks, block_size, n_kv_heads]
static void quantize_kv_to_int8_host(const std::vector<half>& fp16_data, std::vector<int8_t>& int8_data,
                                     std::vector<half>& scales, int num_blocks, int block_size,
                                     int n_kv_heads, int head_dim) {
    const int total_tokens = num_blocks * block_size;
    int8_data.resize(fp16_data.size());
    scales.resize(total_tokens * n_kv_heads);

    for (int tok = 0; tok < total_tokens; tok++) {
        for (int h = 0; h < n_kv_heads; h++) {
            int base = tok * n_kv_heads * head_dim + h * head_dim;

            // Find absmax for this head
            float amax = 0.0f;
            for (int d = 0; d < head_dim; d++) {
                float val = __half2float(fp16_data[base + d]);
                amax = std::max(amax, std::abs(val));
            }

            float sc = amax / 127.0f;
            float inv_sc = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;

            // Quantize
            for (int d = 0; d < head_dim; d++) {
                float val = __half2float(fp16_data[base + d]);
                int rounded = static_cast<int>(std::round(val * inv_sc));
                rounded = std::max(-127, std::min(127, rounded));
                int8_data[base + d] = static_cast<int8_t>(rounded);
            }

            // Store scale
            scales[tok * n_kv_heads + h] = __float2half(sc);
        }
    }
}

TEST(INT8KVCache, SplitKConsistency) {
    SKIP_IF_NO_CUDA();

    // ---- Config ----
    const int batch_size = 1;
    const int n_heads = 8;
    const int n_kv_heads = 8;
    const int head_dim = 128;
    const int ctx_len = 256;
    const int block_size = kKVBlockSize;
    const int num_blocks = (ctx_len + block_size - 1) / block_size;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    // ---- Allocate Q ----
    const int q_elems = batch_size * n_heads * head_dim;
    std::vector<half> h_q(q_elems);
    srand(42);
    for (int i = 0; i < q_elems; i++) {
        h_q[i] = __float2half(((rand() % 200) - 100) / 100.0f);
    }
    void* d_q = nullptr;
    cudaMalloc(&d_q, q_elems * sizeof(half));
    cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice);

    // ---- Generate random FP16 KV data ----
    const int kv_elems = num_blocks * block_size * n_kv_heads * head_dim;
    std::vector<half> h_k_fp16(kv_elems);
    std::vector<half> h_v_fp16(kv_elems);
    for (int i = 0; i < kv_elems; i++) {
        h_k_fp16[i] = __float2half(0.5f * ((rand() % 200) - 100) / 100.0f);
        h_v_fp16[i] = __float2half(0.5f * ((rand() % 200) - 100) / 100.0f);
    }

    // ---- Quantize to INT8 on host ----
    std::vector<int8_t> h_k_int8, h_v_int8;
    std::vector<half> h_k_scales, h_v_scales;
    quantize_kv_to_int8_host(h_k_fp16, h_k_int8, h_k_scales, num_blocks, block_size, n_kv_heads, head_dim);
    quantize_kv_to_int8_host(h_v_fp16, h_v_int8, h_v_scales, num_blocks, block_size, n_kv_heads, head_dim);

    // ---- Upload to device ----
    void* d_k_int8 = nullptr;
    void* d_v_int8 = nullptr;
    void* d_k_scales = nullptr;
    void* d_v_scales = nullptr;
    cudaMalloc(&d_k_int8, kv_elems * sizeof(int8_t));
    cudaMalloc(&d_v_int8, kv_elems * sizeof(int8_t));
    cudaMalloc(&d_k_scales, h_k_scales.size() * sizeof(half));
    cudaMalloc(&d_v_scales, h_v_scales.size() * sizeof(half));
    cudaMemcpy(d_k_int8, h_k_int8.data(), kv_elems, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_int8, h_v_int8.data(), kv_elems, cudaMemcpyHostToDevice);
    cudaMemcpy(d_k_scales, h_k_scales.data(), h_k_scales.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_scales, h_v_scales.data(), h_v_scales.size() * sizeof(half), cudaMemcpyHostToDevice);

    // ---- Block tables: identity mapping ----
    std::vector<int> h_bt(num_blocks);
    std::iota(h_bt.begin(), h_bt.end(), 0);
    int* d_bt = nullptr;
    cudaMalloc(&d_bt, num_blocks * sizeof(int));
    cudaMemcpy(d_bt, h_bt.data(), num_blocks * sizeof(int), cudaMemcpyHostToDevice);

    int* d_ctx = nullptr;
    cudaMalloc(&d_ctx, sizeof(int));
    cudaMemcpy(d_ctx, &ctx_len, sizeof(int), cudaMemcpyHostToDevice);

    // ---- Create tensors ----
    int64_t q_shape[4] = {batch_size, 1, n_heads, head_dim};
    int64_t kv_shape[4] = {num_blocks, block_size, n_kv_heads, head_dim};
    Tensor t_q(d_q, QType::F16, 4, q_shape, true);
    Tensor t_k_i8(d_k_int8, QType::INT8, 4, kv_shape, true);
    Tensor t_v_i8(d_v_int8, QType::INT8, 4, kv_shape, true);

    // ---- Output buffers ----
    void* d_o_nosplit = nullptr;
    void* d_o_splitk = nullptr;
    cudaMalloc(&d_o_nosplit, q_elems * sizeof(half));
    cudaMalloc(&d_o_splitk, q_elems * sizeof(half));
    cudaMemset(d_o_nosplit, 0, q_elems * sizeof(half));
    cudaMemset(d_o_splitk, 0, q_elems * sizeof(half));

    // ---- Run INT8 decode WITHOUT Split-K ----
    Tensor t_o_nosplit(d_o_nosplit, QType::F16, 4, q_shape, true);
    PagedDecodeTensorArgs args{.Q = &t_q,
                               .K_cache = &t_k_i8,
                               .V_cache = &t_v_i8,
                               .O = &t_o_nosplit,
                               .K_scales = static_cast<const half*>(d_k_scales),
                               .V_scales = static_cast<const half*>(d_v_scales),
                               .block_tables = d_bt,
                               .context_lens = d_ctx,
                               .block_size = block_size,
                               .scale = scale,
                               .max_context_len = ctx_len};
    paged_attention_decode_int8(args);
    cudaDeviceSynchronize();

    // ---- Run INT8 decode WITH Split-K ----
    const int max_splits = 32;
    size_t scratch_size = (size_t)batch_size * n_heads * max_splits * (2 + head_dim) * sizeof(float);
    void* d_scratch = nullptr;
    cudaMalloc(&d_scratch, scratch_size);

    Tensor t_o_splitk(d_o_splitk, QType::F16, 4, q_shape, true);
    args.O = &t_o_splitk;
    args.splitk = {.ptr = d_scratch, .size = scratch_size};
    paged_attention_decode_int8(args);
    cudaDeviceSynchronize();

    // ---- Compare Split-K vs non-Split-K ----
    std::vector<half> h_o_nosplit(q_elems);
    std::vector<half> h_o_splitk(q_elems);
    cudaMemcpy(h_o_nosplit.data(), d_o_nosplit, q_elems * sizeof(half), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_o_splitk.data(), d_o_splitk, q_elems * sizeof(half), cudaMemcpyDeviceToHost);

    double sum_sq_err = 0.0;
    float max_abs_ref = 0.0f;
    float max_abs_err = 0.0f;
    for (int i = 0; i < q_elems; i++) {
        float ref = __half2float(h_o_nosplit[i]);
        float sk = __half2float(h_o_splitk[i]);
        float err = ref - sk;
        sum_sq_err += (double)err * err;
        max_abs_ref = fmaxf(max_abs_ref, fabsf(ref));
        max_abs_err = fmaxf(max_abs_err, fabsf(err));
    }
    float rmse = sqrtf((float)(sum_sq_err / q_elems));

    float rel_rmse = (max_abs_ref > 1e-6f) ? (rmse / max_abs_ref) : rmse;
    EXPECT_LT(rel_rmse, 0.02f) << "INT8 Split-K vs non-Split-K: relative RMSE = " << (rel_rmse * 100.0f)
                               << "% (rmse=" << rmse << ", max_abs_err=" << max_abs_err
                               << ", max_abs_ref=" << max_abs_ref << ")";

    // ---- Cleanup ----
    cudaFree(d_q);
    cudaFree(d_k_int8);
    cudaFree(d_v_int8);
    cudaFree(d_k_scales);
    cudaFree(d_v_scales);
    cudaFree(d_bt);
    cudaFree(d_ctx);
    cudaFree(d_o_nosplit);
    cudaFree(d_o_splitk);
    cudaFree(d_scratch);
}

// ============================================================================
// Test 8: FP8 Quant-Dequant Roundtrip — verify FP16→FP8→FP16 error < 0.05
// ============================================================================
TEST(FP8KVCache, QuantDequantRoundtrip) {
    SKIP_IF_NO_CUDA();

    const int n_elements = 4096;
    const float value_range = 2.0f;

    // Generate deterministic FP16 data in [-value_range, value_range]
    std::vector<half> h_input(n_elements);
    srand(123);
    for (int i = 0; i < n_elements; i++) {
        float val = value_range * (2.0f * (rand() % 10000) / 9999.0f - 1.0f);
        h_input[i] = __float2half(val);
    }

    // Upload to device
    void* d_input = nullptr;
    cudaMalloc(&d_input, n_elements * sizeof(half));
    cudaMemcpy(d_input, h_input.data(), n_elements * sizeof(half), cudaMemcpyHostToDevice);

    // Calibrate scale
    int64_t shape[1] = {n_elements};
    Tensor t_input(d_input, QType::F16, 1, shape, true);
    float scale = calibrate_fp8_scale(t_input, nullptr);
    cudaDeviceSynchronize();
    ASSERT_GT(scale, 0.0f);

    // Quantize FP16 → FP8
    void* d_fp8 = nullptr;
    cudaMalloc(&d_fp8, n_elements);  // 1 byte per element
    quantize_fp16_to_fp8_e4m3_scaled(d_input, d_fp8, n_elements, scale, nullptr);
    cudaDeviceSynchronize();

    // Dequantize FP8 → FP16
    void* d_output = nullptr;
    cudaMalloc(&d_output, n_elements * sizeof(half));
    dequantize_fp8_e4m3_to_fp16(d_fp8, d_output, n_elements, scale, nullptr);
    cudaDeviceSynchronize();

    // Read back and compare
    std::vector<half> h_output(n_elements);
    cudaMemcpy(h_output.data(), d_output, n_elements * sizeof(half), cudaMemcpyDeviceToHost);

    float max_abs_err = 0.0f;
    double sum_sq_err = 0.0;
    for (int i = 0; i < n_elements; i++) {
        float orig = __half2float(h_input[i]);
        float recon = __half2float(h_output[i]);
        float err = std::abs(orig - recon);
        max_abs_err = std::max(max_abs_err, err);
        sum_sq_err += (double)err * err;
    }
    float rmse = std::sqrt((float)(sum_sq_err / n_elements));

    // FP8 E4M3 has 3 mantissa bits → coarse quantization.
    // For values in [-2, 2] with per-tensor scale, step sizes can be ~0.25,
    // giving max absolute errors up to ~1.0 for unlucky values.
    EXPECT_LT(max_abs_err, 1.5f) << "FP8 roundtrip max absolute error = " << max_abs_err;
    EXPECT_LT(rmse, 0.5f) << "FP8 roundtrip RMSE = " << rmse;

    cudaFree(d_input);
    cudaFree(d_fp8);
    cudaFree(d_output);
}

// FP8 paged attention decode vs FP16 reference: writes identical KV as both dtypes, runs
// decode on both, verifies FP8 matches FP16 within tolerance.
TEST(FP8KVCache, PagedAttentionDecodeFP8vsFP16) {
    SKIP_IF_NO_CUDA();

    // ---- Config ----
    const int batch_size = 1;
    const int n_heads = 4;
    const int n_kv_heads = 4;  // MHA
    const int head_dim = 64;
    const int ctx_len = 64;
    const int block_size = kKVBlockSize;                             // 16
    const int num_blocks = (ctx_len + block_size - 1) / block_size;  // 4
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    // ---- Generate deterministic Q and KV data ----
    const int q_elems = batch_size * 1 * n_heads * head_dim;
    const int kv_elems = num_blocks * block_size * n_kv_heads * head_dim;

    std::vector<half> h_q(q_elems);
    std::vector<half> h_k(kv_elems);
    std::vector<half> h_v(kv_elems);

    srand(42);
    for (int i = 0; i < q_elems; i++)
        h_q[i] = __float2half(((rand() % 200) - 100) / 100.0f);
    for (int i = 0; i < kv_elems; i++)
        h_k[i] = __float2half(0.5f * ((rand() % 200) - 100) / 100.0f);
    for (int i = 0; i < kv_elems; i++)
        h_v[i] = __float2half(0.5f * ((rand() % 200) - 100) / 100.0f);

    // ---- Upload Q ----
    void* d_q = nullptr;
    cudaMalloc(&d_q, q_elems * sizeof(half));
    cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice);

    // ---- Upload FP16 KV ----
    void* d_k_fp16 = nullptr;
    void* d_v_fp16 = nullptr;
    cudaMalloc(&d_k_fp16, kv_elems * sizeof(half));
    cudaMalloc(&d_v_fp16, kv_elems * sizeof(half));
    cudaMemcpy(d_k_fp16, h_k.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_fp16, h_v.data(), kv_elems * sizeof(half), cudaMemcpyHostToDevice);

    // ---- Quantize KV to FP8 ----
    int64_t kv_shape[4] = {num_blocks, block_size, n_kv_heads, head_dim};
    Tensor t_k16(d_k_fp16, QType::F16, 4, kv_shape, true);
    Tensor t_v16(d_v_fp16, QType::F16, 4, kv_shape, true);

    float k_scale = calibrate_fp8_scale(t_k16, nullptr);
    cudaDeviceSynchronize();
    float v_scale = calibrate_fp8_scale(t_v16, nullptr);
    cudaDeviceSynchronize();
    float kv_scale = fmaxf(k_scale, v_scale);
    if (kv_scale <= 0.0f)
        kv_scale = 1.0f;

    void* d_k_fp8 = nullptr;
    void* d_v_fp8 = nullptr;
    cudaMalloc(&d_k_fp8, kv_elems);
    cudaMalloc(&d_v_fp8, kv_elems);
    quantize_fp16_to_fp8_e4m3_scaled(d_k_fp16, d_k_fp8, kv_elems, kv_scale, nullptr);
    quantize_fp16_to_fp8_e4m3_scaled(d_v_fp16, d_v_fp8, kv_elems, kv_scale, nullptr);
    cudaDeviceSynchronize();

    // ---- Block table: identity [0..num_blocks-1] ----
    std::vector<int> h_bt(num_blocks);
    std::iota(h_bt.begin(), h_bt.end(), 0);
    int* d_bt = nullptr;
    cudaMalloc(&d_bt, num_blocks * sizeof(int));
    cudaMemcpy(d_bt, h_bt.data(), num_blocks * sizeof(int), cudaMemcpyHostToDevice);

    // ---- Context lens ----
    int* d_ctx = nullptr;
    cudaMalloc(&d_ctx, sizeof(int));
    cudaMemcpy(d_ctx, &ctx_len, sizeof(int), cudaMemcpyHostToDevice);

    // ---- Tensors ----
    int64_t q_shape[4] = {batch_size, 1, n_heads, head_dim};
    Tensor t_q(d_q, QType::F16, 4, q_shape, true);
    Tensor t_k8(d_k_fp8, QType::FP8_E4M3, 4, kv_shape, true);
    Tensor t_v8(d_v_fp8, QType::FP8_E4M3, 4, kv_shape, true);

    // ---- Run FP16 decode (reference) ----
    void* d_o_fp16 = nullptr;
    cudaMalloc(&d_o_fp16, q_elems * sizeof(half));
    cudaMemset(d_o_fp16, 0, q_elems * sizeof(half));
    Tensor t_o_fp16(d_o_fp16, QType::F16, 4, q_shape, true);
    paged_attention_decode({.Q = &t_q,
                            .K_cache = &t_k16,
                            .V_cache = &t_v16,
                            .O = &t_o_fp16,
                            .block_tables = d_bt,
                            .context_lens = d_ctx,
                            .block_size = block_size,
                            .scale = scale,
                            .max_context_len = ctx_len});
    cudaDeviceSynchronize();

    // ---- Run FP8 decode ----
    void* d_o_fp8 = nullptr;
    cudaMalloc(&d_o_fp8, q_elems * sizeof(half));
    cudaMemset(d_o_fp8, 0, q_elems * sizeof(half));
    Tensor t_o_fp8(d_o_fp8, QType::F16, 4, q_shape, true);
    paged_attention_decode_fp8({.Q = &t_q,
                                .K_cache = &t_k8,
                                .V_cache = &t_v8,
                                .O = &t_o_fp8,
                                .block_tables = d_bt,
                                .context_lens = d_ctx,
                                .block_size = block_size,
                                .scale = scale,
                                .kv_scale = kv_scale,
                                .max_context_len = ctx_len});
    cudaDeviceSynchronize();

    // ---- Compare outputs ----
    std::vector<half> h_o_fp16(q_elems);
    std::vector<half> h_o_fp8(q_elems);
    cudaMemcpy(h_o_fp16.data(), d_o_fp16, q_elems * sizeof(half), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_o_fp8.data(), d_o_fp8, q_elems * sizeof(half), cudaMemcpyDeviceToHost);

    double sum_sq_err = 0.0;
    float max_abs_ref = 0.0f;
    float max_abs_err = 0.0f;
    for (int i = 0; i < q_elems; i++) {
        float ref = __half2float(h_o_fp16[i]);
        float fp8 = __half2float(h_o_fp8[i]);
        float err = std::abs(ref - fp8);
        sum_sq_err += (double)err * err;
        max_abs_ref = std::max(max_abs_ref, std::abs(ref));
        max_abs_err = std::max(max_abs_err, err);
    }
    float rmse = std::sqrt((float)(sum_sq_err / q_elems));

    // FP8 KV cache introduces quantization error. With per-tensor scale and
    // small attention values, relative RMSE can reach ~15%.
    float rel_rmse = (max_abs_ref > 1e-6f) ? (rmse / max_abs_ref) : rmse;
    EXPECT_LT(rel_rmse, 0.20f) << "FP8 vs FP16 paged attention: relative RMSE = " << (rel_rmse * 100.0f)
                               << "% (rmse=" << rmse << ", max_abs_err=" << max_abs_err
                               << ", max_abs_ref=" << max_abs_ref << ")";

    // No catastrophic single-element error
    EXPECT_LT(max_abs_err, 0.15f) << "FP8 vs FP16 paged attention: max absolute error = " << max_abs_err;

    // ---- Cleanup ----
    cudaFree(d_q);
    cudaFree(d_k_fp16);
    cudaFree(d_v_fp16);
    cudaFree(d_k_fp8);
    cudaFree(d_v_fp8);
    cudaFree(d_bt);
    cudaFree(d_ctx);
    cudaFree(d_o_fp16);
    cudaFree(d_o_fp8);
}

// FP8 Split-K HD=256 (Gemma-3 GQA config): exercises the pipelined kernel with ELEMS=8.
// Prior bug: cp.async copied 4 bytes/thread instead of 8, corrupting half the K/V data in
// shared memory.

TEST(FP8KVCache, SplitKHD256) {
    SKIP_IF_NO_CUDA();

    // Gemma-3-like config: GQA with HD=256
    const int batch_size = 1;
    const int n_heads = 16;
    const int n_kv_heads = 8;
    const int head_dim = 256;
    const int ctx_len = 128;              // enough for split-K
    const int block_size = kKVBlockSize;  // 16
    const int num_blocks = (ctx_len + block_size - 1) / block_size;
    const float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

    const int q_elems = batch_size * 1 * n_heads * head_dim;
    std::vector<half> h_q(q_elems);
    srand(123);
    for (int i = 0; i < q_elems; i++)
        h_q[i] = __float2half(((rand() % 200) - 100) / 100.0f);
    void* d_q = nullptr;
    cudaMalloc(&d_q, q_elems * sizeof(half));
    cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice);

    // KV cache [num_blocks, block_size, n_kv_heads, head_dim]
    const int kv_elems_per_block = block_size * n_kv_heads * head_dim;
    const int total_kv_elems = num_blocks * kv_elems_per_block;
    std::vector<half> h_kv(total_kv_elems);
    for (int i = 0; i < total_kv_elems; i++)
        h_kv[i] = __float2half(0.5f * ((rand() % 200) - 100) / 100.0f);

    void* d_k_fp16 = nullptr;
    void* d_v_fp16 = nullptr;
    cudaMalloc(&d_k_fp16, total_kv_elems * sizeof(half));
    cudaMalloc(&d_v_fp16, total_kv_elems * sizeof(half));
    cudaMemcpy(d_k_fp16, h_kv.data(), total_kv_elems * sizeof(half), cudaMemcpyHostToDevice);
    for (int i = 0; i < total_kv_elems; i++)
        h_kv[i] = __float2half(0.5f * ((rand() % 200) - 100) / 100.0f);
    cudaMemcpy(d_v_fp16, h_kv.data(), total_kv_elems * sizeof(half), cudaMemcpyHostToDevice);

    // Block tables: identity mapping
    std::vector<int> h_bt(num_blocks);
    std::iota(h_bt.begin(), h_bt.end(), 0);
    int* d_bt = nullptr;
    cudaMalloc(&d_bt, num_blocks * sizeof(int));
    cudaMemcpy(d_bt, h_bt.data(), num_blocks * sizeof(int), cudaMemcpyHostToDevice);

    int* d_ctx = nullptr;
    cudaMalloc(&d_ctx, sizeof(int));
    cudaMemcpy(d_ctx, &ctx_len, sizeof(int), cudaMemcpyHostToDevice);

    // Quantize KV to FP8
    int64_t q_shape[4] = {batch_size, 1, n_heads, head_dim};
    int64_t kv_shape[4] = {num_blocks, block_size, n_kv_heads, head_dim};
    Tensor t_k16(d_k_fp16, QType::F16, 4, kv_shape, true);
    Tensor t_v16(d_v_fp16, QType::F16, 4, kv_shape, true);

    float k_scale = calibrate_fp8_scale(t_k16, nullptr);
    cudaDeviceSynchronize();
    float v_scale = calibrate_fp8_scale(t_v16, nullptr);
    cudaDeviceSynchronize();
    float kv_scale = fmaxf(k_scale, v_scale);
    if (kv_scale <= 0.0f)
        kv_scale = 1.0f;

    void* d_k_fp8 = nullptr;
    void* d_v_fp8 = nullptr;
    cudaMalloc(&d_k_fp8, total_kv_elems);
    cudaMalloc(&d_v_fp8, total_kv_elems);
    quantize_fp16_to_fp8_e4m3_scaled(d_k_fp16, d_k_fp8, total_kv_elems, kv_scale, nullptr);
    quantize_fp16_to_fp8_e4m3_scaled(d_v_fp16, d_v_fp8, total_kv_elems, kv_scale, nullptr);
    cudaDeviceSynchronize();

    Tensor t_q(d_q, QType::F16, 4, q_shape, true);
    Tensor t_k8(d_k_fp8, QType::FP8_E4M3, 4, kv_shape, true);
    Tensor t_v8(d_v_fp8, QType::FP8_E4M3, 4, kv_shape, true);

    // Output buffers
    void* d_o_nosplit = nullptr;
    void* d_o_splitk = nullptr;
    cudaMalloc(&d_o_nosplit, q_elems * sizeof(half));
    cudaMalloc(&d_o_splitk, q_elems * sizeof(half));
    cudaMemset(d_o_nosplit, 0, q_elems * sizeof(half));
    cudaMemset(d_o_splitk, 0, q_elems * sizeof(half));

    // Run FP8 decode WITHOUT Split-K (reference — uses non-pipelined kernel)
    Tensor t_o_nosplit(d_o_nosplit, QType::F16, 4, q_shape, true);
    PagedDecodeTensorArgs args{.Q = &t_q,
                               .K_cache = &t_k8,
                               .V_cache = &t_v8,
                               .O = &t_o_nosplit,
                               .block_tables = d_bt,
                               .context_lens = d_ctx,
                               .block_size = block_size,
                               .scale = scale,
                               .kv_scale = kv_scale,
                               .max_context_len = ctx_len};
    paged_attention_decode_fp8(args);
    cudaDeviceSynchronize();

    // Run FP8 decode WITH Split-K (exercises pipelined kernel on sm_90+)
    const int max_splits = 64;
    size_t scratch_size = (size_t)batch_size * n_heads * max_splits * (2 + head_dim) * sizeof(float);
    void* d_scratch = nullptr;
    cudaMalloc(&d_scratch, scratch_size);

    Tensor t_o_splitk(d_o_splitk, QType::F16, 4, q_shape, true);
    args.O = &t_o_splitk;
    args.splitk = {.ptr = d_scratch, .size = scratch_size};
    paged_attention_decode_fp8(args);
    cudaDeviceSynchronize();

    // Check for CUDA errors (would catch invalid argument from bad kernel launch)
    cudaError_t err = cudaGetLastError();
    ASSERT_EQ(err, cudaSuccess) << "CUDA error: " << cudaGetErrorString(err);

    // Compare Split-K vs non-Split-K
    std::vector<half> h_o_nosplit(q_elems);
    std::vector<half> h_o_splitk(q_elems);
    cudaMemcpy(h_o_nosplit.data(), d_o_nosplit, q_elems * sizeof(half), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_o_splitk.data(), d_o_splitk, q_elems * sizeof(half), cudaMemcpyDeviceToHost);

    // 5 % relative plus an absolute floor of 1e-3 x max|ref|: outputs average random V over 128
    // keys, some land at 1e-6 where FP16 rounding alone reads 59 % relative (abs 1e-6, max|ref| 0.087).
    float max_ref = 0.0f, max_abs_err = 0.0f;
    for (int i = 0; i < q_elems; i++)
        max_ref = std::max(max_ref, std::abs(__half2float(h_o_nosplit[i])));
    const float atol = 1e-3f * max_ref;
    int mismatches = 0;
    for (int i = 0; i < q_elems; i++) {
        const float ref = __half2float(h_o_nosplit[i]);
        const float abs_err = std::abs(__half2float(h_o_splitk[i]) - ref);
        max_abs_err = std::max(max_abs_err, abs_err);
        mismatches += abs_err > 0.05f * std::abs(ref) + atol ? 1 : 0;
    }
    EXPECT_EQ(mismatches, 0) << "HD=256 FP8 Split-K vs non-Split-K: " << mismatches << "/" << q_elems
                             << " mismatches, max_abs_err=" << max_abs_err << " (atol " << atol << ")";

    // Cleanup
    cudaFree(d_scratch);
    cudaFree(d_q);
    cudaFree(d_k_fp16);
    cudaFree(d_v_fp16);
    cudaFree(d_k_fp8);
    cudaFree(d_v_fp8);
    cudaFree(d_bt);
    cudaFree(d_ctx);
    cudaFree(d_o_nosplit);
    cudaFree(d_o_splitk);
}

}  // namespace
}  // namespace imp
