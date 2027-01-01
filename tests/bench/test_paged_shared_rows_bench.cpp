// us per launch of the verify-chunk attention, one walk per row against one walk for all rows
// (attention_paged_shared_rows.cu). 32/2 heads, head_dim 128, zero K/V, KV copies rotate over > 400 MB.

#include <gtest/gtest.h>

#include "compute/attention_paged.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "test_attention_paged_oracle_util.cuh"

namespace imp {

TEST(PagedSharedRows, VerifyChunkMicrobench) {
    constexpr int kHeads = 32, kKv = 2, kHd = 128;
    constexpr size_t kScratch = 64u << 20, kPool = 480u << 20;
    void *d_k = nullptr, *d_v = nullptr, *d_s = nullptr, *scratch = nullptr;
    ASSERT_EQ(cudaMalloc(&d_k, kPool), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_v, kPool), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_s, kPool / 8), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&scratch, kScratch), cudaSuccess);
    cudaMemset(d_k, 0, kPool);
    cudaMemset(d_v, 0, kPool);
    cudaMemset(d_s, 0x38, kPool / 8);
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cudaEvent_t t0, t1;
    cudaEventCreate(&t0);
    cudaEventCreate(&t1);
    for (const bool nvfp4 : {false, true})
        for (const int window : {0, 2048})
            for (const int ctx : {2048, 32000, 90000})
                for (const int rows : {2, 3, 5, 9, 17, 28, 33}) {
                    if (window > 0 && ctx != 90000)
                        continue;
                    const size_t slot = static_cast<size_t>(kKv) * kHd * (nvfp4 ? 1 : 4) / 2;
                    const int pool_blocks = static_cast<int>(kPool / (slot * BLOCK_SIZE));
                    const int blocks = (ctx + BLOCK_SIZE - 1) / BLOCK_SIZE;
                    const int ring = std::max(1, std::min(pool_blocks / blocks, 64));
                    std::vector<int> table(static_cast<size_t>(ring) * rows * blocks), lens(rows);
                    for (int c = 0; c < ring; ++c)
                        for (int r = 0; r < rows; ++r)
                            for (int b = 0; b < blocks; ++b)
                                table[((((static_cast<size_t>(c) * rows) + r) * blocks) + b)] = (c * blocks) +
                                                                                                b;
                    for (int r = 0; r < rows; ++r)
                        lens[r] = ctx - rows + 1 + r;
                    std::vector<half> q(static_cast<size_t>(rows) * kHeads * kHd);
                    lcg_fill(q, 7u, 1.0f);
                    void *d_q = up(q.data(), q.size() * 2), *d_o = up(q.data(), q.size() * 2);
                    int* d_bt = static_cast<int*>(up(table.data(), table.size() * sizeof(int)));
                    int* d_len = static_cast<int*>(up(lens.data(), lens.size() * sizeof(int)));
                    Tensor Q = f16_tensor(d_q, {rows, 1, kHeads, kHd}),
                           O = f16_tensor(d_o, {rows, 1, kHeads, kHd});
                    const QType qt = nvfp4 ? QType::NVFP4 : QType::F16;
                    Tensor K = raw_tensor(d_k, qt, {pool_blocks, BLOCK_SIZE, kKv, kHd});
                    Tensor V = raw_tensor(d_v, qt, {pool_blocks, BLOCK_SIZE, kKv, kHd});
                    double us[2];
                    for (const bool shared : {false, true}) {
                        float best = 1e9f;
                        for (int round = 0; round < 7; ++round) {
                            constexpr int kIters = 40;
                            cudaEventRecord(t0, stream);
                            for (int i = 0; i < kIters; ++i) {
                                const PagedDecodeTensorArgs a{
                                    .Q = &Q,
                                    .K_cache = &K,
                                    .V_cache = &V,
                                    .O = &O,
                                    .K_scales = d_s,
                                    .V_scales = d_s,
                                    .block_tables = d_bt + (static_cast<size_t>(i % ring) * rows * blocks),
                                    .context_lens = d_len,
                                    .block_size = BLOCK_SIZE,
                                    .scale = 0.0884f,
                                    .max_context_len = ctx,
                                    .sliding_window = window,
                                    .stream = stream,
                                    .max_blocks_per_seq = blocks,
                                    .splitk = {.ptr = scratch, .size = kScratch},
                                    .shared_rows = shared};
                                nvfp4 ? paged_attention_decode_nvfp4(a) : paged_attention_decode(a);
                            }
                            cudaEventRecord(t1, stream);
                            ASSERT_EQ(cudaEventSynchronize(t1), cudaSuccess);
                            float ms = 0.0f;
                            cudaEventElapsedTime(&ms, t0, t1);
                            best = std::min(best, ms / kIters);
                        }
                        us[shared ? 1 : 0] = 1000.0 * best;
                        EXPECT_TRUE(std::isfinite(read_o(d_o, 1)[0]));
                    }
                    printf("%-5s ctx %6d window %4d rows %2d: per row %8.1f us, shared %7.1f us, x%.2f\n",
                           nvfp4 ? "nvfp4" : "f16", ctx, window, rows, us[0], us[1], us[0] / us[1]);
                    for (void* p : {d_q, d_o, static_cast<void*>(d_bt), static_cast<void*>(d_len)})
                        cudaFree(p);
                }
    for (void* p : {d_k, d_v, d_s, scratch})
        cudaFree(p);
    cudaStreamDestroy(stream);
}

}  // namespace imp
