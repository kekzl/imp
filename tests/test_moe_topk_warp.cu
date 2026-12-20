#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#include "compute/moe_topk_block.cuh"
using namespace imp;

namespace {

// One block per row: the warp, block and rank (n_experts <= BLOCK_SIZE) forms over the same scores.
__global__ void topk_both_kernel(const float* scores, const float* unbiased, int n_experts, int top_k,
                                 int32_t* idx_warp, float* val_warp, int32_t* idx_block, float* val_block,
                                 int32_t* idx_rank, float* val_rank) {
    __shared__ float s_sel[512];
    __shared__ int32_t s_idx[3][32];
    __shared__ float s_val[3][32];
    const float* row = scores + static_cast<size_t>(blockIdx.x) * n_experts;
    const float* ub = unbiased ? unbiased + static_cast<size_t>(blockIdx.x) * n_experts : nullptr;
    for (int i = threadIdx.x; i < n_experts; i += blockDim.x)
        s_sel[i] = row[i];
    __syncthreads();
    topk_select_warp(s_sel, ub, n_experts, top_k, s_idx[0], s_val[0]);
    topk_select_block_wide(s_sel, ub, n_experts, top_k, s_idx[1], s_val[1]);
    if (n_experts <= BLOCK_SIZE)
        topk_select_rank(s_sel, ub, n_experts, top_k, s_idx[2], s_val[2]);
    if (threadIdx.x < top_k) {
        const size_t o = (static_cast<size_t>(blockIdx.x) * top_k) + threadIdx.x;
        idx_warp[o] = s_idx[0][threadIdx.x];
        val_warp[o] = s_val[0][threadIdx.x];
        idx_block[o] = s_idx[1][threadIdx.x];
        val_block[o] = s_val[1][threadIdx.x];
        idx_rank[o] = n_experts <= BLOCK_SIZE ? s_idx[2][threadIdx.x] : s_idx[1][threadIdx.x];
        val_rank[o] = n_experts <= BLOCK_SIZE ? s_val[2][threadIdx.x] : s_val[1][threadIdx.x];
    }
}

uint32_t g_seed = 99u;
uint32_t rnd() {
    g_seed = (g_seed * 1664525u) + 1013904223u;
    return g_seed >> 8;
}

}  // namespace

// Rows of 4 score kinds (distinct, 4 levels = heavy ties, half -inf as a group mask, all equal) for
// 60 / 128 / 256 / 512 experts and top-k 1 / 8 / 10 / 24, with and without unbiased weights: every
// index and value of the warp and rank forms equal to the block form's.
TEST(MoeTopkWarp, PicksWhatTheBlockFormPicks) {
    const int rows = 64;
    for (const int ne : {60, 128, 256, 512}) {
        for (const int k : {1, 8, 10, 24}) {
            for (const bool with_ub : {false, true}) {
                std::vector<float> s(static_cast<size_t>(rows) * ne), ub(s.size());
                for (int r = 0; r < rows; ++r)
                    for (int e = 0; e < ne; ++e) {
                        float v = static_cast<float>(rnd()) / 16777216.0f;
                        switch (r % 4) {
                            case 1:
                                v = static_cast<float>(rnd() % 4);
                                break;
                            case 2:
                                v = (e % 2) ? -INFINITY : static_cast<float>(rnd() % 3);
                                break;
                            case 3:
                                v = 0.5f;
                                break;
                            default:
                                break;
                        }
                        s[(static_cast<size_t>(r) * ne) + e] = v;
                        ub[(static_cast<size_t>(r) * ne) + e] = static_cast<float>(rnd() % 1000);
                    }
                float *d_s = nullptr, *d_ub = nullptr, *d_vw = nullptr, *d_vb = nullptr, *d_vr = nullptr;
                int32_t *d_iw = nullptr, *d_ib = nullptr, *d_ir = nullptr;
                const size_t o = static_cast<size_t>(rows) * k;
                ASSERT_EQ(cudaMalloc(&d_s, s.size() * 4), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_ub, ub.size() * 4), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_vw, o * 4), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_vb, o * 4), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_iw, o * 4), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_ib, o * 4), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_vr, o * 4), cudaSuccess);
                ASSERT_EQ(cudaMalloc(&d_ir, o * 4), cudaSuccess);
                cudaMemcpy(d_s, s.data(), s.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_ub, ub.data(), ub.size() * 4, cudaMemcpyHostToDevice);
                topk_both_kernel<<<rows, BLOCK_SIZE>>>(d_s, with_ub ? d_ub : nullptr, ne, k, d_iw, d_vw, d_ib,
                                                       d_vb, d_ir, d_vr);
                ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
                std::vector<int32_t> iw(o), ib(o), ir(o);
                std::vector<float> vw(o), vb(o), vr(o);
                cudaMemcpy(iw.data(), d_iw, o * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(ib.data(), d_ib, o * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(vw.data(), d_vw, o * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(vb.data(), d_vb, o * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(ir.data(), d_ir, o * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(vr.data(), d_vr, o * 4, cudaMemcpyDeviceToHost);
                for (size_t q = 0; q < o; ++q)
                    if (iw[q] != ib[q]) {
                        ADD_FAILURE() << "row " << q / k << " (kind " << (q / k) % 4 << ") pick " << q % k
                                      << ": warp " << iw[q] << " block " << ib[q];
                        break;
                    }
                EXPECT_EQ(iw, ib) << "experts " << ne << ", top-k " << k << (with_ub ? ", unbiased" : "");
                EXPECT_EQ(std::memcmp(vw.data(), vb.data(), o * 4), 0)
                    << "experts " << ne << ", top-k " << k << (with_ub ? ", unbiased" : "");
                EXPECT_EQ(ir, ib) << "rank form, experts " << ne << ", top-k " << k
                                  << (with_ub ? ", unbiased" : "");
                EXPECT_EQ(std::memcmp(vr.data(), vb.data(), o * 4), 0)
                    << "rank form, experts " << ne << ", top-k " << k << (with_ub ? ", unbiased" : "");
                for (void* p : {static_cast<void*>(d_s), static_cast<void*>(d_ub), static_cast<void*>(d_vw),
                                static_cast<void*>(d_vb), static_cast<void*>(d_iw), static_cast<void*>(d_ib),
                                static_cast<void*>(d_vr), static_cast<void*>(d_ir)})
                    cudaFree(p);
            }
        }
    }
}
