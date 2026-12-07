// post_decode_step_kernel scans the stop ids with the whole block (token_is_stop): every position of a
// 994-id list (Nemotron-3-Nano: chat stops + banned specials) must be found at 256 threads, and at 1.

#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "runtime/stop_id_scan.cuh"

#include "test_cuda_skip.h"

namespace {

__global__ void scan_kernel(const int32_t* tokens, int n_tokens, const int32_t* stop_ids, int n_stop_ids,
                            int eos_id, int* out) {
    for (int t = 0; t < n_tokens; ++t) {
        const bool hit = imp::token_is_stop(tokens[t], eos_id, stop_ids, n_stop_ids);
        if (threadIdx.x == 0)
            out[t] = hit ? 1 : 0;
    }
}

std::vector<int> run_scan(const std::vector<int32_t>& tokens, const std::vector<int32_t>& stop_ids,
                          int threads, int eos_id = -7) {
    int32_t* d_tok = nullptr;
    int32_t* d_stop = nullptr;
    int* d_out = nullptr;
    EXPECT_EQ(cudaMalloc(&d_tok, tokens.size() * sizeof(int32_t)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_stop, std::max<size_t>(1, stop_ids.size()) * sizeof(int32_t)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_out, tokens.size() * sizeof(int)), cudaSuccess);
    cudaMemcpy(d_tok, tokens.data(), tokens.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (!stop_ids.empty())
        cudaMemcpy(d_stop, stop_ids.data(), stop_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
    scan_kernel<<<1, threads>>>(d_tok, static_cast<int>(tokens.size()), d_stop,
                                static_cast<int>(stop_ids.size()), eos_id, d_out);
    EXPECT_EQ(cudaGetLastError(), cudaSuccess);
    std::vector<int> out(tokens.size(), -1);
    EXPECT_EQ(cudaMemcpy(out.data(), d_out, out.size() * sizeof(int), cudaMemcpyDeviceToHost), cudaSuccess);
    cudaFree(d_tok);
    cudaFree(d_stop);
    cudaFree(d_out);
    return out;
}

}  // namespace

TEST(StopIdScan, EveryPositionFoundAtEveryBlockWidth) {
    SKIP_IF_NO_CUDA();
    // 994 ids, as on Nemotron-3-Nano; ids 3 * i + 7 so the gaps are not stop ids.
    std::vector<int32_t> stop_ids(994);
    for (int i = 0; i < 994; ++i)
        stop_ids[i] = (3 * i) + 7;
    std::vector<int32_t> tokens;
    std::vector<int> want;
    for (int i = 0; i < 994; ++i) {
        tokens.push_back(stop_ids[i]);
        want.push_back(1);
        tokens.push_back(stop_ids[i] + 1);
        want.push_back(0);
    }
    tokens.push_back(-1);
    want.push_back(0);
    for (int threads : {256, 1, 32, 1024})
        EXPECT_EQ(run_scan(tokens, stop_ids, threads), want) << threads << " threads";
}

TEST(StopIdScan, EmptyAndShortListsAtFullBlock) {
    SKIP_IF_NO_CUDA();
    EXPECT_EQ(run_scan({0, 5, -1}, {}, 256), (std::vector<int>{0, 0, 0}));
    EXPECT_EQ(run_scan({0, 5, -1}, {}, 256, 5), (std::vector<int>{0, 1, 0}));
    EXPECT_EQ(run_scan({5, 6, 9}, {9, 5}, 256, 6), (std::vector<int>{1, 1, 1}));
    EXPECT_EQ(run_scan({5, 6, 9}, {9, 5}, 256), (std::vector<int>{1, 0, 1}));
}
