// kv_move_rows: the accepted path of a draft tree goes to consecutive KV rows. GPU lane.

#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include "core/tensor.h"
#include "memory/kv_cache.h"
#include "memory/kv_row_move.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "test_cuda_skip.h"

namespace imp {
namespace {

// The accepted path of a draft tree moves to consecutive rows: sources overlap destinations, all layers, K
// and V.
TEST(KvRowMove, MoveRowsReadsAllBeforeWriting) {
    SKIP_IF_NO_CUDA();
    constexpr int kLayers = 3, kKv = 2, kHd = 128, kBlocks = 4, kRow = kKv * kHd;
    KVCache cache(kLayers, kKv, kHd, QType::F16, kBlocks);
    const int rows = kBlocks * cache.block_size();
    const auto section = [&](int layer, bool is_v) {
        return is_v ? cache.v_ptr(layer, 0) : cache.k_ptr(layer, 0);
    };
    const auto tag = [&](int layer, bool is_v, int row, int c) {
        return static_cast<uint16_t>((layer * 20011) + (is_v ? 7919 : 0) + (row * 257) + c);
    };
    std::vector<uint16_t> host(static_cast<size_t>(rows) * kRow);
    for (int l = 0; l < kLayers; ++l)
        for (const bool is_v : {false, true}) {
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < kRow; ++c)
                    host[(static_cast<size_t>(r) * kRow) + c] = tag(l, is_v, r, c);
            ASSERT_EQ(cudaMemcpy(section(l, is_v), host.data(), host.size() * 2, cudaMemcpyHostToDevice),
                      cudaSuccess);
        }
    // Row 14 -> 13, 17 -> 14 (block 1 to block 0), 20 -> 15.
    const std::vector<int> src{14, 17, 20}, dst{13, 14, 15};
    ASSERT_TRUE(kv_move_rows(cache, src.data(), dst.data(), 3, nullptr));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (int l = 0; l < kLayers; ++l)
        for (const bool is_v : {false, true}) {
            ASSERT_EQ(cudaMemcpy(host.data(), section(l, is_v), host.size() * 2, cudaMemcpyDeviceToHost),
                      cudaSuccess);
            int wrong = 0;
            for (int r = 0; r < rows; ++r) {
                const auto it = std::find(dst.begin(), dst.end(), r);
                const int from = it == dst.end() ? r : src[it - dst.begin()];
                for (int c = 0; c < kRow; ++c)
                    wrong += host[(static_cast<size_t>(r) * kRow) + c] != tag(l, is_v, from, c);
            }
            EXPECT_EQ(wrong, 0) << "layer " << l << (is_v ? " V" : " K");
        }
    KVCache fp8(kLayers, kKv, kHd, QType::FP8_E4M3, kBlocks);
    EXPECT_FALSE(kv_move_rows(fp8, src.data(), dst.data(), 3, nullptr));
}

}  // namespace
}  // namespace imp
