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

constexpr int kLayers = 3, kKv = 2, kHd = 128, kBlocks = 4, kSwaBlocks = 3;

// One K, V or scale section of a layer, every byte tagged by section, row and column.
struct Section {
    void* ptr;
    size_t row_bytes;
    int rows, id;
    const KvRowMoves* moves;
};
uint8_t tag(int id, int row, size_t c) {
    return static_cast<uint8_t>((id * 91) + (row * 37) + (c * 13) + (c >> 5));
}

// Fills every section, moves, compares every byte.
void check_moves(KVCache& cache, const KvRowMoves& rows, const KvRowMoves* swa) {
    const int bs = cache.block_size();
    const bool nvfp4 = cache.qtype() == QType::NVFP4;
    std::vector<Section> sections;
    for (int l = 0; l < kLayers; ++l) {
        const bool w = cache.layer_is_swa(l);
        const int n = (w ? kSwaBlocks : kBlocks) * bs;
        const KvRowMoves* m = w ? swa : &rows;
        const size_t row = nvfp4 ? kKv * kHd / 2 : kKv * kHd * 2;
        for (void* p : {cache.k_ptr(l, 0), cache.v_ptr(l, 0)})
            sections.push_back({p, row, n, static_cast<int>(sections.size()), m});
        if (nvfp4)
            for (void* p : {cache.k_scale_ptr(l, 0), cache.v_scale_ptr(l, 0)})
                sections.push_back({p, kKv * kHd / 16, n, static_cast<int>(sections.size()), m});
    }
    std::vector<uint8_t> host;
    for (const Section& s : sections) {
        host.resize(s.rows * s.row_bytes);
        for (size_t i = 0; i < host.size(); ++i)
            host[i] = tag(s.id, static_cast<int>(i / s.row_bytes), i % s.row_bytes);
        ASSERT_EQ(cudaMemcpy(s.ptr, host.data(), host.size(), cudaMemcpyHostToDevice), cudaSuccess);
    }
    ASSERT_TRUE(kv_move_rows(cache, rows, swa, nullptr));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    for (const Section& s : sections) {
        host.resize(s.rows * s.row_bytes);
        ASSERT_EQ(cudaMemcpy(host.data(), s.ptr, host.size(), cudaMemcpyDeviceToHost), cudaSuccess);
        int wrong = 0;
        for (int r = 0; r < s.rows; ++r) {
            const int* end = s.moves->dst + s.moves->n;
            const int* it = std::find(s.moves->dst, end, r);
            const int from = it == end ? r : s.moves->src[it - s.moves->dst];
            for (size_t c = 0; c < s.row_bytes; ++c)
                wrong += host[(r * s.row_bytes) + c] != tag(s.id, from, c);
        }
        EXPECT_EQ(wrong, 0) << "section " << s.id;
    }
}

// Row 14 -> 13, 17 -> 14 (block 1 to block 0), 20 -> 15: sources overlap destinations.
constexpr KvRowMoves kRows{.src = {14, 17, 20}, .dst = {13, 14, 15}, .n = 3};

TEST(KvRowMove, MoveRowsReadsAllBeforeWriting) {
    SKIP_IF_NO_CUDA();
    for (const QType qt : {QType::F16, QType::NVFP4}) {
        KVCache cache(kLayers, kKv, kHd, qt, kBlocks);
        check_moves(cache, kRows, nullptr);
        EXPECT_FALSE(kv_move_rows(cache, kRows, &kRows, nullptr)) << "window rows without a window group";
    }
    KVCache fp8(kLayers, kKv, kHd, QType::FP8_E4M3, kBlocks);
    EXPECT_FALSE(kv_move_rows(fp8, kRows, nullptr, nullptr));
}

// Window layers hold the same slots under other block ids.
TEST(KvRowMove, WindowLayersMoveInTheirOwnBlocks) {
    SKIP_IF_NO_CUDA();
    constexpr KvRowMoves swa{.src = {46, 1, 4}, .dst = {45, 46, 47}, .n = 3};
    const std::vector<int> kv(kLayers, kKv), hd(kLayers, kHd);
    for (const QType qt : {QType::F16, QType::NVFP4}) {
        KVCache cache(kLayers, kv, hd, qt, kBlocks, kKVBlockSize, nullptr, {1, 0, 1}, kSwaBlocks);
        check_moves(cache, kRows, &swa);
        EXPECT_FALSE(kv_move_rows(cache, kRows, nullptr, nullptr)) << "window layers left out";
    }
}

}  // namespace
}  // namespace imp
