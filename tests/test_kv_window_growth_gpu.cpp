// Window KV on demand (src/memory/kv_window_growth.cpp): a pool opens with the planned windows, backs more
// when a sequence needs them and gives the unused part back. GPU (VMM) tests, test-kv.

#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/vram_query.h"

#include <cstdint>
#include <ctime>
#include <memory>
#include <numeric>
#include <vector>

#include "test_cuda_skip.h"

using namespace imp;

namespace {

constexpr int kStart = 100;    // window blocks backed from the start
constexpr int kWindows = 600;  // and at most

// 4 layers, 2 of them windowed. One global and one window block are 128 KiB each.
std::unique_ptr<KVCache> make_cache(int blocks, int ceiling) {
    const std::vector<int> nkv(4, 8), hd(4, 128);
    return std::make_unique<KVCache>(/*n_layers=*/4, nkv, hd, QType::F16, blocks, /*block_size=*/16,
                                     /*alloc=*/nullptr, std::vector<char>{0, 1, 0, 1}, kWindows, ceiling,
                                     kStart);
}

int nonzero(const void* dev, size_t bytes) {
    std::vector<uint8_t> host(bytes, 0xFF);
    EXPECT_EQ(cudaMemcpy(host.data(), dev, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
    int n = 0;
    for (const uint8_t b : host)
        n += b != 0;
    return n;
}

TEST(KvWindowGrowth, OpensThePlannedWindowsAndBacksMoreOnDemand) {
    SKIP_IF_NO_CUDA();
    auto cache = make_cache(/*blocks=*/8, /*ceiling=*/1024);
    if (!cache->growable())
        GTEST_SKIP() << "no VMM backend on this device";
    KVPoolGrowth& growth = cache->growth();
    EXPECT_EQ(growth.window_blocks(), kStart);
    EXPECT_EQ(cache->num_free_swa_blocks(), kStart) << "an id without memory must not be handed out";

    std::vector<int> held;
    for (int i = 0; i < kStart; ++i)
        held.push_back(cache->allocate_swa_block());
    EXPECT_LT(cache->allocate_swa_block(), 0);
    ASSERT_EQ(growth.grow_windows_to(300), 300);
    const int fresh = cache->allocate_swa_block();
    ASSERT_EQ(fresh, kStart) << "the lowest free id";
    ASSERT_EQ(cudaMemset(cache->k_ptr(1, 299), 0x5E, cache->block_bytes()), cudaSuccess);
    ASSERT_EQ(cudaMemset(cache->v_ptr(3, fresh), 0x2D, cache->block_bytes()), cudaSuccess);
    EXPECT_GE(growth.try_grow_to(64), 64) << "global growth beside partly backed windows";
    EXPECT_EQ(nonzero(cache->v_ptr(3, fresh), cache->block_bytes()), static_cast<int>(cache->block_bytes()))
        << "growth touched a live window";

    EXPECT_EQ(growth.release_windows(0), 300 - (fresh + 1)) << "a held window stays";
    cache->free_swa_block(fresh);
    for (const int id : held)
        cache->free_swa_block(id);
    EXPECT_EQ(growth.release_windows(0), 1);
    EXPECT_EQ(growth.window_blocks(), kStart) << "never below the planned windows";
    ASSERT_EQ(growth.grow_windows_to(kWindows + 50), kWindows) << "capped";
    EXPECT_EQ(nonzero(cache->k_ptr(1, 299), cache->block_bytes()), 0) << "handed out again zeroed";
}

// One long chat filled the card. While it runs a further sequence waits and nothing of it is touched; once it
// is only cached, the end of its context makes room and its beginning stays reusable.
TEST(KvWindowGrowth, ANewSequenceTakesRoomFromCachedContextOnly) {
    SKIP_IF_NO_CUDA();
    vram_budget_install(1024);
    auto cache = make_cache(/*blocks=*/64, /*ceiling=*/16384);
    if (!cache->growable())
        GTEST_SKIP() << "no VMM backend on this device";
    KVCache* kvc = cache.get();
    KVCacheManager mgr(std::move(cache));
    mgr.set_prefix_caching_enabled(true);
    mgr.swa().enable_sizing(/*window_tokens=*/512, /*slack_tokens=*/64);
    mgr.swa().set_slot_blocks(/*per_seq=*/50, /*shared=*/0);  // kStart holds two sequences
    EXPECT_TRUE(mgr.admit_window_slot(/*running=*/1, true));
    EXPECT_EQ(kvc->growth().window_blocks(), kStart);

    const int full = kvc->growth().try_grow_to_now(16384);
    ASSERT_GT(full, 256);
    ASSERT_LT(full, 16384) << "the budget must bind";
    std::vector<int32_t> tokens(static_cast<size_t>(full) * 16);
    std::iota(tokens.begin(), tokens.end(), 1000);
    ASSERT_EQ(mgr.allocate_blocks_with_prefix(0, tokens), 0);
    EXPECT_FALSE(mgr.admit_window_slot(2, true)) << "the running chat holds every block";
    EXPECT_EQ(kvc->total_blocks(), full);
    EXPECT_EQ(kvc->growth().keep_for_windows(150, /*max_tail=*/4), -1)
        << "4 blocks free no driver allocation";

    mgr.register_block_hashes(0, tokens);
    mgr.free_sequence(0);
    ASSERT_EQ(mgr.num_reclaimable_cached_blocks(), full);
    EXPECT_TRUE(mgr.admit_window_slot(1, true)) << "a sequence left: no retry pause, and the planned fit";
    bool third = false;
    for (int i = 0; i < 200 && !third; ++i) {  // past the 100 ms pause of the refusal above
        third = mgr.admit_window_slot(2, true);
        if (!third)
            (void)cudaDeviceSynchronize();
        struct timespec ms = {0, 2000000};
        nanosleep(&ms, nullptr);
    }
    EXPECT_TRUE(third);
    EXPECT_GE(kvc->growth().window_blocks(), 150);
    EXPECT_LT(kvc->total_blocks(), full);
    tokens.resize(tokens.size() / 2);
    EXPECT_GT(mgr.allocate_blocks_with_prefix(1, tokens), 0) << "the start of the chat is still cached";
    mgr.free_sequence(1);

    // The other direction: the pool takes the unused windows back before it drops cached context.
    mgr.swa().note_running(0);
    EXPECT_GT(mgr.swa().reclaim(), 0);
    EXPECT_EQ(kvc->growth().window_blocks(), kStart);
    vram_budget_install(0);
}

}  // namespace
