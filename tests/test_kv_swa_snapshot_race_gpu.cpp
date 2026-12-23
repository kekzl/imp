// Two SWA window snapshots queued on one stream (KvSwaTables::fence_snapshot). GPU lane (test-kv).

#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"

#include <chrono>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

#include "test_cuda_skip.h"

namespace imp {
namespace {

// Two cold prompts can reach their snapshot boundary in one step, with the first copy still queued behind the
// forward: the second pack must not rewrite the descriptors the first one reads (as #548).
TEST(KVCacheManagerTest, SwaSnapshotSecondPackWaitsForTheFirst) {
    SKIP_IF_NO_CUDA();

    // 32 windowed layers x 65 blocks x (K, V) = 4160 descriptors, 100 KB: the driver copies a few hundred
    // bytes at the call, and then nothing is left to race.
    constexpr int bs = 16, kSwaLayers = 32, kWindow = 64, kBlocks = 80, kTokens = kBlocks * bs;
    std::vector<int> nkv(kSwaLayers + 1, 1), hd(kSwaLayers + 1, 16);
    std::vector<char> is_swa(kSwaLayers + 1, 1);
    is_swa.back() = 0;
    auto cache = std::make_unique<KVCache>(kSwaLayers + 1, nkv, hd, QType::F16, 256, bs, nullptr, is_swa,
                                           /*swa_max*/ 160);
    KVCache* raw = cache.get();
    KVCacheManager mgr(std::move(cache));
    mgr.swa().enable_sizing(kWindow * bs, bs);
    const int first = mgr.swa().first_live_block(kTokens);
    ASSERT_TRUE(mgr.swa().enable_snapshots());
    const size_t kvb = raw->block_bytes(0);
    void* slab[2] = {};
    for (int s = 0; s < 2; ++s) {
        ASSERT_TRUE(mgr.allocate_blocks(s, kBlocks));
        ASSERT_TRUE(mgr.swa().prepare(s, kTokens));
        for (int b = first; b < kBlocks; ++b)
            ASSERT_EQ(cudaMemset(raw->k_ptr(0, mgr.swa().table(s)[b]), 0x11 * (s + 1), kvb), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&slab[s], mgr.swa().snapshot_bytes()), cudaSuccess);
    }
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    // The first launch loads the kernel and waits for the stream, which hides the race.
    ASSERT_TRUE(mgr.swa().snapshot_pack(1, kTokens, slab[0], stream));
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    ASSERT_EQ(cudaLaunchHostFunc(
                  stream, [](void*) { std::this_thread::sleep_for(std::chrono::milliseconds(200)); },
                  nullptr),
              cudaSuccess);
    ASSERT_TRUE(mgr.swa().snapshot_pack(0, kTokens, slab[0], stream));
    ASSERT_TRUE(mgr.swa().snapshot_pack(1, kTokens, slab[1], stream));
    ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
    for (int s = 0; s < 2; ++s) {
        unsigned char got = 0;
        ASSERT_EQ(cudaMemcpy(&got, slab[s], 1, cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(got, 0x11 * (s + 1)) << "slab " << s << " holds the other sequence's window";
        cudaFree(slab[s]);
        mgr.free_sequence(s);
    }
    cudaStreamDestroy(stream);
}

}  // namespace
}  // namespace imp
