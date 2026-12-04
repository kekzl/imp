// RecurrentSnapshotStore (hybrid SSM/GDN prefix-cache snapshots): plain LRU over fixed-size
// device buffers, but an entry handed to a request (shared_ptr) must keep its device buffer
// valid across eviction, and be recycled, not leaked, once the holder releases it.

#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include "memory/host_pinned.h"
#include "memory/recurrent_snapshot_store.h"

#include <cstdint>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "test_cuda_skip.h"

namespace imp {
namespace {

constexpr size_t kEntryBytes = 4096;

// Device buffer filled with a marker byte, for save() sources.
struct DeviceSrc {
    void* d = nullptr;
    explicit DeviceSrc(uint8_t marker) {
        EXPECT_EQ(cudaMalloc(&d, kEntryBytes), cudaSuccess);
        std::vector<uint8_t> h(kEntryBytes, marker);
        EXPECT_EQ(cudaMemcpy(d, h.data(), kEntryBytes, cudaMemcpyHostToDevice), cudaSuccess);
    }
    ~DeviceSrc() { cudaFree(d); }
};

static std::vector<uint8_t> ReadEntry(const RecurrentSnapshotEntry& e) {
    std::vector<uint8_t> h(kEntryBytes);
    // cudaMemcpyDefault: device slab or pinned host memory (host-tier entry).
    EXPECT_EQ(cudaMemcpy(h.data(), e.data, kEntryBytes, cudaMemcpyDefault), cudaSuccess);
    return h;
}

// Host tier: a device eviction moves the entry to pinned host memory instead
// of dropping it; find() serves it with on_host, byte-exact; the host tier
// has its own LRU; a held host entry stays valid after its own eviction.
TEST(RecurrentSnapshotStoreTest, EvictedEntriesMoveToHostTierAndRestore) {
    SKIP_IF_NO_CUDA();
    RecurrentSnapshotStore store;
    store.set_host_spare(0);
    store.init(kEntryBytes, 1 * kEntryBytes, /*host_budget_bytes=*/2 * kEntryBytes);
    ASSERT_EQ(store.capacity(), 1);
    ASSERT_EQ(store.host_capacity(), 2);
    DeviceSrc a(0x11), b(0x22), c(0x33), d(0x44);
    ASSERT_TRUE(store.save(1, 32, a.d, nullptr));
    ASSERT_TRUE(store.save(2, 64, b.d, nullptr));  // evicts 1 -> host
    cudaStreamSynchronize(nullptr);
    EXPECT_EQ(store.size(), 1);
    EXPECT_EQ(store.host_size(), 1);
    auto e1 = store.find(1);
    ASSERT_NE(e1, nullptr);
    EXPECT_TRUE(e1->on_host);
    EXPECT_EQ(e1->n_tokens, 32);
    EXPECT_EQ(ReadEntry(*e1), std::vector<uint8_t>(kEntryBytes, 0x11));
    auto e2 = store.find(2);
    ASSERT_NE(e2, nullptr);
    EXPECT_FALSE(e2->on_host);
    e2.reset();
    ASSERT_TRUE(store.save(3, 96, c.d, nullptr));  // evicts 2 -> host (host: 1, 2)
    cudaStreamSynchronize(nullptr);
    EXPECT_EQ(store.host_size(), 2);
    // Evicting 3 needs a host buffer: host LRU head 1 is HELD (e1), so its
    // buffer does not come back and the tier keeps evicting - 2 recycles.
    ASSERT_TRUE(store.save(4, 128, d.d, nullptr));
    cudaStreamSynchronize(nullptr);
    EXPECT_EQ(store.host_size(), 1);
    EXPECT_EQ(store.find(1), nullptr) << "host tier LRU must evict the oldest host entry";
    EXPECT_EQ(store.find(2), nullptr) << "a held head releases no buffer, the next entry goes too";
    auto e3 = store.find(3);
    ASSERT_NE(e3, nullptr);
    EXPECT_TRUE(e3->on_host);
    EXPECT_EQ(ReadEntry(*e3), std::vector<uint8_t>(kEntryBytes, 0x33));
    // The held host entry e1 stays byte-valid after its eviction from the tier.
    EXPECT_EQ(ReadEntry(*e1), std::vector<uint8_t>(kEntryBytes, 0x11));
    e1.reset();                                     // its pinned buffer recycles now
    ASSERT_TRUE(store.save(5, 160, a.d, nullptr));  // evicts 4 -> host without touching 3
    cudaStreamSynchronize(nullptr);
    EXPECT_EQ(store.host_size(), 2);
    EXPECT_NE(store.find(3), nullptr);
    EXPECT_NE(store.find(4), nullptr);
    // Duplicate key already in the host tier: no-op success, not a second copy.
    EXPECT_TRUE(store.save(3, 96, a.d, nullptr));
    cudaStreamSynchronize(nullptr);
    EXPECT_EQ(ReadEntry(*store.find(3)), std::vector<uint8_t>(kEntryBytes, 0x33));
    store.clear();
    EXPECT_EQ(store.size(), 0);
    EXPECT_EQ(store.host_size(), 0);
}

// After warmup the engine hands the host tier back: the entries go, the free pinned slabs are released
// (a slab an entry holder still has is not), and the tier pins again on the next eviction.
TEST(RecurrentSnapshotStoreTest, ReleaseHostTierFreesItsPinnedSlabs) {
    SKIP_IF_NO_CUDA();
    const auto pinned = [] {
        size_t b = 0;
        for (const HostPinnedSite& s : host_pinned_sites())
            b += s.site == "recurrent_snapshots" ? s.bytes : 0;
        return b;
    };
    const size_t before = pinned();
    RecurrentSnapshotStore store;
    store.set_host_spare(0);
    store.init(kEntryBytes, 1 * kEntryBytes, /*host_budget_bytes=*/3 * kEntryBytes);
    DeviceSrc a(0x11), b(0x22), c(0x33), d(0x44);
    ASSERT_TRUE(store.save(1, 32, a.d, nullptr));
    ASSERT_TRUE(store.save(2, 64, b.d, nullptr));
    ASSERT_TRUE(store.save(3, 96, c.d, nullptr));
    cudaStreamSynchronize(nullptr);
    ASSERT_EQ(store.host_size(), 2);
    EXPECT_EQ(pinned() - before, 2 * kEntryBytes);
    auto held = store.find(1);  // a request still holds this host entry
    ASSERT_NE(held, nullptr);
    ASSERT_TRUE(held->on_host);
    EXPECT_EQ(store.release_host_tier(), 1);
    EXPECT_EQ(store.size(), 0);
    EXPECT_EQ(store.host_size(), 0);
    EXPECT_EQ(pinned() - before, 1 * kEntryBytes);
    EXPECT_EQ(ReadEntry(*held), std::vector<uint8_t>(kEntryBytes, 0x11));
    held.reset();  // its slab returns to the pool
    // The tier works again: an eviction lands on the host and restores byte-exact.
    // The tier pins up to its 3 slabs again: the released one is no longer counted as held.
    ASSERT_TRUE(store.save(4, 128, d.d, nullptr));
    ASSERT_TRUE(store.save(5, 160, a.d, nullptr));
    ASSERT_TRUE(store.save(6, 192, b.d, nullptr));
    ASSERT_TRUE(store.save(7, 224, c.d, nullptr));
    cudaStreamSynchronize(nullptr);
    ASSERT_EQ(store.host_size(), 3);
    EXPECT_EQ(pinned() - before, 3 * kEntryBytes);
    auto e4 = store.find(4);
    ASSERT_NE(e4, nullptr);
    EXPECT_TRUE(e4->on_host);
    EXPECT_EQ(ReadEntry(*e4), std::vector<uint8_t>(kEntryBytes, 0x44));
}

TEST(RecurrentSnapshotStoreTest, SaveFindRoundTrip) {
    SKIP_IF_NO_CUDA();
    RecurrentSnapshotStore store;
    store.set_host_spare(0);
    store.init(kEntryBytes, 4 * kEntryBytes);
    ASSERT_TRUE(store.enabled());
    ASSERT_EQ(store.capacity(), 4);

    DeviceSrc src(0xAB);
    ASSERT_TRUE(store.save(/*key=*/111, /*n_tokens=*/32, src.d, /*stream=*/nullptr));
    cudaStreamSynchronize(nullptr);

    auto e = store.find(111);
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(e->n_tokens, 32);
    EXPECT_EQ(ReadEntry(*e), std::vector<uint8_t>(kEntryBytes, 0xAB));
    EXPECT_EQ(store.find(222), nullptr);

    // Duplicate key: no-op success (identical prefix already snapshotted).
    DeviceSrc other(0xCD);
    EXPECT_TRUE(store.save(111, 32, other.d, nullptr));
    cudaStreamSynchronize(nullptr);
    EXPECT_EQ(ReadEntry(*store.find(111)), std::vector<uint8_t>(kEntryBytes, 0xAB))
        << "duplicate save must not overwrite the stored snapshot";
}

// In-pass prefix snapshot: a staged slab sits in no map; written, then committed, find() serves it
// byte-exact; a dropped stage recycles its slab; with every slab held stage() hands out none.
TEST(RecurrentSnapshotStoreTest, StagedSlabCommitsOrRecycles) {
    SKIP_IF_NO_CUDA();
    RecurrentSnapshotStore store;
    store.set_host_spare(0);
    store.init(kEntryBytes, kEntryBytes);  // capacity 1
    ASSERT_EQ(store.capacity(), 1);

    auto staged = store.stage(nullptr);
    ASSERT_NE(staged, nullptr);
    EXPECT_EQ(store.stage(nullptr), nullptr) << "the only slab is staged";
    staged.reset();  // dropped: the slab recycles
    staged = store.stage(nullptr);
    ASSERT_NE(staged, nullptr);
    EXPECT_EQ(store.size(), 0) << "a staged slab is in no map";

    DeviceSrc src(0x5A);
    ASSERT_EQ(cudaMemcpy(staged->data, src.d, kEntryBytes, cudaMemcpyDeviceToDevice), cudaSuccess);
    ASSERT_TRUE(store.commit_staged(std::move(staged), /*key=*/7, /*n_tokens=*/48, {}));
    auto e = store.find(7);
    ASSERT_NE(e, nullptr);
    EXPECT_EQ(e->n_tokens, 48);
    EXPECT_EQ(ReadEntry(*e), std::vector<uint8_t>(kEntryBytes, 0x5A));
    EXPECT_EQ(store.stage(nullptr), nullptr) << "the committed entry is held by `e`";
    e.reset();
    EXPECT_NE(store.stage(nullptr), nullptr) << "an unheld entry evicts for the stage, as for save()";
}

TEST(RecurrentSnapshotStoreTest, LRUEvictionAtCapacity) {
    SKIP_IF_NO_CUDA();
    RecurrentSnapshotStore store;
    store.set_host_spare(0);
    store.init(kEntryBytes, 2 * kEntryBytes);  // capacity 2
    ASSERT_EQ(store.capacity(), 2);

    DeviceSrc a(0x01), b(0x02), c(0x03);
    ASSERT_TRUE(store.save(1, 16, a.d, nullptr));
    ASSERT_TRUE(store.save(2, 16, b.d, nullptr));
    // Touch key 1 → key 2 becomes LRU.
    ASSERT_NE(store.find(1), nullptr);
    ASSERT_TRUE(store.save(3, 16, c.d, nullptr));
    cudaStreamSynchronize(nullptr);

    EXPECT_EQ(store.find(2), nullptr) << "LRU entry must have been evicted";
    ASSERT_NE(store.find(1), nullptr);
    ASSERT_NE(store.find(3), nullptr);
    EXPECT_EQ(store.size(), 2);
    EXPECT_EQ(ReadEntry(*store.find(3)), std::vector<uint8_t>(kEntryBytes, 0x03));
}

TEST(RecurrentSnapshotStoreTest, HeldEntrySurvivesEvictionThenRecycles) {
    SKIP_IF_NO_CUDA();
    RecurrentSnapshotStore store;
    store.set_host_spare(0);
    store.init(kEntryBytes, kEntryBytes);  // capacity 1
    ASSERT_EQ(store.capacity(), 1);

    DeviceSrc a(0x11), b(0x22);
    ASSERT_TRUE(store.save(1, 16, a.d, nullptr));
    auto held = store.find(1);  // request holds the entry across eviction
    ASSERT_NE(held, nullptr);

    // Capacity 1 + buffer held: the save must fail (no buffer available),
    // and the held entry must stay intact — never overwritten in place.
    EXPECT_FALSE(store.save(2, 16, b.d, nullptr));
    cudaStreamSynchronize(nullptr);
    EXPECT_EQ(ReadEntry(*held), std::vector<uint8_t>(kEntryBytes, 0x11));

    // Release → buffer recycles → the next save succeeds.
    held.reset();
    EXPECT_TRUE(store.save(2, 16, b.d, nullptr));
    cudaStreamSynchronize(nullptr);
    auto e2 = store.find(2);
    ASSERT_NE(e2, nullptr);
    EXPECT_EQ(ReadEntry(*e2), std::vector<uint8_t>(kEntryBytes, 0x22));
}

// Concurrent multi-turn sessions hold their restore entry for the whole generation, so with
// more sessions than device slabs every slab can be held while the next prefill wants to
// save; without a host tier that save fails, with one it must land byte-exact and be served
// by find() like any evicted entry.
TEST(RecurrentSnapshotStoreTest, SaveLandsInHostTierWhileEveryDeviceSlabIsHeld) {
    SKIP_IF_NO_CUDA();
    RecurrentSnapshotStore store;
    store.set_host_spare(0);
    store.init(kEntryBytes, kEntryBytes, 2 * kEntryBytes);  // 1 device slab, 2 host slabs
    ASSERT_EQ(store.capacity(), 1);
    ASSERT_EQ(store.host_capacity(), 2);

    DeviceSrc a(0x11), b(0x22), c(0x33);
    ASSERT_TRUE(store.save(1, 16, a.d, nullptr));
    auto held = store.find(1);  // an in-flight restore holds the only device slab
    ASSERT_NE(held, nullptr);

    EXPECT_TRUE(store.save(2, 32, b.d, nullptr)) << "a free host slab must take the save";
    EXPECT_EQ(store.host_direct_saves(), 1);
    EXPECT_EQ(store.dropped_saves(), 0);
    cudaStreamSynchronize(nullptr);
    auto e2 = store.find(2);
    ASSERT_NE(e2, nullptr);
    EXPECT_TRUE(e2->on_host);
    EXPECT_EQ(e2->n_tokens, 32);
    EXPECT_EQ(ReadEntry(*e2), std::vector<uint8_t>(kEntryBytes, 0x22));
    EXPECT_EQ(ReadEntry(*held), std::vector<uint8_t>(kEntryBytes, 0x11)) << "held slab untouched";

    // The second host slab takes the next save the same way.
    EXPECT_TRUE(store.save(3, 48, c.d, nullptr));
    EXPECT_EQ(store.host_direct_saves(), 2);
    cudaStreamSynchronize(nullptr);
    auto e3 = store.find(3);
    ASSERT_NE(e3, nullptr);
    EXPECT_TRUE(e3->on_host);
    EXPECT_EQ(ReadEntry(*e3), std::vector<uint8_t>(kEntryBytes, 0x33));

    // Every slab of both tiers held by a request: the save is dropped, counted,
    // and the held entries stay byte-exact (evicted from the maps, not freed).
    DeviceSrc d(0x44);
    EXPECT_FALSE(store.save(4, 64, d.d, nullptr));
    EXPECT_EQ(store.dropped_saves(), 1);
    cudaStreamSynchronize(nullptr);
    EXPECT_EQ(ReadEntry(*e2), std::vector<uint8_t>(kEntryBytes, 0x22));
    EXPECT_EQ(ReadEntry(*e3), std::vector<uint8_t>(kEntryBytes, 0x33));
    held.reset();
}

TEST(RecurrentSnapshotStoreTest, ClearDropsEntriesButHeldBufferStaysValid) {
    SKIP_IF_NO_CUDA();
    RecurrentSnapshotStore store;
    store.set_host_spare(0);
    store.init(kEntryBytes, 2 * kEntryBytes);

    DeviceSrc a(0x33);
    ASSERT_TRUE(store.save(7, 48, a.d, nullptr));
    auto held = store.find(7);
    ASSERT_NE(held, nullptr);

    store.clear();
    EXPECT_EQ(store.find(7), nullptr);
    EXPECT_EQ(store.size(), 0);
    cudaStreamSynchronize(nullptr);
    EXPECT_EQ(ReadEntry(*held), std::vector<uint8_t>(kEntryBytes, 0x33))
        << "held entry must stay valid after clear()";
    held.reset();  // recycles into the pool, freed by the store dtor
}

// PLE conv rows live outside the SSM slab: the sidecar must sit at data + entry_bytes in
// both tiers, survive the device -> host eviction, and a save without it must be refused.
TEST(RecurrentSnapshotStoreTest, SidecarTravelsWithTheSlabThroughBothTiers) {
    SKIP_IF_NO_CUDA();
    constexpr size_t kSide = 512;
    RecurrentSnapshotStore store;
    store.set_host_spare(0);
    store.init(kEntryBytes, kEntryBytes + kSide, /*host_budget_bytes=*/kEntryBytes + kSide, kSide);
    ASSERT_EQ(store.capacity(), 1);
    ASSERT_EQ(store.host_capacity(), 1);
    ASSERT_EQ(store.sidecar_bytes(), kSide);
    DeviceSrc a(0x11), b(0x22), side_a(0x5A), side_b(0x6B);
    EXPECT_FALSE(store.save(9, 16, a.d, nullptr)) << "a sidecar store needs the sidecar source";
    ASSERT_TRUE(store.save(1, 32, a.d, nullptr, side_a.d));
    ASSERT_TRUE(store.save(2, 64, b.d, nullptr, side_b.d));  // evicts 1 -> host
    cudaStreamSynchronize(nullptr);
    auto read_side = [&](const RecurrentSnapshotEntry& e) {
        std::vector<uint8_t> h(kSide);
        EXPECT_EQ(cudaMemcpy(h.data(), static_cast<const char*>(e.data) + kEntryBytes, kSide, cudaMemcpyDefault),
                  cudaSuccess);
        return h;
    };
    auto e1 = store.find(1);
    ASSERT_NE(e1, nullptr);
    EXPECT_TRUE(e1->on_host);
    EXPECT_EQ(ReadEntry(*e1), std::vector<uint8_t>(kEntryBytes, 0x11));
    EXPECT_EQ(read_side(*e1), std::vector<uint8_t>(kSide, 0x5A));
    auto e2 = store.find(2);
    ASSERT_NE(e2, nullptr);
    EXPECT_FALSE(e2->on_host);
    EXPECT_EQ(read_side(*e2), std::vector<uint8_t>(kSide, 0x6B));
}

// #2174: the KV chain a snapshot was saved with survives the move to the host tier, and
// erase() drops an entry from either tier so a re-save can replace a stale pairing.
TEST(RecurrentSnapshotStoreTest, KvChainSurvivesHostEvictionAndEraseReplaces) {
    SKIP_IF_NO_CUDA();
    RecurrentSnapshotStore store;
    store.set_host_spare(0);
    store.init(kEntryBytes, 1 * kEntryBytes, /*host_budget_bytes=*/1 * kEntryBytes);
    DeviceSrc a(0x11), b(0x22), c(0x33);
    const std::vector<KvChainLink> chain = {{101, 3, 7}, {202, 5, 9}};
    ASSERT_TRUE(store.save(1, 32, a.d, nullptr, nullptr, chain));
    ASSERT_TRUE(store.save(2, 64, b.d, nullptr));  // evicts 1 -> host
    cudaStreamSynchronize(nullptr);
    auto e1 = store.find(1);
    ASSERT_NE(e1, nullptr);
    EXPECT_TRUE(e1->on_host);
    ASSERT_EQ(e1->kv_chain.size(), 2u);
    EXPECT_EQ(e1->kv_chain[1].hash, 202u);
    EXPECT_EQ(e1->kv_chain[1].block_id, 5);
    EXPECT_EQ(e1->kv_chain[1].serial, 9u);
    store.erase(1);
    EXPECT_FALSE(store.contains(1));
    store.erase(2);
    EXPECT_FALSE(store.contains(2));
    ASSERT_TRUE(store.save(1, 32, c.d, nullptr, nullptr, {{303, 4, 1}}));
    auto e1b = store.find(1);
    ASSERT_NE(e1b, nullptr);
    ASSERT_EQ(e1b->kv_chain.size(), 1u);
    EXPECT_EQ(e1b->kv_chain[0].hash, 303u);
    EXPECT_EQ(ReadEntry(*e1b), std::vector<uint8_t>(kEntryBytes, 0x33));
}

// /metrics counters: a device eviction with a host slot is a demotion, a host LRU drop or a
// device drop without a host tier is an eviction (gone from both tiers); a duplicate save is not a save.
TEST(RecurrentSnapshotStoreTest, CountersSplitDemotionsFromEvictions) {
    SKIP_IF_NO_CUDA();
    RecurrentSnapshotStore tiered;
    tiered.init(kEntryBytes, 1 * kEntryBytes, /*host_budget_bytes=*/1 * kEntryBytes);
    DeviceSrc a(0x11), b(0x22), c(0x33);
    ASSERT_TRUE(tiered.save(1, 32, a.d, nullptr));
    ASSERT_TRUE(tiered.save(1, 32, a.d, nullptr));  // duplicate
    ASSERT_TRUE(tiered.save(2, 64, b.d, nullptr));  // 1 -> host
    ASSERT_TRUE(tiered.save(3, 96, c.d, nullptr));  // host drops 1, 2 -> host
    cudaStreamSynchronize(nullptr);
    EXPECT_EQ(tiered.saves(), 3u);
    EXPECT_EQ(tiered.demotions(), 2u);
    EXPECT_EQ(tiered.evictions(), 1u);

    RecurrentSnapshotStore device_only;
    device_only.init(kEntryBytes, 1 * kEntryBytes);
    ASSERT_TRUE(device_only.save(1, 32, a.d, nullptr));
    ASSERT_TRUE(device_only.save(2, 64, b.d, nullptr));
    cudaStreamSynchronize(nullptr);
    EXPECT_EQ(device_only.saves(), 2u);
    EXPECT_EQ(device_only.demotions(), 0u);
    EXPECT_EQ(device_only.evictions(), 1u);
}

// A demotion that waits on the worker's in-flight pin gets that slab. The worker published it
// after dropping pin_mu_, so the waiter saw 1 of 1 slabs pinned, none free, and dropped the entry
// (CountersSplitDemotionsFromEvictions read demotions 1 of 2 once in the full test-kv binary).
TEST(RecurrentSnapshotStoreTest, DemotionWaitingOnTheWorkersPinTakesThatSlab) {
    SKIP_IF_NO_CUDA();
    std::mutex mu;
    std::condition_variable cv;
    bool pinned = false, demoted = false;
    RecurrentSnapshotStore store;
    store.set_host_spare(1);
    // Holds the worker between pin and publish until the demotion returned, at most 300 ms.
    store.set_refill_publish_hook_for_test([&] {
        std::unique_lock<std::mutex> lk(mu);
        pinned = true;
        cv.notify_all();
        cv.wait_for(lk, std::chrono::milliseconds(300), [&] { return demoted; });
    });
    store.init(kEntryBytes, 1 * kEntryBytes, /*host_budget_bytes=*/1 * kEntryBytes);
    ASSERT_EQ(store.host_capacity(), 1);
    {
        std::unique_lock<std::mutex> lk(mu);
        ASSERT_TRUE(cv.wait_for(lk, std::chrono::seconds(5), [&] { return pinned; }));
    }
    DeviceSrc a(0x11), b(0x22);
    ASSERT_TRUE(store.save(1, 32, a.d, nullptr));
    ASSERT_TRUE(store.save(2, 64, b.d, nullptr));  // 1 -> host, on the worker's slab
    {
        std::lock_guard<std::mutex> lk(mu);
        demoted = true;
    }
    cv.notify_all();
    cudaStreamSynchronize(nullptr);
    EXPECT_EQ(store.demotions(), 1u);
    EXPECT_EQ(store.evictions(), 0u);
    EXPECT_EQ(store.host_inline_pins(), 0u);
    auto e1 = store.find(1);
    ASSERT_NE(e1, nullptr);
    EXPECT_TRUE(e1->on_host);
    EXPECT_EQ(ReadEntry(*e1), std::vector<uint8_t>(kEntryBytes, 0x11));
}

// A running request's snapshot survives host-tier pressure; unprotect makes it MRU, so the next
// victim is the entry saved after it.
TEST(RecurrentSnapshotStoreTest, ProtectedEntrySkipsHostEvictionUntilUnprotect) {
    SKIP_IF_NO_CUDA();
    RecurrentSnapshotStore store;
    store.set_host_spare(0);
    store.init(kEntryBytes, 1 * kEntryBytes, /*host_budget_bytes=*/2 * kEntryBytes);
    DeviceSrc a(0x11), b(0x22), c(0x33), d(0x44), e(0x55);
    ASSERT_TRUE(store.save(1, 32, a.d, nullptr));
    store.protect(/*owner=*/7, 1);
    EXPECT_TRUE(store.is_protected(1));
    ASSERT_TRUE(store.save(2, 64, b.d, nullptr));   // 1 -> host
    ASSERT_TRUE(store.save(3, 96, c.d, nullptr));   // 2 -> host; host [1, 2]
    ASSERT_TRUE(store.save(4, 128, d.d, nullptr));  // 3 -> host: LRU 1 is protected, 2 goes
    cudaStreamSynchronize(nullptr);
    EXPECT_TRUE(store.contains(1));
    EXPECT_FALSE(store.contains(2));
    store.unprotect(7);
    EXPECT_FALSE(store.is_protected(1));
    ASSERT_TRUE(store.save(5, 160, e.d, nullptr));  // 4 -> host: host LRU [3, 1], 3 goes
    cudaStreamSynchronize(nullptr);
    EXPECT_FALSE(store.contains(3));
    auto e1 = store.find(1);
    ASSERT_NE(e1, nullptr);
    EXPECT_EQ(ReadEntry(*e1), std::vector<uint8_t>(kEntryBytes, 0x11));
    store.unprotect(7);  // unknown owner: no-op
}

// The refill worker keeps pinned slabs ready: a demotion takes one instead of pinning, and the
// worker pins the next beside it. Without it every first use pinned on the request path
// (Qwen3.8-27B: 17 pins of 79.5 MiB while serving 20 requests).
TEST(RecurrentSnapshotStoreTest, DemotionsTakeSlabsTheWorkerPinnedAhead) {
    SKIP_IF_NO_CUDA();
    const auto wait_ready = [](const RecurrentSnapshotStore& s, int n) {
        for (int i = 0; i < 400 && s.host_slabs_ready() != n; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return s.host_slabs_ready();
    };
    RecurrentSnapshotStore store;
    store.set_host_spare(3);
    store.init(kEntryBytes, 1 * kEntryBytes, /*host_budget_bytes=*/8 * kEntryBytes);
    ASSERT_EQ(store.host_capacity(), 8);
    ASSERT_EQ(wait_ready(store, 3), 3) << "the worker pins the spare at init";
    DeviceSrc a(0x11), b(0x22), c(0x33), d(0x44);
    ASSERT_TRUE(store.save(1, 32, a.d, nullptr));
    ASSERT_TRUE(store.save(2, 64, b.d, nullptr));   // evicts 1 -> host
    ASSERT_TRUE(store.save(3, 96, c.d, nullptr));   // evicts 2 -> host
    ASSERT_TRUE(store.save(4, 128, d.d, nullptr));  // evicts 3 -> host
    cudaStreamSynchronize(nullptr);
    EXPECT_EQ(store.host_size(), 3);
    EXPECT_EQ(store.host_inline_pins(), 0u) << "three demotions, three slabs ready";
    EXPECT_EQ(wait_ready(store, 3), 3) << "the worker refills behind the demotions";
    auto e1 = store.find(1);
    ASSERT_NE(e1, nullptr);
    EXPECT_TRUE(e1->on_host);
    EXPECT_EQ(ReadEntry(*e1), std::vector<uint8_t>(kEntryBytes, 0x11));
    // After the warmup release the spare comes back; the tier never exceeds its ceiling.
    e1.reset();
    EXPECT_GE(store.release_host_tier(), 3);
    EXPECT_EQ(wait_ready(store, 3), 3);
    size_t pinned = 0;
    for (const HostPinnedSite& s : host_pinned_sites())
        pinned += s.site == "recurrent_snapshots" ? s.bytes : 0;
    EXPECT_LE(pinned, 8 * kEntryBytes);
}

}  // namespace
}  // namespace imp
