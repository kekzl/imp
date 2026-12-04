#include <gtest/gtest.h>

#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "core/tensor.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <unordered_set>
#include <vector>


namespace imp {
namespace {

// ============================================================================
// KVCache tests
// ============================================================================

// Manager over an accounting-only cache (KVCache::for_accounting, no VRAM): allocation,
// eviction, prefix hash table, pinning, rollback are all pure bookkeeping, gated on a device
// only because the cache allocated a pool. Mutation testing (2026-09-02) priced that: four
// real faults in this exact layer were caught by test-kv and invisible to ctest -L unit, the
// only suite CI runs.
static std::unique_ptr<KVCacheManager> MakeManager(int max_blocks, int n_layers = 2, int n_kv_heads = 4,
                                                   int head_dim = 64, QType dtype = QType::F16) {
    auto cache = KVCache::for_accounting(n_layers, n_kv_heads, head_dim, dtype, max_blocks);
    return std::make_unique<KVCacheManager>(std::move(cache));
}

TEST(KVCacheTest, KVCacheConstruction) {
    const int n_layers = 2;
    const int n_kv_heads = 4;
    const int head_dim = 64;
    const int max_blocks = 8;

    auto cache_owner = KVCache::for_accounting(n_layers, n_kv_heads, head_dim, QType::F16, max_blocks);
    KVCache& cache = *cache_owner;

    EXPECT_EQ(cache.n_layers(), n_layers);
    EXPECT_EQ(cache.n_kv_heads(), n_kv_heads);
    EXPECT_EQ(cache.head_dim(), head_dim);
    EXPECT_EQ(cache.qtype(), QType::F16);
    EXPECT_EQ(cache.total_blocks(), max_blocks);
    EXPECT_EQ(cache.num_free_blocks(), max_blocks);

    // block_bytes = kKVBlockSize * n_kv_heads * head_dim * dtype_size(FP16)
    //            = 16 * 4 * 64 * 2 = 8192
    size_t expected_block_bytes = static_cast<size_t>(kKVBlockSize) * n_kv_heads * head_dim *
                                  dtype_size(QType::F16);
    EXPECT_EQ(cache.block_bytes(), expected_block_bytes);
    EXPECT_EQ(expected_block_bytes, 8192u);
}

// 8. KVCacheBlockAllocation
TEST(KVCacheTest, KVCacheBlockAllocation) {
    const int max_blocks = 8;
    auto cache_owner = KVCache::for_accounting(2, 4, 64, QType::F16, max_blocks);
    KVCache& cache = *cache_owner;

    // Allocate all 8 blocks and verify IDs are 0..7 in order.
    std::vector<int> ids;
    for (int i = 0; i < max_blocks; ++i) {
        int id = cache.allocate_block();
        ASSERT_GE(id, 0) << "Failed to allocate block " << i;
        ids.push_back(id);
    }

    for (int i = 0; i < max_blocks; ++i) {
        EXPECT_EQ(ids[i], i);
    }

    EXPECT_EQ(cache.num_free_blocks(), 0);

    // 9th allocation should fail.
    EXPECT_EQ(cache.allocate_block(), -1);
}

// 9. KVCacheBlockFree
TEST(KVCacheTest, KVCacheBlockFree) {
    const int max_blocks = 8;
    auto cache_owner = KVCache::for_accounting(2, 4, 64, QType::F16, max_blocks);
    KVCache& cache = *cache_owner;

    // Allocate 4 blocks.
    std::vector<int> ids;
    for (int i = 0; i < 4; ++i) {
        ids.push_back(cache.allocate_block());
    }
    EXPECT_EQ(cache.num_free_blocks(), 4);

    // Free 2 of them.
    cache.free_block(ids[0]);
    cache.free_block(ids[1]);
    EXPECT_EQ(cache.num_free_blocks(), 6);

    // Re-allocate 1 block.
    int new_id = cache.allocate_block();
    ASSERT_GE(new_id, 0);
    EXPECT_EQ(cache.num_free_blocks(), 5);
}

// 10. KVCacheRefCounting
TEST(KVCacheTest, KVCacheRefCounting) {
    const int max_blocks = 8;
    auto cache_owner = KVCache::for_accounting(2, 4, 64, QType::F16, max_blocks);
    KVCache& cache = *cache_owner;

    int block = cache.allocate_block();
    ASSERT_GE(block, 0);
    EXPECT_EQ(cache.ref_count(block), 1);
    EXPECT_EQ(cache.num_free_blocks(), 7);

    // Increment reference count.
    cache.inc_ref(block);
    EXPECT_EQ(cache.ref_count(block), 2);

    // First free: ref_count drops to 1, block is NOT returned to free list.
    int free_before = cache.num_free_blocks();
    cache.free_block(block);
    EXPECT_EQ(cache.ref_count(block), 1);
    EXPECT_EQ(cache.num_free_blocks(), free_before);  // Unchanged.

    // Second free: ref_count drops to 0, block IS returned to free list.
    cache.free_block(block);
    EXPECT_EQ(cache.ref_count(block), 0);
    EXPECT_EQ(cache.num_free_blocks(), free_before + 1);
}

// ============================================================================
// KVCacheManager tests
// ============================================================================

// 13b. NVFP4 head_dim that is not a multiple of 16 must fail with a clear error.
TEST(KVCacheTest, KVCacheNVFP4HeadDimReject) {
    EXPECT_THROW({ (void)KVCache::for_accounting(1, 4, 24, QType::NVFP4, 2); },
                 std::runtime_error);
}

// NVFP4 per-layer constructor (Gemma-4 dual head_dim 256 SWA / 512 global): each layer's
// scale_block_bytes is its own (nkv*hd/16), scalar fallbacks carry the max shape. Geometry
// only, so an accounting cache and the CI lane; the pointer half is a separate test.
TEST(KVCacheTest, KVCacheNVFP4PerLayer) {
    const int n_layers = 4;
    const int max_blocks = 2;
    std::vector<int> nkv = {8, 8, 8, 8};
    std::vector<int> hd = {128, 256, 128, 256};  // mixed head_dim

    auto cache = KVCache::for_accounting(n_layers, nkv, hd, QType::NVFP4, max_blocks);
    ASSERT_TRUE(cache->accounting_only());
    EXPECT_EQ(cache->qtype(), QType::NVFP4);

    EXPECT_EQ(cache->scale_block_bytes(0), static_cast<size_t>(kKVBlockSize) * 8 * (128 / 16));   // 1024
    EXPECT_EQ(cache->scale_block_bytes(1), static_cast<size_t>(kKVBlockSize) * 8 * (256 / 16));   // 2048
    EXPECT_EQ(cache->scale_block_bytes(2), static_cast<size_t>(kKVBlockSize) * 8 * (128 / 16));   // 1024
    EXPECT_EQ(cache->scale_block_bytes(3), static_cast<size_t>(kKVBlockSize) * 8 * (256 / 16));   // 2048

    EXPECT_EQ(cache->n_kv_heads(), 8);
    EXPECT_EQ(cache->head_dim(), 256);
    EXPECT_EQ(cache->block_bytes(), static_cast<size_t>(kKVBlockSize) * 8 * 256 / 2);
    EXPECT_EQ(cache->scale_block_bytes(), static_cast<size_t>(kKVBlockSize) * 8 * (256 / 16));
    EXPECT_EQ(cache->num_free_blocks(), max_blocks);
}


// 13. ManagerAllocateBlocks
TEST(KVCacheManagerTest, ManagerAllocateBlocks) {
    auto mgr = MakeManager(16);

    bool ok = mgr->allocate_blocks(/*seq_id=*/0, /*num_blocks=*/4);
    ASSERT_TRUE(ok);

    const auto& table = mgr->block_table(0);
    EXPECT_EQ(static_cast<int>(table.size()), 4);
    EXPECT_EQ(mgr->num_active_sequences(), 1);
    EXPECT_EQ(mgr->total_allocated_blocks(), 4);
    EXPECT_EQ(mgr->num_free_blocks(), 12);
}

// 14. ManagerAllocateRollback
TEST(KVCacheManagerTest, ManagerAllocateRollback) {
    auto mgr = MakeManager(16);

    // First sequence takes 10 blocks -- should succeed.
    bool ok = mgr->allocate_blocks(0, 10);
    ASSERT_TRUE(ok);
    EXPECT_EQ(mgr->num_free_blocks(), 6);

    // Second sequence asks for 10 blocks, but only 6 are left -- should fail
    // with full rollback.
    ok = mgr->allocate_blocks(1, 10);
    EXPECT_FALSE(ok);

    // Seq 1 should have an empty block table (or not exist).
    const auto& table1 = mgr->block_table(1);
    EXPECT_TRUE(table1.empty());

    // Free blocks should be restored to 6 (rollback of partial allocation).
    EXPECT_EQ(mgr->num_free_blocks(), 6);

    // Seq 0 should still be intact.
    EXPECT_EQ(static_cast<int>(mgr->block_table(0).size()), 10);
    EXPECT_EQ(mgr->num_active_sequences(), 1);
}

// 15. ManagerAppendBlock
TEST(KVCacheManagerTest, ManagerAppendBlock) {
    auto mgr = MakeManager(16);

    (void)mgr->allocate_blocks(0, 2);
    EXPECT_EQ(static_cast<int>(mgr->block_table(0).size()), 2);

    int new_block = mgr->append_block(0);
    ASSERT_GE(new_block, 0);
    EXPECT_EQ(static_cast<int>(mgr->block_table(0).size()), 3);

    // Append to a non-existent sequence should return -1.
    EXPECT_EQ(mgr->append_block(99), -1);
}

// 16. ManagerFreeSequence
TEST(KVCacheManagerTest, ManagerFreeSequence) {
    auto mgr = MakeManager(16);

    (void)mgr->allocate_blocks(0, 4);
    EXPECT_EQ(mgr->num_active_sequences(), 1);
    EXPECT_EQ(mgr->num_free_blocks(), 12);

    mgr->free_sequence(0);
    EXPECT_EQ(mgr->num_active_sequences(), 0);
    EXPECT_EQ(mgr->num_free_blocks(), 16);
    EXPECT_TRUE(mgr->block_table(0).empty());
}

// 17. ManagerLRUEviction
TEST(KVCacheManagerTest, ManagerLRUEviction) {
    auto mgr = MakeManager(8);

    // Fill the entire pool across three sequences.
    (void)mgr->allocate_blocks(0, 3);  // seq 0: 3 blocks  (LRU order: 0)
    (void)mgr->allocate_blocks(1, 3);  // seq 1: 3 blocks  (LRU order: 0, 1)
    (void)mgr->allocate_blocks(2, 2);  // seq 2: 2 blocks  (LRU order: 0, 1, 2)
    EXPECT_EQ(mgr->num_free_blocks(), 0);

    // Touch seq 0, moving it to MRU. LRU order is now: 1, 2, 0.
    mgr->touch(0);

    // Evict the LRU sequence -- should evict seq 1 (the oldest untouched).
    int victim = mgr->evict_lru();
    EXPECT_EQ(victim, 1);

    // Seq 1 should be gone, its 3 blocks freed.
    EXPECT_TRUE(mgr->block_table(1).empty());
    EXPECT_EQ(mgr->num_free_blocks(), 3);
    EXPECT_EQ(mgr->num_active_sequences(), 2);

    // Seq 0 and seq 2 should still be intact.
    EXPECT_EQ(static_cast<int>(mgr->block_table(0).size()), 3);
    EXPECT_EQ(static_cast<int>(mgr->block_table(2).size()), 2);
}

// Regression (audit F-A1/F-A1b): allocation under full-KV pressure must NEVER evict a live
// sequence - imp has no recompute-on-resume path, so freeing one would corrupt it
// (use-after-free once it runs). append_block/allocate_blocks reclaim only cached (finished)
// blocks then fail; the engine reject-newests on that failure rather than preempting.
TEST(KVCacheManagerTest, AllocationNeverEvictsLiveSequenceUnderPressure) {
    auto mgr = MakeManager(8);
    (void)mgr->allocate_blocks(0, 5);  // seq 0: 5 live blocks
    (void)mgr->allocate_blocks(1, 3);  // seq 1: 3 live blocks -> pool full
    EXPECT_EQ(mgr->num_free_blocks(), 0);
    EXPECT_EQ(mgr->num_cached_blocks(), 0);  // nothing reclaimable — all live

    // No free and no reclaimable cached blocks => allocation must FAIL, not
    // evict a live sequence.
    EXPECT_EQ(mgr->append_block(0), -1);
    EXPECT_FALSE(mgr->allocate_blocks(1, 1));

    // Both sequences keep every block — neither was stripped.
    EXPECT_EQ(static_cast<int>(mgr->block_table(0).size()), 5);
    EXPECT_EQ(static_cast<int>(mgr->block_table(1).size()), 3);
}

// #1635 changed the contract: a LIVE sequence's blocks are not a memory source. can_allocate()
// used to sum the LRU list assuming evict_lru() could reclaim them, but evict_lru() has no
// production caller (freeing a live sequence's KV corrupts it).
TEST(KVCacheManagerTest, ManagerCanAllocate) {
    auto mgr = MakeManager(8);

    (void)mgr->allocate_blocks(0, 4);
    (void)mgr->allocate_blocks(1, 4);
    EXPECT_EQ(mgr->num_free_blocks(), 0);

    // Nothing is free and nothing is cached: the answer is no, at any size.
    EXPECT_FALSE(mgr->can_allocate(1));
    EXPECT_FALSE(mgr->can_allocate(4));
    EXPECT_FALSE(mgr->can_allocate(8));

    // Edge case: can_allocate(0) is trivially true.
    EXPECT_TRUE(mgr->can_allocate(0));

    // Finishing a sequence is what returns its blocks.
    mgr->free_sequence(0);
    EXPECT_TRUE(mgr->can_allocate(4));
    EXPECT_FALSE(mgr->can_allocate(5));
}

// 18b. A reservation is subtracted until the blocks are actually written.
TEST(KVCacheManagerTest, DecodeReservationHoldsUnwrittenBlocks) {
    auto mgr = MakeManager(8);

    ASSERT_TRUE(mgr->allocate_blocks(0, 2));
    EXPECT_EQ(mgr->num_free_blocks(), 6);
    EXPECT_EQ(mgr->outstanding_reserved_blocks(), 0);

    // Promise 6 blocks total; 2 are held, so 4 are outstanding.
    mgr->set_decode_reservation(0, 6);
    EXPECT_EQ(mgr->outstanding_reserved_blocks(), 4);
    EXPECT_TRUE(mgr->can_allocate(2));
    EXPECT_FALSE(mgr->can_allocate(3));

    // Writing a promised block converts reserve into use - the total
    // available to a second sequence does not move.
    EXPECT_GE(mgr->append_block(0), 0);
    EXPECT_EQ(mgr->outstanding_reserved_blocks(), 3);
    EXPECT_TRUE(mgr->can_allocate(2));
    EXPECT_FALSE(mgr->can_allocate(3));

    // Overshooting the promise does not go negative.
    for (int i = 0; i < 5; i++)
        (void)mgr->append_block(0);
    EXPECT_EQ(mgr->outstanding_reserved_blocks(), 0);

    // free_sequence drops the reservation with the blocks.
    mgr->free_sequence(0);
    EXPECT_EQ(mgr->outstanding_reserved_blocks(), 0);
    EXPECT_TRUE(mgr->can_allocate(8));
}

// 19. ManagerPrefixCaching -- legacy register/find/share_prefix removed.
// Content-addressed prefix caching (below) is the replacement.

// ============================================================================
// Content-addressed prefix caching tests
// ============================================================================

// 20. BlockHashDeterministic
TEST(KVCacheManagerTest, BlockHashDeterministic) {
    // Verify that compute_block_hash is deterministic.
    std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    size_t h1 = KVCacheManager::compute_block_hash(tokens, 0);
    size_t h2 = KVCacheManager::compute_block_hash(tokens, 0);
    EXPECT_EQ(h1, h2);

    // Different tokens produce different hashes.
    tokens[0] = 99;
    size_t h3 = KVCacheManager::compute_block_hash(tokens, 0);
    EXPECT_NE(h1, h3);
}

// 21. BlockHashChaining
TEST(KVCacheManagerTest, BlockHashChaining) {
    // Parent hash changes the result even for identical tokens.
    std::vector<int32_t> tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    size_t h_parent0 = KVCacheManager::compute_block_hash(tokens, 0);
    size_t h_parent1 = KVCacheManager::compute_block_hash(tokens, 42);
    EXPECT_NE(h_parent0, h_parent1);
}

// A hash folding in every token EXCEPT the last would pass BlockHashDeterministic's
// single-token change unchanged, and a prefix cache colliding on a block differing only in
// its final token hands one sequence's KV to another (#1044/#1045 class). This walks every
// position so no partial window survives.
TEST(KVCacheManagerTest, BlockHashDiscriminatesEveryTokenPosition) {
    std::vector<int32_t> base(16);
    std::iota(base.begin(), base.end(), 1);
    const size_t h_base = KVCacheManager::compute_block_hash(base, 0);

    std::unordered_set<size_t> seen{h_base};
    for (size_t i = 0; i < base.size(); ++i) {
        std::vector<int32_t> t = base;
        t[i] += 1000;
        const size_t h = KVCacheManager::compute_block_hash(t, 0);
        EXPECT_NE(h, h_base) << "changing token " << i << " of " << base.size()
                             << " left the block hash unchanged";
        EXPECT_TRUE(seen.insert(h).second)
            << "token " << i << " hashes to the same value as an earlier single-token change";
    }
}

// 22. ContentAddressedPrefixCaching
TEST(KVCacheManagerTest, ContentAddressedPrefixCaching) {
    auto mgr = MakeManager(32);
    mgr->set_prefix_caching_enabled(true);
    EXPECT_TRUE(mgr->prefix_caching_enabled());

    // Sequence 0: 48 tokens = 3 full blocks.
    std::vector<int32_t> tokens(48);
    std::iota(tokens.begin(), tokens.end(), 100);

    // Allocate with prefix matching — no cache yet, so 0 reused.
    int reused = mgr->allocate_blocks_with_prefix(0, tokens);
    ASSERT_GE(reused, 0);
    EXPECT_EQ(reused, 0);  // No cache hits on first request.
    EXPECT_EQ(static_cast<int>(mgr->block_table(0).size()), 3);

    // Register hashes after "prefill."
    mgr->register_block_hashes(0, tokens);

    // Free sequence 0 — blocks should be cached (not returned to pool).
    int free_before = mgr->num_free_blocks();
    mgr->free_sequence(0);
    // Blocks are cached, not freed to pool — free count should NOT increase.
    EXPECT_EQ(mgr->num_free_blocks(), free_before);
    EXPECT_EQ(mgr->num_cached_blocks(), 3);

    // Sequence 1: same 48 tokens — should reuse all 3 blocks.
    reused = mgr->allocate_blocks_with_prefix(1, tokens);
    ASSERT_GE(reused, 0);
    EXPECT_EQ(reused, 3);
    EXPECT_EQ(static_cast<int>(mgr->block_table(1).size()), 3);
    // Cached blocks should have been consumed.
    EXPECT_EQ(mgr->num_cached_blocks(), 0);

    // Clean up.
    mgr->free_sequence(1);
}

// 23. PrefixCachingPartialMatch
TEST(KVCacheManagerTest, PrefixCachingPartialMatch) {
    auto mgr = MakeManager(32);
    mgr->set_prefix_caching_enabled(true);

    // Seq 0: 32 tokens = 2 full blocks.
    std::vector<int32_t> tokens_a(32);
    std::iota(tokens_a.begin(), tokens_a.end(), 200);

    int reused = mgr->allocate_blocks_with_prefix(0, tokens_a);
    EXPECT_EQ(reused, 0);
    mgr->register_block_hashes(0, tokens_a);
    mgr->free_sequence(0);
    EXPECT_EQ(mgr->num_cached_blocks(), 2);

    // Seq 1: same first 16 tokens + different next 16 tokens.
    // Only the first block should be reused.
    std::vector<int32_t> tokens_b(32);
    std::iota(tokens_b.begin(), tokens_b.begin() + 16, 200);  // Same first block
    std::iota(tokens_b.begin() + 16, tokens_b.end(), 999);    // Different second block

    reused = mgr->allocate_blocks_with_prefix(1, tokens_b);
    ASSERT_GE(reused, 0);
    EXPECT_EQ(reused, 1);  // Only first block matched.
    EXPECT_EQ(static_cast<int>(mgr->block_table(1).size()), 2);

    // One cached block was consumed (first), one remains (second from seq 0
    // that didn't match due to parent hash chaining).
    EXPECT_EQ(mgr->num_cached_blocks(), 1);

    mgr->free_sequence(1);
}

// 24. CachedBlockEviction
TEST(KVCacheManagerTest, CachedBlockEviction) {
    auto mgr = MakeManager(8);  // Small pool to force eviction.
    mgr->set_prefix_caching_enabled(true);

    // Seq 0: fill 4 blocks.
    std::vector<int32_t> tokens(64);
    std::iota(tokens.begin(), tokens.end(), 300);
    int reused = mgr->allocate_blocks_with_prefix(0, tokens);
    EXPECT_EQ(reused, 0);
    mgr->register_block_hashes(0, tokens);
    mgr->free_sequence(0);
    EXPECT_EQ(mgr->num_cached_blocks(), 4);
    EXPECT_EQ(mgr->num_free_blocks(), 4);  // 8 total - 4 cached (held at ref=1)

    // Seq 1: needs 5 blocks — must evict cached blocks to fit.
    std::vector<int32_t> tokens2(80);
    std::iota(tokens2.begin(), tokens2.end(), 500);
    reused = mgr->allocate_blocks_with_prefix(1, tokens2);
    ASSERT_GE(reused, 0);
    EXPECT_EQ(reused, 0);  // No matching prefix.
    EXPECT_EQ(static_cast<int>(mgr->block_table(1).size()), 5);

    // At least 1 cached block should have been evicted.
    EXPECT_LT(mgr->num_cached_blocks(), 4);

    mgr->free_sequence(1);
}

// 25. PrefixCachingDisabled
TEST(KVCacheManagerTest, PrefixCachingDisabled) {
    auto mgr = MakeManager(16);
    EXPECT_FALSE(mgr->prefix_caching_enabled());  // Off by default.

    std::vector<int32_t> tokens(32);
    std::iota(tokens.begin(), tokens.end(), 400);

    // allocate_blocks_with_prefix with caching disabled — should still work
    // but never cache or reuse.
    int reused = mgr->allocate_blocks_with_prefix(0, tokens);
    EXPECT_EQ(reused, 0);
    EXPECT_EQ(static_cast<int>(mgr->block_table(0).size()), 2);

    mgr->free_sequence(0);
    // No cached blocks since prefix caching is disabled.
    EXPECT_EQ(mgr->num_cached_blocks(), 0);
    EXPECT_EQ(mgr->num_free_blocks(), 16);  // All returned to pool.
}

// 26. PrefixCachingWithPartialLastBlock
TEST(KVCacheManagerTest, PrefixCachingWithPartialLastBlock) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);

    // 20 tokens = 1 full block (16 tokens) + 1 partial block (4 tokens).
    std::vector<int32_t> tokens(20);
    std::iota(tokens.begin(), tokens.end(), 500);

    int reused = mgr->allocate_blocks_with_prefix(0, tokens);
    EXPECT_EQ(reused, 0);
    EXPECT_EQ(static_cast<int>(mgr->block_table(0).size()), 2);

    mgr->register_block_hashes(0, tokens);
    mgr->free_sequence(0);

    // Only the first (full) block should be cached. The partial block
    // should be freed normally.
    EXPECT_EQ(mgr->num_cached_blocks(), 1);

    // Seq 1: same 20 tokens — first block reused, second allocated fresh.
    reused = mgr->allocate_blocks_with_prefix(1, tokens);
    EXPECT_EQ(reused, 1);
    EXPECT_EQ(static_cast<int>(mgr->block_table(1).size()), 2);

    mgr->free_sequence(1);
}

// ============================================================================
// Prefix block pinning tests
// ============================================================================

// 27. PinnedBlocksSurviveEviction
TEST(KVCacheManagerTest, PinnedBlocksSurviveEviction) {
    auto mgr = MakeManager(8);

    // Seq 0: 3 blocks, seq 1: 3 blocks, seq 2: 2 blocks.
    (void)mgr->allocate_blocks(0, 3);
    (void)mgr->allocate_blocks(1, 3);
    (void)mgr->allocate_blocks(2, 2);
    EXPECT_EQ(mgr->num_free_blocks(), 0);

    // Pin seq 0's first 2 blocks.
    mgr->pin_prefix(0, 2);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 2);

    // Evict LRU — seq 0 is at the front of LRU but it's pinned.
    // So seq 1 should be evicted instead.
    int victim = mgr->evict_lru();
    EXPECT_EQ(victim, 1);
    EXPECT_EQ(mgr->num_free_blocks(), 3);

    // Seq 0 should still be intact.
    EXPECT_EQ(static_cast<int>(mgr->block_table(0).size()), 3);

    // Evict again — seq 2 should be evicted (seq 0 is still pinned).
    victim = mgr->evict_lru();
    EXPECT_EQ(victim, 2);
    EXPECT_EQ(mgr->num_free_blocks(), 5);

    // Evict again — only seq 0 remains but it's pinned. Should return -1.
    victim = mgr->evict_lru();
    EXPECT_EQ(victim, -1);

    mgr->pins().unpin_prefix(0);
    mgr->free_sequence(0);
}

// 28. PinnedBlocksSurviveFreeSequence
TEST(KVCacheManagerTest, PinnedBlocksSurviveFreeSequence) {
    auto mgr = MakeManager(16);

    (void)mgr->allocate_blocks(0, 4);
    const auto& table0 = mgr->block_table(0);
    ASSERT_EQ(static_cast<int>(table0.size()), 4);

    // Pin first 2 blocks.
    mgr->pin_prefix(0, 2);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 2);

    int free_before = mgr->num_free_blocks();
    mgr->free_sequence(0);

    // The sequence is gone from active tracking.
    EXPECT_TRUE(mgr->block_table(0).empty());
    EXPECT_EQ(mgr->num_active_sequences(), 0);

    // Only 2 unpinned blocks should have been freed to the pool.
    // The 2 pinned blocks stay in cached_blocks_lru_ with ref_count=1.
    EXPECT_EQ(mgr->num_free_blocks(), free_before + 2);

    // Pinned blocks should still be counted.
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 2);

    // Unpin — now the cached blocks can be reclaimed.
    mgr->pins().unpin_prefix(0);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 0);
}

// 29. UnpinAllowsEviction
TEST(KVCacheManagerTest, UnpinAllowsEviction) {
    auto mgr = MakeManager(8);
    mgr->set_prefix_caching_enabled(true);

    // Seq 0: 4 blocks with prefix caching.
    std::vector<int32_t> tokens(64);
    std::iota(tokens.begin(), tokens.end(), 700);
    int reused = mgr->allocate_blocks_with_prefix(0, tokens);
    EXPECT_EQ(reused, 0);
    mgr->register_block_hashes(0, tokens);

    // Pin first 2 blocks.
    mgr->pin_prefix(0, 2);

    // Free seq 0 — all 4 blocks go to cached LRU, but 2 are pinned.
    mgr->free_sequence(0);
    EXPECT_EQ(mgr->num_cached_blocks(), 4);

    // Try to evict cached blocks — only 2 non-pinned should be reclaimable.
    EXPECT_TRUE(mgr->evict_cached_block());   // reclaims non-pinned
    EXPECT_TRUE(mgr->evict_cached_block());   // reclaims non-pinned
    EXPECT_FALSE(mgr->evict_cached_block());  // pinned blocks remain
    EXPECT_EQ(mgr->num_cached_blocks(), 2);   // 2 pinned remain in LRU

    // Unpin — now the remaining 2 can be evicted.
    mgr->pins().unpin_prefix(0);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 0);
    EXPECT_TRUE(mgr->evict_cached_block());
    EXPECT_TRUE(mgr->evict_cached_block());
    EXPECT_EQ(mgr->num_cached_blocks(), 0);
    EXPECT_EQ(mgr->num_free_blocks(), 8);
}

// 30. PinPrefixCanAllocateAccuracy
TEST(KVCacheManagerTest, PinPrefixCanAllocateAccuracy) {
    auto mgr = MakeManager(8);

    (void)mgr->allocate_blocks(0, 4);
    (void)mgr->allocate_blocks(1, 4);
    EXPECT_EQ(mgr->num_free_blocks(), 0);

    // Pinning changes nothing here: neither sequence's blocks were ever a
    // source can_allocate() may draw on while they are live (#1635).
    mgr->pin_prefix(0, 4);

    EXPECT_FALSE(mgr->can_allocate(1));
    EXPECT_FALSE(mgr->can_allocate(4));

    mgr->pins().unpin_prefix(0);
    EXPECT_FALSE(mgr->can_allocate(1));

    // A pin does survive free_sequence, so seq 0's blocks stay held while
    // seq 1's come back.
    mgr->free_sequence(1);
    EXPECT_TRUE(mgr->can_allocate(4));

    mgr->free_sequence(0);
}

// ============================================================================
// Prefix cache collision & eviction edge case tests
// ============================================================================

// 31. Hash collision resistance: distinct token sequences produce distinct hashes
TEST(KVCacheManagerTest, HashCollisionResistance) {
    // Generate many distinct 16-token blocks and verify no hash collisions.
    const int N = 1000;
    std::unordered_set<size_t> hashes;
    for (int i = 0; i < N; i++) {
        std::vector<int32_t> tokens(16);
        // Each block has a unique pattern
        std::iota(tokens.begin(), tokens.end(), i * 16);
        size_t h = KVCacheManager::compute_block_hash(tokens, 0);
        EXPECT_TRUE(hashes.insert(h).second) << "Hash collision at block " << i;
    }
}

// 32. Hash chaining: identical blocks at different positions produce different hashes
TEST(KVCacheManagerTest, HashChainingDistinguishesPosition) {
    std::vector<int32_t> tokens(16, 42);  // All same token
    // Same tokens, but different parent hashes (simulating different prefix positions)
    size_t h0 = KVCacheManager::compute_block_hash(tokens, 0);
    size_t h1 = KVCacheManager::compute_block_hash(tokens, h0);
    size_t h2 = KVCacheManager::compute_block_hash(tokens, h1);
    // All must differ despite identical token content
    EXPECT_NE(h0, h1);
    EXPECT_NE(h1, h2);
    EXPECT_NE(h0, h2);
}

// 33. Cached block LRU eviction order: earlier-freed blocks evicted first
TEST(KVCacheManagerTest, CachedBlockLRUEvictionOrder) {
    auto mgr = MakeManager(6);  // 6 blocks total
    mgr->set_prefix_caching_enabled(true);

    // Seq 0: 2 blocks (tokens 0..31)
    std::vector<int32_t> tokens_a(32);
    std::iota(tokens_a.begin(), tokens_a.end(), 0);
    (void)mgr->allocate_blocks_with_prefix(0, tokens_a);
    mgr->register_block_hashes(0, tokens_a);

    // Seq 1: 2 blocks (tokens 100..131)
    std::vector<int32_t> tokens_b(32);
    std::iota(tokens_b.begin(), tokens_b.end(), 100);
    (void)mgr->allocate_blocks_with_prefix(1, tokens_b);
    mgr->register_block_hashes(1, tokens_b);

    // Free seq 0 first, then seq 1 — seq 0's blocks are older in LRU
    mgr->free_sequence(0);
    mgr->free_sequence(1);
    EXPECT_EQ(mgr->num_cached_blocks(), 4);
    EXPECT_EQ(mgr->num_free_blocks(), 2);  // 6 total - 4 cached

    // Allocate a new seq needing 4 blocks — must evict cached blocks
    // LRU order: seq 0's blocks should be evicted first (freed earlier)
    std::vector<int32_t> tokens_c(64);
    std::iota(tokens_c.begin(), tokens_c.end(), 500);
    int reused = mgr->allocate_blocks_with_prefix(2, tokens_c);
    EXPECT_EQ(reused, 0);  // Different tokens, no prefix match
    EXPECT_EQ(static_cast<int>(mgr->block_table(2).size()), 4);

    // Seq 0's blocks should have been evicted. Seq 1's tokens should
    // still be matchable if any cached blocks remain.
    // With 6 total blocks: 4 for seq 2 + up to 2 cached from seq 1
    EXPECT_LE(mgr->num_cached_blocks(), 2);

    mgr->free_sequence(2);
}

// 34. Three sequences with overlapping prefixes of different lengths
TEST(KVCacheManagerTest, ThreeSequencesOverlappingPrefixes) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);

    // Shared prefix: 32 tokens (2 blocks)
    std::vector<int32_t> shared(32);
    std::iota(shared.begin(), shared.end(), 0);

    // Seq 0: shared + 16 unique = 48 tokens (3 blocks)
    std::vector<int32_t> tokens_0(48);
    std::copy(shared.begin(), shared.end(), tokens_0.begin());
    std::iota(tokens_0.begin() + 32, tokens_0.end(), 900);

    (void)mgr->allocate_blocks_with_prefix(0, tokens_0);
    mgr->register_block_hashes(0, tokens_0);
    mgr->free_sequence(0);
    EXPECT_EQ(mgr->num_cached_blocks(), 3);

    // Seq 1: shared + different 16 = 48 tokens (3 blocks)
    // Should reuse first 2 blocks (shared prefix), allocate 1 new
    std::vector<int32_t> tokens_1(48);
    std::copy(shared.begin(), shared.end(), tokens_1.begin());
    std::iota(tokens_1.begin() + 32, tokens_1.end(), 800);

    int reused = mgr->allocate_blocks_with_prefix(1, tokens_1);
    EXPECT_EQ(reused, 2);  // 2 shared prefix blocks reused
    mgr->register_block_hashes(1, tokens_1);
    mgr->free_sequence(1);

    // Seq 2: shared + same as seq 1 unique part = 48 tokens
    // Should reuse all 3 blocks from seq 1
    int reused2 = mgr->allocate_blocks_with_prefix(2, tokens_1);
    EXPECT_EQ(reused2, 3);  // All 3 blocks reused

    mgr->free_sequence(2);
}

// 35. Pool exhaustion during allocate_blocks_with_prefix
TEST(KVCacheManagerTest, PrefixAllocPoolExhaustion) {
    auto mgr = MakeManager(3);  // Only 3 blocks total
    mgr->set_prefix_caching_enabled(true);

    // Try to allocate 4 blocks (64 tokens) — exceeds pool capacity
    std::vector<int32_t> tokens(64);
    std::iota(tokens.begin(), tokens.end(), 0);

    int reused = mgr->allocate_blocks_with_prefix(0, tokens);
    EXPECT_EQ(reused, -1);  // Allocation failure

    // Sequence should not have been partially allocated
    EXPECT_TRUE(mgr->block_table(0).empty());
    EXPECT_EQ(mgr->num_free_blocks(), 3);  // All blocks still free
}

// 36. Rollback then re-prefill reuses cached prefix
TEST(KVCacheManagerTest, RollbackThenReusePrefix) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);

    // Seq 0: 48 tokens (3 blocks)
    std::vector<int32_t> tokens(48);
    std::iota(tokens.begin(), tokens.end(), 0);

    (void)mgr->allocate_blocks_with_prefix(0, tokens);
    mgr->register_block_hashes(0, tokens);

    // Rollback to 20 tokens — keeps 2 blocks (block 0: tokens 0-15, block 1: tokens 16-31)
    // Block 2 (tokens 32-47) is freed
    mgr->rollback(0, 20);
    EXPECT_EQ(static_cast<int>(mgr->block_table(0).size()), 2);

    // Free seq 0 completely
    mgr->free_sequence(0);

    // Seq 1: same first 32 tokens — should reuse 2 cached blocks
    std::vector<int32_t> tokens2(32);
    std::iota(tokens2.begin(), tokens2.end(), 0);
    int reused = mgr->allocate_blocks_with_prefix(1, tokens2);
    EXPECT_EQ(reused, 2);

    mgr->free_sequence(1);
}

// 37. Re-registering block hashes for same sequence is idempotent
TEST(KVCacheManagerTest, DoubleRegisterBlockHashes) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);

    std::vector<int32_t> tokens(32);
    std::iota(tokens.begin(), tokens.end(), 0);

    (void)mgr->allocate_blocks_with_prefix(0, tokens);

    // Register twice — should not crash or corrupt state
    mgr->register_block_hashes(0, tokens);
    mgr->register_block_hashes(0, tokens);

    mgr->free_sequence(0);
    EXPECT_EQ(mgr->num_cached_blocks(), 2);

    // Reuse should still work correctly
    int reused = mgr->allocate_blocks_with_prefix(1, tokens);
    EXPECT_EQ(reused, 2);

    mgr->free_sequence(1);
}

// 38. Evict all cached blocks then verify pool is fully free
TEST(KVCacheManagerTest, EvictAllCachedBlocksPoolIntegrity) {
    auto mgr = MakeManager(8);
    mgr->set_prefix_caching_enabled(true);

    // Fill entire pool with cached blocks from 2 sequences
    std::vector<int32_t> tokens_a(64);
    std::iota(tokens_a.begin(), tokens_a.end(), 0);
    (void)mgr->allocate_blocks_with_prefix(0, tokens_a);
    mgr->register_block_hashes(0, tokens_a);

    std::vector<int32_t> tokens_b(64);
    std::iota(tokens_b.begin(), tokens_b.end(), 200);
    (void)mgr->allocate_blocks_with_prefix(1, tokens_b);
    mgr->register_block_hashes(1, tokens_b);

    // Free both — all 8 blocks now cached
    mgr->free_sequence(0);
    mgr->free_sequence(1);
    EXPECT_EQ(mgr->num_cached_blocks(), 8);
    EXPECT_EQ(mgr->num_free_blocks(), 0);  // All held as cached

    // Evict all cached blocks one by one
    int evicted = 0;
    while (mgr->evict_cached_block())
        evicted++;
    EXPECT_EQ(evicted, 8);
    EXPECT_EQ(mgr->num_cached_blocks(), 0);
    EXPECT_EQ(mgr->num_free_blocks(), 8);  // All returned to free pool
}

// Leak-under-churn: sustained allocate/prefix-register/rollback/free/evict cycles. After
// every full drain the pool must return EXACTLY to baseline - any monotonic drift in
// free/cached/reclaimable/active counters is a leak or double-free.
TEST(KVCacheManagerTest, LeakUnderSustainedChurn) {
    constexpr int kPoolBlocks = 32;
    constexpr int kCycles = 200;
    auto mgr = MakeManager(kPoolBlocks);
    mgr->set_prefix_caching_enabled(true);

    for (int cycle = 0; cycle < kCycles; ++cycle) {
        const int seq_base = cycle * 3;
        // 3 sequences per cycle with overlapping prefixes (8 rotating prefix
        // families) and varying lengths (32..80 tokens = 2..5 blocks).
        for (int s = 0; s < 3; ++s) {
            const int seq_id = seq_base + s;
            const int n_tokens = 32 + ((cycle + s) % 4) * 16;
            std::vector<int32_t> tokens(n_tokens);
            std::iota(tokens.begin(), tokens.end(), (cycle % 8) * 1000);
            int reused = mgr->allocate_blocks_with_prefix(seq_id, tokens);
            if (reused < 0) {
                // Pool pressure: reclaim cached blocks and retry once.
                while (mgr->evict_cached_block()) {
                }
                reused = mgr->allocate_blocks_with_prefix(seq_id, tokens);
            }
            ASSERT_GE(reused, 0) << "alloc failed after evict-all, cycle " << cycle;
            mgr->register_block_hashes(seq_id, tokens);
            // Interleave speculative-style rollbacks (partial-block frees).
            if ((cycle + s) % 5 == 0)
                mgr->rollback(seq_id, n_tokens / 2);
        }
        for (int s = 0; s < 3; ++s)
            mgr->free_sequence(seq_base + s);

        // Every 10th cycle: drain the cache and assert exact pool baseline.
        if (cycle % 10 == 9) {
            while (mgr->evict_cached_block()) {
            }
            ASSERT_EQ(mgr->num_cached_blocks(), 0) << "cycle " << cycle;
            ASSERT_EQ(mgr->num_free_blocks(), kPoolBlocks) << "cycle " << cycle;
            ASSERT_EQ(mgr->num_reclaimable_cached_blocks(), 0) << "cycle " << cycle;
            ASSERT_EQ(mgr->num_active_sequences(), 0) << "cycle " << cycle;
            ASSERT_EQ(mgr->total_allocated_blocks(), 0) << "cycle " << cycle;
        }
    }
}

// ============================================================================
// Edge case tests
// ============================================================================

// 39. AllocateAtCapacity — exhaust the pool, verify next allocate returns false
TEST(KVCacheManagerTest, AllocateAtCapacity) {
    auto mgr = MakeManager(8);

    // Fill the entire pool.
    bool ok = mgr->allocate_blocks(0, 8);
    ASSERT_TRUE(ok);
    EXPECT_EQ(mgr->num_free_blocks(), 0);

    // Next allocation should fail gracefully (not crash).
    ok = mgr->allocate_blocks(1, 1);
    EXPECT_FALSE(ok);
    EXPECT_TRUE(mgr->block_table(1).empty());

    // Original sequence should be unaffected.
    EXPECT_EQ(static_cast<int>(mgr->block_table(0).size()), 8);

    mgr->free_sequence(0);
}

// 40. AllocateFreeAllocate — fill pool, free, reallocate (block recycling)
TEST(KVCacheManagerTest, AllocateFreeAllocate) {
    auto mgr = MakeManager(8);

    // Fill the pool entirely.
    bool ok = mgr->allocate_blocks(0, 8);
    ASSERT_TRUE(ok);
    EXPECT_EQ(mgr->num_free_blocks(), 0);

    // Free the sequence — all blocks return to the pool.
    mgr->free_sequence(0);
    EXPECT_EQ(mgr->num_free_blocks(), 8);

    // Reallocate the same count — should succeed with recycled blocks.
    ok = mgr->allocate_blocks(1, 8);
    EXPECT_TRUE(ok);
    EXPECT_EQ(static_cast<int>(mgr->block_table(1).size()), 8);
    EXPECT_EQ(mgr->num_free_blocks(), 0);

    mgr->free_sequence(1);
}

// 41. EvictionUnderPressure — third sequence triggers eviction of oldest unused
TEST(KVCacheManagerTest, EvictionUnderPressure) {
    // Pool fits only 2 sequences worth of blocks (4 + 4 = 8).
    auto mgr = MakeManager(8);

    (void)mgr->allocate_blocks(0, 4);
    (void)mgr->allocate_blocks(1, 4);
    EXPECT_EQ(mgr->num_free_blocks(), 0);

    // Touch seq 1 so seq 0 remains LRU.
    mgr->touch(1);

    // Evict LRU to make room, then allocate third sequence.
    int victim = mgr->evict_lru();
    EXPECT_EQ(victim, 0);
    EXPECT_EQ(mgr->num_free_blocks(), 4);

    bool ok = mgr->allocate_blocks(2, 4);
    EXPECT_TRUE(ok);
    EXPECT_EQ(static_cast<int>(mgr->block_table(2).size()), 4);

    // Seq 0 should be gone, seq 1 and seq 2 should be active.
    EXPECT_TRUE(mgr->block_table(0).empty());
    EXPECT_EQ(mgr->num_active_sequences(), 2);

    mgr->free_sequence(1);
    mgr->free_sequence(2);
}

// 42. ZeroBlocks — allocating 0 blocks is a no-op, no crash
TEST(KVCacheManagerTest, ZeroBlocks) {
    auto mgr = MakeManager(8);

    bool ok = mgr->allocate_blocks(0, 0);
    EXPECT_TRUE(ok);
    EXPECT_TRUE(mgr->block_table(0).empty());
    EXPECT_EQ(mgr->num_free_blocks(), 8);
}

// 43. SequenceIdReuse — free seq id=0, then reuse id=0 with fresh state
TEST(KVCacheManagerTest, SequenceIdReuse) {
    auto mgr = MakeManager(16);

    // Allocate seq 0 with 4 blocks.
    bool ok = mgr->allocate_blocks(0, 4);
    ASSERT_TRUE(ok);
    EXPECT_EQ(static_cast<int>(mgr->block_table(0).size()), 4);

    // Free it.
    mgr->free_sequence(0);
    EXPECT_TRUE(mgr->block_table(0).empty());
    EXPECT_EQ(mgr->num_free_blocks(), 16);

    // Reuse id=0 with a different block count.
    ok = mgr->allocate_blocks(0, 2);
    EXPECT_TRUE(ok);
    EXPECT_EQ(static_cast<int>(mgr->block_table(0).size()), 2);
    EXPECT_EQ(mgr->num_active_sequences(), 1);
    EXPECT_EQ(mgr->num_free_blocks(), 14);

    mgr->free_sequence(0);
}

// 44. EvictMiddleBlocksKeepsSinksAndWindow — StreamingLLM smart KV cache.
TEST(KVCacheManagerTest, EvictMiddleBlocksKeepsSinksAndWindow) {
    // 32 total blocks, default block_size = 16 tokens => 512-token capacity.
    auto mgr = MakeManager(32);

    // Allocate 20 blocks for one sequence (320 tokens).
    ASSERT_TRUE(mgr->allocate_blocks(0, 20));
    EXPECT_EQ(static_cast<int>(mgr->block_table(0).size()), 20);
    EXPECT_EQ(mgr->num_free_blocks(), 12);

    // Snapshot the original block IDs so we can verify which survive.
    auto bt_before = mgr->block_table(0);

    // Keeps first 4 sink tokens (1 sink block), last 64 window tokens (4 window blocks), plus
    // ONE extra boundary block (#963: the decode kernels' floor-aligned window start must stay
    // readable for non-block-aligned ctx). Middle = 20-1-4-1 = 14 blocks freed.
    int freed = mgr->evict_middle_blocks(/*seq_id=*/0,
                                         /*n_sink_tokens=*/4,
                                         /*n_window_tokens=*/64);
    EXPECT_EQ(freed, 14);

    const auto& bt_after = mgr->block_table(0);
    ASSERT_EQ(static_cast<int>(bt_after.size()), 20);  // unchanged length
    EXPECT_EQ(bt_after[0], bt_before[0]);              // sink survives
    EXPECT_EQ(bt_after[1], -1);                        // first middle slot freed
    EXPECT_EQ(bt_after[14], -1);                       // last middle slot freed
    EXPECT_EQ(bt_after[15], bt_before[15]);            // boundary block survives (#963)
    EXPECT_EQ(bt_after[16], bt_before[16]);            // window survives
    EXPECT_EQ(bt_after[19], bt_before[19]);            // last block survives

    // 14 freed back into the pool.
    EXPECT_EQ(mgr->num_free_blocks(), 12 + 14);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 1);  // sink block was pinned

    // Idempotent: calling again must not crash and not free more.
    int freed2 = mgr->evict_middle_blocks(0, 4, 64);
    EXPECT_EQ(freed2, 0);
    EXPECT_EQ(mgr->num_free_blocks(), 12 + 14);

    // free_sequence keeps the pinned sink block alive (pin_prefix semantics).
    mgr->free_sequence(0);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 1);
    mgr->pins().unpin_prefix(0);  // explicitly drop the pin
}

// 45. EvictMiddleBlocksNoOpWhenSinksExceedSequence — short sequences untouched.
TEST(KVCacheManagerTest, EvictMiddleBlocksNoOpWhenShort) {
    auto mgr = MakeManager(16);
    ASSERT_TRUE(mgr->allocate_blocks(0, 3));  // only 48 tokens
    int free_before = mgr->num_free_blocks();

    // Sinks (1 block) + Window (3 blocks) >= total 3 blocks → nothing to free.
    int freed = mgr->evict_middle_blocks(0, /*n_sink_tokens=*/4,
                                         /*n_window_tokens=*/48);
    EXPECT_EQ(freed, 0);
    EXPECT_EQ(mgr->num_free_blocks(), free_before);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 0);

    mgr->free_sequence(0);
}

// 46. EvictMiddleBlocksRejectsZeroOrNegativeArgs.
TEST(KVCacheManagerTest, EvictMiddleBlocksZeroArgsAreNoOp) {
    auto mgr = MakeManager(16);
    ASSERT_TRUE(mgr->allocate_blocks(0, 8));

    EXPECT_EQ(mgr->evict_middle_blocks(0, /*sink=*/0, /*win=*/16), 0);
    EXPECT_EQ(mgr->evict_middle_blocks(0, /*sink=*/4, /*win=*/0), 0);
    EXPECT_EQ(mgr->evict_middle_blocks(0, /*sink=*/-1, /*win=*/-1), 0);
    EXPECT_EQ(mgr->evict_middle_blocks(/*missing_seq=*/99, 4, 16), 0);

    EXPECT_EQ(static_cast<int>(mgr->block_table(0).size()), 8);
    mgr->free_sequence(0);
}

// ============================================================================
// Prefix pinning v2 — owner bookkeeping, budget FIFO (Anthropic cache_control)
// ============================================================================

// Helper: allocate a prefix-cached sequence of `n_full_blocks` distinct full
// blocks, register hashes, optionally pin the whole prompt, then free it —
// the cache_control lifecycle (pin happens at finish, before free_sequence).
static void MakePinnedFreedSeq(KVCacheManager* mgr, int seq_id, int n_full_blocks, int token_base,
                               bool pin = true) {
    std::vector<int32_t> tokens(n_full_blocks * 16);
    std::iota(tokens.begin(), tokens.end(), token_base);
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(seq_id, tokens), 0);
    mgr->register_block_hashes(seq_id, tokens);
    if (pin)
        mgr->pin_prefix(seq_id, n_full_blocks);
    mgr->free_sequence(seq_id);
}

// Unpinning one already-freed owner must not drop pins held by OTHER already-freed owners.
// The old rebuild path reconstructed pinned_blocks_ from seq_blocks_, which free_sequence
// erases - so every freed owner's pins silently vanished.
TEST(KVCacheManagerTest, UnpinFreedSeqKeepsOtherFreedSeqPins) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);

    MakePinnedFreedSeq(mgr.get(), 0, 2, 100);
    MakePinnedFreedSeq(mgr.get(), 1, 2, 900);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 4);

    mgr->pins().unpin_prefix(0);

    // Seq 1's pins must survive.
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 2);
    // Exactly seq 0's two blocks became reclaimable; seq 1's stay protected.
    EXPECT_TRUE(mgr->evict_cached_block());
    EXPECT_TRUE(mgr->evict_cached_block());
    EXPECT_FALSE(mgr->evict_cached_block());
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 2);
}

// 48. PinBudgetEvictsOldestPinFifo — pinning beyond the budget unpins the
// oldest owner first; its blocks degrade to normal (reclaimable) cached
// blocks instead of leaking pinned VRAM.
TEST(KVCacheManagerTest, PinBudgetEvictsOldestPinFifo) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);
    mgr->pins().set_pin_budget_blocks(4);

    MakePinnedFreedSeq(mgr.get(), 0, 2, 100);
    MakePinnedFreedSeq(mgr.get(), 1, 2, 900);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 4);

    // Third pin exceeds the budget — seq 0 (oldest) must be unpinned.
    MakePinnedFreedSeq(mgr.get(), 2, 2, 1700);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 4);

    // Seq 0's two blocks are reclaimable now; seq 1+2 remain pinned.
    EXPECT_TRUE(mgr->evict_cached_block());
    EXPECT_TRUE(mgr->evict_cached_block());
    EXPECT_FALSE(mgr->evict_cached_block());
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 4);
}

// 49. PinLargerThanBudgetIsCappedAndEvictsAll — a single pin larger than the
// whole budget caps to the budget after evicting every older pin.
TEST(KVCacheManagerTest, PinLargerThanBudgetIsCapped) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);
    mgr->pins().set_pin_budget_blocks(3);

    MakePinnedFreedSeq(mgr.get(), 0, 2, 100);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 2);

    // 5-block pin: budget 3 → old pin evicted, new pin capped to 3.
    MakePinnedFreedSeq(mgr.get(), 1, 5, 900);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 3);
}

// 50. RePinSameSeqReplaces — re-pinning the same owner replaces its pin set
// (no accumulation); one unpin releases everything.
TEST(KVCacheManagerTest, RePinSameSeqReplaces) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);

    std::vector<int32_t> tokens(3 * 16);
    std::iota(tokens.begin(), tokens.end(), 100);
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(0, tokens), 0);
    mgr->register_block_hashes(0, tokens);

    mgr->pin_prefix(0, 1);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 1);
    mgr->pin_prefix(0, 3);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 3);

    mgr->pins().unpin_prefix(0);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 0);
    mgr->free_sequence(0);
}

// 51. SharedPinnedBlockSurvivesUnpinOfOneOwner — two owners pinning the same
// physical prefix blocks (cache-hit reuse): unpinning one owner must keep
// the shared blocks pinned for the other.
TEST(KVCacheManagerTest, SharedPinnedBlockSurvivesUnpinOfOneOwner) {
    auto mgr = MakeManager(16);
    mgr->set_prefix_caching_enabled(true);

    std::vector<int32_t> tokens(2 * 16);
    std::iota(tokens.begin(), tokens.end(), 100);

    MakePinnedFreedSeq(mgr.get(), 0, 2, 100);

    // Seq 1: identical tokens — full reuse of the pinned blocks.
    EXPECT_EQ(mgr->allocate_blocks_with_prefix(1, tokens), 2);
    mgr->register_block_hashes(1, tokens);
    mgr->pin_prefix(1, 2);
    mgr->free_sequence(1);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 2);

    mgr->pins().unpin_prefix(0);
    // Still pinned by owner 1 — nothing reclaimable.
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 2);
    EXPECT_FALSE(mgr->evict_cached_block());

    mgr->pins().unpin_prefix(1);
    EXPECT_EQ(mgr->pins().num_pinned_blocks(), 0);
    EXPECT_TRUE(mgr->evict_cached_block());
}

// SWA-aware KV sizing (kv_cache.swa_sizing): dedicated block group + the trailing-free
// positional table in the manager.

// Per-layer ctor with a SWA group: windowed layers draw from a separate, smaller block-id
// space; global layers keep the full pool. Two id spaces, no bytes, so an accounting cache
// and the CI lane; the pointer half is the next test.
TEST(KVCacheTest, SwaGroupCapacityAndIdSpace) {
    const int n_layers = 4;
    const int global_max = 64;
    const int swa_max = 6;
    std::vector<int> nkv(n_layers, 4);
    std::vector<int> hd(n_layers, 64);
    std::vector<char> is_swa = {1, 0, 1, 0};  // layers 0,2 windowed

    auto cache = KVCache::for_accounting(n_layers, nkv, hd, QType::F16, global_max, kKVBlockSize, is_swa,
                                         swa_max);
    ASSERT_TRUE(cache->accounting_only());
    ASSERT_TRUE(cache->swa_enabled());
    EXPECT_TRUE(cache->layer_is_swa(0));
    EXPECT_FALSE(cache->layer_is_swa(1));
    EXPECT_EQ(cache->swa_total_blocks(), swa_max);

    // Global id space: global_max blocks.
    EXPECT_EQ(cache->num_free_blocks(), global_max);
    // SWA id space: swa_max blocks, allocated independently.
    EXPECT_EQ(cache->num_free_swa_blocks(), swa_max);
    std::vector<int> swa_ids;
    for (int i = 0; i < swa_max; ++i) {
        int id = cache->allocate_swa_block();
        ASSERT_GE(id, 0);
        ASSERT_LT(id, swa_max);
        swa_ids.push_back(id);
    }
    EXPECT_EQ(cache->allocate_swa_block(), -1);  // group exhausted
    EXPECT_EQ(cache->num_free_blocks(), global_max);  // global untouched
    cache->free_swa_block(swa_ids[0]);
    EXPECT_EQ(cache->num_free_swa_blocks(), 1);

    // A flag vector without a capacity is no group: nothing is windowed and
    // the SWA id space is empty.
    auto no_group = KVCache::for_accounting(n_layers, nkv, hd, QType::F16, global_max, kKVBlockSize, is_swa,
                                            /*swa_max_blocks=*/0);
    EXPECT_FALSE(no_group->swa_enabled());
    EXPECT_FALSE(no_group->layer_is_swa(0));
    EXPECT_EQ(no_group->swa_total_blocks(), 0);
    EXPECT_EQ(no_group->allocate_swa_block(), -1);
}

// Manager trailing-free: swa().prepare allocates only the live window tail;
// earlier positions are -1 holes; swa().trim frees blocks that fell out.
// Table bookkeeping only: accounting cache, CI lane.
TEST(KVCacheManagerTest, SwaTrailingFreeTable) {
    const int bs = 16;
    const int n_layers = 2;
    std::vector<int> nkv(n_layers, 4), hd(n_layers, 64);
    std::vector<char> is_swa = {1, 0};
    const int swa_max = 8;
    auto cache = KVCache::for_accounting(n_layers, nkv, hd, QType::F16, /*global*/ 256, bs, is_swa, swa_max);
    KVCacheManager mgr(std::move(cache));
    const int window = 2 * bs;   // 32 tokens
    const int slack = bs;        // 16
    mgr.swa().enable_sizing(window, slack);
    ASSERT_TRUE(mgr.swa().sizing_enabled());

    // Grow the global table to 10 blocks (160 tokens), as prefill would.
    ASSERT_TRUE(mgr.allocate_blocks(0, 10));
    // Prepare the live window for a forward up to token 160.
    ASSERT_TRUE(mgr.swa().prepare(0, /*upto*/ 160));
    const auto& swa = mgr.swa().table(0);
    ASSERT_EQ(static_cast<int>(swa.size()), 10);
    // Live span = [160 - 32 - 16, 160) → tokens 112.., i.e. blocks 7,8,9.
    for (int b = 0; b < 7; ++b)
        EXPECT_EQ(swa[b], -1) << "block " << b << " must be a hole";
    for (int b = 7; b < 10; ++b)
        EXPECT_GE(swa[b], 0) << "block " << b << " must be live";
    int live_after_prepare = swa_max - mgr.kv_cache()->num_free_swa_blocks();
    EXPECT_EQ(live_after_prepare, 3);

    // Advance context and trim: blocks that fall fully out of window get freed.
    // At committed=160, dead end = 160-32-16 = 112 → block 6 (ends at 112) dead;
    // already a hole, so no change. Grow to 240 tokens (15 blocks) then trim.
    ASSERT_TRUE(mgr.allocate_blocks(0, 5));  // 15 blocks total
    ASSERT_TRUE(mgr.swa().prepare(0, 240));
    mgr.swa().trim(0, 240);
    const auto& swa2 = mgr.swa().table(0);
    // Live span for 240 = [192, 240) → blocks 12,13,14; earlier live blocks freed.
    for (int b = 0; b < 12; ++b)
        EXPECT_EQ(swa2[b], -1) << "block " << b << " must be trimmed to a hole";
    for (int b = 12; b < 15; ++b)
        EXPECT_GE(swa2[b], 0) << "block " << b << " must be live";

    // free_sequence returns every live SWA block.
    mgr.free_sequence(0);
    EXPECT_EQ(mgr.kv_cache()->num_free_swa_blocks(), swa_max);
}

// #963: StreamingLLM middle-block eviction must retain the block containing the decode
// kernels' window start. Paged decode computes window_start_block = floor((ctx_len-window)/
// block_size); eviction retained ceil-aligned from the tail instead, which differs by one on
// non-block-aligned ctx_len - the kernels' first window block held a -1 sentinel, producing
// an OOB KV read (illegal access on full VRAM, silent garbage otherwise). Eviction must keep
// one extra boundary block.
TEST(KVCacheManagerTest, EvictMiddleBlocksRetainsKernelWindowStart) {
    auto mgr = MakeManager(64);
    const int bs = mgr->kv_cache()->block_size();
    const int n_sinks = 4;            // < bs → sinks live in block 0
    const int window = 4 * bs;        // 4-block sliding window

    // Non-block-aligned context: one token into the 21st block — exactly the
    // state of the first decode step after a block-aligned prefill.
    const int ctx_len = 20 * bs + 1;
    const int total_blocks = (ctx_len + bs - 1) / bs;  // 21
    ASSERT_TRUE(mgr->allocate_blocks(0, total_blocks));

    int freed = mgr->evict_middle_blocks(0, n_sinks, window);
    EXPECT_GT(freed, 0);

    const auto& table = mgr->block_table(0);
    ASSERT_EQ(static_cast<int>(table.size()), total_blocks);

    // Sink block survives.
    EXPECT_GE(table[0], 0) << "sink block evicted";
    // Deep-middle block is really gone (the test is not vacuous).
    EXPECT_EQ(table[8], -1) << "middle block not evicted";

    // The kernels' window start (floor((ctx - window) / bs) = block 16 here)
    // must be retained — this is the off-by-one that crashed Qwen3.6-35B at
    // 16k context (#963).
    const int kernel_window_start_block = (ctx_len - window) / bs;
    EXPECT_GE(table[kernel_window_start_block], 0)
        << "kernels read block " << kernel_window_start_block
        << " under classical sliding window, but eviction freed it";
    // Everything from there to the tail is readable.
    for (int b = kernel_window_start_block; b < total_blocks; ++b)
        EXPECT_GE(table[b], 0) << "window block " << b << " evicted";
}

// What try_grow_to() prices one block at: K plus V over every attention
// layer, scale planes excluded (allocated for the ceiling up front).
TEST(KVCacheTest, BytesPerBlockIsKPlusVOverAllLayers) {
    auto cache = KVCache::for_accounting(/*n_layers=*/3, /*n_kv_heads=*/4, /*head_dim=*/64, QType::F16,
                                         /*max_blocks=*/8);
    // 3 layers x 2 (K, V) x 16 tokens x 4 heads x 64 dims x 2 bytes.
    EXPECT_EQ(cache->growth().bytes_per_block(), 3u * 2 * 16 * 4 * 64 * 2);
    EXPECT_EQ(cache->growth().bytes_per_block(), 3u * 2 * cache->block_bytes());
}

// #2174: a recurrent snapshot restores only with the KV blocks its forward wrote. Turn 1 caches
// blocks 0-3; the turn-2 send recomputes them in fresh blocks and saves a snapshot over 18 blocks.
// Turn 1's copies keep the hash binding, the send's copies become shadows (#2409), and a resend
// given the chain reuses exactly the send's blocks.
TEST(KVCacheManagerTest, SnapshotChainAdoptsTheSavingForwardsBlocks) {
    auto mgr = MakeManager(64);
    mgr->set_prefix_caching_enabled(true);
    std::vector<int32_t> turn1(78), turn2(295);
    std::iota(turn1.begin(), turn1.end(), 1000);
    std::copy(turn1.begin(), turn1.begin() + 64, turn2.begin());
    std::iota(turn2.begin() + 64, turn2.end(), 5000);

    ASSERT_EQ(mgr->allocate_blocks_with_prefix(0, turn1), 0);
    mgr->register_block_hashes(0, turn1);
    const std::vector<int> turn1_blocks(mgr->block_table(0).begin(), mgr->block_table(0).begin() + 4);
    mgr->free_sequence(0);
    ASSERT_EQ(mgr->num_cached_blocks(), 4);

    // Send 0: 4/18 blocks cached, no restorable snapshot -> fresh blocks (max_reuse = 0).
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(1, turn2, /*max_reuse_blocks=*/0), 0);
    const std::vector<int> send0(mgr->block_table(1).begin(), mgr->block_table(1).begin() + 18);
    const auto chain = mgr->adopt_chain(1, turn2, 18, 0, 0);
    ASSERT_EQ(chain.size(), 18u);
    for (int b = 0; b < 18; ++b)
        EXPECT_EQ(chain[b].block_id, send0[b]) << "link " << b;
    EXPECT_TRUE(mgr->chain_intact(chain));
    // Turn 1's copies keep their binding and stay cached.
    EXPECT_EQ(mgr->num_cached_blocks(), 4);
    mgr->register_block_hashes(1, turn2);
    mgr->free_sequence(1);
    EXPECT_TRUE(mgr->chain_intact(chain));
    EXPECT_EQ(mgr->num_cached_blocks(), 4 + 18) << "the 4 shadows are cached like primaries";

    // Without the chain the hash map would hand out turn 1's blocks 0-3.
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(3, turn2, 18), 18);
    for (int b = 0; b < 4; ++b)
        EXPECT_EQ(mgr->block_table(3)[b], turn1_blocks[b]) << "block " << b;
    mgr->free_sequence(3);

    // Resend with the chain: the reused prefix is exactly the snapshot's forward.
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(2, turn2, 18, 0, chain), 18);
    for (int b = 0; b < 18; ++b)
        EXPECT_EQ(mgr->block_table(2)[b], send0[b]) << "block " << b;
    for (int b = 0; b < 4; ++b)
        EXPECT_NE(mgr->block_table(2)[b], turn1_blocks[b]);
    // Adopting blocks that are already bound keeps the serials: the chain stays intact.
    EXPECT_TRUE(mgr->chain_intact(mgr->adopt_chain(2, turn2, 18, 0, 0)));
    EXPECT_TRUE(mgr->chain_intact(chain));
    mgr->free_sequence(2);
}

// Another forward of a shared prefix keeps both chains (#2409: the second one shadows); a
// recycled block id rebound to the same hash breaks the chain.
TEST(KVCacheManagerTest, SnapshotChainSurvivesSharedPrefixAndBreaksOnRecycle) {
    auto mgr = MakeManager(8);
    mgr->set_prefix_caching_enabled(true);
    std::vector<int32_t> a(40), b(40);
    std::iota(a.begin(), a.end(), 1);
    std::copy(a.begin(), a.begin() + 32, b.begin());
    std::iota(b.begin() + 32, b.end(), 900);

    ASSERT_EQ(mgr->allocate_blocks_with_prefix(0, a, 0), 0);
    const auto chain_a = mgr->adopt_chain(0, a, 2, 0, 0);
    ASSERT_EQ(chain_a.size(), 2u);
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(1, b, 0), 0);  // same 2 blocks, own copies
    const auto chain_b = mgr->adopt_chain(1, b, 2, 0, 0);
    ASSERT_EQ(chain_b.size(), 2u);
    EXPECT_TRUE(mgr->chain_intact(chain_a)) << "the second forward must not break the first chain";
    EXPECT_TRUE(mgr->chain_intact(chain_b));
    EXPECT_NE(chain_a[0].block_id, chain_b[0].block_id);
    mgr->free_sequence(0);
    mgr->free_sequence(1);
    EXPECT_TRUE(mgr->chain_intact(chain_a));
    EXPECT_TRUE(mgr->chain_intact(chain_b)) << "a freed shadow stays cached";

    // Recycle: every block reallocated fresh, then the same tokens bound again.
    std::vector<int32_t> filler(128);
    std::iota(filler.begin(), filler.end(), 7000);
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(2, filler, 0), 0);
    mgr->free_sequence(2);
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(3, b, 0), 0);
    mgr->register_block_hashes(3, b);
    EXPECT_FALSE(mgr->chain_intact(chain_b));
    EXPECT_FALSE(mgr->chain_intact({}));
    mgr->free_sequence(3);
}

// A shadow whose primary was reclaimed is promoted when a forward restoring through it saves a
// snapshot: it keeps its serial, so the chain that named it stays intact (live: 0 of 14960 restored).
TEST(KVCacheManagerTest, SnapshotChainSurvivesShadowPromotedAfterPrimaryReclaim) {
    auto mgr = MakeManager(8);
    mgr->set_prefix_caching_enabled(true);
    std::vector<int32_t> a(40), b(40);
    std::iota(a.begin(), a.end(), 1);
    std::copy(a.begin(), a.begin() + 32, b.begin());
    std::iota(b.begin() + 32, b.end(), 900);

    ASSERT_EQ(mgr->allocate_blocks_with_prefix(0, a, 0), 0);
    const auto chain_a = mgr->adopt_chain(0, a, 2, 0, 0);
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(1, b, 0), 0);  // same 2 blocks, own copies: shadows
    const auto chain_b = mgr->adopt_chain(1, b, 2, 0, 0);
    ASSERT_EQ(chain_b.size(), 2u);
    mgr->free_sequence(0);  // LRU front: the 2 primaries
    mgr->free_sequence(1);
    ASSERT_EQ(mgr->num_cached_blocks(), 4);

    // 6 fresh blocks: 4 free + the 2 primaries reclaimed, the shadows stay cached.
    std::vector<int32_t> filler(96);
    std::iota(filler.begin(), filler.end(), 7000);
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(2, filler, 0), 0);
    mgr->free_sequence(2);
    EXPECT_FALSE(mgr->chain_intact(chain_a));
    ASSERT_TRUE(mgr->chain_intact(chain_b));

    // The next turn restores through chain_b and saves its own snapshot over the same blocks.
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(3, b, 2, 0, chain_b), 2);
    for (int i = 0; i < 2; ++i)
        ASSERT_EQ(mgr->block_table(3)[i], chain_b[i].block_id) << "block " << i;
    const auto chain_c = mgr->adopt_chain(3, b, 2, 0, 0);
    EXPECT_TRUE(mgr->chain_intact(chain_c));
    EXPECT_TRUE(mgr->chain_intact(chain_b)) << "promoting the shadow re-serialled it";
    mgr->free_sequence(3);
    EXPECT_TRUE(mgr->chain_intact(chain_b));
    // The promoted shadow is the primary now: a lookup without the chain finds it.
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(4, b, 2), 2);
    EXPECT_EQ(mgr->block_table(4)[0], chain_b[0].block_id);
    mgr->free_sequence(4);
}

// A held cached block is counted reclaimable but frees nothing when reclaimed, so an admitted
// request can fail allocation; the cached blocks it took go back bound, their chain intact.
TEST(KVCacheManagerTest, FailedPrefixAllocationKeepsTakenCachedBlocksBound) {
    auto mgr = MakeManager(8);
    mgr->set_prefix_caching_enabled(true);
    std::vector<int32_t> a(40), c(48), d(128);
    std::iota(a.begin(), a.end(), 1);
    std::iota(c.begin(), c.end(), 3000);
    std::copy(a.begin(), a.begin() + 32, d.begin());
    std::iota(d.begin() + 32, d.end(), 5000);

    ASSERT_EQ(mgr->allocate_blocks_with_prefix(0, a, 0), 0);
    const auto chain_a = mgr->adopt_chain(0, a, 2, 0, 0);
    mgr->free_sequence(0);
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(1, c, 0), 0);
    mgr->register_block_hashes(1, c);
    const int c0 = mgr->block_table(1)[0];
    mgr->free_sequence(1);
    ASSERT_EQ(mgr->num_cached_blocks(), 5);
    std::vector<size_t> c_hashes;
    ASSERT_EQ(mgr->longest_cached_prefix_blocks(c, c_hashes), 3);
    ASSERT_EQ(mgr->hold_cached_block(c_hashes[0], 9), c0);  // e.g. a transcript tail being restored

    // 3 free + 5 reclaimable = 8 blocks admitted; the held one frees nothing: 2 taken + 5 < 8.
    ASSERT_TRUE(mgr->can_allocate(8));
    ASSERT_LT(mgr->allocate_blocks_with_prefix(2, d, 2, 0, chain_a), 0);
    EXPECT_TRUE(mgr->chain_intact(chain_a)) << "rollback freed the cached blocks it took";
    EXPECT_EQ(mgr->num_cached_blocks(), 2) << "chain_a's blocks back in the cache, c's reclaimed";
    mgr->release_held_block(9);
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(3, a, 2, 0, chain_a), 2);
    mgr->free_sequence(3);
}

// Same block ids, same hashes, another forward: only the bind serial tells the chains apart.
TEST(KVCacheManagerTest, SnapshotChainBreaksOnSameBlockRebound) {
    auto mgr = MakeManager(1);  // one block: every allocation gets the same id
    mgr->set_prefix_caching_enabled(true);
    std::vector<int32_t> a(16), filler(16);
    std::iota(a.begin(), a.end(), 1);
    std::iota(filler.begin(), filler.end(), 500);

    ASSERT_EQ(mgr->allocate_blocks_with_prefix(0, a, 0), 0);
    const auto chain_a = mgr->adopt_chain(0, a, 1, 0, 0);
    ASSERT_EQ(chain_a.size(), 1u);
    mgr->free_sequence(0);
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(1, filler, 0), 0);  // evicts the cached block
    mgr->free_sequence(1);
    ASSERT_EQ(mgr->allocate_blocks_with_prefix(2, a, 0), 0);
    mgr->register_block_hashes(2, a);
    ASSERT_EQ(mgr->block_table(2)[0], chain_a[0].block_id);
    EXPECT_FALSE(mgr->chain_intact(chain_a));
    mgr->free_sequence(2);
}

}  // namespace
}  // namespace imp
