#pragma once

#include "core/cuda_raii.h"
#include "memory/kv_binding_index.h"
#include "memory/kv_cache.h"
#include "memory/kv_chain_link.h"
#include "memory/kv_host_spill.h"
#include "memory/kv_pin_set.h"
#include "memory/kv_seq_blocks.h"
#include "memory/kv_swa_tables.h"
#include <cuda_runtime_api.h>
#include <chrono>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>
#include <memory>
#include <utility>

namespace imp {

struct KVCacheStats {
    int active_sequences = 0;
    int total_blocks = 0;
    int free_blocks = 0;
    int cached_blocks = 0;
    int pinned_blocks = 0;
};

class KVCacheManager {
public:
    explicit KVCacheManager(std::unique_ptr<KVCache> cache);

    // ── Sequence management ──────────────────────────────────────────

    // Allocate num_blocks new blocks for a sequence, appending to its existing block table.
    // On failure (pool exhausted mid-allocation) all blocks allocated during this call are
    // rolled back and the function returns false.
    [[nodiscard]] bool allocate_blocks(int seq_id, int num_blocks);

    // Allocate and append a single block to an existing sequence.
    // Returns the new block_id, or -1 on failure.
    [[nodiscard]] int append_block(int seq_id);

    // Free every block owned by a sequence (respecting ref-counts via cache_->free_block)
    // and remove it from all tracking structures. With prefix caching enabled, blocks whose
    // ref_count drops to 0 are kept in the block hash table for potential reuse.
    void free_sequence(int seq_id);

    // Return the block table for a sequence (empty vector if unknown).
    const std::vector<int>& block_table(int seq_id) const;

    // Access the underlying KV cache (for runtime block_size, dtype, etc.).
    KVCache* kv_cache() const { return cache_.get(); }

    // Number of free blocks in the underlying cache.
    int num_free_blocks() const;

    // Check whether num_blocks blocks are available: free pool plus reclaimable cached
    // blocks, minus what live sequences have already been promised (set_decode_reservation).
    // Live sequences' blocks never count: there is no recompute path (#1635).
    [[nodiscard]] bool can_allocate(int num_blocks) const;

    // Promise total_blocks (prompt + decode) to a sequence at admission. The unwritten part
    // is subtracted from can_allocate() until the blocks are actually appended, so a later
    // request queues instead of being admitted against memory the running one needs (#1635).
    // Cleared by free_sequence().
    void set_decode_reservation(int seq_id, int total_blocks);

    // Promised-but-not-yet-held blocks, summed over live sequences.
    [[nodiscard]] int outstanding_reserved_blocks() const;

    // ── Content-addressed prefix caching ─────────────────────────────

    // Enable or disable automatic content-addressed prefix caching.
    // When enabled, freed blocks are retained in a hash table keyed by
    // token content, and allocate_blocks_with_prefix() reuses them.
    void set_prefix_caching_enabled(bool enabled) { prefix_caching_enabled_ = enabled; }
    [[nodiscard]] bool prefix_caching_enabled() const { return prefix_caching_enabled_; }

    // Allocate blocks for a sequence, reusing cached KV blocks matching the token prefix.
    // Returns the number of prefix blocks reused; caller skips prefill for the first
    // result * kKVBlockSize tokens. Reuse stops at the first non-cached block (a hole after
    // an evicted block must not count). max_reuse_blocks caps reuse (-1 = unlimited);
    // hybrid models pass the recurrent-snapshot boundary so prefill never rewrites shared
    // blocks beyond the restorable state position. Returns -1 on allocation failure.
    // content_salt seeds the hash chain: the cache is addressed by TOKEN IDS alone, which is
    // not enough for a multimodal prompt (every image token shares an id), so a hash of the
    // image content makes chains diverge from block 0; a hit then requires the same tokens
    // AND the same picture. 0 for text (unchanged behaviour).
    // restore_chain (hybrid restore, #2409): the first links' blocks are reused as-is, never the
    // hash map's binding, so the restored state meets the KV of its own forward (#2174).
    [[nodiscard]] int allocate_blocks_with_prefix(int seq_id, std::span<const int32_t> tokens,
                                                  int max_reuse_blocks = -1, size_t content_salt = 0,
                                                  std::span<const KvChainLink> restore_chain = {});

    // Read-only probe: length (in blocks) of the longest fully-cached contiguous block
    // prefix for `tokens`, without allocating anything. Fills chain_hashes with the chained
    // hash of every FULL block of tokens (independent of cache state); used by the hybrid
    // recurrent-snapshot lookup to pick a restore boundary before allocation.
    // with_host: the same prefix continued through blocks the host spill tier holds (#2203).
    int longest_cached_prefix_blocks(std::span<const int32_t> tokens, std::vector<size_t>& chain_hashes,
                                     size_t content_salt = 0, int* with_host = nullptr) const;

    // Register the block hashes for a sequence after prefill completes.
    // This must be called so that future sequences can match against
    // these blocks. `tokens` is the full token sequence.
    void register_block_hashes(int seq_id, std::span<const int32_t> tokens, size_t content_salt = 0);

    // Transcript snapshots (hybrid models, engine finish path): the recurrent state at the
    // END of a generation sits at an unaligned position n, and its last KV block is partial,
    // so register_block_hashes() leaves it out. adopt_chain binds it under the engine's transcript
    // key (never a full-block chain hash); these keep it reusable:
    //  - hold_cached_block: take a reference to the cached block under `key` for seq_id
    //    (returns its id, -1 = not cached) so no reclaim can hand it out before the copy.
    //  - clone_held_block: copy the held block into seq_id's own block at block_index on
    //    `stream` (KV + scales; the key min/max metadata is NOT copied, the engine refuses the
    //    path when that pool is on). The hold drops in free_sequence().

    // Recurrent-snapshot pairing (#2174): a snapshot restores only with the KV blocks its
    // forward attended to. adopt_chain binds seq_id's first n_full blocks (and, tail_key != 0,
    // block n_full under tail_key) to their hashes and returns the links. A hash already bound to
    // another forward's block keeps that binding; this block becomes a shadow version (#2409), so
    // another session re-forwarding a shared prefix no longer breaks this snapshot's chain.
    std::vector<KvChainLink> adopt_chain(int seq_id, std::span<const int32_t> tokens, int n_full,
                                         size_t content_salt, size_t tail_key);
    // True when every link is still bound (primary or shadow): same block, same bind serial.
    [[nodiscard]] bool chain_intact(std::span<const KvChainLink> chain) const;
    int hold_cached_block(size_t key, int seq_id);
    [[nodiscard]] bool clone_held_block(int seq_id, int block_index, cudaStream_t stream);
    void release_held_block(int seq_id);

    // Number of cached (unreferenced) blocks in the hash table.
    int num_cached_blocks() const;

    // Evict a single cached block (LRU order). Returns true if a block
    // was evicted, false if no cached blocks remain.
    [[nodiscard]] bool evict_cached_block();

    // ── Prefix block pinning (agentic workloads, KvPinSet) ──────────

    // Pin the first num_blocks blocks of seq_id's table as owner seq_id (KvPinSet::pin).
    void pin_prefix(int seq_id, int num_blocks);
    // Pin seq_id's table under session_id's owner (KvPinSet::pin_session, #2407).
    void pin_session(const std::string& session_id, int seq_id, int num_blocks, int64_t now_ms);
    // Unpins every owner without a live sequence (sessions, finished cache_control prompts); sink pins
    // of live sequences stay. Returns blocks made reclaimable. Admission's last resort on an idle pool.
    int release_idle_pins();
    // server.prefix_pin_budget_pct: share of the pool as committed when a pin is taken, so it follows the
    // pool growth. 0 = no pins, else at least 1 block. Unset: the KvPinSet budget stays as it is.
    void set_pin_budget_pct(int pct);
    // Unpin, budget, sessions and pin counts.
    KvPinSet& pins() { return pins_; }

    // Cached (unreferenced) blocks that are actually reclaimable, i.e.
    // excluding pinned blocks. O(1).
    int num_reclaimable_cached_blocks() const { return reclaimable_cached_count_; }
    // Cached prefix blocks reclaimed for new allocations since start: the
    // prefix cache's churn. Read by /metrics at scrape time.
    uint64_t cached_block_evictions() const {
        return cached_block_evictions_.load(std::memory_order_relaxed);
    }

    // ── Host spill tier (#2203) ──────────────────────────────────────
    // Reclaimed prefix blocks go to pinned host RAM (budget_bytes); a later prefix hit restores
    // them by H2D copy instead of re-prefill. False (tier off) without prefix caching, on SWA
    // layers or the key min/max pool, or when the pinned alloc fails. auto_sized: the budget came from
    // kv_cache.host_spill_mb=auto, a tier that cannot run logs INFO instead of WARN.
    [[nodiscard]] bool enable_host_spill(size_t budget_bytes, bool auto_sized = false);
    // Stream of the forwards that write KV. A restore waits for its queued work: a cancelled prefill frees
    // its blocks while its last chunk may still write them.
    void set_compute_stream(cudaStream_t stream) { compute_stream_ = stream; }
    const KVHostSpill* host_spill() const { return host_spill_.get(); }

    // SWA-aware sizing and SWA window snapshots (kv_cache.swa_sizing): the second positional
    // table per sequence. rollback()/free_sequence() keep it in lockstep.
    KvSwaTables& swa() { return swa_; }
    // Admission gate for window KV on demand: room for one more sequence beside `running`, emptying the
    // unused end of the pool (free and cached blocks) when free VRAM alone does not give it.
    [[nodiscard]] bool admit_window_slot(int running, bool allow_growth);

    // ── Speculative decoding rollback ────────────────────────────────

    // Truncate a sequence's block table to fit new_seq_len tokens, freeing blocks beyond
    // what's needed. Caller must also truncate its own token vectors. Correctly handles
    // partial blocks (only frees blocks entirely past the new length).
    void rollback(int seq_id, int new_seq_len);

    // ── StreamingLLM middle eviction ─────────────────────────────────

    // Free the "middle" blocks of a sequence, keeping the first n_sink_tokens (attention
    // sinks) and the last n_window_tokens (sliding window). Sink blocks become pinned. Freed
    // slots become sentinel -1 so the block table length (positional alignment) is
    // unchanged; the decode kernel must be the streaming-aware variant (n_sinks > 0) so -1
    // slots are skipped. Idempotent once the sequence has been streamed. Returns the number
    // of physical blocks freed.
    int evict_middle_blocks(int seq_id, int n_sink_tokens, int n_window_tokens);

    // ── Stats ────────────────────────────────────────────────────────

    // Snapshot of all cache statistics.
    KVCacheStats stats() const;

    // Individual stats (convenience wrappers).
    int num_active_sequences() const;
    int total_allocated_blocks() const;

    // ── Persistent prefix cache (roadmap row 126, kv_cache_manager_persist.cpp) ──
    // Bookkeeping only: runtime/prefix_persist/ copies the bytes (kv_block_to_host / _from_host).

    // A cached device block and the binding its KV belongs to (what snapshot chains name).
    struct PersistedBinding {
        int block_id = -1;
        KvChainLink identity;
    };
    // Every cached block with a binding (primary or shadow), least recently used first.
    [[nodiscard]] std::vector<PersistedBinding> persist_bindings() const;
    // Binds a block whose KV the caller already filled to hash (a shadow when hash is bound) and
    // hands it to the cache as most recently used. Returns its binding; block_id -1 when prefix
    // caching is off or ref is empty.
    KvChainLink adopt_persisted_block(size_t hash, BlockRef ref);

    // ── Hashing utility (public for testing) ─────────────────────────

    // Compute the hash for a block of tokens. `parent_hash` is the hash
    // of the preceding block (0 for the first block). If the block has
    // fewer than kKVBlockSize tokens, it is NOT cacheable (partial block).
    static size_t compute_block_hash(std::span<const int32_t> tokens, size_t parent_hash);

private:
    using SeqBlocks = KvSeqBlocks;

    // Erase a block's prefix-hash entries when this is its last reference.
    // A stale hash->id entry on a block that is about to be free-listed lets
    // a later prefix match share a block the allocator still hands out.
    void drop_stale_hash_if_last(int block_id);

    // Rollback a partial block allocation: drop the references added after
    // original_size, trim the hashes vector, and erase the sequence entries
    // if empty. Blocks listed in from_cache go back to the cache LRU with their binding.
    void rollback_partial_allocation(int seq_id, SeqBlocks& blocks, std::vector<size_t>& hashes,
                                     size_t original_size, std::span<const int> from_cache = {});
    // Block to reuse for block_hash: the link's block if its chain holds, else the hash map's
    // binding (stale entries dropped); -1 = miss.
    int reusable_block_(size_t block_hash, const KvChainLink* link);
    // Moves block_id's reference out of the cache LRU into blocks (true), or shares a live one.
    [[nodiscard]] bool take_block_(SeqBlocks& blocks, int block_id);

    // Host spill (kv_cache_manager_spill.cpp): spill_block_ copies a reclaimed block out under its
    // binding (slot_key) and completes before returning (the block is reused next). restore_spilled_
    // enqueues the H2D copy on spill_stream_; flush_spill_restores_ waits for all of them before
    // allocate_blocks_with_prefix returns. Stream order keeps a slot's pending H2D ahead of a later
    // D2H into the same slot.
    void spill_block_(int block_id, size_t hash);
    // link: the snapshot chain's binding to restore (its own slot), nullptr = the hash's newest slot. Binds
    // the block (shadow beside another primary) and records its origin.
    [[nodiscard]] bool restore_spilled_(size_t hash, const KvChainLink* link, int block_id);
    void flush_spill_restores_();
    bool spill_restores_pending_ = false;

    // Underlying block-level cache (owns the memory pool).
    std::unique_ptr<KVCache> cache_;
    std::unique_ptr<KVHostSpill> host_spill_;
    CudaStream spill_stream_;
    cudaStream_t compute_stream_ = nullptr;
    CudaEvent compute_idle_;  // compute_stream_ position the restores of one admission wait for
    [[nodiscard]] bool order_restores_after_compute_();
    // seq_id's table for pinning: an unhashed duplicate is replaced by the cached block a lookup finds.
    [[nodiscard]] std::vector<int> findable_blocks_(int seq_id) const;

    // seq_id -> ordered list of block ids.
    std::unordered_map<int, SeqBlocks> seq_blocks_;

    // seq_id -> reference on the cached partial block its transcript restore clones from
    // (hold_cached_block); dropped by release_held_block / free_sequence.
    std::unordered_map<int, BlockRef> held_blocks_;

    // ── Content-addressed prefix caching ─────────────────────────────
    bool prefix_caching_enabled_ = false;

    // hash -> block bindings, shadows, serials and host-restore origins.
    KvBindingIndex bindings_;
    // The host tier holds the KV of link's binding (its own slot, #2203).
    [[nodiscard]] bool host_holds_(const KvChainLink& link) const;

    // LRU list of cached (unreferenced) block IDs. When a block's
    // ref_count drops to 0, it goes to the tail. Eviction pops from head.
    std::list<int> cached_blocks_lru_;
    // The cache's OWN reference to each entry, alongside its LRU position. Before A7 step
    // 3.2 the cache held nothing: free_sequence() deliberately skipped the free and the
    // block survived at refcount 1, liveness by omission. Erasing an entry now drops the
    // reference, which returns the block to the pool.
    struct CachedEntry {
        std::list<int>::iterator lru_it;
        BlockRef ref;
    };
    std::unordered_map<int, CachedEntry> cached_blocks_map_;

    // seq_id -> vector of block hashes (parallel to seq_blocks_).
    // Used to maintain hash chain state for append_block operations.
    std::unordered_map<int, std::vector<size_t>> seq_block_hashes_;

    // Prefix pinning overlay. Two writers: pin_prefix()/pin_session() and evict_middle_blocks()
    // (StreamingLLM sinks). A block entering or leaving it moves the reclaimable count when cached.
    KvPinSet pins_;
    // SWA-group tables, parallel to seq_blocks_ (length read through a pointer to it).
    KvSwaTables swa_;

    // seq_id -> total blocks promised at admission (prompt + max_tokens).
    // Only the part not yet held counts against can_allocate().
    std::unordered_map<int, int> decode_reservations_;
    int pin_budget_pct_ = -1;  // set_pin_budget_pct; -1 = unset
    void refresh_pin_budget_();

    // Incrementally maintained count of reclaimable cached blocks
    // (cached_blocks_lru_.size() minus pinned cached blocks).
    // Avoids O(C) linear scan in can_allocate().
    int reclaimable_cached_count_ = 0;
    std::atomic<uint64_t> cached_block_evictions_{0};

    // Try to reclaim a cached block. Returns the block_id, or -1.
    int reclaim_cached_block();
    void evict_cached_(int block_id);
    int evictable_tail_() const;  // trailing pool blocks that are free or only cached
    int window_refused_running_ = 0;
    std::chrono::steady_clock::time_point window_retry_at_{};

    // Internal: allocate a fresh block, reclaiming cached blocks if needed.
    [[nodiscard]] BlockRef allocate_block_ref_with_eviction();
    [[nodiscard]] BlockRef acquire_block_with_eviction_();
};

}  // namespace imp
