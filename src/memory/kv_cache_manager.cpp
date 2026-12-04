#include "memory/kv_cache_manager.h"
#include "memory/device_alloc_all.h"
#include "core/logging.h"

#include <algorithm>
#include <cassert>
#include <cstdio>
#include <functional>
#include <cuda_runtime.h>
#include <utility>

namespace imp {

void KVCacheManager::drop_stale_hash_if_last(int block_id) {
    if (block_id >= 0 && cache_->ref_count(block_id) == 1)
        unbind_block_(block_id);
}

void KVCacheManager::rollback_partial_allocation(int seq_id, SeqBlocks& blocks, std::vector<size_t>& hashes,
                                                 size_t original_size, std::span<const int> from_cache) {
    flush_spill_restores_();  // no block goes back to the pool with an H2D copy in flight
    for (size_t j = original_size; j < blocks.size(); ++j) {
        const int id = blocks.id_at(j);
        // A block taken from the cache goes back bound: freeing it broke the chains naming it.
        if (id >= 0 && std::ranges::find(from_cache, id) != from_cache.end() && cache_->ref_count(id) == 1 &&
            has_binding_(id) && !cached_blocks_map_.contains(id)) {
            cached_blocks_lru_.push_back(id);
            cached_blocks_map_.emplace(id, CachedEntry{std::prev(cached_blocks_lru_.end()), blocks.take(j)});
            if (!pinned_blocks_.contains(id))
                reclaimable_cached_count_++;
            continue;
        }
        drop_stale_hash_if_last(id);
    }
    blocks.resize(original_size);  // dropping the refs is the free
    hashes.resize(original_size);
    if (blocks.empty()) {
        seq_blocks_.erase(seq_id);
        seq_block_hashes_.erase(seq_id);
    }
}

// ─── Construction / destruction ──────────────────────────────────────

KVCacheManager::KVCacheManager(std::unique_ptr<KVCache> cache) : cache_(std::move(cache)) {}

KVCacheManager::~KVCacheManager() {
    if (h_swa_descs_) {
        IMP_CUDA_CHECK_LOG(cudaFreeHost(h_swa_descs_));
        h_swa_descs_ = nullptr;
    }
    if (d_swa_descs_) {
        device_free_all(d_swa_descs_);
        d_swa_descs_ = nullptr;
    }
}

// ─── Hashing utility ─────────────────────────────────────────────────

size_t KVCacheManager::compute_block_hash(std::span<const int32_t> tokens, size_t parent_hash) {
    // FNV-1a inspired hash that chains with the parent block's hash.
    // This ensures that block N's hash depends on all preceding blocks,
    // so two sequences must share an identical prefix to match.
    size_t hash = parent_hash ^ 0xcbf29ce484222325ULL;
    for (int32_t tok : tokens) {
        hash ^= static_cast<size_t>(static_cast<uint32_t>(tok));
        hash *= 0x100000001b3ULL;
    }
    return hash;
}

// ─── Sequence management ─────────────────────────────────────────────

bool KVCacheManager::allocate_blocks(int seq_id, int num_blocks) {
    if (num_blocks <= 0)
        return true;

    auto& blocks = seq_blocks_[seq_id];
    const size_t original_size = blocks.size();

    for (int i = 0; i < num_blocks; ++i) {
        BlockRef ref = allocate_block_ref_with_eviction();
        if (!ref) {
            // Rollback: dropping the refs added in *this* call frees them.
            blocks.resize(original_size);

            // If the sequence had no blocks before and we failed to
            // allocate any, remove the empty entry we just created.
            if (blocks.empty()) {
                seq_blocks_.erase(seq_id);
            }
            return false;
        }
        blocks.push(std::move(ref));
    }

    // Make sure the sequence is tracked in the LRU list.
    if (!lru_map_.contains(seq_id)) {
        lru_order_.push_back(seq_id);
        lru_map_[seq_id] = std::prev(lru_order_.end());
    }

    return true;
}

int KVCacheManager::append_block(int seq_id) {
    // The sequence must already exist.
    auto it = seq_blocks_.find(seq_id);
    if (it == seq_blocks_.end())
        return -1;

    BlockRef ref = allocate_block_ref_with_eviction();
    if (!ref)
        return -1;

    const int block_id = ref.id();
    it->second.push(std::move(ref));
    return block_id;
}

void KVCacheManager::free_sequence(int seq_id) {
    // Before the early return: a reservation outlives the block table it was
    // taken against, and an orphan keeps subtracting from can_allocate().
    decode_reservations_.erase(seq_id);
    release_held_block(seq_id);

    auto it = seq_blocks_.find(seq_id);
    if (it == seq_blocks_.end())
        return;

    SeqBlocks& seq = it->second;
    int n_cached = 0, n_unhashed = 0, n_shared = 0, n_inmap = 0;
    for (size_t i = 0; i < seq.size(); ++i) {
        const int block_id = seq.id_at(i);
        // A hole marks a slot whose physical block was freed by
        // evict_middle_blocks (StreamingLLM). Nothing to hand over.
        if (block_id < 0)
            continue;
        if (prefix_caching_enabled_ && !pinned_blocks_.contains(block_id)) {
            if (cached_blocks_map_.contains(block_id))
                n_inmap++;  // already listed by the cache: a stale entry, this block was reused
            else if (cache_->ref_count(block_id) != 1)
                n_shared++;
            else if (!has_binding_(block_id))
                n_unhashed++;
            else
                n_cached++;
        }
        // Pinned blocks survive free_sequence: keep ref_count=1, add to
        // cached LRU for reuse. They remain in pinned_blocks_ and cannot
        // be evicted until unpin_prefix() is called.
        if (pinned_blocks_.contains(block_id)) {
            // Pinned blocks: keep alive with ref_count=1, add to cached LRU
            // so num_cached_blocks() reports them, but do NOT count as
            // reclaimable (pinned blocks cannot be evicted until unpinned).
            if (!cached_blocks_map_.contains(block_id)) {
                // The cache does not own this block yet: MOVE this sequence's
                // reference into it. Same refcount as before, now held by an
                // owner rather than retained by an omitted free.
                cached_blocks_lru_.push_back(block_id);
                cached_blocks_map_.emplace(
                    block_id, CachedEntry{std::prev(cached_blocks_lru_.end()), seq.take(i)});
                // NOT incrementing reclaimable_cached_count_ — pinned blocks excluded
            }
            // Otherwise the cache already owns it and this sequence's
            // reference simply drops with the table below.
            continue;
        }

        if (prefix_caching_enabled_ && cache_->ref_count(block_id) == 1) {
            // This sequence is the last reference. Check if the block is
            // registered in the hash table (or as a shadow version) for potential reuse.
            if (has_binding_(block_id)) {
                // Move this sequence's reference into the cache.
                if (!cached_blocks_map_.contains(block_id)) {
                    cached_blocks_lru_.push_back(block_id);
                    cached_blocks_map_.emplace(
                        block_id, CachedEntry{std::prev(cached_blocks_lru_.end()), seq.take(i)});
                    reclaimable_cached_count_++;
                }
                continue;
            }
        }

        // Normal case: the reference drops with the table below.
    }

    IMP_LOG_DEBUG(
        "prefix cache: seq %d freed, %d of %zu blocks cached (%d unhashed, %d shared with a live "
        "sequence, %d already listed, %zu cached total)",
        seq_id, n_cached, seq.size(), n_unhashed, n_shared, n_inmap, cached_blocks_lru_.size());
    seq_blocks_.erase(it);
    seq_block_hashes_.erase(seq_id);

    // SWA table: free every live SWA-group block (never hashed/pinned/shared).
    if (auto sit = seq_swa_blocks_.find(seq_id); sit != seq_swa_blocks_.end()) {
        for (int bid : sit->second)
            if (bid >= 0)
                cache_->free_swa_block(bid);
        seq_swa_blocks_.erase(sit);
        swa_trim_cursor_.erase(seq_id);
    }

    // Remove from LRU tracking.
    auto lru_it = lru_map_.find(seq_id);
    if (lru_it != lru_map_.end()) {
        lru_order_.erase(lru_it->second);
        lru_map_.erase(lru_it);
    }
}

const std::vector<int>& KVCacheManager::block_table(int seq_id) const {
    static const std::vector<int> empty;
    auto it = seq_blocks_.find(seq_id);
    if (it == seq_blocks_.end())
        return empty;
    return it->second.ids();
}

int KVCacheManager::num_free_blocks() const { return cache_->num_free_blocks(); }

// ─── LRU eviction ────────────────────────────────────────────────────

void KVCacheManager::touch(int seq_id) {
    auto it = lru_map_.find(seq_id);
    if (it == lru_map_.end()) {
        // Sequence is not tracked yet -- add it at the tail.
        lru_order_.push_back(seq_id);
        lru_map_[seq_id] = std::prev(lru_order_.end());
        return;
    }
    // Splice to the tail (most recently used).
    lru_order_.splice(lru_order_.end(), lru_order_, it->second);
}

int KVCacheManager::evict_lru() {
    if (lru_order_.empty())
        return -1;

    // Skip pinned sequences, find the first unpinned LRU victim. Every lru_order_ entry is
    // LIVE (free_sequence removes finished ones) and imp has no recompute-on-resume path, so
    // freeing a live sequence's KV here corrupts it. The engine no longer calls this to make
    // room under KV pressure (it reject-newests instead); kept as a manager primitive + unit
    // test. Do NOT reintroduce engine-side eviction of live sequences without a
    // preempt-and-recompute path.
    for (auto it = lru_order_.begin(); it != lru_order_.end(); ++it) {
        int candidate = *it;
        if (pinned_seq_blocks_.contains(candidate))
            continue;
        free_sequence(candidate);  // also removes from lru_order_ / lru_map_
        return candidate;
    }

    return -1;  // All sequences are pinned.
}

void KVCacheManager::set_decode_reservation(int seq_id, int total_blocks) {
    if (total_blocks <= 0) {
        decode_reservations_.erase(seq_id);
        return;
    }
    decode_reservations_[seq_id] = total_blocks;
}

int KVCacheManager::outstanding_reserved_blocks() const {
    int outstanding = 0;
    for (const auto& [seq_id, promised] : decode_reservations_) {
        auto it = seq_blocks_.find(seq_id);
        const int held = it == seq_blocks_.end() ? 0 : static_cast<int>(it->second.size());
        if (promised > held)
            outstanding += promised - held;
    }
    return outstanding;
}

bool KVCacheManager::can_allocate(int num_blocks) const {
    if (num_blocks <= 0)
        return true;

    // Free pool + reclaimable cached blocks (O(1) via counter), minus what running
    // sequences have already been promised and not yet written. Deliberately no second
    // source: the old slow path also added live LRU sequences' blocks, which evict_lru()
    // would have to free, but evict_lru() has no production caller (freeing a live
    // sequence's KV corrupts it, no recompute path). That predicate answered "there is room"
    // with memory that never comes back (#1635).
    const int available = cache_->num_free_blocks() + reclaimable_cached_count_ -
                          outstanding_reserved_blocks();
    return available >= num_blocks;
}

// ─── Content-addressed prefix caching ────────────────────────────────

int KVCacheManager::longest_cached_prefix_blocks(std::span<const int32_t> tokens,
                                                 std::vector<size_t>& chain_hashes, size_t content_salt,
                                                 int* with_host) const {
    chain_hashes.clear();
    const int num_tokens = static_cast<int>(tokens.size());
    const int full_blocks = num_tokens / cache_->block_size();
    int cached = 0, on_device = 0;
    bool chain_intact = true;
    size_t parent_hash = content_salt;
    for (int b = 0; b < full_blocks; ++b) {
        size_t h = compute_block_hash(
            tokens.subspan(static_cast<size_t>(b) * cache_->block_size(), cache_->block_size()),
            parent_hash);
        chain_hashes.push_back(h);
        parent_hash = h;
        const bool dev = block_hash_to_id_.contains(h);
        if (dev && on_device == b)
            on_device = b + 1;
        if (chain_intact && (dev || (host_spill_ && host_spill_->contains(h)))) {
            cached = b + 1;
        } else if (chain_intact) {
            chain_intact = false;
            char ids[256];
            int off = 0;
            for (int t = 0; t < cache_->block_size() && off < 240; ++t)
                off += snprintf(ids + off, sizeof(ids) - off, "%d ",
                                tokens[(static_cast<size_t>(b) * cache_->block_size()) + t]);
            IMP_LOG_DEBUG("prefix cache: lookup chain breaks at block %d of %d (hash %zx, parent %zx) ids %s",
                          b, full_blocks, h,
                          chain_hashes.size() >= 2 ? chain_hashes[chain_hashes.size() - 2] : 0, ids);
        }
    }
    if (with_host)
        *with_host = cached;
    return on_device;
}

int KVCacheManager::reusable_block_(size_t block_hash, const KvChainLink* link) {
    if (link != nullptr) {
        const int cb = link->hash == block_hash ? device_block_of_(*link) : -1;
        const bool alive = cb >= 0 && (cached_blocks_map_.contains(cb) || cache_->ref_count(cb) > 0);
        return alive ? cb : -1;
    }
    auto hit = block_hash_to_id_.find(block_hash);
    if (hit == block_hash_to_id_.end())
        return -1;
    if (cache_->ref_count(hit->second) == 0 && !cached_blocks_map_.contains(hit->second)) {
        // Stale entry: the mapped block is free-listed (ref 0, not cached). Reusing it would
        // double-own the block. Drop the entry loudly and treat as a miss.
        IMP_LOG_WARN("prefix cache: stale hash entry for free block %d — dropping", hit->second);
        block_id_to_hash_.erase(hit->second);
        block_hash_to_id_.erase(hit);
        return -1;
    }
    return hit->second;
}

bool KVCacheManager::take_block_(SeqBlocks& blocks, int block_id) {
    auto cached_it = cached_blocks_map_.find(block_id);
    if (cached_it == cached_blocks_map_.end()) {
        blocks.push(cache_->share_block(block_id));  // actively referenced by another sequence
        return false;
    }
    // The reference MOVES from the cache to this sequence. Leaving the LRU means leaving the
    // reclaimable count; pinned blocks were never counted.
    cached_blocks_lru_.erase(cached_it->second.lru_it);
    blocks.push(std::move(cached_it->second.ref));
    cached_blocks_map_.erase(cached_it);
    if (!pinned_blocks_.contains(block_id))
        reclaimable_cached_count_--;
    return true;
}

int KVCacheManager::allocate_blocks_with_prefix(int seq_id, std::span<const int32_t> tokens,
                                                int max_reuse_blocks, size_t content_salt,
                                                std::span<const KvChainLink> restore_chain) {
    const int num_tokens = static_cast<int>(tokens.size());
    if (num_tokens <= 0)
        return 0;

    int total_blocks = (num_tokens + cache_->block_size() - 1) / cache_->block_size();
    auto& blocks = seq_blocks_[seq_id];
    const size_t original_size = blocks.size();

    // We should only be called for a fresh sequence (no existing blocks).
    if (!blocks.empty()) {
        // Fall back to plain allocation for the remaining blocks.
        int existing = static_cast<int>(blocks.size());
        int additional = total_blocks - existing;
        if (additional > 0) {
            return allocate_blocks(seq_id, additional) ? 0 : -1;
        }
        return 0;
    }

    auto& hashes = seq_block_hashes_[seq_id];
    int reused_blocks = 0;
    size_t parent_hash = content_salt;
    // Reuse must form a contiguous prefix: once a block misses (or the caller's cap is
    // reached), later hash hits must NOT be shared, or a hole would leave uncomputed KV
    // inside the range the caller skips prefill for (possible when LRU eviction removed an
    // early block while later chain blocks survive).
    bool reuse_open = true;
    std::vector<int> from_cache;  // blocks moved out of the cache LRU: a failure puts them back

    for (int b = 0; b < total_blocks; ++b) {
        int block_start = b * cache_->block_size();
        int block_tokens = std::min(cache_->block_size(), num_tokens - block_start);

        // Only full blocks are cacheable.
        bool is_full_block = (block_tokens == cache_->block_size());

        if (max_reuse_blocks >= 0 && b >= max_reuse_blocks)
            reuse_open = false;

        if (prefix_caching_enabled_ && is_full_block) {
            size_t block_hash = compute_block_hash(tokens.subspan(block_start, block_tokens), parent_hash);

            // A restore chain names the block (its snapshot's own forward, #2174); else the hash map.
            const KvChainLink* link = b < static_cast<int>(restore_chain.size())
                                          ? &restore_chain[static_cast<size_t>(b)]
                                          : nullptr;
            const int reuse_id = reuse_open ? reusable_block_(block_hash, link) : -1;
            if (reuse_id >= 0) {
                if (take_block_(blocks, reuse_id))
                    from_cache.push_back(reuse_id);
                hashes.push_back(block_hash);
                parent_hash = block_hash;
                ++reused_blocks;
                continue;
            }
            // A chain continues only through the host slot holding its own binding's KV, and only
            // where no other forward's block holds the hash; anything else would pair foreign KV.
            if (link != nullptr && !host_holds_(*link))
                reuse_open = false;

            // No device hit (or reuse closed) — allocate a fresh block.
            BlockRef fresh = allocate_block_ref_with_eviction();
            if (!fresh) {
                // Rollback everything we allocated/shared in this call.
                rollback_partial_allocation(seq_id, blocks, hashes, original_size, from_cache);
                return -1;
            }
            // Host tier hit: restore the spilled KV and publish the block as computed (#2203).
            if (reuse_open && host_spill_ && restore_spilled_(block_hash, link, fresh.id())) {
                blocks.push(std::move(fresh));
                hashes.push_back(block_hash);
                parent_hash = block_hash;
                ++reused_blocks;
                continue;
            }
            reuse_open = false;

            blocks.push(std::move(fresh));
            hashes.push_back(block_hash);
            // Don't register in hash table yet — KV data hasn't been computed.
            // register_block_hashes() will be called after prefill.
            parent_hash = block_hash;
        } else {
            // Partial block or prefix caching disabled — plain allocation.
            BlockRef plain = allocate_block_ref_with_eviction();
            if (!plain) {
                rollback_partial_allocation(seq_id, blocks, hashes, original_size, from_cache);
                return -1;
            }

            blocks.push(std::move(plain));
            if (is_full_block) {
                size_t block_hash = compute_block_hash(tokens.subspan(block_start, block_tokens),
                                                       parent_hash);
                hashes.push_back(block_hash);
                parent_hash = block_hash;
            } else {
                hashes.push_back(0);  // Partial block, not cacheable.
            }
        }
    }

    // Track in LRU.
    if (!lru_map_.contains(seq_id)) {
        lru_order_.push_back(seq_id);
        lru_map_[seq_id] = std::prev(lru_order_.end());
    }

    if (reused_blocks > 0) {
        IMP_LOG_DEBUG("PrefixCache: seq %d reused %d/%d blocks (%d tokens skippable)", seq_id, reused_blocks,
                      total_blocks, reused_blocks * cache_->block_size());
    }
    flush_spill_restores_();
    return reused_blocks;
}

void KVCacheManager::register_block_hashes(int seq_id, std::span<const int32_t> tokens, size_t content_salt) {
    const int num_tokens = static_cast<int>(tokens.size());
    if (!prefix_caching_enabled_)
        return;

    auto blocks_it = seq_blocks_.find(seq_id);
    if (blocks_it == seq_blocks_.end())
        return;

    const auto& blocks = blocks_it->second;
    int total_blocks = static_cast<int>(blocks.size());

    auto& hashes = seq_block_hashes_[seq_id];
    size_t parent_hash = content_salt;

    for (int b = 0; b < total_blocks; ++b) {
        int block_start = b * cache_->block_size();
        int block_tokens = std::min(cache_->block_size(), num_tokens - block_start);

        if (block_tokens < cache_->block_size())
            break;  // Only full blocks are cacheable.

        // Skip recomputation if hash was already computed during allocate_blocks_with_prefix
        int block_id = blocks.id_at(static_cast<size_t>(b));
        if (b < static_cast<int>(hashes.size()) && hashes[b] != 0) {
            size_t existing_hash = hashes[b];
            if (!block_hash_to_id_.contains(existing_hash)) {
                bind_(existing_hash, block_id);
            }
            parent_hash = existing_hash;
            continue;
        }

        size_t block_hash = compute_block_hash(tokens.subspan(block_start, block_tokens), parent_hash);

        if (b < static_cast<int>(hashes.size())) {
            hashes[b] = block_hash;
        } else {
            hashes.push_back(block_hash);
        }

        if (!block_hash_to_id_.contains(block_hash)) {
            bind_(block_hash, block_id);
        } else if (block_hash_to_id_[block_hash] != block_id) {
            IMP_LOG_DEBUG(
                "prefix cache: seq %d block %d hash %zx already maps to block %d (this one stays unhashed)",
                seq_id, b, block_hash, block_hash_to_id_[block_hash]);
        }

        parent_hash = block_hash;
    }
}

void KVCacheManager::bind_(size_t hash, int block_id) {
    block_hash_to_id_[hash] = block_id;
    block_id_to_hash_[block_id] = hash;
    // A shadow of the same hash promoted to primary keeps its serial: its chains stay intact.
    if (auto s = shadow_id_to_hash_.find(block_id); s != shadow_id_to_hash_.end()) {
        const bool same = s->second == hash;
        shadow_id_to_hash_.erase(s);
        if (same && block_bind_serial_.contains(block_id))
            return;
    }
    block_bind_serial_[block_id] = next_bind_serial_++;
}

void KVCacheManager::unbind_block_(int block_id) {
    shadow_id_to_hash_.erase(block_id);
    if (auto it = block_id_to_hash_.find(block_id); it != block_id_to_hash_.end()) {
        if (auto h = block_hash_to_id_.find(it->second);
            h != block_hash_to_id_.end() && h->second == block_id)
            block_hash_to_id_.erase(h);
        block_id_to_hash_.erase(it);
    }
    block_bind_serial_.erase(block_id);
    if (auto o = block_origin_.find(block_id); o != block_origin_.end()) {
        if (auto r = restored_by_serial_.find(o->second.serial);
            r != restored_by_serial_.end() && r->second == block_id)
            restored_by_serial_.erase(r);
        block_origin_.erase(o);
    }
}

// A fresh block carries no binding: its KV is about to be rewritten.
BlockRef KVCacheManager::allocate_block_ref_with_eviction() {
    BlockRef ref = acquire_block_with_eviction_();
    if (ref)
        unbind_block_(ref.id());
    return ref;
}

std::vector<KvChainLink> KVCacheManager::adopt_chain(int seq_id, std::span<const int32_t> tokens, int n_full,
                                                     size_t content_salt, size_t tail_key) {
    std::vector<KvChainLink> chain;
    auto it = seq_blocks_.find(seq_id);
    const int bs = cache_->block_size();
    const int n_links = n_full + (tail_key != 0 ? 1 : 0);
    if (!prefix_caching_enabled_ || it == seq_blocks_.end() || n_full < 0 ||
        static_cast<int>(it->second.size()) < n_links || static_cast<int>(tokens.size()) < n_full * bs)
        return chain;
    chain.reserve(static_cast<size_t>(n_links));
    size_t parent = content_salt;
    for (int b = 0; b < n_links; ++b) {
        size_t hash = tail_key;
        if (b < n_full) {
            hash = compute_block_hash(tokens.subspan(static_cast<size_t>(b) * bs, bs), parent);
            parent = hash;
        }
        const int own = it->second.id_at(static_cast<size_t>(b));
        if (own < 0)
            return {};
        auto hit = block_hash_to_id_.find(hash);
        if (hit == block_hash_to_id_.end()) {
            // A shadow of this hash whose primary was reclaimed is promoted: bind_ keeps its
            // serial and origin, so the chains naming it stay intact.
            if (auto s = shadow_id_to_hash_.find(own); s == shadow_id_to_hash_.end() || s->second != hash)
                unbind_block_(own);
            bind_(hash, own);
        } else if (auto s = shadow_id_to_hash_.find(own);
                   hit->second != own && (s == shadow_id_to_hash_.end() || s->second != hash)) {
            // Another forward's block keeps the binding (and its snapshots); this KV becomes a shadow.
            unbind_block_(own);
            shadow_id_to_hash_[own] = hash;
            block_bind_serial_[own] = next_bind_serial_++;
            IMP_LOG_DEBUG(
                "prefix cache: snapshot chain of seq %d keeps block %d hash %zx as shadow %d (primary %d)",
                seq_id, b, hash, own, hit->second);
        }
        chain.push_back(identity_(hash, own));  // a restored block names the binding its KV came from
    }
    return chain;
}


void KVCacheManager::register_partial_block(int seq_id, std::span<const int32_t> tokens, size_t key) {
    if (!prefix_caching_enabled_ || key == 0)
        return;
    const int bs = cache_->block_size();
    const int n = static_cast<int>(tokens.size());
    if (n % bs == 0)
        return;  // no partial block: the full-block chain covers everything
    auto it = seq_blocks_.find(seq_id);
    if (it == seq_blocks_.end())
        return;
    const int block_id = it->second.id_at(static_cast<size_t>(n / bs));
    if (block_id < 0 || block_id_to_hash_.contains(block_id))
        return;
    if (block_hash_to_id_.contains(key))
        return;  // same transcript already cached
    bind_(key, block_id);
}

int KVCacheManager::hold_cached_block(size_t key, int seq_id) {
    release_held_block(seq_id);
    auto hit = block_hash_to_id_.find(key);
    if (hit == block_hash_to_id_.end())
        return -1;
    const int block_id = hit->second;
    if (cache_->ref_count(block_id) == 0) {
        // Stale entry on a free-listed block (allocate_blocks_with_prefix drops these too).
        block_id_to_hash_.erase(block_id);
        block_hash_to_id_.erase(hit);
        return -1;
    }
    held_blocks_.emplace(seq_id, cache_->share_block(block_id));
    return block_id;
}

bool KVCacheManager::clone_held_block(int seq_id, int block_index, cudaStream_t stream) {
    auto held = held_blocks_.find(seq_id);
    if (held == held_blocks_.end() || !held->second)
        return false;
    auto it = seq_blocks_.find(seq_id);
    if (it == seq_blocks_.end())
        return false;
    const int dst = it->second.id_at(static_cast<size_t>(block_index));
    const int src = held->second.id();
    if (dst < 0 || src < 0 || dst == src)
        return false;
    if (cache_->ref_count(dst) != 1)
        return false;  // the destination must be this sequence's own block
    cache_->copy_blocks_device(&src, &dst, 1, stream);
    return true;
}

void KVCacheManager::release_held_block(int seq_id) { held_blocks_.erase(seq_id); }

int KVCacheManager::num_cached_blocks() const { return static_cast<int>(cached_blocks_lru_.size()); }

bool KVCacheManager::evict_cached_block() {
    int block_id = reclaim_cached_block();
    return block_id >= 0;
}

int KVCacheManager::reclaim_cached_block() {
    if (reclaimable_cached_count_ <= 0)
        return -1;

    // Skip pinned blocks at the front of the LRU. Bounded by the list size
    // so a drifted reclaimable count can never spin on a pinned-only LRU.
    for (size_t n = cached_blocks_lru_.size(); n > 0; --n) {
        if (!pinned_blocks_.contains(cached_blocks_lru_.front()))
            break;
        // Move pinned block to the back so we don't re-scan it
        cached_blocks_lru_.splice(cached_blocks_lru_.end(), cached_blocks_lru_, cached_blocks_lru_.begin());
    }
    if (cached_blocks_lru_.empty() || pinned_blocks_.contains(cached_blocks_lru_.front()))
        return -1;

    int block_id = cached_blocks_lru_.front();
    cached_blocks_lru_.pop_front();
    reclaimable_cached_count_--;
    cached_block_evictions_.fetch_add(1, std::memory_order_relaxed);

    // Remove from hash tables (spilling the KV to the host tier first when it is on).
    // A shadow goes too: it is the KV a recurrent snapshot chain names (#2409).
    if (auto h = block_id_to_hash_.find(block_id); h != block_id_to_hash_.end() && host_spill_)
        spill_block_(block_id, h->second);
    else if (auto s = shadow_id_to_hash_.find(block_id); s != shadow_id_to_hash_.end() && host_spill_)
        spill_block_(block_id, s->second);
    unbind_block_(block_id);  // primary or shadow binding and its serial

    // Dropping the cache's reference is what returns the block to the pool —
    // there is no separate free_block() call any more.
    cached_blocks_map_.erase(block_id);
    IMP_LOG_DEBUG("prefix cache: reclaimed cached block %d under pressure (%zu cached left, pool %d blocks)",
                  block_id, cached_blocks_lru_.size(), cache_->total_blocks());
    return block_id;
}

BlockRef KVCacheManager::acquire_block_with_eviction_() {
    BlockRef ref = cache_->acquire_block_ref();
    if (ref) {
        // A block the prefix cache still lists must never come off the free list: its
        // hash would then point at KV another sequence is about to overwrite.
        if (auto stale = cached_blocks_map_.find(ref.id()); stale != cached_blocks_map_.end()) {
            IMP_LOG_ERROR(
                "prefix cache: free list handed out block %d that the cache still lists "
                "(ref_count %d, %zu cached) — dropping the stale entry",
                ref.id(), cache_->ref_count(ref.id()), cached_blocks_lru_.size());
            unbind_block_(ref.id());
            cached_blocks_lru_.erase(stale->second.lru_it);
            if (!pinned_blocks_.contains(ref.id()))
                reclaimable_cached_count_--;
            cached_blocks_map_.erase(stale);
        }
        return ref;
    }

    // A growable pool below its ceiling grows BEFORE the prefix cache is reclaimed:
    // reclaiming first empties the cache while the pool sits at its planned commit (the LRU
    // front is the oldest chain's prefix block, so one reclaim breaks that whole chain).
    // Coarse steps, one driver mapping per growth; try_grow_to() refuses what is not free
    // above the headroom.
    if (cache_->growable() && cache_->ceiling_blocks() > cache_->total_blocks()) {
        const int have = cache_->total_blocks();
        if (cache_->growth().try_grow_to(have + std::max(64, have / 4)) > have) {
            ref = cache_->acquire_block_ref();
            if (ref)
                return ref;
        }
    }

    // Try reclaiming cached blocks (cheaper than evicting a sequence).
    while (!cached_blocks_lru_.empty()) {
        if (reclaim_cached_block() < 0)
            break;  // All remaining cached blocks are pinned.
        ref = cache_->acquire_block_ref();
        if (ref)
            return ref;
    }
    return BlockRef();  // Caller should try evict_lru() if needed.
}

// ─── Prefix block pinning ────────────────────────────────────────

void KVCacheManager::pin_prefix(int seq_id, int num_blocks) { pin_blocks_as_(seq_id, seq_id, num_blocks); }

void KVCacheManager::pin_blocks_as_(int owner, int seq_id, int num_blocks, bool sink) {
    if (pin_budget_blocks_ == 0 && !sink)
        return;  // server.prefix_pin_budget_pct = 0: no cache_control or session pins (#2503)
    auto it = seq_blocks_.find(seq_id);
    if (it == seq_blocks_.end())
        return;

    int to_pin = std::min(num_blocks, static_cast<int>(it->second.size()));
    if (to_pin <= 0)
        return;

    // Re-pinning replaces the owner's previous pin set.
    if (pinned_seq_blocks_.contains(owner))
        unpin_prefix(owner);

    // Budget: cap the request to the budget, then unpin the oldest owners
    // (FIFO) until the new pin fits. Evicted pins degrade to normal cached
    // blocks — still reusable, just no longer eviction-protected.
    if (pin_budget_blocks_ > 0) {
        to_pin = std::min(to_pin, pin_budget_blocks_);
        while (static_cast<int>(pin_refcount_.size()) + to_pin > pin_budget_blocks_ &&
               !pin_fifo_.empty()) {
            const int victim = pin_fifo_.front();
            unpin_prefix(victim);
            if (victim < 0)
                forget_session_owner_(victim);
        }
    }

    const auto& blocks = it->second;
    std::vector<int> owned;
    owned.reserve(to_pin);
    for (int i = 0; i < to_pin; ++i) {
        int bid = blocks.id_at(static_cast<size_t>(i));
        if (bid < 0)
            continue;  // StreamingLLM sentinel — physical block already freed
        bool already_pinned = pinned_blocks_.contains(bid);
        if (++pin_refcount_[bid] == 1 && !already_pinned) {
            pinned_blocks_.insert(bid);
            // Pinned blocks stay in the cached LRU (if there) so reuse and
            // reporting keep working, but they are excluded from the
            // reclaimable count; reclaim_cached_block() rotates past them.
            if (cached_blocks_map_.contains(bid))
                reclaimable_cached_count_--;
        }
        owned.push_back(bid);
    }
    if (owned.empty())
        return;

    int n_owned = static_cast<int>(owned.size());
    pinned_seq_blocks_[owner] = std::move(owned);
    pin_fifo_.push_back(owner);
    if (owner < 0)
        session_pinned_blocks_.fetch_add(n_owned, std::memory_order_relaxed);

    IMP_LOG_DEBUG("PinPrefix: owner %d pinned %d blocks (%zu unique pinned total)", owner, n_owned,
                  pin_refcount_.size());
}

void KVCacheManager::unpin_prefix(int seq_id) {
    auto it = pinned_seq_blocks_.find(seq_id);
    if (it == pinned_seq_blocks_.end())
        return;

    for (int bid : it->second) {
        auto rc = pin_refcount_.find(bid);
        if (rc == pin_refcount_.end())
            continue;
        if (--rc->second > 0)
            continue;  // still pinned by another owner
        pin_refcount_.erase(rc);
        pinned_blocks_.erase(bid);
        // While pinned the block was excluded from the reclaimable count; if it sits in the
        // cached LRU it is reclaimable again now. Blocks currently referenced by an active seq
        // are not in the LRU; their free_sequence() takes the normal hashed-block path later.
        if (cached_blocks_map_.contains(bid))
            reclaimable_cached_count_++;
    }

    if (seq_id < 0)
        session_pinned_blocks_.fetch_sub(static_cast<int>(it->second.size()), std::memory_order_relaxed);
    pinned_seq_blocks_.erase(it);
    pin_fifo_.remove(seq_id);
    IMP_LOG_DEBUG("UnpinPrefix: seq %d unpinned (%zu unique pinned remain)", seq_id,
                  pin_refcount_.size());
}

int KVCacheManager::num_pinned_blocks() const { return static_cast<int>(pinned_blocks_.size()); }

// ─── SWA-aware sizing (kv_cache.swa_sizing) ──────────────────────────

void KVCacheManager::enable_swa_sizing(int window_tokens, int slack_tokens) {
    if (!cache_->swa_enabled() || window_tokens <= 0) {
        IMP_LOG_WARN("KVCacheManager: enable_swa_sizing ignored (cache swa group %s, window=%d)",
                     cache_->swa_enabled() ? "present" : "absent", window_tokens);
        return;
    }
    swa_window_ = window_tokens;
    // Slack floor of one block covers the partially-filled boundary block;
    // the caller adds the spec-decode rollback depth on top.
    swa_slack_ = std::max(slack_tokens, cache_->block_size());
    IMP_LOG_INFO("KVCacheManager: SWA sizing enabled (window=%d, slack=%d, group=%d blocks)",
                 swa_window_, swa_slack_, cache_->swa_total_blocks());
}

bool KVCacheManager::swa_prepare(int seq_id, int from_tokens, int upto_tokens) {
    if (swa_window_ <= 0 || upto_tokens <= 0)
        return true;
    auto git = seq_blocks_.find(seq_id);
    if (git == seq_blocks_.end())
        return true;  // no global blocks yet — nothing to mirror
    auto& swa = seq_swa_blocks_[seq_id];
    const int bs = cache_->block_size();
    // Pad to the global table's length: new slots start as holes; only the
    // live tail below gets physical blocks.
    if (swa.size() < git->second.size())
        swa.resize(git->second.size(), -1);

    const long long live_start_tok =
        static_cast<long long>(std::min(from_tokens, upto_tokens)) - swa_window_ - swa_slack_;
    const int first_live = live_start_tok > 0 ? static_cast<int>(live_start_tok / bs) : 0;
    const int end_block = std::min(static_cast<int>((upto_tokens + bs - 1) / bs),
                                   static_cast<int>(swa.size()));
    for (int b = first_live; b < end_block; ++b) {
        if (swa[b] >= 0)
            continue;
        int id = cache_->allocate_swa_block();
        if (id < 0) {
            IMP_LOG_ERROR(
                "KVCacheManager: SWA block group exhausted (seq %d, block %d/%d, 0 free) — "
                "group undersized for the live span",
                seq_id, b, end_block);
            return false;
        }
        swa[b] = id;
    }
    return true;
}

void KVCacheManager::swa_trim(int seq_id, int committed_tokens) {
    if (swa_window_ <= 0)
        return;
    auto it = seq_swa_blocks_.find(seq_id);
    if (it == seq_swa_blocks_.end())
        return;
    auto& swa = it->second;
    const int bs = cache_->block_size();
    const long long dead_end_tok =
        static_cast<long long>(committed_tokens) - swa_window_ - swa_slack_;
    if (dead_end_tok <= 0)
        return;
    // Block b is dead when it ends at or before dead_end_tok: (b+1)*bs <= dead_end.
    const int dead_blocks = static_cast<int>(
        std::min<long long>(dead_end_tok / bs, static_cast<long long>(swa.size())));
    int& cursor = swa_trim_cursor_[seq_id];
    for (int b = cursor; b < dead_blocks; ++b) {
        if (swa[b] >= 0) {
            cache_->free_swa_block(swa[b]);
            swa[b] = -1;
        }
    }
    cursor = std::max(cursor, dead_blocks);
}

const std::vector<int>& KVCacheManager::swa_block_table(int seq_id) const {
    static const std::vector<int> empty;
    auto it = seq_swa_blocks_.find(seq_id);
    if (it == seq_swa_blocks_.end())
        return empty;
    return it->second;
}

// ─── SWA window snapshots (prefix caching for SWA-sized models) ──────

bool KVCacheManager::enable_swa_snapshots() {
    if (swa_window_ <= 0 || !cache_->swa_enabled())
        return false;
    if (swa_snap_bytes_ > 0)
        return true;  // already enabled
    const int bs = cache_->block_size();
    swa_snap_layers_.clear();
    for (int l = 0; l < cache_->n_layers(); ++l)
        if (cache_->layer_is_swa(l))
            swa_snap_layers_.push_back(l);
    if (swa_snap_layers_.empty())
        return false;
    // Max live blocks per layer at any block-aligned position: the trailing
    // window plus slack, ceil-aligned, plus the partial boundary block.
    swa_snap_win_blocks_ = ((swa_window_ + swa_slack_ + bs - 1) / bs) + 1;
    // Slab layout per dense layer j: [K slots][V slots][K scale][V scale],
    // each region swa_snap_win_blocks_ entries of the layer's byte sizes.
    swa_snap_layer_off_.clear();
    size_t off = 0;
    for (int l : swa_snap_layers_) {
        swa_snap_layer_off_.push_back(off);
        const size_t kvb = cache_->block_bytes(l);
        const size_t scb = cache_->k_scale_ptr(l, 0) ? cache_->scale_block_bytes(l) : 0;
        off += static_cast<size_t>(swa_snap_win_blocks_) * 2 * (kvb + scb);
    }
    swa_snap_bytes_ = off;
    const int cap =
        static_cast<int>(swa_snap_layers_.size()) * swa_snap_win_blocks_ * 4;
    if (cudaMallocHost(reinterpret_cast<void**>(&h_swa_descs_),
                       static_cast<size_t>(cap) * sizeof(KVCache::CopyDesc)) != cudaSuccess ||
        device_alloc_all(dev_req(d_swa_descs_, static_cast<size_t>(cap) * sizeof(KVCache::CopyDesc))) !=
            cudaSuccess) {
        IMP_LOG_WARN("KVCacheManager: SWA snapshot desc alloc failed — snapshots disabled");
        if (h_swa_descs_) {
            IMP_CUDA_CHECK_LOG(cudaFreeHost(h_swa_descs_));
            h_swa_descs_ = nullptr;
        }
        swa_snap_bytes_ = 0;
        return false;
    }
    swa_desc_cap_ = cap;
    IMP_LOG_INFO("KVCacheManager: SWA snapshots enabled (%zu KiB/snapshot, %d layers x %d blocks)",
                 swa_snap_bytes_ >> 10, static_cast<int>(swa_snap_layers_.size()),
                 swa_snap_win_blocks_);
    return true;
}

int KVCacheManager::swa_first_live_block(int upto_tokens) const {
    const int bs = cache_->block_size();
    const long long dead = static_cast<long long>(upto_tokens) - swa_window_ - swa_slack_;
    return dead > 0 ? static_cast<int>(dead / bs) : 0;
}

bool KVCacheManager::swa_snapshot_copy_(int seq_id, int upto_tokens, void* slab, bool to_slab,
                                        cudaStream_t stream) {
    const int bs = cache_->block_size();
    if (upto_tokens <= 0 || upto_tokens % bs != 0)
        return false;
    const int end_b = upto_tokens / bs;
    const int first = swa_first_live_block(upto_tokens);
    const int count = end_b - first;
    if (count <= 0 || count > swa_snap_win_blocks_)
        return false;
    auto it = seq_swa_blocks_.find(seq_id);
    if (it == seq_swa_blocks_.end() || static_cast<int>(it->second.size()) < end_b)
        return false;
    const auto& swa = it->second;
    // Generation-end saves pack at the block-FLOOR of the live context, so the lowest slack
    // blocks may already be trimmed. Restore-time queries at positions >= upto never read
    // below floor((upto - window)/bs); keep one extra boundary block (#963) and zero-fill
    // tolerated holes below that, since a masked position contributes exactly 0 and zeros
    // can never produce NaN scores.
    const int needed_start = std::max(first, ((upto_tokens - swa_window_) / bs) - 1);
    bool zero_filled = false;
    if (to_slab) {
        for (int b = first; b < needed_start; ++b) {
            if (swa[b] < 0) {
                IMP_CUDA_CHECK_LOG(cudaMemsetAsync(slab, 0, swa_snap_bytes_, stream));
                zero_filled = true;
                break;
            }
        }
    }
    int n = 0;
    char* slab_c = static_cast<char*>(slab);
    for (size_t j = 0; j < swa_snap_layers_.size(); ++j) {
        const int l = swa_snap_layers_[j];
        const size_t kvb = cache_->block_bytes(l);
        const size_t scb = cache_->k_scale_ptr(l, 0) ? cache_->scale_block_bytes(l) : 0;
        char* base = slab_c + swa_snap_layer_off_[j];
        char* k_area = base;
        char* v_area = base + (static_cast<size_t>(swa_snap_win_blocks_) * kvb);
        char* ks_area = v_area + (static_cast<size_t>(swa_snap_win_blocks_) * kvb);
        char* vs_area = ks_area + (static_cast<size_t>(swa_snap_win_blocks_) * scb);
        for (int i = 0; i < count; ++i) {
            const int id = swa[first + i];
            if (id < 0) {
                if (to_slab && zero_filled && first + i < needed_start)
                    continue;  // tolerated trimmed slack block — stays zero
                return false;  // hole inside the read-relevant window
            }
            auto put = [&](void* cache_ptr, char* area, size_t bytes) {
                if (!bytes)
                    return;
                KVCache::CopyDesc& d = h_swa_descs_[n++];
                char* slab_ptr = area + (static_cast<size_t>(i) * bytes);
                d.src = to_slab ? cache_ptr : static_cast<void*>(slab_ptr);
                d.dst = to_slab ? static_cast<void*>(slab_ptr) : cache_ptr;
                d.bytes = bytes;
            };
            put(cache_->k_ptr(l, id), k_area, kvb);
            put(cache_->v_ptr(l, id), v_area, kvb);
            if (scb) {
                put(cache_->k_scale_ptr(l, id), ks_area, scb);
                put(cache_->v_scale_ptr(l, id), vs_area, scb);
            }
        }
    }
    if (n == 0 || n > swa_desc_cap_)
        return false;
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d_swa_descs_, h_swa_descs_,
                                       static_cast<size_t>(n) * sizeof(KVCache::CopyDesc),
                                       cudaMemcpyHostToDevice, stream));
    KVCache::batched_copy_device(d_swa_descs_, n, stream);
    return true;
}

bool KVCacheManager::swa_snapshot_pack(int seq_id, int upto_tokens, void* slab,
                                       cudaStream_t stream) {
    if (swa_snap_bytes_ == 0 || !slab)
        return false;
    return swa_snapshot_copy_(seq_id, upto_tokens, slab, /*to_slab=*/true, stream);
}

bool KVCacheManager::swa_snapshot_restore(int seq_id, int upto_tokens, const void* slab,
                                          cudaStream_t stream) {
    if (swa_snap_bytes_ == 0 || !slab)
        return false;
    const int bs = cache_->block_size();
    if (upto_tokens <= 0 || upto_tokens % bs != 0)
        return false;
    const int end_b = upto_tokens / bs;
    auto git = seq_blocks_.find(seq_id);
    if (git == seq_blocks_.end() || static_cast<int>(git->second.size()) < end_b)
        return false;
    auto& swa = seq_swa_blocks_[seq_id];
    if (swa.size() < git->second.size())
        swa.resize(git->second.size(), -1);
    const int first = swa_first_live_block(upto_tokens);
    std::vector<int> fresh;
    fresh.reserve(static_cast<size_t>(end_b - first));
    for (int b = first; b < end_b; ++b) {
        if (swa[b] >= 0)
            continue;  // already prepared (shouldn't happen on a fresh seq)
        int id = cache_->allocate_swa_block();
        if (id < 0) {
            for (int f : fresh)
                cache_->free_swa_block(f);
            for (int b2 = first; b2 < end_b; ++b2)
                if (std::find(fresh.begin(), fresh.end(), swa[b2]) != fresh.end())
                    swa[b2] = -1;
            IMP_LOG_WARN("KVCacheManager: SWA snapshot restore failed (group exhausted) — "
                         "seq %d falls back to full prefill",
                         seq_id);
            return false;
        }
        swa[b] = id;
        fresh.push_back(id);
    }
    int& cursor = swa_trim_cursor_[seq_id];
    cursor = std::max(cursor, first);
    if (!swa_snapshot_copy_(seq_id, upto_tokens, const_cast<void*>(slab), /*to_slab=*/false,
                            stream)) {
        for (int b = first; b < end_b; ++b) {
            if (swa[b] >= 0 && std::find(fresh.begin(), fresh.end(), swa[b]) != fresh.end()) {
                cache_->free_swa_block(swa[b]);
                swa[b] = -1;
            }
        }
        return false;
    }
    return true;
}

// ─── Speculative decoding rollback ───────────────────────────────────

int KVCacheManager::evict_middle_blocks(int seq_id, int n_sink_tokens, int n_window_tokens) {
    auto it = seq_blocks_.find(seq_id);
    if (it == seq_blocks_.end())
        return 0;
    if (n_sink_tokens <= 0 || n_window_tokens <= 0)
        return 0;

    auto& blocks = it->second;
    const int block_size = cache_->block_size();
    const int total_blocks = static_cast<int>(blocks.size());
    if (total_blocks == 0)
        return 0;

    const int sink_end_block = (n_sink_tokens + block_size - 1) / block_size;
    const int window_block_count = (n_window_tokens + block_size - 1) / block_size;
    // Retain ONE extra boundary block beyond the ceil-aligned window (#963): the paged
    // decode kernels compute window start as floor((ctx_len - window) / block_size), which
    // for non-block-aligned ctx_len lands one block BEFORE ceil-aligned tail retention, and
    // the kernels then read a -1 sentinel (out-of-bounds KV access: IMA on a full-VRAM card,
    // silent garbage attention otherwise). One extra 32-token block keeps host eviction and
    // device window math aligned regardless of ctx alignment or call ordering.
    const int window_start_block = std::max(0, total_blocks - window_block_count - 1);

    if (sink_end_block >= window_start_block) {
        // Sinks and window overlap (sequence too short) — nothing to free.
        return 0;
    }

    // Pin sink blocks so LRU/cached-block eviction never touches them while the sequence is
    // alive. Same owner bookkeeping as cache_control pins; pin_prefix replaces the owner's
    // pin set, so only re-pin when the sink range grew.
    auto pit = pinned_seq_blocks_.find(seq_id);
    int already = (pit != pinned_seq_blocks_.end()) ? static_cast<int>(pit->second.size()) : 0;
    if (sink_end_block > already)
        pin_blocks_as_(seq_id, seq_id, sink_end_block, /*sink=*/true);

    // Free middle blocks and replace with sentinel.
    int freed = 0;
    for (int i = sink_end_block; i < window_start_block; ++i) {
        int bid = blocks.id_at(static_cast<size_t>(i));
        if (bid < 0)
            continue;  // already evicted
        // Drop from prefix-hash table — chain is broken anyway.
        auto hit = block_id_to_hash_.find(bid);
        if (hit != block_id_to_hash_.end()) {
            block_hash_to_id_.erase(hit->second);
            block_id_to_hash_.erase(hit);
        }
        // Dropping the reference frees the block; the SLOT stays, as a hole,
        // so the table length (and the kernels' positional alignment) is
        // unchanged.
        blocks.make_hole(static_cast<size_t>(i));
        ++freed;
    }

    // Invalidate the prefix-hash chain for window blocks too — once a gap
    // exists, downstream blocks can no longer be reused as a prefix.
    auto hash_it = seq_block_hashes_.find(seq_id);
    if (hash_it != seq_block_hashes_.end()) {
        auto& hashes = hash_it->second;
        for (int i = sink_end_block; i < total_blocks && i < static_cast<int>(hashes.size()); ++i) {
            // Clear hash entry for window blocks too: their original hash
            // chained through the now-freed middle.
            int bid = blocks.id_at(static_cast<size_t>(i));
            if (bid >= 0) {
                auto hit = block_id_to_hash_.find(bid);
                if (hit != block_id_to_hash_.end()) {
                    block_hash_to_id_.erase(hit->second);
                    block_id_to_hash_.erase(hit);
                }
            }
            hashes[i] = 0;
        }
    }

    return freed;
}

void KVCacheManager::rollback(int seq_id, int new_seq_len) {
    auto it = seq_blocks_.find(seq_id);
    if (it == seq_blocks_.end())
        return;

    auto& blocks = it->second;
    if (blocks.empty() || new_seq_len < 0)
        return;

    // Keep exactly ceil(new_seq_len / cache_->block_size()) blocks.
    // A partially-filled last block is retained (its stale slots
    // will be overwritten on subsequent writes).
    int blocks_needed = (new_seq_len + cache_->block_size() - 1) / cache_->block_size();
    while (static_cast<int>(blocks.size()) > blocks_needed) {
        // -1 sentinels (StreamingLLM evicted middle slots) need no free.
        // Hash-registered blocks must leave the prefix-hash table when this
        // free drops them to ref 0 (stale entry = double-ownership bug).
        drop_stale_hash_if_last(blocks.back_id());
        blocks.pop_back();  // dropping the reference is the free
    }

    // Trim the block hash vector too.
    auto hash_it = seq_block_hashes_.find(seq_id);
    if (hash_it != seq_block_hashes_.end()) {
        auto& hashes = hash_it->second;
        while (static_cast<int>(hashes.size()) > blocks_needed) {
            hashes.pop_back();
        }
    }

    // SWA table: drop the tail in lockstep (trimmed holes stay holes — the
    // slack guarantees anything a post-rollback forward reads is still live).
    if (auto sit = seq_swa_blocks_.find(seq_id); sit != seq_swa_blocks_.end()) {
        auto& swa = sit->second;
        while (static_cast<int>(swa.size()) > blocks_needed) {
            if (swa.back() >= 0)
                cache_->free_swa_block(swa.back());
            swa.pop_back();
        }
        if (auto cit = swa_trim_cursor_.find(seq_id); cit != swa_trim_cursor_.end())
            cit->second = std::min(cit->second, blocks_needed);
    }
}

// ─── Stats ───────────────────────────────────────────────────────────

KVCacheStats KVCacheManager::stats() const {
    KVCacheStats s;
    s.active_sequences = static_cast<int>(seq_blocks_.size());
    for (const auto& [seq_id, blocks] : seq_blocks_) {
        s.total_blocks += static_cast<int>(blocks.size());
    }
    s.free_blocks = cache_->num_free_blocks();
    s.cached_blocks = static_cast<int>(cached_blocks_lru_.size());
    s.pinned_blocks = static_cast<int>(pinned_blocks_.size());
    return s;
}

int KVCacheManager::num_active_sequences() const { return static_cast<int>(seq_blocks_.size()); }

int KVCacheManager::total_allocated_blocks() const {
    int total = 0;
    for (const auto& [seq_id, blocks] : seq_blocks_) {
        total += static_cast<int>(blocks.size());
    }
    return total;
}

}  // namespace imp
