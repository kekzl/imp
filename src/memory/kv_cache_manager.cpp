#include "memory/kv_cache_manager.h"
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
        bindings_.unbind(block_id);
}

void KVCacheManager::rollback_partial_allocation(int seq_id, SeqBlocks& blocks, std::vector<size_t>& hashes,
                                                 size_t original_size, std::span<const int> from_cache) {
    flush_spill_restores_();  // no block goes back to the pool with an H2D copy in flight
    for (size_t j = original_size; j < blocks.size(); ++j) {
        const int id = blocks.id_at(j);
        // A block taken from the cache goes back bound: freeing it broke the chains naming it.
        if (id >= 0 && std::ranges::find(from_cache, id) != from_cache.end() && cache_->ref_count(id) == 1 &&
            bindings_.has_binding(id) && !cached_blocks_map_.contains(id)) {
            cached_blocks_lru_.push_back(id);
            cached_blocks_map_.emplace(id, CachedEntry{std::prev(cached_blocks_lru_.end()), blocks.take(j)});
            if (!pins_.contains(id))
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

// ─── Construction ────────────────────────────────────────────────────

// A pinned block is not reclaimable while the cache lists it (MEMORY.md A5.1).
KVCacheManager::KVCacheManager(std::unique_ptr<KVCache> cache)
    : cache_(std::move(cache)),
      pins_([this](int block_id, bool pinned) {
          if (cached_blocks_map_.contains(block_id))
              reclaimable_cached_count_ += pinned ? -1 : 1;
      }),
      swa_(cache_.get(), &seq_blocks_) {}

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
        if (prefix_caching_enabled_ && !pins_.contains(block_id)) {
            if (cached_blocks_map_.contains(block_id))
                n_inmap++;  // already listed by the cache: a stale entry, this block was reused
            else if (cache_->ref_count(block_id) != 1)
                n_shared++;
            else if (!bindings_.has_binding(block_id))
                n_unhashed++;
            else
                n_cached++;
        }
        // Pinned blocks survive free_sequence: keep ref_count=1, add to
        // cached LRU for reuse. They remain in pinned_blocks_ and cannot
        // be evicted until unpin_prefix() is called.
        if (pins_.contains(block_id)) {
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
            if (bindings_.has_binding(block_id)) {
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
    swa_.release(seq_id);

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
        if (pins_.has_owner(candidate))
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
        const bool dev = bindings_.contains(h);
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
        const int cb = link->hash == block_hash ? bindings_.device_block_of(*link) : -1;
        const bool alive = cb >= 0 && (cached_blocks_map_.contains(cb) || cache_->ref_count(cb) > 0);
        return alive ? cb : -1;
    }
    const int hit = bindings_.primary(block_hash);
    if (hit < 0)
        return -1;
    if (cache_->ref_count(hit) == 0 && !cached_blocks_map_.contains(hit)) {
        // Stale entry: the mapped block is free-listed (ref 0, not cached). Reusing it would
        // double-own the block. Drop the entry loudly and treat as a miss.
        IMP_LOG_WARN("prefix cache: stale hash entry for free block %d — dropping", hit);
        bindings_.erase_primary(block_hash);
        return -1;
    }
    return hit;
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
    if (!pins_.contains(block_id))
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
            if (!bindings_.contains(existing_hash)) {
                bindings_.bind(existing_hash, block_id);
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

        if (!bindings_.contains(block_hash)) {
            bindings_.bind(block_hash, block_id);
        } else if (bindings_.primary(block_hash) != block_id) {
            IMP_LOG_DEBUG(
                "prefix cache: seq %d block %d hash %zx already maps to block %d (this one stays unhashed)",
                seq_id, b, block_hash, bindings_.primary(block_hash));
        }

        parent_hash = block_hash;
    }
}

// A fresh block carries no binding: its KV is about to be rewritten.
BlockRef KVCacheManager::allocate_block_ref_with_eviction() {
    BlockRef ref = acquire_block_with_eviction_();
    if (ref)
        bindings_.unbind(ref.id());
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
        const int hit = bindings_.primary(hash);
        if (hit < 0) {
            // A shadow of this hash whose primary was reclaimed is promoted: bind keeps its
            // serial and origin, so the chains naming it stay intact.
            if (!bindings_.is_shadow_of(own, hash))
                bindings_.unbind(own);
            bindings_.bind(hash, own);
        } else if (hit != own && !bindings_.is_shadow_of(own, hash)) {
            // Another forward's block keeps the binding (and its snapshots); this KV becomes a shadow.
            bindings_.unbind(own);
            bindings_.bind_shadow(hash, own);
            IMP_LOG_DEBUG(
                "prefix cache: snapshot chain of seq %d keeps block %d hash %zx as shadow %d (primary %d)",
                seq_id, b, hash, own, hit);
        }
        // A restored block names the binding its KV came from.
        chain.push_back(bindings_.identity(hash, own));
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
    if (block_id < 0 || bindings_.is_primary(block_id))
        return;
    if (bindings_.contains(key))
        return;  // same transcript already cached
    bindings_.bind(key, block_id);
}

int KVCacheManager::hold_cached_block(size_t key, int seq_id) {
    release_held_block(seq_id);
    const int block_id = bindings_.primary(key);
    if (block_id < 0)
        return -1;
    if (cache_->ref_count(block_id) == 0) {
        // Stale entry on a free-listed block (allocate_blocks_with_prefix drops these too).
        bindings_.erase_primary(key);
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
        if (!pins_.contains(cached_blocks_lru_.front()))
            break;
        // Move pinned block to the back so we don't re-scan it
        cached_blocks_lru_.splice(cached_blocks_lru_.end(), cached_blocks_lru_, cached_blocks_lru_.begin());
    }
    if (cached_blocks_lru_.empty() || pins_.contains(cached_blocks_lru_.front()))
        return -1;

    int block_id = cached_blocks_lru_.front();
    cached_blocks_lru_.pop_front();
    reclaimable_cached_count_--;
    cached_block_evictions_.fetch_add(1, std::memory_order_relaxed);

    // Remove from hash tables (spilling the KV to the host tier first when it is on).
    // A shadow goes too: it is the KV a recurrent snapshot chain names (#2409).
    if (size_t hash = 0; host_spill_ && bindings_.bound_hash(block_id, &hash))
        spill_block_(block_id, hash);
    bindings_.unbind(block_id);  // primary or shadow binding and its serial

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
            bindings_.unbind(ref.id());
            cached_blocks_lru_.erase(stale->second.lru_it);
            if (!pins_.contains(ref.id()))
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

// ─── Prefix block pinning (KvPinSet holds the overlay) ───────────

void KVCacheManager::set_pin_budget_pct(int pct) {
    pin_budget_pct_ = std::clamp(pct, 0, 100);
    refresh_pin_budget_();
}

void KVCacheManager::refresh_pin_budget_() {
    if (pin_budget_pct_ < 0)
        return;
    const int64_t share = static_cast<int64_t>(cache_->total_blocks()) * pin_budget_pct_ / 100;
    pins_.set_pin_budget_blocks(pin_budget_pct_ > 0 ? std::max(1, static_cast<int>(share)) : 0);
}

void KVCacheManager::pin_prefix(int seq_id, int num_blocks) {
    refresh_pin_budget_();
    pins_.pin(seq_id, block_table(seq_id), num_blocks);
}

void KVCacheManager::pin_session(const std::string& session_id, int seq_id, int num_blocks, int64_t now_ms) {
    refresh_pin_budget_();
    pins_.pin_session(session_id, block_table(seq_id), num_blocks, now_ms);
}

int KVCacheManager::release_idle_pins() {
    const int before = reclaimable_cached_count_;
    std::vector<int> idle;
    for (const int owner : pins_.owners())
        if (!seq_blocks_.contains(owner))
            idle.push_back(owner);
    for (const int owner : idle)
        pins_.release_owner(owner);
    if (!idle.empty())
        IMP_LOG_INFO("KV admission: %zu idle pin owner(s) released, %d blocks reclaimable again", idle.size(),
                     reclaimable_cached_count_ - before);
    return reclaimable_cached_count_ - before;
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
    int already = pins_.owned_blocks(seq_id);
    if (sink_end_block > already)
        pins_.pin(seq_id, blocks.ids(), sink_end_block, /*sink=*/true);

    // Free middle blocks and replace with sentinel.
    int freed = 0;
    for (int i = sink_end_block; i < window_start_block; ++i) {
        int bid = blocks.id_at(static_cast<size_t>(i));
        if (bid < 0)
            continue;  // already evicted
        // Drop from prefix-hash table — chain is broken anyway.
        bindings_.erase_primary_of(bid);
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
            if (bid >= 0)
                bindings_.erase_primary_of(bid);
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
    swa_.truncate(seq_id, blocks_needed);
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
    s.pinned_blocks = pins_.num_pinned_blocks();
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
