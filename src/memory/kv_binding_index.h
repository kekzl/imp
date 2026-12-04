#pragma once

#include "memory/kv_chain_link.h"
#include <cstddef>
#include <cstdint>
#include <unordered_map>

namespace imp {

// Content-address bindings of KV blocks (prefix cache): hash -> primary block and back, shadow
// versions (#2409), bind serials (#2174) and host-restore origins (#2203). Bookkeeping only, no
// BlockRef: KVCacheManager decides when a block is bound, unbound or reclaimed.
class KvBindingIndex {
public:
    // Primary block bound to hash, -1 = none.
    [[nodiscard]] int primary(size_t hash) const {
        auto it = hash_to_id_.find(hash);
        return it == hash_to_id_.end() ? -1 : it->second;
    }
    [[nodiscard]] bool contains(size_t hash) const { return hash_to_id_.contains(hash); }
    [[nodiscard]] bool is_primary(int block_id) const { return id_to_hash_.contains(block_id); }
    [[nodiscard]] bool is_shadow_of(int block_id, size_t hash) const {
        auto s = shadow_id_to_hash_.find(block_id);
        return s != shadow_id_to_hash_.end() && s->second == hash;
    }
    [[nodiscard]] bool has_binding(int block_id) const {
        return id_to_hash_.contains(block_id) || shadow_id_to_hash_.contains(block_id);
    }
    // The hash block_id is bound under, primary before shadow; false = unbound.
    [[nodiscard]] bool bound_hash(int block_id, size_t* hash) const;

    void bind(size_t hash, int block_id);
    // A second forward of a bound hash: only the snapshot chain naming it reaches it (fresh serial).
    void bind_shadow(size_t hash, int block_id);
    // Removes block_id's primary or shadow binding, its serial and origin (no-op when unbound).
    void unbind(int block_id);
    // Stale-entry drops: the primary entry of hash / of block_id and its reverse entry only.
    void erase_primary(size_t hash);
    void erase_primary_of(int block_id);
    // A block restored from the host tier keeps the binding its KV was computed under, so a
    // snapshot chain naming that binding (#2174) still pairs with it. Cleared by unbind.
    void set_origin(int block_id, const KvChainLink& origin);

    // The binding a block's KV belongs to: its origin when restored, else its own (hash, id, serial).
    [[nodiscard]] KvChainLink identity(size_t hash, int block_id) const;
    // The device block bound under link's binding, -1 when none (reclaimed or rebound).
    [[nodiscard]] int device_block_of(const KvChainLink& link) const;

private:
    // hash -> block_id. A block is in this map as long as its KV
    // data is valid (either actively referenced or cached for reuse).
    std::unordered_map<size_t, int> hash_to_id_;
    // Reverse map: block_id -> hash. Used to remove entries from
    // hash_to_id_ when a cached block is evicted.
    std::unordered_map<int, size_t> id_to_hash_;
    // Serial of each block's current hash binding (bind bumps it); KvChainLink compares it.
    std::unordered_map<int, uint64_t> bind_serial_;
    uint64_t next_bind_serial_ = 1;
    // Shadow versions (#2409): block_id -> hash for KV of a hash whose primary binding is another
    // forward's block. Only snapshot chains reach them; cached and reclaimed like primaries.
    std::unordered_map<int, size_t> shadow_id_to_hash_;
    std::unordered_map<int, KvChainLink> origin_;
    std::unordered_map<uint64_t, int> restored_by_serial_;  // origin serial -> restored block
};

}  // namespace imp
