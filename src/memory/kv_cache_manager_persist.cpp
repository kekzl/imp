// Persistent prefix cache bookkeeping of KVCacheManager (roadmap row 126). The byte copies and the
// file are runtime/prefix_persist/'s; this TU only enumerates and re-binds cached blocks.

#include "memory/kv_cache_manager.h"

namespace imp {

std::vector<KVCacheManager::PersistedBinding> KVCacheManager::persist_bindings() const {
    std::vector<PersistedBinding> out;
    out.reserve(cached_blocks_lru_.size());
    for (int id : cached_blocks_lru_) {
        size_t hash = 0;
        if (!bindings_.bound_hash(id, &hash))
            continue;  // unbound: nothing can reach it
        out.push_back({id, bindings_.identity(hash, id)});
    }
    return out;
}

KvChainLink KVCacheManager::adopt_persisted_block(size_t hash, BlockRef ref) {
    if (!prefix_caching_enabled_ || !ref)
        return {};
    const int id = ref.id();
    bindings_.unbind(id);  // a fresh block carries no binding; this keeps it so
    if (bindings_.contains(hash)) {
        // A second forward of one hash (#2409): only the snapshot chain naming it reaches it.
        bindings_.bind_shadow(hash, id);
    } else {
        bindings_.bind(hash, id);
    }
    cached_blocks_lru_.push_back(id);
    reclaimable_cached_count_++;
    cached_blocks_map_.emplace(id, CachedEntry{std::prev(cached_blocks_lru_.end()), std::move(ref)});
    return bindings_.identity(hash, id);
}

}  // namespace imp
