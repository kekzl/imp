// Host spill tier of KVCacheManager (#2203), split out of kv_cache_manager.cpp (file-size gate).

#include "memory/kv_cache_manager.h"

#include "core/logging.h"
#include "memory/weight_snapshot.h"

#include <cuda_runtime.h>

namespace imp {

bool KVCacheManager::enable_host_spill(size_t budget_bytes, bool auto_sized) {
    if (budget_bytes == 0)
        return false;
    const char* why = !prefix_caching_enabled_                       ? "prefix caching is off"
                      : !cache_ || !kv_host_spill_supported(*cache_) ? "SWA layers"
                                                                     : nullptr;
    std::unique_ptr<KVHostSpill> spill;
    if (!why) {
        // Every chunk is pinned only while the host keeps its headroom.
        spill = std::make_unique<KVHostSpill>(budget_bytes, kv_host_block_bytes(*cache_), [](size_t bytes) {
            void* p = nullptr;
            return host_ram_spares(bytes) && cudaHostAlloc(&p, bytes, cudaHostAllocDefault) == cudaSuccess
                       ? p
                       : nullptr;
        });
        if (!spill->enabled() || !spill_stream_.create() || !compute_idle_.create())
            why = "pinned alloc, stream or event create failed";
    }
    if (why) {
        // An auto-sized tier that cannot run is not a misconfiguration.
        if (auto_sized)
            IMP_LOG_INFO("kv_cache.host_spill_mb: auto -> off (%s)", why);
        else
            IMP_LOG_WARN("kv_cache.host_spill_mb=%zu: host spill tier off (%s)", budget_bytes >> 20, why);
        return false;
    }
    IMP_LOG_INFO(
        "KV host spill: up to %d blocks x %.1f KiB (%.1f MiB%s), pinned in %.0f MiB steps on first use",
        spill->slots(), spill->slot_bytes() / 1024.0,
        (spill->slots() * spill->slot_bytes()) / (1024.0 * 1024.0), auto_sized ? ", auto" : "",
        (spill->pinned_slots() * spill->slot_bytes()) / (1024.0 * 1024.0));
    host_spill_ = std::move(spill);
    return true;
}

// The block's KV was written by a forward that finished before its sequence was freed (tokens are
// read back to the host first), so the copy needs no wait on the compute stream.
void KVCacheManager::spill_block_(int block_id, size_t hash) {
    const KvChainLink origin = bindings_.identity(hash, block_id);
    const size_t key = KVHostSpill::slot_key(origin);
    void* dst = host_spill_->reserve(key);
    if (!dst)
        return;
    const bool enqueued = kv_block_to_host(*cache_, block_id, dst, spill_stream_);
    if (cudaStreamSynchronize(spill_stream_) == cudaSuccess && enqueued)
        host_spill_->commit(key, origin);
    else
        host_spill_->abandon(key);
}

bool KVCacheManager::order_restores_after_compute_() {
    if (spill_restores_pending_ || !compute_stream_)
        return true;  // ordered by the first restore of this admission
    return cudaEventRecord(compute_idle_.get(), compute_stream_) == cudaSuccess &&
           cudaStreamWaitEvent(spill_stream_, compute_idle_.get(), 0) == cudaSuccess;
}

bool KVCacheManager::restore_spilled_(size_t hash, const KvChainLink* link, int block_id) {
    size_t key = 0;
    if (link != nullptr)
        key = KVHostSpill::slot_key(*link);  // the snapshot's own forward, not the newest
    else if (!host_spill_->latest_key(hash, &key))
        return false;
    const void* src = host_spill_->find(key);
    if (!src)
        return false;
    if (!order_restores_after_compute_()) {
        IMP_LOG_ERROR("KV host spill: cannot order the restore behind the compute stream, block %d",
                      block_id);
        return false;
    }
    // Pending even on failure: flush_spill_restores_ must retire the copies that did enqueue.
    spill_restores_pending_ = true;
    if (!kv_block_from_host(*cache_, src, block_id, spill_stream_)) {
        IMP_LOG_ERROR("KV host spill: restore enqueue failed for block %d", block_id);
        return false;
    }
    host_spill_->count_restore();
    // Beside another forward's primary the restored KV is a shadow (#2409); either way it keeps
    // the binding it came from, so the chains naming that binding find it.
    if (bindings_.contains(hash))
        bindings_.bind_shadow(hash, block_id);
    else
        bindings_.bind(hash, block_id);
    if (const KvChainLink o = host_spill_->origin_of_key(key); o.block_id >= 0)
        bindings_.set_origin(block_id, o);
    return true;
}

bool KVCacheManager::host_holds_(const KvChainLink& l) const { return host_spill_ && host_spill_->holds(l); }

// A link holds while its KV is bound on the device or sits in the host tier.
bool KVCacheManager::chain_intact(std::span<const KvChainLink> chain) const {
    if (chain.empty())
        return false;
    for (const auto& l : chain)
        if (bindings_.device_block_of(l) < 0 && !host_holds_(l))
            return false;
    return true;
}

void KVCacheManager::flush_spill_restores_() {
    if (!spill_restores_pending_)
        return;
    spill_restores_pending_ = false;
    if (cudaStreamSynchronize(spill_stream_) != cudaSuccess)
        IMP_LOG_ERROR("KV host spill: restore copy failed: %s", cudaGetErrorString(cudaGetLastError()));
}

}  // namespace imp
