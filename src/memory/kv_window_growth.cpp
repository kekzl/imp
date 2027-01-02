// Window blocks of an SWA-sized pool on demand: the plan charges the first slots, the others commit from VRAM
// the global blocks have not grown into and go back when those need it (docs/internals/MEMORY.md).
#include "memory/kv_pool_growth.h"
#include "memory/backend.h"
#include "memory/kv_cache_manager.h"
#include "memory/kv_swa_tables.h"
#include "memory/mem_account.h"
#include "core/cuda_raii.h"
#include "core/logging.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>

namespace imp {

size_t KVPoolGrowth::window_block_bytes_() const {
    size_t bytes = 0;
    for (const KvGrowthView::Layer& ly : view_.layers)
        if (ly.swa)
            bytes += 2 * ly.block_bytes;  // K and V; the scale planes commit whole at init
    return bytes;
}

int KVPoolGrowth::grow_windows_to(int wanted) {
    if (!view_.windows || !view_.growable || view_.accounting_only || !view_.kv || !*view_.kv)
        return window_blocks_;
    std::lock_guard<std::mutex> commit_lock(commit_mu_);
    const int have = window_blocks_;
    const int target = std::min(wanted, view_.window_ceiling);
    if (target <= have)
        return have;
    // A commit on a full card spills instead of failing (#1103): it must fit above the headroom now.
    size_t spare = 0, free_now = 0, headroom = 0;
    const size_t need = static_cast<size_t>(target - have) * window_block_bytes_();
    if (!spare_vram_now_(spare, free_now, headroom) ||
        spare < need + keep_beside_bytes_.load(std::memory_order_relaxed))
        return have;
    const auto t0 = std::chrono::steady_clock::now();
    Region& region = *view_.kv;
    Backend* be = vmm_backend();
    const size_t before = region.committed();
    bool ok = true;
    for (const KvGrowthView::Layer& ly : view_.layers) {
        if (!ly.swa || !ok)
            continue;
        const size_t want = static_cast<size_t>(target) * ly.block_bytes;
        ok = be->commit_range(region, ly.k_off, want) == MemError::Ok &&
             be->commit_range(region, ly.v_off, want) == MemError::Ok;
    }
    MemAccount::instance().note("kv_cache", static_cast<std::ptrdiff_t>(region.committed() - before));
    if (!ok)
        return have;  // what was mapped stays and is found by the next try
    char* base = static_cast<char*>(region.base());
    for (const KvGrowthView::Layer& ly : view_.layers) {
        if (!ly.swa)
            continue;
        const size_t off = static_cast<size_t>(have) * ly.block_bytes;
        const size_t bytes = static_cast<size_t>(target - have) * ly.block_bytes;
        zero_(base + ly.k_off + off, bytes);
        zero_(base + ly.v_off + off, bytes);
    }
    zero_fence_();  // before the ids exist (#1652)
    if (view_.windows->grow_slots(target) != MemError::Ok)
        return have;
    window_blocks_ = target;
    IMP_LOG_INFO("KV cache: window blocks %d -> %d of %d (%.0f MiB) in %.1f ms", have, target,
                 view_.window_ceiling, static_cast<double>(need) / (1024.0 * 1024.0),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    return target;
}

// The driver frees whole allocations only, so the tail doubles until what it frees is enough.
int KVPoolGrowth::keep_for_windows(int windows, int max_tail) const {
    size_t spare = 0, free_now = 0, headroom = 0;
    const size_t per_block = bytes_per_block() - window_block_bytes_();
    if (per_block == 0 || windows <= window_blocks_ || !spare_vram_now_(spare, free_now, headroom))
        return -1;
    const size_t need = (static_cast<size_t>(windows - window_blocks_) * window_block_bytes_()) +
                        keep_beside_bytes_.load(std::memory_order_relaxed);
    const int have = usable_blocks();
    for (int tail = std::min(64, max_tail); tail > 0; tail = std::min(2 * tail, max_tail)) {
        size_t freed = 0;
        for (const KvGrowthView::Layer& ly : view_.layers) {
            if (ly.swa || ly.block_bytes == 0)
                continue;
            const size_t skip = static_cast<size_t>(have - tail) * ly.block_bytes;
            const size_t bytes = static_cast<size_t>(view_.ceiling - have + tail) * ly.block_bytes;
            freed += vmm_backend()->decommittable(*view_.kv, ly.k_off + skip, bytes) +
                     vmm_backend()->decommittable(*view_.kv, ly.v_off + skip, bytes);
        }
        if (spare + freed >= need)
            return have - tail;
        if (tail == max_tail)
            break;
    }
    return -1;
}

int KVPoolGrowth::release_windows(int keep) {
    if (!view_.windows || window_blocks_ <= view_.window_start)
        return 0;
    std::lock_guard<std::mutex> commit_lock(commit_mu_);
    const int have = window_blocks_;
    keep = std::max({keep, view_.window_start, view_.windows->highest_live_block() + 1});
    if (keep >= have)
        return 0;
    // A finished request's last step or snapshot copy may still read the windows on a stream.
    IMP_CUDA_CHECK_LOG(cudaDeviceSynchronize());
    if (view_.windows->shrink_slots(keep) != MemError::Ok)
        return 0;
    window_blocks_ = keep;
    Region& region = *view_.kv;
    Backend* be = vmm_backend();
    const size_t before = region.committed();
    for (const KvGrowthView::Layer& ly : view_.layers) {
        if (!ly.swa)
            continue;
        // To the end of the layer's region: the last mapping was rounded out past the released tail.
        const size_t skip = static_cast<size_t>(keep) * ly.block_bytes;
        const size_t bytes = static_cast<size_t>(view_.window_ceiling - keep) * ly.block_bytes;
        (void)be->decommit_range(region, ly.k_off + skip, bytes);
        (void)be->decommit_range(region, ly.v_off + skip, bytes);
    }
    const size_t freed = before > region.committed() ? before - region.committed() : 0;
    MemAccount::instance().note("kv_cache", -static_cast<std::ptrdiff_t>(freed));
    IMP_LOG_INFO("KV cache: window blocks %d -> %d of %d, %.0f MiB back for context", have, keep,
                 view_.window_ceiling, static_cast<double>(freed) / (1024.0 * 1024.0));
    return have - keep;
}

bool KvSwaTables::admit(int running, bool allow_growth) {
    if (window_ <= 0 || blocks_per_seq_ <= 0)
        return true;
    KVPoolGrowth& growth = cache_->growth();
    const int want = blocks_for(running + 1);
    if (growth.window_blocks() < want) {
        if (!allow_growth)
            return false;
        constexpr int kStep = 4;  // sequences per driver mapping round
        const int step = blocks_for(((running + kStep) / kStep) * kStep);
        if (growth.grow_windows_to(step) < want && growth.grow_windows_to(want) < want)
            return false;
    }
    reserved_blocks_ = want;
    return true;
}

int KvSwaTables::reclaim() {
    return window_ > 0 && blocks_per_seq_ > 0 ? cache_->growth().release_windows(reserved_blocks_) : 0;
}

// A refusal is asked again after kRetry, or at once when a sequence left: every try reads free VRAM.
bool KVCacheManager::admit_window_slot(int running, bool allow_growth) {
    using Clock = std::chrono::steady_clock;
    constexpr auto kRetry = std::chrono::milliseconds(100);
    const bool wait = running >= window_refused_running_ && Clock::now() < window_retry_at_;
    if (swa_.admit(running, allow_growth && !wait))
        return true;
    if (!allow_growth || wait)
        return false;
    // Free or merely cached context at the end of the pool makes room, nothing a sequence holds, and only
    // when it is enough.
    KVPoolGrowth& growth = cache_->growth();
    const int keep = growth.keep_for_windows(swa_.blocks_for(running + 1), evictable_tail_());
    if (keep > 0) {
        for (int id = keep; id < cache_->total_blocks(); ++id)
            if (cached_blocks_map_.contains(id))
                evict_cached_(id);
        IMP_CUDA_CHECK_LOG(cudaDeviceSynchronize());  // a spill or a finished step may still read them
        if (growth.release_tail_to(keep) > 0 && swa_.admit(running, true))
            return true;
    }
    window_refused_running_ = running;
    window_retry_at_ = Clock::now() + kRetry;
    return false;
}

int KVCacheManager::evictable_tail_() const {
    int n = 0;
    for (int id = cache_->total_blocks() - 1; id > 0; --id, ++n) {
        const int refs = cache_->ref_count(id);
        if (refs != 0 && (refs != 1 || !cached_blocks_map_.contains(id) || pins_.contains(id)))
            break;
    }
    return n;
}

}  // namespace imp
