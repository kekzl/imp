// KV pool growth: the VMM commit of every plane, try_grow_to and the grow-ahead worker. KVCache
// owns the layout and the regions; this class sees them through KvGrowthView.
#include "memory/kv_pool_growth.h"
#include "memory/backend.h"
#include "memory/mem_account.h"
#include "memory/vram_query.h"
#include "core/cuda_raii.h"
#include "core/log_once.h"
#include "core/logging.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <utility>

namespace imp {

namespace {
int64_t steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
}  // namespace

KVPoolGrowth::~KVPoolGrowth() { stop_grow_ahead(); }

bool KVPoolGrowth::can_grow(int max_blocks, int ceiling_blocks) {
    return ceiling_blocks > max_blocks && vmm_backend() != nullptr;
}

// Commit the memory that blocks [0, blocks) occupy, in every layer's region. Returns the
// number of blocks actually backed, which the caller must believe: a growth that got
// halfway is half a pool, not a failure. One call per layer region, because the pool is
// laid out per layer and growth affects every layer at once.
int KVPoolGrowth::commit_blocks(int blocks) {
    if (!view_.kv || !*view_.kv || blocks <= 0)
        return 0;
    Region& region = *view_.kv;
    Backend* be = vmm_backend();
    char* base = static_cast<char*>(region.base());
    const size_t before = region.committed();
    const int first_new = committed_blocks_;  // what to zero, and only that
    for (size_t l = 0; l < view_.layers.size(); l++) {
        const KvGrowthView::Layer& ly = view_.layers[l];
        const size_t bb = ly.block_bytes;
        if (bb == 0)
            continue;  // a non-attention layer in a hybrid holds no KV
        // A sliding-window layer's region is smaller than `blocks` implies, so this commits past
        // it into the next layer's range: deliberate, since that range belongs to the same
        // reservation and is wanted anyway; the tail is clamped to the reservation.
        const size_t want = static_cast<size_t>(blocks) * bb;
        if (be->commit_range(region, ly.k_off, want) != MemError::Ok ||
            be->commit_range(region, ly.v_off, want) != MemError::Ok) {
            // Stop at the first layer that cannot be backed. Blocks are only
            // usable when EVERY layer has memory for them, so the honest
            // capacity is the one that was fully committed before this.
            const size_t added = region.committed() - before;
            MemAccount::instance().note("kv_cache", static_cast<std::ptrdiff_t>(added));
            // Once per model load: a refused commit is why a growable pool stays at its
            // start size and the prefix cache gets reclaimed under load.
            static LogOnce warned;
            if (warned.first()) {
                IMP_LOG_WARN(
                    "KV cache: growth to %d blocks refused, the driver would not back layer %d "
                    "(%.0f MiB committed); the pool stays at %d blocks and cached prefixes are "
                    "reclaimed under load",
                    blocks, static_cast<int>(l), region.committed() / (1024.0 * 1024.0), committed_blocks_);
            }
            return committed_blocks_;
        }
    }
    const size_t added = region.committed() - before;
    if (added > 0)
        MemAccount::instance().note("kv_cache", static_cast<std::ptrdiff_t>(added));
    const auto zero_t0 = std::chrono::steady_clock::now();
    // Fresh blocks start clean, as the fixed pool's one big memset guarantees; driver-
    // committed pages carry no such promise, so a block handed out with stale bytes in its
    // unused tail shows up as rare, unreproducible output rather than an error. Only the new
    // range is zeroed; the invariant is "a block is clean the first time it is handed out",
    // tracked by committed_blocks_. Reuse of an already-committed block does NOT re-zero
    // (matches the fixed pool: attention reads only the slots the sequence wrote).
    for (size_t l = 0; l < view_.layers.size() && blocks > first_new; l++) {
        const KvGrowthView::Layer& ly = view_.layers[l];
        const size_t bb = ly.block_bytes;
        if (bb == 0)
            continue;
        // Clamp to THIS layer's region: the commit loop above deliberately over-commits past a
        // sliding-window layer (same reservation, wanted anyway), but this loop had the same
        // arithmetic with no clamp, so on a pool with windowed layers it wrote past the end of
        // the reservation (illegal memory access, sticky, took the whole test binary down). For
        // a windowed layer that is NOT last, the same overrun also zeroes the next layer's live KV.
        const size_t hi = std::min(static_cast<size_t>(blocks), ly.capacity);
        if (hi <= static_cast<size_t>(first_new))
            continue;  // this layer's region is already fully zeroed
        const size_t bytes = (hi - static_cast<size_t>(first_new)) * bb;
        zero_(base + ly.k_off + (static_cast<size_t>(first_new) * bb), bytes);
        zero_(base + ly.v_off + (static_cast<size_t>(first_new) * bb), bytes);
    }
    // The memsets above run on the LEGACY DEFAULT STREAM (the worker's own stream under
    // grow-ahead); the engine decodes on a cudaStreamNonBlocking stream with no ordering
    // relationship to either. Publishing capacity without waiting let a memset retire AFTER the
    // first KV write into the same blocks, erasing live KV (#1652). Synchronize that stream (not
    // the device): the only work waited on is these memsets.
    if (blocks > first_new)
        zero_fence_();
    last_zero_ms_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - zero_t0).count();
    // A block is usable only with its scales and metadata backed too (#2483, #2360).
    if (!commit_scales(first_new, blocks) || !commit_minmax(first_new, blocks))
        return committed_blocks_;
    committed_blocks_ = blocks;
    return blocks;
}

// Back scale blocks [0, to) in every layer's K and V plane and zero [from, to). A windowed
// layer's id space opens whole (open_swa_group_), so its plane commits whole on the first call.
// Zeroing runs on the legacy stream, synchronized before the blocks are published (#1652).
bool KVPoolGrowth::commit_scales(int from, int to) {
    if (!view_.scales || !*view_.scales || to <= 0)
        return true;
    Region& region = *view_.scales;
    Backend* be = vmm_backend();
    char* base = static_cast<char*>(region.base());
    const size_t before = region.committed();
    bool ok = be != nullptr;
    bool zeroed = false;
    for (size_t l = 0; ok && l < view_.layers.size(); l++) {
        const KvGrowthView::Layer& ly = view_.layers[l];
        const size_t sbb = ly.scale_block_bytes;
        if (sbb == 0)
            continue;  // a non-attention layer in a hybrid holds no KV
        const size_t cap = ly.capacity;
        const bool swa = ly.swa;
        const size_t hi = swa ? cap : std::min(static_cast<size_t>(to), cap);
        const size_t lo = swa ? (from > 0 ? cap : 0) : std::min(static_cast<size_t>(std::max(from, 0)), hi);
        for (const size_t off : {ly.k_scale_off, ly.v_scale_off}) {
            ok = ok && be->commit_range(region, off, hi * sbb) == MemError::Ok;
            if (ok && hi > lo) {
                zero_(base + off + (lo * sbb), (hi - lo) * sbb);
                zeroed = true;
            }
        }
    }
    const size_t added = region.committed() - before;
    if (added > 0)
        MemAccount::instance().note("kv_cache_scales", static_cast<std::ptrdiff_t>(added));
    if (zeroed)
        zero_fence_();
    return ok;
}

// Back metadata blocks [0, to) in every layer and zero [from, to). Layer stride is the
// ceiling, as in key_minmax_ptr; commit_range rounds out into the next layer's range, which
// belongs to the same reservation. Zeroing runs on the legacy stream: the caller synchronizes
// before publishing the blocks (commit_blocks, #1652).
bool KVPoolGrowth::commit_minmax(int from, int to) {
    if (!view_.minmax || !*view_.minmax || to <= 0)
        return true;
    Region& region = *view_.minmax;
    const size_t mbb = view_.minmax_block_bytes;
    const int n_layers = static_cast<int>(view_.layers.size());
    Backend* be = vmm_backend();
    const size_t before = region.committed();
    const size_t stride = static_cast<size_t>(view_.ceiling) * mbb;
    bool ok = be != nullptr;
    for (int l = 0; ok && l < n_layers; l++)
        ok = be->commit_range(region, l * stride, static_cast<size_t>(to) * mbb) == MemError::Ok;
    const size_t added = region.committed() - before;
    if (added > 0)
        MemAccount::instance().note("kv_cache_minmax", static_cast<std::ptrdiff_t>(added));
    if (!ok)
        return false;
    for (int l = 0; l < n_layers && to > from; l++) {
        char* dst = static_cast<char*>(region.base()) + (l * stride) + (from * mbb);
        zero_(dst, static_cast<size_t>(to - from) * mbb);
    }
    if (to > from)
        zero_fence_();
    return true;
}

// Fenced by zero_fence_() before commit_blocks publishes the blocks.
void KVPoolGrowth::zero_(void* dst, size_t bytes) {
    IMP_CUDA_CHECK_LOG(cudaMemsetAsync(dst, 0, bytes, zero_stream_));
}

void KVPoolGrowth::zero_fence_() { IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(zero_stream_)); }

size_t KVPoolGrowth::committed_bytes() const { return view_.kv && *view_.kv ? view_.kv->committed() : 0; }

size_t KVPoolGrowth::bytes_per_block() const {
    const bool scales = view_.scales && *view_.scales;
    size_t total = 0;
    for (const KvGrowthView::Layer& ly : view_.layers) {
        total += 2 * ly.block_bytes;  // K and V
        if (scales && !ly.swa)
            total += 2 * ly.scale_block_bytes;  // a windowed layer's plane commits whole at init
    }
    if (view_.minmax && *view_.minmax)
        total += view_.layers.size() * view_.minmax_block_bytes;  // grows with the block
    return total;
}

int KVPoolGrowth::grow_step_cap_blocks_() const {
    size_t per_block = 0;
    for (const KvGrowthView::Layer& ly : view_.layers)
        per_block += 2 * ly.block_bytes;
    return per_block > 0 ? std::max(1, static_cast<int>(kGrowAheadStepBytes / per_block)) : 1 << 30;
}

bool KVPoolGrowth::grow_refused_recently_() const {
    const int64_t at = grow_refused_at_ns_.load(std::memory_order_relaxed);
    return grow_retry_ms_ > 0 && at != 0 && steady_ns() - at < static_cast<int64_t>(grow_retry_ms_) * 1000000;
}

int KVPoolGrowth::cap_by_free_vram_(int target, int base) {
    // The ceiling was sized from post-weight VRAM at init, before the library reserve and
    // forward scratch were claimed. A VMM commit does not fail when the card is full, it
    // spills into host memory at a fraction of the bandwidth (#1103), so growth is capped at
    // what is free above the headroom NOW; the planned commit stays the floor and nothing is
    // sized from it.
    const bool wants_more = target > base;
    size_t free_now = 0, headroom = 0, spare = 0;
    const size_t per_block = bytes_per_block();
    if (per_block > 0)
        free_vram_queries_.fetch_add(1, std::memory_order_relaxed);
    if (per_block > 0 && spare_vram_now_(spare, free_now, headroom)) {
        const size_t keep = keep_beside_bytes_.load(std::memory_order_relaxed);
        const size_t affordable = growth_affordable_blocks(static_cast<size_t>(base), spare, keep, per_block);
        if (affordable < static_cast<size_t>(target)) {
            const int capped = static_cast<int>(affordable);
            if (last_capped_logged_.exchange(capped, std::memory_order_relaxed) != capped) {
                IMP_LOG_INFO(
                    "KV cache: growth capped %d -> %d blocks by free VRAM (%.0f MiB free, %.0f MiB "
                    "allocator headroom + %.0f MiB prefill gather kept)",
                    target, capped, free_now / (1024.0 * 1024.0), headroom / (1024.0 * 1024.0),
                    keep / (1024.0 * 1024.0));
            }
            target = capped;
        }
    }
    // Nothing affordable: open the retry window, the next reading would say the same.
    if (wants_more && target <= base)
        grow_refused_at_ns_.store(steady_ns(), std::memory_order_relaxed);
    return target;
}

int KVPoolGrowth::reachable_blocks(size_t keep_bytes, size_t scratch_per_block) const {
    const int have = usable_blocks();
    if (!view_.growable)
        return have;
    // What one more block commits: windowed layers hold a fixed group, bytes_per_block() counts them
    // too (Gemma-4 3.4 MiB vs 0.47 MiB grown per block: 1991 predicted, 5426 reached).
    size_t per_block = bytes_per_block();
    for (const KvGrowthView::Layer& ly : view_.layers)
        if (ly.swa)
            per_block -= 2 * ly.block_bytes;
    size_t free_now = 0, headroom = 0, spare = 0;
    if (per_block == 0 || !spare_vram_now_(spare, free_now, headroom))
        return view_.ceiling;
    spare = spare > keep_bytes ? spare - keep_bytes : 0;
    // One sequence of R blocks: (R - have) x per_block grown plus R x scratch_per_block beside the pool.
    const size_t reach = (spare + static_cast<size_t>(have) * per_block) / (per_block + scratch_per_block);
    return static_cast<int>(
        std::min(static_cast<size_t>(view_.ceiling), std::max(reach, static_cast<size_t>(have))));
}

// The growth path's one device reading. It already excludes what the lazy pools were charged for and
// have not committed (vram_budget_mem_get_info): growth is opportunistic, a promised SSM slot or the
// vision tower is not.
bool KVPoolGrowth::spare_vram_now_(size_t& spare, size_t& free_now, size_t& headroom) const {
    size_t total_now = 0;
    if (!vram_budget_mem_get_info(&free_now, &total_now) || total_now == 0)
        return false;
    headroom = vram_allocator_headroom(total_now);
    spare = free_now > headroom ? free_now - headroom : 0;
    return true;
}

int KVPoolGrowth::try_grow_to(int wanted) { return try_grow_to_(wanted, /*honor_retry=*/true); }

int KVPoolGrowth::try_grow_to_now(int wanted) { return try_grow_to_(wanted, /*honor_retry=*/false); }

int KVPoolGrowth::try_grow_to_(int wanted, bool honor_retry) {
    if (!view_.growable)
        return view_.blocks->num_blocks();
    int have = adopt_grown();
    if (wanted <= have)
        return have;
    int target = std::min(wanted, view_.ceiling);
    if (target <= have)
        return have;
    // A refused growth a moment ago: one cudaMemGetInfo per block on an empty free list
    // was the admission wait (Gemma-4 pp8192 at the cap: 504 blocks, 22.5-38.1 ms queue).
    if (honor_retry && grow_refused_recently_())
        return have;
    // Waits out an in-flight grow-ahead commit, whose blocks may already cover the target.
    std::lock_guard<std::mutex> commit_lock(commit_mu_);
    have = adopt_grown();
    if (target <= have)
        return have;
    target = cap_by_free_vram_(target, have);
    if (target <= have)
        return have;
    const auto grow_t0 = std::chrono::steady_clock::now();
    last_zero_ms_ = 0.0;
    const int got = commit_blocks(target);
    staged_blocks_.store(committed_blocks_, std::memory_order_release);
    if (got <= have) {
        grow_refused_at_ns_.store(steady_ns(), std::memory_order_relaxed);  // the driver refused
        return have;
    }
    if (view_.blocks->grow_slots(got) != MemError::Ok)
        return have;
    const double grow_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - grow_t0).count();
    // Published only after the ids exist: a reader that saw the new capacity
    // first would admit a request the pool cannot yet hand blocks for.
    usable_blocks_.store(got, std::memory_order_release);
    growths_.fetch_add(1, std::memory_order_relaxed);
    IMP_LOG_INFO(
        "KV cache: grew %d -> %d blocks (%.0f tokens, %.0f MiB committed of a %d-block "
        "ceiling) in %.1f ms (zero + sync %.1f ms)",
        have, got, static_cast<double>(got) * view_.block_size, view_.kv->committed() / (1024.0 * 1024.0),
        view_.ceiling, grow_ms, last_zero_ms_);
    return got;
}

int KVPoolGrowth::adopt_grown() {
    const int have = usable_blocks_.load(std::memory_order_acquire);
    const int staged = staged_blocks_.load(std::memory_order_acquire);
    if (staged <= have || view_.blocks->grow_slots(staged) != MemError::Ok)
        return have;
    // Same order as try_grow_to: ids first, then the capacity admission reads.
    usable_blocks_.store(staged, std::memory_order_release);
    growths_.fetch_add(1, std::memory_order_relaxed);
    return staged;
}

void KVPoolGrowth::start_grow_ahead() {
    if (view_.accounting_only || !view_.growable || !view_.kv || !*view_.kv || grow_thread_.joinable())
        return;
    if (cudaGetDevice(&grow_device_) != cudaSuccess)
        return;
    staged_blocks_.store(committed_blocks_, std::memory_order_release);
    idle_floor_blocks_ = committed_blocks_;
    note_activity_();
    grow_thread_ = std::thread(&KVPoolGrowth::grow_ahead_loop_, this);
    IMP_LOG_INFO("KV cache: grow-ahead on (next step committed off the admission path, %d of %d blocks now)",
                 usable_blocks_.load(std::memory_order_relaxed), view_.ceiling);
}

void KVPoolGrowth::grow_ahead_tick() {
    if (!grow_thread_.joinable())
        return;
    const int have = adopt_grown();
    if (have >= view_.ceiling)
        return;
    // A quarter of the pool, at most kGrowAheadStepBytes: the step is a buffer for the next request,
    // and the last admission's size keeps a large one from waiting for its mapping.
    const int step = grow_step_blocks_ > 0 ? grow_step_blocks_
                                           : std::max({64, std::min(have / 4, grow_step_cap_blocks_()),
                                                       last_admit_blocks_.load()});
    if (view_.blocks->free_count() >= step || grow_refused_recently_())
        return;
    {
        std::lock_guard<std::mutex> lk(grow_mu_);
        grow_want_ = std::max(grow_want_, have + step);
    }
    grow_cv_.notify_one();
}

void KVPoolGrowth::note_activity_() { last_activity_ns_ = steady_ns(); }

bool KVPoolGrowth::idle_release_due_() const {
    return idle_release_ms_ > 0 && last_activity_ns_ != 0 &&
           steady_ns() - last_activity_ns_ >= static_cast<int64_t>(idle_release_ms_) * 1000000;
}

int KVPoolGrowth::release_idle_tail() {
    last_activity_ns_ = 0;  // one attempt per idle period; the next admission re-arms it
    if (view_.accounting_only || !view_.growable || !view_.kv || !*view_.kv)
        return 0;
    // Never waits for the worker: an in-flight commit means the pool is not idle.
    std::unique_lock<std::mutex> commit_lock(commit_mu_, std::try_to_lock);
    if (!commit_lock.owns_lock())
        return 0;
    // Runs on the worker: read only. Growth the scheduler has not adopted yet means not idle.
    const int have = usable_blocks_.load(std::memory_order_acquire);
    if (have != committed_blocks_ || staged_blocks_.load(std::memory_order_acquire) != have)
        return 0;
    const int keep = std::max(idle_floor_blocks_,
                              view_.blocks->highest_live_block() + 1 + grow_step_cap_blocks_());
    if (keep >= have)
        return 0;
    // staged first: adopt_grown() on the scheduler thread must not re-append the ids being dropped.
    staged_blocks_.store(keep, std::memory_order_release);
    if (view_.blocks->shrink_slots(keep) != MemError::Ok) {
        staged_blocks_.store(have, std::memory_order_release);
        return 0;
    }
    usable_blocks_.store(keep, std::memory_order_release);
    Backend* be = vmm_backend();
    Region& region = *view_.kv;
    const size_t before = region.committed();
    for (const KvGrowthView::Layer& ly : view_.layers) {
        const size_t bb = ly.block_bytes;
        // A sliding-window layer's region holds swa_max_blocks_ of another id space: not touched.
        if (bb == 0 || ly.capacity != static_cast<size_t>(view_.ceiling))
            continue;
        // To the end of the layer's region, not to the committed tail: the backend releases whole
        // driver allocations only, and the last one was rounded out past the tail when it was mapped.
        const size_t skip = static_cast<size_t>(keep) * bb;
        const size_t bytes = (static_cast<size_t>(view_.ceiling) - static_cast<size_t>(keep)) * bb;
        (void)be->decommit_range(region, ly.k_off + skip, bytes);
        (void)be->decommit_range(region, ly.v_off + skip, bytes);
    }
    const size_t freed = before > region.committed() ? before - region.committed() : 0;
    MemAccount::instance().note("kv_cache", -static_cast<std::ptrdiff_t>(freed));
    committed_blocks_ = keep;
    last_admit_blocks_ = 0;
    idle_releases_.fetch_add(1, std::memory_order_relaxed);
    IMP_LOG_INFO(
        "KV cache: idle for %d s, released %d -> %d blocks (%.0f MiB back to the driver, %.0f MiB "
        "committed)",
        idle_release_ms_ / 1000, have, keep, freed / (1024.0 * 1024.0),
        region.committed() / (1024.0 * 1024.0));
    return have - keep;
}

void KVPoolGrowth::grow_ahead_loop_() {
    if (cudaSetDevice(grow_device_) != cudaSuccess)
        return;
    // Own non-blocking stream: the legacy stream would order the zeroing behind the engine's
    // in-flight forward on this WSL2 host (a legacy copy waited for a non-blocking stream, #2734).
    CudaStream s;
    if (!s.create(cudaStreamNonBlocking))
        (void)cudaGetLastError();  // zeroes on the legacy stream then
    for (;;) {
        int want = 0;
        {
            std::unique_lock<std::mutex> lk(grow_mu_);
            // Wakes once a second without work: the idle release is checked here, off every request path.
            grow_cv_.wait_for(lk, std::chrono::seconds(1), [this] { return grow_stop_ || grow_want_ > 0; });
            if (grow_stop_)
                break;
            want = std::exchange(grow_want_, 0);
        }
        if (want == 0) {
            if (idle_release_due_())
                (void)release_idle_tail();
            continue;
        }
        std::lock_guard<std::mutex> commit_lock(commit_mu_);
        const int base = committed_blocks_;
        const int target = cap_by_free_vram_(std::min(want, view_.ceiling), base);
        if (target <= base)
            continue;
        const auto t0 = std::chrono::steady_clock::now();
        last_zero_ms_ = 0.0;
        zero_stream_ = s.get();
        const int got = commit_blocks(target);
        zero_stream_ = nullptr;
        staged_blocks_.store(committed_blocks_, std::memory_order_release);
        if (got <= base) {
            grow_refused_at_ns_.store(steady_ns(), std::memory_order_relaxed);
            continue;
        }
        growths_ahead_.fetch_add(1, std::memory_order_relaxed);
        IMP_LOG_INFO(
            "KV cache: grew ahead %d -> %d blocks (%.0f MiB committed of a %d-block ceiling) in "
            "%.1f ms off the admission path (zero + sync %.1f ms)",
            base, got, view_.kv->committed() / (1024.0 * 1024.0), view_.ceiling,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
            last_zero_ms_);
    }
}

void KVPoolGrowth::stop_grow_ahead() {
    if (!grow_thread_.joinable())
        return;
    {
        std::lock_guard<std::mutex> lk(grow_mu_);
        grow_stop_ = true;
    }
    grow_cv_.notify_one();
    grow_thread_.join();
}

}  // namespace imp
