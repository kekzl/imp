#pragma once

#include "memory/block_pool.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace imp {

// What growth may touch of a KV pool: its id space, its three growable regions and the byte
// span one block occupies per layer. KVCache builds it from its layout before every commit and
// after raise_ceiling moved the stride; fixed until start_grow_ahead.
struct KvGrowthView {
    struct Layer {
        size_t k_off = 0;        // K region of the layer, from the K/V region base
        size_t v_off = 0;        // V region of the layer
        size_t block_bytes = 0;  // K (= V) bytes of one block, 0 = a layer without attention
        size_t capacity = 0;     // blocks the layer's region holds (an SWA group < ceiling)
        size_t k_scale_off = 0;  // from the scale region base
        size_t v_scale_off = 0;
        size_t scale_block_bytes = 0;  // 0 without a scale plane
        bool swa = false;
    };
    BlockPool* blocks = nullptr;
    BlockPool* windows = nullptr;  // id space of the sliding-window layers, null without one
    int window_start = 0;          // window blocks the plan charged, backed from the start
    int window_ceiling = 0;
    Region* kv = nullptr;
    Region* scales = nullptr;
    Region* minmax = nullptr;
    std::vector<Layer> layers;
    size_t minmax_block_bytes = 0;  // 0 without a key min/max pool
    int ceiling = 0;                // the stride every layer region is laid out at
    int block_size = 0;             // tokens per block (logs)
    bool growable = false;
    bool accounting_only = false;
};

// Blocks growth may commit: base plus what spare VRAM above the headroom holds after `keep` (the prefill
// gather the auto context promised) stays free. Pure.
[[nodiscard]] constexpr size_t growth_affordable_blocks(size_t base, size_t spare, size_t keep,
                                                        size_t per_block) {
    return per_block == 0 ? base : base + ((spare > keep ? spare - keep : 0) / per_block);
}

// Growth of a growable KV pool: when to commit more blocks and how many, the VMM commit and
// zeroing of the K/V, scale and key min/max planes, the grow-ahead worker and idle release.
// KVCache owns the layout, the regions and the id space and hands over a KvGrowthView.
class KVPoolGrowth {
public:
    KVPoolGrowth() = default;
    ~KVPoolGrowth();
    KVPoolGrowth(const KVPoolGrowth&) = delete;
    KVPoolGrowth& operator=(const KVPoolGrowth&) = delete;

    // A pool asking for a ceiling above its start size grows only on a device with virtual memory
    // management: a ceiling it can never reach would make admission wait for memory that is not coming.
    [[nodiscard]] static bool can_grow(int max_blocks, int ceiling_blocks);
    void set_view(KvGrowthView view) {
        view_ = std::move(view);
        window_blocks_ = std::max(window_blocks_, view_.window_start);
    }
    // The capacity the pool starts serving with (constructors only).
    void open(int usable_blocks) { usable_blocks_.store(usable_blocks, std::memory_order_relaxed); }
    // What may be handed out. Mirrored here rather than read from the block pool because admission
    // asks per pending request per step, and the pool's accessor takes the lock allocate/free contend for.
    [[nodiscard]] int usable_blocks() const { return usable_blocks_.load(std::memory_order_relaxed); }
    // Blocks whose memory is backed in every layer.
    [[nodiscard]] int committed_blocks() const { return committed_blocks_; }
    // raise_ceiling: the committed count moves with the regions.
    void swap_committed(KVPoolGrowth& other) { std::swap(committed_blocks_, other.committed_blocks_); }

    // Commit the memory blocks [0, blocks) occupy in every layer region, zero the new range.
    // Returns the blocks actually backed, which the caller must believe.
    int commit_blocks(int blocks);
    // Window blocks backed now: window_start .. window_ceiling (kv_window_growth.cpp).
    [[nodiscard]] int window_blocks() const { return window_blocks_; }
    [[nodiscard]] int window_start() const { return view_.window_start; }
    // Back and open window blocks up to `wanted` when they fit above the headroom and keep_beside; returns
    // what is open afterwards. Engine thread, like allocation.
    int grow_windows_to(int wanted);
    // Blocks the pool keeps when its last max_tail (free or cached) make room for `windows`, -1 = they
    // cannot.
    [[nodiscard]] int keep_for_windows(int windows, int max_tail) const;
    // Give the free window tail above max(keep, window_start) back to the device; returns blocks released.
    int release_windows(int keep);

    // Back scale / key min/max blocks [0, to) in every layer and zero [from, to).
    [[nodiscard]] bool commit_scales(int from, int to);
    [[nodiscard]] bool commit_minmax(int from, int to);

    // How many times try_grow_to() actually committed more memory. Exposed for
    // /metrics: a pool that keeps growing under load is the signal an operator
    // wants before the pool stops being able to (#1641).
    uint64_t growths() const { return growths_.load(std::memory_order_relaxed); }
    // Physical memory currently committed by a growable pool, 0 for a fixed
    // one. What the pool actually costs right now, as opposed to the address
    // space it reserved.
    size_t committed_bytes() const;
    // K plus V bytes one block commits across every attention layer, plus the scale planes
    // and key min/max metadata when they grow with the pool (#2483, #2360). What try_grow_to()
    // prices a block at against free VRAM.
    size_t bytes_per_block() const;

    // Commit memory for at least `wanted` blocks and make them allocatable. Returns the
    // capacity afterwards, which the caller must believe: a partial growth is a real,
    // servable capacity, not a failure. Costs one driver mapping per layer region: 31-109 ms
    // per growth whatever its size (Qwen3-14B, 80 regions, 800-1920 MiB), so callers grow in
    // coarse steps, not per block.
    int try_grow_to(int wanted);
    // try_grow_to that queries free VRAM even inside the retry window (a request that cannot fit
    // the pool at all is cancelled on this answer).
    int try_grow_to_now(int wanted);
    // After the free-VRAM cap refused all growth, try_grow_to and the grow-ahead tick skip the
    // query for `ms` (0 = query every call; the engine sets cfg::kKvGrowRetryMs).
    void set_grow_retry_ms(int ms) { grow_retry_ms_ = ms; }
    // A fixed growth step in blocks (grow-ahead and decode growth), 0 = the default max(64, 25 %, last
    // admission). Inkling2-Loop sets 2048 positions: a step sized by the last admission committed a second
    // 79282-token prompt (5212 -> 10168 blocks, +2.8 GiB).
    void set_grow_step_blocks(int blocks) { grow_step_blocks_ = blocks; }
    // The decode growth step of a pool of have blocks: the fixed one, else max(64, have / 4).
    [[nodiscard]] int decode_grow_step(int have) const {
        return grow_step_blocks_ > 0 ? grow_step_blocks_ : std::max(64, have / 4);
    }
    // cudaMemGetInfo readings taken to price growth (one per refused per-block try at retry 0).
    [[nodiscard]] uint64_t free_vram_queries() const {
        return free_vram_queries_.load(std::memory_order_relaxed);
    }

    // Grow-ahead: a worker thread commits the next growth step while the
    // GPU runs, so admission adopts backed blocks instead of waiting for the driver. Start after
    // warmup (raise_ceiling refuses once started); a fixed or accounting pool ignores it.
    void start_grow_ahead();
    // Once per scheduling round, never blocks: adopt staged blocks, then wake the worker when the
    // free list is below one growth step (max(64, total / 4, last admission)) and the pool below
    // its ceiling.
    void grow_ahead_tick();
    // The step also covers the last admitted request's blocks, so a second prompt of the same
    // size finds them committed. Same thread as allocation.
    void note_admitted(int blocks) {
        last_admit_blocks_ = blocks;
        note_activity_();
    }
    // Idle release: after ms without an admission the committed tail above the highest referenced
    // block plus one grow-ahead step goes back to the driver, never below the size the pool
    // started serving with. Checked by the grow-ahead worker once a second. 0 = off.
    void set_idle_release_ms(int ms) { idle_release_ms_ = ms; }
    // Releases that tail now; returns the blocks released. The worker calls it after an idle period.
    int release_idle_tail();
    // The same for a tail the caller emptied: keeps `keep` blocks, below the start size too.
    int release_tail_to(int keep);
    [[nodiscard]] uint64_t idle_releases() const { return idle_releases_.load(std::memory_order_relaxed); }
    // Publish what the worker committed (block ids appended, capacity raised). Returns
    // total_blocks(). Same thread as allocation.
    int adopt_grown();
    [[nodiscard]] bool grow_ahead_running() const { return grow_thread_.joinable(); }
    // Growths the worker committed off the admission path; growths() counts them on adoption.
    [[nodiscard]] uint64_t growths_ahead() const { return growths_ahead_.load(std::memory_order_relaxed); }
    // Joins the worker; before any region goes (the worker maps into them).
    void stop_grow_ahead();

    // Blocks one sequence could reach now: committed plus what free VRAM above the allocator headroom and
    // keep_bytes holds, each block also costing scratch_per_block outside the pool (the chunked-prefill
    // K/V gather), at most the ceiling (the cap try_grow_to applies). A fixed pool: its blocks.
    [[nodiscard]] int reachable_blocks(size_t keep_bytes = 0, size_t scratch_per_block = 0) const;

    // Bytes growth leaves free beside the pool: the chunked-prefill K/V gather the auto context was sized
    // with. Qwen4, 8 slots: growth took 53295 of 50962 reachable blocks, a lazy SSM slot then missed 23 MiB.
    void keep_beside(size_t bytes) { keep_beside_bytes_.store(bytes, std::memory_order_relaxed); }
    [[nodiscard]] size_t kept_beside() const { return keep_beside_bytes_.load(std::memory_order_relaxed); }

private:
    KvGrowthView view_;

    std::atomic<uint64_t> growths_{0};
    // Last affordable count the "growth capped" line printed: admission retries
    // growth every scheduling round while a request waits (27799 lines in one run).
    std::atomic<int> last_capped_logged_{-1};
    std::atomic<size_t> keep_beside_bytes_{0};
    [[nodiscard]] size_t window_block_bytes_() const;
    int window_blocks_ = 0;
    int committed_blocks_ = 0;   // blocks whose memory is backed in every layer
    double last_zero_ms_ = 0.0;  // commit_blocks(): memset + stream-0 sync of the last growth
    std::atomic<int> usable_blocks_{0};

    // Fresh-block zeroing: on zero_stream_ when set (the worker), else the legacy stream.
    void zero_(void* dst, size_t bytes);
    void zero_fence_();
    // try_grow_to's free-VRAM cap: target lowered to what fits above the allocator headroom.
    int cap_by_free_vram_(int target, int base);
    [[nodiscard]] bool spare_vram_now_(size_t& spare, size_t& free_now, size_t& headroom) const;
    int try_grow_to_(int wanted, bool honor_retry);
    // True while a refused growth's retry window (grow_retry_ms_) is open.
    [[nodiscard]] bool grow_refused_recently_() const;
    // Blocks of kGrowAheadStepBytes at this pool's geometry (K + V of every layer), at least 1.
    [[nodiscard]] int grow_step_cap_blocks_() const;
    static constexpr size_t kGrowAheadStepBytes = size_t{256} << 20;
    int grow_retry_ms_ = 0;
    int grow_step_blocks_ = 0;               // set_grow_step_blocks
    std::atomic<int> last_admit_blocks_{0};  // reset by the worker's idle release
    int idle_release_ms_ = 0;
    int idle_floor_blocks_ = 0;                 // committed_blocks_ at start_grow_ahead
    std::atomic<int64_t> last_activity_ns_{0};  // steady_clock of the last admission, 0 after a release
    std::atomic<uint64_t> idle_releases_{0};
    void note_activity_();
    [[nodiscard]] bool idle_release_due_() const;
    std::atomic<int64_t> grow_refused_at_ns_{0};  // steady_clock, 0 = never refused
    std::atomic<uint64_t> free_vram_queries_{0};

    // Grow-ahead state. commit_mu_ serialises commit_blocks between try_grow_to and the worker;
    // staged_blocks_ is committed_blocks_ after the last commit, published by adopt_grown().
    std::mutex commit_mu_;
    std::atomic<int> staged_blocks_{0};
    std::thread grow_thread_;
    std::mutex grow_mu_;
    std::condition_variable grow_cv_;
    int grow_want_ = 0;       // guarded by grow_mu_
    bool grow_stop_ = false;  // guarded by grow_mu_
    int grow_device_ = 0;
    cudaStream_t zero_stream_ = nullptr;  // set by the worker under commit_mu_
    std::atomic<uint64_t> growths_ahead_{0};
    void grow_ahead_loop_();
};

}  // namespace imp
