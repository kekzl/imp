#pragma once

#include <cuda_runtime_api.h>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <span>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include "memory/kv_chain_link.h"
#include "memory/snapshot_piece.h"

namespace imp {

// One stored recurrent-state snapshot: the full per-sequence SSM/GDN state slab as it
// was after prefilling exactly n_tokens tokens. key is the chained KV block hash of
// those tokens (n_tokens is always a multiple of the KV block size, so the key
// identifies the byte-exact token prefix).
struct RecurrentSnapshotEntry {
    size_t key = 0;
    int n_tokens = 0;
    void* data = nullptr;  // entry_bytes: a device buffer, or pinned host memory when on_host
    bool on_host = false;  // host-tier copy: restore with cudaMemcpyDefault (pinned H2D)
    // KV blocks the saving forward attended to (#2174); restore requires them still bound.
    std::vector<KvChainLink> kv_chain;
};

// The restore's KV chain for allocate_blocks_with_prefix (empty without a restore).
inline std::span<const KvChainLink> restore_chain_of(const std::shared_ptr<const RecurrentSnapshotEntry>& e) {
    return e ? std::span<const KvChainLink>(e->kv_chain) : std::span<const KvChainLink>{};
}

// Device-side LRU store of recurrent-state snapshots for hybrid (SSM/GDN) models. Dense
// models reuse KV blocks at block granularity; recurrent state is cumulative, so a
// prefix can only be skipped when the state at exactly that boundary was saved. The
// engine saves one snapshot per prefill (largest block-aligned position) and restores
// the longest match on admission, turning multi-turn full-history re-prefill into a
// tail-only prefill.
// Threading: save/find/clear run on the engine worker thread; entries are shared_ptr, a
// Request may hold one across steps and release it from another thread, so buffer
// recycling goes through a mutex-guarded pool shared with the entry deleters. An evicted
// entry's buffer recycles only after the last holder releases it.
// Host tier (server.recurrent_snapshot_host_mb): the device tier is only a few slots, so
// with more concurrent multi-turn sessions than slots every snapshot would be evicted
// before its next turn. An entry evicted from the device tier is copied into pinned host
// memory instead of dropped (stream-ordered D2H); find() serves host-tier entries
// (on_host = true), restored via cudaMemcpyDefault. Host entries are never promoted back
// (a restore is one H2D of one slab). A save finding every device slab held by an
// in-flight restore goes straight into the host tier (save_to_host_).
class RecurrentSnapshotStore {
public:
    RecurrentSnapshotStore() = default;
    ~RecurrentSnapshotStore();
    RecurrentSnapshotStore(const RecurrentSnapshotStore&) = delete;
    RecurrentSnapshotStore& operator=(const RecurrentSnapshotStore&) = delete;

    // entry_bytes: size of one snapshot (the SSM per-seq slab).
    // budget_bytes: total device memory cap; capacity = budget / entry_bytes.
    // host_budget_bytes: pinned host memory cap for evicted entries (0 = off), pinned slab by slab on
    // first use while the host keeps its headroom (host_ram_spares).
    // sidecar_bytes: per-entry tail after the slab for state outside it (PLE conv rows), 0 = none.
    void init(size_t entry_bytes, size_t budget_bytes, size_t host_budget_bytes = 0, size_t sidecar_bytes = 0);

    bool enabled() const { return capacity_ > 0; }
    size_t entry_bytes() const { return entry_bytes_; }
    size_t sidecar_bytes() const { return sidecar_bytes_; }
    int capacity() const { return capacity_; }
    int host_capacity() const { return host_capacity_.load(std::memory_order_relaxed); }
    // Pinned host slabs kept ready ahead of demand by the refill worker, so a demotion on the
    // request path takes one instead of pinning (79.5 MiB per slab on Qwen3.8-27B). Before init().
    void set_host_spare(int n) { host_spare_ = n; }
    // Runs on the refill worker between a slab's pin and its publish. Before init().
    void set_refill_publish_hook_for_test(std::function<void()> f) {
        refill_publish_hook_for_test_ = std::move(f);
    }
    // Free pinned slabs right now, and slabs a demotion had to pin itself (the worker was outrun).
    [[nodiscard]] int host_slabs_ready() const;
    [[nodiscard]] uint64_t host_inline_pins() const {
        return host_inline_pins_.load(std::memory_order_relaxed);
    }
    int size() const { return static_cast<int>(entries_.size()); }
    int host_size() const { return static_cast<int>(host_entries_.size()); }

    [[nodiscard]] bool contains(size_t key) const {
        return entries_.contains(key) || host_entries_.contains(key);
    }

    // Look up a snapshot by key and mark it most-recently-used.
    std::shared_ptr<const RecurrentSnapshotEntry> find(size_t key);
    // Every entry, oldest first: the host tier (demoted earlier) in LRU order, then the device tier.
    // The persistent prefix cache writes them (roadmap row 126); no LRU position moves.
    [[nodiscard]] std::vector<std::shared_ptr<const RecurrentSnapshotEntry>> entries_by_age() const;

    // Copy entry_bytes from `src` (device, or host: the persistent prefix cache restores from a
    // file buffer) into the store on `stream`.
    // Evicts the LRU entry if at capacity (into the host tier when configured, D2H on
    // `stream`). When every device slab is held by an in-flight request, the save goes
    // straight into the host tier instead. Returns false only when no slab of either tier is
    // free or on a copy failure.
    // With a sidecar, `sidecar_src` (device, sidecar_bytes) lands at data + entry_bytes.
    [[nodiscard]] bool save(size_t key, int n_tokens, const void* src, cudaStream_t stream,
                            const void* sidecar_src = nullptr, std::vector<KvChainLink> kv_chain = {});
    // save() from several sources (device or pinned host), each piece at its offset of the entry: Inkling's
    // conv checkpoint and 80 sliding K/V windows (B-111 S4). Same tiers and eviction as save().
    [[nodiscard]] bool save_gather(size_t key, int n_tokens, std::span<const SnapshotPiece> pieces,
                                   cudaStream_t stream, std::vector<KvChainLink> kv_chain = {});
    // A device slab outside both maps for a forward to write a snapshot into (the in-pass prefix snapshot);
    // evicts like save(). Null when every slab is held or the store keeps a sidecar. Dropping it
    // recycles the slab; commit_staged() files it under `key`, after the writes completed.
    [[nodiscard]] std::shared_ptr<RecurrentSnapshotEntry> stage(cudaStream_t stream);
    [[nodiscard]] bool commit_staged(std::shared_ptr<RecurrentSnapshotEntry> staged, size_t key, int n_tokens,
                                     std::vector<KvChainLink> kv_chain);
    // Drop one entry (both tiers); a request holding it keeps it until release.
    void erase(size_t key);
    // Saves that landed in the host tier because no device slab was free, and
    // saves dropped because no slab of either tier was.
    int host_direct_saves() const { return host_direct_saves_; }
    int dropped_saves() const { return dropped_saves_; }
    // Lifetime counters for /metrics: every stored snapshot, device LRU heads copied to the host
    // tier, and entries gone from both tiers (host LRU drop, or device drop with no host slot).
    uint64_t saves() const { return saves_.load(std::memory_order_relaxed); }
    uint64_t demotions() const { return demotions_.load(std::memory_order_relaxed); }
    uint64_t evictions() const { return evictions_.load(std::memory_order_relaxed); }
    // Admission outcomes, counted by the engine at a request's first reuse probe: restores per
    // tier, requests with a cached KV prefix but no snapshot (none stored / stored but unpaired),
    // and the cached prefix tokens prefilled again.
    struct ReuseCounters {
        std::atomic<uint64_t> restores_device{0}, restores_host{0}, misses_absent{0}, misses_stale{0},
            unused_tokens{0};
    };
    ReuseCounters& reuse() { return reuse_; }
    const ReuseCounters& reuse() const { return reuse_; }

    // Drop all entries (context reset). Outstanding request-held entries
    // stay valid until released.
    void clear();
    // clear(), then the host tier's free slabs go back to the host. After warmup: its synthetic
    // prompts leave one pinned slab per prewarm request behind. Returns the slabs released.
    int release_host_tier();

    // A running request's prompt-boundary snapshot: host eviction skips it until unprotect(owner),
    // which marks it most-recently-used. dev50h (4 agents, 28 slots): 39.5 % of turns after a
    // >= 60 s turn found no snapshot, their finish-time transcript snapshot unpaired or skipped.
    void protect(int owner, size_t key) { protected_[owner] = key; }
    void unprotect(int owner);
    [[nodiscard]] bool is_protected(size_t key) const;

private:
    // Shared with entry deleters so buffers outlive the store if needed.
        struct BufferPool {
        std::mutex mu;
        std::vector<void*> free_bufs;       // device slabs
        std::vector<void*> free_host_bufs;  // pinned host slabs
        bool shutdown = false;              // deleters free instead of recycling
        std::condition_variable cv;         // wakes the host refill worker
        bool refill_stop = false;
    };

    void* acquire_buffer_(cudaStream_t stream);
    void* acquire_host_buffer_();
    // One more pinned slab while the tier is below its ceiling; null at the ceiling or when the host
    // refuses (the ceiling then drops to what is pinned). Serialised by pin_mu_.
    void* pin_host_slab_();
    void host_refill_loop_();
    void stop_host_refill_();
    std::thread host_refill_;
    std::mutex pin_mu_;
    int host_spare_ = 4;
    int refill_device_ = 0;
    std::function<void()> refill_publish_hook_for_test_;
    std::atomic<uint64_t> host_inline_pins_{0};
    void evict_device_lru_(cudaStream_t stream);
    [[nodiscard]] bool save_to_host_(size_t key, int n_tokens, const void* src, const void* sidecar_src,
                                     cudaStream_t stream, std::vector<KvChainLink> kv_chain);
    [[nodiscard]] bool copy_in_(void* buf, const void* src, const void* sidecar_src, cudaMemcpyKind kind,
                  cudaStream_t stream) const;
    int host_direct_saves_ = 0;
    int dropped_saves_ = 0;
    std::atomic<uint64_t> saves_{0}, demotions_{0}, evictions_{0};  // read by /metrics
    ReuseCounters reuse_;
    std::shared_ptr<RecurrentSnapshotEntry> make_entry_(size_t key, int n_tokens, void* buf, bool on_host,
                                                        std::vector<KvChainLink> kv_chain);

    std::shared_ptr<BufferPool> pool_;
    std::unordered_map<int, size_t> protected_;  // owner (request id) -> key, <= max_batch entries
    size_t entry_bytes_ = 0;
    size_t sidecar_bytes_ = 0;
    size_t buf_bytes_ = 0;  // entry_bytes_ + sidecar_bytes_
    int capacity_ = 0;
    std::atomic<int> host_capacity_{0};   // slab ceiling of the host tier
    std::atomic<int> host_allocated_{0};  // slabs pinned so far
    int allocated_bufs_ = 0;  // pre-allocated at init (== capacity_)

    std::unordered_map<size_t, std::shared_ptr<RecurrentSnapshotEntry>> entries_;
    // LRU: most-recently-used at the tail.
    std::list<size_t> lru_;
    std::unordered_map<size_t, std::list<size_t>::iterator> lru_map_;
    // Host tier, same bookkeeping.
    std::unordered_map<size_t, std::shared_ptr<RecurrentSnapshotEntry>> host_entries_;
    std::list<size_t> host_lru_;
    std::unordered_map<size_t, std::list<size_t>::iterator> host_lru_map_;
};

// SWA store init line; warns under 2 slots: a request saves at its prompt boundary and at finish, so
// 1 slot restores nothing across sessions (#2565).
void log_swa_snapshot_store(const RecurrentSnapshotStore& store, int budget_mb);

}  // namespace imp
