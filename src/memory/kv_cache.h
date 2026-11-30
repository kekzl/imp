#pragma once

#include "core/kv_dtype.h"
#include "core/tensor.h"
#include "memory/block_pool.h"
#include <cuda_runtime.h>
#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace imp {

class VRAMAllocator;  // forward declaration

static constexpr int kKVBlockSize = 16;  // default tokens per block

// Copy bandwidth (GB/s, read+write) below which a KV pool is taken to have been spilled
// into host memory by the WDDM driver: ~1530 resident vs ~237 spilled (#1103), with room
// for partial spill. One driver on one card: feeds a WARN and a gauge, never a refusal
// (AUDIT B-6).
static constexpr double kKvPoolSpillGbps = 500.0;

// NVFP4 / MXFP4_KV micro-block size: 16 FP4 elements share one scale byte.
// All imp model head_dims (64/128/256/512) are multiples of 16.
static constexpr int kNVFP4Group = kKvFp4Group;

class KVCache {
public:
    // Tag for the accounting-only constructor, see for_accounting() below.
    struct AccountingOnly {};

    // ceiling_blocks > max_blocks asks for a GROWABLE pool: address space reserved for the
    // ceiling, physical memory committed for max_blocks, try_grow_to() commits more later.
    // Address space costs nothing, so the ceiling is what the config wants and max_blocks is
    // only what fits right now. A pool sized once, at the moment the free-VRAM reading is
    // least trustworthy, heals as the card frees; 0 (default) keeps the fixed pool
    // (unchanged behaviour on a device/build without VMM).
    KVCache(int n_layers, int n_kv_heads, int head_dim, QType dtype, int max_blocks,
            int block_size = kKVBlockSize, VRAMAllocator* alloc = nullptr, int ceiling_blocks = 0);

    // Per-layer-shape constructor (Gemma-4 dual geometry): n_kv_heads_per_layer[l] and
    // head_dim_per_layer[l] define layer l's KV shape; scale/sketch pools size from the max
    // across layers.
    // SWA-aware sizing: layers flagged 1 get a small dedicated block group of
    // swa_max_blocks instead of the full max_blocks (sliding-window layers only ever hold
    // the trailing window). SWA blocks live in a SEPARATE id space [0, swa_max_blocks) with
    // their own free list; k_ptr/v_ptr interpret block_id in the layer's group space.
    KVCache(int n_layers, const std::vector<int>& n_kv_heads_per_layer,
            const std::vector<int>& head_dim_per_layer, QType dtype, int max_blocks, int block_size,
            VRAMAllocator* alloc, const std::vector<char>& layer_is_swa = {}, int swa_max_blocks = 0,
            int ceiling_blocks = 0);
    ~KVCache();
    KVCache(const KVCache&) = delete;
    KVCache& operator=(const KVCache&) = delete;

    // Accounting-only cache: block ids, ref counts, geometry, NO VRAM. Everything not
    // touching bytes (id space, free list, refcounts, block-size arithmetic) behaves
    // identically, so the prefix-cache and LRU layer above it is exercisable; every data
    // pointer aborts instead of returning an offset into a pool that does not exist.
    // Exists because CI has no GPU runner: block-accounting tests were written against a
    // real pool and skip when there is none, so the merge gate never ran them. Mutation
    // testing found several real faults this way that `ctest -L unit` never reached.
    // No model can run on it, it aborts on the first pointer request. Tests only (Inkling, its last
    // production user, writes its K/V into a real pool since B-111 S2b).
    static std::unique_ptr<KVCache> for_accounting(int n_layers, int n_kv_heads, int head_dim, QType dtype,
                                                   int max_blocks, int block_size = kKVBlockSize);
    // Per-layer-shape form (Gemma-4 dual geometry, SWA block group): the same layout
    // arithmetic and the same two id spaces as the memory-backed per-layer constructor,
    // through the same helpers. No VRAM.
    static std::unique_ptr<KVCache> for_accounting(int n_layers, const std::vector<int>& n_kv_heads_per_layer,
                                                   const std::vector<int>& head_dim_per_layer, QType dtype,
                                                   int max_blocks, int block_size = kKVBlockSize,
                                                   const std::vector<char>& layer_is_swa = {},
                                                   int swa_max_blocks = 0);

    // True when this cache holds no memory. Production code has no reason to
    // ask; it is here so a test can assert what it built.
    [[nodiscard]] bool accounting_only() const { return accounting_only_; }

    // How many blocks this pool could grow to. Equals total_blocks() unless it
    // was built growable and has not reached its ceiling.
    int ceiling_blocks() const { return max_blocks_; }
    // Whether the ceiling can actually be reached. Without this, a client reading
    // ceiling == total cannot tell a fixed pool from a growable one sitting at its ceiling,
    // and those want opposite reactions: wait for the card to free, or stop waiting.
    [[nodiscard]] bool growable() const { return growable_; }
    // How many times try_grow_to() actually committed more memory. Exposed for
    // /metrics: a pool that keeps growing under load is the signal an operator
    // wants before the pool stops being able to (#1641).
    uint64_t growths() const { return growths_.load(std::memory_order_relaxed); }

    // Physical memory currently committed by a growable pool, 0 for a fixed
    // one. What the pool actually costs right now, as opposed to the address
    // space it reserved.
    size_t committed_bytes() const;
    // Copy bandwidth measured inside the pool by probe_residency(), GB/s counting read plus
    // write; 0 until probed, or when the pool holds no memory. Below kKvPoolSpillGbps the
    // pool has most likely been spilled into host memory.
    double residency_gbps() const { return residency_gbps_; }
    // Measure it: one timed pass of copies spanning the pool, layer by layer through the
    // committed prefix of each K and V region, up to 512 MiB copied (past the 96 MB L2 a
    // single slice would read from). Copies the first half of each region onto its second
    // half, which belongs at init on a pool that is still all zero (the copy changes
    // nothing). A pool under ~100 MiB reads the L2.
    double probe_residency();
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
    [[nodiscard]] uint64_t idle_releases() const { return idle_releases_.load(std::memory_order_relaxed); }
    // Publish what the worker committed (block ids appended, capacity raised). Returns
    // total_blocks(). Same thread as allocation.
    int adopt_grown();
    [[nodiscard]] bool grow_ahead_running() const { return grow_thread_.joinable(); }
    // Growths the worker committed off the admission path; growths() counts them on adoption.
    [[nodiscard]] uint64_t growths_ahead() const { return growths_ahead_.load(std::memory_order_relaxed); }

    // Re-reserve a growable pool at a larger ceiling, same committed blocks. Every pointer
    // moves: only while no block is held and nothing captured one (init, #2436). False and
    // unchanged when refused (fixed pool, held block, key min/max on) or the new pool fails.
    [[nodiscard]] bool raise_ceiling(int ceiling_blocks);
    // Blocks a growth could reach now: committed plus what free VRAM above the allocator headroom
    // holds, at most the ceiling (the cap try_grow_to applies). A fixed pool: its blocks.
    [[nodiscard]] int reachable_blocks() const;

    // Block allocation / deallocation
    int allocate_block();
    void free_block(int block_id);

    // ── SWA block group (separate id space, no ref-count sharing) ────
    [[nodiscard]] bool swa_enabled() const { return swa_max_blocks_ > 0; }
    [[nodiscard]] bool layer_is_swa(int layer) const {
        return layer >= 0 && layer < static_cast<int>(layer_is_swa_.size()) && layer_is_swa_[layer];
    }
    int allocate_swa_block();
    void free_swa_block(int block_id);
    int num_free_swa_blocks() const { return swa_blocks_.free_count(); }
    int swa_total_blocks() const { return swa_max_blocks_; }

    // Reference counting (for copy-on-write / prefix caching)
    int ref_count(int block_id) const;
    void inc_ref(int block_id);

    // RAII handles over the same id space. These are what KVCacheManager
    // holds; allocate_block()/free_block()/inc_ref() above are the untracked
    // int-based equivalents, kept for KVCache's own direct API and its tests.
    [[nodiscard]] BlockRef acquire_block_ref();
    // Take an additional tracked reference to a block that is already held
    // (prefix reuse of a block a live sequence still owns).
    [[nodiscard]] BlockRef share_block(int block_id);

    // Pointer access into the contiguous pool
    void* k_ptr(int layer, int block_id);
    void* v_ptr(int layer, int block_id);

    // Sparse decode attention: optional per-block key min/max metadata pool. Layout per
    // (layer, block): n_kv_heads * head_dim half2 pairs, (min, max) interleaved.
    // Scalar-geometry pools only (the per-layer ctor refuses). Returns false when
    // ineligible or on allocation failure; every other behaviour is then unchanged.
    [[nodiscard]] bool enable_key_minmax();
    // Bytes per (layer, block) of that pool; the memory plan charges the same figure (#2360).
    [[nodiscard]] static constexpr size_t minmax_block_bytes(int n_kv_heads, int head_dim) {
        return static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim) * 2 * 2;  // (min,max) half
    }
    [[nodiscard]] bool key_minmax_enabled() const { return minmax_pool_ != nullptr; }
    void* key_minmax_ptr(int layer, int block_id);

    // INT8/INT4/NVFP4/MXFP4_KV per-head scale access (nullptr if not applicable).
    // NVFP4/MXFP4_KV: 1 scale byte per kNVFP4Group=16 FP4 elems along head_dim.
    void* k_scale_ptr(int layer, int block_id);
    void* v_scale_ptr(int layer, int block_id);
    size_t scale_block_bytes() const;
    // Per-layer scale block bytes (used by NVFP4 in per-layer mode where head_dim varies).
    // Returns scale_block_bytes_ for the standard path.
    size_t scale_block_bytes(int layer) const;

    // Whole-block D2D copy across all layers (+ scale regions when present): dsts[i]
    // becomes a byte-identical copy of srcs[i]. One kernel launch, pairs passed by value (no
    // H2D staging). Multi-candidate spec-verify staging: each candidate gets a private copy
    // of the committed partial block, the winner's block copied back. SWA layer groups are
    // skipped (separate id space; the multi-candidate route excludes SWA models).
    static constexpr int kCopyMaxPairs = 16;
    void copy_blocks_device(const int* srcs, const int* dsts, int n_pairs, cudaStream_t stream);

    // Generic batched D2D copy: one kernel launch executes n independent
    // {src, dst, bytes} copies (SWA window snapshot pack/restore). Descs must
    // be device-resident; 16-byte-aligned fast path, byte fallback otherwise.
    struct CopyDesc {
        const void* src;
        void* dst;
        size_t bytes;
    };
    static void batched_copy_device(const CopyDesc* d_descs, int n, cudaStream_t stream);

    // KV swap (#2486): a block's host image = K, V, scales, key min/max of every non-SWA layer.
    [[nodiscard]] size_t swap_bytes_per_block() const;
    [[nodiscard]] int swap_descs_per_block() const { return 5 * n_layers_; }
    // Copies `blocks` to (to_host) or from a host image in ONE batched_copy_device launch.
    // host_dev: device view of mapped pinned memory, n * swap_bytes_per_block() bytes;
    // descs_host/descs_dev: host and device views of n * swap_descs_per_block() CopyDesc.
    void swap_copy(const std::vector<int>& blocks, char* host_dev, CopyDesc* descs_host,
                   const CopyDesc* descs_dev, bool to_host, cudaStream_t stream);

    // Capacity queries
    int num_free_blocks() const;
    int total_blocks() const;

    // Accessors
    size_t block_bytes() const;
    // Per-layer block bytes (per-layer ctor); falls back to the scalar.
    size_t block_bytes(int layer) const {
        return layer_block_bytes_.empty() ? block_bytes_
                                          : layer_block_bytes_[static_cast<size_t>(layer)];
    }
    int block_size() const { return block_size_; }
    int n_layers() const;
    int n_kv_heads() const;
    int head_dim() const;
    QType qtype() const;

    // Accounting-only constructor. Public only because make_unique needs it;
    // build one through for_accounting().
    KVCache(AccountingOnly, int n_layers, int n_kv_heads, int head_dim, QType dtype, int max_blocks,
            int block_size);
    KVCache(AccountingOnly, int n_layers, const std::vector<int>& n_kv_heads_per_layer,
            const std::vector<int>& head_dim_per_layer, QType dtype, int max_blocks, int block_size,
            const std::vector<char>& layer_is_swa, int swa_max_blocks);

private:
    bool accounting_only_ = false;

    int n_layers_;
    int n_kv_heads_;
    int head_dim_;
    int max_blocks_;
    int block_size_;          // tokens per block (default 16)
    QType dtype_;
    VRAMAllocator* alloc_ = nullptr;
    size_t block_bytes_;  // cached: block_size * n_kv_heads * head_dim * dtype_size(dtype)

    // Block ids + refcounts (A7 step 3): the pool owns the id space; the MEMORY stays here,
    // because the layout is layer-major (one id's bytes scatter across per-layer K/V
    // regions of differing size, which a uniform stride cannot express).
    BlockPool blocks_;
    void* pool_ = nullptr;  // single contiguous GPU allocation (K+V)
    // Held only by a growable pool: the reservation whose committed prefix per
    // layer region grows. Empty for the fixed path, which keeps using pool_
    // from the allocator exactly as before.
    Region region_;
    bool growable_ = false;
    std::atomic<uint64_t> growths_{0};
    // Last affordable count the "growth capped" line printed: admission retries
    // growth every scheduling round while a request waits (27799 lines in one run).
    std::atomic<int> last_capped_logged_{-1};
    double residency_gbps_ = 0.0;  // probe_residency() result, 0 = not probed
    int committed_blocks_ = 0;  // blocks whose memory is backed in every layer
    double last_zero_ms_ = 0.0;  // commit_blocks_(): memset + stream-0 sync of the last growth
    // What may be handed out. Mirrored here rather than read from the block
    // pool because admission asks per pending request per step, and the pool's
    // accessor takes the lock that allocate/free contend for.
    std::atomic<int> usable_blocks_{0};

    int plan_growth_(int max_blocks, int ceiling_blocks);
    [[nodiscard]] bool reserve_pool_(size_t total_bytes, int fixed_blocks);
    int commit_blocks_(int blocks);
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

    // Grow-ahead state. commit_mu_ serialises commit_blocks_ between try_grow_to and the worker;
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
    void stop_grow_ahead_();

    // Per-layer geometry, shared by the memory-backed and accounting per-layer
    // constructors so the two cannot disagree about a shape. layout_layers_ normalises the
    // SWA group, then block bytes and K/V offsets per layer strided by layer_capacity_, then
    // scalar max-shape fallbacks; returns the pool byte total (re-runs when max_blocks_
    // moves). layout_layer_scales_ is the NVFP4/MXFP4_KV twin for the scale pool;
    // open_swa_group_ opens the SWA id space, if any.
    size_t layout_layers_(const std::vector<int>& n_kv_heads_per_layer,
                          const std::vector<int>& head_dim_per_layer);
    size_t layout_layer_scales_(const std::vector<int>& n_kv_heads_per_layer,
                                const std::vector<int>& head_dim_per_layer);
    void open_swa_group_();

    // Per-layer KV shapes and offsets (for Gemma 4 dual attention geometry).
    // If empty, all layers use the scalar n_kv_heads_/head_dim_/block_bytes_.
    std::vector<size_t> layer_block_bytes_;  // block_size * nkv[l] * hd[l] * dtype_size
    std::vector<int> layer_nkv_, layer_hd_;  // per-layer ctor inputs, kept for raise_ceiling()
    // Blocks layer l's own region holds. A sliding-window layer's region is
    // swa_max_blocks_, not max_blocks_, and anything that strides or writes
    // per layer has to respect that or it lands in the next layer's range.
    size_t layer_capacity_(int l) const {
        return (swa_max_blocks_ > 0 && l < static_cast<int>(layer_is_swa_.size()) && layer_is_swa_[l])
                   ? static_cast<size_t>(swa_max_blocks_)
                   : static_cast<size_t>(max_blocks_);
    }
    std::vector<size_t> layer_k_offset_;     // byte offset of layer l's K region in pool
    std::vector<size_t> layer_v_offset_;     // byte offset of layer l's V region in pool

    // Per-layer NVFP4 scale offsets (only populated when dtype==NVFP4 in per-layer ctor).
    // Each layer's scales region holds K scales then V scales, byte counts per block
    // computed from the layer's nkv*hd/16.
    std::vector<size_t> layer_scale_block_bytes_;
    std::vector<size_t> layer_k_scale_offset_;
    std::vector<size_t> layer_v_scale_offset_;

    // INT8/INT4/NVFP4/MXFP4_KV per-head scales.
    // Layout: 2x blocks per layer (K scales region + V scales region).
    void* scale_pool_ = nullptr;
    size_t scale_block_bytes_ = 0;  // kv_block_scale_bytes(dtype_, ...)
    // Growable pool only: scales commit with the KV blocks, not at the ceiling (#2483).
    Region scale_region_;
    // Scale pool of `total` bytes, laid out like k/v_scale_ptr; lazy when growable. Throws.
    void alloc_scale_pool_(size_t total);
    [[nodiscard]] bool commit_scales_(int from, int to);

    // Sparse decode attention key min/max metadata (see enable_key_minmax).
    void* minmax_pool_ = nullptr;
    size_t minmax_block_bytes_ = 0;  // n_kv_heads * head_dim * 2 * sizeof(half)
    Region minmax_region_;           // growable pool only: committed with the KV blocks
    [[nodiscard]] bool commit_minmax_(int from, int to);

    // copy_blocks_device per-layer offset table (lazy device upload):
    // 6 size_t per layer {k_off, v_off, block_bytes, k_scale_off,
    // v_scale_off, scale_bytes}; offsets relative to pool_/scale_pool_.
    void* d_copy_meta_ = nullptr;

    // ── SWA block group state (per-layer ctor only) ──────────────────
    // layer_is_swa_[l] = 1 → layer l's region has swa_max_blocks_ capacity and
    // block ids passed to k_ptr/v_ptr for it come from the SWA id space.
    std::vector<char> layer_is_swa_;
    int swa_max_blocks_ = 0;
    BlockPool swa_blocks_;  // separate id space; SWA blocks are never shared
};

}  // namespace imp
