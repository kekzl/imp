#pragma once

#include "core/cuda_raii.h"
#include "memory/kv_cache.h"
#include "memory/kv_seq_blocks.h"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <unordered_map>
#include <vector>

namespace imp {

// SWA-aware sizing (kv_cache.swa_sizing): sliding-window layers read/write a small dedicated
// block group; this keeps a second positional table per sequence, same length/indexing as the
// global table (KVCacheManager's, read through `tables`), with -1 holes outside the trailing window.
// Engine contract:
//   - prepare(seq, from, upto) BEFORE forwarding [from, upto): pads the SWA table to
//     the global table's length, allocates live entries for blocks intersecting
//     [from - window - slack, upto). Earlier slots stay/become -1.
//   - trim(seq, committed_tokens) after the step commits: frees entries fully below
//     committed - window - slack. slack must cover the deepest spec-decode rollback.
//   - KVCacheManager::rollback()/free_sequence() handle the SWA table automatically.
// SWA blocks are never hashed, pinned, persisted, or shared.
class KvSwaTables {
public:
    KvSwaTables(KVCache* cache, const std::unordered_map<int, KvSeqBlocks>* tables)
        : cache_(cache), tables_(tables) {}
    ~KvSwaTables();
    KvSwaTables(const KvSwaTables&) = delete;
    KvSwaTables& operator=(const KvSwaTables&) = delete;

    void enable_sizing(int window_tokens, int slack_tokens);
    [[nodiscard]] bool sizing_enabled() const { return window_ > 0; }
    [[nodiscard]] bool prepare(int seq_id, int from_tokens, int upto_tokens);
    [[nodiscard]] bool prepare(int seq_id, int upto_tokens) {
        return prepare(seq_id, upto_tokens, upto_tokens);
    }
    void trim(int seq_id, int committed_tokens);
    // Positional SWA block table (parallel to block_table; -1 = hole).
    // Empty vector if unknown seq or SWA sizing disabled.
    const std::vector<int>& table(int seq_id) const;

    // SWA window snapshots (prefix caching for SWA-sized models): a snapshot is the packed
    // KV content of the live SWA window blocks at a block-aligned position P (for each SWA
    // layer, blocks [first_live_block(P), P/bs)). Restoring it into a fresh sequence
    // makes a prefix-cache hit at P valid for windowed layers (their earlier blocks were
    // trailing-freed and cannot back reuse). enable_snapshots() must be called after
    // enable_sizing.
    [[nodiscard]] bool enable_snapshots();
    // Fixed slab size (bytes) of one snapshot; 0 until enabled.
    size_t snapshot_bytes() const { return snap_bytes_; }
    int first_live_block(int upto_tokens) const;
    // The staging descs and the caller's slab have one owner at a time: call after the last read of the slab
    // is enqueued; the next pack or restore host-waits on it before it rewrites either (as #548).
    void fence_snapshot(cudaStream_t stream);
    // Pack seq's live window blocks at exactly upto_tokens into slab
    // (device, >= snapshot_bytes()). False if a needed block is a hole.
    [[nodiscard]] bool snapshot_pack(int seq_id, int upto_tokens, void* slab, cudaStream_t stream);
    // Allocate window blocks for a sequence whose global prefix [0, upto) was reused from
    // the prefix cache and fill them from slab. Table slots before the window stay -1
    // holes. False on SWA-group exhaustion (allocated blocks released; caller falls back to
    // full prefill).
    [[nodiscard]] bool snapshot_restore(int seq_id, int upto_tokens, const void* slab, cudaStream_t stream);

    // KVCacheManager::free_sequence: free every live SWA-group block of seq_id, drop its table.
    void release(int seq_id);
    // KVCacheManager::rollback: drop the table tail beyond blocks_needed in lockstep.
    void truncate(int seq_id, int blocks_needed);

private:
    // Build pack (to_slab=true) or restore (to_slab=false) descs for the
    // seq's SWA table slots [first_live_block(upto), upto/bs) across
    // all SWA layers and run them in one launch.
    [[nodiscard]] bool snapshot_copy_(int seq_id, int upto_tokens, void* slab, bool to_slab,
                                      cudaStream_t stream);

    KVCache* cache_;
    const std::unordered_map<int, KvSeqBlocks>* tables_;  // the global tables, length only

    // seq_id -> positional SWA-group block table (parallel to the global table, -1 holes
    // outside the trailing window). Only populated when enable_sizing() armed the feature.
    std::unordered_map<int, std::vector<int>> seq_swa_blocks_;
    // seq_id -> first not-yet-trimmed SWA table index (amortizes trim
    // to O(new dead blocks) per call instead of O(table)).
    std::unordered_map<int, int> trim_cursor_;
    int window_ = 0;  // 0 = SWA sizing disabled
    int slack_ = 0;

    // ── Snapshot state (enable_snapshots) ────────────────────────────
    std::vector<int> snap_layers_;          // SWA layer indices, ascending
    std::vector<size_t> snap_layer_off_;    // slab byte offset per dense idx
    int snap_win_blocks_ = 0;               // max live blocks per layer
    size_t snap_bytes_ = 0;                 // total slab bytes
    KVCache::CopyDesc* h_descs_ = nullptr;  // pinned staging
    KVCache::CopyDesc* d_descs_ = nullptr;
    int desc_cap_ = 0;
    CudaEvent staging_ev_;  // recorded behind the last user of the descs and the slab
    bool staging_busy_ = false;
};

}  // namespace imp
