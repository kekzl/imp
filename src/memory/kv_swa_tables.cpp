// SWA-aware sizing and SWA window snapshots, moved out of KVCacheManager (class-size gate).
// Log lines keep their "KVCacheManager:" prefix.

#include "memory/kv_swa_tables.h"
#include "memory/device_alloc_all.h"
#include "core/logging.h"

#include <algorithm>
#include <cuda_runtime.h>
#include <utility>

namespace imp {

KvSwaTables::~KvSwaTables() {
    if (h_descs_) {
        IMP_CUDA_CHECK_LOG(cudaFreeHost(h_descs_));
        h_descs_ = nullptr;
    }
    if (d_descs_) {
        device_free_all(d_descs_);
        d_descs_ = nullptr;
    }
}

// ─── SWA-aware sizing (kv_cache.swa_sizing) ──────────────────────────

void KvSwaTables::enable_sizing(int window_tokens, int slack_tokens) {
    if (!cache_->swa_enabled() || window_tokens <= 0) {
        IMP_LOG_WARN("KVCacheManager: enable_swa_sizing ignored (cache swa group %s, window=%d)",
                     cache_->swa_enabled() ? "present" : "absent", window_tokens);
        return;
    }
    window_ = window_tokens;
    // Slack floor of one block covers the partially-filled boundary block;
    // the caller adds the spec-decode rollback depth on top.
    slack_ = std::max(slack_tokens, cache_->block_size());
    IMP_LOG_INFO("KVCacheManager: SWA sizing enabled (window=%d, slack=%d, group=%d blocks)", window_, slack_,
                 cache_->swa_total_blocks());
}

bool KvSwaTables::prepare(int seq_id, int from_tokens, int upto_tokens) {
    if (window_ <= 0 || upto_tokens <= 0)
        return true;
    auto git = tables_->find(seq_id);
    if (git == tables_->end())
        return true;  // no global blocks yet — nothing to mirror
    auto& swa = seq_swa_blocks_[seq_id];
    const int bs = cache_->block_size();
    // Pad to the global table's length: new slots start as holes; only the
    // live tail below gets physical blocks.
    if (swa.size() < git->second.size())
        swa.resize(git->second.size(), -1);

    const long long live_start_tok = static_cast<long long>(std::min(from_tokens, upto_tokens)) - window_ -
                                     slack_;
    const int first_live = live_start_tok > 0 ? static_cast<int>(live_start_tok / bs) : 0;
    const int end_block = std::min(static_cast<int>((upto_tokens + bs - 1) / bs),
                                   static_cast<int>(swa.size()));
    for (int b = first_live; b < end_block; ++b) {
        if (swa[b] >= 0)
            continue;
        int id = cache_->allocate_swa_block();
        // Paths without the admission gate (warmup, a guidance shadow).
        if (KVPoolGrowth& growth = cache_->growth();
            id < 0 && blocks_per_seq_ > 0 && growth.window_blocks() < cache_->swa_total_blocks()) {
            (void)growth.grow_windows_to(growth.window_blocks() + blocks_per_seq_);
            id = cache_->allocate_swa_block();
        }
        if (id < 0) {
            IMP_LOG_ERROR(
                "KVCacheManager: SWA block group exhausted (seq %d, block %d/%d, 0 free) — "
                "group undersized for the live span",
                seq_id, b, end_block);
            return false;
        }
        swa[b] = id;
    }
    return true;
}

void KvSwaTables::trim(int seq_id, int committed_tokens) {
    if (window_ <= 0)
        return;
    auto it = seq_swa_blocks_.find(seq_id);
    if (it == seq_swa_blocks_.end())
        return;
    auto& swa = it->second;
    const int bs = cache_->block_size();
    const long long dead_end_tok = static_cast<long long>(committed_tokens) - window_ - slack_;
    if (dead_end_tok <= 0)
        return;
    // Block b is dead when it ends at or before dead_end_tok: (b+1)*bs <= dead_end.
    const int dead_blocks = static_cast<int>(
        std::min<long long>(dead_end_tok / bs, static_cast<long long>(swa.size())));
    int& cursor = trim_cursor_[seq_id];
    for (int b = cursor; b < dead_blocks; ++b) {
        if (swa[b] >= 0) {
            cache_->free_swa_block(swa[b]);
            swa[b] = -1;
        }
    }
    cursor = std::max(cursor, dead_blocks);
}

const std::vector<int>& KvSwaTables::table(int seq_id) const {
    static const std::vector<int> empty;
    auto it = seq_swa_blocks_.find(seq_id);
    if (it == seq_swa_blocks_.end())
        return empty;
    return it->second;
}

void KvSwaTables::release(int seq_id) {
    if (auto sit = seq_swa_blocks_.find(seq_id); sit != seq_swa_blocks_.end()) {
        for (int bid : sit->second)
            if (bid >= 0)
                cache_->free_swa_block(bid);
        seq_swa_blocks_.erase(sit);
        trim_cursor_.erase(seq_id);
    }
}

void KvSwaTables::truncate(int seq_id, int blocks_needed) {
    if (auto sit = seq_swa_blocks_.find(seq_id); sit != seq_swa_blocks_.end()) {
        auto& swa = sit->second;
        while (static_cast<int>(swa.size()) > blocks_needed) {
            if (swa.back() >= 0)
                cache_->free_swa_block(swa.back());
            swa.pop_back();
        }
        if (auto cit = trim_cursor_.find(seq_id); cit != trim_cursor_.end())
            cit->second = std::min(cit->second, blocks_needed);
    }
}

// ─── SWA window snapshots (prefix caching for SWA-sized models) ──────

bool KvSwaTables::enable_snapshots() {
    if (window_ <= 0 || !cache_->swa_enabled())
        return false;
    if (snap_bytes_ > 0)
        return true;  // already enabled
    const int bs = cache_->block_size();
    snap_layers_.clear();
    for (int l = 0; l < cache_->n_layers(); ++l)
        if (cache_->layer_is_swa(l))
            snap_layers_.push_back(l);
    if (snap_layers_.empty())
        return false;
    // Max live blocks per layer at any block-aligned position: the trailing
    // window plus slack, ceil-aligned, plus the partial boundary block.
    snap_win_blocks_ = ((window_ + slack_ + bs - 1) / bs) + 1;
    // Slab layout per dense layer j: [K slots][V slots][K scale][V scale],
    // each region snap_win_blocks_ entries of the layer's byte sizes.
    snap_layer_off_.clear();
    size_t off = 0;
    for (int l : snap_layers_) {
        snap_layer_off_.push_back(off);
        const size_t kvb = cache_->block_bytes(l);
        const size_t scb = cache_->k_scale_ptr(l, 0) ? cache_->scale_block_bytes(l) : 0;
        off += static_cast<size_t>(snap_win_blocks_) * 2 * (kvb + scb);
    }
    snap_bytes_ = off;
    const int cap = static_cast<int>(snap_layers_.size()) * snap_win_blocks_ * 4;
    if (cudaMallocHost(reinterpret_cast<void**>(&h_descs_),
                       static_cast<size_t>(cap) * sizeof(KVCache::CopyDesc)) != cudaSuccess ||
        device_alloc_all(dev_req(d_descs_, static_cast<size_t>(cap) * sizeof(KVCache::CopyDesc))) !=
            cudaSuccess) {
        IMP_LOG_WARN("KVCacheManager: SWA snapshot desc alloc failed — snapshots disabled");
        if (h_descs_) {
            IMP_CUDA_CHECK_LOG(cudaFreeHost(h_descs_));
            h_descs_ = nullptr;
        }
        snap_bytes_ = 0;
        return false;
    }
    desc_cap_ = cap;
    IMP_LOG_INFO("KVCacheManager: SWA snapshots enabled (%zu KiB/snapshot, %d layers x %d blocks)",
                 snap_bytes_ >> 10, static_cast<int>(snap_layers_.size()), snap_win_blocks_);
    return true;
}

int KvSwaTables::first_live_block(int upto_tokens) const {
    const int bs = cache_->block_size();
    const long long dead = static_cast<long long>(upto_tokens) - window_ - slack_;
    return dead > 0 ? static_cast<int>(dead / bs) : 0;
}

bool KvSwaTables::snapshot_copy_(int seq_id, int upto_tokens, void* slab, bool to_slab, cudaStream_t stream) {
    const int bs = cache_->block_size();
    if (upto_tokens <= 0 || upto_tokens % bs != 0)
        return false;
    const int end_b = upto_tokens / bs;
    const int first = first_live_block(upto_tokens);
    const int count = end_b - first;
    if (count <= 0 || count > snap_win_blocks_)
        return false;
    auto it = seq_swa_blocks_.find(seq_id);
    if (it == seq_swa_blocks_.end() || static_cast<int>(it->second.size()) < end_b)
        return false;
    const auto& swa = it->second;
    if (std::exchange(staging_busy_, false))
        IMP_CUDA_CHECK_LOG(cudaEventSynchronize(staging_ev_));
    // Generation-end saves pack at the block-FLOOR of the live context, so the lowest slack
    // blocks may already be trimmed. Restore-time queries at positions >= upto never read
    // below floor((upto - window)/bs); keep one extra boundary block (#963) and zero-fill
    // tolerated holes below that, since a masked position contributes exactly 0 and zeros
    // can never produce NaN scores.
    const int needed_start = std::max(first, ((upto_tokens - window_) / bs) - 1);
    bool zero_filled = false;
    if (to_slab) {
        for (int b = first; b < needed_start; ++b) {
            if (swa[b] < 0) {
                IMP_CUDA_CHECK_LOG(cudaMemsetAsync(slab, 0, snap_bytes_, stream));
                zero_filled = true;
                break;
            }
        }
    }
    int n = 0;
    char* slab_c = static_cast<char*>(slab);
    for (size_t j = 0; j < snap_layers_.size(); ++j) {
        const int l = snap_layers_[j];
        const size_t kvb = cache_->block_bytes(l);
        const size_t scb = cache_->k_scale_ptr(l, 0) ? cache_->scale_block_bytes(l) : 0;
        char* base = slab_c + snap_layer_off_[j];
        char* k_area = base;
        char* v_area = base + (static_cast<size_t>(snap_win_blocks_) * kvb);
        char* ks_area = v_area + (static_cast<size_t>(snap_win_blocks_) * kvb);
        char* vs_area = ks_area + (static_cast<size_t>(snap_win_blocks_) * scb);
        for (int i = 0; i < count; ++i) {
            const int id = swa[first + i];
            if (id < 0) {
                if (to_slab && zero_filled && first + i < needed_start)
                    continue;  // tolerated trimmed slack block — stays zero
                return false;  // hole inside the read-relevant window
            }
            auto put = [&](void* cache_ptr, char* area, size_t bytes) {
                if (!bytes)
                    return;
                KVCache::CopyDesc& d = h_descs_[n++];
                char* slab_ptr = area + (static_cast<size_t>(i) * bytes);
                d.src = to_slab ? cache_ptr : static_cast<void*>(slab_ptr);
                d.dst = to_slab ? static_cast<void*>(slab_ptr) : cache_ptr;
                d.bytes = bytes;
            };
            put(cache_->k_ptr(l, id), k_area, kvb);
            put(cache_->v_ptr(l, id), v_area, kvb);
            if (scb) {
                put(cache_->k_scale_ptr(l, id), ks_area, scb);
                put(cache_->v_scale_ptr(l, id), vs_area, scb);
            }
        }
    }
    if (n == 0 || n > desc_cap_)
        return false;
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d_descs_, h_descs_, static_cast<size_t>(n) * sizeof(KVCache::CopyDesc),
                                       cudaMemcpyHostToDevice, stream));
    KVCache::batched_copy_device(d_descs_, n, stream);
    fence_snapshot(stream);
    return true;
}

void KvSwaTables::fence_snapshot(cudaStream_t stream) {
    if ((staging_ev_.get() || staging_ev_.create()) && cudaEventRecord(staging_ev_, stream) == cudaSuccess) {
        staging_busy_ = true;
        return;
    }
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
    staging_busy_ = false;
}

bool KvSwaTables::snapshot_pack(int seq_id, int upto_tokens, void* slab, cudaStream_t stream) {
    if (snap_bytes_ == 0 || !slab)
        return false;
    return snapshot_copy_(seq_id, upto_tokens, slab, /*to_slab=*/true, stream);
}

bool KvSwaTables::snapshot_restore(int seq_id, int upto_tokens, const void* slab, cudaStream_t stream) {
    if (snap_bytes_ == 0 || !slab)
        return false;
    const int bs = cache_->block_size();
    if (upto_tokens <= 0 || upto_tokens % bs != 0)
        return false;
    const int end_b = upto_tokens / bs;
    auto git = tables_->find(seq_id);
    if (git == tables_->end() || static_cast<int>(git->second.size()) < end_b)
        return false;
    auto& swa = seq_swa_blocks_[seq_id];
    if (swa.size() < git->second.size())
        swa.resize(git->second.size(), -1);
    const int first = first_live_block(upto_tokens);
    std::vector<int> fresh;
    fresh.reserve(static_cast<size_t>(end_b - first));
    for (int b = first; b < end_b; ++b) {
        if (swa[b] >= 0)
            continue;  // already prepared (shouldn't happen on a fresh seq)
        int id = cache_->allocate_swa_block();
        if (id < 0) {
            for (int f : fresh)
                cache_->free_swa_block(f);
            for (int b2 = first; b2 < end_b; ++b2)
                if (std::find(fresh.begin(), fresh.end(), swa[b2]) != fresh.end())
                    swa[b2] = -1;
            IMP_LOG_WARN(
                "KVCacheManager: SWA snapshot restore failed (group exhausted) — "
                "seq %d falls back to full prefill",
                seq_id);
            return false;
        }
        swa[b] = id;
        fresh.push_back(id);
    }
    int& cursor = trim_cursor_[seq_id];
    cursor = std::max(cursor, first);
    if (!snapshot_copy_(seq_id, upto_tokens, const_cast<void*>(slab), /*to_slab=*/false, stream)) {
        for (int b = first; b < end_b; ++b) {
            if (swa[b] >= 0 && std::find(fresh.begin(), fresh.end(), swa[b]) != fresh.end()) {
                cache_->free_swa_block(swa[b]);
                swa[b] = -1;
            }
        }
        return false;
    }
    return true;
}

}  // namespace imp
