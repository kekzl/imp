// StopAndSnapshot, prefix snapshots: the admission hooks (longest restorable prefix) and the save
// helpers of the hybrid recurrent-state store and the SWA window store.

#include "runtime/stop/stop_and_snapshot.h"
#include "runtime/config.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/recurrent_snapshot_store.h"
#include "memory/ssm_state.h"
#include "runtime/prompt_tail.h"
#include "runtime/request.h"
#include "runtime/snapshot_boundary.h"
#include "core/logging.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <vector>

namespace imp {

StopAndSnapshot::StopAndSnapshot(EngineServices svc) : svc_(svc) {}
StopAndSnapshot::~StopAndSnapshot() = default;

// ─── Recurrent-state snapshots (hybrid prefix caching) ──────────────────
// Dense models reuse prefix KV at block granularity; recurrent (SSM/GDN)
// state is cumulative, so prefill can only skip up to a snapshotted position.
// One snapshot is saved per prefill at the largest block-aligned position
// (step_prefill_one), keyed by the chained KV block hash; the scheduler caps KV block reuse to the longest
// restorable prefix so continuation prefill never rewrites blocks shared with other sequences.

// First admission probe only (KV-full retries probe again). Logs when >= 4096 reusable prefix
// tokens (cached, under the chunk cap) prefill again: the KV survived, the state did not.
static void note_reuse(RecurrentSnapshotStore& store, Request& req, int bs, int restored_tokens, bool on_host,
                       int stale, int cached_blocks, int on_device_blocks) {
    if (req.reuse_probed)
        return;
    req.reuse_probed = true;
    const int unused = std::max(cached_blocks * bs - restored_tokens, 0);
    auto& c = store.reuse();
    if (restored_tokens > 0)
        (on_host ? c.restores_host : c.restores_device).fetch_add(1, std::memory_order_relaxed);
    else if (cached_blocks > 0)
        (stale > 0 ? c.misses_stale : c.misses_absent).fetch_add(1, std::memory_order_relaxed);
    c.unused_tokens.fetch_add(static_cast<uint64_t>(unused), std::memory_order_relaxed);
    if (unused < 4096)
        return;
    IMP_LOG_INFO(
        "RecurrentSnapshot: req %d restores %d of %d cached prefix tokens (%d on device), %d stale "
        "snapshot(s) passed, store %d/%d device + %d/%d host",
        req.id, restored_tokens, cached_blocks * bs, on_device_blocks * bs, stale, store.size(),
        store.capacity(), store.host_size(), store.host_capacity());
}

int StopAndSnapshot::hybrid_prefix_reuse_limit(Request& req, const SnapshotInputs& in) {
    req.recurrent_restore.reset();
    if (req.bypass_prefix_cache)  // #2198 direct: no snapshot restore, no cached-block hold
        return 0;
    RecurrentSnapshotStore* snaps = svc_.recurrent_snapshots.get();
    if (!snaps || !snaps->enabled() || !svc_.ssm_state)
        return 0;
    // Restoring means starting prefill at offset > 0: a chunked continuation.
    if (!in.chunked_prefill)
        return 0;
    // Pictures join only through Request::cache_key_tokens (their content in the keys);
    // unkeyed ones and the engine-global C-API image never match snapshots.
    if (req.vision_unkeyed() || in.vision_input)
        return 0;
    KVCacheManager& kv = *svc_.kv_manager;
    const int bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
    const int total = static_cast<int>(req.input_tokens.size());
    std::vector<size_t> hashes;
    int cached = 0;  // through host-tier blocks too: a snapshot chain may restore them (#2203)
    const int on_device = kv.longest_cached_prefix_blocks(req.key_tokens(), hashes, 0, &cached);
    // The re-prefilled tail is a prompt chunk: >= kMinPromptChunkRows rows (#2560).
    const int cap = prompt_reuse_cap_blocks(total, bs);
    int max_b = std::min(cached, cap);
    kv.release_held_block(req.id);
    // Branch point (#2409): a restore below the device-cached blocks re-forwards them; snapshot
    // their end so the next prompt sharing them restores there. Device only: host-held blocks
    // moved it past a shared prefix that then got no snapshot (8 chats x 31k: cached 16384 -> 0).
    // Floored to the prefill chunk grid: an off-grid split changes greedy output
    // (Qwen3.8-27B-NVFP4, FP16 KV, deterministic: 4/4).
    const int grid = in.prefill_grid;
    const int branch_b = std::min(on_device, cap);
    req.branch_point_tokens = grid > 0 ? (branch_b * bs / grid) * grid : branch_b * bs;
    int stale = 0;  // snapshots found whose length or KV chain no longer pairs
    for (int b = max_b; b >= 1; --b) {
        // Transcript snapshot (unaligned, saved at finish) before the aligned entry: it
        // reaches further into the same block. Its full blocks are the LAST cached ones (the
        // tail block is cached under the transcript key, never as a full-block hash), so only
        // b == max_b can carry one.
        if (b == max_b && transcript_snapshot_active_(in)) {
            const int base = b * bs;
            const auto toks = req.key_tokens();
            for (int m = std::min(bs - 1, total - kMinPromptChunkRows - base); m >= 1; --m) {
                const size_t key = transcript_tail_key(hashes[b - 1],
                                                       toks.subspan(static_cast<size_t>(base), m));
                auto entry = snaps->find(key);
                if (!entry)
                    continue;
                // Unpaired, or its tail block was reclaimed (the state alone cannot restore).
                if (entry->n_tokens != base + m || !kv.chain_intact(entry->kv_chain) ||
                    kv.hold_cached_block(key, req.id) < 0) {
                    ++stale;
                    continue;
                }
                note_reuse(*snaps, req, bs, base + m, entry->on_host, stale, max_b, on_device);
                req.recurrent_restore = std::move(entry);
                return b;
            }
        }
        auto entry = snaps->find(hashes[b - 1]);
        // The state pairs only with the KV its forward attended to; a chain rebound by another
        // forward would mix two forwards (#2174): prefill from further back instead.
        if (entry && entry->n_tokens == b * bs && kv.chain_intact(entry->kv_chain)) {
            note_reuse(*snaps, req, bs, b * bs, entry->on_host, stale, max_b, on_device);
            req.recurrent_restore = std::move(entry);
            return b;
        }
        stale += entry ? 1 : 0;
    }
    note_reuse(*snaps, req, bs, 0, false, stale, max_b, on_device);
    IMP_LOG_DEBUG("RecurrentSnapshot: no restorable prefix for req %d (%d/%d blocks cached, %d tokens)",
                  req.id, cached, total / bs, total);
    return 0;
}

// A stored snapshot for key at n tokens whose KV chain is still bound (#2174).
static bool snapshot_still_paired(RecurrentSnapshotStore& store, const KVCacheManager& kv, size_t key,
                                  int n_tokens) {
    auto entry = store.find(key);
    return entry && entry->n_tokens == n_tokens && kv.chain_intact(entry->kv_chain);
}

bool StopAndSnapshot::transcript_snapshot_active_(const SnapshotInputs& in) const {
    const RecurrentSnapshotStore* snaps = svc_.recurrent_snapshots.get();
    if (!snaps || !snaps->enabled() || !svc_.ssm_state)
        return false;
    if (!in.chunked_prefill)
        return false;
    return true;
}

void StopAndSnapshot::maybe_save_transcript_snapshot(const Request& req, std::span<const int32_t> forwarded,
                                                     cudaStream_t stream, const SnapshotInputs& in) {
    if (!transcript_snapshot_active_(in))
        return;
    if (req.recurrent_slab_ahead)  // slab holds rows past the transcript (spec_hybrid_slab_at_row)
        return;
    if (req.vision_unkeyed() || in.vision_input)
        return;
    RecurrentSnapshotStore& snaps = *svc_.recurrent_snapshots;
    KVCacheManager& kv = *svc_.kv_manager;
    const int bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
    const int n = static_cast<int>(forwarded.size());
    // No kSnapshotMinPromptTokens floor here: that floor prices the prefill SPLIT a
    // prompt-boundary snapshot costs, and a finish-time save splits nothing (0.1-2 ms).
    // Short chats are the common case: a 73-token prompt + 174-token reply re-prefilled
    // its whole 247-token transcript on turn 2 (cached 0) under the 256 floor.
    if (n < bs)
        return;
    const size_t key = transcript_snapshot_key(forwarded, bs);
    if (key == 0 || snapshot_still_paired(snaps, kv, key, n))
        return;  // same transcript already stored (e.g. restored at exactly this position)
    auto it = svc_.recurrent_slot_of.find(req.id);
    if (it == svc_.recurrent_slot_of.end())
        return;
    // Bind this sequence's blocks, the tail block under the transcript key, to their hashes
    // so the snapshot restores with the KV it was computed against (#2174).
    auto chain = kv.adopt_chain(req.id, forwarded, n / bs, req.prefix_salt, n % bs != 0 ? key : 0);
    if (chain.empty())
        return;
    snaps.erase(key);
    const auto t0 = std::chrono::steady_clock::now();
    if (!snaps.save(key, n, svc_.ssm_state->seq_base(it->second), stream, nullptr, std::move(chain)))
        return;
    // The recurrent_slot row of release_request_tables_ runs right after and the next tenant's prefill writes
    // the slot on another stream: the copy must be complete before this returns.
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
    IMP_LOG_DEBUG("RecurrentSnapshot: saved %d-token transcript state for req %d (%d/%d slots) in %.1f ms", n,
                  req.id, snaps.size(), snaps.capacity(),
                  std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

// Key of the prompt-boundary snapshot: the chained hash of the prompt's first snap_end / bs blocks.
static size_t prompt_snapshot_key(const Request& req, int snap_end, int bs) {
    size_t key = 0;
    for (int b = 0; b < snap_end / bs; ++b) {
        key = KVCacheManager::compute_block_hash(req.key_tokens().subspan(static_cast<size_t>(b) * bs, bs),
                                                 key);
    }
    return key;
}

std::shared_ptr<RecurrentSnapshotEntry> StopAndSnapshot::stage_recurrent_snapshot(const Request& req,
                                                                                  int snap_end,
                                                                                  cudaStream_t stream) {
    RecurrentSnapshotStore* snaps = svc_.recurrent_snapshots.get();
    if (snap_end <= 0 || !snaps || !snaps->enabled() || req.embedding_request || !req.score_token_ids.empty())
        return nullptr;
    const int bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
    if (snapshot_still_paired(*snaps, *svc_.kv_manager, prompt_snapshot_key(req, snap_end, bs), snap_end))
        return nullptr;  // the split path protects it, as before
    auto staged = snaps->stage(stream);
    // Zero first: alignment padding no kernel writes reads 0, as in a reset slot (34-80 MiB, ~50 us).
    if (staged && cudaMemsetAsync(staged->data, 0, snaps->entry_bytes(), stream) != cudaSuccess)
        return nullptr;
    return staged;
}

void StopAndSnapshot::commit_staged_recurrent_snapshot(const Request& req, int snap_end,
                                                       std::shared_ptr<RecurrentSnapshotEntry> staged,
                                                       cudaStream_t stream) {
    RecurrentSnapshotStore* snaps = svc_.recurrent_snapshots.get();
    if (!staged || !snaps)
        return;
    KVCacheManager& kv = *svc_.kv_manager;
    const int bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
    const size_t key = prompt_snapshot_key(req, snap_end, bs);
    if (snapshot_still_paired(*snaps, kv, key, snap_end)) {
        snaps->protect(req.id, key);
        return;
    }
    // Same binding as maybe_save_recurrent_snapshot (#2174).
    auto chain = kv.adopt_chain(req.id, req.key_tokens(), snap_end / bs, req.prefix_salt, 0);
    if (chain.empty())
        return;
    snaps->erase(key);
    // The forward wrote the slab on `stream`; a restore on another stream may read it next.
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
    if (snaps->commit_staged(std::move(staged), key, snap_end, std::move(chain))) {
        snaps->protect(req.id, key);
        IMP_LOG_DEBUG("RecurrentSnapshot: saved %d-token state for req %d in the prefill pass (%d/%d slots)",
                      snap_end, req.id, snaps->size(), snaps->capacity());
    }
}

void StopAndSnapshot::maybe_save_recurrent_snapshot(const Request& req, int snap_end, cudaStream_t stream) {
    RecurrentSnapshotStore* snaps = svc_.recurrent_snapshots.get();
    if (!snaps || !snaps->enabled() || !svc_.ssm_state || snap_end <= 0)
        return;
    KVCacheManager& kv = *svc_.kv_manager;
    const int bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
    const size_t key = prompt_snapshot_key(req, snap_end, bs);
    if (snapshot_still_paired(*snaps, kv, key, snap_end)) {
        snaps->protect(req.id, key);
        return;  // identical prefix already snapshotted (e.g. it was just restored)
    }
    auto it = svc_.recurrent_slot_of.find(req.id);
    if (it == svc_.recurrent_slot_of.end())
        return;
    // Bind this sequence's blocks to their hashes: the resend then reuses exactly the KV
    // this state was computed against, not an earlier forward's copy (#2174).
    auto chain = kv.adopt_chain(req.id, req.key_tokens(), snap_end / bs, req.prefix_salt, 0);
    if (chain.empty())
        return;
    snaps->erase(key);
    const auto t0 = std::chrono::steady_clock::now();
    if (snaps->save(key, snap_end, svc_.ssm_state->seq_base(it->second), stream, nullptr, std::move(chain))) {
        snaps->protect(req.id, key);
        // The copy must complete before anything else mutates the slot: later
        // prefill chunks are ordered on this stream, but the first DECODE step
        // may run on a different stream (green contexts). One sync per prefill.
        IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
        // The wall time sits inside the TTFT (between the prefill chunks):
        // the D2D save plus everything queued ahead of it on the stream.
        IMP_LOG_DEBUG(
            "RecurrentSnapshot: saved %d-token state for req %d (%d/%d slots) in %.1f ms", snap_end, req.id,
            snaps->size(), snaps->capacity(),
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
}

// ─── SWA window snapshots (prefix caching under SWA sizing) ─────────────
// Same admission/save pattern as the hybrid pair above, but the restorable
// state is the packed windowed-layer KV (trailing window at the reuse
// boundary) instead of a recurrent slab. Hybrid models are excluded from SWA sizing, so at most one of the
// two snapshot stores is live.

int StopAndSnapshot::swa_prefix_reuse_limit(Request& req, const SnapshotInputs& in) {
    req.swa_restore.reset();
    if (req.bypass_prefix_cache)  // #2198 direct: no SWA window restore
        return 0;
    if (!swa_snapshots_ || !swa_snapshots_->enabled())
        return 0;
    // Restoring means starting prefill at offset > 0: a chunked continuation.
    if (!in.chunked_prefill)
        return 0;
    if (req.vision_unkeyed() || in.vision_input)
        return 0;
    const int bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
    const int total = static_cast<int>(req.input_tokens.size());
    std::vector<size_t> hashes;
    int cached = svc_.kv_manager->longest_cached_prefix_blocks(req.key_tokens(), hashes);
    // The re-prefilled tail is a prompt chunk: >= kMinPromptChunkRows rows (#2562).
    int max_b = std::min(cached, prompt_reuse_cap_blocks(total, bs));
    for (int b = max_b; b >= 1; --b) {
        auto entry = swa_snapshots_->find(hashes[b - 1]);
        if (entry && entry->n_tokens == b * bs) {
            req.swa_restore = std::move(entry);
            return b;
        }
    }
    return 0;
}

int StopAndSnapshot::snapshot_end(const Request& req, int offset, const SnapshotInputs& in) const {
    const RecurrentSnapshotStore* snaps = svc_.recurrent_snapshots.get();
    const bool hybrid = svc_.ssm_state != nullptr;
    // Hybrid: the recurrent store must be live; otherwise the SWA store.
    if (hybrid ? !(snaps && snaps->enabled()) : !(swa_snapshots_ && swa_snapshots_->enabled()))
        return 0;
    if (!in.chunked_prefill)
        return 0;
    if (req.vision_unkeyed() || in.vision_input)
        return 0;
    const int bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
    // Hint only for the hybrid store: the SWA saver snapshots at the prompt's block floor, not snap_end.
    // >= kMinPromptChunkRows rows after the snapshot, the chunk a restore re-prefills (#2560, #2562).
    return next_snapshot_boundary(static_cast<int>(req.input_tokens.size()), bs, kSnapshotMinPromptTokens,
                                  hybrid ? (req.snapshot_hint_tokens > 0 ? req.snapshot_hint_tokens
                                                                         : req.branch_point_tokens)
                                         : 0,
                                  offset, kMinPromptChunkRows);
}

// Core save: snapshots the seq's live window at the block-floor of `tokens`.
// Called at the prefill snapshot boundary (tokens = prompt) and at request
// finish (prompt + generated-minus-final, same span finish_request_release_ uses): the finish save lets the
// NEXT agent turn reuse the whole transcript.
void StopAndSnapshot::maybe_save_swa_snapshot_span(int seq_id, std::span<const int32_t> tokens,
                                                   cudaStream_t stream, bool hard_sync, int tail_rows) {
    if (!swa_snapshots_ || !swa_snapshots_->enabled() || !swa_snap_slab_)
        return;
    const int bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
    // One block short of the length, not the plain block floor: the restore
    // caps at (total-1)/bs blocks (a restore must leave a token to forward)
    // AND requires entry->n_tokens == b*bs, so a snapshot at the full aligned length could never match (same
    // defect the hybrid path had, snapshot_boundary.h). tail_rows: kMinPromptChunkRows at the prefill
    // boundary (snapshot_end, #2562); 1 at finish, where the ring may no longer hold the window 33 rows
    // back.
    const int snap_end = snapshot_boundary(static_cast<int>(tokens.size()), bs, /*min_tokens=*/0, tail_rows);
    if (snap_end <= 0)
        return;
    size_t key = 0;
    for (int b = 0; b < snap_end / bs; ++b) {
        key = KVCacheManager::compute_block_hash(tokens.subspan(static_cast<size_t>(b) * bs, bs), key);
    }
    if (swa_snapshots_->contains(key))
        return;  // identical prefix already snapshotted (e.g. it was just restored)
    const auto t0 = std::chrono::steady_clock::now();
    if (!svc_.kv_manager->swa().snapshot_pack(seq_id, snap_end, swa_snap_slab_.get(), stream))
        return;  // read-relevant window not fully resident
    if (swa_snapshots_->save(key, snap_end, swa_snap_slab_.get(), stream)) {
        const auto t1 = std::chrono::steady_clock::now();
        // Sync policy:
        //  - prefill-boundary save (hard_sync=false): NO sync needed. SWA blocks
        //    are private to this sequence; later writers (this request's own
        //    chunks/decode) are stream-ordered or gated by host causality (the
        //    host reads the first sampled token via a D2H enqueued after the pack).
        //  - finish save (hard_sync=true): free_sequence recycles the window
        //    blocks right after return, and another request already in decode
        //    can write them on ANOTHER stream with no ordering against the pack, so this needs a sync.
        if (hard_sync)
            IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
        const auto t2 = std::chrono::steady_clock::now();
        // Permanent telemetry (ms/verify precedent): one line per save, rare
        // (<= 2 per request) and the only way to attribute warm-TTFT cost
        // between the enqueue half and the sync half.
        IMP_LOG_INFO(
            "SwaSnapshot: saved %d-token window for seq %d (%d/%d slots, "
            "enqueue %.2f ms + sync %.2f ms)",
            snap_end, seq_id, swa_snapshots_->size(), swa_snapshots_->capacity(),
            std::chrono::duration<double, std::milli>(t1 - t0).count(),
            std::chrono::duration<double, std::milli>(t2 - t1).count());
    }
}

}  // namespace imp
