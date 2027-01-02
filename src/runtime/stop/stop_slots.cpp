// StopAndSnapshot, recurrent (SSM/GDN) state slots: the allocator (acquire, admission gate, the
// post-warmup trim) and fill_recurrent_state, which binds a request's slot to the forward and
// restores a prefix snapshot into it on a cache hit.

#include "runtime/stop/stop_and_snapshot.h"
#include "exec/inference_state.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/plan.h"
#include "memory/recurrent_snapshot_store.h"
#include "memory/ssm_state.h"
#include "runtime/request.h"
#include "runtime/scheduler.h"
#include "core/logging.h"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace imp {

// Recurrent state-slot allocator. One slot per concurrent sequence; slots must
// be UNIQUE among live sequences (the recurrent state is the sequence memory).
// The free list is sized lazily from the state capacity (== max_batch_size).
int StopAndSnapshot::acquire_recurrent_slot_(int req_id) {
    SSMState* ssm = svc_.ssm_state.get();
    RecurrentSlotMap& slot_of = svc_.recurrent_slot_of;
    const int cap = ssm ? ssm->max_sequences() : 0;
    if (cap <= 0)
        return 0;
    auto it = slot_of.find(req_id);
    if (it != slot_of.end())
        return it->second;  // already holds a slot (multi-chunk prefill)
    if (!recurrent_slots_initialized_) {
        free_recurrent_slots_.clear();
        for (int s = cap - 1; s >= 0; --s)
            free_recurrent_slots_.push_back(s);
        recurrent_slots_initialized_ = true;
    }
    int slot;
    if (!free_recurrent_slots_.empty()) {
        slot = free_recurrent_slots_.back();
        free_recurrent_slots_.pop_back();
    } else {
        // Should not happen: the scheduler caps concurrency at capacity. Fall
        // back to the legacy aliasing scheme rather than crash.
        slot = req_id % cap;
        IMP_LOG_WARN("recurrent slot pool exhausted (cap=%d) — falling back to id%%cap for req %d", cap,
                     req_id);
    }
    // The admission gate committed this slot already on the scheduled path;
    // this is the catch for every other path (imp-cli, the aliasing fallback
    // above). A slab that is not there cannot be handed to a kernel.
    if (!ssm->ensure_slot(slot)) {
        if (!slot_of.contains(req_id))
            free_recurrent_slots_.push_back(slot);
        throw std::runtime_error("recurrent state slot " + std::to_string(slot) +
                                 " could not be committed: the card cannot spare it above the allocator "
                                 "headroom (vram.lazy_commit=false to allocate every slot at load)");
    }
    slot_of[req_id] = slot;
    return slot;
}

void StopAndSnapshot::trim_recurrent_slots_after_warmup() {
    RecurrentSnapshotStore* snaps = svc_.recurrent_snapshots.get();
    SSMState* ssm = svc_.ssm_state.get();
    // The prewarm prompts are synthetic: their snapshots serve no request, their pinned slabs go back.
    if (const int n = snaps ? snaps->release_host_tier() : 0; n > 0)
        IMP_LOG_INFO("recurrent snapshots: %d host slab(s) of the warmup released (%.0f MiB pinned)", n,
                     static_cast<double>(n) * static_cast<double>(snaps->entry_bytes()) / 1048576.0);
    if (!ssm || !ssm->lazy())
        return;
    // The slot the next request pops stays committed: with every slot handed back, a lazy upload
    // (the Qwen3-VL tower, ~1 GB at the first image) could take the pages and no request was ever
    // admitted again, text included (Qwen3.6-35B-A3B on a card with ~2 GB desktop baseline).
    const int keep = free_recurrent_slots_.empty() ? 0 : free_recurrent_slots_.back();
    int trimmed = 0, held = 0;
    for (int s = 0; s < ssm->max_sequences(); ++s) {
        if (s == keep && ssm->slot_committed(s)) {
            ++held;
            continue;
        }
        bool free_slot = true;
        for (const auto& [req, slot] : svc_.recurrent_slot_of)
            if (slot == s) {
                free_slot = false;
                break;
            }
        if (!free_slot) {
            ++held;
            continue;
        }
        if (ssm->slot_committed(s) && ssm->decommit_slot(s))
            ++trimmed;
    }
    if (!ssm->slot_committed(keep) && !ssm->ensure_slot(keep))
        IMP_LOG_WARN(
            "SSM state: the first serving slot (%d) could not be committed after warmup; the first "
            "request will retry it at admission",
            keep);
    IMP_LOG_INFO("SSM state: %d slot(s) decommitted after warmup (%d still held), %.0f MiB committed",
                 trimmed, held, ssm->committed_bytes() / (1024.0 * 1024.0));
}

bool StopAndSnapshot::recurrent_slot_admissible(const Scheduler& sched) {
    SSMState* ssm = svc_.ssm_state.get();
    const int cap = ssm ? ssm->max_sequences() : 0;
    if (cap <= 0 || !ssm->lazy())
        return true;
    if (!recurrent_slots_initialized_) {
        free_recurrent_slots_.clear();
        for (int s = cap - 1; s >= 0; --s)
            free_recurrent_slots_.push_back(s);
        recurrent_slots_initialized_ = true;
    }
    // Admitted requests take their slot later, at prefill: one scheduling round admits several
    // before any pops. Committing back() for each passed them all on the one committed slot and
    // the second acquire threw inside step(), failing the whole batch (Qwen3.6-35B-A3B, 60 of 68
    // concurrent requests internal_error). The request asking now pops after those already waiting.
    int waiting = 0;
    for (const int id : sched.active_ids())
        if (!svc_.recurrent_slot_of.contains(id))
            ++waiting;
    const int pos = static_cast<int>(free_recurrent_slots_.size()) - 1 - waiting;
    if (pos < 0)
        return true;  // max_batch_size holds the line, not this gate
    // acquire_recurrent_slot_ pops from the back: commit the slot this request will get. A free
    // slot that is still committed goes first, so a flex commit is asked for only when none is.
    int& slot = free_recurrent_slots_[static_cast<size_t>(pos)];
    if (!ssm->slot_committed(slot))
        for (int i = 0; i < pos; ++i)
            if (ssm->slot_committed(free_recurrent_slots_[static_cast<size_t>(i)])) {
                std::swap(slot, free_recurrent_slots_[static_cast<size_t>(i)]);
                break;
            }
    // A flex commit leaves the K/V gather free that KV growth leaves (KVPoolGrowth::keep_beside).
    const size_t keep = svc_.kv_cache ? svc_.kv_cache->growth().kept_beside() : 0;
    return ssm->ensure_slot(slot, /*allow_flex=*/!sched.kv_starved(), keep);
}

FlexReclaim StopAndSnapshot::reclaim_flex_slots(const Scheduler& sched) {
    SSMState* ssm = svc_.ssm_state.get();
    if (!ssm || ssm->flex_committed() == 0)
        return {};
    // Admitted requests pop the last `waiting` entries at prefill: those stay committed.
    int waiting = 0;
    for (const int id : sched.active_ids())
        if (!svc_.recurrent_slot_of.contains(id))
            ++waiting;
    const int n = static_cast<int>(free_recurrent_slots_.size()) - waiting;
    int freed = 0;
    for (int i = 0; i < n && ssm->flex_committed() > 0; ++i) {
        const int s = free_recurrent_slots_[static_cast<size_t>(i)];
        if (!ssm->slot_committed(s))
            continue;
        // A finished request's snapshot copy may still read the slab on a stream.
        if (freed == 0)
            IMP_CUDA_CHECK_LOG(cudaDeviceSynchronize());
        if (ssm->decommit_slot(s))
            ++freed;
    }
    if (freed > 0)
        IMP_LOG_INFO("SSM state: %d flex slot(s) handed back, %d still running, %.0f MiB committed", freed,
                     ssm->flex_committed(), ssm->committed_bytes() / (1024.0 * 1024.0));
    return {.freed = freed, .held = ssm->flex_committed()};
}

bool StopAndSnapshot::arm_window_slots(Scheduler& sched, int live_tokens) {
    const KVCache& kvc = *svc_.kv_manager->kv_cache();
    if (!svc_.kv_manager->swa().sizing_enabled())
        return false;
    if (kvc.growth().window_blocks() >= kvc.swa_total_blocks())
        return true;  // every window is backed already
    const int bs = kvc.block_size();
    const int one = swa_window_blocks(live_tokens, 0, bs, 1);
    svc_.kv_manager->swa().set_slot_blocks(one,
                                           swa_window_blocks(live_tokens, svc_.rt.swa_shared_tokens, bs, 1) -
                                               one);
    sched.set_admission_gate([this, &sched] {
        return svc_.kv_manager->admit_window_slot(static_cast<int>(sched.active_ids().size()),
                                                  !sched.kv_starved());
    });
    sched.set_flex_reclaim([this, &sched]() -> FlexReclaim {
        KvSwaTables& swa = svc_.kv_manager->swa();
        swa.note_running(static_cast<int>(sched.active_ids().size()) + 1);  // and the one being seated
        const int freed = swa.reclaim();
        const KVPoolGrowth& g = svc_.kv_manager->kv_cache()->growth();
        return {.freed = freed, .held = g.window_blocks() > g.window_start() ? 1 : 0};
    });
    return true;
}

int StopAndSnapshot::recurrent_slot(int req_id) const {
    auto it = svc_.recurrent_slot_of.find(req_id);
    return (it != svc_.recurrent_slot_of.end()) ? it->second : -1;
}

int StopAndSnapshot::decode_slot(int req_id) const {
    const auto it = svc_.recurrent_slot_of.find(req_id);
    if (it != svc_.recurrent_slot_of.end())
        return it->second;
    const int cap = svc_.ssm_state ? svc_.ssm_state->max_sequences() : 0;
    return cap > 0 ? req_id % cap : 0;
}

bool StopAndSnapshot::fill_recurrent_state(const Request& req, InferenceState& state, bool reset,
                                           cudaStream_t stream) {
    state.ple_hist_in = req.input_tokens.data();
    state.ple_hist_in_n = static_cast<int>(req.input_tokens.size());
    state.ple_hist_out = req.output_tokens.data();
    state.ple_hist_out_n = static_cast<int>(req.output_tokens.size());
    SSMState* ssm = svc_.ssm_state.get();
    if (!ssm)
        return true;
    int slot;
    if (reset) {
        slot = acquire_recurrent_slot_(req.id);  // fresh slot for a new sequence
    } else {
        const RecurrentSlotMap& slot_of = svc_.recurrent_slot_of;
        auto it = slot_of.find(req.id);
        // Decode / later prefill chunks reuse the slot acquired at offset==0. No entry with a
        // pool (cap > 0) is a lifecycle bug: `req.id % cap` would bind another sequence's state.
        if (it == slot_of.end() && ssm->max_sequences() > 0)
            throw std::runtime_error("recurrent state: req " + std::to_string(req.id) +
                                     " runs a decode or later prefill chunk without a slot");
        slot = (it != slot_of.end()) ? it->second : 0;
    }
    state.ssm_state = ssm;
    state.ssm_seq_id = slot;
    if (reset) {
        // Prefix-cache hit with a matching recurrent snapshot: restore the
        // state at exactly req.cached_tokens instead of zeroing, so prefill
        // continues from the snapshot boundary. All snapshot copies run on the prefill stream, so
        // save/restore/recycle ordering is the stream order.
        RecurrentSnapshotStore* snaps = svc_.recurrent_snapshots.get();
        if (req.recurrent_restore && req.recurrent_restore->data && snaps &&
            snaps->entry_bytes() == ssm->per_seq_bytes()) {
            // Transcript snapshot (unaligned): its partial tail block comes with the
            // state, cloned into this request's own block before the chunk appends to it.
            const int bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
            const int n = req.recurrent_restore->n_tokens;
            if (n % bs != 0 && !svc_.kv_manager->clone_held_block(req.id, n / bs, stream)) {
                IMP_LOG_ERROR(
                    "RecurrentSnapshot: tail block of the %d-token transcript restore for req %d is gone", n,
                    req.id);
                return false;
            }
            // cudaMemcpyDefault: the entry is a device slab or, from the
            // store's host tier, pinned host memory (H2D on the stream).
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(ssm->seq_base(slot), req.recurrent_restore->data,
                                               ssm->per_seq_bytes(), cudaMemcpyDefault, stream));
            IMP_LOG_DEBUG("RecurrentSnapshot: restored %d-token state for req %d (slot %d, %s)",
                          req.recurrent_restore->n_tokens, req.id, slot,
                          req.recurrent_restore->on_host ? "host tier" : "device");
        } else {
            ssm->reset_sequence(slot, stream);
        }
    }
    return true;
}

}  // namespace imp
