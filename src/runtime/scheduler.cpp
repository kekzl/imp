#include "runtime/scheduler.h"
#include "runtime/cfg_guidance.h"
#include "runtime/graph_eligibility.h"
#include "runtime/prompt_tail.h"
#include "memory/kv_cache_manager.h"
#include "memory/kv_cache.h"
#include "memory/recurrent_snapshot_store.h"
#include "core/logging.h"
#include "runtime/request.h"
#include <algorithm>
#include <chrono>
#include <ranges>

namespace imp {

namespace {
// Grow-ahead: a step the worker committed counts for this round's admission.
void kv_adopt_grown(KVCacheManager* m) {
    if (m)
        (void)m->kv_cache()->growth().adopt_grown();
}
// After the round's reservations, before its forward: the next growth step commits while the GPU
// runs, not in the next request's queue time.
void kv_grow_ahead_tick(KVCacheManager* m) {
    if (m)
        m->kv_cache()->growth().grow_ahead_tick();
}
}  // namespace

Scheduler::Scheduler(int max_batch_size) : max_batch_size_(max_batch_size) {}

void Scheduler::add_request(std::shared_ptr<Request> req) {
    req->enqueued_round = round_;
    pending_.push_back(std::move(req));
    pending_dirty_ = true;
}

void Scheduler::schedule(std::vector<std::shared_ptr<Request>>& prefill_batch,
                         std::vector<std::shared_ptr<Request>>& decode_batch) {
    prefill_batch.clear();
    decode_batch.clear();

    // 1. Remove finished/cancelled requests from active_ AND pending_: a request
    // cancelled while queued must not be promoted (the promotion would overwrite
    // CANCELLED with PREFILLING and run a full generation for a gone client) (#1633).
    const auto is_done = [](const std::shared_ptr<Request>& r) {
        return r->status == RequestStatus::FINISHED || r->status == RequestStatus::CANCELLED;
    };
    record_finished_();
    std::erase_if(active_, is_done);
    std::erase_if(pending_, is_done);

    // 2. Sort pending: priority (Request::priority, default 0) is primary and
    // dominates STRICTLY (aging never lets a class overtake another, caller owns
    // cross-class starvation, #1634).
    // Within a class: shortest-first, aged (kAgingRounds) requests sort ahead of
    // unaged peers to bound starvation under sustained short traffic; ties break
    // by enqueue order among the aged, else by length.
    // Re-sorts every round, not only on pending_dirty_: the aging bucket changes
    // with time, not with arrivals.
    ++round_;
    const uint64_t now = round_;
    if (pending_dirty_ || !pending_.empty()) {
        std::ranges::sort(pending_, [now](const std::shared_ptr<Request>& a,
                                          const std::shared_ptr<Request>& b) {
            if (a->priority != b->priority)
                return a->priority < b->priority;
            const bool a_aged = now - a->enqueued_round >= static_cast<uint64_t>(kAgingRounds);
            const bool b_aged = now - b->enqueued_round >= static_cast<uint64_t>(kAgingRounds);
            if (a_aged != b_aged)
                return a_aged;  // waited long enough beats short
            if (a_aged)
                return a->enqueued_round < b->enqueued_round;  // among the aged, oldest first
            return a->input_tokens.size() < b->input_tokens.size();
        });
        pending_dirty_ = false;
    }

    // 3. Promote pending requests to prefill (up to max_batch_size_ budget). A swapped request
    // comes back first and holds the queue: new admissions would take the blocks it waits for.
    kv_adopt_grown(kv_manager_);
    flex_round_begin_();
    const bool swap_waits = swap_in_waiting_();
    if (!swap_waits) {
        auto it = pending_.begin();
        while (it != pending_.end() && static_cast<int>(active_.size()) < max_batch_size_) {
            auto& req = *it;
            // Aging's allocator half: nothing behind an aged head is admitted in a
            // round it could not get blocks in (AUDIT_ARCH_2026 C-2), else shorter
            // requests starve it on a pool that's nearly but never quite full. Only
            // the aged head holds the queue; infeasible still cancels, unaged still yields to what fits.
            const bool aged = now - req->enqueued_round >= static_cast<uint64_t>(kAgingRounds);

            // A guidance pair is admitted in two rounds: its owner's seat stays free meanwhile.
            if (!cfg_seat_free(active_, *req, max_batch_size_)) {
                if (aged)
                    break;
                ++it;
                continue;
            }
            // Before any KV is taken: a seat the engine cannot back right now
            // (lazy recurrent slot) ends the round for everyone behind too.
            if (admission_gate_ && !admission_gate_()) {
                // Held, not cancelled, while anything could still hand a slab back: a
                // finishing request, the post-warmup trim, a shrinking KV pool. But an
                // AGED request with nothing running has watched all of that happen and
                // still gets no slab, so the next round asks the same question forever
                // while the engine logs "SSM state: slot N not committed" per attempt.
                // Same verdict as the KV-capacity path below: cancel, do not hold.
                if (aged && cfg_nothing_runs(active_) && !cfg_parked_shadow(active_)) {
                    IMP_LOG_ERROR(
                        "Scheduler: request %d cannot be admitted - the recurrent state slab "
                        "cannot be committed above the allocator headroom and no other request "
                        "holds one. Give the process more VRAM (lower moe.expert_cache_budget_pct "
                        "or runtime.max_seq_len) or set vram.lazy_commit=false.",
                        req->id);
                    req->status = RequestStatus::CANCELLED;
                    req->cancel_reason = CancelReason::RecurrentCapacity;
                    it = pending_.erase(it);
                    continue;
                }
                break;
            }

            // Memory-aware check: estimate KV blocks needed for this request
            if (kv_manager_) {
                int ctx_len = req->context_len();
                const int bs = kv_manager_->kv_cache()->block_size();
                int blocks_needed = (ctx_len + bs - 1) / bs;

                // Admit on prompt + generation, not prompt alone (#1635): context_len() is
                // NOW, so an all-fits batch can still run the pool dry mid-generation.
                // Clamped to the pool: a cache too small for prompt+max_tokens (16-block
                // floor) degrades to prompt-only admission instead of queuing forever.
                const int rows = cfg_reserved_rows(*req);
                const int decode_blocks = rows * (((reserve_decode_tokens(*req) + bs - 1) / bs) + 1);
                const int pool_blocks = kv_manager_->kv_cache()->total_blocks();
                int admit_blocks = std::min(blocks_needed + decode_blocks,
                                            std::max(blocks_needed, pool_blocks));

                // Aggregate-pressure growth: the pool grows toward its ceiling here
                // because the ceiling IS the post-weight residual already clamped at
                // init (vram_budget), so growing up to it competes with nothing. Coarse steps, same as the decode-side trigger.
                if (!kv_manager_->can_allocate(admit_blocks)) {
                    auto* kvc = kv_manager_->kv_cache();
                    const int total_now = kvc->total_blocks();
                    if (kvc->ceiling_blocks() > total_now)
                        kvc->growth().try_grow_to(total_now + std::max(admit_blocks, total_now / 4));
                }
                release_idle_pins_if_blocked_(blocks_needed);
                // The clamp above still asks for the WHOLE pool; with nothing running no block comes back,
                // so a prompt that fits admits on the prompt alone instead of queueing forever.
                if (cfg_nothing_runs(active_) && !kv_manager_->can_allocate(admit_blocks) &&
                    kv_manager_->can_allocate(blocks_needed))
                    admit_blocks = blocks_needed;
                const int flex_held = flex_reclaim_for_(admit_blocks);
                if (!kv_manager_->can_allocate(admit_blocks)) {
                    // If the request needs more blocks than the KV cache can ever
                    // hold, no eviction frees enough: leaving it in pending_ busy-loops
                    // the worker forever, so cancel up front instead of a 30s timeout.
                    int cap = kv_manager_->kv_cache()->total_blocks();
                    // Grows here only when the pool cannot hold the request AT ALL (a
                    // clamped startup, unfixable by waiting); ordinary contention among
                    // fitting requests still queues. This is the deliberate exception to
                    // invariant I2 (no driver calls during serving): bounded by the init ceiling, logged when it fires.
                    if (blocks_needed > cap) {
                        // Grow for the whole request, not just its prompt: context_len()
                        // is NOW, so growing to exactly that leaves zero decode headroom
                        // and cancels anyway, one block short, after paying for the growth.
                        cap = kv_manager_->kv_cache()->growth().try_grow_to_now(blocks_needed +
                                                                                decode_blocks);
                    }
                    if (kv_cancel_now_(*req, blocks_needed, cap, flex_held)) {
                        IMP_LOG_ERROR(
                            "Scheduler: request %d needs %d KV blocks but cache capacity is %d "
                            "(ctx_len=%d, block_size=%d) — cancelling (KV cache too small for prompt)",
                            req->id, blocks_needed, cap, ctx_len, bs);
                        req->status = RequestStatus::CANCELLED;
                        // Actionable, unlike every other cancellation: the
                        // caller can shorten the prompt or give the process
                        // more VRAM. Surfaces as IMP_ERROR_CAPACITY / HTTP 503.
                        req->cancel_reason = CancelReason::KvCapacity;
                        it = pending_.erase(it);
                        continue;
                    }
                    // Otherwise: not enough memory right now. An aged head
                    // keeps the queue; anyone else lets smaller requests by.
                    if (aged)
                        break;
                    ++it;
                    continue;
                }
                if (!take_prompt_blocks_(*req, blocks_needed)) {
                    if (aged)
                        break;
                    ++it;
                    continue;
                }
                // The next grow-ahead step covers a request this size.
                kv_manager_->kv_cache()->growth().note_admitted(admit_blocks);
            }

            hold_decode_reservation_(*req);

            auto r = *it;
            it = pending_.erase(it);
            r->status = RequestStatus::PREFILLING;
            r->t_scheduled = std::chrono::steady_clock::now();
            prefill_batch.push_back(r);
            active_.push_back(r);
        }
        flex_round_end_(it == pending_.end());
    }
    yield_parked_shadow_(swap_waits, now);

    // 3. Re-schedule incomplete PREFILLING requests (chunked prefill), skipping
    //    ones already in prefill_batch. `>= 0`, not `> 0` (#1643): a request
    //    promoted but not served this tick still has offset 0, and `> 0` dropped it
    //    here forever, holding KV with no batch. already_queued avoids double-adding.
    for (auto& req : active_) {
        if (req->status == RequestStatus::PREFILLING && req->prefill_offset >= 0 &&
            req->prefill_offset < static_cast<int>(req->input_tokens.size())) {
            bool already_queued = false;
            for (const auto& pf : prefill_batch) {
                if (pf.get() == req.get()) {
                    already_queued = true;
                    break;
                }
            }
            if (!already_queued) {
                prefill_batch.push_back(req);
            }
        }
    }

    // 4. All active decoding requests go to the decode batch
    for (auto& req : active_) {
        if (req->status == RequestStatus::DECODING) {
            decode_batch.push_back(req);
        }
    }

    // 5. grow-ahead
    if (kv_manager_)
        kv_manager_->swa().note_running(static_cast<int>(active_.size()));
    kv_grow_ahead_tick(kv_manager_);
}

void Scheduler::flex_round_begin_() {
    starved_now_ = false;
    if (flex_reclaim_ && active_.empty())
        (void)flex_reclaim_();
}

// The prompt's KV blocks, through the prefix cache where the request allows it (sets the prefill offset).
// False = the pool is short and req holds nothing.
bool Scheduler::take_prompt_blocks_(Request& req, int blocks_needed) {
    const int bs = kv_manager_->kv_cache()->block_size();
    // Reserve blocks, using prefix caching when enabled. An image request
    // participates only through its content hash (every image token shares
    // one id, so two different pictures would otherwise share a prefix); no
    // hash means excluded, degrading to "no reuse" rather than "the previous picture".
    const bool cacheable = req.prefix_reuse_allowed();
    if (kv_manager_->prefix_caching_enabled() && cacheable) {
        // Hybrid models cap reuse at the recurrent-snapshot
        // boundary (and attach the snapshot to the request).
        int max_reuse = prefix_reuse_limit_ ? prefix_reuse_limit_(req) : -1;
        const bool snapshot_cap = max_reuse >= 0;
        // Attention-only: leave >= kMinPromptChunkRows rows to re-prefill,
        // blocks past the cap are allocated fresh, never rewritten shared.
        if (!snapshot_cap)
            max_reuse = prompt_reuse_cap_blocks(static_cast<int>(req.input_tokens.size()), bs);
        int reused = kv_manager_->allocate_blocks_with_prefix(req.id, req.key_tokens(), max_reuse,
                                                              req.prefix_salt,
                                                              restore_chain_of(req.recurrent_restore));
        if (reused < 0) {
            return false;
        }
        if (snapshot_cap && reused != max_reuse) {
            // Defensive: the snapshot boundary was probed moments ago, so this
            // should not happen. Restore position no longer matches the reused
            // KV prefix: release everything (a full prefill must not rewrite shared blocks) and fall back to
            // plain allocation.
            IMP_LOG_WARN(
                "Scheduler: hybrid prefix reuse mismatch (reused=%d, snapshot=%d "
                "blocks) — full prefill for req %d",
                reused, max_reuse, req.id);
            req.recurrent_restore.reset();
            kv_manager_->free_sequence(req.id);
            if (!kv_manager_->allocate_blocks(req.id, blocks_needed)) {
                return false;
            }
            reused = 0;
        }
        // Skip prefill for tokens covered by reused blocks.
        if (reused > 0) {
            int skip = reused * bs;
            int total = static_cast<int>(req.input_tokens.size());
            if (skip >= total)
                skip = (total / bs) * bs;
            if (skip >= total)
                // Full prefix hit: still forward the last token (model needs
                // logits for the next position). Re-prefill rewrites KV at
                // total-1, possibly in a SHARED (ref>=2) block with no
                // copy-on-write (F-A10); safe only because a prefix hit requires
                // byte-identical tokens+positions and quantizing identical FP16
                // is deterministic. A future input-dependent re-quant needs COW here first.
                skip = total - 1;
            // A transcript snapshot ends inside the block after the reused
            // ones: continue there, the engine clones its tail block.
            if (req.recurrent_restore) {
                const int n = req.recurrent_restore->n_tokens;
                if (n > skip && n < total && n / bs == reused)
                    skip = n;
            }
            req.prefill_offset = skip;
            // Reporting: usage prompt_tokens_details / Anthropic
            // cache_read_input_tokens read this off the request.
            req.cached_tokens = skip;
        }
    } else {
        if (!kv_manager_->allocate_blocks(req.id, blocks_needed)) {
            return false;
        }
    }
    return true;
}

// Short of blocks: free flex recurrent slots go back first and the pool grows into what they held.
// Returns the flex slots still committed (running sequences).
int Scheduler::flex_reclaim_for_(int admit_blocks) {
    if (!flex_reclaim_ || kv_manager_->can_allocate(admit_blocks))
        return 0;
    starved_now_ = true;
    const FlexReclaim r = flex_reclaim_();
    auto* kvc = kv_manager_->kv_cache();
    if (r.freed > 0 && kvc->ceiling_blocks() > kvc->total_blocks())
        kvc->growth().try_grow_to_now(kvc->total_blocks() + admit_blocks);
    return r.held;
}

// kv_starved_ for the next round: set by a request left short, kept when the round ended (gate, aged
// head, full batch) before every pending request was asked again.
void Scheduler::flex_round_end_(bool all_asked) { kv_starved_ = starved_now_ || (kv_starved_ && !all_asked); }

// True = the prompt cannot be held: over the grown pool and over its ceiling, or still short after
// kKvGrowWaitMs. Under the ceiling free VRAM is short now, not for good: the request stays pending (the
// growth is retried every round); logged once per request.
bool Scheduler::kv_cancel_now_(Request& req, int blocks_needed, int cap, int flex_held) const {
    if (blocks_needed <= cap)
        return false;
    const int ceiling = kv_manager_->kv_cache()->ceiling_blocks();
    if (!kv_short_wait(blocks_needed, cap, ceiling, 0))
        return true;
    // Running flex slots hold VRAM the pool is entitled to: they drain (no new one is committed while
    // this request waits), so the wait has an end and the window does not apply.
    if (flex_held > 0)
        return false;
    const auto now = std::chrono::steady_clock::now();
    if (req.kv_short_since == std::chrono::steady_clock::time_point{}) {
        req.kv_short_since = now;
        IMP_LOG_INFO(
            "Scheduler: request %d needs %d KV blocks, %d grown of a %d-block ceiling: waiting up to %d ms "
            "for free VRAM",
            req.id, blocks_needed, cap, ceiling, kKvGrowWaitMs);
    }
    const auto waited =
        std::chrono::duration_cast<std::chrono::milliseconds>(now - req.kv_short_since).count();
    return !kv_short_wait(blocks_needed, cap, ceiling, waited);
}

// A pin is an eviction hint, not a reservation: on an idle pool only the session TTL freed it, so a
// fitting 209k-token prompt waited 600 s per turn (Flash-Next, 13843 blocks, 1018 pinned).
void Scheduler::release_idle_pins_if_blocked_(int blocks_needed) {
    if (cfg_nothing_runs(active_) && !kv_manager_->can_allocate(blocks_needed) &&
        blocks_needed <= kv_manager_->kv_cache()->total_blocks())
        (void)kv_manager_->release_idle_pins();
}

// Only parked shadows are left and what waits does not fit beside them: one gives its blocks back, its
// owner runs unguided.
void Scheduler::yield_parked_shadow_(bool swap_waits, uint64_t now) const {
    const bool aged = std::ranges::any_of(pending_, [now](const auto& r) {
        return now - r->enqueued_round >= static_cast<uint64_t>(kAgingRounds);
    });
    if ((!swap_waits && !aged) || !cfg_nothing_runs(active_))
        return;
    if (const Request* shadow = cfg_parked_shadow(active_); shadow && !shadow->cfg->yield) {
        IMP_LOG_WARN("cfg: shadow req %d yields, no other request can run beside its KV blocks", shadow->id);
        shadow->cfg->yield = true;
    }
}

bool Scheduler::has_pending() const { return !pending_.empty(); }

int Scheduler::active_count() const { return static_cast<int>(active_.size()); }
int Scheduler::pending_count() const { return static_cast<int>(pending_.size()); }
std::shared_ptr<Request> Scheduler::find(int id) const {
    for (const auto& r : active_)
        if (r->id == id)
            return r;
    for (const auto& r : pending_)
        if (r->id == id)
            return r;
    return nullptr;
}

std::vector<int> Scheduler::active_ids() const {
    std::vector<int> ids;
    ids.reserve(active_.size());
    // Finished/cancelled requests linger in active_ until the next schedule() erases them; they
    // released their slot and are not waiting for one.
    for (const auto& r : active_)
        if (r->status != RequestStatus::FINISHED && r->status != RequestStatus::CANCELLED)
            ids.push_back(r->id);
    return ids;
}
void Scheduler::record_finished_() {
    for (const auto& r : active_)
        if (r->status == RequestStatus::FINISHED)
            decode_estimate_.record(static_cast<int>(r->output_tokens.size()));
}

void Scheduler::hold_decode_reservation_(const Request& req) {
    if (!kv_manager_ || cfg_reserved_rows(req) == 0)
        return;
    if (cfg_reserved_rows(req) == 2)
        reserve_decode_(*req.cfg->shadow);
    reserve_decode_(req);
}

void Scheduler::reserve_decode_(const Request& req) {
    // Hold the promise, do not just test it: without this the next request is admitted against
    // blocks this one has not written yet (#1635). Decays as blocks are appended, dropped by
    // free_sequence().
    const int bs = kv_manager_->kv_cache()->block_size();
    const int prompt_blocks = (req.context_len() + bs - 1) / bs;
    const int decode_blocks = ((reserve_decode_tokens(req) + bs - 1) / bs) + 1;
    const int pool_blocks = kv_manager_->kv_cache()->total_blocks();
    kv_manager_->set_decode_reservation(req.id, std::min(prompt_blocks + decode_blocks,
                                                         std::max(prompt_blocks, pool_blocks)));
}

int Scheduler::reserve_decode_tokens(const Request& r) const {
    return admission_decode_tokens(admission_decode_mode_, planning_max_tokens(r), decode_estimate_);
}

int Scheduler::swapped_count() const {
    return static_cast<int>(
        std::ranges::count_if(active_, [](const auto& r) { return r->status == RequestStatus::SWAPPED; }));
}

bool Scheduler::kv_growth_awaited(const Request& r, std::chrono::steady_clock::time_point now) {
    return r.kv_short_since != std::chrono::steady_clock::time_point{} &&
           now - r.kv_short_since < std::chrono::milliseconds(kKvGrowWaitMs);
}

// Nothing runs that could free blocks: idle pins would hold the swapped request (and the queue behind it)
// until the session TTL, cache_control pins for good.
bool Scheduler::swap_in_without_pins_(Request& r) {
    return cfg_nothing_runs(active_) && kv_manager_->release_idle_pins() > 0 && swap_in_(r);
}

bool Scheduler::swap_in_waiting_() {
    bool waiting = false;
    for (auto& r : active_) {
        if (r->status != RequestStatus::SWAPPED)
            continue;
        // FIFO in admission order: nothing jumps an older swapped request.
        if (waiting || !swap_in_ || !kv_manager_ || !(swap_in_(*r) || swap_in_without_pins_(*r))) {
            waiting = true;
            continue;
        }
        r->status = RequestStatus::DECODING;
        // Same promise as admission, for what is left of the expected length.
        const int bs = kv_manager_->kv_cache()->block_size();
        const int left = std::max(1, reserve_decode_tokens(*r) - static_cast<int>(r->output_tokens.size()));
        kv_manager_->set_decode_reservation(r->id, ((r->context_len() + left + bs - 1) / bs) + 1);
    }
    return waiting;
}

int Scheduler::active_evicted_count() const {
    return static_cast<int>(std::ranges::count_if(active_, [](const auto& r) {
        return r->status != RequestStatus::FINISHED && r->status != RequestStatus::CANCELLED &&
               r->evicted_kv_tokens > 0;
    }));
}
int Scheduler::active_unmet_kv_blocks() const {
    if (!kv_manager_)
        return 0;
    const int bs = kv_manager_->kv_cache()->block_size();
    int unmet = 0;
    for (const auto& r : active_) {
        if (r->status == RequestStatus::FINISHED || r->status == RequestStatus::CANCELLED ||
            r->status == RequestStatus::SWAPPED)
            continue;
        unmet += kv_unmet_blocks(r->context_len(),
                                 planning_max_tokens(*r) - static_cast<int>(r->output_tokens.size()),
                                 static_cast<int>(kv_manager_->block_table(r->id).size()), bs);
    }
    return unmet;
}

}  // namespace imp
