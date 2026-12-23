#pragma once

#include "runtime/decode_length_estimate.h"
#include "runtime/flex_reclaim.h"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <vector>
#include <deque>
#include <functional>
#include <memory>

namespace imp {

class KVCacheManager;  // forward declare
struct Request;        // runtime/request.h

class Scheduler {
public:
    explicit Scheduler(int max_batch_size = 32);
    ~Scheduler() = default;

    void add_request(std::shared_ptr<Request> req);

    // Rounds a request may be passed over before it sorts ahead of shorter
    // ones. See the sort in schedule() for why this exists (#1634).
    static constexpr int kAgingRounds = 32;
    // A prompt the pool ceiling holds but free VRAM does not (warmup scratch, a model swap's lazy reserves):
    // admission retries the growth this long before cancelling (familiar on Flint after a swap: 5096 of 8000
    // blocks two seconds after load, 7985 a minute later).
    static constexpr int kKvGrowWaitMs = 10000;
    // The rule behind it: wait while the prompt is over the grown pool, under its ceiling, inside the window.
    [[nodiscard]] static constexpr bool kv_short_wait(int blocks_needed, int cap, int ceiling,
                                                      long long waited_ms) {
        return blocks_needed > cap && blocks_needed <= ceiling && waited_ms < kKvGrowWaitMs;
    }

    // True while a request left short by kv_short_wait may still get its blocks from a growing pool.
    [[nodiscard]] static bool kv_growth_awaited(const Request& r, std::chrono::steady_clock::time_point now);

    // Schedule next batch: returns requests for prefill and decode
    void schedule(std::vector<std::shared_ptr<Request>>& prefill_batch,
                  std::vector<std::shared_ptr<Request>>& decode_batch);

    [[nodiscard]] bool has_pending() const;
    [[nodiscard]] int active_count() const;
    [[nodiscard]] int pending_count() const;  // admitted, not yet in a batch
    // Ids of the admitted requests still running (engine thread only, like schedule()).
    [[nodiscard]] std::vector<int> active_ids() const;
    // The request queued or running under id, nullptr = none (engine thread only). Finished and
    // cancelled ones linger until the next schedule(): the caller checks the status.
    [[nodiscard]] std::shared_ptr<Request> find(int id) const;
    // Live sequences whose KV StreamingLLM evicted (engine thread only, like schedule()).
    [[nodiscard]] int active_evicted_count() const;
    // Sum of kv_unmet_blocks (graph_eligibility.h) over the live sequences (engine thread only).
    [[nodiscard]] int active_unmet_kv_blocks() const;

    // Memory-aware scheduling: set KV cache manager to check budget
    void set_kv_manager(KVCacheManager* mgr) { kv_manager_ = mgr; }
    // Lower the admission cap after construction (the memory plan clamps
    // max_batch_size once the post-weight budget is known). Never raises it.
    void clamp_max_batch_size(int n) { max_batch_size_ = std::min(max_batch_size_, std::max(1, n)); }

    // Hybrid (SSM/GDN) prefix caching: cap on reusable prefix blocks. The
    // engine's hook finds the longest recurrent-state snapshot matching the
    // prompt and returns its block boundary (0 = no restorable prefix, since skipping prefill without matching state would decode from zero). Unset (dense models) = unlimited reuse.
    using PrefixReuseLimitFn = std::function<int(Request&)>;
    void set_prefix_reuse_limit(PrefixReuseLimitFn fn) { prefix_reuse_limit_ = std::move(fn); }
    // Asked before a pending request takes KV blocks: can the engine seat one
    // more sequence now? False ends this round's admission (shared resource,
    // nothing behind could be seated either); retried next round. Lazy SSM slab answers with a slot commit (docs/internals/MEMORY.md).
    using AdmissionGateFn = std::function<bool()>;
    void set_admission_gate(AdmissionGateFn fn) { admission_gate_ = std::move(fn); }
    // Flex recurrent slots (SSMState): hands the free ones back to the device, called with nothing running
    // and when a request cannot get its KV blocks. kv_starved(): the last admission round left one short;
    // the gate commits no flex slot then, so the running ones drain and the pool can grow (context first).
    using FlexReclaim = imp::FlexReclaim;
    using FlexReclaimFn = std::function<FlexReclaim()>;
    void set_flex_reclaim(FlexReclaimFn fn) { flex_reclaim_ = std::move(fn); }
    [[nodiscard]] bool kv_starved() const { return kv_starved_; }

    // #2486: decode tokens reserved per admitted request (admission_decode_tokens: -1 =
    // max_tokens, 0 = DecodeLengthEstimate, > 0 fixed). The engine passes -1 unless it can swap.
    void set_admission_decode_mode(int mode) { admission_decode_mode_ = mode; }
    // Brings a SWAPPED request's KV back (engine thread). True = it holds its blocks again.
    using SwapInFn = std::function<bool(Request&)>;
    void set_swap_in(SwapInFn fn) { swap_in_ = std::move(fn); }
    [[nodiscard]] int reserve_decode_tokens(const Request& r) const;
    [[nodiscard]] const DecodeLengthEstimate& decode_estimate() const { return decode_estimate_; }
    [[nodiscard]] int swapped_count() const;

private:
    [[nodiscard]] bool kv_cancel_now_(Request& req, int blocks_needed, int cap, int flex_held) const;
    // Idle pool, prompt fits the pool but not the allocatable blocks: release idle pins.
    void release_idle_pins_if_blocked_(int blocks_needed);
    void yield_parked_shadow_(bool swap_waits, uint64_t now) const;
    // Swap SWAPPED requests back in, oldest first; true while one still waits.
    [[nodiscard]] bool swap_in_waiting_();
    [[nodiscard]] bool swap_in_without_pins_(Request& r);
    void flex_round_begin_();
    [[nodiscard]] int flex_reclaim_for_(int admit_blocks);
    void flex_round_end_(bool all_asked);
    // Feeds FINISHED output lengths into decode_estimate_ (before schedule() erases them).
    void record_finished_();
    // Admission's decode promise for req (#1635), held until its blocks are written.
    void hold_decode_reservation_(const Request& req);
    void reserve_decode_(const Request& req);
    [[nodiscard]] bool take_prompt_blocks_(Request& req, int blocks_needed);

    int max_batch_size_;
    bool pending_dirty_ = false;
    uint64_t round_ = 0;  // schedule() invocations, the clock the aging uses
    std::deque<std::shared_ptr<Request>> pending_;
    std::vector<std::shared_ptr<Request>> active_;
    KVCacheManager* kv_manager_ = nullptr;  // optional, for memory-aware scheduling
    PrefixReuseLimitFn prefix_reuse_limit_;  // optional, hybrid snapshot boundary
    AdmissionGateFn admission_gate_;         // optional, lazy recurrent-slot commit
    FlexReclaimFn flex_reclaim_;             // optional, flex recurrent slots
    bool kv_starved_ = false;                // a request waited for KV blocks in the last admission round
    bool starved_now_ = false;               // the same, for the round in progress
    SwapInFn swap_in_;                       // optional, KV swap-in (#2486)
    int admission_decode_mode_ = -1;
    DecodeLengthEstimate decode_estimate_;
};

}  // namespace imp
