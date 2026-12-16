#pragma once

// KV pool pressure (B-172 step 8a, docs/archive/plans/2026-12-02-engine-split.md): the >90 % StreamingLLM
// valve, the middle-block eviction and the KV swap to pinned host (#2486). Held by value in Engine;
// reads engine state through EngineServices, never an Engine*. The valve returns its graph decision
// (Engine::kv_valve_check_ demotes or promotes); a failed swap-out goes back to Engine's cancel.

#include "runtime/engine_services.h"

#include <atomic>
#include <cstdint>

namespace imp {

struct Request;
class Scheduler;

class KvPressure {
public:
    // Counters read by the metrics snapshot (imp_kv_swaps_total, imp_streaming_kv_auto_enables_total).
    struct Counters {
        std::atomic<uint64_t> swaps_out{0};
        std::atomic<uint64_t> auto_enables{0};
        std::atomic<uint64_t> evicted_blocks{0};
    };

    // What the valve did to StreamingLLM: Engine demotes graphs on Armed, promotes them on Lifted.
    enum class ValveAction { None, Armed, Lifted };

    // rt: the valve writes streaming_kv and streaming_kv_window; config: sinks and threshold. Both are
    // Engine members, bound in its member initializer.
    KvPressure(EngineServices svc, EngineRuntimeState& rt, const EngineConfig& config)
        : svc_(svc), rt_(rt), config_(config) {}
    KvPressure(const KvPressure&) = delete;
    KvPressure& operator=(const KvPressure&) = delete;

    const Counters& counters() const noexcept { return counters_; }

    // ── Valve (kv_pressure_valve.cpp) ────────────────────────────────
    // Arms StreamingLLM on a pool >90 % full (growing a growable pool first), or lifts the auto-arm
    // once a fifth is free and nothing was evicted. auto_demoted: graphs are off for that reason.
    [[nodiscard]] ValveAction valve_check(Scheduler& sched, bool auto_demoted);
    // Frees middle blocks past the threshold while StreamingLLM is on; returns the blocks freed.
    int streaming_evict(Request& req, int kv_bs);

    // ── Swap (kv_pressure_swap.cpp) ──────────────────────────────────
    // out = KV to pinned host + SWAPPED, in = blocks back; false = nothing changed.
    // wire: scheduler hook + admission mode. valve: never while swap answers.
    [[nodiscard]] bool swap_supported() const;
    void wire(Scheduler* sched);
    [[nodiscard]] bool swap_out(Request& req);
    [[nodiscard]] bool swap_in(Request& req);

private:
    [[nodiscard]] bool valve_armed(int free_blocks, int reclaimable, int pool_total, int unmet,
                                   int live) const;

    EngineServices svc_;
    EngineRuntimeState& rt_;
    const EngineConfig& config_;
    Counters counters_;
};

}  // namespace imp
