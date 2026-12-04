#pragma once

// Why CUDA graphs are off for this engine (architecture audit, finding F-14).
//
// `rt_.cuda_graphs` (EngineRuntimeState) is a mutable bool that eight sites across four
// translation units can turn off; the decision sites stay where their inputs
// are (two of the seven init-time ones do not exist at a common resolver
// time: expert-offload is decided during weight upload, the pinned-buffer
// demotion follows a warmup allocation failure). What is centralised is the
// *answer*: every site calls GraphGate::demote(reason) (Engine::graphs_), which records
// the first reason, logs uniformly, and makes it readable afterwards.
//
// Dependency-free (no CUDA, no RuntimeConfig) so the CPU test
// lane can cover the enum-name binding without a GPU.

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace imp {

enum class GraphDemotionReason {
    None,  // graphs still enabled

    // ── init-time ────────────────────────────────────────────────────
    ConfigNever,                 // runtime.cuda_graphs = "never"
    CalibrationActive,           // the collector allocates on first sight of a weight
    StreamingKvConfigured,       // block table mutates per decode step
    ExpertsOnHost,               // MoE host-offload; captured decode would replay stale pointers
    PinnedSampleBufUnavailable,  // pinned host buffer allocation failed at warmup
    MoeDecodeCacheIncomplete,    // a device-resident MoE layer has no NVFP4 decode cache (legacy path is not
                                 // graph-safe)
    LayerOffload,  // --gpu-layers: per-layer event waits on the transfer stream are not capturable
    // INKLING2 runs its own forward (exec/inkling_forward.h): no captured decode lane.
    InklingOwnForward,

    // ── mid-run ──────────────────────────────────────────────────────
    // A mid-run demotion, not an init property: kept distinct so it can't be
    // confused with a model that was never eligible, and because it is the
    // one reason GraphGate::promote can reverse (kv_pressure_repromotes_graphs).
    StreamingKvKvPressure,  // KV cache >90% full → StreamingLLM auto-enabled
};

// Every enumerator has a name; a new reason that forgets one prints "?" and the
// unit test fails rather than the summary line quietly degrading.
const char* graph_demotion_reason_name(GraphDemotionReason r);

// True for the reasons that are decided while requests are already running.
[[nodiscard]] bool graph_demotion_is_mid_run(GraphDemotionReason r);

// State step of GraphGate::demote: the first reason sticks (it describes the model,
// a later one could not take effect). Returns false when graphs were already off.
[[nodiscard]] inline bool demote_graphs_step(bool& graphs_on, GraphDemotionReason& recorded,
                                             GraphDemotionReason reason) {
    if (!graphs_on)
        return false;
    graphs_on = false;
    recorded = reason;
    return true;
}

// The one answer site for "are CUDA graphs off, and why" (F-14): writes the engine's
// rt_.cuda_graphs, keeps the first reason, lifts only the mid-run one (C-3). Engine thread only;
// repromotions() is the /metrics counter.
class GraphGate {
public:
    explicit GraphGate(bool& cuda_graphs) noexcept : on_(cuda_graphs) {}
    // Turns graphs off if still on, records the reason, logs it once. Idempotent once off.
    void demote(GraphDemotionReason reason);
    // Lifts a mid-run demotion; an init-time reason stays.
    void promote();
    [[nodiscard]] GraphDemotionReason reason() const noexcept { return reason_; }
    [[nodiscard]] uint64_t repromotions() const noexcept {
        return repromotions_.load(std::memory_order_relaxed);
    }

private:
    bool& on_;
    GraphDemotionReason reason_ = GraphDemotionReason::None;
    std::atomic<uint64_t> repromotions_{0};
};

// --gpu-layers N >= 0 creates the LayerOffloadManager, whose ensure_layer waits on transfer-stream
// events and remaps pointers per forward: no capture may run (Reason LayerOffload).
[[nodiscard]] inline bool layer_offload_blocks_graphs(int gpu_layers) { return gpu_layers >= 0; }

// The valve looks this many tokens ahead per sequence, not to max_tokens: a
// worst-case max_tokens evicted a 118k prompt whose reply stopped at 206 tokens.
// Covers a graph burst between two checks (kDecodeBurst, 128 tokens).
inline constexpr int kKvValveHorizonTokens = 512;

// Blocks one live sequence still needs for its next min(remaining, horizon)
// tokens beyond the `held` table entries; the last sampled token never reaches KV.
inline int kv_unmet_blocks(int ctx_len, int remaining, int held, int block_size) {
    const int ahead = std::min(remaining, kKvValveHorizonTokens);
    if (ahead <= 0 || block_size <= 0)
        return 0;
    return std::max(0, ((ctx_len + ahead - 1 + block_size - 1) / block_size) - held);
}

// The mid-run trigger, as arithmetic the CPU lane can pin (AUDIT_ARCH_2026
// C-4): counts the pool exhausted when free + reclaimable prefix-cache
// blocks fall under a tenth of it. Free-list-alone false-fired at a third
// reclaimable, costing 2387 -> 1443 tok/s (#1879). `unmet` = sum of
// kv_unmet_blocks over the live sequences: while the supply covers it plus 1 %
// of the pool, eviction would only drop context (a 112k prompt on a 123k pool
// lost 108400 tokens and answered wrong).
[[nodiscard]] inline bool kv_pressure_demotes_graphs(int free_blocks, int reclaimable_blocks, int pool_total, int unmet) {
    const int supply = free_blocks + reclaimable_blocks;
    return pool_total > 0 && supply < pool_total / 10 && unmet > 0 && supply < unmet + (pool_total / 100);
}

// The way back (C-3): lifted when a fifth of the pool is free again
// (hysteresis against flapping at the 10 % line), only while no LIVE sequence
// carries an evicted window (its -1 sentinels would be read by a replayed
// graph, #948 class). A finished sequence takes its sentinels with it: a
// process-lifetime count kept StreamingLLM armed for every later request.
[[nodiscard]] inline bool kv_pressure_repromotes_graphs(int free_blocks, int reclaimable_blocks, int pool_total,
                                          int live_evicted_seqs) {
    return live_evicted_seqs == 0 && pool_total > 0 && free_blocks + reclaimable_blocks >= pool_total / 5;
}

// Caps a bounded async-loop burst's step count against the tokens it has
// (`prepare_graph_loop`: max_tokens left, capped by reserved KV blocks). A
// wider cap made the parked runner refuse rearm on a request's last burst
// (ceiling = initial_context + max_tokens, e.g. 76 + 8 > 83) or let a
// KV-starved burst decode past its reserved blocks. 0 = unbounded (the loop
// runs to max_steps).
inline int burst_launch_step_limit(int step_limit, int remaining) {
    if (step_limit <= 0 || remaining <= 0)
        return step_limit;
    return step_limit < remaining ? step_limit : remaining;
}

}  // namespace imp
