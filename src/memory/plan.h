#pragma once

// The planner (MEMORY.md A4). compute_vram_budget() is pure in the functional sense and
// impure in the useful one: its dominant input is a live cudaMemGetInfo reading taken
// after weight upload and before the weight caches are built, ~3.9 GiB too optimistic
// (A1.5), and the cache phases still re-derive their own budgets from live free VRAM
// (#1100). The physical-balloon workaround for the ordering is gone (AUDIT B62, the
// guarantee is a planned floor now), but the live re-derivation it papered over remains.
// plan_memory() has three properties code alone does not:
//   1. Never queries the device: its only capacity input is budget_bytes, so the same
//      config yields a byte-identical plan every boot (ends the free-VRAM-swings-between-
//      identical-boots trap, #1103).
//   2. Pure function of a plain struct: runs in the CPU-only CI lane, no GPU, no Model.
//   3. Fails at load time with an itemised report and the largest levers, never
//      mid-generation.
// Deliberately free of CUDA, Model and EngineConfig; the adapter filling PlanInput from
// those lives in runtime/.

#include "memory/backend.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace imp {

// Shape facts the plan needs. All sizes in bytes, all counts absolute.
struct ModelShape {
    int n_layers = 0;
    int n_kv_layers = 0;     // attention layers only (hybrids have fewer)
    int n_kv_heads = 0;
    int head_dim = 0;
    // Σ device bytes of the uploaded weights, as the loader will place them.
    size_t weight_bytes = 0;
    // Σ device bytes of the pre-dequant weight caches this checkpoint wants
    // (FP16 / FP8 / NVFP4 / SfAtom). Computed by the caller from the same
    // predicate the phases use, so the estimate and the build cannot drift.
    size_t weight_cache_bytes = 0;
    // Mandatory subset of weight_cache_bytes: without it, decode falls off the
    // captured graph path entirely. Never traded away for KV.
    size_t mandatory_cache_bytes = 0;
};

struct FeatureSet {
    bool cuda_graphs = true;
    size_t vision_tower_bytes = 0;      // 0 = no --mmproj
    size_t spec_decode_bytes = 0;       // draft + verify staging, at max k
    size_t ssm_state_bytes = 0;         // batch-shaped, computed by the caller
    size_t recurrent_snapshot_bytes = 0;
    // MTP draft head workspace (head KV slots, batched-feed scratch, carry), 0 = no head armed.
    size_t mtp_workspace_bytes = 0;
    // SWA-aware sizing: sliding-window layers hold a fixed live span instead
    // of full context. 0/0 = feature off.
    int swa_live_tokens = 0;
    int n_swa_layers = 0;
    int swa_shared_tokens = 0;  // charged once per pool (prefill chunk past the burst)
    int swa_planned_seqs = 0;   // sequences whose windows are charged, 0 = max_batch_size
};

struct ConcurrencyLimits {
    int max_batch_size = 1;
    // Sequences the KV pool is sized for, 0 = max_batch_size. Below it when admission is capped under
    // the engine batch (runtime.max_batch_size): rows past admission hold no context.
    int kv_seqs = 0;
    int max_seq_len = 0;
    int kv_block_size = 16;
    // K+V bytes of one block for ONE layer, packing- and scale-aware.
    // Single source: kv_block_bytes_per_layer() in runtime/vram_budget.h.
    size_t kv_block_bytes_per_layer = 0;
    // Per-block metadata sized from the same block count (sparse decode key min/max,
    // KVCache::minmax_block_bytes), 0 when that pool is not built.
    size_t kv_meta_block_bytes_per_layer = 0;
    // Floor: the pool must hold at least this many tokens or long requests are
    // rejected at admission while /v1/models still advertises max_seq_len.
    int min_kv_tokens = 0;
};

// The fixed charge that is not imp's memory and cannot be planned away: what CUDA context growth
// and cuBLASLt claim by the end of the first forward pass, invariant to batch and context
// (A1.5). Carrying it as an explicit, named input is the difference between a plan and a
// guess.
struct LibraryReserve {
    size_t bytes = 0;
    const char* source = "unset";
};

// The charge for a model with no recorded measurement (vram.library_reserve_cache) and no pin
// (vram.library_reserve_mb), per driver model. Native Linux, 2026-12-01, 37 cold starts: 23-87 MiB
// on 6 non-MTP models, 248-404 MiB Flash-Next/Qwen3.8-27B/Inkling-2-Mini, 676-727 MiB Looped-Qwen3.8-27B
// (batch 19 / 20); 896 = max + 169, 3x that 51 MiB spread. WSL2/WDDM: up to 1251 MiB (Inkling-2-Mini,
// 330 native), 1536 kept. Re-measure after a driver or CUDA bump.
constexpr size_t kLibraryReserveNativeBytes = 896ull << 20;
constexpr size_t kLibraryReserveWddmBytes = 1536ull << 20;

constexpr size_t library_reserve_default_bytes(bool wddm) {
    return wddm ? kLibraryReserveWddmBytes : kLibraryReserveNativeBytes;
}

// This host's default: library_reserve_default_bytes(device_under_wddm()).
[[nodiscard]] size_t library_reserve_default_bytes();

struct PlanInput {
    ModelShape model;
    FeatureSet features;
    ConcurrencyLimits limits;
    LibraryReserve library;
    // --vram-budget, or the device total. The plan fits this or fails.
    size_t budget_bytes = 0;
    // CUDA primary context + driver overhead (measured: 1679.6 MiB on this
    // WSL2/WDDM box). Gone before imp allocates anything.
    size_t context_bytes = 0;
    // Executor forward-scratch high-water. From a recorded warmup measurement
    // when available; the caller's conservative estimate otherwise.
    size_t forward_scratch_bytes = 0;
    // Workspaces, cuBLASLt and own-GEMM scratch, graph buffers.
    size_t engine_persistent_bytes = 0;
};

// Window blocks of `seqs` sequences: the live span each, the prefill chunk past it once. Pure.
[[nodiscard]] constexpr int swa_window_blocks(int live_tokens, int shared_tokens, int bs, int seqs) {
    const int shared = shared_tokens > 0 ? ((shared_tokens + bs - 1) / bs) + 1 : 0;
    return ((((live_tokens + bs - 1) / bs) + 1) * seqs) + shared;
}

// Sequences whose windows the plan charges. Pure.
[[nodiscard]] constexpr int swa_charged_seqs(int planned, int batch) {
    return planned > 0 && planned < batch ? planned : batch;
}

struct KvPlan {
    int blocks = 0;
    int blocks_per_seq = 0;
    int swa_blocks = 0;      // charged
    int swa_cap_blocks = 0;  // max_batch_size sequences; past swa_blocks they commit on demand
    size_t bytes = 0;
    size_t meta_bytes = 0;  // blocks * kv_meta_block_bytes_per_layer * global layers
    size_t swa_bytes = 0;
    // True when the pool holds less than the min_kv_tokens floor: requests
    // longer than the pool are rejected at admission. Loud, not silent.
    bool below_floor = false;
};

struct PlanLine {
    const char* name = "";
    RegionTag tag = RegionTag::Other;
    size_t bytes = 0;
};

struct MemoryPlan {
    size_t model_resident = 0;      // weights + the MANDATORY weight caches
    // The rest of the weight-cache demand, granted from the residual after model-resident
    // charges, only above the one-sequence KV floor: it is the tier the engine itself trades
    // away when VRAM is short, so committing it whole made the plan reject configurations
    // that serve fine (AUDIT B69).
    size_t optional_caches = 0;
    size_t engine_persistent = 0;
    size_t forward_scratch = 0;
    KvPlan kv;
    std::vector<PlanLine> pools;  // SWA group, SSM state, recurrent snapshots, ...
    size_t library_reserve = 0;
    size_t context_reserve = 0;

    size_t total() const;
    // Every line item, largest first — the body of the VRAM audit table.
    std::vector<PlanLine> lines() const;
};

struct PlanLever {
    std::string change;   // "runtime.max_seq_len 4096 -> 2048"
    size_t frees = 0;
};

struct PlanFailure {
    size_t requested = 0;
    size_t budget = 0;
    size_t over_by = 0;
    std::vector<PlanLine> lines;
    std::vector<PlanLever> levers;
    // Operator-facing message: the itemisation plus the three largest levers.
    std::string report() const;
};

struct PlanResult {
    bool ok = false;
    MemoryPlan plan;
    PlanFailure failure;
    explicit operator bool() const { return ok; }
};

// Pure. Never touches the device. Deterministic for a given input.
PlanResult plan_memory(const PlanInput& in);

// The largest max_batch_size in [1, in.limits.max_batch_size] the plan accepts,
// shrinking the batch-shaped part of features.ssm_state_bytes by ssm_bytes_per_slot per
// dropped slot (any fixed remainder stays). 0 when not even one slot fits. Pure.
// hold_one_sequence: the global KV pool must also hold one max_seq_len sequence (the auto batch yields to
// context, as vLLM keeps max_model_len; Flint at 32 slots cut 131072 -> 107104).
int plan_fitting_batch(const PlanInput& in, size_t ssm_bytes_per_slot, bool hold_one_sequence = false);

// Context first (vLLM max_model_len auto-fit): when per-slot state keeps one max_seq_len sequence out of the
// pool, the auto batch is 8 slots (fewer if the cap or state allows less; fitted count swung 1..25 on Qwen4).
// 8 = one agent + 4 background agents, eval peak 7; Qwen4 pays 3 % context vs 4. state_fit 0 stays 0. Pure.
inline constexpr int kLongContextAutoBatch = 8;
[[nodiscard]] constexpr int long_context_auto_batch(int state_fit, int max_batch) {
    return state_fit < 1 ? state_fit : std::min({kLongContextAutoBatch, max_batch, state_fit});
}

// With a lazy state pool the batch keeps every slot whose state fits at all: the plan charges the
// long_context_auto_batch() slots, the others are flex slots committed from VRAM the KV pool has not
// grown into (SSMState::ensure_slot). Without a lazy pool the batch is the planned slots. Pure.
struct LongContextSlots {
    int batch = 0;  // max_batch_size
    int flex = 0;   // of those, not charged by the plan
};
[[nodiscard]] constexpr LongContextSlots long_context_slots(int state_fit, int max_batch, bool lazy_pool) {
    const int planned = long_context_auto_batch(state_fit, max_batch);
    if (!lazy_pool || planned < 1)
        return {planned, 0};
    const int batch = std::min(state_fit, max_batch);
    return {batch, batch - planned};
}

}  // namespace imp
