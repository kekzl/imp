#include "memory/plan.h"

#include "core/device_info.h"

#include <algorithm>
#include <format>

namespace imp {

namespace {

constexpr double kMiB = 1024.0 * 1024.0;

size_t mib(size_t bytes) { return bytes / (size_t{1024} * 1024); }

void push(std::vector<PlanLine>& v, const char* name, RegionTag tag, size_t bytes) {
    if (bytes > 0)
        v.push_back(PlanLine{name, tag, bytes});
}

std::string fmt_lever(const char* key, long long from, long long to) {
    return std::format("{} {} -> {}", key, from, to);
}

// SWA group: per-slot live span x batch, plus the shared chunk once. 0 = feature off.
int swa_group_blocks(const FeatureSet& f, int n_kv_layers, int bs, int batch) {
    if (f.swa_live_tokens <= 0 || f.n_swa_layers <= 0 || f.n_swa_layers > n_kv_layers)
        return 0;
    return swa_window_blocks(f.swa_live_tokens, f.swa_shared_tokens, bs, batch);
}

// What one slot less gives back: nothing when slots past the charged ones commit on demand.
size_t swa_slot_bytes(const KvPlan& kv, int batch) {
    return kv.swa_cap_blocks == kv.swa_blocks ? kv.swa_bytes / static_cast<size_t>(batch) : 0;
}

// Sequences the KV pool is sized for: kv_seqs (admitted) when set, never above the engine batch.
int kv_pool_seqs(const ConcurrencyLimits& l, int batch) {
    return l.kv_seqs > 0 ? std::min(batch, l.kv_seqs) : batch;
}

}  // namespace

size_t library_reserve_default_bytes() { return library_reserve_default_bytes(device_under_wddm()); }

size_t MemoryPlan::total() const {
    size_t sum = context_reserve + library_reserve + model_resident + optional_caches + engine_persistent +
                 forward_scratch + kv.bytes + kv.meta_bytes + kv.swa_bytes;
    for (const auto& p : pools)
        sum += p.bytes;
    return sum;
}

std::vector<PlanLine> MemoryPlan::lines() const {
    std::vector<PlanLine> v;
    push(v, "model weights + mandatory caches", RegionTag::ModelResident, model_resident);
    push(v, "optional weight caches", RegionTag::ModelResident, optional_caches);
    push(v, "KV pool", RegionTag::KvBlockPool, kv.bytes);
    push(v, "KV pool (SWA group)", RegionTag::SwaBlockPool, kv.swa_bytes);
    push(v, "KV key min/max metadata", RegionTag::KvBlockPool, kv.meta_bytes);
    push(v, "engine-persistent", RegionTag::EnginePersistent, engine_persistent);
    push(v, "forward scratch", RegionTag::ForwardScratch, forward_scratch);
    for (const auto& p : pools)
        push(v, p.name, p.tag, p.bytes);
    push(v, "CUDA context + driver", RegionTag::Other, context_reserve);
    // "charged": the constant, an imp.conf pin or a cached measurement; the plan cannot tell (#2347).
    push(v, "library reserve (charged)", RegionTag::Other, library_reserve);
    std::stable_sort(v.begin(), v.end(),
                     [](const PlanLine& a, const PlanLine& b) { return a.bytes > b.bytes; });
    return v;
}

std::string PlanFailure::report() const {
    // std::format, not snprintf into a fixed buffer: a plan line name long
    // enough to overrun 256 bytes used to be silently truncated, and this
    // report is what a user reads when the engine refuses to start.
    std::string out = std::format("Cannot fit this configuration in the {} MiB budget.\n\n", mib(budget));
    out += std::format("  {:<36} {:>10}\n", "requested", "MiB");
    for (const auto& l : lines)
        out += std::format("    {:<34} {:>10.0f}\n", l.name, l.bytes / kMiB);
    out += std::format("    {:<34} {:>10}\n", "", "-----");
    out += std::format("    {:<34} {:>10.0f}   over by {:.0f} MiB\n\n", "total", requested / kMiB,
                       over_by / kMiB);

    if (!levers.empty()) {
        out += "  the largest levers\n";
        for (const auto& lv : levers)
            out += std::format("    {:<38} frees {:>6.0f} MiB\n", lv.change, lv.frees / kMiB);
    }
    return out;
}

PlanResult plan_memory(const PlanInput& in) {
    PlanResult res;
    MemoryPlan& p = res.plan;

    const int bs = in.limits.kv_block_size > 0 ? in.limits.kv_block_size : 16;
    const int batch = std::max(1, in.limits.max_batch_size);
    const int kv_batch = kv_pool_seqs(in.limits, batch);
    const int seq = std::max(0, in.limits.max_seq_len);

    // Fixed charges, subtracted before anything is distributed. Order matters: these are
    // not negotiable, and in the old code were either invisible (library reserve) or
    // re-derived per phase from a live free-VRAM reading (everything else).
    p.context_reserve = in.context_bytes;
    p.library_reserve = in.library.bytes;

    // Model-resident: the mandatory cache subset is never traded; the rest of the cache
    // demand is a preference, charged in step 5. Committing weight_cache_bytes whole used to
    // make the plan reject configurations the engine serves fine, naming its own largest
    // lever as something it wouldn't actually keep. A charge the plan would itself drop
    // under pressure is not a commitment (AUDIT B69).
    const size_t mandatory_caches =
        std::min(in.model.mandatory_cache_bytes, in.model.weight_cache_bytes);
    const size_t optional_cache_demand = in.model.weight_cache_bytes - mandatory_caches;
    p.model_resident = in.model.weight_bytes + mandatory_caches;

    // Engine-persistent + scratch + the fixed pools. The vision tower and speculative
    // staging used to be summed INTO engine_persistent, unreadable in the itemisation and
    // unreconcilable against a log line. Every FeatureSet byte field gets its own line now
    // (test: EveryFeatureFieldReachesALine).
    p.engine_persistent = in.engine_persistent_bytes;
    p.forward_scratch = in.forward_scratch_bytes;

    push(p.pools, "SSM/GDN state", RegionTag::SsmState, in.features.ssm_state_bytes);
    push(p.pools, "recurrent snapshots", RegionTag::RecurrentSnapshots,
         in.features.recurrent_snapshot_bytes);
    push(p.pools, "vision tower", RegionTag::EnginePersistent, in.features.vision_tower_bytes);
    push(p.pools, "speculative decode staging", RegionTag::EnginePersistent,
         in.features.spec_decode_bytes);
    push(p.pools, "MTP draft workspace", RegionTag::EnginePersistent, in.features.mtp_workspace_bytes);

    // ── 4. SWA group: batch-shaped, charged before the global pool. ──
    int n_global_layers = in.model.n_kv_layers;
    const size_t per_layer = in.limits.kv_block_bytes_per_layer;
    p.kv.swa_blocks = swa_group_blocks(in.features, in.model.n_kv_layers, bs,
                                       swa_charged_seqs(in.features.swa_planned_seqs, batch));
    p.kv.swa_cap_blocks = swa_group_blocks(in.features, in.model.n_kv_layers, bs, batch);
    if (p.kv.swa_blocks > 0) {
        n_global_layers = in.model.n_kv_layers - in.features.n_swa_layers;
        p.kv.swa_bytes = static_cast<size_t>(p.kv.swa_blocks) * per_layer *
                         static_cast<size_t>(in.features.n_swa_layers);
    }

    // ── 5. Everything above is committed. KV takes the COMPUTED residual. ──
    // This is the structural change: the residual is arithmetic over declared
    // demand, not a measurement of what happens to be free at this instant.
    const size_t committed = p.context_reserve + p.library_reserve + p.model_resident +
                             p.engine_persistent + p.forward_scratch + p.kv.swa_bytes +
                             [&] {
                                 size_t s = 0;
                                 for (const auto& q : p.pools)
                                     s += q.bytes;
                                 return s;
                             }();

    // A block costs its K+V plus any per-block metadata pool sized from the same count (#2360).
    const size_t kv_per_block = per_layer * static_cast<size_t>(std::max(0, n_global_layers));
    const size_t meta_per_block = in.limits.kv_meta_block_bytes_per_layer *
                                  static_cast<size_t>(std::max(0, n_global_layers));
    const size_t per_block = kv_per_block + meta_per_block;
    p.kv.blocks_per_seq = (seq + bs - 1) / bs;

    if (committed >= in.budget_bytes || per_block == 0) {
        // Not even the fixed charges fit, or there is no global KV to size.
        p.kv.blocks = 0;
        p.kv.bytes = 0;
    } else {
        const size_t residual = in.budget_bytes - committed;
        // The engine builds weight caches BEFORE the KV pool (A7 step 6.4) and KV takes the
        // measured remainder, so the plan grants optional caches first, but never below one
        // advertised sequence (the floor D8 already refuses under). Stating the ordering here is
        // the point of having a plan at all.
        const size_t kv_floor_bytes = static_cast<size_t>(p.kv.blocks_per_seq) * per_block;
        const size_t grantable = residual > kv_floor_bytes ? residual - kv_floor_bytes : 0;
        p.optional_caches = std::min(optional_cache_demand, grantable);

        const size_t kv_residual = residual - p.optional_caches;
        const int want_blocks = p.kv.blocks_per_seq * kv_batch;
        const int fits_blocks = static_cast<int>(kv_residual / per_block);
        p.kv.blocks = std::min(want_blocks, fits_blocks);
        p.kv.bytes = static_cast<size_t>(p.kv.blocks) * kv_per_block;
        p.kv.meta_bytes = static_cast<size_t>(p.kv.blocks) * meta_per_block;
    }

    const int floor_blocks =
        in.limits.min_kv_tokens > 0 ? (in.limits.min_kv_tokens + bs - 1) / bs : 0;
    p.kv.below_floor = floor_blocks > 0 && p.kv.blocks < floor_blocks;

    // ── 6. Fit or fail. ──
    const size_t total = p.total();
    // The floor is a hard requirement, not a preference: a pool that cannot
    // hold one advertised sequence rejects requests at admission while
    // /v1/models keeps advertising max_seq_len. Better to fail at load.
    const bool floor_ok = !p.kv.below_floor;
    if (total <= in.budget_bytes && floor_ok) {
        res.ok = true;
        return res;
    }

    PlanFailure& f = res.failure;
    f.budget = in.budget_bytes;
    f.lines = p.lines();
    if (p.kv.below_floor) {
        // Report what it would have to cost to honour the floor, so the
        // arithmetic in the message adds up to the shortfall the operator has
        // to close.
        const size_t need = static_cast<size_t>(floor_blocks) * per_block;
        f.requested = total - p.kv.bytes + need;
        for (auto& l : f.lines)
            if (l.tag == RegionTag::KvBlockPool)
                l.bytes = need;
    } else {
        f.requested = total;
    }
    f.over_by = f.requested > in.budget_bytes ? f.requested - in.budget_bytes : 0;

    // Levers, largest first. Each is a knob the operator actually has, and frees at most what
    // the itemisation above charges for it (a lever larger than its line is not a lever).
    size_t kv_charged = 0;
    for (const auto& l : f.lines)
        if (l.tag == RegionTag::KvBlockPool)
            kv_charged += l.bytes;
    if (seq > 256 && per_block > 0) {
        const size_t frees = std::min(kv_charged,
                                      static_cast<size_t>(p.kv.blocks_per_seq - (((seq / 2) + bs - 1) / bs)) *
                                          per_block * batch);
        f.levers.push_back(PlanLever{fmt_lever("runtime.max_seq_len", seq, seq / 2), frees});
    }
    if (batch > 1) {
        // Everything batch-shaped: the KV share per slot AND the SSM/GDN state
        // per slot. Without the state the lever read "64 -> 63 frees 0 MiB" on
        // a hybrid whose 4968 MiB state was the whole overrun (2026-09-08).
        const size_t frees = (kv_batch == batch ? p.kv.bytes / static_cast<size_t>(batch) : 0) +
                             swa_slot_bytes(p.kv, batch) +
                             (in.features.ssm_state_bytes / static_cast<size_t>(batch));
        f.levers.push_back(
            PlanLever{fmt_lever("runtime.max_batch_size", batch, batch - 1), frees});
    }
    if (p.kv.bytes > 0) {
        // FP8 KV halves the pool; the accuracy trade is per-family (see
        // docs/VRAM_AUDIT.md 2026-06-12 Lever C), so it is offered, not applied.
        f.levers.push_back(PlanLever{std::string("kv_cache.dtype f16 -> fp8"), p.kv.bytes / 2});
    }
    if (p.optional_caches > 0)
        f.levers.push_back(PlanLever{std::string("drop the optional weight caches"), p.optional_caches});
    if (in.features.mtp_workspace_bytes > 0)
        f.levers.push_back(PlanLever{std::string("speculative.mtp_k -> 0"), in.features.mtp_workspace_bytes});
    std::erase_if(f.levers, [](const PlanLever& lv) { return lv.frees == 0; });
    // Nothing negotiable is charged: the fixed lines alone overrun, and only more budget helps.
    if (f.levers.empty() && f.over_by > 0)
        f.levers.push_back(PlanLever{std::format("more VRAM (--vram-budget, other tenants) +{} MiB",
                                                 (f.over_by + (1 << 20) - 1) >> 20),
                                     f.over_by});
    std::stable_sort(f.levers.begin(), f.levers.end(),
                     [](const PlanLever& a, const PlanLever& b) { return a.frees > b.frees; });
    if (f.levers.size() > 3)
        f.levers.resize(3);

    return res;
}

int plan_fitting_batch(const PlanInput& in, size_t ssm_bytes_per_slot, bool hold_one_sequence) {
    const int batch = std::max(1, in.limits.max_batch_size);
    for (int b = batch; b >= 1; --b) {
        PlanInput trial = in;
        trial.limits.max_batch_size = b;
        const size_t dropped = ssm_bytes_per_slot * static_cast<size_t>(batch - b);
        trial.features.ssm_state_bytes = in.features.ssm_state_bytes > dropped
                                             ? in.features.ssm_state_bytes - dropped
                                             : 0;
        const PlanResult r = plan_memory(trial);
        if (r.ok && (!hold_one_sequence || r.plan.kv.blocks >= r.plan.kv.blocks_per_seq))
            return b;
    }
    return 0;
}

}  // namespace imp
