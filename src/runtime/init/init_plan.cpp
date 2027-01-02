// Engine init resolve phase (B-172 step 7): the batch size (auto, the QSA and graph-pool checks, the
// memory-plan clamp, the DSpark clamp), the post-init context clamp, the warmup graph ladder, the chat
// template and the model fingerprint. Free functions over explicit inputs (init/engine_init_plan.h).

#include "runtime/init/engine_init_plan.h"
#include "runtime/spec/mtp_drafter.h"
#include "runtime/auto_context_plan.h"

#include "core/config/attention.h"
#include "core/config/kv_cache.h"
#include "core/config/moe.h"
#include "core/config/speculative.h"
#include "core/kv_dtype.h"
#include "core/process_diag.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "exec/expert_batch_policy.h"
#include "memory/backend.h"
#include "memory/kv_cache.h"
#include "memory/plan.h"
#include "memory/ssm_state.h"
#include "memory/ssm_state_size.h"
#include "memory/vram_query.h"
#include "model/chat_template.h"
#include "model/host_expert_fit.h"
#include "model/model.h"
#include "runtime/config.h"
#include "runtime/decode_graph/decode_graph_runner.h"
#include "runtime/model_source_bytes.h"
#include "runtime/plan_shadow.h"
#include "runtime/resolver_estimates.h"
#include "runtime/scheduler.h"
#include "runtime/spec/spec_decoder.h"
#include "runtime/spec_batch_verify_state.h"
#include "runtime/vram_budget.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace imp {

namespace {

// Whether the upload will pin the host-resident experts (weight_upload_experts.cpp host_experts_pinnable),
// from the loaded expert tensors: all of them count, the upload may still keep some on the card.
bool host_pins_experts(const Model& model, int host_expert_pool_mib) {
    const size_t bytes = model_host_expert_bytes(model);
    return !host_expert_pool_caps(bytes, host_expert_pool_mib) && host_ram_holds(bytes);
}

// Weight-footprint tier: kept as a FLOOR so the auto batch never regresses below the previous default for
// any model.
int weight_tier(size_t approx_weight_bytes) {
    if (approx_weight_bytes > 20ULL * 1024 * 1024 * 1024)
        return 1;
    if (approx_weight_bytes > 10ULL * 1024 * 1024 * 1024)
        return 4;
    if (approx_weight_bytes > 5ULL * 1024 * 1024 * 1024)
        return 8;
    return 16;
}

// Per-slot price of the auto batch: KV for ref_ctx_tokens, the windowed layers' live span and the
// recurrent state.
size_t auto_batch_slot_bytes(const InitResolveCtx& c, int ref_ctx_tokens) {
    const auto& mcfg = c.model.config();
    const int nkv = std::max(mcfg.kv_pool_heads(), 1);
    const int hd = mcfg.kv_pool_head_dim() > 0 ? mcfg.kv_pool_head_dim() : 128;
    // Attention layers only: hybrids populate n_kv_heads_per_layer
    // with zeros on recurrent layers, which hold no KV. Counting all
    // layers overestimates per-token KV cost and undersizes the
    // auto batch on hybrids.
    int kv_layers = mcfg.n_layers;
    if (!mcfg.n_kv_heads_per_layer.empty()) {
        int populated = 0;
        for (size_t l = 0; l < mcfg.n_kv_heads_per_layer.size(); ++l)
            if (mcfg.n_kv_heads_per_layer[l] > 0 && !mcfg.layer_kv_shared(static_cast<int>(l)))
                ++populated;  // a Gemma-4 KV-shared layer holds no KV
        if (populated > 0)
            kv_layers = populated;
    }
    kv_layers += c.model.loop_pending_layers(true);  // a loop plan's pass copies, 0 otherwise
    // The KV dtype is final here (the KV dtype policy runs before
    // this), so size with its real per-element cost instead of the
    // old FP16 guess: the NVFP4-KV default on QWEN35 is 4x smaller.
    // Sliding-window layers hold a fixed live span per slot (window + slack + burst: 721 tokens at
    // window 513 on Flint), priced here at 2x the window instead of kRefCtxTokens.
    int swa_layers = 0, swa_window = 0;
    if (c.rc.kv_cache->swa_sizing_wanted(c.rt.use_prefix_caching))
        for (int l = 0; l < mcfg.n_layers; ++l)
            if (const int w = layer_swa_window(mcfg, c.model.profile(), l);
                w > 0 && !mcfg.layer_kv_shared(l)) {
                ++swa_layers;
                swa_window = std::max(swa_window, w);
            }
    if (swa_layers <= 0 || swa_layers >= kv_layers)
        swa_layers = 0;
    const int swa_slot_tokens = std::min(ref_ctx_tokens, 2 * swa_window);
    size_t per_tok_elems = static_cast<size_t>(nkv) * hd * 2 * (kv_layers - swa_layers);
    size_t per_tok_kv = kv_data_bytes(c.rt.kv_cache_dtype, per_tok_elems);
    const size_t swa_slot_bytes = kv_data_bytes(c.rt.kv_cache_dtype,
                                                static_cast<size_t>(nkv) * hd * 2 * swa_layers) *
                                  static_cast<size_t>(swa_slot_tokens);
    // Recurrent per-sequence state (GDN/Mamba2 hybrids): unlike KV it
    // does NOT clamp downstream. SSMState allocates max_batch_size x
    // per_seq up front, so it must be in the per-slot price or auto
    // over-commits.
    size_t per_slot_state = 0;
    if (mcfg.ssm_inner_size > 0 && mcfg.ssm_state_size > 0) {
        const int n_exec = c.model.executed_layers();
        int n_ssm = (kv_layers < n_exec) ? (n_exec - kv_layers) : n_exec;
        const int ssm_heads = mcfg.ssm_dt_rank > 0 ? mcfg.ssm_dt_rank : 1;
        // memory/ssm_state_size.h, F32 h state: runs BEFORE
        // the SSM dtype resolver picks the storage dtype, so it
        // deliberately prices the widest one (conv term full kernel
        // width, 256-byte aligned).
        const SsmStateGeometry geom{n_ssm,      mcfg.ssm_conv_channels(),        mcfg.ssm_conv_kernel,
                                    ssm_heads,  mcfg.ssm_inner_size / ssm_heads, mcfg.ssm_state_size,
                                    QType::F32, c.model.ple_state_bytes()};
        per_slot_state = ssm_bytes_per_slot(geom);
    }
    return (per_tok_kv * static_cast<size_t>(ref_ctx_tokens)) + swa_slot_bytes + per_slot_state;
}

void resolve_auto_max_batch_size(const InitResolveCtx& c, size_t expert_bytes) {
    const auto& mcfg = c.model.config();
    const int forced_host = c.rc.moe->force_host_experts;
    // Nothing of imp's is on the card yet: the capacity is the install snapshot.
    const size_t free_vram_now = vram_free_at_install_bytes();
    size_t approx_weight_bytes = approx_weight_footprint_bytes(
        mcfg, estimated_host_expert_layers(mcfg, forced_host, free_vram_now, expert_bytes), expert_bytes);
    const int tier = weight_tier(approx_weight_bytes);

    // VRAM-aware concurrency cap: the KV cache is a shared paged pool
    // clamped downstream (vram_budget), so a larger cap cannot OOM, only
    // enables more continuous-batching concurrency. Sized so each slot
    // retains at least kRefCtxTokens of KV within a fraction of headroom;
    // uses the reference length, not max_seq_len (not resolved yet), to
    // avoid a batch<->seq_len circular dependency. FP16-conservative,
    // all-layers over-estimate of per-token KV (safe: smaller batch).
    int auto_batch = tier;
    const size_t free_vram = vram_free_at_install_bytes();
    size_t headroom = 0;
    if (free_vram > 0) {
        // Per-slot serving context floor. 4096 at FP16 KV capped Qwen3-8B at 24 slots: 32 clients
        // queued 2.4 s with 23 GB free (roadmap row 66); the paged pool and admission bound the rest.
        constexpr int kRefCtxTokens = 2048;
        constexpr int kMaxAutoBatch = 32;
        constexpr double kKvHeadroomFrac = 0.6;  // rest: workspaces + long-ctx + safety
        // Weights are NOT in VRAM yet at resolver time (still host/mmap),
        // so cudaMemGetInfo reports the near-empty card; subtract the
        // weight footprint that WILL be uploaded. approx_weight_bytes
        // under-counts NVFP4 decode/SfAtom caches; kKvHeadroomFrac
        // (0.6) reserves for those plus workspaces, and the downstream
        // KV clamp is the hard backstop.
        size_t upload_bytes = approx_weight_bytes;
        // Native-NVFP4 models: the shards on disk when smaller (as the max_seq_len resolver; Flint 26.8
        // GB estimated vs 21.2 GiB uploaded left 1.0 GB and 2 slots), plus the mandatory decode caches
        // (SfAtom slab + nvfp4_moe) built before the KV pool.
        if (mcfg.is_nvfp4_prequant)
            upload_bytes = nvfp4_weight_reserve_bytes(approx_weight_bytes,
                                                      estimated_host_expert_layers(mcfg, forced_host,
                                                                                   free_vram_now,
                                                                                   expert_bytes),
                                                      model_source_bytes(c.model.source_path())) +
                           native_cache_demand(c).total();
        headroom = (free_vram > upload_bytes) ? (free_vram - upload_bytes) : 0;
        const size_t per_slot = auto_batch_slot_bytes(c, kRefCtxTokens);
        if (per_slot > 0) {
            int fit = static_cast<int>((static_cast<double>(headroom) * kKvHeadroomFrac) /
                                       static_cast<double>(per_slot));
            auto_batch = std::clamp(std::max(tier, fit), 1, kMaxAutoBatch);
        }
    }
    const int host_layers = estimated_host_expert_layers(mcfg, forced_host, free_vram_now, expert_bytes);
    const bool host_pins = host_layers > 0 && host_pins_experts(c.model, c.rc.moe->host_expert_pool_mib);
    if (const int b = auto_batch_for_host_experts(auto_batch, host_layers, host_pins); b != auto_batch) {
        IMP_LOG_INFO(
            "max_batch_size: auto → %d (%d MoE layer(s) host-resident, %s; VRAM-derived value "
            "was %d, set runtime.max_batch_size to override)",
            b, host_layers, host_pins ? "device expert cache batches the decode rows" : "host expert tier",
            auto_batch);
        auto_batch = b;
    }
    c.rt.max_batch_size = auto_batch;
    IMP_LOG_INFO(
        "max_batch_size: auto → %d (approx_weights=%.1f GB, post-load headroom=%.1f GB, "
        "tier-floor=%d, VRAM-aware)",
        c.rt.max_batch_size, approx_weight_bytes / (1024.0 * 1024.0 * 1024.0),
        headroom / (1024.0 * 1024.0 * 1024.0), tier);
}

}  // namespace

const NativeCacheDemand& native_cache_demand(const InitResolveCtx& c) {
    if (!c.plan.native_demand_valid) {
        c.plan.native_demand = compute_native_cache_demand(c.model);
        c.plan.native_demand_valid = true;
    }
    return c.plan.native_demand;
}

void resolve_max_batch_size(const InitResolveCtx& c, Scheduler* scheduler) {
    const auto& mcfg = c.model.config();
    const size_t expert_bytes = model_host_expert_bytes(c.model);
    c.rt.host_expert_layers_est = estimated_host_expert_layers(mcfg, c.rc.moe->force_host_experts,
                                                               vram_free_at_install_bytes(), expert_bytes);
    if (c.rt.max_batch_size <= 0)
        resolve_auto_max_batch_size(c, expert_bytes);
    else
        IMP_LOG_INFO("max_batch_size: %d (configured)", c.rt.max_batch_size);

    // Qwen4Exp QSA keeps ONE sequence's indexer keys (executor_qsa.cpp): with attention.qsa a
    // second sequence would select blocks from the first one's keys. PLE state is per slot.
    if (c.model.ngram_table() != nullptr && c.rc.attention->qsa && c.rt.max_batch_size > 1) {
        IMP_LOG_WARN(
            "max_batch_size %d -> 1: attention.qsa holds one sequence's indexer keys. "
            "Concurrent requests are served one decode step at a time.",
            c.rt.max_batch_size);
        c.rt.max_batch_size = 1;
        c.rc.runtime.max_batch_size = std::min(c.rc.runtime.max_batch_size, 1);
        if (scheduler)
            scheduler->clamp_max_batch_size(1);
    }

    // Every decode-graph path is gated on n_sequences <= kMaxGraphPoolSize, so
    // a batch above it runs the forward EAGERLY with no clamp or warning
    // (#1646). Not clamped here: the value also bounds admission and KV
    // sizing, and silently serving fewer requests than asked is its own
    // defect. Warned once instead, at the point the number is resolved.
    constexpr int kPool = DecodeGraphRunner::kMaxGraphPoolSize;
    if (c.rt.cuda_graphs && c.rt.max_batch_size > kPool) {
        IMP_LOG_WARN(
            "max_batch_size %d exceeds the decode-graph pool (%d): any step with more than "
            "%d sequences runs eager, which measured 2.4x slower decode on this box. "
            "Lower max_batch_size, or accept eager decode above that width.",
            c.rt.max_batch_size, kPool, kPool);
    }
}

// The live pass never charged the SSM/GDN state, so serving max_batch_size slots could oversubscribe the
// device (bandwidth reads spilled, not resident): capacity is planned, not discovered. An auto batch also
// yields to one max_seq_len sequence (Flint: 32 slots cut 131072 -> 107104, 16 hold it); with per-slot
// state it takes kLongContextAutoBatch slots (plan.h).
void clamp_max_batch_to_plan(const InitResolveCtx& c, Scheduler* scheduler, ShadowPlanProbe& probe,
                             PlanResult& plan, int& ssm_reserved_slots, int& ssm_flex_slots,
                             VRAMBudget& vram_budget) {
    const bool hold_one_sequence = c.rc.runtime.max_batch_size <= 0 && !c.plan.max_seq_len_explicit;
    if ((plan.ok && !hold_one_sequence) || (probe.ssm_state_bytes == 0 && !hold_one_sequence) ||
        probe.max_batch_size <= 1)
        return;
    const size_t per_slot = probe.ssm_state_bytes /
                            static_cast<size_t>(probe.max_batch_size + std::max(0, ssm_reserved_slots));
    const size_t per_batch_slot = per_slot;
    PlanInput fit_in = shadow_plan_input(probe);
    // An operator KV pin owns the pool question; only the fixed charges decide
    // the batch then.
    if (c.config.kv_cache_max_blocks.value_or(0) > 0)
        fit_in.limits.min_kv_tokens = 0;
    const bool context_first = hold_one_sequence && c.config.kv_cache_max_blocks.value_or(0) <= 0;
    int fit = plan_fitting_batch(fit_in, per_batch_slot, context_first);
    if (fit >= probe.max_batch_size)
        return;
    // Slots without state cost no context: only a per-slot state makes the batch trade against it.
    const bool long_context = context_first && per_batch_slot > 0;
    int flex = 0;
    if (long_context) {
        const LongContextSlots s = long_context_slots(plan_fitting_batch(fit_in, per_batch_slot),
                                                      probe.max_batch_size,
                                                      growable_backend(c.rc.vram.lazy_commit) != nullptr);
        fit = s.batch;
        flex = s.flex;
    }
    if (fit < 1 || (fit >= probe.max_batch_size && flex == 0))
        return;
    ssm_flex_slots = flex;
    if (long_context)
        IMP_LOG_INFO(
            "max_batch_size: auto %d -> %d, %d planned + %d flex: one max_seq_len=%d sequence does not "
            "fit beside %d slots of SSM/GDN state, the context comes first (as vLLM auto-fits "
            "max_model_len) and follows the KV pool the planned slots leave; a flex slot commits from "
            "VRAM the KV pool has not grown into (set runtime.max_batch_size to plan every slot)",
            probe.max_batch_size, fit, fit - flex, flex, c.rt.max_seq_len, probe.max_batch_size);
    else if (plan.ok)
        IMP_LOG_INFO(
            "max_batch_size: auto %d -> %d so the KV pool holds one max_seq_len=%d sequence "
            "(set runtime.max_batch_size for more slots at a shorter context)",
            probe.max_batch_size, fit, c.rt.max_seq_len);
    else
        IMP_LOG_WARN(
            "max_batch_size clamped %d -> %d: the memory plan cannot fit the SSM/GDN state "
            "for %d slots (%.0f MiB, over by %.0f MiB). Set runtime.max_batch_size=%d to "
            "silence this, or free VRAM to raise it.",
            probe.max_batch_size, fit, probe.max_batch_size, probe.ssm_state_bytes / (1024.0 * 1024.0),
            plan.failure.over_by / (1024.0 * 1024.0), fit);
    probe.ssm_state_bytes -= per_batch_slot * static_cast<size_t>(probe.max_batch_size - fit + flex);
    probe.max_batch_size = fit;
    c.rt.max_batch_size = fit;
    c.rc.runtime.max_batch_size = std::min(c.rc.runtime.max_batch_size, fit);
    if (scheduler)
        scheduler->clamp_max_batch_size(fit);
    plan = plan_memory(shadow_plan_input(probe));
    IMP_LOG_INFO("%s", shadow_plan_report(probe, plan, vram_budget.kv_max_blocks).c_str());
    ssm_reserved_slots = batch_verify_spare_slots(c.rc, &c.model, c.rt.max_batch_size);
    if (vram_budget.swa_max_blocks > 0 &&
        plan.plan.kv.swa_blocks > 0) {  // the SWA group follows the clamped batch
        vram_budget.swa_max_blocks = plan.plan.kv.swa_cap_blocks;
        vram_budget.swa_start_blocks = plan.plan.kv.swa_blocks;
    }
}

void fit_mtp_verify_rows(const InitResolveCtx& c, MtpDrafter& mtp, int floor, int blocks_per_seq,
                         ShadowPlanProbe& probe, PlanResult& plan, int& ssm_reserved_slots) {
    if (floor <= 0)
        return;
    const size_t per_slot = probe.ssm_state_bytes /
                            static_cast<size_t>(probe.max_batch_size + std::max(0, ssm_reserved_slots));
    cfg::Speculative& spec = *c.rc.speculative;
    const int full_window = spec.mtp_kv_window;
    const auto short_of_context = [&] { return !plan.ok || plan.plan.kv.blocks < blocks_per_seq; };
    if (short_of_context() && !c.rc.was_set("speculative.mtp_kv_window"))
        spec.mtp_kv_window = std::min(full_window, kMtpAutoKvWindow);
    const auto replan = [&] {
        const int spares = batch_verify_spare_slots(c.rc, &c.model, c.rt.max_batch_size);
        probe.ssm_state_bytes -= per_slot * static_cast<size_t>(ssm_reserved_slots - spares);
        ssm_reserved_slots = spares;
        probe.mtp_workspace_bytes = mtp.plan_workspace();
        plan = plan_memory(shadow_plan_input(probe));
    };
    if (spec.mtp_kv_window != full_window)
        replan();
    while (spec.mtp_batch_verify > floor && short_of_context()) {
        if (spec.mtp_batch_verify == floor + 1)
            spec.mtp_kv_window = full_window;  // back at the floor: nothing left to pay for
        mtp_set_verify_rows(c.rc, spec.mtp_batch_verify - 1);
        replan();
    }
    IMP_LOG_INFO(
        "speculative.mtp_batch_verify: auto -> %d requests verify together (head window %d rows, KV pool %d "
        "blocks, one max_seq_len sequence %d)",
        spec.mtp_batch_verify, spec.mtp_kv_window, plan.plan.kv.blocks, blocks_per_seq);
}

bool init_dspark(SpecDecoder& spec, bool offloaded, const EngineRuntimeState& rt) {
    if (!spec.load_dspark(offloaded))
        return false;
    if (spec.dspark_on() && rt.max_batch_size != 1)
        IMP_LOG_INFO("dspark: max_batch_size %d kept; the drafter drafts while its request decodes alone",
                     rt.max_batch_size);
    return true;
}

// Chunked prefill gathers window by window (attention_runner_prefill.cpp prefill_chunked_windowed) where the
// HD=256 FA2 serves every attention layer (Qwen4, Qwen3.8, Flash-Next) and RA2 is off.
static bool kv_gather_windowed(const Model& model, const RuntimeConfig& rc, int kv_head_dim) {
    const auto fa2 = [](int hd) { return hd == 256 && process_diag_fa2_hd256(); };
    const std::vector<int>& per_layer = model.config().head_dim_per_layer;
    return !rc.attention->ra2_prefill &&
           (per_layer.empty() ? fa2(kv_head_dim) : std::ranges::all_of(per_layer, fa2));
}

// The init clamp reads the pool ceiling, planned before warmup, snapshots and graphs took their VRAM:
// Flint-NVFP4 advertised 131072 from 8231 blocks, growth stopped at 5347 and a 98215-token prompt
// waited 10 s for VRAM, then 503. Clamped here, the server answers 400 context_length_exceeded.
// An auto batch on a growable pool charges the windows of 8 slots; the others commit on demand.
int planned_window_seqs(const RuntimeConfig& rc, bool swa_active) {
    const bool lazy = swa_active && rc.runtime.max_batch_size <= 0 && rc.kv_cache->growable;
    return lazy && vmm_backend() != nullptr ? kLongContextAutoBatch : 0;
}

void clamp_auto_max_seq_len_to_reachable_kv(const EngineInitPlan& plan, KVCache* kv, EngineRuntimeState& rt,
                                            const Model& model, const RuntimeConfig& rc, int chunk_rows) {
    if (plan.max_seq_len_explicit || kv == nullptr)
        return;
    // A full-length prompt also needs its chunked-prefill K/V gather beside the pool: Qwen4-35B-A3B
    // advertised 522656 from 32666 reachable blocks, growth stopped at 29045 under a 522068-token prompt.
    const bool windowed = kv_gather_windowed(model, rc, kv->head_dim());
    const ModelConfig& mc = model.config();
    const KvGatherCharge g = mc.mla_latent_kv
                                 ? kv_gather_charge_whole(kv->block_size(), mc.n_heads, mc.head_dim)
                                 : kv_gather_charge(kv->qtype(), kv->block_size(), kv->n_kv_heads(),
                                                    kv->head_dim(), windowed, chunk_rows, mc.n_heads);
    const int reach_blocks = kv->growth().reachable_blocks(g.keep_bytes, g.per_block);
    const int reach = reach_blocks * kv->block_size();
    // Growth keeps the gather for the advertised context free, or a lazy SSM slot loses it later.
    const auto keep_gather_for = [&](int seq_len) {
        const size_t blocks = (static_cast<size_t>(seq_len) + kv->block_size() - 1) / kv->block_size();
        kv->growth().keep_beside(g.keep_bytes + (g.per_block * blocks));
    };
    if (reach <= 0 || reach >= rt.max_seq_len) {
        if (reach > 0)
            keep_gather_for(rt.max_seq_len);
        return;
    }
    keep_gather_for(reach);
    IMP_LOG_INFO(
        "max_seq_len: auto %d -> %d (the KV pool reaches %d of its %d-block ceiling after init; prefill K/V "
        "gather beside it: %s, %zu MiB + %zu B/block)",
        rt.max_seq_len, reach, reach_blocks, kv->ceiling_blocks(), windowed ? "windowed" : "whole context",
        g.keep_bytes >> 20, g.per_block);
    rt.max_seq_len = reach;
}

int graph_prewarm_sizes(const EngineRuntimeState& rt, SSMState* ssm_state, const MoeRunner& moe) {
    // Each prewarm row holds its own recurrent slot. On a lazy slab the rows beyond what the card
    // can commit threw out of context create (Qwen3.6-35B-A3B at defaults: slot 1 of 26), where
    // serving would have admitted them one by one; prewarm only the sizes whose slots commit.
    int n = std::min(rt.max_batch_size, (int)DecodeGraphRunner::kMaxGraphPoolSize);
    if (ssm_state && ssm_state->lazy()) {
        int committed = 0;
        while (committed < n && ssm_state->ensure_slot(committed))
            ++committed;
        if (committed < n)
            IMP_LOG_WARN(
                "graph prewarm: %d of %d recurrent slots commit on this card; prewarming %d "
                "batch sizes (the rest capture on first use)",
                committed, n, committed);
        n = committed;
    }
    if (!rt.cuda_graphs || n <= 1)
        return 0;
    // F16 experts: sizes 2+ never capture (B-170), the ladder would cost one thrown capture each.
    if (moe.moe_batch_decode_uncapturable()) {
        IMP_LOG_INFO(
            "graph prewarm: batch size 1 only, F16 experts run decode batches of 2..%d eager "
            "(host-args MoE path)",
            n);
        return 1;
    }
    return n;
}

bool init_chat_template(ChatTemplate& chat_template, ChatTemplateFamily family, const Tokenizer& tok) {
    const std::string& jinja = tok.chat_template_str();
    // RAW without a checkpoint template: raw prompts, nothing to init. RAW with one (Cohere2): its Jinja.
    if (family == ChatTemplateFamily::RAW && jinja.empty())
        return true;
    if (chat_template.init(family, tok, jinja))
        return true;
    return !jinja.empty() && ChatTemplate::detect_family(jinja) == ChatTemplateFamily::RAW &&
           chat_template.init(ChatTemplateFamily::RAW, tok, jinja);
}

// FNV-1a over config scalars + weight bytes (LM head, embeddings, layer-0/mid Q proj): distinguishes
// same-shape fine-tunes. Gates the persisted prefix cache only (cold path, twice per process).
uint64_t model_fingerprint(const Model& model) {
    auto fnv = [](uint64_t h, const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) {
            h ^= b[i];
            h *= 0x100000001b3ULL;
        }
        return h;
    };
    uint64_t h = 0xcbf29ce484222325ULL;
    const auto& c = model.config();
    const uint32_t ids[] = {static_cast<uint32_t>(std::to_underlying(c.arch)),
                            static_cast<uint32_t>(c.n_layers),
                            static_cast<uint32_t>(c.n_heads),
                            static_cast<uint32_t>(c.n_kv_heads),
                            static_cast<uint32_t>(c.d_model),
                            static_cast<uint32_t>(c.d_ff),
                            static_cast<uint32_t>(c.vocab_size),
                            static_cast<uint32_t>(c.head_dim),
                            static_cast<uint32_t>(c.n_experts),
                            static_cast<uint32_t>(c.n_experts_active),
                            static_cast<uint32_t>(c.is_nvfp4_prequant),
                            static_cast<uint32_t>(c.is_mxfp4_prequant)};
    h = fnv(h, ids, sizeof(ids));
    h = fnv(h, &c.rope_theta, sizeof(c.rope_theta));

    auto sample = [&](const Tensor& t) {
        if (!t.data || t.dropped_source)  // freed after load (FP8 LM head, GDN sources)
            return;
        size_t n = std::min<size_t>(t.nbytes(), 512);
        if (n == 0)
            return;
        std::vector<uint8_t> buf(n);
        if (t.on_device) {
            if (cudaMemcpy(buf.data(), t.data, n, cudaMemcpyDeviceToHost) != cudaSuccess)
                return;
        } else {
            std::memcpy(buf.data(), t.data, n);
        }
        h = fnv(h, buf.data(), n);
    };
    sample(model.output_proj());
    sample(model.token_embedding());
    sample(model.layer(0).wq);
    if (c.n_layers > 1)
        sample(model.layer(c.n_layers / 2).wq);
    return h;
}

}  // namespace imp
