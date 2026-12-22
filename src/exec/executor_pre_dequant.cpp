// Pre-dequant orchestrator: dispatches the six pre-dequant phases
// (0/0b/1/2/3/3c/4) to their extracted TUs (src/exec/pre_dequant_phase*.cu).
// New phase: add a src/exec/pre_dequant_phase*.cu, list it in
// IMP_EXEC_SOURCES, declare the method on QuantPipeline, call it from QuantPipeline::build().

#include "exec/executor.h"
#include "runtime/vram_budget.h"  // VRAMBudget: executor.h forward-declares it
#include "exec/expert_regrow_plan.h"
#include "exec/expert_batch_policy.h"
#include "memory/mem_account.h"
#include "memory/vram_query.h"
#include "memory/vram_allocator.h"
#include "core/kv_dtype.h"
#include "exec/pre_dequant_internal.h"
#include "core/dispatch_policy.h"
#include "exec/quant_pipeline.h"
#include "core/fallback_site.h"
#include "core/logging.h"
#include "exec/storage_planner.h"
#include "exec/weight_tier_entries.h"

#include <cuda_runtime.h>
#include <algorithm>

namespace imp {

static FallbackSite s_fb_expert_cache_grow{"expert_cache_grow"};

// The engine call site (engine_kv_cache_init.cpp) reaches it through quant_pipeline(). The four
// long-lived caches + moe_ stay owned by GraphExecutor, filled by
// reference, so the forward hot path reads them byte-identically to before.
void QuantPipeline::pre_dequant_weights(cudaStream_t stream, const VRAMBudget& budget) {
    if (!svc_.initialized || !svc_.model)
        return;
    build(*svc_.model, svc_.dispatch_policy(), *svc_.vram, budget, stream, svc_.wcache, svc_.qscratch,
          svc_.registry, svc_.hints, svc_.moe, svc_.max_tokens);
    // Phase 4 rebuilt the registry from the Model's tensors; Inkling's own weights follow (B-111 S5).
    if (svc_.inkling) {
        const size_t before = svc_.registry.size();
        svc_.inkling->proj_ids = register_inkling_weights(svc_.inkling->w, svc_.registry);
        IMP_LOG_INFO(
            "inkling2_loop: %zu projection handles in the WeightRegistry (%zu layers, fp16, borrowed)",
            svc_.registry.size() - before, svc_.inkling->proj_ids.size());
    }
    ssm_pool_bytes_ = budget.ssm_footprint_bytes;
    library_reserve_pending_ = budget.library_reserve_bytes;
    regrow_expert_cache_();
}

// The expert cache was sized in allocate_workspaces, before Phase 4b freed the F16 GDN input
// packs. It is still empty here (the device tables and the first request come later), so it
// is re-created with those bytes on top: everything allocated after sees the same free VRAM.
void QuantPipeline::regrow_expert_cache_() {
    const size_t freed = svc_.wcache.dropped_released_bytes + svc_.wcache.lm_head_released_bytes;
    if (svc_.expert_cache_budget == 0 || svc_.expert_cache.n_slots_ == 0)
        return;
    // Native-NVFP4 host experts also take measured free VRAM beyond the KV ceiling: prefill copies
    // a pipeline did not build stay free otherwise (Flash-Next GDN fp8rows: 924 MiB idle).
    const size_t slack = svc_.expert_cache_nvfp4_slots ? expert_cache_free_slack_bytes_() : 0;
    const size_t grow = std::max(freed, slack);
    if (grow == 0)
        return;
    const auto& mcfg = svc_.model->config();
    const int before = svc_.expert_cache.slots_per_layer_;
    const size_t budget = expert_regrow_target(svc_.expert_cache_budget, grow,
                                               expert_cache_full_bytes_(svc_.expert_cache_slot_raw),
                                               slack > 0, library_reserve_pending_);
    if (budget <= svc_.expert_cache_budget)
        return;  // every expert already has a slot
    const size_t got = svc_.expert_cache.reinit_or_disable(
        svc_.expert_cache_slot_raw, budget, svc_.expert_cache_budget, svc_.vram, mcfg.n_layers,
        mcfg.n_experts, svc_.dispatch_policy().moe.expert_cache_debug_parity, svc_.expert_cache_nvfp4_slots,
        svc_.expert_cache_layers);
    if (got == 0) {
        // Disabled cache: host experts take the staging path (GGUF) or
        // verify_host_expert_placement() refuses the load (NVFP4).
        IMP_LOG_ERROR(
            "Expert LRU cache: re-init at %.0f MiB and retry at the original %.0f MiB both "
            "failed, cache disabled (0 slots/layer, was %d)",
            budget / (1024.0 * 1024.0), svc_.expert_cache_budget / (1024.0 * 1024.0), before);
        svc_.expert_cache_budget = 0;
        return;
    }
    if (got != budget) {
        IMP_FALLBACK_WARN(
            s_fb_expert_cache_grow,
            "Expert LRU cache: growing to %.0f MiB failed, kept the original %.0f MiB: %.0f MiB "
            "fewer expert slots, more host-expert cache misses",
            budget / (1024.0 * 1024.0), svc_.expert_cache_budget / (1024.0 * 1024.0),
            (budget - svc_.expert_cache_budget) / (1024.0 * 1024.0));
        return;
    }
    svc_.expert_cache_budget = budget;
    IMP_LOG_INFO(
        "Expert LRU cache: %d -> %d slots/layer with %.1f MiB (freed weights %.1f: GDN + attention %.1f, "
        "LM head %.1f; free beyond the KV ceiling %.1f)",
        before, svc_.expert_cache.slots_per_layer_, grow / (1024.0 * 1024.0), freed / (1024.0 * 1024.0),
        svc_.wcache.dropped_released_bytes / (1024.0 * 1024.0),
        svc_.wcache.lm_head_released_bytes / (1024.0 * 1024.0), slack / (1024.0 * 1024.0));
}

// KV bytes the engine's context leaves unused against the auto default (model context, capped at
// 131072 tokens): max_seq_len x max_batch_size below it. 0 when the batch is unknown or the context
// is the default. Flash-Next (12 attention layers, FP16 KV, 24 KiB/token) at 32768 x 1: 2304 MiB.
size_t QuantPipeline::kv_bytes_per_token_() const {
    const auto& cfg = svc_.model->config();
    size_t elems = 0;  // K + V elements per token over the attention layers
    for (int i = 0; i < cfg.n_layers; ++i)
        if (svc_.model->layer(i).wq.data != nullptr && svc_.model->layer(i).gdn_gate.data == nullptr)
            elems += 2ULL * static_cast<size_t>(cfg.kv_pool_heads() > 0 ? cfg.kv_pool_heads() : cfg.n_heads) *
                     static_cast<size_t>(cfg.kv_pool_head_dim());
    return kv_data_bytes(svc_.kv_plan_dtype, elems);
}

// Free VRAM a regrow may take: free now minus the KV pool at its ceiling (context x
// kv_ceiling_seqs), the allocator headroom, the lazy state slots past the first (Flash-Next 59.8 MiB
// each) and a tail for what init and serving still commit: at least 1536 MiB (Flash-Next at a
// 110k-token prompt, batch 1: 1101-1220 MiB over 3 starts) and at least the library reserve the first
// forward claims (Qwen3-30B-A3B-NVFP4: 2897 MiB; below it the KV pool could not grow past 16 blocks).
// 0 when the batch is unknown.
size_t QuantPipeline::expert_cache_free_slack_bytes_() const {
    if (svc_.kv_ctx_batch <= 0 || svc_.kv_ctx_tokens <= 0)
        return 0;
    const size_t free_mem = vram_planned_free_bytes();  // imp's own books, not the device (I4)
    vram_i4_probe("expert_cache_regrow_slack");
    // An auto context keeps only its floor: the full-coverage cache first, KV takes the rest (Qwen4-35B-A3B).
    const int keep_tokens = svc_.kv_keep_tokens > 0 ? std::min(svc_.kv_ctx_tokens, svc_.kv_keep_tokens)
                                                    : svc_.kv_ctx_tokens;
    const size_t kv = static_cast<size_t>(keep_tokens) * kv_ceiling_seqs(svc_.kv_ctx_batch, true) *
                      kv_bytes_per_token_();
    const size_t state = ssm_pool_bytes_ / static_cast<size_t>(svc_.kv_ctx_batch) * (svc_.kv_ctx_batch - 1);
    const size_t tail = std::max(kExpertRegrowTail, library_reserve_pending_);
    const size_t expand = static_cast<size_t>(keep_tokens) *
                          svc_.model->config().mla_expand_bytes_per_token();
    const size_t keep = kv + expand + state + (svc_.vram ? svc_.vram->headroom() : 0) + tail;
    return free_mem > keep ? free_mem - keep : 0;
}

// A pool where every (projection, expert) of every layer has a slot: more slots stay empty
// (Qwen3-30B-A3B-NVFP4, 48 host layers: 600 slots/layer for 384 keys, 8.7 GB idle).
size_t QuantPipeline::expert_cache_full_bytes_(size_t slot_raw) const {
    const auto& cfg = svc_.model->config();
    if (cfg.n_experts <= 0)
        return static_cast<size_t>(-1);
    const size_t layers = svc_.expert_cache_layers.empty()
                              ? static_cast<size_t>(cfg.n_layers)
                              : static_cast<size_t>(std::count(svc_.expert_cache_layers.begin(),
                                                               svc_.expert_cache_layers.end(), true));
    return layers * kExpertProjCount * static_cast<size_t>(cfg.n_experts) * slot_raw;
}

// Layers whose experts (3-D GGUF packs or per-expert NVFP4) stay on the host: the cache's rows.
std::vector<bool> QuantPipeline::host_expert_layers_() const {
    std::vector<bool> mask(svc_.model->n_layers(), false);
    auto host = [](const Tensor& t) { return t.data != nullptr && !t.on_device; };
    auto host_nv = [&](const std::vector<Tensor>& ex) { return !ex.empty() && host(ex[0]); };
    for (int i = 0; i < svc_.model->n_layers(); ++i) {
        const auto& L = svc_.model->layer(i);
        mask[i] = host(L.expert_up_packed) || host(L.expert_down_packed) || host(L.expert_gate_packed) ||
                  host_nv(L.expert_w_up) || host_nv(L.expert_w_down) || host_nv(L.expert_w_gate);
    }
    return mask;
}

size_t QuantPipeline::expert_cache_ctx_slack_bytes_() const {
    const auto& cfg = svc_.model->config();
    const long long dflt = std::min(cfg.max_seq_len > 0 ? cfg.max_seq_len : 131072, 131072);
    const long long need = static_cast<long long>(svc_.kv_ctx_tokens) *
                           kv_ceiling_seqs(svc_.kv_ctx_batch, true);
    if (svc_.kv_ctx_batch <= 0 || svc_.kv_ctx_tokens <= 0 || need >= dflt)
        return 0;
    // No credit for a default context the card never held: Kimi-Linear, 168 KiB per token, got 19.9 GiB and
    // a KV pool of 256 tokens. The regrow hands out what is free once every workspace stands.
    if (static_cast<size_t>(dflt) * kv_bytes_per_token_() > vram_planned_free_bytes() / 2)
        return 0;
    const size_t slack = static_cast<size_t>(dflt - need) * kv_bytes_per_token_();
    IMP_LOG_INFO("Expert cache: +%.0f MiB of KV room unused at %d x %d tokens (default %lld)",
                 slack / (1024.0 * 1024.0), svc_.kv_ctx_tokens, svc_.kv_ctx_batch, dflt);
    return slack;
}

void QuantPipeline::build(const Model& model, const DispatchPolicy& rcfg, VRAMAllocator& alloc,
                          const VRAMBudget& budget, cudaStream_t stream, WeightCaches& wcache,
                          QuantScratch& qscratch, WeightRegistry& registry, PlanHints& hints,
                          MoEWorkspace& moe, int max_tokens) {
    model_ = &model; dispatch_policy_ = &rcfg; vram_alloc_ = &alloc;
    wcache_ = &wcache; qscratch_ = &qscratch; registry_ = &registry;
    hints_ = &hints; moe_ = &moe; max_tokens_ = max_tokens;
    // `budget` and `stream` are threaded explicitly through every phase call
    // below (not stored as members).
    // Skip all weight caching for debugging numerical precision issues

    const auto& cfg = model_->config();

    // Compute effective cache budget from free VRAM minus reserve.
    // This preserves the existing per-phase budget tracking while the VRAMBudget
    // struct controls strategy-level decisions (which phases to skip).
    // imp's own books, not the device (I4): identical on identical starts.
    const size_t free_vram = vram_planned_free_bytes();
    const size_t total_vram = vram_budget_total_bytes();
    vram_i4_probe("cache_build_root");
    // Reserve headroom to avoid shared/system memory fallback on WSL2 (not
    // visible via nvidia-smi) — canonical floor in vram_query.h.
    size_t min_reserve = std::max(budget.reserve_bytes, vram_reserve_floor(total_vram));
    // Deducts the (not-yet-allocated) NVFP4 decode cache from the EARLY
    // phases' budget so Phase 1's FP16 cache doesn't overcommit VRAM on large
    // dense models. KV cache is already allocated before Phase 1, so
    // free_vram reflects it; deducting from the SHARED budget charges Phase 3 too (split_pre_dequant_budget,
    // #1100).
    const PreDequantBudget budgets = split_pre_dequant_budget(free_vram, min_reserve,
                                                              budget.nvfp4_cache_bytes);
    size_t remaining_budget = budgets.shared;
    size_t early_budget = budgets.early;
    const size_t early_budget_start = early_budget;

    // --- Phase 0: Promote NVFP4 pre-quantized weights to Tensor sidecars ---
    // (body extracted to pre_dequant_phase0_promote_nvfp4_sidecars_)
    pre_dequant_phase0_promote_nvfp4_sidecars_(cfg, stream);

    // --- Phase 0b: register prequant-promoted NVFP4 weights in the decode cache ---
    // (body extracted to pre_dequant_phase0b_register_prequant_nvfp4_)
    pre_dequant_phase0b_register_prequant_nvfp4_(cfg, stream);

    // Stage 1 (one-tier-truth): builds the budget-constrained StoragePlan once
    // for the model's lifetime, AFTER Phase 0 so prequant-NVFP4 weights
    // already carry QType::NVFP4 (building earlier would mis-tier them as
    // FP16/FP8). Phase 1 reads its FP16-tier decision from the plan; a
    // plan-vs-actual parity diagnostic runs in Phase 4. Per-phase cache SIZING
    // stays with the heuristic budget (a separate unconstrained plan feeds the #875 weight-cache reserve).
    hints_->vram_budget_bytes = remaining_budget;
    hints_->q4k_in_place = true;
    storage_plan_ = plan_storage(*model_, cfg, *hints_);
    apply_arch_rules_(storage_plan_, cfg);
    if (storage_plan_.failed) {
        IMP_LOG_WARN("StoragePlanner: plan failed — %s", storage_plan_.failure_reason.c_str());
    } else {
        IMP_LOG_INFO("StoragePlanner: %zu entries, projected VRAM %.2f MiB",
                     storage_plan_.entries.size(),
                     storage_plan_.projected_vram_bytes / (1024.0 * 1024.0));
    }

    // --- Phase 1a: FP8 checkpoint weights served from their own bytes ---
    pre_dequant_phase1a_native_fp8_(cfg, stream);

    // --- Phase 1: FP16 weight cache + fused KV + fused gate+up; Phase 2: FP8 cache for uncached
    // weights.
    pre_dequant_phase1_fp16_cache_(cfg, budget, early_budget, stream);
    pre_dequant_phase2_fp8_cache_(cfg, budget, early_budget, stream);

    // Phases 1/2 decrement their own budget as they allocate. Charge exactly
    // what they spent against the shared budget — the untouched NVFP4
    // reservation stays with Phase 3 instead of being lost to it.
    pre_dequant_internal::deduct_budget(remaining_budget, early_budget_start - early_budget);

    // --- Phase 2b: FP8 decode sidecar for native-precision GDN/SSM
    // projections ---
    pre_dequant_phase2b_fp8_ssm_sidecar_(cfg, stream);

    // --- Phase 2c: per-row FP8 E4M3 LM head (gemm.nvfp4_lm_head=fp8) ---
    fp8_lm_head_cache_(stream);
    mtp_draft_lm_head_nvfp4_(stream);  // MTP draft copy of an FP8-served 16-bit head

    // --- Phase 3: NVFP4 decode weight cache + 3b SfAtom + 3c-native (extracted) ---
    pre_dequant_phase3_nvfp4_decode_(cfg, budget, remaining_budget, stream);

    // --- Phase 3d: NVFP4 prefill copies of the F16 GDN projections (gemm.nvfp4_gdn_proj_prefill) ---
    nvfp4_prefill_cache_gdn_projections_(cfg, stream);

    // --- Phase 3c (standalone): Native MXFP4 GGUF when NVFP4 decode is disabled (extracted) ---
    pre_dequant_phase3c_standalone_mxfp4_(cfg, stream);

    // --- Phase 4: tensor registry + overlay diagnostic + NVFP4 device-args (extracted) ---
    pre_dequant_phase4_tensor_registry_(cfg, stream);

    // --- Phase 4b: free GGUF sources no path reads anymore ---
    pre_dequant_phase4b_drop_redundant_sources_(cfg, stream);

    // --- Phase 4c: dense Q8_0 keeps its IMMA planes and NVFP4 overlay, not the source ---
    pre_dequant_phase4c_q8_planes_only_(cfg, stream);

    // 4b / 4c keyed released_fp8_view and q8_planes_only by handle id after registration: bind
    // those; the source-keyed entries stay as Phase 4 bound them, no lookup by a freed pointer (D-3).
    for (TensorID id = 0; id < static_cast<TensorID>(registry_->size()); ++id)
        bind_release_entries(registry_->handle(id), *wcache_);

    // MemAccount per-pool attribution (vram_audit diagnostic): the caches
    // above allocate via raw cudaMallocAsync, invisible to VRAMAllocator, so
    // note the build totals here — one note per cache family; ~QuantPipeline takes them back
    // (a second engine in the process read 70 GiB of stale WEIGHT_CACHE_NVFP4 and measured no reserve).
    auto note_total = [&](const char* pool, size_t bytes) {
        MemAccount::instance().note(pool, static_cast<std::ptrdiff_t>(bytes));
        noted_totals_.emplace_back(pool, bytes);
    };
    // Phase 1 allocates the FP16 cache through VRAMAllocator ("fp16_weight_cache"), which names
    // its own charges: noting it here too counted it twice (Qwen3-30B-A3B Q4_K_M: 1680 MiB).
    if (!vram_alloc_)
        note_total("WEIGHT_CACHE_FP16", wcache_->fp16_bytes);
    // Minus the SSM sidecar: it is the one FP8 cache that goes through
    // VRAMAllocator, which names its own charges now, so including it here
    // counted it twice.
    note_total("WEIGHT_CACHE_FP8", wcache_->fp8_bytes - wcache_->fp8_sidecar_bytes);
    note_total("WEIGHT_CACHE_NVFP4", wcache_->nvfp4_bytes + wcache_->nvfp4_lm_head_bytes +
                                         wcache_->nvfp4_moe_bytes - wcache_->nvfp4_moe_noted_bytes);
    // Minus the native MXFP4 data compacted in place in the GGUF source buffers: WEIGHTS holds it.
    note_total("WEIGHT_CACHE_CUTLASS_SF", wcache_->nvfp4_sfatom_bytes + wcache_->mxfp4_sfatom_bytes -
                                              wcache_->mxfp4_sfatom_inplace_bytes -
                                              wcache_->nvfp4_sfatom_noted_bytes);
    // Raw allocations no tag claimed, so they read as library reserve: the GDN NVFP4 prefill copy
    // (Qwen3.5-4B MXFP4: 270 MiB) and the MXFP4 FP16 decode fallback bulk (same model: 8020 MiB).
    note_total("WEIGHT_CACHE_GDN_PREFILL", wcache_->nvfp4_sfatom_prefill_bytes);
    note_total("WEIGHT_CACHE_MXFP4_FP16", wcache_->fp16_bulk_data.bytes());
}

QuantPipeline::~QuantPipeline() {
    for (const auto& [pool, bytes] : noted_totals_)
        MemAccount::instance().note(pool, -static_cast<std::ptrdiff_t>(bytes));
}

// NVFP4 view of the LM head for the MTP draft chain: the draft-only copy of an FP8-served head first,
// then the decode-path order (GemmRouter::lm_head_nvfp4_): secondary wcache_.nvfp4 entry, native-NVFP4 tier.
bool QuantPipeline::lm_head_nvfp4_view(NvFP4QuantResult& out) const {
    if (!svc_.model)
        return false;
    if (svc_.wcache.mtp_lm_head_nvfp4.packed_data != nullptr) {
        // NOLINTNEXTLINE(cppcoreguidelines-slicing): the base is the view (weight_cache_entries.h)
        out = svc_.wcache.mtp_lm_head_nvfp4;
        return true;
    }
    // A head with data has a handle (Phase 4 registers every non-null tensor).
    if (!svc_.model->output_proj().data || svc_.model->out_proj_id == kInvalidTensorID)
        return false;
    const WeightHandle& h = svc_.registry.handle(svc_.model->out_proj_id);
    if (h.entries.fp8 != nullptr)
        return false;
    if (h.entries.nvfp4 != nullptr) {
        // NOLINTNEXTLINE(cppcoreguidelines-slicing): the base is the view (weight_cache_entries.h)
        out = *h.entries.nvfp4;
        return true;
    }
    if (h.primary_tier != StorageTier::NVFP4_LINEAR || h.payload.nvfp4.data == nullptr)
        return false;
    out.packed_data  = h.payload.nvfp4.data;
    out.micro_scales = h.payload.nvfp4.block_scales;
    out.tensor_scale = (h.payload.nvfp4.tensor_scale != nullptr)
                           ? *h.payload.nvfp4.tensor_scale
                           : 1.0f;
    out.N = svc_.model->config().vocab_size;
    out.K = svc_.model->config().d_model;
    return true;
}

// Folds scattered arch-specific overlay rules into one pass over the plan,
// so the plan reproduces what the legacy builders do (precondition for
// making builders plan-driven without changing behaviour). Driven by the
// Phase-4 plan/actual parity diagnostic: a rule is added only where parity shows a real (non-budget)
// disagreement.
void QuantPipeline::apply_arch_rules_(StoragePlan& plan, const ModelConfig& cfg) const {
    // FP8 prefill unavailable (sm_120 cuBLAS, and disabled for gemma/GDN): the
    // FP8-floor kinds (WK/WV/QKV_FUSED) the plan picked from the kind table fall
    // back to FP16 at build time. Encode that so the plan matches. FP8 checkpoint weights keep the
    // FP8 tier: Phase 1a serves them, no FP16 copy.
    const QType keep_fp8 = QType::FP8_E4M3;
    if (!wcache_->use_fp8) {
        for (auto& e : plan.entries)
            if (e.tier == StorageTier::FP8 && e.source_qtype != keep_fp8)
                e.tier = StorageTier::FP16;
    }

    // LM head -> NVFP4 per the #982 net rule: the kind table caps LM_HEAD at
    // FP16 so the plan can't pick NVFP4 itself, but the legacy path quantizes
    // it to an NVFP4 decode cache. This plan site serves only NATIVE (BF16/F16)
    // heads; quantized GGUF heads route through the phase-3 collector's
    // size/arch-gated auto rule. GDN/SSM hybrids keep FP16 unless nvfp4_lm_head_gdn.
    if (pre_dequant_internal::nvfp4_lm_head_enabled(
            lm_head_mode(dispatch_policy().gemm.nvfp4_lm_head), /*quantized_source=*/false,
            model_->output_proj().qtype, model_->profile().is_dense, cfg.d_model,
            /*is_gdn_hybrid=*/false,
            pre_dequant_internal::fp8_lm_head_wanted(lm_head_mode(dispatch_policy().gemm.nvfp4_lm_head),
                                                     *model_))) {
        bool is_gdn = false;
        for (int i = 0; i < cfg.n_layers; i++) {
            const auto& L = model_->layer(i);
            if (L.ssm_in.data || L.ssm_out.data || L.gdn_gate.data) {
                is_gdn = true;
                break;
            }
        }
        if (!is_gdn || dispatch_policy().gemm.nvfp4_lm_head_gdn) {
            for (auto& e : plan.entries)
                if (e.kind == TensorKind::LM_HEAD)
                    e.tier = StorageTier::NVFP4_LINEAR;
        }
    }

    // gemma-3 (#959): NVFP4-tier entries get an FP16 companion; Phase 3 skips from-scratch
    // builds, which keeps the tied LM head on Q6_K (NVFP4 head: +546 MiB, tg +2.1 %). The
    // from-scratch <pad>/IMA corruption no longer reproduces (degen_suite 33/0, 2026-10-14).
    if (model_->profile().is_gemma3) {
        for (auto& e : plan.entries) {
            if (e.tier == StorageTier::NVFP4_LINEAR)
                e.fp16_companion = true;
        }
    }
    // Weights stored as FP8 on disk (Modelopt FP8 / MIXED_PRECISION) prefill FP8 x FP8 from the
    // checkpoint bytes (Phase 1a), no FP16 companion.
}

}  // namespace imp
