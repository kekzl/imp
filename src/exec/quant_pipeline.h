#pragma once

#include "core/dispatch_policy_fwd.h"  // X-4: readers include core/dispatch_policy.h

#include "core/tensor.h"               // Tensor, QType (used by Nvfp4DecodeContext + signatures)
#include "core/config/lm_head_mode.h"  // LmHeadMode
#include "exec/exec_services.h"
#include "exec/storage_planner.h"   // StoragePlan, PlanHints, StorageTier
#include "exec/weight_handle.h"      // WeightRegistry
#include <cuda_runtime.h>
#include <array>
#include <functional>
#include <cstddef>
#include <vector>
#include <unordered_set>
#include <utility>

namespace imp {

class Model;
class VRAMAllocator;
struct ModelConfig;
struct VRAMBudget;     // defined in runtime/vram_budget.h
struct Fp8SidecarScope;  // exec/fp8_decode_sidecar.h
struct WeightCaches;   // defined in exec/executor.h
struct QuantScratch;
struct MoEWorkspace;
struct NvFP4QuantResult;  // quant/nvfp4_quant.h

// Per-call state for QuantPipeline::pre_dequant_phase3_nvfp4_decode_().
// Bundles the locals shared between sub-phase helpers — exclusion set,
// candidate entries, mode string, MoE-cache accumulators.
struct Nvfp4DecodeContext {
    // One entry per weight that may receive NVFP4 quantization. Populated by
    // the collect phase; consumed by the mode-1 / mode-2 / second-pass phases.
    struct Entry {
        const void* orig_ptr{};
        Tensor weight;
        QType qtype{};
        bool from_scratch{};
    };

    std::unordered_set<const void*> exclude_ptrs;
    std::vector<Entry> entries;
    const char* mode_str = "";          // "additive" or "only", set early
    size_t moe_budget = 0;              // initialised before the MoE-cache phase
    int    nvfp4_moe_count = 0;         // populated by the MoE-cache phase
    size_t nvfp4_moe_total = 0;
    size_t nvfp4_moe_ms_freed = 0;      // duplicated per-expert micro-scales freed (borrow path)
    int nvfp4_moe_partial_skipped = 0;  // GGUF MoE layers left uncached: not all projections eligible
    // Shared VRAM safety reserve for mode 2 paths (dense incremental, SfAtom NVFP4, MoE
    // expert caching), computed once from the model's actual attention layout. Replaces the
    // previous total_mem/10 heuristic, which over-reserved and starved the dense NVFP4
    // cache.
    size_t safety_reserve = 0;
    // GGUF mode 2: VRAMBudget::weight_cache_grant_bytes, shared by the dense and MoE NVFP4 caches.
    size_t cache_grant = static_cast<size_t>(-1);
    size_t nvfp4_dense_bytes = 0;  // dense mode-2 NVFP4 bytes built, charged against cache_grant
};

// Init-time weight-quantization pipeline, extracted from GraphExecutor (D2). Runs once
// via build(); fills the four long-lived caches (owned by the caller) and owns only the
// build-only StoragePlan + decode context. The forward hot path reads the caches
// unchanged (byte-identical).
class QuantPipeline {
public:
    explicit QuantPipeline(ExecServices svc) : svc_(svc) {}
    // Takes back the cache-family totals build() noted (MemAccount), so the next engine in the
    // process starts from a ledger without them.
    ~QuantPipeline();
    QuantPipeline(const QuantPipeline&) = delete;
    QuantPipeline& operator=(const QuantPipeline&) = delete;
    QuantPipeline(QuantPipeline&&) = delete;
    QuantPipeline& operator=(QuantPipeline&&) = delete;

    // Runs the full init-time quantization pipeline once. Populates the four
    // long-lived caches (owned by the caller) from the model's weights; owns the
    // transient StoragePlan + decode context internally.
    void build(const Model& model, const DispatchPolicy& rcfg, VRAMAllocator& alloc, const VRAMBudget& budget,
               cudaStream_t stream, WeightCaches& wcache, QuantScratch& qscratch, WeightRegistry& registry,
               PlanHints& hints, MoEWorkspace& moe, int max_tokens);

    // Pre-dequantize quantized weights to FP16 on GPU for fast prefill GEMM.
    // Must be called AFTER model weights are uploaded to GPU.
    // budget: VRAM budget with per-phase caps computed by Engine::plan_vram_budget().
    void pre_dequant_weights(cudaStream_t stream, const VRAMBudget& budget);
    // NVFP4 view of the LM head for the MTP draft chain's M=1 logits GEMV:
    // fills `out` from the secondary decode cache or the native-NVFP4 registry
    // tier (same sources the decode-path LM head uses). False when the LM head
    // isn't NVFP4-served; callers then keep the FP16 GEMV. Returned pointers borrow executor storage, do not
    // free.
    [[nodiscard]] bool lm_head_nvfp4_view(NvFP4QuantResult& out) const;
    // Expert LRU cache sizing; allocate_auxiliary_buffers calls these before build().
    [[nodiscard]] size_t expert_cache_full_bytes_(size_t slot_raw) const;
    [[nodiscard]] std::vector<bool> host_expert_layers_() const;
    [[nodiscard]] size_t expert_cache_ctx_slack_bytes_() const;

private:
    ExecServices svc_;
    size_t ssm_pool_bytes_ = 0;  // VRAMBudget::ssm_footprint_bytes: lazy state slots, committed while serving
    size_t library_reserve_pending_ = 0;  // VRAMBudget::library_reserve_bytes: claimed on the first forward
    void regrow_expert_cache_();
    [[nodiscard]] size_t expert_cache_free_slack_bytes_() const;
    [[nodiscard]] size_t kv_bytes_per_token_() const;

    // Build context (set at the top of build(); the phase methods read these
    // exactly as they read the same-named GraphExecutor members today).
    const Model* model_ = nullptr;
    VRAMAllocator* vram_alloc_ = nullptr;
    const DispatchPolicy* dispatch_policy_ = nullptr;
    WeightCaches* wcache_ = nullptr;
    QuantScratch* qscratch_ = nullptr;
    WeightRegistry* registry_ = nullptr;
    PlanHints* hints_ = nullptr;
    MoEWorkspace* moe_ = nullptr;
    int max_tokens_ = 0;   // workspace max token count (build-time scratch sizing)

    // Accessor mirroring GraphExecutor::dispatch_policy(): both call the shared helper of
    // core/dispatch_policy_fwd.h, so the moved phases' call sites stay byte-identical.
    const DispatchPolicy& dispatch_policy() const noexcept {
        return dispatch_policy_or_default(dispatch_policy_);
    }

    // Owned build-only state.
    StoragePlan storage_plan_;
    std::vector<std::pair<const char*, size_t>> noted_totals_;  // MemAccount notes of build()

    // --- moved phase / helper declarations (verbatim from executor.h) ---
    // Stage 1.2: fold the scattered arch-specific overlay rules into one pass
    // over the freshly-built plan, so the plan matches the legacy builders.
    void apply_arch_rules_(StoragePlan& plan, const ModelConfig& cfg) const;

    void pre_dequant_phase0_promote_nvfp4_sidecars_(const ModelConfig& cfg, cudaStream_t stream);
    void pre_dequant_phase0b_register_prequant_nvfp4_(const ModelConfig& cfg, cudaStream_t stream);
    // Phase 1a (native FP8 prefill): FP8 checkpoint weights become primary FP8 entries on
    // their own bytes, no FP16 copy. Lives in pre_dequant_phase1_fp16_cache.cpp.
    void pre_dequant_phase1a_native_fp8_(const ModelConfig& cfg, cudaStream_t stream);
    void pre_dequant_phase1_fp16_cache_(const ModelConfig& cfg, const VRAMBudget& budget,
                                        size_t& remaining_budget, cudaStream_t stream);
    void pre_dequant_phase2_fp8_cache_(const ModelConfig& cfg, const VRAMBudget& budget,
                                       size_t& remaining_budget, cudaStream_t stream);
    // FP8 E4M3 decode sidecar for native-precision GDN/SSM projections
    // (SSM FP8 sidecar) — lives in pre_dequant_phase2_fp8_cache.cpp.
    void pre_dequant_phase2b_fp8_ssm_sidecar_(const ModelConfig& cfg, cudaStream_t stream);
    // gemm.i8_attn_proj: I8B32 decode copies of the F16 q/k/v/o, called first by phase 2b (same file).
    void pre_dequant_phase2b_i8b32_attn_(const ModelConfig& cfg, const Fp8SidecarScope& scope,
                                         cudaStream_t stream);
    // Phase 2c: per-row FP8 E4M3 LM head (gemm.nvfp4_lm_head=fp8), pre_dequant_fp8_lm_head.cpp.
    void fp8_lm_head_cache_(cudaStream_t stream);
    void adopt_checkpoint_fp8_lm_head_(LmHeadMode mode);  // per-row FP8 checkpoint head (#2479)
    void pre_dequant_phase3_nvfp4_decode_(const ModelConfig& cfg, const VRAMBudget& budget,
                                          size_t& remaining_budget, cudaStream_t stream);
    // Sub-phase helpers for pre_dequant_phase3_nvfp4_decode_. Each operates
    // on a shared Nvfp4DecodeContext; the orchestrator above calls them in
    // sequence, mirroring the legacy monolithic body.
    void nvfp4_decode_collect_candidates_(const ModelConfig& cfg, Nvfp4DecodeContext& dctx);
    void nvfp4_decode_cache_fp16_lm_head_(const ModelConfig& cfg, cudaStream_t stream);
    void mtp_draft_lm_head_nvfp4_(cudaStream_t stream);  // FP8-served head: NVFP4 copy for MTP drafts
    // Phase 3d: NVFP4 prefill copies of F16 GDN in/gate/out (gemm.nvfp4_gdn_proj_prefill).
    void nvfp4_prefill_cache_gdn_projections_(const ModelConfig& cfg, cudaStream_t stream);
    void nvfp4_decode_quantize_mode2_(cudaStream_t stream, Nvfp4DecodeContext& dctx);
    void nvfp4_decode_quantize_mode1_(size_t& remaining_budget, cudaStream_t stream,
                                      Nvfp4DecodeContext& dctx);
    void nvfp4_decode_free_fp16_and_migrate_fp8_(size_t& remaining_budget, cudaStream_t stream,
                                                 Nvfp4DecodeContext& dctx);
    void nvfp4_decode_second_pass_(const VRAMBudget& budget, cudaStream_t stream,
                                   Nvfp4DecodeContext& dctx);
    void nvfp4_decode_convert_sfatom_(const ModelConfig& cfg, const VRAMBudget& budget,
                                      size_t& remaining_budget, cudaStream_t stream);
    void alloc_mxfp4_gemm_scratch_(const ModelConfig& cfg);
    void nvfp4_decode_mxfp4_fp16_fallback_(const ModelConfig& cfg, cudaStream_t stream);
    void nvfp4_decode_cache_moe_experts_(const ModelConfig& cfg, const VRAMBudget& budget,
                                         size_t& remaining_budget, cudaStream_t stream,
                                         Nvfp4DecodeContext& dctx);
    [[nodiscard]] bool cache_moe_native_nvfp4_(Tensor& packed, std::vector<Tensor>& experts, cudaStream_t stream,
                                 Nvfp4DecodeContext& dctx, bool& moe_budget_exhausted,
                                 size_t& moe_logical_avail);
    // GGUF re-quant of one MoE layer {gate, up, down}: whole layer or nothing.
    void cache_moe_layer_gguf_(int layer, std::array<const Tensor*, 3> gud, std::array<bool, 3> cached,
                               size_t moe_budget, cudaStream_t stream, Nvfp4DecodeContext& dctx,
                               bool& moe_budget_exhausted);
    void gpt_oss_convert_moe_experts_(const ModelConfig& cfg, Nvfp4DecodeContext& dctx);
    void pre_dequant_phase3c_standalone_mxfp4_(const ModelConfig& cfg, cudaStream_t stream);
    void pre_dequant_phase4_tensor_registry_(const ModelConfig& cfg, cudaStream_t stream);
    void pre_dequant_phase4b_drop_redundant_sources_(const ModelConfig& cfg, cudaStream_t stream);
    // Phase 4b: free F16 q/k/v/o with an FP8 row-scale sidecar (host-resident experts), returns the count.
    int release_f16_attn_sources_(const ModelConfig& cfg, cudaStream_t stream);
    [[nodiscard]] bool ensure_released_scratch_(size_t bytes);
    // Phase 4b: the source of an FP8 or NVFP4 served LM head, freed through the phase's one free site.
    void release_lm_head_source_(cudaStream_t stream, const std::function<void(Tensor&)>& free_source);
    // Phase 4c: pin the IMMA planes of dense Q8_0 weights, free their source.
    void pre_dequant_phase4c_q8_planes_only_(const ModelConfig& cfg, cudaStream_t stream);
    void free_source_(Tensor& t, cudaStream_t stream);
};

}  // namespace imp
