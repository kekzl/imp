#pragma once

#include "core/tensor.h"
#include "core/qtype.h"          // QType
#include "compute/moe_routing.h"         // MoeRoutingOwned
#include "exec/expert_cache.h"           // kExpertProjCount
#include "exec/gemm_mode.h"              // GemmMode
#include "exec/nvfp4_expert_offload.h"  // StagedProj
#include "model/model_config.h"         // TransformerLayer
#include <cstddef>

namespace imp {

// Per-call state for GraphExecutor::run_moe_ffn(): bundles locals previously captured by
// the monolithic body so each MoE phase helper takes one MoeFfnContext& instead of a
// 20-arg parameter list. Populated by moe_ffn_phase1/2/...; later phases read/mutate it.
struct MoeFfnContext {
    // Shape / dtype parameters
    int n = 0;
    int d = 0;
    int ne = 0;
    int top_k = 0;
    int eff = 0;
    int expanded = 0;
    float eps = 0.f;
    size_t es = 0;
    GemmMode mode;  // this forward's mode, from run_moe_ffn's GemmContext (audit D-7)

    // Tensor views (point at hidden_, residual_, norm_out_ for the current step)
    Tensor h{};
    Tensor r{};
    Tensor no{};

    // Path-selection flags computed during setup/routing
    bool nvfp4_covers_layer = false;
    bool will_skip_residual_copy = false;
    bool gemma4_fp32_norm = false;
    bool moe_use_fp32_residual = false;
    bool moe_fused_norm_q8 = false;
    bool fp32_gate_logits_ready = false;
    bool router_prenormed = false;  // fp32_post_attn_fused_ wrote the router input (moe_take_prenorm_)
    bool will_decode_fast = false;
    bool slot_path = false;  // run_moe_decode_fast serves the call: one row, or rows of device_slot_rows_ok
    bool non_gated_experts = false;
    bool use_packed_dequant = false;
    QType up_qtype = QType::F16;

    // Routing result + transient buffers carried across phases
    MoeRoutingOwned routing;      // owners filled only by the allocating moe_topk_gating (no routing pool)
    bool residual_fused = false;  // true when decode-fast / fused scatter already added residual
    bool post_fused = false;      // moe_post_fused added the shared expert and the residual: phase 8 is done
    // gpt-oss down bias [ne,d] the expert path left for the fused scatter to add (#2466); null = none.
    const void* scatter_down_bias = nullptr;

    // True if moe_gather already populated moe_.gathered for this call. Set false when the
    // grouped NVFP4 device-args path will fire (it consumes sorted_token_ids directly, no
    // gathered intermediate needed); if that path falls back to legacy, moe_gather runs
    // lazily and flips this back to true. Default true so unchecked paths see it populated.
    bool moe_gather_done = true;
    // moe_route_permute_quant (phase 3) wrote the grouped NVFP4 gate/up input, no zero pass (GateUpInput).
    bool gate_up_quantized = false;
    // The prefill path left gathered input and gate/up outputs expert-sorted in moe_ (FP16 batch,
    // grouped NVFP4, NVFP4 dequant): the per-expert calibration statistics read them.
    bool experts_sorted_fp16 = false;

    // Host-resident NVFP4 experts staged into the device buffer for THIS layer. Filled by
    // whichever prefill path reaches the layer first, reused by later ones: a layer
    // transfers once even when the grouped NVFP4 attempt falls through to legacy.
    StagedProj staged[kExpertProjCount]{};
    bool staged_done = false;
    // Chunked staging (kMoeStageExpertChunks > 1): the grouped NVFP4 dispatch stages expert blocks
    // itself, gate+up then down; `staged` stays empty, so a legacy fallback runs unstaged.
    bool staged_blocks = false;
    // This layer's alpha row in MoEWorkspace::layer_stage_alpha, set with staged_done / staged_blocks.
    float* staged_alpha = nullptr;
};

// Implies phase 7 takes the token-centric fused scatter, the only scatter adding scatter_down_bias.
[[nodiscard]] inline bool moe_scatter_can_add_down_bias(const MoeFfnContext& ctx, QType compute_dtype) {
    return ctx.routing.token_to_expanded != nullptr && compute_dtype == QType::F16 &&
           ctx.routing.expert_indices.data != nullptr;
}

// The packed-stack NVFP4 MoE entry Phase 4 bound for one projection (audit D-3); null = none.
[[nodiscard]] inline const NvFP4MoEQuantResult* nvfp4_moe_entry(const TransformerLayer& ly, ExpertProj p) {
    switch (p) {
        case ExpertProj::Gate:
            return ly.nvfp4_moe_gate_ptr;
        case ExpertProj::Up:
            return ly.nvfp4_moe_up_ptr;
        case ExpertProj::Down:
            return ly.nvfp4_moe_down_ptr;
    }
    return nullptr;
}

}  // namespace imp
