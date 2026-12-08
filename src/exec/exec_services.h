#pragma once

// The executor state a component split off GraphExecutor reads (B-173): references to the owning members,
// bound in GraphExecutor's member initializer, valid once init() filled them. A component never holds a
// GraphExecutor* or GraphExecutor&.

#include "core/dispatch_policy_fwd.h"
#include "core/qtype.h"
#include "core/tensor.h"
#include "exec/buffer_stamp.h"
#include "exec/hc_write_ledger.h"
#include "exec/smallm_xq_tag.h"
#include "memory/device_owned.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>
#include <vector>

namespace imp {

class Model;
class VRAMAllocator;
class WeightRegistry;
struct WeightCaches;
struct QuantScratch;
class Workspace;
class ActivationCalibrator;
struct GemmMode;
class LoraAdapter;
struct ControlVectorDevice;
struct SaeRowSpec;
struct LoopedDevice;
class LayerOffloadManager;
struct MoEWorkspace;
struct GemmaPliState;
struct InklingRuntime;
struct GdnWorkspace;
struct ExpertLRUCache;
class DeviceExpertCache;
struct Nvfp4DequantWorkspace;
struct NvFP4NormFoldOut;
struct NvFP4NormFoldIn;
struct LayerFacts;
struct PlanHints;
template <class T>
class StableSpan;

struct ExecServices {
    const Model* const& model;
    VRAMAllocator* const& vram;  // set_vram_allocator: small-M scratch growth
    WeightRegistry& registry;
    WeightCaches& wcache;
    QuantScratch& qscratch;
    Workspace& ws;  // T2 arena: small-M scratch slices, graph generation
    const std::unique_ptr<ActivationCalibrator>& calib;
    const QType& compute_dtype;
    const float& norm_w_off;
    const int& cur_layer;      // forward_logits: keys calibration entries
    const GemmMode& cur_mode;  // forward_logits: every GemmContext of this forward
    const int& fp8x8_min_rows;
    int& fp32_tail_layer;  // fp32_tail_fused_ sets it, the forward skips layer_out_scale there
    // lora, cvec, sae_rows: steering/ sets them (set_lora, set_control_vector, set_sae_rows).
    const LoraAdapter*& lora;
    const ControlVectorDevice*& cvec;
    std::vector<SaeRowSpec>& sae_rows;
    std::shared_ptr<LoopedDevice>& looped;  // layer_extras/ installs it (looped_install)
    LayerOffloadManager* const& offload_mgr;
    const DispatchPolicy* const& policy;
    const DeviceOwned<void>& fp32_accum_buf;
    const Tensor& fp32_hidden;
    const Tensor& hidden;
    const Tensor& residual;
    const Tensor& norm_out;
    // Qwen4Exp gated residual: holds_input() = hc_read_ wrote the block input into residual (hc_mixed
    // aliases it) and norm_out, so the block skips its r = h save and identity pre-norm copy; the block
    // owes one hc_write until hc_write_ or the MoE tail (moe_post_fused.h) pays it (hc_write_ledger.h).
    HcWriteLedger& hc_ledger;
    MoEWorkspace& moe;    // moe/ writes the routing, staging and diagnostic buffers
    GemmaPliState& gpli;  // layer_extras/ allocates and frees it
    BufferStamp<PrenormPayload>& prenorm;
    SmallMXqTag& smallm_xq_tag;
    BufferStamp<unsigned long long*>& norm_fold;
    const bool& initialized;      // ExecSampler: entry points no-op before init()
    const int& max_logit_tokens;  // LM-head batch rows, max(max_batch_size, 8)
    const Tensor& logits;         // [max_logit_tokens, vocab] FP32 forward logits
    // lm_head_fp8_: a lookahead row takes its stored logits; steering/: LoRA scratch size,
    // InklingRuntime::lora
    const std::unique_ptr<InklingRuntime>& inkling;
    const int& max_tokens;  // steering/: LoRA prefill scratch rows
    // attention/: sparse prefill scratch, the output gate and MLA head gate borrow of the SSM z buffer,
    // the Gemma-4 V-norm ones, the RoPE tables, the absorbed-MLA cache length
    const int& kv_block_size;
    Tensor& ssm_z_buf;  // workspace/ carves it, with the ssm_* views below
    void* const& v_norm_ones;
    const float (&yarn_corr_dims)[2];
    const DeviceOwned<float>& longrope_short_freqs;
    const DeviceOwned<float>& longrope_long_freqs;
    const int& longrope_orig_max_pos;
    const int& mla_absorb_max_seq;
    // recurrent/: row count, dump step, SSM slot map, ssm_* views, GDN workspaces
    const int& cur_n_tokens;
    const int& cur_decode_step;
    std::vector<int>& ssm_layer_map;  // layer_extras/ looped_install rebuilds it
    Tensor& ssm_proj_buf;
    Tensor& ssm_xBC_buf;
    Tensor& ssm_y_buf;
    Tensor& ssm_out_buf;
    Tensor& ssm_dt_buf;
    Tensor& gdn_fused_proj_buf;
    GdnWorkspace& gdn_ws;
    // moe/: expert LRU + device caches, hc streams (prefetch), MoE flags, legacy prefill dequant scratch
    ExpertLRUCache& expert_cache;
    DeviceExpertCache& dev_expert_cache;
    const Tensor& hc_hidden;
    const bool& has_moe;
    const int& max_expert_eff;
    Nvfp4DequantWorkspace& nvfp4_dequant_ws;
    // layer_extras/: the Qwen4Exp hc_* scratch the PLE block borrows (hc_hidden above, normed, mix
    // weights, mixed)
    const Tensor& hc_normed;
    const Tensor& hc_mixw;
    const Tensor& hc_mixed;
    const Tensor& hc_inj;  // moe/: the MoE decode tail runs hc_write (moe_post_fused.h)
    // workspace/: the layer facts init() builds (has_moe, max_expert_eff above are two of them), the FFN
    // phase views
    const LayerFacts& facts;
    Tensor& gate_out;
    Tensor& up_out;
    Tensor& swiglu_out;
    Tensor& ffn_out;
    // QuantPipeline: build() plan hints; expert cache sizing allocate_auxiliary_buffers set, regrow raises
    PlanHints& hints;
    size_t& expert_cache_budget;
    const size_t& expert_cache_slot_raw;
    const bool& expert_cache_nvfp4_slots;
    const std::vector<bool>& expert_cache_layers;
    const QType& kv_plan_dtype;
    const int& kv_ctx_tokens;
    const int& kv_ctx_batch;
    const int& kv_keep_tokens;  // regrow: KV tokens kept free, 0 = kv_ctx_tokens

    [[nodiscard]] const DispatchPolicy& dispatch_policy() const noexcept {
        return dispatch_policy_or_default(policy);
    }
    // [n_tokens, cols] view of a [max_tokens, cols] buffer; touches the small-M, prenorm and norm-fold
    // stamps on it (executor_workspace_config.cpp).
    [[nodiscard]] Tensor view_tokens(const Tensor& buf, int n_tokens) const;
    // The entry view of norm_out at a block: carries the prenorm and norm-fold stamps aimed at it.
    [[nodiscard]] Tensor block_norm_view(int n) const;
    // A null pre-norm weight (Qwen4Exp blocks): no = h, skipped when hc_read_ already wrote norm_out.
    void identity_prenorm(const Tensor& h, const Tensor& no, cudaStream_t stream) const;
};

}  // namespace imp
