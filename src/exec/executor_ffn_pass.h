#pragma once

// Per-call state and phases of GraphExecutor::run_ffn (executor_ffn.cu). A friend, not members:
// GraphExecutor is pinned by the class-size gate. Built on the stack once per layer call; no heap
// allocation, no virtual call.

#include "exec/executor.h"
#include "exec/gemm_context.h"

namespace imp {

struct FfnLayerPass {
    FfnLayerPass(GraphExecutor& e, int l, cudaStream_t st) : ex(e), layer(l), stream(st) {}

    GraphExecutor& ex;
    const int layer;
    const cudaStream_t stream;
    const ModelConfig& cfg = ex.model_->config();
    const TransformerLayer& ly = ex.model_->layer(layer);

    int n = 0;
    float eps = 0.0f;
    Tensor h, r, no, go, uo, so, fo;

    // Down-projection plan (plan_down_fusion_*).
    const Tensor* ffn_norm_w = nullptr;
    bool has_post_ffn_norm = false;
    bool using_fp32_accum = false;
    const WeightHandle* hwd = nullptr;
    StorageTier wd_tier = StorageTier::Undefined;
    bool will_fuse_down_mxfp4 = false;
    const NvFP4CacheEntry* wd_nv_e = nullptr;
    bool wd_nvfp4_secondary = false;
    bool will_fuse_down_nvfp4 = false;
    bool will_fuse_down_residual = false;
    bool will_fuse_down_beta1 = false;
    bool will_fuse_down_dequant_beta1 = false;
    GemmContext ctx;

    void run();
    void bind_views();
    void set_l2_hint();
    void plan_down_fusion_m1();
    void plan_down_fusion_beta1();
    void save_residual_if_unfused();
    [[nodiscard]] const WeightHandle* handle_of(TensorID id) const {
        return (id != kInvalidTensorID) ? &ex.registry_.handle(id) : nullptr;
    }
    void gate_up();
    void gate_up_mxfp4(const WeightHandle* hwg, const WeightHandle* hwu);
    void gate_up_nvfp4(const WeightHandle* hwg, const WeightHandle* hwu, const NvFP4CacheEntry* nv_g_e,
                       const NvFP4CacheEntry* nv_u_e);
    void gate_up_dp4a(block_q8_1* q8, int d);
    void gate_up_gemm(const WeightHandle* hwg, const WeightHandle* hwu);
    void down();
    void down_mxfp4();
    void down_nvfp4();
    void down_dp4a_residual(block_q8_1* q8);
    void down_fp32_post_norm_or_gemm(block_q8_1* q8);
    void down_gemm();
    void lora_down();
};

}  // namespace imp
