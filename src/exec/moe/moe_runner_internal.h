#pragma once

#include "core/tensor.h"
#include "compute/activation.h"
#include "compute/gemm.h"
#include "compute/ssm.h"
#include "quant/dequant_gpu.h"
#include "exec/expert_cache.h"
#include "exec/moe_workspace.h"
#include "exec/moe_ffn_context.h"
#include "compute/moe_routing.h"
#include "exec/nvfp4_expert_offload.h"
#include "model/model_config.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace imp {

struct ExecServices;
struct MoeRouteQuantOut;  // compute/moe_route_quant.h

// Decode rows bound for the grouped NVFP4 path: the gate/up quantize the routing permute launch also writes
// (moe_runner_batch.cu); x == nullptr = none.
[[nodiscard]] MoeRouteQuantOut gate_up_route_quant(const ExecServices& svc, int layer,
                                                   const MoeFfnContext& ctx, bool grouped_rows);

// moe_gather into ws.gathered unless ctx.moe_gather_done: a path that reads it after moe_skip_gather_ skipped
// it.
inline void moe_gather_if_skipped(MoEWorkspace& ws, QType dt, MoeFfnContext& ctx, cudaStream_t stream) {
    if (ctx.moe_gather_done)
        return;
    int64_t gath_shape[2] = {static_cast<int64_t>(ctx.expanded), static_cast<int64_t>(ctx.d)};
    Tensor gathered(ws.gathered.data, dt, 2, gath_shape, true);
    moe_gather(ctx.no, ctx.routing, gathered, stream);
    ctx.moe_gather_done = true;
}

// Several MoE prefill paths read routing metadata on the host (D2H+sync)
// to size per-expert GEMMs. Under an active stream capture that sync fails
// SILENTLY, the host reads uninitialized offsets, and the recorded graph
// launches expert GEMMs with garbage geometry -> misaligned address at
// launch (#855 class, root-caused on Nemotron-H NVFP4 in #847). Only the
// grouped NVFP4 device-args path records cleanly; every host-args path must fail the capture loudly (#858).
inline void moe_host_args_capture_guard(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone)
        throw std::runtime_error(
            "MoE host-args prefill path reads routing on the host — not graph-capturable");
}

// Host-args readback status (D2H copy or its sync): on failure the host routing is unwritten.
// Throws like the capture guard, so no GEMM is sized from it; lands in BatchingEngine::step()'s catch.
inline void moe_host_args_ok_or_throw(cudaError_t err, const char* where) {
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("MoE host-args readback failed (") + cudaGetErrorString(err) +
                                 ") in " + where);
}

inline void apply_expert_activation(void* gate_data, void* up_data, void* swiglu_data, bool non_gated,
                                    int64_t rows, int64_t eff, QType compute_dtype, FFNActivation act_type,
                                    cudaStream_t stream) {
    int64_t act_shape[2] = {rows, eff};
    if (non_gated) {
        Tensor up_t(up_data, compute_dtype, 2, act_shape, true);
        relu_sqr_inplace(up_t, stream);
    } else {
        Tensor g(gate_data, compute_dtype, 2, act_shape, true);
        Tensor u(up_data, compute_dtype, 2, act_shape, true);
        Tensor a(swiglu_data, compute_dtype, 2, act_shape, true);
        if (act_type == FFNActivation::GEGLU)
            geglu(g, u, a, stream);
        else if (act_type == FFNActivation::GPT_OSS_GLU)
            gpt_oss_glu(g, u, a, stream);
        else
            swiglu(g, u, a, stream);
    }
}

// n == 1 MoE decode: Q8_1 activations (dp4a) only when every packed expert tensor has a dp4a arm,
// else FP16 activations (F16 experts have no dp4a arm). Shared by the dispatch and run_moe_decode_fast.
[[nodiscard]] inline bool moe_decode_uses_dp4a(const TransformerLayer& ly, bool q8_1_buffers) {
    auto arm = [](const Tensor& t) { return t.data == nullptr || moe_dp4a_decode_supported(t.qtype); };
    return q8_1_buffers && arm(ly.expert_gate_packed) && arm(ly.expert_up_packed) &&
           arm(ly.expert_down_packed);
}

inline size_t expert_stride(const Tensor& packed, QType qtype) {
    int64_t rows = packed.shape[1];
    int64_t cols = packed.shape[2];
    return static_cast<size_t>(rows) * qtype_row_bytes(qtype, cols);
}

// Can the fused MoE decode kernels address host-resident experts through
// the LRU cache's per-layer slot pool (base+idx*stride, idx=slot index)?
// Lives here because the DISPATCH predicate and run_moe_decode_fast must
// agree exactly, else a host pointer reaches a kernel. One definition, two
// call sites. The whole working set must fit the layer's pool (#1365), or one projection's loads evict
// another's.
[[nodiscard]] inline bool host_expert_pool_ready(const Tensor& up_packed, int layer,
                                                 const ExpertLRUCache& cache, const MoEWorkspace& moe,
                                                 int top_k) {
    return (!up_packed.on_device && cache.layer_cached(layer) && cache.n_slots_ > 0 &&
            cache.pool_ != nullptr && cache.slot_size_ > 0 && moe.d_slot_idx.get() != nullptr &&
            moe.d_slot_idx_count >= kExpertProjCount * top_k &&
            cache.slots_per_layer_ >= kExpertProjCount * top_k);
}

// Weaker form for the LEGACY (prefill) path: stages one expert at a time
// and consumes it before the next, so it needs neither the slot-index
// buffer nor 3*top_k slots (stream ordering already keeps a refill behind
// its reader). Just needs a pool that carries NVFP4 slots at all.
[[nodiscard]] inline bool nvfp4_host_pool_ready_for_staging(const ExpertLRUCache& cache, int layer) {
    return (cache.nvfp4_slots_ && cache.layer_cached(layer) && cache.d_slot_scales_ != nullptr &&
            cache.pool_ != nullptr && cache.slot_size_ > 0 && cache.slots_per_layer_ >= kExpertProjCount);
}

// Same question for NVFP4 experts, two extra requirements over GGUF: the
// pool must be initialised with NVFP4 slots (wider: packed weights AND
// micro-scales), and the per-slot tensor-scale mirror must exist (fused kernels index it by slot number).
[[nodiscard]] inline bool nvfp4_host_pool_ready(const ExpertLRUCache& cache, int layer,
                                                const MoEWorkspace& moe, int top_k) {
    return (cache.nvfp4_slots_ && cache.layer_cached(layer) && cache.d_slot_scales_ != nullptr &&
            cache.n_slots_ > 0 && cache.pool_ != nullptr && cache.slot_size_ > 0 &&
            moe.d_slot_idx.get() != nullptr && moe.d_slot_idx_count >= kExpertProjCount * top_k &&
            cache.slots_per_layer_ >= kExpertProjCount * top_k);
}

// Decode rows (moe_slot_rows_fit) of device-resident NVFP4 experts through the n == 1 GEMVs, slot j =
// row j / top_k: no permute, no activation quantize, same bits as each row alone.
[[nodiscard]] bool device_slot_rows_ok(const TransformerLayer& ly, int n, int top_k, QType compute,
                                       bool bias_glu);

// Does this layer's n==1 decode go to the host-resident NVFP4 slot path?
// ONE definition, three readers (can_decode_fast, the residual-fusion
// pre-check, run_moe_decode_fast) that must agree exactly. Deliberately
// does NOT look at expert_up_packed: that tensor is only stamped for
// device-resident experts, so checking it kept host-resident NVFP4 decode stuck in the slow serial path.
[[nodiscard]] inline bool nvfp4_host_decode_ready(const TransformerLayer& ly, int layer,
                                                  const ExpertLRUCache& cache, const MoEWorkspace& moe,
                                                  int top_k) {
    if (!nvfp4_host_pool_ready(cache, layer, moe, top_k))
        return false;
    const bool non_gated = (ly.expert_gate_packed.data == nullptr &&
                            (ly.expert_w_gate.empty() || ly.expert_w_gate[0].data == nullptr));
    return nvfp4_host_experts_servable(ly.expert_w_up) && nvfp4_host_experts_servable(ly.expert_w_down) &&
           (non_gated || nvfp4_host_experts_servable(ly.expert_w_gate));
}

struct ExecServices;
// run_moe_decode_rows_host_ serves the n rows with one resolve + gather + GEMV set.
[[nodiscard]] bool rows_share_one_resolve(const ExecServices& svc, int layer, int n, int top_k);
// Phase 7 of Qwen4Exp decode rows (n <= kMoeNvfp4DecodeRows) whose shared expert ran on the side stream:
// waits on join, then one moe_post_fused launch does the scatter, both phase-8 adds and hc_write when
// hc_read_ left the block input in residual. False: nothing launched, the old sequence runs. rows_down set:
// the routed outputs are [n * top_k, d] token-major (host decode rows, no scatter map), weights rows_weights.
[[nodiscard]] bool run_moe_post_fused(ExecServices& svc, MoeFfnContext& ctx, int layer, const void* shared,
                                      cudaEvent_t join, cudaStream_t stream, const void* rows_down = nullptr,
                                      const float* rows_weights = nullptr);

}  // namespace imp
