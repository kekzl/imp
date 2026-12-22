// MoE n == 1 decode fast path (NVFP4, dp4a and FP16 sub-paths, host-resident experts through the LRU slot
// pool) and the shared expert FFN. Moved out of executor_forward_moe_batch.cu (B-173 step 6).

#include "exec/moe/moe_runner.h"
#include "exec/moe/moe_runner_internal.h"
#include "exec/moe/moe_runner_kernels.cuh"
#include "exec/gemm/gemm_router.h"
#include "exec/gemm/smallm_producers.h"
#include "exec/gemm_context.h"
#include "exec/expert_batch_policy.h"
#include "exec/executor_debug.h"
#include "exec/executor_helpers.h"
#include "exec/executor_kernels.h"
#include "exec/nvfp4_expert_offload.h"
#include "model/model.h"
#include "compute/activation.h"
#include "compute/gemm.h"
#include "compute/layernorm.h"
#include "compute/moe_routing.h"
#include "quant/nvfp4_gemm.h"
#include "core/dispatch_policy.h"
#include "core/logging.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

namespace imp {

bool device_slot_rows_ok(const TransformerLayer& ly, int n, int top_k, QType compute, bool bias_glu) {
    const bool gated = ly.expert_gate_packed.data != nullptr ||
                       (!ly.expert_w_gate.empty() && ly.expert_w_gate[0].data != nullptr);
    return moe_slot_rows_fit(n, top_k) && compute == QType::F16 && !bias_glu &&
           ly.nvfp4_moe_up_ptr != nullptr && ly.nvfp4_moe_down_ptr != nullptr &&
           (!gated || ly.nvfp4_moe_gate_ptr != nullptr);
}

// gate and up of the routed slots, slot j on input row j / top_k. n > 1: the pair launch (or two single ones)
// instead of the fused kernel, which reads one shared row.
static void gate_up_slots(const TransformerLayer& ly, const int32_t* idx, const half* x, half* gate, half* up,
                          int eff, int d, int n, int top_k, cudaStream_t stream) {
    const NvFP4MoEQuantResult &g = *ly.nvfp4_moe_gate_ptr, &u = *ly.nvfp4_moe_up_ptr;
    if (n == 1) {
        gemv_nvfp4_moe_gate_up_fused(g, u, idx, x, gate, up, eff, d, top_k, stream);
        return;
    }
    const int nk = n * top_k;
    if (gemv_nvfp4_moe_decode_pair(g, idx, gate, u, idx, up, x, eff, d, d, nk, stream, top_k))
        return;
    gemv_nvfp4_moe_decode(g, idx, x, gate, eff, d, d, nk, stream, top_k);
    gemv_nvfp4_moe_decode(u, idx, x, up, eff, d, d, nk, stream, top_k);
}

void MoeRunner::run_moe_decode_fast(const MoeDecodeFastArgs& a) {
    const auto& [layer, stream, n, d, eff, top_k, routing_p, no_p, h_p, r_p, moe_use_fp32_residual,
                 moe_fused_norm_q8, will_skip_residual_copy, residual_fused_p] = a;
    const MoeRoutingResult& routing = *routing_p;
    const Tensor& no = *no_p;
    Tensor& h = *h_p;
    const Tensor& r = *r_p;
    bool& residual_fused = *residual_fused_p;
    const auto& cfg = svc_.model->config();
    const auto& ly = svc_.model->layer(layer);

    bool non_gated_experts = (ly.expert_gate_packed.data == nullptr &&
                              (ly.expert_w_gate.empty() || ly.expert_w_gate[0].data == nullptr));
    QType up_qtype = ly.expert_up_packed.qtype;

    const int32_t* expert_indices = static_cast<const int32_t*>(routing.expert_indices.data);
    const float* expert_weights = static_cast<const float*>(routing.expert_weights.data);

    half* norm_ptr = static_cast<half*>(no.data);
    half* gate_buf = static_cast<half*>(svc_.moe.expert_gate.data);   // [top_k, eff]
    half* up_buf = static_cast<half*>(svc_.moe.expert_up.data);       // [top_k, eff]
    half* act_buf = static_cast<half*>(svc_.moe.expert_swiglu.data);  // [top_k, eff]
    half* down_buf = static_cast<half*>(svc_.moe.expert_down.data);   // [top_k, d]

    const int nk = n * top_k;  // n > 1: device_slot_rows_ok, slot j reads input row j / top_k
    // NVFP4 MoE sub-path: takes FP16 input directly, no Q8_1 needed
    bool use_nvfp4_moe = (ly.nvfp4_moe_up_ptr != nullptr && ly.nvfp4_moe_down_ptr != nullptr);
    if (use_nvfp4_moe && !non_gated_experts)
        use_nvfp4_moe = (ly.nvfp4_moe_gate_ptr != nullptr);

    // Host-resident NVFP4 experts address the LRU cache's slot pool: Phase 3
    // builds nvfp4_moe_*_ptr only for device-resident experts, so without this
    // a host-resident layer reached a generic GEMM as raw bytes (#1403). An
    // NVFP4 expert is TWO ranges (packed || micro_scales), both bases pointing
    // into the same pool/stride; the tensor scale alone comes from the cache's
    // per-slot mirror, indexed by the same id as the weight. Layout: nvfp4_expert_offload.h.
    if (!use_nvfp4_moe && !svc_.model->profile().moe_expert_bias_glu &&
        nvfp4_host_decode_ready(ly, layer, svc_.expert_cache, svc_.moe, top_k)) {
        if (svc_.dev_expert_cache.layer_ready(layer))
            (void)fork_shared_expert_(layer, stream, d, no);  // joined in phase 8
        run_moe_decode_nvfp4_host({.layer = layer,
                                   .stream = stream,
                                   .d = d,
                                   .eff = eff,
                                   .top_k = top_k,
                                   .routing = &routing,
                                   .no = &no,
                                   .h = &h,
                                   .r = &r,
                                   .moe_use_fp32_residual = moe_use_fp32_residual,
                                   .will_skip_residual_copy = will_skip_residual_copy,
                                   .residual_fused = &residual_fused,
                                   .non_gated_experts = non_gated_experts,
                                   .defer_tail = true});
        return;
    }

    if (use_nvfp4_moe) {
        if (svc_.model->profile().moe_expert_bias_glu) {
            // gpt-oss (#547): per-expert biases on gate/up/down outputs + the
            // clamped GLU. The fused swiglu-down GEMV computes plain SwiGLU
            // inline - bypassed here in favor of explicit bias→GLU→down→bias.
            gemv_nvfp4_moe_gate_up_fused(*ly.nvfp4_moe_gate_ptr, *ly.nvfp4_moe_up_ptr, expert_indices,
                                         norm_ptr, gate_buf, up_buf, eff, d, top_k, stream);
            moe_add_expert_bias_indexed(gate_buf, ly.expert_gate_bias.data, expert_indices, top_k, eff,
                                        stream);
            moe_add_expert_bias_indexed(up_buf, ly.expert_up_bias.data, expert_indices, top_k, eff, stream);
            apply_expert_activation(gate_buf, up_buf, act_buf, /*non_gated=*/false, top_k, eff,
                                    svc_.compute_dtype, FFNActivation::GPT_OSS_GLU, stream);
            gemv_nvfp4_moe_decode(*ly.nvfp4_moe_down_ptr, expert_indices, act_buf, down_buf, d, eff,
                                  /*x_stride=*/eff, top_k, stream);
            moe_add_expert_bias_indexed(down_buf, ly.expert_down_bias.data, expert_indices, top_k, d, stream);
        } else if (!non_gated_experts) {
            gate_up_slots(ly, expert_indices, norm_ptr, gate_buf, up_buf, eff, d, n, top_k, stream);
            // Computes gated activation (silu(gate)*up) ONCE per element into act_buf,
            // then a plain bandwidth-bound down GEMV, instead of the fused
            // swiglu-decode kernel recomputing silu once per OUTPUT ROW (NR=8x
            // redundant, XU-bound): turns the down projection into a memory-bound GEMV.
            apply_expert_activation(gate_buf, up_buf, act_buf, /*non_gated=*/false, nk, eff,
                                    svc_.compute_dtype, cfg.ffn_activation, stream);
            gemv_nvfp4_moe_decode(*ly.nvfp4_moe_down_ptr, expert_indices, act_buf, down_buf, d, eff,
                                  /*x_stride=*/eff, nk, stream);
        } else {
            gemv_nvfp4_moe_decode(*ly.nvfp4_moe_up_ptr, expert_indices, norm_ptr, up_buf, eff, d,
                                  /*x_stride=*/d, nk, stream, /*x_group=*/top_k);
            int64_t act_shape[2] = {static_cast<int64_t>(nk), static_cast<int64_t>(eff)};
            Tensor up_t(up_buf, svc_.compute_dtype, 2, act_shape, true);
            relu_sqr_inplace(up_t, stream);
            gemv_nvfp4_moe_decode(*ly.nvfp4_moe_down_ptr, expert_indices, up_buf, down_buf, d, eff,
                                  /*x_stride=*/eff, nk, stream);
        }
        bool has_shared_expert = (ly.w_up_shared.data != nullptr);
        const void* res_ptr = (has_shared_expert || moe_use_fp32_residual)
                                  ? nullptr
                                  : (will_skip_residual_copy ? h.data : r.data);
        moe_weighted_sum_residual(down_buf, expert_weights, res_ptr, h.data, d, top_k, stream, n);
        if (!has_shared_expert && !moe_use_fp32_residual)
            residual_fused = true;
        return;
    }

    // Host-resident experts: fused MoE decode kernels read an expert as
    // base+idx*stride; with experts on host the contiguous array is the
    // cache's per-layer slot pool (fixed slot_size_), so idx becomes a slot
    // index, no new kernel, no staging copy. Requires the whole working set to fit the layer's pool.
    const bool host_experts = (ly.expert_up_packed.data != nullptr &&
                               host_expert_pool_ready(ly.expert_up_packed, layer, svc_.expert_cache, svc_.moe,
                                                      top_k));

    const void* gate_base = ly.expert_gate_packed.data;
    const void* up_base = ly.expert_up_packed.data;
    const void* down_base = ly.expert_down_packed.data;
    const int32_t* gate_idx = expert_indices;
    const int32_t* up_idx = expert_indices;
    const int32_t* down_idx = expert_indices;
    size_t slot_stride = 0;  // non-zero once the pool is the array
    bool pool_addressed = false;
    // The layer's pool is the expert array, d_slot_idx [gate | up | down] x top_k the indices.
    auto address_pool = [&] {
        char* layer_pool = svc_.expert_cache.layer_pool(layer);
        gate_base = up_base = down_base = layer_pool;
        gate_idx = svc_.moe.d_slot_idx.get();
        up_idx = svc_.moe.d_slot_idx.get() + top_k;
        down_idx = svc_.moe.d_slot_idx.get() + static_cast<ptrdiff_t>(2 * top_k);
        slot_stride = svc_.expert_cache.slot_size_;
        pool_addressed = true;
    };

    if (host_experts && svc_.dev_expert_cache.layer_ready(layer)) {
        // Device expert cache: routing, residency and the miss copies on the device (capture-safe).
        svc_.dev_expert_cache.resolve_and_stage(layer, expert_indices, top_k, 1, svc_.moe.d_slot_idx.get(),
                                                stream);
        address_pool();
    } else if (host_experts) {
        moe_host_args_capture_guard(stream);
        std::vector<int32_t> h_experts(top_k);
        moe_host_args_ok_or_throw(cudaMemcpyAsync(h_experts.data(), expert_indices,
                                                  static_cast<size_t>(top_k) * sizeof(int32_t),
                                                  cudaMemcpyDeviceToHost, stream),
                                  "decode fast host experts");
        moe_host_args_ok_or_throw(cudaStreamSynchronize(stream), "decode fast host experts");

        std::vector<int32_t> h_slots(static_cast<size_t>(kExpertProjCount) * top_k, -1);
        auto stage = [&](const Tensor& packed, ExpertProj proj, int off) -> bool {
            if (!packed.data)
                return true;  // non-gated model has no gate tensor
            size_t rb = qtype_row_bytes(packed.qtype, packed.shape[2]);
            size_t expert_raw = static_cast<size_t>(packed.shape[1]) * rb;
            for (int k = 0; k < top_k; ++k) {
                int e = h_experts[k];
                if (e < 0 || e >= packed.shape[0])
                    return false;
                const char* host_ptr = static_cast<const char*>(packed.data) +
                                       (static_cast<size_t>(e) * expert_raw);
                ExpertCacheKey ck{packed.data, e};
                void* p = svc_.expert_cache.get_or_load(layer, proj, ck, host_ptr, expert_raw, stream);
                if (!p)
                    return false;
                h_slots[off + k] = svc_.expert_cache.slot_in_layer(layer, p);
            }
            return true;
        };
        if (stage(ly.expert_gate_packed, ExpertProj::Gate, 0) &&
            stage(ly.expert_up_packed, ExpertProj::Up, top_k) &&
            stage(ly.expert_down_packed, ExpertProj::Down, 2 * top_k)) {
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(svc_.moe.d_slot_idx.get(), h_slots.data(),
                                               h_slots.size() * sizeof(int32_t), cudaMemcpyHostToDevice,
                                               stream));
            address_pool();
        } else {
            // Unreachable by construction: host_expert_pool_ready() is the same
            // predicate the dispatch used to send us here; staging can only fail on an
            // out-of-range expert id/layer. IMP_CHECK (abort), not IMP_LOG_FATAL (logs
            // only): continuing would hand a HOST pointer to a device kernel, which is state corruption, not
            // a failable request.
            IMP_CHECK(false,
                      "MoE decode fast: host-resident experts could not be staged into the LRU pool "
                      "(layer %d, top_k %d, slots/layer %d). The dispatch predicate and this path "
                      "have diverged.",
                      layer, top_k, svc_.expert_cache.slots_per_layer_);
        }
    }

    // dp4a/FP16 sub-path: gate+up projection (fused if gated)
    const bool use_dp4a = moe_decode_uses_dp4a(ly, svc_.qscratch.q8_1_buf.data() != nullptr &&
                                                       svc_.qscratch.d8_buf.data() != nullptr);

    if (use_dp4a) {
        auto* q8 = svc_.qscratch.q8_1_buf.data();
        if (!moe_fused_norm_q8)
            quantize_fp16_to_q8_1(norm_ptr, q8, svc_.qscratch.d8_buf.data(), d, stream);

        size_t up_stride_bytes = pool_addressed ? slot_stride : expert_stride(ly.expert_up_packed, up_qtype);

        float* d8 = svc_.qscratch.d8_buf.data();
        if (!non_gated_experts) {
            const QType gate_qtype = ly.expert_gate_packed.qtype;
            size_t gate_stride = pool_addressed ? slot_stride
                                                : expert_stride(ly.expert_gate_packed, gate_qtype);
            if (pool_addressed || gate_qtype != up_qtype) {
                // Pool: gate and up sit in different slots, the one-index fused kernel cannot
                // express both. Mixed qtypes: the fused kernel decodes both with one format (#2444).
                moe_dp4a_decode_kernel(gate_qtype)(gate_base, gate_idx, q8, d8, gate_buf, eff, d, gate_stride,
                                                   /*q8_1_stride=*/0, /*d8_stride=*/0, top_k, stream);
                moe_dp4a_decode_kernel(up_qtype)(up_base, up_idx, q8, d8, up_buf, eff, d, up_stride_bytes,
                                                 /*q8_1_stride=*/0, /*d8_stride=*/0, top_k, stream);
            } else {
                moe_dp4a_gate_up_kernel(up_qtype)({.gate_weights = gate_base,
                                                   .up_weights = up_base,
                                                   .expert_indices = expert_indices,
                                                   .q8_1 = q8,
                                                   .d8 = d8,
                                                   .y_gate = gate_buf,
                                                   .y_up = up_buf,
                                                   .rows = eff,
                                                   .K = d,
                                                   .gate_stride_bytes = gate_stride,
                                                   .up_stride_bytes = up_stride_bytes,
                                                   .q8_1_stride = 0,
                                                   .d8_stride = 0,
                                                   .top_k = top_k,
                                                   .stream = stream});
            }
        } else {
            moe_dp4a_decode_kernel(up_qtype)(up_base, up_idx, q8, d8, up_buf, eff, d, up_stride_bytes,
                                             /*q8_1_stride=*/0, /*d8_stride=*/0, top_k, stream);
        }
    } else {
        // FP16 dequant fallback: formats in moe_fp16_decode_supported (admission checks all three).
        // Same bases, indices and strides as dp4a: host-resident experts are read from the slot pool (#2447).
        size_t up_stride_bytes = pool_addressed ? slot_stride : expert_stride(ly.expert_up_packed, up_qtype);
        if (!non_gated_experts) {
            const QType gate_qtype = ly.expert_gate_packed.qtype;
            size_t gate_stride = pool_addressed ? slot_stride
                                                : expert_stride(ly.expert_gate_packed, gate_qtype);
            if (pool_addressed || gate_qtype != up_qtype) {
                moe_fp16_decode_kernel(gate_qtype)(gate_base, gate_idx, norm_ptr, gate_buf, eff, d,
                                                   gate_stride, /*x_stride=*/0, top_k, stream);
                moe_fp16_decode_kernel(up_qtype)(up_base, up_idx, norm_ptr, up_buf, eff, d, up_stride_bytes,
                                                 /*x_stride=*/0, top_k, stream);
            } else {
                moe_fp16_gate_up_kernel(up_qtype)(gate_base, up_base, expert_indices, norm_ptr, gate_buf,
                                                  up_buf, eff, d, gate_stride, up_stride_bytes,
                                                  /*x_stride=*/0, top_k, stream);
            }
        } else {
            moe_fp16_decode_kernel(up_qtype)(up_base, up_idx, norm_ptr, up_buf, eff, d, up_stride_bytes,
                                             /*x_stride=*/0, top_k, stream);
        }
    }

    // Activation + down projection
    if (use_dp4a) {
        auto* q8 = svc_.qscratch.q8_1_buf.data();
        int eff_q8_blocks = eff / 32;
        if (!non_gated_experts) {
            if (cfg.ffn_activation == FFNActivation::GEGLU) {
                if (layer == 0 && svc_.dispatch_policy().diagnostics.debug_forward)
                    IMP_LOG_DEBUG("[DEBUG_MoE] Using GEGLU activation for MoE experts");
                geglu_quantize_q8_1(gate_buf, up_buf, q8, svc_.qscratch.d8_buf.data(), top_k * eff, stream);
            } else {
                swiglu_quantize_q8_1(gate_buf, up_buf, q8, svc_.qscratch.d8_buf.data(), top_k * eff, stream);
            }
        } else {
            relu_sqr_quantize_q8_1(up_buf, q8, svc_.qscratch.d8_buf.data(), top_k * eff, stream);
        }
        QType dqt = ly.expert_down_packed.qtype;
        auto down_gemv = moe_dp4a_decode_kernel(dqt);
        size_t down_stride = pool_addressed ? slot_stride : expert_stride(ly.expert_down_packed, dqt);
        down_gemv(down_base, down_idx, q8, svc_.qscratch.d8_buf.data(), down_buf, d, eff, down_stride,
                  /*q8_1_stride=*/eff_q8_blocks, /*d8_stride=*/eff_q8_blocks, top_k, stream);
    } else {
        apply_expert_activation(gate_buf, up_buf, act_buf, non_gated_experts, top_k, eff, svc_.compute_dtype,
                                cfg.ffn_activation, stream);
        size_t down_stride = pool_addressed
                                 ? slot_stride
                                 : expert_stride(ly.expert_down_packed, ly.expert_down_packed.qtype);
        half* down_input = non_gated_experts ? up_buf : act_buf;
        moe_fp16_decode_kernel(ly.expert_down_packed.qtype)(down_base, down_idx, down_input, down_buf, d, eff,
                                                            down_stride, /*x_stride=*/eff, top_k, stream);
    }

    // Fused weighted sum + FP16 output (+ residual if no shared expert)
    bool has_shared_expert = (ly.w_up_shared.data != nullptr);
    const void* res_ptr = (has_shared_expert || moe_use_fp32_residual)
                              ? nullptr
                              : (will_skip_residual_copy ? h.data : r.data);
    moe_weighted_sum_residual(down_buf, expert_weights, res_ptr, h.data, d, top_k, stream);
    if (!has_shared_expert && !moe_use_fp32_residual)
        residual_fused = true;
}

void MoeRunner::run_shared_expert_ffn(int layer, cudaStream_t stream, int n, int d, float eps,
                                      const Tensor& no, Tensor& h) {
    if (svc_.model->layer(layer).w_up_shared.data == nullptr)
        return;
    if (join_shared_expert_(stream, n, d, h))
        return;
    // Reuse moe_.expert_gate, moe_.expert_up, moe_.expert_swiglu, moe_.expert_down as scratch.
    Tensor sh_down = shared_expert_core_(layer, stream, n, d, eps, no, svc_.moe.expert_gate.data,
                                         svc_.moe.expert_up.data, svc_.moe.expert_swiglu.data,
                                         svc_.moe.expert_down.data);
    elementwise_add(h, sh_down, stream);
}

Tensor MoeRunner::shared_expert_core_(int layer, cudaStream_t stream, int n, int d, float eps,
                                      const Tensor& no, void* gate_buf, void* up_buf, void* act_buf,
                                      void* down_buf, bool raw) {
    const auto& cfg = svc_.model->config();
    const auto& ly = svc_.model->layer(layer);

    int eff_shared = static_cast<int>(ly.w_up_shared.shape[0]);
    bool shared_gated = (ly.w_gate_shared.data != nullptr);

    int64_t sh_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(eff_shared)};
    Tensor sh_up(up_buf, svc_.compute_dtype, 2, sh_shape, true);
    Tensor sh_swiglu(act_buf, svc_.compute_dtype, 2, sh_shape, true);

    // Down projection output: [n, d_model].
    int64_t sh_down_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(d)};
    Tensor sh_down(down_buf, svc_.compute_dtype, 2, sh_down_shape, true);

    auto ctx = gemm_.gemm_ctx_(stream, /*verify_small_m_routes=*/false);
    if (shared_gated) {
        Tensor sh_gate(gate_buf, svc_.compute_dtype, 2, sh_shape, true);
        // Decode rows: gate|up as one small-M launch on one activation quantize; declines to two calls.
        if (!gemm_.try_smallm_pair_dispatch_(ly.w_gate_shared_id, ly.w_up_shared_id, no, sh_gate, sh_up,
                                             ctx) &&
            !gemm_.try_fp16_pair_dispatch_(ly.w_gate_shared_id, ly.w_up_shared_id, no, sh_gate, sh_up, ctx)) {
            gemm_.gemm_via_handle_(ly.w_up_shared_id, no, sh_up, ctx);
            gemm_.gemm_via_handle_(ly.w_gate_shared_id, no, sh_gate, ctx);
        }
        // Decode rows, GeGLU: the down input's small-M NVFP4 quantize inside the activation kernel
        // (fused GeGLU quant); declines to geglu() + the down GEMM's own quantize.
        if (cfg.ffn_activation == FFNActivation::GEGLU && n <= 32)
            (void)gemm_.swiglu_for_smallm_(sh_gate, sh_up, sh_swiglu, ly.w_down_shared_id, n, ctx.mode,
                                           stream,
                                           /*gelu=*/true);
        else if (cfg.ffn_activation == FFNActivation::GEGLU)
            geglu(sh_gate, sh_up, sh_swiglu, stream);
        else
            swiglu(sh_gate, sh_up, sh_swiglu, stream);
    } else {
        gemm_.gemm_via_handle_(ly.w_up_shared_id, no, sh_up, ctx);
        // Non-gated: relu^2(up) in-place [Nemotron-H uses squared ReLU]
        relu_sqr_for_smallm(svc_, gemm_, sh_up, {ly.w_down_shared_id, n, ctx.mode}, stream);
    }

    if (layer == 0) {
        Tensor sh_gate_raw(gate_buf, svc_.compute_dtype, 2, sh_shape, true);
        debug_tensor_stats_all("L0_sh_up_raw", sh_up, stream);
        debug_tensor_stats_all("L0_sh_gate_raw", sh_gate_raw, stream);
        debug_tensor_stats_all("L0_sh_swiglu", sh_swiglu, stream);
    }
    Tensor& sh_act = shared_gated ? sh_swiglu : sh_up;
    if (layer == 0)
        debug_tensor_stats_all("L0_sh_act_preDown", sh_act, stream);
    gemm_.gemm_via_handle_(ly.w_down_shared_id, sh_act, sh_down, ctx);

    if (layer == 0) {
        debug_tensor_stats_all("L0_sh_down_raw", sh_down, stream);
        debug_tensor_rows("L0_sh_down_rows", sh_down, stream);
        debug_tensor_rows("L0_shared_norm_in", svc_.view_tokens(no, n), stream);
    }
    // raw: the caller's fused tail (fp32_tail_fused_) sanitizes and post-norms the down output.
    if (raw)
        return sh_down;
    // Gemma-4: shared MLP can overflow FP16 at deep layers; sanitize inf/NaN
    // before post_ffw_norm_1 so rmsnorm doesn't produce all-zero output.
    if (svc_.model->profile().sanitize_ffn_fp16) {
        sanitize_fp16(static_cast<__half*>(sh_down.data), static_cast<int64_t>(n) * d, stream);
    }
    if (svc_.model->profile().sandwich_norms && ly.ffn_post_norm_1.data != nullptr) {
        rmsnorm(sh_down, ly.ffn_post_norm_1, sh_down, eps, stream, svc_.norm_w_off);
    }

    if (layer == 0) {
        char buf[64];
        snprintf(buf, sizeof(buf), "L%d_shared_post_post_norm1", layer);
        debug_tensor_stats_all(buf, sh_down, stream);
    }
    if (debug_forward_enabled() && layer == 0) {
        debug_tensor_rows("L0_shared_post_norm1", sh_down, stream);
    }
    // Qwen3-Next / Qwen3.6: per-token sigmoid gate on shared-expert output.
    if (ly.shared_expert_gate_inp.data != nullptr && ly.shared_expert_gate_inp.on_device &&
        svc_.compute_dtype == QType::F16) {
        shared_expert_gate_scale(no.data, ly.shared_expert_gate_inp.data, sh_down.data, n, d, d, stream);
    }
    return sh_down;
}

}  // namespace imp
