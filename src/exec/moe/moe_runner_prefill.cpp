// Batched MoE prefill per expert qtype (NVFP4 dequant, Q6_K, Q4_K/Q5_K dp4a, FP8, FP16/IMMA): host C++,
// every launch goes through a compute/ or quant/ launcher. Routing and the 3 diagnostic kernels stay
// nvcc in moe_runner_batch.cu.

#include "core/dispatch_policy.h"
#include "core/logging.h"
#include "compute/gemm.h"
#include "compute/gemm_grouped.h"
#include "compute/gemm_moe_fused.h"
#include "compute/gemm_moe_fused_tc.h"
#include "compute/mmq_q8_imma.h"
#include "compute/moe_routing.h"
#include "exec/executor_debug.h"
#include "exec/moe/moe_runner.h"
#include "exec/moe/moe_runner_internal.h"
#include "memory/device_owned.h"
#include "model/model.h"
#include "quant/dequant_gpu.h"
#include "quant/fp8_quant.h"
#include "quant/nvfp4_quant.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace imp {

bool MoeRunner::try_run_moe_nvfp4_dequant_batch_prefill_(int layer, cudaStream_t stream, MoeFfnContext& ctx) {
    wait_shared_expert_(stream);  // cuBLAS below
    moe_gather_if_skipped(svc_.moe, svc_.compute_dtype, ctx, stream);
    const auto& cfg = svc_.model->config();
    const auto& ly = svc_.model->layer(layer);

    const size_t fp16_per_expert =
        static_cast<size_t>(std::max(ly.expert_up_packed.shape[1] * ly.expert_up_packed.shape[2],
                                     ly.expert_down_packed.shape[1] * ly.expert_down_packed.shape[2])) *
        sizeof(half);
    const bool ok = ly.nvfp4_moe_up_ptr != nullptr && ly.nvfp4_moe_down_ptr != nullptr &&
                    (ctx.non_gated_experts || ly.nvfp4_moe_gate_ptr != nullptr) &&
                    svc_.moe.batch_dequant_buf.get() != nullptr &&
                    svc_.moe.batch_dequant_buf_size >= static_cast<size_t>(ctx.ne) * fp16_per_expert &&
                    svc_.moe.d_weight_ptrs.data() && svc_.moe.d_weight_ptrs_count >= ctx.ne;
    if (!ok)
        return false;

    if (layer == 0)
        IMP_LOG_INFO("MoE prefill: NVFP4→FP16 batch path (n=%d, expanded=%d)", ctx.n, ctx.expanded);

    moe_host_args_capture_guard(stream);
    std::vector<int32_t> h_offsets(ctx.ne + 1);
    moe_host_args_ok_or_throw(cudaMemcpyAsync(h_offsets.data(), ctx.routing.expert_offsets.data,
                                              static_cast<size_t>(ctx.ne + 1) * sizeof(int32_t),
                                              cudaMemcpyDeviceToHost, stream),
                              "nvfp4 dequant batch prefill");
    moe_host_args_ok_or_throw(cudaStreamSynchronize(stream), "nvfp4 dequant batch prefill");

    char* buf = static_cast<char*>(svc_.moe.batch_dequant_buf.get());
    char* gathered_base = static_cast<char*>(svc_.moe.gathered.data);
    char* expert_gate_base = static_cast<char*>(svc_.moe.expert_gate.data);
    char* expert_up_base = static_cast<char*>(svc_.moe.expert_up.data);
    char* expert_swiglu_base = static_cast<char*>(svc_.moe.expert_swiglu.data);
    char* expert_down_base = static_cast<char*>(svc_.moe.expert_down.data);

    auto nvfp4_batch_dequant_gemm = [&](const NvFP4MoEQuantResult& nvfp4, const char* a_base, char* c_base,
                                        int K_dim, int N_dim) {
        int64_t rows = nvfp4.N;
        int64_t cols = nvfp4.K;
        size_t expert_fp16_sz = static_cast<size_t>(rows) * cols * sizeof(half);

        // Dequant all experts NVFP4 → FP16
        dequantize_nvfp4_moe_to_fp16(nvfp4, buf, stream);

        std::vector<const void*> b_ptrs(ctx.ne);
        for (int e = 0; e < ctx.ne; ++e)
            b_ptrs[e] = buf + (static_cast<size_t>(e) * expert_fp16_sz);

        gemm_moe_batched(a_base, c_base, h_offsets.data(), b_ptrs.data(), K_dim, N_dim, QType::F16, ctx.ne,
                         stream, svc_.moe.d_work_ptrs.data());
    };

    // Gate projection
    if (!ctx.non_gated_experts)
        nvfp4_batch_dequant_gemm(*ly.nvfp4_moe_gate_ptr, gathered_base, expert_gate_base, ctx.d, ctx.eff);

    // Up projection
    nvfp4_batch_dequant_gemm(*ly.nvfp4_moe_up_ptr, gathered_base, expert_up_base, ctx.d, ctx.eff);

    // gpt-oss (#547): per-expert biases on gate/up outputs BEFORE activation.
    // Rows are expert-sorted (expanded layout) - expert via expert_offsets.
    const int32_t* d_offsets = static_cast<const int32_t*>(ctx.routing.expert_offsets.data);
    if (svc_.model->profile().moe_expert_bias_glu) {
        moe_add_expert_bias_sorted(expert_gate_base, ly.expert_gate_bias.data, d_offsets, ctx.ne,
                                   ctx.expanded, ctx.eff, stream);
        moe_add_expert_bias_sorted(expert_up_base, ly.expert_up_bias.data, d_offsets, ctx.ne, ctx.expanded,
                                   ctx.eff, stream);
    }

    // Activation
    apply_expert_activation(svc_.moe.expert_gate.data, svc_.moe.expert_up.data, svc_.moe.expert_swiglu.data,
                            ctx.non_gated_experts, ctx.expanded, ctx.eff, svc_.compute_dtype,
                            cfg.ffn_activation, stream);

    // Down projection
    char* slow_down_act = ctx.non_gated_experts ? expert_up_base : expert_swiglu_base;
    nvfp4_batch_dequant_gemm(*ly.nvfp4_moe_down_ptr, slow_down_act, expert_down_base, ctx.eff, ctx.d);

    if (svc_.model->profile().moe_expert_bias_glu)
        moe_add_expert_bias_sorted(expert_down_base, ly.expert_down_bias.data, d_offsets, ctx.ne,
                                   ctx.expanded, ctx.d, stream);

    return true;
}

bool MoeRunner::try_run_moe_q6k_prefill(int layer, cudaStream_t stream, int n, int d, int eff, int ne,
                                        int expanded, bool non_gated_experts, QType up_qtype,
                                        const MoeRoutingResult& routing, const Tensor& no) {
    const auto& cfg = svc_.model->config();
    const auto& ly = svc_.model->layer(layer);

    bool can_fused_q6k = (ne > 16 && ly.expert_up_packed.data && ly.expert_up_packed.on_device &&
                          ly.expert_down_packed.data && ly.expert_down_packed.on_device &&
                          up_qtype == QType::Q6_K && ly.expert_down_packed.qtype == QType::Q6_K &&
                          svc_.compute_dtype == QType::F16);
    if (can_fused_q6k && !non_gated_experts)
        can_fused_q6k = (ly.expert_gate_packed.data && ly.expert_gate_packed.on_device &&
                         ly.expert_gate_packed.qtype == QType::Q6_K);

    bool use_tc = can_fused_q6k && (expanded > ne * 12);
    bool use_scalar = can_fused_q6k && !use_tc && (expanded <= ne * 12);
    if (!use_tc && !use_scalar)
        return false;

    if (layer == 0)
        IMP_LOG_INFO("MoE prefill: fused Q6_K %s path (n=%d, expanded=%d)", use_tc ? "TC" : "scalar", n,
                     expanded);

    const int32_t* d_offsets = static_cast<const int32_t*>(routing.expert_offsets.data);
    const int32_t* d_sorted = static_cast<const int32_t*>(routing.sorted_token_ids.data);
    char* expert_gate_base = static_cast<char*>(svc_.moe.expert_gate.data);
    char* expert_up_base = static_cast<char*>(svc_.moe.expert_up.data);
    char* expert_swiglu_base = static_cast<char*>(svc_.moe.expert_swiglu.data);
    char* expert_down_base = static_cast<char*>(svc_.moe.expert_down.data);

    if (use_tc) {
        // TC path: gather-free via sorted_token_ids indirection.
        if (!non_gated_experts)
            gemm_q6k_fused_moe_prefill_tc(ly.expert_gate_packed.data, no.data, expert_gate_base, d_offsets,
                                          eff, d,
                                          expert_stride(ly.expert_gate_packed, ly.expert_gate_packed.qtype),
                                          ne, stream, d_sorted);
        gemm_q6k_fused_moe_prefill_tc(ly.expert_up_packed.data, no.data, expert_up_base, d_offsets, eff, d,
                                      expert_stride(ly.expert_up_packed, up_qtype), ne, stream, d_sorted);
    } else {
        // Scalar path: gathered buffer materialized first.
        int64_t gath_shape[2] = {static_cast<int64_t>(expanded), static_cast<int64_t>(d)};
        Tensor gathered(svc_.moe.gathered.data, svc_.compute_dtype, 2, gath_shape, true);
        moe_gather(no, routing, gathered, stream);
        char* gathered_base = static_cast<char*>(svc_.moe.gathered.data);

        if (!non_gated_experts)
            gemm_q6k_fused_moe_prefill(ly.expert_gate_packed.data, gathered_base, expert_gate_base, d_offsets,
                                       eff, d,
                                       expert_stride(ly.expert_gate_packed, ly.expert_gate_packed.qtype), ne,
                                       stream);
        gemm_q6k_fused_moe_prefill(ly.expert_up_packed.data, gathered_base, expert_up_base, d_offsets, eff, d,
                                   expert_stride(ly.expert_up_packed, up_qtype), ne, stream);
    }

    apply_expert_activation(svc_.moe.expert_gate.data, svc_.moe.expert_up.data, svc_.moe.expert_swiglu.data,
                            non_gated_experts, expanded, eff, svc_.compute_dtype, cfg.ffn_activation, stream);

    char* fused_down_act = non_gated_experts ? expert_up_base : expert_swiglu_base;
    if (use_tc) {
        gemm_q6k_fused_moe_prefill_tc(ly.expert_down_packed.data, fused_down_act, expert_down_base, d_offsets,
                                      d, eff,
                                      expert_stride(ly.expert_down_packed, ly.expert_down_packed.qtype), ne,
                                      stream);
    } else {
        gemm_q6k_fused_moe_prefill(ly.expert_down_packed.data, fused_down_act, expert_down_base, d_offsets, d,
                                   eff, expert_stride(ly.expert_down_packed, ly.expert_down_packed.qtype), ne,
                                   stream);
    }
    return true;
}

static void fused_dp4a_for_qtype(QType qtype, const void* packed, const block_q8_1* q8, const float* d8,
                                 void* out, const int32_t* d_offsets, int N, int K, size_t stride_bytes,
                                 int ne, cudaStream_t stream) {
    moe_fused_dp4a_prefill_kernel(qtype)(packed, q8, d8, out, d_offsets, K, N, ne, stride_bytes, stream);
}

bool MoeRunner::try_run_moe_q4k_prefill(int layer, cudaStream_t stream, int n, int d, int eff, int ne,
                                        int expanded, bool non_gated_experts, QType up_qtype,
                                        const MoeRoutingResult& routing, const Tensor& no) {
    const auto& cfg = svc_.model->config();
    const auto& ly = svc_.model->layer(layer);

    auto is_fuseable = [](QType q) { return moe_fused_dp4a_prefill_supported(q); };

    bool can_fused = (ne > 16 && ly.expert_up_packed.data && ly.expert_up_packed.on_device &&
                      ly.expert_down_packed.data && ly.expert_down_packed.on_device &&
                      is_fuseable(up_qtype) && is_fuseable(ly.expert_down_packed.qtype) &&
                      svc_.compute_dtype == QType::F16 && svc_.moe.batch_dequant_buf.get() != nullptr);
    if (can_fused && !non_gated_experts)
        can_fused = (ly.expert_gate_packed.data && ly.expert_gate_packed.on_device &&
                     is_fuseable(ly.expert_gate_packed.qtype));

    // Buffer size check: Q8_1 for max(expanded*d, expanded*eff) elements
    if (can_fused) {
        int max_elems = std::max(expanded * d, expanded * eff);
        size_t q8_bytes = static_cast<size_t>(max_elems / 32) * sizeof(block_q8_1);
        size_t d8_bytes = static_cast<size_t>(max_elems / 32) * sizeof(float);
        if (q8_bytes + d8_bytes > svc_.moe.batch_dequant_buf_size)
            can_fused = false;
    }

    if (!can_fused)
        return false;

    if (layer == 0)
        IMP_LOG_INFO("MoE prefill: fused Q4_K/Q5_K dp4a path (n=%d, expanded=%d)", n, expanded);

    const int32_t* d_offsets = static_cast<const int32_t*>(routing.expert_offsets.data);
    char* expert_gate_base = static_cast<char*>(svc_.moe.expert_gate.data);
    char* expert_up_base = static_cast<char*>(svc_.moe.expert_up.data);
    char* expert_swiglu_base = static_cast<char*>(svc_.moe.expert_swiglu.data);
    char* expert_down_base = static_cast<char*>(svc_.moe.expert_down.data);

    // Step 1: Gather activations
    int64_t gath_shape[2] = {static_cast<int64_t>(expanded), static_cast<int64_t>(d)};
    Tensor gathered(svc_.moe.gathered.data, svc_.compute_dtype, 2, gath_shape, true);
    moe_gather(no, routing, gathered, stream);

    // Step 2: Quantize gathered activations to Q8_1 (reuse batch dequant buf)
    int gate_up_elems = expanded * d;
    block_q8_1* q8_buf = reinterpret_cast<block_q8_1*>(svc_.moe.batch_dequant_buf.get());
    float* d8_buf = reinterpret_cast<float*>(reinterpret_cast<char*>(q8_buf) +
                                             (static_cast<size_t>(gate_up_elems / 32) * sizeof(block_q8_1)));
    quantize_fp16_to_q8_1(static_cast<const half*>(svc_.moe.gathered.data), q8_buf, d8_buf, gate_up_elems,
                          stream);

    // Step 3: Gate + up projections (dp4a, fused weight read)
    if (!non_gated_experts)
        fused_dp4a_for_qtype(ly.expert_gate_packed.qtype, ly.expert_gate_packed.data, q8_buf, d8_buf,
                             expert_gate_base, d_offsets, eff, d,
                             expert_stride(ly.expert_gate_packed, ly.expert_gate_packed.qtype), ne, stream);
    fused_dp4a_for_qtype(up_qtype, ly.expert_up_packed.data, q8_buf, d8_buf, expert_up_base, d_offsets, eff,
                         d, expert_stride(ly.expert_up_packed, up_qtype), ne, stream);

    // Step 4: Activation (SwiGLU / GeGLU / ReLU²)
    apply_expert_activation(svc_.moe.expert_gate.data, svc_.moe.expert_up.data, svc_.moe.expert_swiglu.data,
                            non_gated_experts, expanded, eff, svc_.compute_dtype, cfg.ffn_activation, stream);

    // Step 5+6: Down projection - dp4a, re-quantize activations to Q8_1
    char* down_act = non_gated_experts ? expert_up_base : expert_swiglu_base;
    QType down_qtype = ly.expert_down_packed.qtype;
    size_t down_stride = expert_stride(ly.expert_down_packed, down_qtype);

    int down_elems = expanded * eff;
    block_q8_1* q8_down = reinterpret_cast<block_q8_1*>(svc_.moe.batch_dequant_buf.get());
    float* d8_down = reinterpret_cast<float*>(reinterpret_cast<char*>(q8_down) +
                                              (static_cast<size_t>(down_elems / 32) * sizeof(block_q8_1)));
    quantize_fp16_to_q8_1(reinterpret_cast<const half*>(down_act), q8_down, d8_down, down_elems, stream);
    fused_dp4a_for_qtype(down_qtype, ly.expert_down_packed.data, q8_down, d8_down, expert_down_base,
                         d_offsets, d, eff, down_stride, ne, stream);
    return true;
}

bool MoeRunner::try_run_moe_fp8_batch_prefill(int layer, cudaStream_t stream, int n, int d, int eff, int ne,
                                              int expanded, bool non_gated_experts, QType up_qtype,
                                              const MoeRoutingResult& routing) {
    const auto& cfg = svc_.model->config();
    const auto& ly = svc_.model->layer(layer);

    if (layer == 0)
        IMP_LOG_INFO("MoE prefill: FP8 batch path (n=%d, expanded=%d, buf=%.1f MiB)", n, expanded,
                     svc_.moe.batch_dequant_buf_size / (1024.0 * 1024.0));

    char* buf = static_cast<char*>(svc_.moe.batch_dequant_buf.get());

    auto chunked_fp8_gemm = [&](const Tensor& packed, QType qtype, const char* a_base_fp16, char* c_base_fp16,
                                int K_dim, int N_dim) {
        int64_t rows = packed.shape[1];
        int64_t cols = packed.shape[2];
        size_t weight_fp8_bytes = static_cast<size_t>(ne) * rows * cols;
        uint8_t* fp8_weights = reinterpret_cast<uint8_t*>(buf);
        uint8_t* fp8_acts = fp8_weights + weight_fp8_bytes;

        dequant_gpu_fp8(packed.data, fp8_weights, qtype, ne * static_cast<int>(rows), static_cast<int>(cols),
                        stream);

        const int32_t* d_offsets = static_cast<const int32_t*>(routing.expert_offsets.data);
        if (svc_.moe.d_fp8_scales.data()) {
            calibrate_fp8_scales_per_expert(a_base_fp16, K_dim, d_offsets, ne, svc_.moe.d_fp8_scales.data(),
                                            stream);
            quantize_fp16_to_fp8_e4m3_per_expert(a_base_fp16, fp8_acts, K_dim, d_offsets, ne,
                                                 svc_.moe.d_fp8_scales.data(), stream);
        } else {
            quantize_fp16_to_fp8_e4m3_scaled(a_base_fp16, fp8_acts, expanded * K_dim, 1.0f, stream);
        }

        size_t expert_fp8_sz = static_cast<size_t>(rows) * cols;
        moe_host_args_capture_guard(stream);
        std::vector<int32_t> h_offsets(ne + 1);
        moe_host_args_ok_or_throw(cudaMemcpyAsync(h_offsets.data(), routing.expert_offsets.data,
                                                  static_cast<size_t>(ne + 1) * sizeof(int32_t),
                                                  cudaMemcpyDeviceToHost, stream),
                                  "fp8 batch prefill");
        std::vector<float> h_act_scales(ne, 1.0f);
        if (svc_.moe.d_fp8_scales.data()) {
            moe_host_args_ok_or_throw(cudaMemcpyAsync(h_act_scales.data(), svc_.moe.d_fp8_scales.data(),
                                                      static_cast<size_t>(ne) * sizeof(float),
                                                      cudaMemcpyDeviceToHost, stream),
                                      "fp8 batch prefill");
        }
        moe_host_args_ok_or_throw(cudaStreamSynchronize(stream), "fp8 batch prefill");
        std::vector<const void*> weight_ptrs(ne);
        for (int e = 0; e < ne; ++e)
            weight_ptrs[e] = fp8_weights + (static_cast<size_t>(e) * expert_fp8_sz);

        gemm_moe_batched(fp8_acts, c_base_fp16, h_offsets.data(), weight_ptrs.data(), K_dim, N_dim,
                         QType::FP8_E4M3, ne, stream, svc_.moe.d_work_ptrs.data(), QType::F16,
                         svc_.moe.d_fp8_scales.data() ? h_act_scales.data() : nullptr);
    };

    char* gathered_base = static_cast<char*>(svc_.moe.gathered.data);
    char* expert_gate_base = static_cast<char*>(svc_.moe.expert_gate.data);
    char* expert_up_base = static_cast<char*>(svc_.moe.expert_up.data);
    char* expert_swiglu_base = static_cast<char*>(svc_.moe.expert_swiglu.data);
    char* expert_down_base = static_cast<char*>(svc_.moe.expert_down.data);

    if (!non_gated_experts)
        chunked_fp8_gemm(ly.expert_gate_packed, ly.expert_gate_packed.qtype, gathered_base, expert_gate_base,
                         d, eff);
    chunked_fp8_gemm(ly.expert_up_packed, up_qtype, gathered_base, expert_up_base, d, eff);
    apply_expert_activation(svc_.moe.expert_gate.data, svc_.moe.expert_up.data, svc_.moe.expert_swiglu.data,
                            non_gated_experts, expanded, eff, svc_.compute_dtype, cfg.ffn_activation, stream);
    char* fp8_down_act = non_gated_experts ? expert_up_base : expert_swiglu_base;
    chunked_fp8_gemm(ly.expert_down_packed, ly.expert_down_packed.qtype, fp8_down_act, expert_down_base, eff,
                     d);
    return true;
}

bool MoeRunner::try_run_moe_fp16_batch_prefill(int layer, cudaStream_t stream, int n, int d, int eff, int ne,
                                               int expanded, bool non_gated_experts, QType up_qtype,
                                               const MoeRoutingResult& routing) {
    const auto& cfg = svc_.model->config();
    const auto& ly = svc_.model->layer(layer);

    if (layer == 0)
        IMP_LOG_INFO("MoE prefill: FP16 batch + grouped GEMM path (n=%d, expanded=%d)", n, expanded);

    // Host offsets (one D2H + sync) only for the dequant fallback. The IMMA path sizes its grid
    // from rows/expert <= n (a token picks an expert once) and its tile from 2x the mean.
    std::vector<int32_t> h_offsets;
    auto host_offsets = [&]() -> const int32_t* {
        if (h_offsets.empty()) {
            moe_host_args_capture_guard(stream);
            h_offsets.resize(ne + 1);
            moe_host_args_ok_or_throw(cudaMemcpyAsync(h_offsets.data(), routing.expert_offsets.data,
                                                      static_cast<size_t>(ne + 1) * sizeof(int32_t),
                                                      cudaMemcpyDeviceToHost, stream),
                                      "fp16 batch prefill");
            moe_host_args_ok_or_throw(cudaStreamSynchronize(stream), "fp16 batch prefill");
        }
        return h_offsets.data();
    };

    char* buf = static_cast<char*>(svc_.moe.batch_dequant_buf.get());
    char* gathered_base = static_cast<char*>(svc_.moe.gathered.data);
    char* expert_gate_base = static_cast<char*>(svc_.moe.expert_gate.data);
    char* expert_up_base = static_cast<char*>(svc_.moe.expert_up.data);
    char* expert_swiglu_base = static_cast<char*>(svc_.moe.expert_swiglu.data);
    char* expert_down_base = static_cast<char*>(svc_.moe.expert_down.data);

    // MoE IMMA prefill (gemm.moe_imma_prefill): Q8_0/Q4_K/Q5_K/Q6_K/Q5_1 expert tensors run
    // the grouped INT8 IMMA kernel (fused dequant, one launch over all
    // experts) instead of materializing every expert to FP16. Other qtypes
    // and FP32-out fall through to the legacy path.
    const int max_rows_per_expert = std::min(n, expanded);
    const int rows_hint = 2 * ((expanded + ne - 1) / ne);
    const bool moe_imma = svc_.dispatch_policy().gemm.moe_imma_prefill;

    auto batch_dequant_gemm = [&](const Tensor& packed, QType qtype, const char* a_base, char* c_base,
                                  int K_dim, int N_dim, QType out_dtype = QType::F16,
                                  bool reuse_act = false) {
        int64_t rows = packed.shape[1];
        int64_t cols = packed.shape[2];
        if (moe_imma && out_dtype == QType::F16 && moe_imma_prefill_supported(qtype) &&
            max_rows_per_expert > 0) {
            const int qkind = moe_imma_prefill_qkind(qtype);
            if (mmq_imma_moe_gemm(packed.data, qkind, reinterpret_cast<const __half*>(a_base),
                                  reinterpret_cast<__half*>(c_base),
                                  static_cast<const int32_t*>(routing.expert_offsets.data),
                                  max_rows_per_expert, expanded, ne, N_dim, K_dim, stream, rows_hint,
                                  reuse_act))
                return;
        }
        size_t expert_fp16_sz = static_cast<size_t>(rows) * cols * sizeof(half);
        const int32_t* offsets = host_offsets();  // syncs: this path is never captured
        // imma_serves_all keeps no persistent buffer: an IMMA decline dequants into a temporary.
        DeviceOwned<void> tmp;
        if (buf == nullptr) {
            tmp = DeviceOwned<void>::allocate(svc_.vram, static_cast<size_t>(ne) * expert_fp16_sz,
                                              "moe_imma_decline");
            if (!tmp)
                throw std::runtime_error("MoE IMMA decline: no VRAM for the FP16 dequant buffer");
        }
        char* dst = buf != nullptr ? buf : static_cast<char*>(tmp.get());
        dequant_gpu(static_cast<const uint8_t*>(packed.data), dst, qtype, ne * static_cast<int>(rows),
                    static_cast<int>(cols), stream);
        std::vector<const void*> b_ptrs(ne);
        for (int e = 0; e < ne; ++e)
            b_ptrs[e] = dst + (static_cast<size_t>(e) * expert_fp16_sz);
        gemm_moe_batched(a_base, c_base, offsets, b_ptrs.data(), K_dim, N_dim, QType::F16, ne, stream,
                         svc_.moe.d_work_ptrs.data(), out_dtype);
        if (tmp) {
            IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));  // the GEMM reads tmp
            tmp.reset();
        }
    };

    auto debug_dump = [&](const char* name, void* data, int rows, int cols) {
        if (!debug_forward_enabled() || layer != 0)
            return;
        int64_t sh[2] = {rows, cols};
        Tensor v(data, svc_.compute_dtype, 2, sh, true);
        debug_tensor_stats(name, v, stream);
    };

    if (!non_gated_experts)
        batch_dequant_gemm(ly.expert_gate_packed, ly.expert_gate_packed.qtype, gathered_base,
                           expert_gate_base, d, eff);
    debug_dump("L0_moe_gate_out", svc_.moe.expert_gate.data, expanded, eff);

    // Same gathered input as gate: its IMMA quantize is reused (#2469).
    batch_dequant_gemm(ly.expert_up_packed, up_qtype, gathered_base, expert_up_base, d, eff, QType::F16,
                       /*reuse_act=*/!non_gated_experts);
    debug_dump("L0_moe_up_out", svc_.moe.expert_up.data, expanded, eff);

    apply_expert_activation(svc_.moe.expert_gate.data, svc_.moe.expert_up.data, svc_.moe.expert_swiglu.data,
                            non_gated_experts, expanded, eff, svc_.compute_dtype, cfg.ffn_activation, stream);
    debug_dump("L0_moe_swiglu_out", svc_.moe.expert_swiglu.data, expanded, eff);

    char* down_act = non_gated_experts ? expert_up_base : expert_swiglu_base;
    batch_dequant_gemm(ly.expert_down_packed, ly.expert_down_packed.qtype, down_act, expert_down_base, eff, d,
                       QType::F16);
    debug_dump("L0_moe_down_out", svc_.moe.expert_down.data, expanded, d);

    return true;
}

}  // namespace imp
