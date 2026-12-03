// MoE batch prefill paths: NVFP4 dequant, Q6K, FP8, FP16, Gemma-4 ggml.
// Extracted from moe_runner.cu for maintainability.

#include "core/dispatch_policy.h"
#include "core/process_diag.h"
#include "exec/moe/moe_runner.h"
#include "exec/activation_calibrator.h"
#include "exec/gemm/gemm_router.h"
#include "exec/quant_scratch.h"
#include "exec/weight_handle.h"
#include "model/model.h"
#include "exec/moe/moe_imbalance.h"
#include "compute/mmq_q8_imma.h"
#include "core/cuda_static_reset.h"
#include "exec/moe/moe_runner_internal.h"
#include "exec/moe/moe_runner_kernels.cuh"
#include "exec/nvfp4_expert_offload.h"
#include "exec/executor_helpers.h"
#include "exec/executor_kernels.h"
#include "exec/gemm_context.h"
#include "exec/executor_debug.h"
#include <atomic>
#include <stdexcept>
#include "compute/embedding.h"
#include "compute/ggml_mmvq.h"
#include "compute/layernorm.h"
#include "compute/rope.h"
#include "compute/gemm.h"
#include "compute/gemm_grouped.h"
#include "compute/gemm_moe_fused.h"
#include "compute/gemm_moe_fused_tc.h"
#include "compute/gemm_q4k.h"
#include "compute/gemm_q6k.h"
#include "compute/nvfp4_sfatom_quant.h"
#include "compute/gemm_f16_tile.h"
#include "compute/gemm_grouped_nvfp4_tile.h"
#include "compute/quantize_fp16_nvfp4_moe_native.h"
#include "compute/activation.h"
#include "compute/attention.h"
#include "compute/attention_cublas.h"
#include "compute/attention_paged.h"
#include "compute/moe_routing.h"
#include "exec/moe/moe_router_route.h"
#include "compute/sampling.h"
#include "compute/ssm.h"
#include "compute/gdn.h"
#include "quant/quant_gemm.h"
#include "quant/nvfp4_gemm.h"
#include "quant/dequant_gpu.h"
#include "quant/fp8_quant.h"
#include "quant/nvfp4_gemm.h"
#include "core/logging.h"
#include "memory/kv_cache.h"
#include "core/pdl.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <utility>

namespace imp {

// Per-launch max(M_e) and total rows, accumulated on device (#1548). The
// default NVFP4 prefill path keeps expert args device-only (graph-
// capturable); reading them back for this diagnostic would trade capture
// for it, so one block reduces over ne offsets instead. Slot layout per
// layer: [peak_max, sum_max, sum_rows, launches].
__global__ void moe_imbalance_kernel(const int32_t* __restrict__ offsets, unsigned int* __restrict__ acc,
                                     int ne, int layer) {
    __shared__ int s_max;
    __shared__ int s_total;
    if (threadIdx.x == 0) {
        s_max = 0;
        s_total = 0;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < ne; e += blockDim.x) {
        const int m = offsets[e + 1] - offsets[e];
        atomicMax(&s_max, m);
        atomicAdd(&s_total, m);
    }
    __syncthreads();
    if (threadIdx.x != 0)
        return;
    unsigned int* slot = acc + (static_cast<size_t>(layer) * 4);
    atomicMax(&slot[0], static_cast<unsigned int>(s_max));
    atomicAdd(&slot[1], static_cast<unsigned int>(s_max));
    atomicAdd(&slot[2], static_cast<unsigned int>(s_total));
    atomicAdd(&slot[3], 1u);
}
std::vector<MoeRunner::MoeImbalance> MoeRunner::moe_imbalance() const {
    return read_moe_imbalance(moe_imbalance_source());
}

std::vector<MoeRunner::MoeImbalance> MoeRunner::read_moe_imbalance(const MoeImbalanceSource& src) {
    std::vector<MoeImbalance> out;
    if (src.acc == nullptr || src.layers <= 0)
        return out;
    std::vector<unsigned int> raw(static_cast<size_t>(src.layers) * 4, 0u);
    // A scrape, not the hot path: /metrics asks for this, the forward never does.
    if (cudaMemcpy(raw.data(), src.acc, raw.size() * sizeof(unsigned int), cudaMemcpyDeviceToHost) !=
        cudaSuccess)
        return out;
    out.resize(src.layers);
    for (int l = 0; l < src.layers; ++l) {
        const unsigned int* slot = raw.data() + (static_cast<size_t>(l) * 4);
        out[l].peak_max = slot[0];
        out[l].launches = slot[3];
        if (slot[3] > 0) {
            out[l].mean_max = static_cast<double>(slot[1]) / slot[3];
            const double rows = static_cast<double>(slot[2]) / slot[3];
            out[l].mean_rows = src.experts > 0 ? rows / src.experts : 0.0;
        }
    }
    return out;
}

bool MoeRunner::try_run_moe_nvfp4_dequant_batch_prefill_(int layer, cudaStream_t stream, MoeFfnContext& ctx) {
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

namespace {

// DEBUG_FWD: sum / L2 / first 3 router logits of the last token, layer 0.
void dump_router_logits_l0(int n, int ne, const float* d_logits) {
    std::vector<float> rl(ne);
    const int last_tok = n - 1;
    if (!debug_cuda_ok(cudaMemcpy(rl.data(), d_logits + static_cast<ptrdiff_t>(last_tok * ne),
                                  ne * sizeof(float), cudaMemcpyDeviceToHost),
                       "router logits"))
        return;
    double rsum = 0, rss = 0;
    for (auto v : rl) {
        rsum += v;
        rss += v * v;
    }
    IMP_LOG_DEBUG("[DEBUG_FWD] L0_router_logits[%d]: sum=%.4f L2=%.4f [0..2]=%.6f %.6f %.6f", last_tok, rsum,
                  std::sqrt(rss), rl[0], rl[1], rl[2]);
}

}  // anonymous namespace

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

// Expert-activation histogram (diagnostics.moe_expert_hist): one increment
// per (token,k) routing decision, bucketed by absolute layer index (non-MoE
// layers of a hybrid stay zero). Off the hot path via a null check on `hist`.
__global__ void moe_expert_hist_kernel(const int32_t* __restrict__ expert_indices,
                                       unsigned int* __restrict__ hist, int n_decisions, int n_experts,
                                       int layer) {
    int i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i >= n_decisions)
        return;
    int e = expert_indices[i];
    // Defense-in-depth: a routing kernel that ever wrote an out-of-range id
    // would corrupt neighbouring layers' counts rather than fail, and this
    // buffer is read as evidence.
    if (e < 0 || e >= n_experts)
        return;
    atomicAdd(&hist[(static_cast<size_t>(layer) * n_experts) + e], 1u);
}

// Per-token expert trace: one record per (token,layer) = [layer, e0..e_{k-1}],
// appended at an atomically claimed offset so concurrent claims stay whole.
// Capacity is checked before the claim commits; overrunning would corrupt the trace tail.
// Routing weights land at weights[record * top_k + j], same record order.
__global__ void moe_expert_trace_kernel(const int32_t* __restrict__ expert_indices,
                                        const float* __restrict__ expert_weights, int* __restrict__ trace,
                                        float* __restrict__ weights, unsigned int* __restrict__ cursor,
                                        unsigned long long capacity, int top_k, int layer) {
    if (threadIdx.x != 0 || blockIdx.x != 0)
        return;
    unsigned int rec = 1u + static_cast<unsigned int>(top_k);
    unsigned int off = atomicAdd(cursor, rec);
    if (static_cast<unsigned long long>(off) + rec > capacity)
        return;  // full: stop appending, the reader sees a short trace
    trace[off] = layer;
    unsigned int w_off = (off / rec) * static_cast<unsigned int>(top_k);
    for (int j = 0; j < top_k; j++) {
        trace[off + 1 + j] = expert_indices[j];
        weights[w_off + j] = expert_weights[j];
    }
}

// Row-invariant FP32 router GEMM under runtime.deterministic: a prompt token routes the same in every
// chunk (#2167). Default mode keeps cuBLAS (-5 % pp4096 on Qwen3-30B-A3B otherwise).
static bool row_invariant_router(QType compute, const Tensor& gate, const Tensor& in, int d) {
    return process_diag_deterministic() && compute == QType::F16 && gate.qtype == QType::F16 &&
           (d & 1) == 0 && in.stride[0] == d;
}

// Router GEMM into a compute-dtype scratch (n x ne), widened into the FP32 logits. Prefill rows n >= 1024
// with d >= 2560 and ne <= 128 (Gemma-4 2048x128x2816: 13.0 vs cuBLASLt 14.3 us) run the own cluster split-K
// GEMM (fp32 accumulate); K 2048 / ne 256 / small n lose to cuBLASLt (11.3 vs 10.5, 28.6 vs 25.0, 5-7
// vs 1.2-4.4). Only while cuBLASLt would accumulate in fp32: with gemm.cublas_fp16_acc on (Nemotron-H) its
// full-rate fp16 split-K wins, 4.48 vs 5.83 ms per pp4096 run.
static void router_logits_gemm(const Tensor& in, const Tensor& gate, void* scratch, QType compute, float* out,
                               int n, int ne, void* ws, size_t ws_bytes, cudaStream_t stream) {
    int64_t gl_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(ne)};
    Tensor tmp(scratch, compute, 2, gl_shape, true);
    const int d = static_cast<int>(in.shape[1]);
    const bool own = !process_diag_cublas_fp16_acc() && n >= 1024 && d >= 2560 && ne <= 128 &&
                     compute == QType::F16 && gate.qtype == QType::F16 && in.stride[0] == d &&
                     gate.shape[1] == d &&
                     gemm_f16_splitk(in.data, gate.data, tmp.data, n, ne, d, 1.0f, ws, ws_bytes, stream);
    if (!own)
        gemm(in, gate, tmp, 1.0f, 0.0f, stream);
    const int64_t numel = static_cast<int64_t>(n) * ne;
    if (compute == QType::F16) {
        const int threads = 256;
        const int blocks = static_cast<int>((numel + threads - 1) / threads);
        fp16_to_fp32_kernel<<<blocks, threads, 0, stream>>>(static_cast<const half*>(tmp.data), out, numel);
        IMP_CUDA_CHECK_LAUNCH();
    } else {
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(out, tmp.data, static_cast<size_t>(numel) * sizeof(float),
                                           cudaMemcpyDeviceToDevice, stream));
    }
}

void MoeRunner::compute_moe_routing(int layer, cudaStream_t stream, int n, int d, int ne, int top_k,
                                    const Tensor& router_in, bool fp32_gate_logits_ready,
                                    bool will_decode_fast, const void* router_bias_ptr, bool use_sigmoid,
                                    bool norm_weights, MoeRoutingOwned& routing) {
    const auto& cfg = svc_.model->config();
    const auto& ly = svc_.model->layer(layer);
    const MoeGroupLimit grp{cfg.moe_n_group, cfg.moe_topk_group};

    auto run_topk = [&](const Tensor& logits_f32) {
        // gpt-oss (#547): router bias is a true LINEAR bias on the logits, added
        // before softmax/top-k, shifting selection AND the renormalized top-k
        // weights (HF's topk(logits+b) -> softmax-over-selected). Distinct from
        // DeepSeek's selection-only score_bias (router_bias_ptr).
        if (svc_.model->profile().moe_router_logit_bias && ly.router_bias.data != nullptr)
            moe_add_logit_bias(static_cast<float*>(logits_f32.data), ly.router_bias.data, n, ne, stream);
        // A device expert cache decode row is routed by the resolve kernel instead (B-59).
        run_topk_or_defer_(layer, logits_f32, top_k, use_sigmoid, norm_weights, router_bias_ptr, grp,
                           will_decode_fast, routing, stream);
    };

    // Fused gate GEMV+topk only profitable when n_experts <= warps (8). Higher
    // counts (e.g. 128) prefer separate gemv_gate_fp32 (one warp per expert
    // row, 128 parallel warps in 16 blocks of 8). Narrowing the block to raise
    // SM occupancy makes it SLOWER: the work is pinned at 128 warps by
    // one-warp-per-row, so redistributing only removes each SM's ability to
    // hide DRAM latency across warps. A real speedup needs K split across
    // several warps per row, an algorithm change.
    constexpr int kMaxFusedExperts = 8;

    if (fp32_gate_logits_ready) {
        Tensor gate_logits_f32 = slice_rows(svc_.moe.gate_logits, n);
        run_topk(gate_logits_f32);
    } else if (router_fused_route(
                   {.in = &router_in,
                    .gate = &ly.moe_gate,
                    .compute = svc_.compute_dtype,
                    .n = n,
                    .ne = ne,
                    .top_k = top_k,
                    .use_sigmoid = use_sigmoid,
                    .norm_weights = norm_weights,
                    .score_bias = router_bias_ptr,
                    .g = RouterFusedGate{grp.active(), svc_.model->profile().moe_router_logit_bias,
                                         ly.router_bias.data},
                    .buf = &svc_.moe.routing_buffers,
                    .ws = svc_.moe.router_fused_ws.get(),
                    .ws_bytes = svc_.moe.router_fused_ws_bytes,
                    .dec = RouterDecodeScratch{static_cast<float*>(svc_.moe.gate_logits.data),
                                               svc_.moe.router_ticket.get()},
                    .stream = stream})) {
        moe_topk_finish(n, ne, top_k, svc_.moe.routing_buffers, routing, stream, will_decode_fast);
    } else if (ne <= grp.fused_expert_cap(kMaxFusedExperts) && n == 1 && svc_.compute_dtype == QType::F16 &&
               ly.moe_gate.qtype == QType::F16 && svc_.moe.routing_buffers.pool && will_decode_fast) {
        // Fused: gate GEMV + softmax/sigmoid + top-k in one kernel
        moe_gate_topk_fused(static_cast<const half*>(ly.moe_gate.data),
                            static_cast<const half*>(router_in.data), ne, d, top_k, svc_.moe.routing_buffers,
                            routing, stream, use_sigmoid, norm_weights, router_bias_ptr);
    } else {
        Tensor gate_logits_f32 = slice_rows(svc_.moe.gate_logits, n);
        if (n == 1 && svc_.compute_dtype == QType::F16 && ly.moe_gate.qtype == QType::F16) {
            gemv_gate_fp32(static_cast<const half*>(ly.moe_gate.data),
                           static_cast<const half*>(router_in.data),
                           static_cast<float*>(gate_logits_f32.data), ne, d, stream);
        } else if (row_invariant_router(svc_.compute_dtype, ly.moe_gate, router_in, d)) {
            gemm_gate_fp32_rows(static_cast<const half*>(ly.moe_gate.data),
                                static_cast<const half*>(router_in.data),
                                static_cast<float*>(gate_logits_f32.data), n, ne, d, stream);
        } else {
            router_logits_gemm(router_in, ly.moe_gate, svc_.moe.gathered.data, svc_.compute_dtype,
                               static_cast<float*>(gate_logits_f32.data), n, ne, svc_.moe.router_ws.get(),
                               svc_.moe.router_ws_bytes, stream);
        }

        if (debug_forward_enabled() && layer == 0)
            dump_router_logits_l0(n, ne, static_cast<const float*>(gate_logits_f32.data));
        run_topk(gate_logits_f32);
    }

    // Per-launch expert imbalance (#1548), always on (not diagnostics-gated):
    // answers "is this layer padding-bound" for a running server, unlike the
    // histogram which is written only at shutdown. n>1 only: a decode step
    // routes one token and a kernel launch per MoE layer would decide nothing (~48 launches/decode step).
    if (n > 1 && ne > 0) {
        const int n_layers_imb = svc_.model->config().n_layers;
        if (svc_.moe.imb_acc.get() == nullptr && n_layers_imb > 0) {
            const size_t bytes = static_cast<size_t>(n_layers_imb) * 4 * sizeof(unsigned int);
            svc_.moe.imb_acc = DeviceOwned<unsigned int>::allocate(svc_.vram, bytes, "moe_imbalance");
            if (svc_.moe.imb_acc.get() != nullptr) {
                IMP_CUDA_CHECK_LOG(cudaMemsetAsync(svc_.moe.imb_acc.get(), 0, bytes, stream));
                svc_.moe.imb_layers = n_layers_imb;
                svc_.moe.imb_experts = ne;
            }
        }
        if (svc_.moe.imb_acc.get() != nullptr && layer < svc_.moe.imb_layers && ne == svc_.moe.imb_experts) {
            moe_imbalance_kernel<<<1, 256, 0, stream>>>(static_cast<const int32_t*>(
                                                            routing.expert_offsets.data),
                                                        svc_.moe.imb_acc.get(), ne, layer);
            IMP_CUDA_CHECK_LAUNCH();
        }
    }

    // Expert-activation histogram hooked HERE, at the end of the routing
    // funnel, not inside run_topk: the fused gate+top-k decode branch above
    // never calls run_topk, so a hook there would silently miss every single-token decode.
    if (!svc_.dispatch_policy().diagnostics.moe_expert_hist.empty()) {
        if (svc_.moe.expert_hist.get() == nullptr) {
            int n_layers = cfg.n_layers;
            size_t bytes = static_cast<size_t>(n_layers) * ne * sizeof(unsigned int);
            // vram_alloc, not cudaMalloc: I1 (docs/internals/MEMORY.md) keeps
            // direct CUDA allocation out of everything but src/memory/, against
            // a list that only shrinks. A diagnostic is no reason to grow it.
            svc_.moe.expert_hist = DeviceOwned<unsigned int>::allocate(svc_.vram, bytes, "moe_expert_hist");
            if (svc_.moe.expert_hist.get() != nullptr) {
                IMP_CUDA_CHECK_LOG(cudaMemsetAsync(svc_.moe.expert_hist.get(), 0, bytes, stream));
                svc_.moe.hist_layers = n_layers;
                svc_.moe.hist_experts = ne;
                svc_.moe.hist_top_k = top_k;
                IMP_LOG_INFO("moe expert histogram: recording %d layers x %d experts -> %s", n_layers, ne,
                             svc_.dispatch_policy().diagnostics.moe_expert_hist.c_str());
            } else {
                IMP_LOG_WARN("moe expert histogram: allocation failed - not recording");
            }
        }
        // ne can differ per layer in principle; a mismatch would alias buckets,
        // so refuse rather than record something that reads plausible.
        if (svc_.moe.expert_hist.get() != nullptr && ne == svc_.moe.hist_experts &&
            layer < svc_.moe.hist_layers) {
            int n_dec = n * top_k;
            int threads = 256;
            int blocks = (n_dec + threads - 1) / threads;
            moe_expert_hist_kernel<<<blocks, threads, 0, stream>>>(static_cast<const int32_t*>(
                                                                       routing.expert_indices.data),
                                                                   svc_.moe.expert_hist.get(), n_dec, ne,
                                                                   layer);
            IMP_CUDA_CHECK_LAUNCH();
        }
    }

    // Per-token expert trace, decode only: a prefill call routes n tokens at
    // once and would append n*top_k behind a single record header, which the
    // reader cannot split back apart. The per-token stream is what the cache is judged on anyway.
    if (n == 1 && !svc_.dispatch_policy().diagnostics.moe_expert_trace.empty()) {
        if (svc_.moe.expert_trace.get() == nullptr) {
            // 8M ints ~= 32 MiB: 512 tokens x 48 layers x (1+8) is 221k, so this
            // holds a very long run before the capacity guard bites.
            svc_.moe.trace_capacity = 8u << 20;
            // One allocation: capacity ints of records, then capacity floats of routing
            // weights (records * top_k < capacity, so every record's weights fit).
            svc_.moe.expert_trace = DeviceOwned<int>::allocate(
                svc_.vram, svc_.moe.trace_capacity * (sizeof(int) + sizeof(float)), "moe_expert_trace");
            svc_.moe.trace_cursor = DeviceOwned<unsigned int>::allocate(svc_.vram, sizeof(unsigned int),
                                                                        "moe_trace_cursor");
            if (svc_.moe.expert_trace.get() != nullptr && svc_.moe.trace_cursor.get() != nullptr) {
                svc_.moe.trace_weights = reinterpret_cast<float*>(svc_.moe.expert_trace.get() +
                                                                  svc_.moe.trace_capacity);
                IMP_CUDA_CHECK_LOG(
                    cudaMemsetAsync(svc_.moe.trace_cursor.get(), 0, sizeof(unsigned int), stream));
                svc_.moe.trace_top_k = top_k;
                IMP_LOG_INFO("moe expert trace: recording -> %s",
                             svc_.dispatch_policy().diagnostics.moe_expert_trace.c_str());
            } else {
                svc_.moe.expert_trace.reset();
                svc_.moe.trace_cursor.reset();
                IMP_LOG_WARN("moe expert trace: allocation failed - not recording");
            }
        }
        if (svc_.moe.expert_trace.get() != nullptr && top_k == svc_.moe.trace_top_k) {
            moe_expert_trace_kernel<<<1, 32, 0, stream>>>(
                static_cast<const int32_t*>(routing.expert_indices.data),
                static_cast<const float*>(routing.expert_weights.data), svc_.moe.expert_trace.get(),
                svc_.moe.trace_weights, svc_.moe.trace_cursor.get(),
                static_cast<unsigned long long>(svc_.moe.trace_capacity), top_k, layer);
            IMP_CUDA_CHECK_LAUNCH();
        }
    }

    // Per-expert weight scaling (Nemotron: scale = 2.5)
    if (cfg.expert_weights_scale != 1.0f) {
        int64_t n_weights = static_cast<int64_t>(n) * top_k;
        int threads_s = 256;
        int blocks_s = static_cast<int>((n_weights + threads_s - 1) / threads_s);
        scale_fp32_kernel<<<blocks_s, threads_s, 0, stream>>>(static_cast<float*>(
                                                                  routing.expert_weights.data),
                                                              cfg.expert_weights_scale, n_weights);
        IMP_CUDA_CHECK_LAUNCH();
    }

    // Gemma-4: per-expert output scale absorbed into routing weights.
    if (svc_.model->profile().expert_out_scale && ly.expert_down_scale.data != nullptr &&
        ly.expert_down_scale.on_device) {
        int64_t n_weights = static_cast<int64_t>(n) * top_k;
        int threads_s = 256;
        int blocks_s = static_cast<int>((n_weights + threads_s - 1) / threads_s);
        moe_apply_per_expert_scale_kernel<<<blocks_s, threads_s, 0, stream>>>(
            static_cast<float*>(routing.expert_weights.data),
            static_cast<const int32_t*>(routing.expert_indices.data),
            static_cast<const half*>(ly.expert_down_scale.data), static_cast<int>(n_weights));
        IMP_CUDA_CHECK_LAUNCH();
    }
}

}  // namespace imp
