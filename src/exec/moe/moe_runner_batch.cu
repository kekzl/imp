// MoE routing (compute_moe_routing) and its 3 diagnostic kernels: expert imbalance, histogram, trace.
// The per-qtype batched prefill paths are host C++ in moe_runner_prefill.cpp.

#include "core/dispatch_policy.h"
#include "core/process_diag.h"
#include "exec/inference_state.h"
#include "exec/moe/moe_runner.h"
#include "model/model.h"
#include "exec/moe/moe_imbalance.h"
#include "exec/moe/moe_runner_internal.h"
#include "exec/moe/moe_runner_kernels.cuh"
#include "exec/executor_kernels.h"
#include "exec/executor_debug.h"
#include "compute/gemm.h"
#include "compute/gemm_f16_tile.h"
#include "compute/gemm_grouped_nvfp4_tile.h"
#include "compute/moe_route_quant.h"
#include "compute/moe_routing.h"
#include "core/config/moe.h"
#include "exec/moe/moe_router_route.h"
#include "core/logging.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <utility>
#include <vector>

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

// Unfused router logits [n, ne] FP32. n = 1 and few_step_rows get the decode
// step's gemv_gate_fp32 bits per row; other row-invariant routers gemm_gate_fp32_rows; the rest a GEMM.
static void router_logits_unfused(const ExecServices& svc, const Tensor& gate, const Tensor& in, int n,
                                  int ne, int d, bool few_rows, float* out, cudaStream_t stream) {
    const bool f16 = svc.compute_dtype == QType::F16 && gate.qtype == QType::F16;
    const auto* w = static_cast<const half*>(gate.data);
    const auto* x = static_cast<const half*>(in.data);
    if (f16 && n == 1)
        gemv_gate_fp32(w, x, out, ne, d, stream);
    else if (f16 && few_rows && in.stride[0] == d)
        gemv_gate_fp32_rows(w, x, out, n, ne, d, stream);
    else if (row_invariant_router(svc.compute_dtype, gate, in, d))
        gemm_gate_fp32_rows(w, x, out, n, ne, d, stream);
    else
        router_logits_gemm(in, gate, svc.moe.gathered.data, svc.compute_dtype, out, n, ne,
                           svc.moe.router_ws.get(), svc.moe.router_ws_bytes, stream);
}

// The per-launch imbalance accumulator (#1548), allocated on first use; null = this layer is not recorded.
static unsigned int* moe_imbalance_acc(const ExecServices& svc, int layer, int ne, cudaStream_t stream) {
    MoEWorkspace& moe = svc.moe;
    const int n_layers = svc.model->config().n_layers;
    if (moe.imb_acc.get() == nullptr && n_layers > 0) {
        const size_t bytes = static_cast<size_t>(n_layers) * 4 * sizeof(unsigned int);
        moe.imb_acc = DeviceOwned<unsigned int>::allocate(svc.vram, bytes, "moe_imbalance");
        if (moe.imb_acc.get() != nullptr) {
            IMP_CUDA_CHECK_LOG(cudaMemsetAsync(moe.imb_acc.get(), 0, bytes, stream));
            moe.imb_layers = n_layers;
            moe.imb_experts = ne;
        }
    }
    if (moe.imb_acc.get() == nullptr || layer >= moe.imb_layers || ne != moe.imb_experts)
        return nullptr;
    return moe.imb_acc.get();
}

// Per-launch expert imbalance (#1548), always on (not diagnostics-gated): answers "is this layer
// padding-bound" for a running server, unlike the histogram written at shutdown. n > 1 only: a decode step
// routes one token and a launch per MoE layer would decide nothing (~48 launches per decode step).
static void record_moe_imbalance(const ExecServices& svc, int layer, int n, int ne,
                                 const MoeRoutingOwned& routing, cudaStream_t stream) {
    unsigned int* imb_acc = n > 1 && ne > 0 ? moe_imbalance_acc(svc, layer, ne, stream) : nullptr;
    if (imb_acc == nullptr)
        return;
    moe_imbalance_kernel<<<1, 256, 0, stream>>>(static_cast<const int32_t*>(routing.expert_offsets.data),
                                                imb_acc, ne, layer);
    IMP_CUDA_CHECK_LAUNCH();
}

namespace {

// Decode rows bound for the grouped NVFP4 path (q->x set by phase 3), routed by route_rows_fused.
struct RouteRowsIn {
    const Tensor* in;
    int n, ne, top_k;
    bool use_sigmoid, norm_weights, decode_fast;
    const void* score_bias;
    MoeGroupLimit grp;
    const MoeRouteQuantOut* q;
};

bool route_rows_fused_ok(const ExecServices& svc, const TransformerLayer& ly, const RouteRowsIn& r) {
    const auto& buf = svc.moe.routing_buffers;
    const Tensor& in = *r.in;
    const bool logit_bias = svc.model->profile().moe_router_logit_bias && ly.router_bias.data != nullptr;
    const bool rows = r.n >= 2 && r.n <= imp::cfg::kMoeNvfp4DecodeRows && !r.decode_fast;
    const bool f16 = svc.compute_dtype == QType::F16 && ly.moe_gate.qtype == QType::F16 &&
                     !row_invariant_router(svc.compute_dtype, ly.moe_gate, in, static_cast<int>(in.shape[1]));
    const bool bufs = buf.pool != nullptr && buf.token_to_expanded != nullptr && r.n <= buf.max_tokens &&
                      r.ne <= buf.max_experts;
    return r.q != nullptr && r.q->x != nullptr && rows && f16 && bufs && !logit_bias &&
           !debug_forward_enabled() && moe_route_permute_quant_supported(r.n, r.top_k, r.ne, r.q->K);
}

// cuBLAS router GEMM, top-k on its fp16 logits (no fp16_to_fp32), moe_route_permute_quant: replaces the
// widening, both moe_permute kernels, moe_imbalance_kernel and the grouped path's SFA scan + gate/up
// quantize. false = not taken, nothing launched. quantized: gate/up input and imbalance counters written.
bool route_rows_fused(const ExecServices& svc, int layer, const RouteRowsIn& r, MoeRoutingOwned& routing,
                      bool& quantized, cudaStream_t stream) {
    const auto& ly = svc.model->layer(layer);
    if (!route_rows_fused_ok(svc, ly, r))
        return false;
    auto& buf = svc.moe.routing_buffers;
    int64_t shape[2] = {static_cast<int64_t>(r.n), static_cast<int64_t>(r.ne)};
    Tensor logits(svc.moe.gathered.data, QType::F16, 2, shape, true);
    gemm(*r.in, ly.moe_gate, logits, 1.0f, 0.0f, stream);
    moe_topk_gating(logits, r.top_k, buf, routing, stream, r.use_sigmoid, r.norm_weights, r.score_bias,
                    /*skip_sorting=*/true, r.grp);
    MoeRoutePermuteArgs a;
    a.expert_indices = buf.expert_indices;
    a.n_tokens = r.n;
    a.top_k = r.top_k;
    a.n_experts = r.ne;
    a.sorted_token_ids = buf.sorted_token_ids;
    a.sorted_flat_idx = buf.sorted_token_ids + (static_cast<ptrdiff_t>(r.n) * r.top_k);
    a.expert_offsets = buf.expert_offsets;
    a.token_to_expanded = buf.token_to_expanded;
    unsigned int* acc = moe_imbalance_acc(svc, layer, r.ne, stream);
    a.imb_slot = acc != nullptr ? acc + (static_cast<size_t>(layer) * 4) : nullptr;
    a.q = *r.q;
    quantized = moe_route_permute_quant(a, stream);
    if (!quantized)
        moe_topk_finish(r.n, r.ne, r.top_k, buf, routing, stream, /*skip_sorting=*/false);
    return true;
}

}  // namespace

// The gate/up quantize the grouped NVFP4 decode rows run first (GateUpInput, no zero pass), for the routing
// permute launch (moe_route_quant.h); x == nullptr = none. grouped_rows: the layer reaches that path. A wrong
// guess costs one wasted quantize, never output: the grouped path reads it only via ctx.gate_up_quantized.
MoeRouteQuantOut gate_up_route_quant(const ExecServices& svc, int layer, const MoeFfnContext& ctx,
                                     bool grouped_rows) {
    MoEWorkspace& moe = svc.moe;
    const bool rows = grouped_rows && ctx.n > 1 && ctx.n <= imp::cfg::kMoeNvfp4DecodeRows &&
                      !ctx.will_decode_fast;
    const bool path = svc.calib == nullptr && !svc.model->profile().moe_expert_bias_glu &&
                      svc.compute_dtype == QType::F16 && ctx.no.qtype == QType::F16 &&
                      ctx.no.stride[0] == ctx.d && gemm_grouped_nvfp4_moe_supports(ctx.ne, ctx.d, ctx.eff);
    const bool bufs = moe.grouped_packed.get() && moe.grouped_sf.get() && moe.d_M_per.data() &&
                      moe.d_M_per_count >= ctx.ne && moe.d_sfa_offsets.data() &&
                      moe.grouped_sfa_ptrs.data() && moe.grouped_sfa_ptrs_count >= ctx.ne &&
                      moe.d_B_ptrs_cache.data() && moe.d_SFB_ptrs_cache.data() && moe.d_alpha_full.data();
    if (!rows || !path || !bufs)
        return {};
    MoeRouteQuantOut q;
    q.x = static_cast<const half*>(ctx.no.data);
    q.packed = static_cast<uint8_t*>(moe.grouped_packed.get());
    q.sf_base = static_cast<uint8_t*>(moe.grouped_sf.get());
    q.sfa_bases = moe.grouped_sfa_ptrs.data();
    q.M_per = moe.d_M_per.data();
    q.sfa_offsets = moe.d_sfa_offsets.data();
    q.K = ctx.d;
    q.act_scale = moe.act_scales(layer).gu;
    return q;
}

// One decode row and per-slot rows read the routing in row order: no expert sort.
static bool keeps_row_order(bool one_row, bool slot_rows) { return one_row || slot_rows; }

void MoeRunner::compute_moe_routing(int layer, cudaStream_t stream, int n, int d, int ne, int top_k,
                                    const Tensor& router_in, bool fp32_gate_logits_ready,
                                    bool will_decode_fast, const void* router_bias_ptr, bool use_sigmoid,
                                    bool norm_weights, MoeRoutingOwned& routing) {
    const auto& cfg = svc_.model->config();
    const auto& ly = svc_.model->layer(layer);
    const MoeGroupLimit grp{cfg.moe_n_group, cfg.moe_topk_group};
    const bool unsorted = std::exchange(route_rows_unsorted_, false);  // phase 3, this call only
    const bool few_rows = std::exchange(route_few_rows_, false);       // phase 3, this call only

    auto run_topk = [&](const Tensor& logits_f32) {
        // gpt-oss (#547): router bias is a true LINEAR bias on the logits, added
        // before softmax/top-k, shifting selection AND the renormalized top-k
        // weights (HF's topk(logits+b) -> softmax-over-selected). Distinct from
        // DeepSeek's selection-only score_bias (router_bias_ptr).
        if (svc_.model->profile().moe_router_logit_bias && ly.router_bias.data != nullptr)
            moe_add_logit_bias(static_cast<float*>(logits_f32.data), ly.router_bias.data, n, ne, stream);
        // A device expert cache decode row is routed by the resolve kernel instead (B-59).
        run_topk_or_defer_(layer, logits_f32, top_k, use_sigmoid, norm_weights, router_bias_ptr, grp,
                           will_decode_fast, routing, stream, unsorted);
    };

    // Fused gate GEMV+topk only profitable when n_experts <= warps (8). Higher
    // counts (e.g. 128) prefer separate gemv_gate_fp32 (one warp per expert
    // row, 128 parallel warps in 16 blocks of 8). Narrowing the block to raise
    // SM occupancy makes it SLOWER: the work is pinned at 128 warps by
    // one-warp-per-row, so redistributing only removes each SM's ability to
    // hide DRAM latency across warps. A real speedup needs K split across
    // several warps per row, an algorithm change.
    constexpr int kMaxFusedExperts = 8;
    const MoeRouteQuantOut* gate_up_q = std::exchange(route_quant_, nullptr);  // phase 3, this call only
    bool& quantized = route_quantized_;  // route_rows_fused wrote the gate/up input (gate_up_q)
    quantized = false;

    if (fp32_gate_logits_ready) {
        Tensor gate_logits_f32 = slice_rows(svc_.moe.gate_logits, n);
        run_topk(gate_logits_f32);
    } else if (router_fused_route(
                   {.few_rows = few_rows,
                    .gate_up_q = gate_up_q,
                    .in = &router_in,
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
        moe_topk_finish(n, ne, top_k, svc_.moe.routing_buffers, routing, stream,
                        keeps_row_order(will_decode_fast, unsorted));
    } else if (ne <= grp.fused_expert_cap(kMaxFusedExperts) && n == 1 && svc_.compute_dtype == QType::F16 &&
               ly.moe_gate.qtype == QType::F16 && svc_.moe.routing_buffers.pool && will_decode_fast) {
        // Fused: gate GEMV + softmax/sigmoid + top-k in one kernel
        moe_gate_topk_fused(static_cast<const half*>(ly.moe_gate.data),
                            static_cast<const half*>(router_in.data), ne, d, top_k, svc_.moe.routing_buffers,
                            routing, stream, use_sigmoid, norm_weights, router_bias_ptr);
    } else if (route_rows_fused(svc_, layer,
                                {&router_in, n, ne, top_k, use_sigmoid, norm_weights, will_decode_fast,
                                 router_bias_ptr, grp, gate_up_q},
                                routing, quantized, stream)) {
        // Decode rows: router GEMM, fp16 top-k, permute + imbalance (+ gate/up quantize when quantized).
    } else {
        Tensor gate_logits_f32 = slice_rows(svc_.moe.gate_logits, n);
        router_logits_unfused(svc_, ly.moe_gate, router_in, n, ne, d, few_rows,
                              static_cast<float*>(gate_logits_f32.data), stream);

        if (debug_forward_enabled() && layer == 0)
            dump_router_logits_l0(n, ne, static_cast<const float*>(gate_logits_f32.data));
        run_topk(gate_logits_f32);
    }

    // route_rows_fused records it in its permute launch (quantized); unsorted rows have no offsets.
    if (!quantized && !unsorted)
        record_moe_imbalance(svc_, layer, n, ne, routing, stream);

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

    // Per-expert weight scaling (Nemotron: scale = 2.5). A row routed by the resolve kernel (pending_route_)
    // gets it there.
    if (cfg.expert_weights_scale != 1.0f && pending_route_.logits == nullptr) {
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
