// Decode side streams of the device expert cache path (moe_runner_nvfp4_host.cu): the shared
// expert FFN and the miss gather run beside the
// routed GEMVs; joins keep the add order, so output bits match the serial path.
#include "exec/moe/moe_runner.h"
#include "exec/moe/moe_defer_topk_decision.h"
#include "exec/layer_shape.h"
#include "model/model.h"
#include "core/dispatch_policy_fwd.h"
#include "core/config/diagnostics.h"
#include "core/config/moe.h"  // kMoeExpertPrefetch*, kMoeInlineStageCoverage
#include "exec/executor_helpers.h"
#include "exec/executor_kernels.h"
#include "core/logging.h"
#include "exec/expert_batch_policy.h"
#include "compute/gemm.h"
#include "compute/gated_residual.h"
#include "compute/moe_routing.h"
#include "compute/moe_post_fused.h"
#include "exec/executor_debug.h"
#include "exec/moe/moe_runner_internal.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <utility>

namespace imp {

static_assert(kHostExpertAutoBatch <= kDevExpertMaxRows, "auto batch rows must fit one device resolve");

void MoeRunner::init_shexp_overlap_() {
    free_shexp_overlap_();
    const auto& prof = svc_.model->profile();
    if (svc_.compute_dtype != QType::F16 || prof.sandwich_norms || prof.sanitize_ffn_fp16)
        return;
    const auto& cfg = svc_.model->config();
    int eff = 0;
    for (int i = 0; i < cfg.n_layers; ++i) {
        const auto& ly = svc_.model->layer(i);
        const bool resident_nvfp4 = ly.nvfp4_moe_up_ptr != nullptr && ly.nvfp4_moe_down_ptr != nullptr;
        if ((svc_.dev_expert_cache.layer_ready(i) || resident_nvfp4) && ly.w_up_shared.data != nullptr)
            eff = std::max(eff, static_cast<int>(ly.w_up_shared.shape[0]));
    }
    if (eff == 0)
        return;
    auto& o = shexp_overlap_;
    // Host-expert decode rows fork up to kMoeNvfp4DecodeRows (moe_ffn_phase3_route_), resident ones up to 8.
    const int rows = std::max(kDevExpertMaxRows, imp::cfg::kMoeNvfp4DecodeRows);
    const size_t bytes = static_cast<size_t>(rows) * ((3 * static_cast<size_t>(eff)) + cfg.d_model) *
                         sizeof(half);
    o.buf = DeviceOwned<char>::allocate(svc_.vram, bytes, "shexp_overlap");
    if (!o.buf || !o.stream.create() || !o.fork.create() || !o.join.create()) {
        IMP_LOG_WARN("shared_expert_overlap: side stream setup failed, shared expert stays serial");
        free_shexp_overlap_();
        return;
    }
    o.eff = eff;
    o.d = cfg.d_model;
    o.rows = rows;
    IMP_LOG_INFO(
        "shared_expert_overlap: decode shared expert (eff %d) runs on a side stream beside routing and the "
        "routed experts",
        eff);
}

void MoeRunner::free_shexp_overlap_() {
    auto& o = shexp_overlap_;
    o.stream.reset();
    o.fork.reset();
    o.join.reset();
    o.buf.reset();
    o.eff = o.d = o.rows = 0;
    o.pending = false;
}

void MoeRunner::init_gather_overlap_() {
    auto& g = gather_overlap_;
    g.stream.reset();
    g.resolved.reset();
    g.gathered.reset();
    g.pf_stream.reset();
    g.pf_layer = -1;
    if (svc_.moe.entry_miss() == nullptr)
        return;
    if (!g.stream.create() || !g.resolved.create() || !g.gathered.create()) {
        IMP_LOG_WARN("expert_gather_overlap: side stream setup failed, the gather stays in line");
        g.stream.reset();
        return;
    }
    int n_dev = 0, n_inline = 0;
    for (int i = 0; i < svc_.model->config().n_layers; ++i) {
        if (!svc_.dev_expert_cache.layer_ready(i))
            continue;
        ++n_dev;
        if (!svc_.dev_expert_cache.layer_tiered(i) &&
            svc_.dev_expert_cache.coverage(i) >= imp::cfg::kMoeInlineStageCoverage)
            ++n_inline;
    }
    IMP_LOG_INFO(
        "expert_gather_overlap: routed experts that hit run beside the miss gather on %d of %d cached "
        "layers, %d stage inline (pool >= %.2f of the keys)",
        n_dev - n_inline, n_dev, n_inline, imp::cfg::kMoeInlineStageCoverage);
    // imp::cfg::kMoeExpertPrefetch keys issue prefetches; diagnostics.moe_expert_trace alone records the
    // predictions (main stream, in trace order) without prefetching.
    const int budget = std::clamp(imp::cfg::kMoeExpertPrefetch, 0, kDevExpertPrefetchMax);
    const bool trace = !diagnostics_section(svc_.dispatch_policy()).moe_expert_trace.empty();
    if ((budget > 0 || trace) &&
        !svc_.dev_expert_cache.enable_prefetch(budget > 0 ? budget : 1, imp::cfg::kMoeExpertPrefetchBlocks))
        IMP_LOG_WARN("expert_prefetch: tables not allocated, no next-layer prediction");
    if (budget > 0 && svc_.dev_expert_cache.prefetch_on() &&
        (!g.pf_stream.create() || !g.pf_fork.create() || !g.pf_read.create() || !g.pf_ready.create() ||
         !g.pf_gathered.create())) {
        IMP_LOG_WARN("expert_prefetch: side stream setup failed, no prefetch");
        g.pf_stream.reset();
    }
    g.pf_x = {};
    if (svc_.dev_expert_cache.prefetch_on() && svc_.model->profile().gated_residual && svc_.vram != nullptr)
        g.pf_x = VramOwned<char>(*svc_.vram, svc_.model->config().d_model * sizeof(half),
                                 "expert_prefetch_x");
}

bool MoeRunner::predict_next_experts_(int layer, const void* x, cudaStream_t stream) {
    auto& g = gather_overlap_;
    const int next = layer + 1;
    const auto& cfg = svc_.model->config();
    if (!svc_.dev_expert_cache.prefetch_on() || x == nullptr || svc_.cur_n_tokens != 1 ||
        next >= cfg.n_layers || !layer_is_moe(svc_.model->layer(next)) ||
        !svc_.dev_expert_cache.layer_ready(next) || svc_.dev_expert_cache.layer_tiered(next))
        return false;
    const Tensor& gate = svc_.model->layer(next).moe_gate;
    if (gate.data == nullptr || gate.qtype != QType::F16 || !gate.on_device ||
        svc_.compute_dtype != QType::F16 || gate.shape[0] != cfg.n_experts || gate.shape[1] != cfg.d_model)
        return false;
    const bool issue = static_cast<bool>(g.pf_stream);
    cudaStream_t ps = issue ? static_cast<cudaStream_t>(g.pf_stream) : stream;
    if (issue) {
        svc_.dev_expert_cache.take_over(stream);  // a table reset must precede the fork, not race the resolve
        IMP_CUDA_CHECK_LOG(cudaEventRecord(g.pf_fork, stream));
        IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(ps, g.pf_fork, 0));
    }
    // Qwen4Exp: the hc streams this MoE block read, normed with the next block's mlp weights and summed.
    const auto& nly = svc_.model->layer(next);
    if (g.pf_x && nly.hc_mlp_norm.data != nullptr &&
        hc_norm_sum(static_cast<const half*>(svc_.hc_hidden.data),
                    static_cast<const half*>(nly.hc_mlp_norm.data), reinterpret_cast<half*>(g.pf_x.get()),
                    cfg.hc_count, cfg.d_model, cfg.rms_norm_eps, ps))
        x = g.pf_x.get();
    gemv_gate_fp32(static_cast<const half*>(gate.data), static_cast<const half*>(x),
                   svc_.dev_expert_cache.pf_logits(), cfg.n_experts, cfg.d_model, ps);
    if (issue)  // x (norm_out_) and hc_hidden_ read: main may overwrite after (it waits on the gather)
        IMP_CUDA_CHECK_LOG(cudaEventRecord(g.pf_read, ps));
    DeviceExpertCache::PredTrace tr;
    if (svc_.moe.expert_trace.get() != nullptr && svc_.moe.trace_top_k == cfg.n_experts_active)
        tr = {svc_.moe.expert_trace.get(), svc_.moe.trace_weights, svc_.moe.trace_cursor.get(),
              static_cast<unsigned long long>(svc_.moe.trace_capacity)};
    svc_.dev_expert_cache.predict_topk(svc_.dev_expert_cache.pf_logits(), cfg.n_experts, cfg.n_experts_active,
                                       next, tr, ps);
    if (!issue)
        return false;
    svc_.dev_expert_cache.prefetch_resolve(next, cfg.n_experts_active, ps);
    IMP_CUDA_CHECK_LOG(cudaEventRecord(g.pf_ready, ps));
    return true;
}

void MoeRunner::join_expert_prefetch_(cudaStream_t stream) {
    auto& g = gather_overlap_;
    if (g.pf_layer < 0)
        return;
    IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(stream, g.pf_ready, 0));
    IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(stream, g.pf_gathered, 0));
    g.pf_layer = -1;
}

bool MoeRunner::fork_shared_expert_(int layer, cudaStream_t stream, int d, const Tensor& no) {
    auto& o = shexp_overlap_;
    const auto& ly = svc_.model->layer(layer);
    if (!o.stream || o.pending || ly.w_up_shared.data == nullptr || no.shape[0] > o.rows || d != o.d ||
        ly.w_up_shared.shape[0] > o.eff)
        return false;
    const int n = static_cast<int>(no.shape[0]);
    const size_t e = static_cast<size_t>(o.rows) * o.eff * sizeof(half);  // one [rows, eff] block
    IMP_CUDA_CHECK_LOG(cudaEventRecord(o.fork, stream));
    IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(o.stream, o.fork, 0));
    char* const b = o.buf.get();
    (void)shared_expert_core_(layer, o.stream, n, d, svc_.model->config().rms_norm_eps, no, b, b + e,
                              b + (2 * e), b + (3 * e));
    IMP_CUDA_CHECK_LOG(cudaEventRecord(o.join, o.stream));
    o.pending = true;
    return true;
}

// Runs beside the routing tail and the grouped decode GEMM (own kernels); the cuBLAS fallbacks call
// wait_shared_expert_ first. Phase 8 adds in the serial order.
bool MoeRunner::fork_staged_shared_expert_(int layer, cudaStream_t stream, int n, int d, const Tensor& no) {
    const auto& ly = svc_.model->layer(layer);
    const bool f16 = ly.w_up_shared.qtype == QType::F16 && ly.w_down_shared.qtype == QType::F16 &&
                     (ly.w_gate_shared.data == nullptr || ly.w_gate_shared.qtype == QType::F16);
    return n > 1 && n <= imp::cfg::kMoeNvfp4DecodeRows && f16 &&
           svc_.dev_expert_cache.stages_in_place(layer) && fork_shared_expert_(layer, stream, d, no);
}

bool MoeRunner::join_shared_expert_(cudaStream_t stream, int n, int d, Tensor& h) {
    auto& o = shexp_overlap_;
    if (!o.pending)
        return false;
    o.pending = false;
    IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(stream, o.join, 0));
    const int64_t shape[2] = {n, d};
    Tensor sh_down(o.down(), svc_.compute_dtype, 2, shape, true);
    elementwise_add(h, sh_down, stream);
    return true;
}

namespace {

// The phase-8 tail moe_post_fused reproduces: shared add, then residual add, nothing in between.
bool moe_post_fusable(const ExecServices& svc, const MoeFfnContext& ctx, int layer, bool identity_rows) {
    const auto& prof = svc.model->profile();
    const auto& ly = svc.model->layer(layer);
    if (!prof.gated_residual || svc.compute_dtype != QType::F16 || ctx.n < 1 ||
        ctx.n > imp::cfg::kMoeNvfp4DecodeRows)
        return false;
    // Scatter bias, FP32 residual, branch norms, debug dumps of the intermediate h: old sequence.
    if ((ctx.routing.token_to_expanded == nullptr && !identity_rows) || ctx.scatter_down_bias != nullptr ||
        ctx.residual_fused || ctx.moe_use_fp32_residual || svc.fp32_accum_buf.get() != nullptr ||
        debug_forward_enabled())
        return false;
    return ly.w_up_shared.data != nullptr && ly.post_ffn_norm.data == nullptr &&
           ly.ffn_post_norm_2.data == nullptr && !prof.sandwich_norms && !prof.sanitize_ffn_fp16 &&
           ctx.h.qtype == QType::F16 && ctx.r.qtype == QType::F16;
}

// hc_write_ folded in: the forward runs it right after the FFN (no parallel block) iff hc_read_ left the
// block input in residual. Same views as hc_write_ (each retires the stamps on its buffer).
void plan_hc_write(ExecServices& svc, int n, MoePostFusedArgs& a) {
    const auto& cfg = svc.model->config();
    if (cfg.parallel_block || !svc.hc_ledger.holds_input() || svc.hc_hidden.data == nullptr ||
        svc.hc_mixed.data == nullptr || svc.hc_inj.data == nullptr)
        return;
    (void)svc.view_tokens(svc.hidden, n);
    a.hc_hidden = static_cast<half*>(svc.view_tokens(svc.hc_hidden, n).data);
    a.hc_mixed = static_cast<const half*>(svc.view_tokens(svc.hc_mixed, n).data);
    a.hc_inj = static_cast<const half*>(svc.view_tokens(svc.hc_inj, n).data);
    a.hc = cfg.hc_count;
}

}  // namespace

bool run_moe_post_fused(ExecServices& svc, MoeFfnContext& ctx, int layer, const void* shared,
                        cudaEvent_t join, cudaStream_t stream, const void* rows_down,
                        const float* rows_weights) {
    const bool identity = rows_down != nullptr;
    if (!moe_post_fusable(svc, ctx, layer, identity))
        return false;
    MoePostFusedArgs a;
    a.expert_output = static_cast<const half*>(identity ? rows_down : svc.moe.expert_down.data);
    a.token_to_expanded = identity ? nullptr : ctx.routing.token_to_expanded;
    a.expert_weights = identity ? rows_weights : static_cast<const float*>(ctx.routing.expert_weights.data);
    a.shared = static_cast<const half*>(shared);
    a.residual = static_cast<const half*>(ctx.r.data);
    a.out = static_cast<half*>(ctx.h.data);
    a.n = ctx.n;
    a.d = ctx.d;
    a.top_k = ctx.top_k;
    plan_hc_write(svc, ctx.n, a);
    if (!moe_post_fused_supported(a)) {
        a.hc_hidden = nullptr;  // retry without the hc_write fold
        a.hc_mixed = a.hc_inj = nullptr;
        a.hc = 0;
        if (!moe_post_fused_supported(a))
            return false;
    }
    IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(stream, join, 0));
    moe_post_fused(a, stream);
    ctx.residual_fused = ctx.post_fused = true;
    if (a.hc_hidden != nullptr)
        IMP_CHECK(svc.hc_ledger.write(), "MoE layer %d: hc_write folded into the tail with none owed", layer);
    return true;
}

void MoeRunner::wait_shared_expert_(cudaStream_t stream) const {
    if (shexp_overlap_.pending)
        IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(stream, shexp_overlap_.join, 0));
}

// Exactly the decode rows run_moe_decode_fast sends to run_moe_decode_nvfp4_host's device cache branch, and
// no reader of the routing in between (histogram, trace, weight scales, debug dumps).
bool MoeRunner::defer_topk_to_resolve_(int layer, const Tensor& logits, int top_k, bool sigmoid,
                                       const void* score_bias, MoeGroupLimit grp, bool decode_fast,
                                       bool unsorted) {
    const auto& ly = svc_.model->layer(layer);
    const auto& prof = svc_.model->profile();
    const auto& diag = diagnostics_section(svc_.dispatch_policy());
    // Softmax, or sigmoid with an optional selection-only bias; the scores fit the resolve block's stamps.
    DeferTopkInputs in;
    in.one_row = logits.shape[0] == 1;
    in.decode_fast = decode_fast;
    in.verify_rows = unsorted && dev_route_rows_ok(logits.shape[0], logits.shape[1], top_k, sigmoid) &&
                     rows_share_one_resolve(svc_, layer, static_cast<int>(logits.shape[0]), top_k);
    in.sigmoid = sigmoid;
    in.score_bias = score_bias != nullptr;
    in.group_limited = grp.active();
    in.n_scores = logits.shape[1] * (score_bias != nullptr ? 2 : 1);
    in.top_k = top_k;
    in.max_scores = kDevRouteMaxScores;
    in.max_top_k = kDevExpertMaxTopK;
    in.routing_pool = svc_.moe.routing_buffers.pool != nullptr;
    in.cache_layer_ready = svc_.dev_expert_cache.layer_ready(layer);
    in.fused_up = ly.nvfp4_moe_up_ptr != nullptr;
    in.expert_bias_glu = prof.moe_expert_bias_glu;
    in.expert_out_scale = prof.expert_out_scale;
    in.expert_hist = !diag.moe_expert_hist.empty();
    in.expert_trace = !diag.moe_expert_trace.empty();
    in.debug_forward = debug_forward_enabled();
    // Probed last, only when every cheaper term passes (as the && chain did): it walks the expert tables.
    in.host_decode_ready = true;
    return can_defer_topk(in) && nvfp4_host_decode_ready(ly, layer, svc_.expert_cache, svc_.moe, top_k);
}

void MoeRunner::run_topk_or_defer_(int layer, const Tensor& logits, int top_k, bool sigmoid, bool normalize,
                                   const void* score_bias, MoeGroupLimit grp, bool decode_fast,
                                   MoeRoutingOwned& routing, cudaStream_t stream, bool unsorted) {
    IMP_CHECK(pending_route_.logits == nullptr, "MoE layer %d: a deferred top-k was never resolved", layer);
    if (defer_topk_to_resolve_(layer, logits, top_k, sigmoid, score_bias, grp, decode_fast, unsorted)) {
        pending_route_ = {static_cast<const float*>(logits.data),
                          svc_.moe.routing_buffers.expert_indices,
                          svc_.moe.routing_buffers.expert_weights,
                          normalize,
                          sigmoid,
                          static_cast<const half*>(score_bias),
                          svc_.model->config().expert_weights_scale};
        // skip_sorting: no launch, only the result views over the routing buffers.
        moe_topk_finish(static_cast<int>(logits.shape[0]), static_cast<int>(logits.shape[1]), top_k,
                        svc_.moe.routing_buffers, routing, stream,
                        /*skip_sorting=*/true);
    } else if (svc_.moe.routing_buffers.pool) {
        moe_topk_gating(logits, top_k, svc_.moe.routing_buffers, routing, stream, sigmoid, normalize,
                        score_bias,
                        /*skip_sorting=*/decode_fast || unsorted, grp);
    } else {
        moe_topk_gating(logits, top_k, routing, stream, sigmoid, normalize, score_bias, grp);
    }
}

bool MoeRunner::stage_dev_experts_(int layer, const int32_t* expert_indices, int top_k, int n_rows,
                                   bool non_gated_experts, size_t* ms_off, const void* x,
                                   cudaStream_t stream) {
    const DevRouteTopk route = std::exchange(pending_route_, DevRouteTopk{});
    for (int p = 0; p < kExpertProjCount; ++p)
        ms_off[p] = svc_.dev_expert_cache.ms_off(layer, p);
    // Gated only: relu_sqr runs in place, a second pass would square the hit rows twice.
    auto& g = gather_overlap_;
    const bool pf_here = g.pf_layer == layer && n_rows == 1;
    // A pool holding most keys stages inline: one GEMV pass after the gather beats the hit pass +
    // miss pass + next-layer prefetch (imp::cfg::kMoeInlineStageCoverage).
    const bool inline_stage = !g.stream || non_gated_experts ||
                              (!svc_.dev_expert_cache.layer_tiered(layer) &&
                               svc_.dev_expert_cache.coverage(layer) >= imp::cfg::kMoeInlineStageCoverage);
    if (inline_stage || svc_.dev_expert_cache.layer_tiered(layer) || !pf_here)
        join_expert_prefetch_(stream);  // no-op without a prefetch in flight
    // Tiered layers too: the miss gather waits for the tier ack on the gather stream, the hit GEMVs run.
    if (inline_stage) {
        svc_.dev_expert_cache.resolve_and_stage(layer, expert_indices, top_k, n_rows,
                                                svc_.moe.d_slot_idx.get(), stream, route);
        return false;
    }
    if (pf_here)  // this layer's tables are settled once its prefetch resolve ran
        IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(stream, g.pf_ready, 0));
    g.pf_layer = -1;
    const bool pf_next = !non_gated_experts &&
                         predict_next_experts_(layer, n_rows == 1 ? x : nullptr, stream);
    svc_.dev_expert_cache.resolve(layer, expert_indices, top_k, n_rows, svc_.moe.d_slot_idx.get(),
                                  svc_.moe.entry_miss(), stream, route);
    IMP_CUDA_CHECK_LOG(cudaEventRecord(g.resolved, stream));
    IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(g.stream, g.resolved, 0));
    svc_.dev_expert_cache.gather(layer, top_k, n_rows, g.stream);
    if (pf_next)  // main overwrites the predictor's inputs only after `gathered`; the copy does not wait
        IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(g.stream, g.pf_read, 0));
    IMP_CUDA_CHECK_LOG(cudaEventRecord(g.gathered, g.stream));
    if (pf_next) {  // behind this layer's misses on the same stream: the next layer's gather follows it
        IMP_CUDA_CHECK_LOG(cudaStreamWaitEvent(g.stream, g.pf_ready, 0));
        svc_.dev_expert_cache.prefetch_gather(layer + 1, g.stream);
        IMP_CUDA_CHECK_LOG(cudaEventRecord(g.pf_gathered, g.stream));
        g.pf_layer = layer + 1;
    }
    return true;
}

}  // namespace imp
