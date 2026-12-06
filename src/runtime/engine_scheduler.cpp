// Engine scheduler: per-step prefill + decode driver.
//
// Top-level flow:
//   step() → step_schedule() → step_prefill() OR decode_.step_decode()
//
// Prefill execution lives in engine_prefill.cpp (serial chunked path) and
// engine_prefill_ragged.cpp (cross-sequence ragged path); the batched decode step in
// decode_step/decode_step.h; the pipelined batched decode, the async graph loop and the
// constrained pipeline in decode_graph/decode_graph_runner.h.
//
// Async graph resume:
//   DecodeGraphRunner::resume_loop — for the CUDA-graph-captured decode path.

#include "runtime/engine.h"
#include "runtime/config.h"
#include "core/config/diagnostics.h"
#include "compute/dispatch_record.h"  // resolved-path summary (#1205)
#include "core/logging.h"

#include <chrono>
#include <cstdio>
#include <string>

namespace imp {

// =====================================================================
// step() — main inference loop
// =====================================================================


// =====================================================================
// step() — main inference loop
// =====================================================================

// The resolved-dispatch summary must survive EVERY exit from the step body,
// which is why the body is wrapped instead of ending with the call (#1205):
// once the async conditional graph loop is armed, decode returns from the
// `async_result == 1` fast path below and never reaches a trailing call.
bool Engine::step() {
    const bool more = step_impl_();
    log_resolved_dispatch_once_();
    publish_metrics_snapshot();  // the one per-step write /metrics reads (C-13)
    return more;
}

namespace {
struct OutsideTiming {
    double resume = 0, cp = 0, sched = 0, prefill = 0, decode_wrap = 0;
    int n = 0;
};
OutsideTiming g_ot;
}  // namespace

bool Engine::step_impl_() {
    mixed_served_this_step_ = false;
    cfg_tick_();  // guidance: release held owners, end shadows of finished owners (row 117)
    const bool s_ot = runtime_config_.diagnostics->step_timing;
    std::chrono::steady_clock::time_point o0, o1, o2, o3, o4;
    if (s_ot)
        o0 = std::chrono::steady_clock::now();
    // Fast path: async conditional graph loop completed on GPU.
    std::shared_ptr<Request> lane_done;  // a lane finished its request: Engine finishes it
    int async_result = graph_.resume_loop(lane_done);
    if (async_result == 1)
        return true;  // still running
    if (async_result == -1) {
        teardown_.finish(lane_done);
        return scheduler_->has_pending() || scheduler_->active_count() > 0;
    }

    // Fast path: pipelined constrained decode (json/schema) — one token/tick.
    if (s_ot)
        o1 = std::chrono::steady_clock::now();
    int cp_result = graph_.step_constrained(lane_done);
    if (cp_result == 1)
        return true;
    if (cp_result == -1) {
        teardown_.finish(lane_done);
        return scheduler_->has_pending() || scheduler_->active_count() > 0;
    }

    // Schedule prefill/decode batches and reconfigure green contexts.
    if (s_ot)
        o2 = std::chrono::steady_clock::now();
    if (!step_schedule()) {
        // No schedulable work — but an in-flight pipelined step may still
        // hold tokens + deferred KV (all rows finished last step). Drain so
        // nothing leaks while the engine idles.
        if (graph_.pipe().in_flight)
            decode_.drain_pipeline();
        return false;
    }

    // A pipelined decode step in flight shares workspace 0 with prefill and
    // pins the batch composition — collect it before any prefill work or
    // when this step has no decode batch to continue it with.
    if (graph_.pipe().in_flight && (!sched_prefill_batch_.empty() || sched_decode_batch_.empty()))
        decode_.drain_pipeline();

    // Process prefill requests.
    if (s_ot)
        o3 = std::chrono::steady_clock::now();
    if (!sched_prefill_batch_.empty()) {
        step_prefill(prefill_stream());
    }

    // Process decode requests (batched).
    if (s_ot)
        o4 = std::chrono::steady_clock::now();
    if (s_ot) {
        auto us = [](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
        g_ot.resume += us(o0, o1);
        g_ot.cp += us(o1, o2);
        g_ot.sched += us(o2, o3);
        g_ot.prefill += us(o3, o4);
        if (++g_ot.n >= 256) {
            const double inv = 1.0 / g_ot.n;
            IMP_LOG_INFO("outside-timing (n=%d): resume %.0f us, constrained %.0f, schedule %.0f, "
                         "prefill-block %.0f",
                         g_ot.n, g_ot.resume * inv, g_ot.cp * inv, g_ot.sched * inv, g_ot.prefill * inv);
            g_ot = {};
        }
    }
    // A mixed step already decoded this batch inside the ragged prefill
    // forward (mixed step); a second decode forward would
    // feed every row its own token twice.
    if (!sched_decode_batch_.empty() && !mixed_served_this_step_) {
        poll_background(false);  // busy: a landed PLE device copy flips here, graphs re-capture lazily
        decode_.step_decode(decode_stream());
    }

    return scheduler_->has_pending() || scheduler_->active_count() > 0;
}

// One-shot summary of the kernels this model ACTUALLY resolved to (#1205).
// Emitted after the first step that has seen both a prefill and a decode.
// Read back from compute/dispatch_record.h (the branches that ran, not a
// prediction), so it cannot drift from the routing rules. The prefill chain
// has six tiers and the MoE chain five; every one declines by returning
// `false` with no log otherwise. The dense GEMM line repeats whenever a step
// recorded a new exit: the first line runs after one prefill step, before the
// decode GEMMs (or their graph capture) ran.
void Engine::log_resolved_dispatch_once_() {
    auto& r = dispatch_record::current();
    if (dispatch_dump_done_) {
        const std::string grown = dispatch_record::dense_log_line(r, /*first=*/false);
        if (!grown.empty())
            IMP_LOG_INFO("%s", grown.c_str());
        return;
    }
    if (!r.has_prefill() || !r.has_decode())
        return;
    dispatch_dump_done_ = true;

    const bool is_moe = model_ && model_->profile().is_moe;

    char prefill[96];
    if (r.attn_prefill_outer == AttnPrefillOuter::FMHA_CHAIN && r.attn_prefill_tier_set) {
        snprintf(prefill, sizeof(prefill), "%s → %s", attn_prefill_outer_name(r.attn_prefill_outer),
                 attn_prefill_path_name(r.attn_prefill_tier));
    } else {
        snprintf(prefill, sizeof(prefill), "%s", attn_prefill_outer_name(r.attn_prefill_outer));
    }

    char moe[96];
    if (!is_moe) {
        snprintf(moe, sizeof(moe), "%s", moe_prefill_outer_name(MoePrefillOuter::NONE));
    } else if (r.moe_prefill_outer == MoePrefillOuter::GROUPED_NVFP4 && r.moe_prefill_tier_set) {
        snprintf(moe, sizeof(moe), "%s → %s", moe_prefill_outer_name(r.moe_prefill_outer),
                 moe_prefill_path_name(r.moe_prefill_tier));
    } else {
        snprintf(moe, sizeof(moe), "%s", moe_prefill_outer_name(r.moe_prefill_outer));
    }

    // graphs=0 alone made the interesting case unreadable — "off" and "off
    // because this model can never capture" are different facts (F-14).
    char graphs[64];
    if (rt_.cuda_graphs)
        snprintf(graphs, sizeof(graphs), "1");
    else
        snprintf(graphs, sizeof(graphs), "0(%s)", graph_demotion_reason_name(graphs_.reason()));

    IMP_LOG_INFO("Resolved dispatch: attn_prefill=%s attn_decode=%s moe_prefill=%s graphs=%s", prefill,
                 attn_decode_path_name(r.attn_decode), moe, graphs);
    IMP_LOG_INFO("%s", dispatch_record::dense_log_line(r, /*first=*/true).c_str());
}

// =====================================================================
// step_schedule — call scheduler, reconfigure green contexts
// Returns true if there is work to do.
// =====================================================================

bool Engine::step_schedule() {
    sched_prefill_batch_.clear();
    sched_decode_batch_.clear();
    scheduler_->schedule(sched_prefill_batch_, sched_decode_batch_);

    return !(sched_prefill_batch_.empty() && sched_decode_batch_.empty());
}

}  // namespace imp
