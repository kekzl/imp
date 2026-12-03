// Decode graph glue (B-172 step 6): the pipelined batched decode's release half (finish_request_release_
// runs here) and the init-time inputs of the graph launches. State, entry, chaining, collect and the
// launches: decode_graph/decode_graph_runner.h.

#include "runtime/engine.h"
#include "exec/executor.h"
#include "runtime/request.h"
#include "core/logging.h"

#include <vector>

namespace imp {

DecodeGraphRunner::LaunchInputs Engine::launch_inputs_() const {
    return {.swa_burst_cap = swa_burst_cap_tokens_,
            .pool_bt_cap = pool_bt_cap_,
            .agl_bt = d_agl_block_tables_,
            .agl_bt_swa = d_agl_block_tables_swa_,
            .cp_bt = d_cp_block_tables_,
            .cp_token = d_cp_token_,
            .cp_pos = d_cp_pos_,
            .cp_ctx = d_cp_ctx_,
            .experts_on_host = experts_on_host_};
}

void Engine::step_decode_pipeline_(cudaStream_t stream) {
    auto& bd = graph_.pipe();
    bool cont = graph_.chain_continues(sched_decode_batch_, sched_prefill_batch_.empty());

    // #1003: yields the chain periodically so the plain path's round-robin
    // spec verify gets a turn (otherwise batch>1 speculation never fires).
    // Fields-only candidate check; draft-depth economics run in the RR
    // branch, and the chain re-engages next step via the plain-path entry.
    // Widened like the RR branch itself (engine_scheduler.cpp): checks
    // whether ANY drafter can feed the verify step, not just
    // `speculative.ngram` (dense model + mtp_k=2 + ngram=false is valid).
    // The decode pipeline is always on, so this gate, not the RR
    // branch, decides whether batch>1 speculation happens at all.
    // speculative.mtp_batch_verify hands the step back the same way when the bound rows can verify together.
    if (cont && spec_verify_.pipeline_yields(bd.rows, spec_rr_yield_interval_))
        cont = false;

    const int next_parity = bd.parity ^ 1;
    const bool chained = cont && graph_.enqueue_next(next_parity, decode_graph_pool_[bd.graph_idx],
                                                     last_decode_max_ctx_per_graph_[bd.graph_idx], stream);

    // Collect + process the in-flight step (event wait ≈ 0 in steady state —
    // it finished while the host was in the scheduler/server since last step).
    graph_.collect_in_flight();

    if (chained) {
        bd.parity = next_parity;
        // If every row just finished, the scheduler goes idle and nothing
        // would ever collect the chained step — drain it now (its tokens are
        // all for FINISHED rows and get discarded).
        if (!graph_.any_row_decoding())
            drain_decode_pipeline();
    } else {
        // Pipeline ends. If a chained enqueue was attempted and partially
        // enqueued (advance kernel / replay), that work may still reference
        // the deferred rows' KV — order the release behind it.
        if (cont)
            IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
        graph_.stop_chain();
        pipeline_run_deferred_releases_();
        graph_.clear_chain();
    }
}

void Engine::pipeline_run_deferred_releases_() {
    auto& bd = graph_.pipe();
    // The chained step forwarded each row's final token: KV row and recurrent
    // state cover it, so the finish-time hashes and the transcript snapshot
    // must too (finish_request_release_ reads this flag).
    bd.draining_release = true;
    for (auto& req : bd.deferred_release) {
        finish_request_release_(req);
        req->release_pending = false;  // the server delivers the finish from here
    }
    bd.draining_release = false;
    bd.deferred_release.clear();
}

void Engine::drain_decode_pipeline() {
    if (graph_.pipe().in_flight) {
        graph_.collect_in_flight();
        graph_.stop_chain();
    }
    pipeline_run_deferred_releases_();
    graph_.clear_chain();
}

void Engine::abandon_decode_pipeline() {
    // Exception/teardown path: never wait on the device here.
    graph_.stop_chain();
    pipeline_run_deferred_releases_();
    graph_.clear_chain();
}

}  // namespace imp
