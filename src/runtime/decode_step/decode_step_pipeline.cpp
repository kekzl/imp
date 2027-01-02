// Decode graph glue (B-172 step 6, was engine_decode_pipeline.cpp): the pipelined batched decode's
// release half (RequestTeardown::release runs here) and the init-time inputs of the graph launches.
// State, entry, chaining, collect and the launches: decode_graph/decode_graph_runner.h.

#include "runtime/decode_step/decode_step.h"

#include "core/logging.h"
#include "runtime/request.h"
#include "runtime/spec/spec_verify_driver.h"
#include "runtime/teardown/request_teardown.h"

#include <vector>

namespace imp {

DecodeGraphRunner::LaunchInputs DecodeStep::launch_inputs_() const {
    DecodeGraphRunner::LaunchInputs in = pool_views_;
    in.swa_burst_cap = swa_burst_cap_;
    in.experts_on_host = experts_on_host_;
    return in;
}

void DecodeStep::step_decode_pipeline_(cudaStream_t stream) {
    auto& bd = graph_.pipe();
    bool cont = graph_.chain_continues(sched_decode_batch_, sched_prefill_batch_.empty());

    // #1003: yields the chain periodically so the plain path's round-robin
    // spec verify gets a turn (otherwise batch>1 speculation never fires).
    // Fields-only candidate check; draft-depth economics run in the RR
    // branch, and the chain re-engages next step via the plain-path entry.
    // Widened like the RR branch itself (decode_step.cpp): checks
    // whether ANY drafter can feed the verify step, not just
    // `speculative.ngram` (dense model + mtp_k=2 + ngram=false is valid).
    // The decode pipeline is always on, so this gate, not the RR
    // branch, decides whether batch>1 speculation happens at all.
    // speculative.mtp_batch_verify hands the step back the same way when the bound rows can verify together.
    // joint_: a chain is the plain side of its speed comparison and ends when that is measured.
    if (cont && (joint_.wanted(bd.rows, /*quiet=*/true) ||
                 spec_verify_.pipeline_yields(bd.rows, spec_rr_yield_interval_)))
        cont = false;

    const int next_parity = bd.parity ^ 1;
    const bool chained = cont && graph_.enqueue_next(next_parity, decode_graph_pool_[bd.graph_idx],
                                                     last_decode_max_ctx_per_graph_[bd.graph_idx], stream);

    // Collect + process the in-flight step (event wait ≈ 0 in steady state —
    // it finished while the host was in the scheduler/server since last step).
    graph_.collect_in_flight(/*successor_enqueued=*/chained);

    if (chained) {
        bd.parity = next_parity;
        // If every row just finished, the scheduler goes idle and nothing
        // would ever collect the chained step — drain it now (its tokens are
        // all for FINISHED rows and get discarded).
        if (!graph_.any_row_decoding())
            drain_pipeline();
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

void DecodeStep::pipeline_run_deferred_releases_() {
    auto& bd = graph_.pipe();
    // RequestTeardown::release reads the flag: the finish-time hashes and the transcript snapshot
    // cover the final token only when a chained step forwarded it.
    for (auto& d : bd.deferred_release) {
        bd.release_includes_final = d.final_forwarded;
        teardown_.release(d.req);
        d.req->release_pending = false;  // the server delivers the finish from here
    }
    bd.release_includes_final = false;
    bd.deferred_release.clear();
}

void DecodeStep::drain_pipeline() {
    if (graph_.pipe().in_flight) {
        graph_.collect_in_flight(/*successor_enqueued=*/false);
        graph_.stop_chain();
    }
    pipeline_run_deferred_releases_();
    graph_.clear_chain();
}

void DecodeStep::abandon_pipeline() {
    // Exception/teardown path: never wait on the device here.
    graph_.stop_chain();
    pipeline_run_deferred_releases_();
    graph_.clear_chain();
}

}  // namespace imp
