#include "runtime/graph_eligibility.h"

#include "core/logging.h"

namespace imp {

// Eight sites across four TUs can turn graphs off; they route the decision through here so the
// reason survives and prints in the resolved-dispatch summary.
void GraphGate::demote(GraphDemotionReason reason) {
    if (!demote_graphs_step(on_, reason_, reason))
        return;
    IMP_LOG_INFO("CUDA graphs disabled: %s%s", graph_demotion_reason_name(reason),
                 graph_demotion_is_mid_run(reason) ? " (mid-run, lifted when the pressure clears)" : "");
}

// The mid-run demotion was a latch on a transient signal (AUDIT_ARCH_2026 C-3). The captured decode
// graphs were left in place and the pool grows inside its reserved range, so their pointers hold; the
// caller has cleared StreamingLLM first, so no block table carries a sentinel a replay could read.
void GraphGate::promote() {
    if (on_ || !graph_demotion_is_mid_run(reason_))
        return;
    on_ = true;
    repromotions_.fetch_add(1, std::memory_order_relaxed);
    IMP_LOG_INFO("CUDA graphs re-enabled: %s cleared", graph_demotion_reason_name(reason_));
    reason_ = GraphDemotionReason::None;
}

const char* graph_demotion_reason_name(GraphDemotionReason r) {
    switch (r) {
        case GraphDemotionReason::None:
            return "none";
        case GraphDemotionReason::ConfigNever:
            return "runtime.cuda_graphs=never";
        case GraphDemotionReason::CalibrationActive:
            return "calibration_active";
        case GraphDemotionReason::StreamingKvConfigured:
            return "streaming_kv_configured";
        case GraphDemotionReason::ExpertsOnHost:
            return "experts_on_host";
        case GraphDemotionReason::MoeDecodeCacheIncomplete:
            return "moe_decode_cache_incomplete";
        case GraphDemotionReason::LayerOffload:
            return "layer_offload";
        case GraphDemotionReason::InklingOwnForward:
            return "inkling_own_forward";
        case GraphDemotionReason::PinnedSampleBufUnavailable:
            return "pinned_sample_buf_unavailable";
        case GraphDemotionReason::StreamingKvKvPressure:
            return "streaming_kv_kv_pressure";
    }
    return "?";
}

bool graph_demotion_is_mid_run(GraphDemotionReason r) {
    return r == GraphDemotionReason::StreamingKvKvPressure;
}

}  // namespace imp
