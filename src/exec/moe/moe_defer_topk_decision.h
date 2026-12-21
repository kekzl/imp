#pragma once

// Pure model of MoeRunner::defer_topk_to_resolve_ (B-182 H-4): when the decode top-k moves into the
// expert-cache resolve kernel. The routing is then written late, so every reader of it (histogram,
// trace, weight scales, debug dumps) and every path the resolve kernel does not serve must veto.

#include <cstdint>

namespace imp {

struct DeferTopkInputs {
    bool one_row = false;        // logits.shape[0] == 1
    bool decode_fast = false;    // run_moe_decode_fast sends the rows to the device-cache branch
    bool verify_rows = false;    // 2+ rows the resolve kernel routes, all served by one resolve
    bool sigmoid = false;        // sigmoid router (bias allowed), else softmax (no bias)
    bool score_bias = false;     // selection-only bias present
    bool group_limited = false;  // MoeGroupLimit active (Ling, DeepSeek moe_n_group)
    int64_t n_scores = 0;        // n_experts, x2 with a score bias
    int top_k = 0;
    int64_t max_scores = 0;          // kDevRouteMaxScores
    int max_top_k = 0;               // kDevExpertMaxTopK
    bool routing_pool = false;       // routing_buffers.pool allocated
    bool cache_layer_ready = false;  // dev_expert_cache.layer_ready(layer)
    bool fused_up = false;           // nvfp4_moe_up_ptr: fused gate|up layout
    bool expert_bias_glu = false;    // profile: per-expert GLU bias
    bool expert_out_scale = false;   // profile: per-expert output scale reads the weights
    bool host_decode_ready = false;  // nvfp4_host_decode_ready
    bool expert_hist = false;        // diagnostics.moe_expert_hist set
    bool expert_trace = false;       // diagnostics.moe_expert_trace set
    bool debug_forward = false;      // debug_forward_enabled()
};

[[nodiscard]] constexpr bool can_defer_topk(const DeferTopkInputs& in) {
    return ((in.one_row && in.decode_fast) || (!in.one_row && in.verify_rows)) &&
           (in.sigmoid || !in.score_bias) && !in.group_limited && in.n_scores <= in.max_scores &&
           in.top_k <= in.max_top_k && in.routing_pool && in.cache_layer_ready && !in.fused_up &&
           !in.expert_bias_glu && !in.expert_out_scale && in.host_decode_ready && !in.expert_hist &&
           !in.expert_trace && !in.debug_forward;
}

}  // namespace imp
