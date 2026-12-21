#pragma once

// The context paged decode attention sizes its split-K plan on (compute_splitk_splits). The batch-1 step
// graph bakes the live context of its capture and replays it for every context up to its pow2 bucket
// (growth-only, #948; the prewarm anchor captures near 1000). A spec-verify row plans like that step.

namespace imp {

struct DecodeAttnPlan {
    int bucket = 0;     // pow2 context bucket of the batch-1 step graph's capture, 0 = none yet
    int baked_ctx = 0;  // max_context_len that capture baked
};

// 2^k + 1 for a context in (2^k, 2^(k+1)]: where a decoding run crosses into the bucket and re-captures.
constexpr int decode_attn_plan_ctx(int ctx) {
    if (ctx <= 2)
        return ctx;
    int b = 1;
    while (b * 2 < ctx)
        b <<= 1;
    return b + 1;
}

// The plan a one-token row at `ctx` gets from the batch-1 step: the live context without a capture (eager),
// the baked context inside its bucket, past it the context the step re-captures at.
constexpr int decode_attn_row_plan_ctx(const DecodeAttnPlan& p, int ctx) {
    if (p.baked_ctx <= 0)
        return ctx;
    return ctx <= p.bucket ? p.baked_ctx : decode_attn_plan_ctx(ctx);
}

}  // namespace imp
