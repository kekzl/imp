#pragma once

// The context paged decode attention sizes its split-K plan on (compute_splitk_splits). The batch-1 step
// graph replays one plan for every context up to its pow2 bucket (growth-only, #948), so it bakes the
// bucket's plan, not the context of the request it captures at. A spec-verify row plans like that step.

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

// The plan a batch-1 capture at `ctx` bakes: the live context up to bucket 2048 (where the prewarm anchor
// leaves a fresh server), past it the bucket's: 4 splits baked at 56 tokens under bucket 32768 made
// Qwen4-35B-A3B-NVFP4 verifies at 6.5k tokens take 12.3 instead of 6.1 ms.
constexpr int decode_attn_capture_ctx(int bucket, int ctx) {
    return bucket <= 2048 ? ctx : decode_attn_plan_ctx(bucket);
}

// The plan a one-token row at `ctx` gets from the batch-1 step: the live context without a capture (eager),
// the baked context inside its bucket, past it the context the step re-captures at.
constexpr int decode_attn_row_plan_ctx(const DecodeAttnPlan& p, int ctx) {
    if (p.baked_ctx <= 0)
        return ctx;
    return ctx <= p.bucket ? p.baked_ctx : decode_attn_plan_ctx(ctx);
}

// A verify forwarded a kept row at `ctx`: past the bucket the plan moves as the plain step's re-capture there
// would, else the next chat below that context gets another plan than after plain decode.
constexpr DecodeAttnPlan decode_attn_plan_raised(const DecodeAttnPlan& p, int ctx) {
    if (p.baked_ctx <= 0 || ctx <= p.bucket)
        return p;
    return {.bucket = 2 * (decode_attn_plan_ctx(ctx) - 1), .baked_ctx = decode_attn_plan_ctx(ctx)};
}

// The context graph `graph_idx` must cover: batch 1 also what verifies raised the plan to. deterministic: a
// request plans on itself alone (#2182).
constexpr int decode_graph_step_ctx(const DecodeAttnPlan& p, int graph_idx, int max_ctx, bool deterministic) {
    return graph_idx == 0 && !deterministic && p.bucket > max_ctx ? p.bucket : max_ctx;
}

}  // namespace imp
