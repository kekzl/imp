#pragma once

// Pure model of GraphExecutor::hc_write_defers_ (B-182 H-2): the gated-residual hc_write of block i
// moves into block i+1's hc_read. Every hook that reads or rewrites the block output in between
// (scales, PLE, control vectors, SAE, deepstack, debug dumps) and the last block must veto.

namespace imp {

struct HcWriteDeferInputs {
    bool last_block = false;         // i + 1 >= max_layer: no hc_read follows
    bool looped = false;             // looped forward re-enters the stack
    bool debug_forward = false;      // debug_forward_enabled() dumps the block output
    bool layer_out_scale = false;    // block i scales its output
    bool pli_gate = false;           // block i: per-layer input gate
    bool next_ple_key = false;       // block i+1: PLE key projection reads the hidden state
    bool cvec = false;               // control vector on block i
    bool sae = false;                // SAE hook on block i
    bool prefill_deepstack = false;  // prefill and i < n_deepstack: vision rows added after block i
};

[[nodiscard]] constexpr bool can_defer_hc_write(const HcWriteDeferInputs& in) {
    return !in.last_block && !in.looped && !in.debug_forward && !in.layer_out_scale && !in.pli_gate &&
           !in.next_ple_key && !in.cvec && !in.sae && !in.prefill_deepstack;
}

}  // namespace imp
