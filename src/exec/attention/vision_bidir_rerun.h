#pragma once

// HF Gemma-4 use_bidirectional_attention "vision" on the GPU (B-175, model/vision_spans.h): after a
// sliding-window layer's causal prefill attention, the query rows of each picture in the chunk run
// again without the causal bound, over the K/V the chunk attended (keys up to the picture's end, the
// window still applies), and overwrite their output rows. Global layers (sliding_window 0) keep the
// causal result, as HF does.

#include "exec/attention_prefill_args.h"

namespace imp {

struct InferenceState;

// `fa2`: the chunk's causal call (q / o: the chunk's rows, k / v from K row 0, q_offset = K row of
// chunk row 0). `pos`: prompt position of chunk row 0. No-op without image spans in the state or on a
// global layer. Throws when a picture runs past the chunk end (SerialPrefill::plan keeps it inside).
void rerun_vision_bidir_rows(const Fa2PrefillArgs& fa2, const InferenceState& state, int pos);

}  // namespace imp
