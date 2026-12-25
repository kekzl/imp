#pragma once

#include "exec/inference_state.h"
#include "runtime/constraint_manager.h"

namespace imp {

// The constrainer slots apply_constraint_mask reads, nullptr manager = none. Bind before EVERY sampled token:
// with a strict tool beside a response schema the masking constrainer changes mid-reply (B-225).
inline void bind_constrainers(InferenceState& st, const ConstraintManager* cm) {
    st.schema_constrainer = cm ? cm->schema_constrainer() : nullptr;
    st.json_constrainer = cm ? cm->json_constrainer() : nullptr;
    st.regex_constrainer = cm ? cm->regex_constrainer() : nullptr;
    st.grammar_constrainer = cm ? cm->grammar_constrainer() : nullptr;
}

}  // namespace imp
