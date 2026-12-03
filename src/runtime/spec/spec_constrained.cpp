// spec_constrained.cpp: speculative verify for constrained requests.
//
// Greedy: the masked argmax of a verify row equals its unmasked argmax exactly when the request's mask
// allows that token. step_spec_verify_ keeps a row only if constraint_allows says so in the FSM state
// after the tokens emitted before it; the first disallowed row ends the chunk at the token before it.
// Sampled (speculative.sampled_constrained, row 125): a lazy check of the unmasked draw is not exact
// (the row sampler truncates to top_k before any mask). Each row is masked on the device in the FSM
// state after the drafts before it and then drawn (spec_constrained_rows.h, runtime/spec_masked_rows.h).

#include "exec/executor_sampling_internal.h"
#include "exec/inference_state.h"
#include "memory/vram_allocator.h"
#include "model/model.h"
#include "runtime/config.h"
#include "core/config/speculative.h"
#include "runtime/constraint_manager.h"
#include "runtime/spec/spec_constrained_rows.h"
#include "runtime/spec/spec_decoder.h"
#include "runtime/request.h"

#include <cuda_runtime.h>

namespace imp {

namespace {
bool greedy(const Request& req) { return req.temperature <= 0.0f || req.top_k == 1; }

// The InferenceState slots apply_constraint_mask reads.
InferenceState mask_state(const ConstraintManager& cm, int remaining) {
    InferenceState st;
    st.json_constrainer = cm.json_constrainer();
    st.schema_constrainer = cm.schema_constrainer();
    st.regex_constrainer = cm.regex_constrainer();
    st.grammar_constrainer = cm.grammar_constrainer();
    st.constrain_remaining_tokens = remaining;
    return st;
}
}  // namespace

bool SpecDecoder::constrained_refused(const Request& req, const cfg::Speculative& scfg) {
    return req.wants_constraints() && !greedy(req) && !scfg.sampled_constrained;
}

bool SpecDecoder::masks_rows(const Request& req) {
    return !greedy(req) && req.constraints && req.constraints->is_active();
}

void DeviceRowFsm::mask(float* d_row, int j) {
    apply_constraint_mask(mask_state(cm, remaining0 - j), d_row, vocab, stream);
}

bool SpecDecoder::constraint_allows(const Request& req, int32_t tok, cudaStream_t stream) {
    if (!req.constraints || !req.constraints->is_active())
        return true;
    const int vocab = svc_.model->config().vocab_size;
    if (tok < 0 || tok >= vocab)
        return false;
    if (!probe_row_) {
        probe_row_ = VramOwned<char>(svc_.vram, static_cast<size_t>(vocab) * sizeof(float), "spec_probe_row");
        if (!probe_row_)
            return false;
    }
    auto* row = reinterpret_cast<float*>(probe_row_.get());
    const InferenceState st = mask_state(*req.constraints,
                                         req.max_tokens - static_cast<int>(req.output_tokens.size()));
    if (cudaMemsetAsync(row, 0, static_cast<size_t>(vocab) * sizeof(float), stream) != cudaSuccess)
        return false;
    apply_constraint_mask(st, row, vocab, stream);
    float v = -1.0f;
    if (cudaMemcpyAsync(&v, row + tok, sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess)
        return false;
    return v == 0.0f;  // masks write -FLT_MAX, never raise a logit
}

}  // namespace imp
