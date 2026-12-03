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
#include "core/logging.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>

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
    return req.wants_constraints() && !greedy(req) && (!scfg.sampled_constrained || req.spec_mask_doomed);
}

bool SpecDecoder::judge_masked_verify(Request& req, const cfg::Speculative& scfg, const MaskedVerifyStep& s) {
    masked_verify_count(req.spec_mask_tally, s);
    if (req.spec_mask_doomed || !masked_verify_uneconomic(req.spec_mask_tally, scfg.mtp_econ_min_emit))
        return false;
    req.spec_mask_doomed = true;
    const MaskedVerifyTally& t = req.spec_mask_tally;
    IMP_LOG_INFO(
        "[mask-econ] req %d eager from here: verifies=%d emitted=%lld masked_rows=%lld wall_ms=%.1f "
        "clean_mask_ms=%.1f clean_rows=%lld",
        req.id, t.verifies, t.emitted, t.masked, t.wall_ms, t.clean_ms, t.clean_rows);
    return true;
}

bool SpecDecoder::masks_rows(const Request& req) {
    return !greedy(req) && req.constraints && req.constraints->is_active();
}

void DeviceRowFsm::mask(float* d_row, int j) {
    const auto t0 = std::chrono::steady_clock::now();
    apply_constraint_mask(mask_state(cm, remaining0 - j), d_row, vocab, stream);
    const double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    mask_ms += ms;
    mask_max_ms = std::max(mask_max_ms, ms);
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
