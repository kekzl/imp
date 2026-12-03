// Logit lens readout (roadmap row 115): the stash and its output slots live in steering/ (ExecSteering);
// the LM-head pass over the stashed rows runs here, through the eval LM-head driver it shares with
// perplexity and prompt logprobs (for_each_lm_head_batch_ reads lm_head_rows_).

#include "exec/executor.h"
#include "exec/logit_lens.h"
#include "compute/prompt_logprobs_rows.h"

#include <cuda_runtime.h>

namespace imp {

Tensor GraphExecutor::lm_head_rows_(int n) const { return lm_rows_ ? *lm_rows_ : view_tokens(hidden_, n); }

bool GraphExecutor::logit_lens_readout(const std::vector<int32_t>& targets, int top_n, LogitLensResult& out,
                                       cudaStream_t stream) {
    LensReadout rd;
    if (!initialized_ || !steering_.lens_readout_begin(targets, top_n, rd, stream))
        return false;
    const auto& cfg = model_->config();
    // allow_w4a4_head=false: the FP16-activation head of batch-1 decode, so the last layer's row
    // reproduces the logprob the sampler saw.
    lm_rows_ = &rd.rows;
    for_each_lm_head_batch_(
        rd.n, stream, /*allow_w4a4_head=*/false, [&](const Tensor& lg, int row0, int csz) {
            prompt_logprobs_rows(static_cast<const float*>(lg.data), csz, cfg.vocab_size, cfg.vocab_size,
                                 rd.d_tgt + row0, rd.top_n, rd.d_lp + row0, rd.d_rank + row0,
                                 rd.top_n > 0 ? rd.d_top_ids + (static_cast<int64_t>(row0) * rd.top_n)
                                              : nullptr,
                                 rd.top_n > 0 ? rd.d_top_lp + (static_cast<int64_t>(row0) * rd.top_n)
                                              : nullptr,
                                 stream, rd.d_ent + row0);
        });
    lm_rows_ = nullptr;
    return steering_.lens_readout_end(rd, out, stream);
}

}  // namespace imp
