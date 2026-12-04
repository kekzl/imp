// Logit lens (roadmap row 115): which rows of a step stash their residual, and the per-layer readout
// after the step sampled. Raw model distribution per layer: penalties, bias and constraints are not
// applied (the sampled token's logprob in output_logprobs is the processed one).

#include "runtime/steering/request_steering.h"
#include "memory/vram_allocator.h"
#include "runtime/config.h"
#include "core/config/diagnostics.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "exec/logit_lens.h"
#include "model/model.h"
#include "model/tokenizer.h"
#include "runtime/request.h"
#include "runtime/decode_logits_diag.h"
#include "exec/sae.h"
#include "lora/control_vector.h"
#include "lora/lora_adapter.h"

#include <algorithm>

namespace imp {

RequestSteering::RequestSteering(EngineServices svc, const std::unique_ptr<LoopedEngine>& looped)
    : svc_(svc), looped_(looped) {}

// Here: the complete ControlVectorDevice, SaeDevice, DecodeLogitsDiag and LoraAdapter the unique_ptrs free.
RequestSteering::~RequestSteering() = default;

void RequestSteering::collect(const std::vector<std::shared_ptr<Request>>& rows,
                              const std::vector<int32_t>& tokens, cudaStream_t stream) {
    lens_collect_(rows, tokens, stream);  // after the logits reads; disarms the lens
    sae_collect_(rows, stream);           // SAE features (row 116); disarms the SAE
}

bool RequestSteering::arm_decode(const std::vector<std::shared_ptr<Request>>& rows) {
    std::vector<int> idx;  // decode: hidden_ row i is rows[i]
    for (int i = 0; i < static_cast<int>(rows.size()); ++i)
        if (rows[i]->logit_lens > 0)
            idx.push_back(i);
    const bool lens = !idx.empty();
    if (lens)
        svc_.executor->steering().set_lens_rows(std::move(idx));
    const bool sae = sae_arm_decode_(rows);  // SAE features and clamps (row 116) ride the same eager step
    const bool dola = dola_arm_decode_(rows);  // DoLa stash (core/dola.h), contrast before sampling
    return lens || sae || dola || svc_.rc.diagnostics->profile;
}

void RequestSteering::arm_prefill_lens(const Request& req, int n_tokens) {
    if (req.logit_lens > 0 && n_tokens > 0)
        svc_.executor->steering().set_lens_rows(
            {n_tokens - 1});  // the chunk's last row predicts the first output token
}

void RequestSteering::lens_collect_(const std::vector<std::shared_ptr<Request>>& rows,
                                    const std::vector<int32_t>& tokens, cudaStream_t stream) {
    std::vector<Request*> reqs;
    std::vector<int32_t> targets;
    int top_n = 0;
    for (size_t i = 0; i < rows.size() && i < tokens.size(); ++i) {
        if (rows[i]->logit_lens <= 0)
            continue;
        reqs.push_back(rows[i].get());
        targets.push_back(tokens[i]);
        top_n = std::max(top_n, rows[i]->logit_lens);
    }
    if (reqs.empty()) {
        svc_.executor->steering().set_lens_rows({});
        return;
    }
    LogitLensResult out;
    const bool ok = svc_.executor->steering().logit_lens_readout(targets, top_n, out, stream);
    svc_.executor->steering().set_lens_rows({});
    Tokenizer* tok = svc_.model->tokenizer();
    for (int r = 0; r < static_cast<int>(reqs.size()); ++r) {
        // One entry per output token even on a failed readout: output_lens stays parallel to output_tokens.
        auto& step = reqs[r]->output_lens.emplace_back();
        if (!ok)
            continue;
        const int keep = std::min(reqs[r]->logit_lens, out.top_n);
        step.resize(out.layers);
        for (int l = 0; l < out.layers; ++l) {
            const size_t k = (static_cast<size_t>(l) * out.rows) + r;
            LogitLensLayer& ly = step[l];
            ly.logprob = out.lp[k];
            ly.rank = out.rank[k];
            ly.entropy = out.entropy[k];
            ly.top.reserve(keep);
            for (int j = 0; j < keep; ++j) {
                const int32_t id = out.top_ids[(k * out.top_n) + j];
                ly.top.push_back({id, out.top_lp[(k * out.top_n) + j], tok->decode_token(id)});
            }
        }
    }
    if (!ok)
        IMP_LOG_WARN("logit lens: readout failed for %zu row(s), entries left empty", reqs.size());
}

void RequestSteering::decode_logits_diag(const Request& req, const float* logits, int vocab, int32_t forced) {
    const auto& d = *svc_.rc.diagnostics;
    if (d.decode_logits_dump.empty() && d.decode_logits_ref.empty())
        return;
    if (!decode_logits_diag_state_)
        decode_logits_diag_state_ = std::make_unique<DecodeLogitsDiag>(d.decode_logits_dump,
                                                                       d.decode_logits_ref);
    // Called before take_forced: forced_pos is the scored token, the last one ends the forced run.
    decode_logits_diag_state_->row(logits, vocab, forced, req.forced_pos + 1 == req.forced_decode.size());
}

}  // namespace imp
