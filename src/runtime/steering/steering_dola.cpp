// DoLa (core/dola.h), engine side: which rows of an eager step stash their residual at their candidate
// layers, and the contrast of their logits before sampling (exec/steering/exec_steering_dola.cpp).

#include "runtime/steering/request_steering.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "model/model.h"
#include "runtime/request.h"

#include <string>

namespace imp {

void RequestSteering::dola_admit(Request& req, bool stash_ok) const {
    // HF semantics: an unset tie_word_embeddings is tied (PretrainedConfig default).
    req.dola.layers = stash_ok ? dola_resolve_layers(req.dola, svc_.model->n_layers(),
                                                     svc_.model->config().tie_word_embeddings != 0)
                               : std::vector<int>{};
}

void RequestSteering::dola_log_finish(const Request& req) {
    if (!req.dola.active())
        return;
    std::string s;
    for (const auto& [layer, steps] : req.dola.picked)
        s += " " + std::to_string(layer) + ":" + std::to_string(steps);
    IMP_LOG_INFO("dola: req %d premature layer:steps%s", req.id, s.c_str());
}

bool RequestSteering::dola_arm_decode_(const std::vector<std::shared_ptr<Request>>& rows) {
    std::vector<ExecSteering::DolaRow> armed;
    dola_reqs_.clear();
    for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
        if (!rows[i]->dola.active())
            continue;
        armed.push_back({.row = i,
                         .logit_row = i,
                         .layers = rows[i]->dola.layers,
                         .layer_norm = rows[i]->dola.layer_norm});  // decode: hidden_ row i is rows[i]
        dola_reqs_.push_back(rows[i].get());
    }
    if (!svc_.executor->steering().set_dola_rows(std::move(armed)))
        dola_reqs_.clear();
    return !dola_reqs_.empty();
}

void RequestSteering::arm_prefill_dola(Request& req, int n_tokens) {
    dola_reqs_.clear();
    if (!req.dola.active() || n_tokens <= 0)
        return;
    // The chunk's last row predicts the first output token; prefill logits hold that row only.
    if (svc_.executor->steering().set_dola_rows({{.row = n_tokens - 1,
                                                  .logit_row = 0,
                                                  .layers = req.dola.layers,
                                                  .layer_norm = req.dola.layer_norm}}))
        dola_reqs_.push_back(&req);
}

void RequestSteering::dola_apply_rows(const Tensor& logits, cudaStream_t stream) {
    if (dola_reqs_.empty())
        return;
    std::vector<int> selected;
    svc_.executor->steering().dola_apply(logits, selected, stream);
    (void)svc_.executor->steering().set_dola_rows({});
    for (size_t r = 0; r < dola_reqs_.size() && r < selected.size(); ++r) {
        if (selected[r] < 0)
            IMP_LOG_WARN("dola: req %d step ran uncontrasted, the readout failed", dola_reqs_[r]->id);
        else
            ++dola_reqs_[r]->dola.picked[selected[r]];
    }
    dola_reqs_.clear();
}

}  // namespace imp
