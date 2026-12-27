// spec_sampled.cpp: speculative verify for sampled requests (speculative.sampled).
//
// Every draft source (suffix/n-gram, MTP, token recycling) proposes one token per row. Drawing each
// chunk row from the request's own distribution and accepting while the draw equals the draft is
// exact rejection sampling for such a draft: d is accepted with p(d), and a rejection emits a draw
// from p without d (Leviathan et al. 2023, q = one-hot). Row seeds follow the eager sampler's
// per-output-index seed (compute_step_seed), so a seeded request draws what it would without speculation.

#include "core/log_once.h"
#include "runtime/spec/spec_decoder.h"
#include "runtime/config.h"
#include "core/config/speculative.h"
#include "model/mtp_head.h"
#include "runtime/engine_internal.h"

namespace imp {

using engine_internal::greedy_request;

const char* spec_sampling_refusal(const EngineServices& svc, const Request& req) {
    if (greedy_request(req))
        return nullptr;
    if (!svc.rc.speculative->sampled)
        return "sampling_not_greedy";
    // MoE verify chunks shift the drawn distribution (expert GEMMs, docs/LIMITATIONS.md); rows equal to the
    // step do not. GDN hybrids verify: Qwen3.8-27B MTP vs eager coin length t=-0.38. Qwen3-30B-A3B P(H)
    // t=+3.96 / +2.91 (2 seed sets).
    const bool host_rows = svc.executor && svc.executor->moe_runner().moe_host_rows_capture_max() > 0;
    const MtpHead* head = svc.model->mtp_.get();
    const bool equal_rows = head != nullptr && mtp_rows_equal_step(*head) && !svc.rc.speculative->ngram;
    if (!sampled_moe_verify_ok({.is_moe = svc.model->profile().is_moe,
                                .block_drafter = !svc.rc.speculative->dspark_model.empty(),
                                .experts_host_rows = host_rows,
                                .mtp_rows_equal_step = equal_rows}))
        return "sampling_verify_numerics";
    // The row sampler holds at most SAMPLE_MAX_TOP_K candidates per row; the eager path sorts past it.
    if (sample_effective_top_k(req.top_k, svc.model->config().vocab_size) > SAMPLE_MAX_TOP_K)
        return "sampling_top_k_large";
    return nullptr;
}

const char* SpecDecoder::sampling_refusal(const Request& req) const {
    return spec_sampling_refusal(svc_, req);
}

bool SpecDecoder::mc_refused(const Request& req) {
    const bool penalties = req.repetition_penalty != 1.0f || req.frequency_penalty != 0.0f ||
                           req.presence_penalty != 0.0f;
    return penalties || !greedy_request(req);
}

bool SpecDecoder::arm_verify_sampling(const Request& req, const DraftTree& tree) {
    if (greedy_request(req)) {
        svc_.executor->sampler().set_verify_sampling(nullptr);
        return false;
    }
    const VerifySampling s = engine_internal::verify_sampling_for(req, svc_.model->config().vocab_size);
    if (tree.empty()) {
        svc_.executor->sampler().set_verify_sampling(&s);
    } else {
        const std::vector<VerifySampling> rows = engine_internal::tree_row_draws(s, tree);
        svc_.executor->sampler().set_verify_sampling_rows(rows.data(), static_cast<int>(rows.size()));
    }
    return true;
}

namespace engine_internal {

std::vector<VerifySampling> tree_row_draws(const VerifySampling& s, const DraftTree& tree) {
    std::vector<VerifySampling> rows(static_cast<size_t>(tree.size()) + 1, s);
    for (int i = 0; i < tree.size(); ++i)
        rows[i + 1].seed0 = static_cast<int>(
            (static_cast<unsigned>(s.seed0) + static_cast<unsigned>(tree.depth[i])) & 0x7fffffffu);
    return rows;
}

std::vector<VerifySampling> verify_row_draws(const std::vector<std::shared_ptr<Request>>& reqs, int T,
                                             int vocab_size) {
    std::vector<VerifySampling> rows;
    for (size_t g = 0; g < reqs.size(); ++g) {
        const VerifySampling s = verify_sampling_for(*reqs[g], vocab_size);
        if (s.top_k == 0)
            continue;
        if (rows.empty())
            rows.assign(reqs.size() * static_cast<size_t>(T), VerifySampling{.top_k = 0});
        for (int j = 0; j < T; ++j) {
            VerifySampling& r = rows[(g * static_cast<size_t>(T)) + j];
            r = s;
            r.seed0 = static_cast<int>((static_cast<unsigned>(s.seed0) + static_cast<unsigned>(j)) &
                                       0x7fffffffu);
        }
    }
    static LogOnce logged;
    if (!rows.empty() && logged.first()) {
        IMP_LOG_INFO("spec-batch: first sampled batched verify n=%zu rows=%zu", reqs.size(), rows.size());
    }
    return rows;
}

}  // namespace engine_internal

}  // namespace imp
