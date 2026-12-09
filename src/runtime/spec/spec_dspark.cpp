// DSpark block drafter (speculative.dspark_model): load, context feed from the executor feature tap,
// draft per verify step. Drafter: runtime/dspark_drafter.h; reference: tools/analysis/dspark_reference.py.
// The batch clamp to one sequence after the load is init_dspark (init/init_plan.cpp).

#include "runtime/spec/spec_decoder.h"

#include "runtime/config.h"
#include "core/config/diagnostics.h"
#include "core/config/speculative.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "model/model.h"
#include "runtime/dspark_drafter.h"
#include "runtime/request.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <vector>

namespace imp {

bool SpecDecoder::load_dspark(bool offloaded) {
    const std::string& dir = svc_.rc.speculative->dspark_model;
    if (dir.empty())
        return true;
    const auto& mc = svc_.model->config();
    if (mc.is_mla() || offloaded) {
        IMP_LOG_ERROR(
            "speculative.dspark_model: needs a fully resident target (MLA and --gpu-layers are not "
            "supported)");
        return false;
    }
    auto dr = std::make_unique<DSparkDrafter>();
    const int max_ctx = svc_.rt.max_seq_len > 0 ? svc_.rt.max_seq_len : mc.max_seq_len;
    const DSparkOptions opt{.graph = svc_.rt.cuda_graphs, .target_path = svc_.model->source_path()};
    if (std::string err = dr->load(svc_.vram, dir, mc.d_model, mc.n_layers, max_ctx, svc_.decode_stream, opt);
        !err.empty()) {
        IMP_LOG_ERROR("speculative.dspark_model %s: %s", dir.c_str(), err.c_str());
        return false;
    }
    const int rows = svc_.executor->max_tokens();
    const size_t feat_bytes = static_cast<size_t>(rows) * dr->feature_dim() * sizeof(half);
    dspark_feat_ = VramOwned<char>(svc_.vram, feat_bytes, "dspark_features");
    if (!dspark_feat_) {
        IMP_LOG_ERROR("speculative.dspark_model: feature buffer (%zu MiB) allocation failed",
                      feat_bytes >> 20);
        return false;
    }
    // Tap after layer id (HF hidden_states[id + 1]): taps at id - 1 / id + 1 measured lower tok/verify for
    // both checkpoints (PERF_LOG 2026-11-01).
    feature_tap_configure(svc_.executor->steering().feature_tap, dr->target_layer_ids(), mc.n_layers,
                          mc.d_model, dspark_feat_.get(), rows);
    svc_.executor->steering().feature_tap.block_input = svc_.model->profile().gated_residual;
    IMP_LOG_INFO(
        "dspark: %s, block %d, %d drafts per propose, %zu target layers, %zu MiB drafter + %zu MiB "
        "feature rows (%d)",
        dir.c_str(), dr->block_size(), dr->draft_len(), dr->target_layer_ids().size(),
        dr->device_bytes() >> 20, feat_bytes >> 20, rows);
    dspark_ = std::move(dr);
    return true;
}

void SpecDecoder::dspark_prefill_feed(const Request& req, int offset, int n) {
    if (!dspark_)
        return;
    if (req.id != dspark_req_) {
        dspark_->reset();
        dspark_req_ = req.id;
    }
    dspark_->append_ctx(reinterpret_cast<const half*>(dspark_feat_.get()), dspark_->feature_dim(), n, offset,
                        svc_.decode_stream);
}

namespace {

// Host wall per draft step, logged every kWindow drafts: propose (syncs) and the post-verify append.
struct DSparkTiming {
    static constexpr int kWindow = 64;
    double propose_ms = 0.0, append_ms = 0.0;
    int n = 0;
};
DSparkTiming g_dspark_timing;

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

}  // namespace

std::vector<int32_t> SpecDecoder::dspark_draft(const Request& req) {
    if (!dspark_ || req.id != dspark_req_ || req.output_tokens.empty())
        return {};
    if (svc_.rc.diagnostics->spec_trace)
        IMP_LOG_INFO("[dspark] draft anchor=%d pos=%d ctx_rows=%d next_pos=%d", req.output_tokens.back(),
                     req.context_len() - 1, dspark_->ctx_rows(), dspark_->next_pos());
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> draft = dspark_->propose(req.output_tokens.back(), req.context_len() - 1,
                                                  svc_.decode_stream);
    if (svc_.rc.diagnostics->spec_trace) {
        std::string ids;
        for (int32_t id : draft)
            ids += " " + std::to_string(id);
        IMP_LOG_INFO("[dspark] drafts:%s", ids.c_str());
    }
    DSparkTiming& t = g_dspark_timing;
    t.propose_ms += ms_since(t0);
    if (++t.n == DSparkTiming::kWindow) {
        IMP_LOG_INFO("[dspark] %d drafts: propose %.2f ms, append %.2f ms per draft (host wall)", t.n,
                     t.propose_ms / t.n, t.append_ms / t.n);
        t = DSparkTiming{};
    }
    return draft;
}

void SpecDecoder::dspark_post_verify(int rows, int pos0) {
    if (!dspark_)
        return;
    const auto t0 = std::chrono::steady_clock::now();
    dspark_->append_ctx(reinterpret_cast<const half*>(dspark_feat_.get()), dspark_->feature_dim(), rows, pos0,
                        svc_.decode_stream);
    g_dspark_timing.append_ms += ms_since(t0);
}

}  // namespace imp
