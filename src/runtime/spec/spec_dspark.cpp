// DSpark block drafter (speculative.dspark_model): load, context feed from the executor feature tap,
// draft per verify step. Drafter: runtime/dspark_drafter.h; reference: tools/analysis/dspark_reference.py.
// One bound request (dspark_req_) at a time; the batch is not clamped (init_dspark, init/init_plan.cpp).

#include "runtime/spec/spec_decoder.h"

#include "runtime/config.h"
#include "core/config/diagnostics.h"
#include "core/config/speculative.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "model/model.h"
#include "runtime/draft_tree.h"
#include "runtime/dspark_drafter.h"
#include "quant/nvfp4_quant.h"
#include "runtime/request.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <chrono>
#include <vector>

namespace imp {

namespace {
// Plain-step feature rows kept before one append (cfg::kSpecBurst steps between two arms).
constexpr size_t kDsparkStashRows = 128;
}  // namespace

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
    NvFP4QuantResult head;  // Muse Glimmer folds output_multiplier into the resident head's scale
    const bool shared = svc_.executor->quant_pipeline().lm_head_nvfp4_view(head);
    head.tensor_scale /= mc.output_multiplier;
    const DSparkOptions opt{.graph = svc_.rt.cuda_graphs,
                            .target_path = svc_.model->source_path(),
                            .target_head = shared ? &head : nullptr,
                            // Dense: the draft tree (the KV cache does not exist yet). MoE: the chain cut.
                            .lattice = svc_.model->profile().is_moe ? svc_.rc.speculative->dspark_min_p > 0.0f
                                                                    : svc_.rc.speculative->dspark_tree > 0};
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
    dspark_stash_ = VramOwned<char>(svc_.vram, kDsparkStashRows * dr->feature_dim() * sizeof(half),
                                    "dspark_stash");
    if (!dspark_stash_) {
        IMP_LOG_ERROR("speculative.dspark_model: plain-step row buffer allocation failed");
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

void SpecDecoder::dspark_prefill_feed(const Request& req, int offset, int n, int row0) {
    if (!dspark_)
        return;
    if (req.id != dspark_req_) {
        dspark_->reset();
        dspark_req_ = req.id;
        dspark_stash_n_ = 0;
    }
    const size_t ld = static_cast<size_t>(dspark_->feature_dim()) * sizeof(half);
    dspark_->append_ctx(reinterpret_cast<const half*>(dspark_feat_.get() + (static_cast<size_t>(row0) * ld)),
                        dspark_->feature_dim(), n, offset, svc_.decode_stream);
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
    dspark_stash_flush_(req.context_len() - 1);  // the anchor row comes with the verify
    if (svc_.rc.diagnostics->spec_trace)
        IMP_LOG_INFO("[dspark] draft anchor=%d pos=%d ctx_rows=%d next_pos=%d", req.output_tokens.back(),
                     req.context_len() - 1, dspark_->ctx_rows(), dspark_->next_pos());
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int32_t> draft = dspark_->propose(req.output_tokens.back(), req.context_len() - 1,
                                                  svc_.decode_stream);
    // MoE rows cost about their share of the chunk (experts per row): unlikely tail drafts are not verified.
    // The bucket's pad rows are paid for either way, so they carry drafts.
    if (svc_.model->profile().is_moe && !draft.empty()) {
        const int keep = draft_chain_keep(dspark_->lattice(), draft, svc_.rc.speculative->dspark_min_p);
        draft.resize(std::min(draft.size(), static_cast<size_t>(verifier_.capture_bucket(keep + 1) - 1)));
    }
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

DraftTree SpecDecoder::dspark_tree() const {
    return dspark_ ? build_draft_tree(dspark_->lattice(), svc_.rc.speculative->dspark_tree) : DraftTree{};
}

void SpecDecoder::dspark_post_verify(int rows, int pos0, const std::vector<int>& path) {
    if (!dspark_)
        return;
    const auto t0 = std::chrono::steady_clock::now();
    // path[j] >= j and ascending: row j is free once rows 0 .. j - 1 are in place.
    const size_t ld = static_cast<size_t>(dspark_->feature_dim()) * sizeof(half);
    for (int j = 0; j < std::min(rows, static_cast<int>(path.size())); ++j)
        if (path[j] != j)
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(dspark_feat_.get() + (j * ld),
                                               dspark_feat_.get() + (path[j] * ld), ld,
                                               cudaMemcpyDeviceToDevice, svc_.decode_stream));
    dspark_->append_ctx(reinterpret_cast<const half*>(dspark_feat_.get()), dspark_->feature_dim(), rows, pos0,
                        svc_.decode_stream);
    g_dspark_timing.append_ms += ms_since(t0);
}

void SpecDecoder::dspark_stash_row(const std::vector<std::shared_ptr<Request>>& rows, int pos_bias,
                                   cudaStream_t stream) {
    if (!dspark_)
        return;
    // The feature tap writes forward row i at dst row i: the bound request's row is its index in `rows`.
    const auto it = std::ranges::find_if(rows, [this](const auto& r) { return r->id == dspark_req_; });
    if (it != rows.end())
        dspark_stash_at(**it, static_cast<size_t>(it - rows.begin()), pos_bias, stream);
}

void SpecDecoder::dspark_stash_at(const Request& req, size_t row, int pos_bias, cudaStream_t stream) {
    if (!dspark_ || req.id != dspark_req_)
        return;
    const int pos = req.context_len() - 1 + pos_bias;
    // A step at a kept position supersedes it and the rows after; a step past the kept run starts a new one.
    if (pos > dspark_stash_pos0_ + dspark_stash_n_ || dspark_stash_n_ == static_cast<int>(kDsparkStashRows))
        dspark_stash_flush_(pos);
    if (dspark_stash_n_ == 0 || pos < dspark_stash_pos0_)
        dspark_stash_pos0_ = pos;
    dspark_stash_n_ = pos - dspark_stash_pos0_;
    const size_t ld = static_cast<size_t>(dspark_->feature_dim()) * sizeof(half);
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(dspark_stash_.get() + (static_cast<size_t>(dspark_stash_n_) * ld),
                                       dspark_feat_.get() + (row * ld), ld, cudaMemcpyDeviceToDevice,
                                       stream));
    ++dspark_stash_n_;
}

void SpecDecoder::dspark_stash_flush_(int end_pos) {
    const int n = std::min(dspark_stash_n_, end_pos - dspark_stash_pos0_);
    dspark_stash_n_ = 0;
    if (n <= 0)
        return;
    dspark_->append_ctx(reinterpret_cast<const half*>(dspark_stash_.get()), dspark_->feature_dim(), n,
                        dspark_stash_pos0_, svc_.decode_stream);
}

bool SpecDecoder::dspark_time_poor(Request& req, std::chrono::steady_clock::time_point t0,
                                   int emitted) const {
    if (!dspark_)
        return false;
    const int out = static_cast<int>(req.output_tokens.size());
    if (req.spec_win_verifies == 0) {
        req.spec_win_t0_ms = std::chrono::duration<double, std::milli>(t0.time_since_epoch()).count();
        req.spec_win_pos = out - emitted;
    }
    ++req.spec_win_verifies;
    if (req.spec_win_verifies < (req.spec_win_established ? 32 : 8))
        return false;
    // The plain burst priced a context within 4096 tokens of this one, else unknown: a plain step slows with
    // the context (291.5 tok/s at 41 prompt tokens, 289.1 at 4602).
    const int ctx = req.context_len();
    const bool near = ctx - plain_ctx_ <= 4096 && plain_ctx_ - ctx <= 4096;
    const bool stop = spec_time_stop({.verifies = req.spec_win_verifies,
                                      .win_ms = spec_clock_ms() - req.spec_win_t0_ms,
                                      .win_tokens = out - req.spec_win_pos,
                                      .plain_ms_per_tok = near ? plain_ms_per_tok_ : 0.0});
    req.spec_rearm_after = spec_giveup_burst(stop, near && plain_ms_per_tok_ > 0.0);
    req.spec_win_established = true;
    req.spec_win_verifies = 0;
    return stop;
}

}  // namespace imp
