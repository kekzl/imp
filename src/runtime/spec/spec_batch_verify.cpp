// spec_batch_verify.cpp: the batched speculative verify's state (B-172 step 4c): staging buffers, spare
// recurrent slots, per-request drafts, and the row/depth rules the KV plan reads. The step itself is
// SpecVerifyDriver::batch_begin .. batch_end (spec_driver_batched.cpp).

#include "runtime/spec/spec_decoder.h"
#include "runtime/spec/spec_verify_state.h"
#include "runtime/spec/spec_verifier.h"

#include "core/config/diagnostics.h"
#include "core/config/speculative.h"
#include "core/logging.h"
#include "memory/ssm_state.h"
#include "memory/vram_allocator.h"
#include "model/model.h"
#include "model/mtp_head.h"
#include "runtime/batch.h"
#include "runtime/config.h"
#include "runtime/ngram_draft.h"
#include "runtime/request.h"
#include "runtime/spec_verify_factor_rows.h"
#include "runtime/suffix_draft.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <span>
#include <vector>

namespace imp {

namespace {
// Qwen4Exp PLE layer: layer_extras_ple.cpp skips the block on a grouped chunk (Qwen4-35B-A3B mtp_k=3: every
// bound verify row wrong, degen_suite 2 FAIL vs 0 at mtp_k=0). The single verify chunk stages its rows.
bool has_ple_layer(const Model& model) {
    for (int i = 0; i < model.n_layers(); ++i)
        if (model.layer(i).ple_key_proj.data != nullptr)
            return true;
    return false;
}

// Mamba2 layers have no grouped verify scan (run_ssm decodes the slot table one token per row).
bool grouped_verify_model(const RuntimeConfig& cfg, const Model* model) {
    return cfg.speculative->hybrid && model != nullptr && model->config().ssm_inner_size > 0 &&
           !model->profile().has_pure_ssm && !has_ple_layer(*model);
}
}  // namespace

int mtp_bound_verify_config_rows(const RuntimeConfig& cfg) {
    const auto& scfg = *cfg.speculative;
    if (scfg.mtp_batch_verify < 2 || scfg.mtp_k == 0 || !scfg.hybrid)
        return 0;
    const int rows = std::min(scfg.mtp_batch_verify, std::max(1, scfg.mtp_history_slots));
    return rows >= 2 ? rows : 0;
}

int mtp_bound_verify_rows(const RuntimeConfig& cfg, const Model* model, int max_batch_size) {
    if (!grouped_verify_model(cfg, model) || !model->mtp_ || !model->mtp_->loaded)
        return 0;
    const int rows = std::min(mtp_bound_verify_config_rows(cfg), max_batch_size);
    return rows >= 2 ? rows : 0;
}

bool mtp_verify_rows_auto(const RuntimeConfig& cfg, const Model* model, int max_batch_size) {
    return !cfg.was_set("speculative.mtp_batch_verify") && !cfg.was_set("speculative.mtp_history_slots") &&
           max_batch_size > cfg.speculative->mtp_batch_verify &&
           mtp_bound_verify_rows(cfg, model, max_batch_size) > 0;
}

void mtp_set_verify_rows(RuntimeConfig& cfg, int rows) {
    cfg.speculative->mtp_batch_verify = rows;
    cfg.speculative->mtp_history_slots =
        rows;  // a request verifies with the others only while bound to a slot
}

int mtp_raise_verify_rows(RuntimeConfig& cfg, const Model* model, int max_batch_size) {
    if (!mtp_verify_rows_auto(cfg, model, max_batch_size))
        return 0;
    const int floor = cfg.speculative->mtp_batch_verify;
    mtp_set_verify_rows(cfg, std::min(kMtpAutoVerifyRows, max_batch_size));
    return floor;
}

void mtp_verify_depth_follows_k(RuntimeConfig& cfg) {
    if (cfg.speculative->mtp_k <= 0)
        return;
    if (!cfg.was_set("speculative.mtp_batch_verify_k"))
        cfg.speculative->mtp_batch_verify_k = std::min(cfg.speculative->mtp_batch_verify_k,
                                                       cfg.speculative->mtp_k);
    // mtp_k caps what a request keeps of a pass: a deeper streak would draft rows nobody verifies.
    cfg.speculative->mtp_batch_verify_k_streak = std::min(cfg.speculative->mtp_batch_verify_k_streak,
                                                          cfg.speculative->mtp_k);
}

int mtp_bound_verify_top_depth(const RuntimeConfig& cfg) {
    const bool factor_row = mtp_bound_verify_factor_row(cfg);
    const int depth = mtp_bound_verify_depth(cfg.speculative->mtp_batch_verify_k, factor_row);
    return std::max(mtp_bound_verify_streak_depth(cfg.speculative->mtp_batch_verify_k_streak, depth,
                                                  factor_row),
                    mtp_bound_verify_pin_depth(cfg.diagnostics->mtp_verify_pin, depth, factor_row));
}

int mtp_draft_kv_slots(const RuntimeConfig& cfg) { return std::max(1, cfg.speculative->mtp_history_slots); }

int mtp_bind_cap(const RuntimeConfig& cfg, bool carry_live) {
    return carry_live ? std::max(1, cfg.speculative->mtp_history_slots) : 1;
}

int batch_verify_spare_slots(const RuntimeConfig& cfg, const Model* model, int max_batch_size) {
    return mtp_bound_verify_rows(cfg, model, max_batch_size);  // one spare per bound row
}

bool SpecVerifier::ensure_batch_bufs(int& mtp_batch_verify_k, cudaStream_t stream) {
    const RuntimeConfig& rc = svc_.rc;
    const int cap_seq = mtp_bound_verify_rows(rc, svc_.model.get(), svc_.rt.max_batch_size);
    if (cap_seq <= 0)
        return true;  // nothing to stage, and that is not a failure
    if (bv_.d_stage)
        return true;
    const int table_cap = svc_.decode_batch_pool.is_allocated() ? svc_.decode_batch_pool.max_blocks_per_seq()
                                                                : 0;
    if (table_cap <= 0)
        return false;
    // Factor rows: the pool reserved one spare per row, so without its rows the step verifies 1 draft.
    if (mtp_bound_verify_factor_row(rc)) {
        const int levels = mtp_bound_verify_top_depth(rc) - 1;
        bv_.factor_row = bound_verify_factor_row_alloc(svc_.model->config(), svc_.ssm_state.get(), svc_.vram,
                                                       bv_, cap_seq, levels, stream);
        if (!bv_.factor_row)
            mtp_batch_verify_k = 1;
    }
    const int depth = mtp_bound_verify_depth(mtp_batch_verify_k, bv_.factor_row);
    const int streak_depth = mtp_bound_verify_streak_depth(rc.speculative->mtp_batch_verify_k_streak, depth,
                                                           bv_.factor_row);
    const int pin_depth = mtp_bound_verify_pin_depth(rc.diagnostics->mtp_verify_pin, depth, bv_.factor_row);
    const int cap_rows = (std::max(streak_depth, pin_depth) + 1) * cap_seq;
    const size_t stage_ints = batch_verify_stage_ints(cap_rows, cap_seq);
    const size_t table_ints = static_cast<size_t>(cap_rows) * table_cap;
    auto pin = [](PinnedBuffer& b, size_t bytes) {
        b = PinnedBuffer::acquire(cuda_host_pinned_allocator(), bytes);
        return !b.empty();
    };
    bv_.d_stage = VramOwned<int32_t>(svc_.vram, stage_ints, "spec_batch_stage");
    bv_.d_row_tables = VramOwned<int32_t>(svc_.vram, table_ints, "spec_batch_row_tables");
    bv_.d_argmax = VramOwned<int32_t>(svc_.vram, static_cast<size_t>(cap_rows), "spec_batch_argmax");
    const bool ok = bv_.d_stage && bv_.d_row_tables && bv_.d_argmax &&
                    pin(bv_.h_stage, stage_ints * sizeof(int32_t)) &&
                    pin(bv_.h_row_tables, table_ints * sizeof(int32_t)) &&
                    pin(bv_.h_argmax, static_cast<size_t>(cap_rows) * sizeof(int32_t));
    if (!ok) {
        IMP_LOG_WARN("spec-batch: buffer allocation failed (%d rows x %d blocks) - batched verify off",
                     cap_rows, table_cap);
        free_batch_bufs();
        return false;
    }
    bv_.cap_seq = cap_seq;
    bv_.cap_rows = cap_rows;
    bv_.table_cap = table_cap;
    bv_.depth = depth;
    bv_.streak_depth = streak_depth;
    bv_.pin = pin_depth;
    bv_.wide_depth = mtp_bound_verify_wide_depth(rc.speculative->mtp_batch_verify_k_wide, depth,
                                                 bv_.factor_row);
    bv_.bound_only = true;
    IMP_LOG_INFO(
        "speculative.mtp_batch_verify: bound requests verify together while <= %d decode, %d draft(s) "
        "each, %d after a full accept, %d from %d requests up "
        "(%d spare recurrent slots%s)",
        cap_seq, depth, streak_depth, bv_.wide_depth, kMtpBoundVerifyWideRows,
        batch_verify_spare_slots(rc, svc_.model.get(), svc_.rt.max_batch_size),
        bv_.factor_row ? ", the drafts before the last also as factor rows" : "");
    return true;
}

void SpecVerifier::free_batch_bufs() {
    bv_.d_stage.reset();
    bv_.d_row_tables.reset();
    bv_.d_argmax.reset();
    free_factored_rows(bv_);
    bv_.h_stage = PinnedBuffer{};
    bv_.h_row_tables = PinnedBuffer{};
    bv_.h_argmax = PinnedBuffer{};
    bv_.cap_seq = bv_.cap_rows = bv_.table_cap = 0;
    bv_.depth = bv_.wide_depth = bv_.streak_depth = 1;
    bv_.streak = bv_.pin = 0;
    bv_.factor_row = false;
    bv_.fac_levels = 0;
}

// Spare slots are the reserved pool slots past the multi-candidate ones.
// Committed on first use (lazy pool), held for the request's lifetime.
int SpecVerifier::acquire_spare_slot(int req_id) {
    auto it = bv_.spare_of.find(req_id);
    if (it != bv_.spare_of.end())
        return it->second;
    SSMState* ssm = svc_.ssm_state.get();
    if (!ssm)
        return -1;
    if (!bv_.initialized) {
        bv_.free.clear();
        for (int i = ssm->n_reserved() - 1; i >= 0; --i)
            bv_.free.push_back(ssm->reserved_slot(i));
        bv_.initialized = true;
    }
    if (bv_.free.empty())
        return -1;
    const int slot = bv_.free.back();
    if (!ssm->ensure_slot(slot))
        return -1;  // stays free; the step falls back to plain decode
    bv_.free.pop_back();
    bv_.spare_of[req_id] = slot;
    return slot;
}

// Up to depth draft tokens for the request's next positions: the pending
// MTP chain (bound request), else the suffix / n-gram draft. 0 = no draft
// (the request's draft rows are pads that are never accepted).
int SpecDecoder::batch_draft(Request& req, int depth, int32_t* out, bool& from_mtp) {
    BatchVerifyState& bv = verifier_.bv();
    from_mtp = false;
    auto take = [&](const std::vector<int32_t>& d) {
        const int n = std::min(depth, static_cast<int>(d.size()));
        std::copy_n(d.begin(), n, out);
        return n;
    };
    // The request's suffix index with every output token appended.
    auto synced_index = [&]() -> SuffixDraftIndex& {
        const int pred_end = static_cast<int>(req.input_tokens.size() + req.prediction_tokens.size());
        SuffixDraftIndex& idx = suffix_index(req);
        const int out_indexed = std::clamp(idx.size() - pred_end, 0,
                                           static_cast<int>(req.output_tokens.size()));
        idx.append(std::span(req.output_tokens).subspan(static_cast<size_t>(out_indexed)));
        return idx;
    };
    if (svc_.rc.diagnostics->spec_trace && svc_.rc.speculative->suffix) {
        int match = 0;
        NgramDraft sd = synced_index().draft(kSuffixShadowDrafts, kSuffixShadowDrafts, &match);
        bv.sfx_shadow.trace_draft(req.id, req.output_tokens, std::move(sd.tokens), match);
    }
    if (mtp_.enabled()) {
        auto d = mtp_.take_draft(req);
        // Plain batched steps since its last draft (speculative.mtp_batch_verify): the carried rows catch
        // the head up to the context end and draft the next tokens (the request's own mtp_k bounds the
        // chain).
        if (d.empty() && bv.bound_only && mtp_bound(mtp_.active(), mtp_.pool(), req.id) &&
            mtp_.active().carry_n > 0) {
            mtp_.carry_flush(req, /*draft_k=*/std::clamp(mtp_.request_k(req), 1, depth));
            d = mtp_.take_draft(req);
        }
        if (!d.empty()) {
            from_mtp = true;
            return take(d);
        }
    }
    if (!ngram_enabled(req) || req.spec_ngram_given_up)
        return 0;
    const auto& scfg = *svc_.rc.speculative;
    NgramDraft nd;
    if (scfg.suffix) {
        SuffixDraftIndex& idx = synced_index();
        const int k_max = std::max(depth, ngram_k_max(svc_));
        nd = ngram_resume_ok(svc_) ? idx.draft_resumed(depth, k_max) : idx.draft(depth, k_max);
    } else {
        std::vector<int32_t> history;
        history.reserve(req.input_tokens.size() + req.prediction_tokens.size() + req.output_tokens.size());
        history.insert(history.end(), req.input_tokens.begin(), req.input_tokens.end());
        history.insert(history.end(), req.prediction_tokens.begin(), req.prediction_tokens.end());
        history.insert(history.end(), req.output_tokens.begin(), req.output_tokens.end());
        nd = ngram_draft(history, depth, std::max(1, scfg.min_match), scfg.max_match);
    }
    return take(nd.tokens);
}

}  // namespace imp
