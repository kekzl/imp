// The MTP head after an eager decode step (B-172 step 4b, moved out of Engine::step_decode_forward):
// scores the pending predictions against the sampled token, then feeds (token, hidden) and
// chain-drafts the next verify's draft. Informational for the accuracy counters; the pending chain
// is the draft source of the next verify step (#847).

#include "runtime/spec/spec_decoder.h"

#include "compute/layernorm.h"
#include "compute/mtp_forward.h"
#include "core/cuda_static_reset.h"
#include "exec/executor.h"
#include "memory/engine_arena.h"
#include "memory/leaked_static.h"
#include "memory/view_or_owned.h"
#include "model/model.h"
#include "runtime/engine_internal.h"
#include "runtime/request.h"

#include <cuda_fp16.h>
#include <algorithm>
#include <vector>

namespace imp {

using engine_internal::copy_d2h_sync;

namespace {

// Post-norm hidden for the MTP chain draft: one [1, d_model] FP16 row, a T2 arena slice or a
// private allocation when the arena is closed (bare test); re-taken when d_model outgrows it.
LeakedStatic<ViewOrOwned<void>> s_h_normed;

void* mtp_prenorm_scratch(size_t need) {
    if (*s_h_normed && need <= s_h_normed->bytes())
        return s_h_normed->get();
    // I3-not-bakeable: 2 eager readers on the decode stream (rmsnorm, mtp_draft_step via
    // mtp_draft_one); the captured MTP head pass (mtp_head_pass) takes the verify hidden rows instead.
    (void)s_h_normed->reset();
    (void)s_h_normed->set_view(engine_arena().take_bytes(need));
    if (!*s_h_normed)
        (void)s_h_normed->set_owned(DeviceOwned<void>::allocate_plain(need));
    return s_h_normed->get();
}

void spec_mtp_decode_reset_static_cuda_state() { (void)s_h_normed->reset(); }
IMP_REGISTER_CUDA_STATIC_RESET(spec_mtp_decode_reset_static_cuda_state);

// K-chain measurement: verify pending predictions whose intended position is cur_pos.
template <class Pending, class Accept>
void score_pending_chain(Pending& pending, Accept& accept, int cur_pos, int32_t next_token) {
    if (pending.empty())
        return;
    // Drop stale (intended < cur_pos): shouldn't happen in K=1 path
    // but possible if the engine skips/restarts mid-chain.
    pending.erase(std::remove_if(pending.begin(), pending.end(),
                                 [cur_pos](const auto& e) { return e.intended_position < cur_pos; }),
                  pending.end());
    for (auto it = pending.begin(); it != pending.end();) {
        if (it->intended_position == cur_pos) {
            if (static_cast<int>(accept.size()) <= it->lookahead) {
                accept.resize(it->lookahead + 1);
            }
            accept[it->lookahead].total++;
            if (it->prediction == next_token) {
                accept[it->lookahead].matches++;
            }
            it = pending.erase(it);
        } else {
            ++it;
        }
    }
}

}  // namespace

// Measures MTP-draft prediction accuracy without changing generation.
// Single-sequence only (batch=1 simplifies hidden-state addressing).
// Skipped when MTP is disabled or the workspace lacks attention dims.
void MtpDrafter::track_decode(const Request* lone, int32_t next_token) {
    const auto& model = svc_.model;
    if (!(enabled() && model && model->mtp_ && model->mtp_->loaded && lone != nullptr)) {
        mtp_pool_.pending_prediction = -1;  // batch>1 or MTP off → clear pending
        return;
    }
    if (mtp_pool_.pending_prediction >= 0) {
        mtp_accuracy_.total++;
        bool match = (mtp_pool_.pending_prediction == next_token);
        if (match)
            mtp_accuracy_.matches++;
    }
    // Current position is the index of the token we just emitted (=
    // length of input + already-emitted output minus 1).
    const int cur_pos = lone->context_len() - 1;
    score_pending_chain(mtp_pending_chain_, mtp_chain_accept_, cur_pos, next_token);

    // Verify-consumer sync gate (#847): the chain feed below appends a
    // (next_token, h) pair at ws->mtp_pos — valid only while the cache
    // exactly covers the pre-step context. After an async-loop burst
    // (device-side tokens, no host hiddens) the cache is stale — skip
    // feeding so it never desynchronizes silently.
    auto* ws_gate = mtp_ws_storage_.get();
    // A parked binding (batched verify serves several requests) becomes
    // the active one before the sync gate reads its cache position.
    if (mtp_bound(mtp_active_, mtp_pool_, lone->id))
        activate(lone->id);
    // Decoded in a batch since the last feed: the carried rows catch the head up (the MTP carry);
    // a step without a row (loop burst, carry off) leaves it behind for good.
    carry_flush(*lone);
    unbind_if_behind(lone->id, cur_pos);
    // Depth for THIS request: 0 when it declined the head
    // (`"speculative": {"mtp_k": 0}` or `"speculative": false`), which is
    // the one case where the process has a head armed and must not draft.
    const int mtp_req_k = chain_k(*lone);
    const bool mtp_synced = ws_gate != nullptr && mtp_req_k > 0 && mtp_active_.req == lone->id &&
                            ws_gate->mtp_pos == cur_pos;  // the head KV ring takes any position
    Tensor h_view = svc_.executor->view_mtp_hidden(1);    // [1, d_model], or [1, hc * d_model] (Qwen4Exp)
    if (h_view.data != nullptr && mtp_synced)
        decode_chain(next_token, h_view.data, cur_pos, mtp_req_k);
    else
        mtp_pool_.pending_prediction = -1;
}

// K-chain draft after the step. K = chain_k(req) (adaptive, <= the depth this
// REQUEST resolved to, itself <= mtp_k_).
// For each step k=0..K-1:
//   - input: (prev_token_k, h_prev_k)
//   - output: prediction_k, ws.d_h_final updated for next iter
//   - chain: prev_token_{k+1} = prediction_k, h_prev_{k+1} = d_h_final
//
// Cache roll-back: each chained call appends to MTP KV cache. Only
// the first chain step's append should persist (it represents what
// the main model actually does next). Roll back to mtp_pos_saved
// after K-1 speculative steps so the real cache stays aligned.
void MtpDrafter::decode_chain(int32_t next_token, void* h_data, int cur_pos, int K) {
    settle_chain();
    const Model& model = *svc_.model;
    auto* ws = mtp_ws_storage_.get();
    const int hidden_dim = model.config_.d_model;
    const int vocab_size = model.config_.vocab_size;

    // Apply the main model's output norm before passing h_prev to MTP: the head was
    // trained on post-RMSNorm hiddens (vLLM feed); HC heads (hc_count > 0) take it raw.
    const bool s_pre_norm_h = ws->hc_count == 0;
    const void* h_for_mtp = h_data;
    if (void* normed = s_pre_norm_h ? mtp_prenorm_scratch(hidden_dim * sizeof(__half)) : nullptr) {
        int64_t hd_shape[2] = {1, hidden_dim};
        Tensor in_view(h_data, QType::F16, 2, hd_shape, true);
        Tensor out_view(normed, QType::F16, 2, hd_shape, true);
        imp::rmsnorm(in_view, model.output_norm(), out_view, model.config_.rms_norm_eps, svc_.decode_stream,
                     model.config_.norm_weight_offset);
        h_for_mtp = normed;
    }

    const int mtp_pos_before = ws->mtp_pos;
    int chain_prev_tok = next_token;
    const void* chain_h_prev = h_for_mtp;
    std::vector<int32_t> chain_preds;
    chain_preds.reserve(K);
    // Device-side chain, the same one mtp_feed_pairs uses: each step's
    // argmax lands in ws->d_chain_tokens[k] and feeds step k+1's
    // embedding lookup on device, so ONE drain replaces K host
    // round-trips (each drafted token would otherwise end in a
    // cudaStreamSynchronize while the GPU idles).
    const bool device_chain = imp::mtp_device_chain_ok(*ws) && K <= imp::kMtpMaxChainK;
    if (device_chain) {
        int launched = 0;
        for (int k = 0; k < K; ++k) {
            const bool first = (k == 0);
            const void* h_prev = first ? chain_h_prev : imp::mtp_chain_hidden(*ws);
            if (!draft_one(first ? chain_prev_tok : -1, h_prev, hidden_dim, vocab_size, nullptr,
                           first ? nullptr : ws->d_chain_tokens + k - 1, ws->d_chain_tokens + k)) {
                break;
            }
            launched++;
        }
        int32_t h_chain[imp::kMtpMaxChainK];
        if (launched > 0 &&
            copy_d2h_sync(h_chain, ws->d_chain_tokens, static_cast<size_t>(launched) * sizeof(int32_t),
                          svc_.decode_stream) == cudaSuccess) {
            for (int k = 0; k < launched; ++k) {
                const int prediction = h_chain[k];
                if (prediction < 0 || prediction >= vocab_size)
                    break;  // NaN-logits guard: keep the valid prefix
                mtp_pending_chain_.push_back(ChainEntry{prediction, k, cur_pos + 1 + k});
                chain_preds.push_back(prediction);
                if (k == 0)
                    mtp_pool_.pending_prediction = prediction;
            }
        }
    } else {
        for (int k = 0; k < K; ++k) {
            int prediction = -1;
            if (!draft_one(chain_prev_tok, chain_h_prev, hidden_dim, vocab_size, &prediction))
                break;
            mtp_pending_chain_.push_back(ChainEntry{prediction, k, cur_pos + 1 + k});
            chain_preds.push_back(prediction);
            // For k=0 only, also feed pending_prediction_ (legacy 1-step
            // accuracy counter remains in sync with chain_accept_[0]).
            if (k == 0)
                mtp_pool_.pending_prediction = prediction;
            // Chain: next iter uses this prediction + the MTP's own h_final.
            chain_prev_tok = prediction;
            chain_h_prev = imp::mtp_chain_hidden(*ws);
        }
    }
    // Roll back the speculative cache writes from K-1 chained steps.
    // The first chained step (k=0) IS the real "next step" prediction
    // and matches what would have been drafted in K=1 mode, keep it.
    ws->mtp_pos = std::min(ws->mtp_pos, mtp_pos_before + 1);
    // Verify-consumer bookkeeping (#847): the kept pair covers
    // next_token; the chain IS the draft for the next verify step.
    mtp_active_.history.push_back(next_token);
    if (!chain_preds.empty()) {
        mtp_active_.pending = std::move(chain_preds);
        mtp_active_.draft_ctx = static_cast<int>(mtp_active_.history.size());
    } else {
        mtp_active_.pending.clear();
        mtp_active_.draft_ctx = -1;
    }
}

}  // namespace imp
