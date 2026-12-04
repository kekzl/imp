// Batched feeds of the MTP head: the batched verify's ragged pass over every bound request's emitted pairs
// (mtp_batched_feed), and the MTP carry, which keeps a bound request's head cache in step through
// batched decode by carrying its hidden rows (mtp_carry_rows) until their next token is known
// (mtp_carry_flush). Pairing convention and the binding invariant: spec_mtp.cpp.

#include "runtime/spec/spec_decoder.h"

#include "compute/mtp_forward.h"
#include "core/config/diagnostics.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "model/model.h"
#include "quant/nvfp4_quant.h"
#include "runtime/engine_internal.h"
#include "runtime/config.h"
#include "runtime/mtp_head_graph.h"
#include "runtime/request.h"

#include <cuda_fp16.h>
#include <algorithm>
#include <chrono>

namespace imp {

static_assert(kMtpCarryRows <= kMtpFeedRows, "a full carry feeds the head in one mtp_feed_batch pass");

namespace {
// The unbind reason of a failed MtpDrafter::head_pass (its negative returns).
const char* mtp_head_pass_failure(int code) {
    switch (code) {
        case -1:
            return "batched feed failed";
        case -2:
            return "batched draft: LM head unavailable";
        default:
            return "batched draft: D2H";
    }
}
}  // namespace

struct MtpDrafter::FeedRows {
    std::vector<int32_t> toks;
    std::vector<int> src, slots, pos, last_row, bound_g;
    // Drafts past the first (bv.depth >= 2): chained head rows per bound request at its next position.
    std::vector<int> chain_slot, chain_pos;
};

// The pass rows of batched_feed: each bound request's emitted (token, hidden row) pairs at its head slot.
void MtpDrafter::collect_feed_rows(const std::vector<std::shared_ptr<Request>>& reqs,
                                   const std::vector<int>& rows, const std::vector<int>& emitted,
                                   FeedRows& out) {
    auto* ws = mtp_ws_storage_.get();
    const int N = static_cast<int>(reqs.size());
    for (int g = 0; g < N; ++g) {
        Request& req = *reqs[g];
        // Plain batched steps before this verify (speculative.mtp_batch_verify); a failed feed unbinds.
        carry_flush(req);
        if (emitted[g] <= 0 || req.status != RequestStatus::DECODING ||
            !mtp_bound(mtp_active_, mtp_pool_, req.id))
            continue;
        activate(req.id);
        const int p0 = req.context_len() - emitted[g] - 1;
        if (ws->mtp_pos != p0) {
            unbind("desync before batched feed");
            continue;
        }
        if (static_cast<int>(out.toks.size()) + emitted[g] > ws->feed_rows_cap) {
            unbind("batched feed rows full");
            continue;
        }
        const int32_t* t = req.output_tokens.data() + req.output_tokens.size() -
                           static_cast<size_t>(emitted[g]);
        for (int j = 0; j < emitted[g]; ++j) {
            out.toks.push_back(t[j]);
            out.src.push_back(rows[g] + j);
            out.slots.push_back(ws->cur_slot);
            out.pos.push_back(ws->mtp_pos + j);
        }
        out.last_row.push_back(static_cast<int>(out.toks.size()) - 1);
        out.bound_g.push_back(g);
        out.chain_slot.push_back(ws->cur_slot);
        out.chain_pos.push_back(ws->mtp_pos + emitted[g]);
    }
}

void MtpDrafter::batched_feed(const std::vector<std::shared_ptr<Request>>& reqs, const std::vector<int>& rows,
                              const std::vector<int>& emitted, const BatchVerifyState& bv,
                              cudaStream_t stream) {
    auto* ws = mtp_ws_storage_.get();
    if (ws == nullptr || !svc_.model || !svc_.model->mtp_ || !svc_.model->mtp_->loaded)
        return;
    const int N = static_cast<int>(reqs.size());
    if (ws->feed_rows_cap <= 0 || ws->d_b_h_final == nullptr) {
        for (int g = 0; g < N; ++g)
            if (mtp_bound(mtp_active_, mtp_pool_, reqs[g]->id))
                post_verify_update(*reqs[g], emitted[g], rows[g]);
        return;
    }
    int n_rows_total = 0;
    for (int g = 0; g < N; ++g)
        n_rows_total = std::max(n_rows_total, rows[g] + emitted[g]);
    Tensor h = svc_.executor->view_hidden(std::max(1, n_rows_total));
    if (h.data == nullptr)
        return;
    FeedRows fr;
    collect_feed_rows(reqs, rows, emitted, fr);
    const std::vector<int32_t>& toks = fr.toks;
    const std::vector<int>& bound_g = fr.bound_g;
    if (bound_g.empty())
        return;
    const int n = static_cast<int>(toks.size());
    const int m = static_cast<int>(bound_g.size());
    auto fail_all = [&](const char* why) {
        for (int g : bound_g) {
            activate(reqs[g]->id);
            unbind(why);
        }
    };
    // Timing (host wall through the draft D2H sync below), logged every 100
    // calls: the one number that says what the head costs per verify step.
    static double t_head_ms = 0.0;
    static long long t_calls = 0, t_rows = 0;
    const auto t0 = std::chrono::steady_clock::now();
    // The next drafts per request land in ws->d_chain_tokens: m rows per draft level (the step depth of m).
    if (std::max(bv.depth, bound_verify_step_depth(bv, m)) * m > imp::kMtpChainSlots * imp::kMtpMaxChainK ||
        ws->d_chain_tokens == nullptr) {
        fail_all("batched draft: too many rows");
        return;
    }
    // Every table of the pass (feed rows, draft gather rows, chain rows) in one pinned H2D.
    imp::MtpPassTables tab;
    if (!imp::mtp_head_pass_upload(*ws, toks.data(), fr.src.data(), fr.slots.data(), fr.pos.data(), n,
                                   fr.last_row.data(), fr.chain_slot.data(), fr.chain_pos.data(), m, stream,
                                   tab)) {
        fail_all("batched feed failed");
        return;
    }
    // The lone chain's draft head: 682 MiB per pass instead of the 1213 MiB FP8 head.
    imp::NvFP4QuantResult head_view;
    const int32_t* h_out = nullptr;
    // Sampled requests' drafts draw with their verify rows' seeds (agent replay: 2.981 -> 3.461 tokens per
    // step).
    const std::vector<VerifySampling> draws = engine_internal::draft_row_draws(
        reqs, bound_g, kMtpBoundVerifyMaxDepth, svc_.model->config_.vocab_size);
    const int n_out = head_pass(tab, h.data, draft_lm_head_nvfp4(head_view), bv, stream, &h_out,
                                draws.empty() ? nullptr : draws.data(), static_cast<int>(draws.size()));
    if (n_out < 0) {
        fail_all(mtp_head_pass_failure(n_out));
        return;
    }
    {
        t_head_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        t_rows += n;
        if (++t_calls % 100 == 0)
            IMP_LOG_INFO("mtp-batched-feed: %lld calls, %.2f rows/call, %.2f ms/call (feed + LM head + sync)",
                         t_calls, static_cast<double>(t_rows) / t_calls, t_head_ms / t_calls);
    }
    const int levels = std::min(n_out / m, kMtpBoundVerifyMaxDepth);
    for (int i = 0; i < m; ++i) {
        const int g = bound_g[i];
        int32_t drafts[kMtpBoundVerifyMaxDepth];
        for (int lv = 0; lv < levels; ++lv)
            drafts[lv] = h_out[(static_cast<size_t>(lv) * m) + i];
        batched_set_draft(*reqs[g], emitted[g], {drafts, static_cast<size_t>(levels)});
    }
    alt_record_pass(reqs, bound_g, levels, n_out);
}

void MtpDrafter::alt_record_pass(const std::vector<std::shared_ptr<Request>>& reqs,
                                 const std::vector<int>& bound_g, int levels, int n_out) {
    if (!d_alt_top2_ || !mtp_head_graphs_ ||
        mtp_head_graphs_->h_top2.size() < 2 * static_cast<size_t>(std::min(n_out, kAltTop2Rows)))
        return;
    // The pass's top-2 rows (head_pass copied them with the drafts), laid out like the drafts (row lv * m +
    // i).
    const std::vector<int32_t>& top2 = mtp_head_graphs_->h_top2;
    const int m = static_cast<int>(bound_g.size());
    for (int i = 0; i < m; ++i) {
        MtpBind* b = mtp_find_bind(mtp_active_, mtp_pool_, reqs[bound_g[i]]->id);
        if (b == nullptr)
            continue;
        int32_t alt2[2 * kMtpBoundVerifyMaxDepth];
        for (size_t lv = 0; lv < static_cast<size_t>(levels); ++lv) {
            const size_t r = (lv * static_cast<size_t>(m)) + static_cast<size_t>(i);
            alt2[2 * lv] = top2[2 * r];
            alt2[(2 * lv) + 1] = top2[(2 * r) + 1];
        }
        alt_record(*b, alt2, levels);
    }
}

void MtpDrafter::alt_record(MtpBind& b, const int32_t* top2, int n) {
    b.alt_draft = b.pending;
    b.alt.assign(b.pending.size(), -1);
    const size_t levels = std::min(static_cast<size_t>(std::max(n, 0)), b.pending.size());
    for (size_t j = 0; j < levels; ++j)
        b.alt[j] = mtp_alt_token(top2[2 * j], top2[(2 * j) + 1], b.pending[j]);
    b.alt_ctx = b.draft_ctx;
}

void MtpDrafter::alt_probe_score(const Request& req, bool from_mtp, bool greedy,
                                 std::span<const int32_t> draft, const int32_t* target, int matched) {
    if (!d_alt_top2_ || !svc_.rc.diagnostics->mtp_alt_probe || !from_mtp || !greedy || draft.empty())
        return;
    const MtpBind* b = alt_chain(req, draft);
    if (b == nullptr) {
        ++alt_probe_.unscored;
        return;
    }
    (void)mtp_alt_probe_score(alt_probe_, draft, target, b->alt, matched);
    alt_probe_log(/*force=*/false);
}

// The record must belong to exactly the chain this verify checks.
const MtpBind* MtpDrafter::alt_chain(const Request& req, std::span<const int32_t> draft) {
    const MtpBind* b = mtp_find_bind(mtp_active_, mtp_pool_, req.id);
    const bool same_chain = b != nullptr && b->alt_ctx >= 0 && b->alt_ctx == b->draft_ctx &&
                            b->alt_draft.size() >= draft.size() &&
                            std::equal(draft.begin(), draft.end(), b->alt_draft.begin());
    return same_chain ? b : nullptr;
}

int32_t MtpDrafter::sibling_alt(const Request& req, std::span<const int32_t> draft) {
    if (!d_alt_top2_ || draft.empty())
        return -1;
    const MtpBind* b = alt_chain(req, draft);
    return b != nullptr && !b->alt.empty() ? b->alt[0] : -1;
}

void MtpDrafter::alt_probe_log(bool force) {
    if (!d_alt_top2_ || !svc_.rc.diagnostics->mtp_alt_probe || alt_probe_.verifies == alt_probe_.logged_at ||
        (!force && alt_probe_.verifies - alt_probe_.logged_at < kMtpAltProbeLogEvery))
        return;
    alt_probe_.logged_at = alt_probe_.verifies;
    IMP_LOG_INFO("%s", mtp_alt_probe_line(alt_probe_).c_str());
}

// A bound request after the batched feed: its emitted tokens join the head history, the drafts (cut at the
// first invalid token and at the request's own mtp_k) become its pending chain for the next verify.
void MtpDrafter::batched_set_draft(const Request& req, int emitted, std::span<const int32_t> drafts) {
    auto* ws = mtp_ws_storage_.get();
    const int vocab_size = svc_.model->config_.vocab_size;
    activate(req.id);
    const int32_t* t = req.output_tokens.data() + req.output_tokens.size() - static_cast<size_t>(emitted);
    mtp_active_.history.insert(mtp_active_.history.end(), t, t + emitted);
    ws->mtp_pos += emitted;
    mtp_active_.pending.clear();
    const size_t cap = std::min(drafts.size(), static_cast<size_t>(std::max(request_k(req), 1)));
    for (size_t i = 0; i < cap && drafts[i] >= 0 && drafts[i] < vocab_size; ++i)
        mtp_active_.pending.push_back(drafts[i]);
    if (mtp_active_.pending.empty()) {
        mtp_active_.draft_ctx = -1;
        mtp_pool_.pending_prediction = -1;
        return;
    }
    mtp_active_.draft_ctx = static_cast<int>(mtp_active_.history.size());
    mtp_pool_.pending_prediction = mtp_active_.pending.front();
}

void MtpDrafter::carry_rows(const std::vector<std::shared_ptr<Request>>& rows, int pos_bias,
                            cudaStream_t stream) {
    auto* ws = mtp_ws_storage_.get();
    if (ws == nullptr || ws->d_carry == nullptr || rows.size() < 2 ||
        (mtp_active_.req < 0 && mtp_pool_.binds.empty()))
        return;
    const int n = static_cast<int>(rows.size());
    const size_t row_bytes = static_cast<size_t>(imp::mtp_h_prev_cols(*ws)) * sizeof(__half);
    Tensor h = svc_.executor->view_mtp_hidden(n);
    if (h.data == nullptr)
        return;
    for (int g = 0; g < n; ++g) {
        const Request& req = *rows[g];
        if (req.status != RequestStatus::DECODING || !mtp_bound(mtp_active_, mtp_pool_, req.id))
            continue;
        activate(req.id);
        const int pos = req.context_len() - 1 + pos_bias;
        int idx = mtp_carry_index(ws->mtp_pos, mtp_active_.carry_n, pos);
        if (idx >= ws->carry_rows_cap) {
            carry_flush(req);
            if (mtp_active_.req != req.id)
                continue;  // the feed failed and unbound it
            idx = mtp_carry_index(ws->mtp_pos, mtp_active_.carry_n, pos);
        }
        if (idx < 0 || idx >= ws->carry_rows_cap) {
            mtp_active_.carry_n = -1;  // a step without a row: the lone step unbinds it
            continue;
        }
        char* dst = static_cast<char*>(ws->d_carry) +
                    ((static_cast<size_t>(ws->cur_slot) * ws->carry_rows_cap + idx) * row_bytes);
        if (cudaMemcpyAsync(dst, static_cast<const char*>(h.data) + (static_cast<size_t>(g) * row_bytes),
                            row_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            mtp_active_.carry_n = -1;
            continue;
        }
        mtp_active_.carry_n = idx + 1;
    }
}

void MtpDrafter::carry_flush(const Request& req, int draft_k) {
    auto* ws = mtp_ws_storage_.get();
    if (ws == nullptr || ws->d_carry == nullptr || !mtp_bound(mtp_active_, mtp_pool_, req.id))
        return;
    activate(req.id);
    const int n = mtp_carry_feedable(ws->mtp_pos, mtp_active_.carry_n, req.context_len());
    if (n <= 0)
        return;
    const int left = mtp_active_.carry_n - n;
    if (left > n) {
        mtp_active_.carry_n = -1;  // the kept rows would overlap their new place; never with a one-step lag
        return;
    }
    const auto& in = req.input_tokens;
    const auto& out = req.output_tokens;
    const int n_in = static_cast<int>(in.size());
    std::vector<int32_t> toks(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j) {
        const int p = ws->mtp_pos + j + 1;
        toks[static_cast<size_t>(j)] = p < n_in ? in[static_cast<size_t>(p)]
                                                : out[static_cast<size_t>(p - n_in)];
    }
    const size_t row_bytes = static_cast<size_t>(imp::mtp_h_prev_cols(*ws)) * sizeof(__half);
    char* base = static_cast<char*>(ws->d_carry) +
                 (static_cast<size_t>(ws->cur_slot) * ws->carry_rows_cap * row_bytes);
    // The last carried row is h_{P-1} of context end P, so pair (t_P, h_{P-1}) drafts the token at P + 1.
    const bool draft = draft_k > 0 && left == 0 && req.status == RequestStatus::DECODING;
    const int k_live = mtp_active_.k_live;  // the chain depth the request's next lone verify resumes at
    mtp_active_.k_live = draft ? draft_k : k_live;
    const bool fed = feed_pairs(toks.data(), base, n, /*chain_after=*/draft);
    mtp_active_.k_live = k_live;
    if (!fed) {
        unbind("carried feed failed (kv cap or forward error)");
        return;
    }
    if (left > 0 && cudaMemcpyAsync(base, base + (static_cast<size_t>(n) * row_bytes),
                                    static_cast<size_t>(left) * row_bytes, cudaMemcpyDeviceToDevice,
                                    svc_.decode_stream) != cudaSuccess) {
        mtp_active_.carry_n = -1;
        return;
    }
    mtp_active_.carry_n = left;
}

}  // namespace imp
