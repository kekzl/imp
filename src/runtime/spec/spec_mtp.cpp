// MTP head (model_mtp.safetensors, DeepSeek-V3 family) chain-drafts the next
// mtp_k_ tokens; step_spec_verify_ uses it when the suffix/ngram matcher
// has no draft (#847, #804).
// Pairing convention: cache pair i is (emb(t_{i+1}), h_i); after P pairs the
// head is ready to draft the token following t_P (matches the per-step decode
// telemetry in spec_mtp_decode.cpp). Workspace sizing and enable: spec_mtp_workspace.cpp.
// The single MTP workspace tracks ONE request at a time (verify is batch-1);
// mtp_active_.history covers t_0..t_P so a follow-up request resumes over the
// shared prefix instead of restarting. Any uncoverable gap unbinds drafting; the suffix matcher keeps
// working.

#include "runtime/spec/spec_decoder.h"

#include "compute/layernorm.h"
#include "compute/mtp_forward.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "model/model.h"
#include "runtime/config.h"
#include "core/config/speculative.h"
#include "runtime/engine_internal.h"
#include "runtime/request.h"

#include <cuda_fp16.h>
#include <algorithm>
#include <utility>

namespace imp {

// The wire ceiling for a per-request `speculative.mtp_k` cannot exceed the
// device chain buffer. spec_request.h stays out of the CUDA include chain, so
// the two constants are tied here, where both are visible.
static_assert(kSpecRequestMaxMtpK <= kMtpMaxChainK,
              "per-request MTP depth ceiling must fit the device chain buffer");

MtpDrafter::MtpDrafter(EngineServices svc) : svc_(svc) {}
MtpDrafter::~MtpDrafter() = default;

void MtpDrafter::unbind(const char* why) {
    chain_rb_.n = 0;  // the copy lands in the pinned buffer, nobody reads it
    if (mtp_active_.req >= 0 && !mtp_active_.stale_logged) {
        IMP_LOG_INFO("mtp-spec: drafting off for req %d (%s)", mtp_active_.req, why);
        mtp_active_.stale_logged = true;
    }
    // The slot goes back to the pool with the tokens its cache covers, so a
    // follow-up request can resume over the shared prefix.
    if (mtp_active_.req >= 0 && mtp_ws_storage_ != nullptr) {
        auto* ws = mtp_ws_storage_.get();
        const int slot = ws->cur_slot;
        if (slot >= 0 && slot < static_cast<int>(mtp_pool_.slot_history.size())) {
            mtp_pool_.slot_history[static_cast<size_t>(slot)] = mtp_active_.history;
            mtp_pool_.free_slots.push_back(slot);
        }
    }
    mtp_active_.req = -1;
    mtp_active_.pending.clear();
    mtp_active_.draft_ctx = -1;
}

// ── Per-request bindings (batched verify) ────────────────────────────────
int MtpDrafter::chain_k() const noexcept {
    return std::max(1, mtp_active_.k_live > 0 ? mtp_active_.k_live : mtp_k_);
}

// Park the active binding (its slot stays held), then load req_id's parked
// one and select its KV slot. req_id < 0 = park only.
void MtpDrafter::activate(int req_id) {
    if (mtp_ws_storage_ == nullptr || (req_id >= 0 && mtp_active_.req == req_id))
        return;
    land_chain();  // before the active binding parks
    auto it = req_id >= 0 ? mtp_pool_.binds.find(req_id) : mtp_pool_.binds.end();
    if (req_id >= 0 && it == mtp_pool_.binds.end())
        return;
    if (mtp_active_.req >= 0) {
        mtp_active_.slot = mtp_ws_storage_->cur_slot;
        const int req = mtp_active_.req;
        mtp_pool_.binds[req] = std::move(mtp_active_);
        mtp_active_ = MtpBind{};
        if (req_id < 0)
            return;
        it = mtp_pool_.binds.find(req_id);  // the insert above may have rehashed
    }
    if (req_id < 0)
        return;
    mtp_active_ = std::move(it->second);
    mtp_pool_.binds.erase(it);
    mtp_active_.req = req_id;
    imp::mtp_select_slot(*mtp_ws_storage_, mtp_active_.slot);
}

int MtpDrafter::acquire_slot(const Request& req, int offset) {
    if (mtp_ws_storage_ == nullptr)
        return -1;
    auto* ws = mtp_ws_storage_.get();
    const int n_slots = std::max(1, ws->n_kv_slots);
    if (!mtp_pool_.initialized) {
        mtp_pool_.free_slots.clear();
        for (int s = 0; s < n_slots; ++s)  // slot 0 is committed: the first chat commits no second one
            mtp_pool_.free_slots.push_back(s);
        mtp_pool_.slot_history.assign(static_cast<size_t>(n_slots), {});
        mtp_pool_.slot_used.assign(static_cast<size_t>(n_slots), 0);
        // The active binding (if any) holds its slot.
        if (mtp_active_.req >= 0)
            mtp_pool_.free_slots.erase(std::remove(mtp_pool_.free_slots.begin(), mtp_pool_.free_slots.end(),
                                                   ws->cur_slot),
                                       mtp_pool_.free_slots.end());
        mtp_pool_.initialized = true;
    }
    const int held = (mtp_active_.req >= 0 ? 1 : 0) + static_cast<int>(mtp_pool_.binds.size());
    if (mtp_pool_.free_slots.empty() || held >= mtp_pool_.bind_cap) {
        // Every binding place is taken: evict a parked binding (with one slot
        // this is what the single workspace always did to the previous request).
        if (mtp_pool_.binds.empty())
            return -1;
        auto it = mtp_pool_.binds.begin();
        mtp_pool_.slot_history[static_cast<size_t>(it->second.slot)] = std::move(it->second.history);
        mtp_pool_.free_slots.push_back(it->second.slot);
        mtp_pool_.binds.erase(it);
    }
    std::vector<MtpSlotCand> cands;
    cands.reserve(mtp_pool_.free_slots.size());
    for (const int s : mtp_pool_.free_slots)
        cands.push_back({.pos = s == ws->cur_slot ? ws->mtp_pos : ws->slot_pos[static_cast<size_t>(s)],
                         .history = &mtp_pool_.slot_history[static_cast<size_t>(s)],
                         .last_use = mtp_pool_.slot_used[static_cast<size_t>(s)]});
    const int pick = mtp_pick_slot(cands, req.input_tokens, offset);
    if (pick < 0)
        return -1;
    const int slot = mtp_pool_.free_slots[static_cast<size_t>(pick)];
    mtp_pool_.free_slots.erase(mtp_pool_.free_slots.begin() + pick);
    mtp_pool_.slot_used[static_cast<size_t>(slot)] = ++mtp_pool_.use_clock;
    return slot;
}

void MtpDrafter::forget_slots() {
    if (mtp_active_.req < 0 && mtp_pool_.binds.empty())
        mtp_pool_.initialized = false;
}

void MtpDrafter::release(int req_id) {
    alt_probe_log(/*force=*/true);  // diagnostics.mtp_alt_probe: the counters at each request end
    if (req_id < 0 || mtp_ws_storage_ == nullptr)
        return;
    if (mtp_active_.req == req_id) {
        mtp_active_.stale_logged = true;  // a finished request is not "drafting off"
        unbind("request finished");
        return;
    }
    auto it = mtp_pool_.binds.find(req_id);
    if (it == mtp_pool_.binds.end())
        return;
    if (it->second.slot >= 0 && it->second.slot < static_cast<int>(mtp_pool_.slot_history.size())) {
        mtp_pool_.slot_history[static_cast<size_t>(it->second.slot)] = std::move(it->second.history);
        mtp_pool_.free_slots.push_back(it->second.slot);
    }
    mtp_pool_.binds.erase(it);
}

bool MtpDrafter::feed_wanted(const Request& req) const {
    return mtp_binds_request({.mtp_armed = enabled() && mtp_ws_storage_ != nullptr,
                              .constrained = SpecDecoder::constrained_refused(req, *svc_.rc.speculative),
                              .sampling_refused = spec_sampling_refusal(svc_, req) != nullptr});
}

bool MtpDrafter::holds_eager(const Request& req) const {
    return enabled() && mtp_bound(mtp_active_, mtp_pool_, req.id);
}

bool MtpDrafter::takes_prompt(const Request& req, int prompts_this_step, int bound_cap) const {
    if (mtp_ws_storage_ == nullptr || !feed_wanted(req))
        return false;
    return mtp_prompt_takes_head(mtp_bound(mtp_active_, mtp_pool_, req.id),
                                 mtp_slot_available(mtp_active_, mtp_pool_, mtp_pool_.bind_cap, req.id),
                                 prompts_this_step, bound_cap);
}

// A lone step whose head cache is behind can never draft: unbind, so the request leaves the eager path.
void MtpDrafter::unbind_if_behind(int req_id, int cur_pos) {
    const auto* ws = mtp_ws_storage_.get();
    if (ws != nullptr && mtp_active_.req == req_id && mtp_cache_behind(ws->mtp_pos, cur_pos))
        unbind("head cache behind the context after batched decode");
}

MtpRequestState MtpDrafter::request_state(const Request& req) const {
    MtpRequestState s;
    s.requested_k = req.spec_mtp_k;
    s.armed_k = mtp_k_;
    // "present" covers the head this process declined to upload: that is what
    // the concurrency decline looks like from a request's side, and telling it
    // apart from a checkpoint with no head is the whole point of the reason.
    s.head_present = svc_.model && (svc_.model->mtp_ || svc_.model->mtp_head_available_unloaded_);
    s.head_loaded = svc_.model && svc_.model->mtp_ && svc_.model->mtp_->loaded;
    s.forced_off = req.spec_override == 0;
    return s;
}

int MtpDrafter::request_k(const Request& req) const { return mtp_resolve_request(request_state(req)).k; }

int MtpDrafter::chain_k(const Request& req) const {
    const int req_k = request_k(req);
    return req_k <= 0 ? 0 : std::min(chain_k(), req_k);
}

// NaN-logits guard: the drafts before the first id outside the vocabulary.
static std::vector<int32_t> mtp_valid_prefix(std::span<const int32_t> h, int vocab_size) {
    const auto bad = std::ranges::find_if(h, [&](int32_t t) { return t < 0 || t >= vocab_size; });
    return {h.begin(), bad};
}

void MtpDrafter::set_pending(std::vector<int32_t>&& chain) {
    mtp_active_.pending = std::move(chain);
    mtp_pool_.pending_prediction = mtp_active_.pending[0];  // legacy accuracy counter
}

void MtpDrafter::land_chain() {
    const int n = std::exchange(chain_rb_.n, 0);
    if (n == 0)
        return;
    std::vector<int32_t> chain;
    if (cudaEventSynchronize(chain_rb_.done) == cudaSuccess)
        chain = mtp_valid_prefix({chain_rb_.h.as<int32_t>(), static_cast<size_t>(n)},
                                 svc_.model->config_.vocab_size);
    if (chain.empty())
        unbind("verify feed failed (no valid draft)");
    else
        set_pending(std::move(chain));
}

std::vector<int32_t> MtpDrafter::take_draft(const Request& req) {
    land_chain();
    if (mtp_bound(mtp_active_, mtp_pool_, req.id))
        activate(req.id);
    if (mtp_active_.req != req.id || mtp_active_.pending.empty())
        return {};
    // Drafted for a different context (an async-loop burst or eager steps
    // advanced the request without refreshing the chain): not usable.
    if (mtp_active_.draft_ctx != req.context_len())
        return {};
    return mtp_active_.pending;
}

// Feed the head the POST-final-norm hidden
// (upstream vLLM/HF taps the target's post-norm hidden; imp's executor
// hidden_ is pre-norm). Covers every fed pair, not just the chain input.
// Not on an hc head (Qwen4Exp): its h_prev is the multi_hidden stream, fed un-normed (V:302-308).
// rows: in = the executor rows, out = the rows to feed; false = the scratch is too small.
static bool mtp_feed_post_norm(MtpDraftWorkspace& ws, Model& model, const void*& rows, int n_pairs,
                               cudaStream_t stream) {
    if (ws.hc_count != 0)
        return true;
    // ws.d_prenorm_rows is sized once at enable time (executor's token cap,
    // bounding every prefill feed); a feed past it fails, and the caller
    // unbinds drafting for the request.
    if (!ws.d_prenorm_rows || n_pairs > ws.prenorm_rows_cap) {
        IMP_LOG_WARN("mtp-spec: feed of %d rows exceeds the post-norm scratch (%d rows)", n_pairs,
                     ws.prenorm_rows_cap);
        return false;
    }
    int64_t shape[2] = {n_pairs, model.config_.d_model};
    Tensor in_v(const_cast<void*>(rows), QType::F16, 2, shape, true);
    Tensor out_v(ws.d_prenorm_rows, QType::F16, 2, shape, true);
    imp::rmsnorm(in_v, model.output_norm(), out_v, model.config_.rms_norm_eps, stream,
                 model.config_.norm_weight_offset);
    rows = ws.d_prenorm_rows;
    return true;
}

// Feed n_pairs (token, hidden-row) pairs into the MTP KV cache, then
// (optionally) chain-draft mtp_k_ tokens. Only the final pair of a
// chaining feed needs logits/argmax: lm_head GEMV dominates per-pair cost (~1 GiB read on Qwen3.6's 248k
// vocab).
bool MtpDrafter::feed_pairs(const int32_t* tokens, const void* d_hidden_rows, int n_pairs, bool chain_after,
                            bool defer) {
    auto* ws = mtp_ws_storage_.get();
    if (ws == nullptr || n_pairs <= 0)
        return false;
    const int hidden_dim = svc_.model->config_.d_model;
    const int vocab_size = svc_.model->config_.vocab_size;
    const int K = chain_k();
    // The head KV is a ring of max_seq_len rows (speculative.mtp_kv_window): any position fits, a query
    // attends the last max_seq_len of them.
    if (ws->max_seq_len <= 0)
        return false;

    // Device-side chain (imp::mtp_device_chain_ok): each step's argmax feeds
    // the next step's embedding lookup on device. One D2H+sync drains the whole chain instead of K host
    // round-trips.
    const bool device_chain = chain_after && imp::mtp_device_chain_ok(*ws) && K <= imp::kMtpMaxChainK;

    if (!mtp_feed_post_norm(*ws, *svc_.model, d_hidden_rows, n_pairs, svc_.decode_stream))
        return false;
    const char* base = static_cast<const char*>(d_hidden_rows);
    const int row_cols = imp::mtp_h_prev_cols(*ws);  // hc_count x d_model on an hc head
    int pred = -1;
    // Batched feed (dense heads): the per-pair loop reads the whole head's
    // weights once per token, costing prefill throughput badly at scale. The
    // last pair of a chaining feed always stays per-pair (it drafts); below 8 pairs, batch setup costs more
    // launches than it saves. A K/V-only feed (d_hc_feed) is cheaper from one pair on.
    int j0 = 0;
    const int n_feed = chain_after ? n_pairs - 1 : n_pairs;
    if (n_feed >= (ws->d_hc_feed != nullptr ? 1 : 8) && ws->feed_rows_cap > 0) {
        while (j0 < n_feed) {
            const int m = std::min(ws->feed_rows_cap, n_feed - j0);
            const void* rows = base + (static_cast<size_t>(j0) * row_cols * sizeof(__half));
            if (!imp::mtp_feed_batch(tokens + j0, rows, m, *svc_.model->mtp_, svc_.model->tok_emb_, *ws,
                                     hidden_dim, svc_.decode_stream))
                break;  // unsupported head or transient failure, per-pair takes over
            for (int j = j0; j < j0 + m; ++j)
                mtp_active_.history.push_back(tokens[j]);
            j0 += m;
        }
    }
    for (int j = j0; j < n_pairs; ++j) {
        const void* h_j = base + (static_cast<size_t>(j) * row_cols * sizeof(__half));
        const bool last = (j == n_pairs - 1);
        // A feed-only step never reads the top-2 slot (mtp_emit_token returns first).
        if (chain_after && last && device_chain) {
            if (!draft_one(tokens[j], h_j, hidden_dim, vocab_size, nullptr, nullptr,
                           /*d_out_token=*/ws->d_chain_tokens, d_alt_top2_.get()))
                return false;
        } else {
            int* out = (chain_after && last) ? &pred : nullptr;
            if (!draft_one(tokens[j], h_j, hidden_dim, vocab_size, out, nullptr, nullptr, d_alt_top2_.get()))
                return false;
        }
        mtp_active_.history.push_back(tokens[j]);
    }
    if (!chain_after)
        return true;
    return feed_chain(K, device_chain, pred, defer);
}

// Chain: continue on the head's own h_final. The chained KV appends are
// speculative, so roll the cache back after so only real pairs persist.
bool MtpDrafter::feed_chain(int K, bool device_chain, int pred, bool defer) {
    chain_rb_.n = 0;  // an unread earlier chain is superseded
    ++chain_serial_;
    auto* ws = mtp_ws_storage_.get();
    const int hidden_dim = svc_.model->config_.d_model;
    const int vocab_size = svc_.model->config_.vocab_size;
    const int pos_after = ws->mtp_pos;
    std::vector<int32_t> chain;
    chain.reserve(K);
    if (device_chain) {
        cudaStream_t stream = svc_.decode_stream;
        int launched = 1;  // d_chain_tokens[0] came from the last feed pair
        for (int k = 1; k < K; ++k) {
            if (!draft_one(-1, imp::mtp_chain_hidden(*ws), hidden_dim, vocab_size, nullptr,
                           /*d_prev_token=*/ws->d_chain_tokens + k - 1,
                           /*d_out_token=*/ws->d_chain_tokens + k, alt_top2_row(d_alt_top2_.get(), k)))
                break;
            launched++;
        }
        const size_t rb_bytes = static_cast<size_t>(launched) * sizeof(int32_t);
        if (defer && !d_alt_top2_ && chain_rb_.done && chain_rb_.h.bytes() >= rb_bytes &&
            cudaMemcpyAsync(chain_rb_.h.data(), ws->d_chain_tokens, rb_bytes, cudaMemcpyDeviceToHost,
                            stream) == cudaSuccess &&
            cudaEventRecord(chain_rb_.done, stream) == cudaSuccess) {
            ws->mtp_pos = pos_after;
            mtp_active_.pending.clear();
            mtp_active_.draft_ctx = static_cast<int>(mtp_active_.history.size());
            chain_rb_.n = launched;
            return true;
        }
        int32_t h_chain[imp::kMtpMaxChainK];
        if (engine_internal::copy_d2h_sync(h_chain, ws->d_chain_tokens, rb_bytes, stream) != cudaSuccess) {
            ws->mtp_pos = pos_after;
            return false;
        }
        chain = mtp_valid_prefix({h_chain, static_cast<size_t>(launched)}, vocab_size);
        if (chain.empty()) {
            ws->mtp_pos = pos_after;
            return false;
        }
    } else {
        if (pred < 0 || pred >= vocab_size) {
            ws->mtp_pos = pos_after;
            return false;
        }
        chain.push_back(pred);
        int prev = pred;
        for (int k = 1; k < K; ++k) {
            int p = -1;
            if (!draft_one(prev, imp::mtp_chain_hidden(*ws), hidden_dim, vocab_size, &p, nullptr, nullptr,
                           alt_top2_row(d_alt_top2_.get(), k)) ||
                p < 0 || p >= vocab_size)
                break;
            chain.push_back(p);
            prev = p;
        }
    }
    ws->mtp_pos = pos_after;
    mtp_active_.draft_ctx = static_cast<int>(mtp_active_.history.size());
    set_pending(std::move(chain));
    if (d_alt_top2_) {
        const int n = std::min(static_cast<int>(mtp_active_.pending.size()), kAltTop2Rows);
        std::vector<int32_t> h_top2(2 * static_cast<size_t>(n));
        if (engine_internal::copy_d2h_sync(h_top2.data(), d_alt_top2_.get(), h_top2.size() * sizeof(int32_t),
                                           svc_.decode_stream) == cudaSuccess)
            alt_record(mtp_active_, h_top2.data(), n);
    }
    return true;
}

void MtpDrafter::post_verify_update(const Request& req, int emitted, int row0) {
    if (mtp_bound(mtp_active_, mtp_pool_, req.id))
        activate(req.id);
    if (mtp_active_.req != req.id || emitted <= 0)
        return;
    auto* ws = mtp_ws_storage_.get();
    if (ws == nullptr)
        return;
    if (mtp_active_.carry_n > 0) {
        carry_flush(req);  // batched steps before this verify (pairs below p0 only)
        if (mtp_active_.req != req.id)
            return;
    }
    // Sync check: the cache must cover exactly the pre-step context
    // (pos == p0 == context_len - emitted - 1).
    const int p0 = req.context_len() - emitted - 1;
    if (ws->mtp_pos != p0) {
        unbind("desync before verify feed");
        return;
    }
    // Row row0+j of this verify chunk produced emitted token j (row0 = winning
    // candidate's first row in a multi-candidate chunk, 0 linear): pairs are
    // exactly (emitted_j, h_row_{row0+j}). Must run before the hybrid partial-accept re-forward overwrites
    // the hidden buffer.
    Tensor h = svc_.executor->view_mtp_hidden(row0 + emitted);
    if (h.data == nullptr) {
        unbind("no hidden view after verify");
        return;
    }
    const void* rows = static_cast<const char*>(h.data) +
                       (static_cast<size_t>(row0) * imp::mtp_h_prev_cols(*ws) * sizeof(__half));
    const int32_t* toks = req.output_tokens.data() + req.output_tokens.size() - emitted;
    // The host finishes the step while the head drafts: take_draft waits, not this feed.
    if (!feed_pairs(toks, rows, emitted, /*chain_after=*/req.status == RequestStatus::DECODING,
                    /*defer=*/true))
        unbind("verify feed failed (kv cap or forward error)");
}

// Bind req's first prefill chunk (at `offset`) to a head KV slot, resuming over the longest common
// prefix of the slot's fed history and this prompt (multi-turn agent loops re-send the prior turn
// verbatim, so the cache carries over). A resume past every slot's rows starts the head at `offset`
// with no head rows below it. Returns false when req drafts nothing; no slot's history is touched.
bool MtpDrafter::bind_prompt(const Request& req, int offset) {
    auto* ws = mtp_ws_storage_.get();
    const auto& in = req.input_tokens;
    if (!mtp_slot_available(mtp_active_, mtp_pool_, mtp_pool_.bind_cap, req.id))
        return false;  // another request holds the head
    const int slot = acquire_slot(req, offset);
    if (slot < 0) {
        // No slot covers the prefix-cache resume (or none is free): draft nothing, wipe no history.
        if (mtp_pool_.declined_req != req.id && offset > 0)
            IMP_LOG_INFO(
                "mtp-spec: no head cache covers req %d's prefix-cache resume at %d (no slot history "
                "reaches it)",
                req.id, offset);
        mtp_pool_.declined_req = req.id;
        return false;
    }
    activate(-1);
    imp::mtp_select_slot(*ws, slot);
    mtp_active_.history = mtp_pool_.slot_history[static_cast<size_t>(slot)];
    size_t L = 0;
    while (L < mtp_active_.history.size() && L < in.size() && mtp_active_.history[L] == in[L])
        ++L;
    const int fed_pairs = std::min(ws->mtp_pos, std::max(0, static_cast<int>(L) - 1));
    const int keep_pairs = imp::mtp_resume_pairs(offset, fed_pairs);
    // The head KV ring: a resume behind every row the slot still holds keeps nothing (restart below).
    auto& hi_bound = ws->slot_hi_bound[static_cast<size_t>(slot)];
    hi_bound = std::max(hi_bound, imp::mtp_slot_hi_bound(ws->mtp_pos, mtp_k_));
    const bool ring_lost = imp::mtp_ring_resume_lost(hi_bound, keep_pairs, ws->max_seq_len);
    if (ring_lost && keep_pairs > 0)
        IMP_LOG_INFO(
            "mtp-spec: req %d resumes slot %d at %d, behind its head KV ring (%d rows, written to %d)",
            req.id, slot, keep_pairs, ws->max_seq_len, ws->mtp_pos);
    ws->mtp_pos = ring_lost ? 0 : std::min(ws->mtp_pos, keep_pairs);
    if (mtp_active_.history.size() > static_cast<size_t>(ws->mtp_pos) + 1)
        mtp_active_.history.resize(static_cast<size_t>(ws->mtp_pos) + 1);
    if (!ring_lost && keep_pairs > fed_pairs) {
        ws->mtp_pos = keep_pairs;
        mtp_active_.history.assign(in.begin(), in.begin() + std::min<size_t>(in.size(), keep_pairs + 1));
    }
    mtp_active_.req = req.id;
    mtp_active_.stale_logged = false;
    mtp_active_.pending.clear();
    chain_rb_.n = 0;
    mtp_active_.draft_ctx = -1;
    mtp_active_.alt_ctx = -1;
    mtp_active_.econ_verifies = 0;
    mtp_active_.econ_emitted = 0;
    mtp_active_.econ_rows = 0;
    mtp_active_.econ_batched = 0;
    mtp_active_.k_live = mtp_k_;
    mtp_active_.carry_n = 0;
    if (imp::mtp_bind_has_gap(offset, keep_pairs, ring_lost)) {
        if (!imp::mtp_kv_hi_floor(*ws, slot, offset, svc_.decode_stream)) {
            unbind("head KV ring floor failed");
            return false;
        }
        IMP_LOG_INFO("mtp-spec: req %d binds slot %d from %d, no head rows below it (its history: %d)",
                     req.id, slot, offset, fed_pairs);
        ws->mtp_pos = offset;
        mtp_active_.history.assign(in.begin(), in.begin() + std::min<size_t>(in.size(), offset + 1));
        return true;
    }
    if (!mtp_active_.history.empty() && ws->mtp_pos > 0)
        return true;
    // Nothing usable carried over, restart the cache. Pair 0 needs
    // h_0, so the prompt must actually be forwarded from position 0.
    ws->mtp_pos = 0;
    mtp_active_.history.clear();
    if (!imp::mtp_kv_hi_reset(*ws, slot, svc_.decode_stream)) {
        unbind("head KV ring reset failed");
        return false;
    }
    if (offset == 0 && !in.empty()) {
        mtp_active_.history.push_back(in[0]);
        return true;
    }
    unbind("prefix-cache gap without matching MTP history");
    return false;
}

void MtpDrafter::prefill_feed_chunk(const Request& req, int offset, int chunk_len, int next_token) {
    if (!feed_wanted(req))
        return;
    if (!svc_.model || !svc_.model->mtp_ || !svc_.model->mtp_->loaded)
        return;
    if (chunk_len <= 0)
        return;
    auto* ws = mtp_ws_storage_.get();
    const auto& in = req.input_tokens;

    // A later chunk of a parked request only swaps its binding back in.
    if (mtp_active_.req != req.id && mtp_bound(mtp_active_, mtp_pool_, req.id))
        activate(req.id);
    else if (mtp_active_.req != req.id && !bind_prompt(req, offset))
        return;

    // Pair i consumes h_i; this chunk holds h_i for i in [offset,
    // offset+chunk_len). Resume at the cache position.
    const int start = ws->mtp_pos;
    const int end = offset + chunk_len;
    if (start < offset) {
        unbind("hidden gap before chunk");
        return;
    }
    if (start >= end)
        return;  // chunk fully covered by the resumed cache

    std::vector<int32_t> toks;
    toks.reserve(end - start);
    for (int i = start; i < end; ++i) {
        if (i + 1 < static_cast<int>(in.size()))
            toks.push_back(in[i + 1]);
        else if (next_token >= 0)
            toks.push_back(next_token);  // final pair of the last chunk
        else
            break;  // unreachable for non-last chunks (end < input size)
    }
    if (toks.empty())
        return;

    Tensor h = svc_.executor->view_mtp_hidden(chunk_len);
    if (h.data == nullptr) {
        unbind("no hidden view during prefill");
        return;
    }
    const char* rows = static_cast<const char*>(h.data) +
                       (static_cast<size_t>(start - offset) * imp::mtp_h_prev_cols(*ws) * sizeof(__half));
    const bool last_chunk = next_token >= 0;
    if (!feed_pairs(toks.data(), rows, static_cast<int>(toks.size()),
                    /*chain_after=*/last_chunk, /*defer=*/true))
        unbind("prefill feed failed (kv cap or forward error)");
}

void MtpDrafter::accuracy_reset() noexcept {
    mtp_accuracy_ = {};
    mtp_pool_.pending_prediction = -1;
    mtp_pending_chain_.clear();
    mtp_chain_accept_.clear();
    mtp_active_.req = -1;
    mtp_active_.history.clear();
    mtp_active_.pending.clear();
    chain_rb_.n = 0;
    mtp_active_.draft_ctx = -1;
    mtp_active_.econ_verifies = 0;
    mtp_active_.econ_emitted = 0;
    mtp_active_.econ_rows = 0;
    mtp_active_.econ_batched = 0;
    mtp_active_.k_live = mtp_k_;
    mtp_active_.carry_n = 0;
    mtp_pool_.binds.clear();
    mtp_pool_.free_slots.clear();
    mtp_pool_.slot_history.clear();
    mtp_pool_.initialized = false;
    if (mtp_ws_storage_) {
        auto* ws = mtp_ws_storage_.get();
        imp::mtp_kv_reset(*ws);
        if (!imp::mtp_kv_hi_reset(*ws, -1, svc_.decode_stream))
            IMP_LOG_WARN("mtp_accuracy_reset: head KV ring reset failed");
        imp::mtp_select_slot(*ws, 0);
    }
}
const imp::NvFP4QuantResult* MtpDrafter::draft_lm_head_nvfp4(imp::NvFP4QuantResult& view) const {
    return svc_.rc.speculative->mtp_nvfp4_head && svc_.executor &&
                   svc_.executor->quant_pipeline().lm_head_nvfp4_view(view)
               ? &view
               : nullptr;
}

bool MtpDrafter::draft_one(int prev_token_id, const void* d_h_prev, int hidden_dim, int vocab_size,
                           int* out_token_id, const int32_t* d_prev_token, int32_t* d_out_token,
                           int32_t* d_top2) {
    if (mtp_ws_storage_ == nullptr) {
        IMP_LOG_ERROR("mtp_draft_one: spec-decode not enabled");
        return false;
    }
    if (!svc_.model || !svc_.model->mtp_ || !svc_.model->mtp_->loaded) {
        IMP_LOG_ERROR("mtp_draft_one: MTP head not loaded");
        return false;
    }
    auto* ws = mtp_ws_storage_.get();
    // Chain lm_head via the NVFP4 decode cache when available: full-vocab FP16
    // GEMV is the dominant per-draft cost (#847 lever 3). Draft-only precision
    // (verify stays lossless); without a cache entry: the FP8 head, a dp4a GEMV on a GGUF head, else FP16
    // GEMV.
    imp::NvFP4QuantResult lm_nvfp4;
    const imp::NvFP4QuantResult* lm_nvfp4_p = draft_lm_head_nvfp4(lm_nvfp4);
    if (lm_nvfp4_p != nullptr) {
        static LogOnce logged;  // once-per-model-load path attribution
        if (logged.first()) {
            IMP_LOG_INFO("MTP chain lm_head: NVFP4 decode-cache view engaged (N=%lld K=%lld)",
                         static_cast<long long>(lm_nvfp4.N), static_cast<long long>(lm_nvfp4.K));
        }
    }
    const void* lm_fp8 = nullptr;
    const float* lm_fp8_scales = nullptr;
    // An NVFP4 view wins over the FP8 head for drafts (draft-only precision, verification reads FP8).
    if (svc_.executor && lm_nvfp4_p == nullptr)
        (void)svc_.executor->gemm_router().lm_head_fp8_view(
            lm_fp8,
            lm_fp8_scales);  // false: no FP8 head, pointers stay null
    return imp::mtp_draft_step({.prev_token_id = prev_token_id,
                                .d_h_prev = d_h_prev,
                                .mtp = &*svc_.model->mtp_,
                                .main_tok_emb = &svc_.model->tok_emb_,
                                .main_lm_head = &svc_.model->out_proj_,
                                .ws = ws,
                                .hidden_dim = hidden_dim,
                                .vocab_size = vocab_size,
                                .out_token_id = out_token_id,
                                .stream = svc_.decode_stream,
                                .lm_head_nvfp4 = lm_nvfp4_p,
                                .d_prev_token = d_prev_token,
                                .d_out_token = d_out_token,
                                .lm_head_fp8 = lm_fp8,
                                .lm_head_fp8_scales = lm_fp8_scales,
                                .d_top2 = d_top2});
}

}  // namespace imp
