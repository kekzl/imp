// Banned phrases (roadmap row 118): every append re-decodes the new token into the request's text;
// a completed phrase rewinds output_tokens and the KV to the token the phrase starts in and bans
// that token at that position. Position 0 resamples from the prefill's saved logits instead of a
// second forward over the prompt's last token. Hybrids restore a recurrent slab saved after the
// prefill or every kPhraseSnapEvery tokens and re-forward the kept tokens after it. Inkling does the same
// with its slot's conv state (B-111 S6), or its own grid checkpoint when that is closer. The decode
// pipeline drain and the penalty-history resync before a rewind are Engine::phrase_after_append_.

#include "runtime/stop/stop_and_snapshot.h"
#include "runtime/engine_internal.h"
#include "runtime/phrase_ban.h"
#include "runtime/phrase_regex.h"
#include "runtime/request.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "exec/inference_state.h"
#include "exec/inkling_forward.h"
#include "memory/kv_cache_manager.h"
#include "memory/ssm_state.h"
#include "model/model.h"
#include "model/tokenizer.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace imp {

namespace {

// logit_bias for output position pos: the request's own entries plus the bans recorded there.
void phrase_bias_at(Request& req, size_t pos) {
    const PhraseBanState& s = *req.phrase;
    req.logit_bias = s.user_bias;
    for (const auto& [p, id] : s.bans)
        if (p == static_cast<int>(pos))
            req.logit_bias.emplace_back(id, -1e30f);
}

// The request's Inkling slot: its conv state is the recurrent state a rewind restores. null = not Inkling.
InklingForward* inkling_slot_of(const GraphExecutor* ex, int req_id) {
    InklingRuntime* rt = ex ? ex->inkling_runtime() : nullptr;
    const int s = rt ? rt->table.find(req_id) : -1;
    return s >= 0 ? rt->slots[static_cast<size_t>(s)].get() : nullptr;
}

PhraseRestore inkling_restore_for(const PhraseBanState& s, const InklingForward& f, int n_in, size_t pos) {
    return phrase_pick_restore(
        s.snap_consumed, pos, n_in, InklingForward::kGrid, [&](int c) { return f.reaches(n_in + c); },
        [&](int c) { return f.checkpoints().state(n_in + c) != nullptr; });
}

// The state a rewind to pos restores: output tokens folded in and where it lives (a slab, or Inkling's own
// checkpoint). Hybrids take the latest slab at or before pos - 1, slot 0 always holds 0.
struct PhraseSource {
    int consumed = -1;
    const void* src = nullptr;
};
PhraseSource phrase_source(const PhraseBanState& s, const InklingForward* ink,
                           const std::array<VramOwned<uint8_t>, kPhraseSnapSlots>& slabs, int n_in,
                           size_t pos, int req_id) {
    const PhraseRestore r = ink ? inkling_restore_for(s, *ink, n_in, pos) : PhraseRestore{};
    const int slot = ink ? r.slot : pos > 0 ? std::max(phrase_pick_snapshot(s.snap_consumed, pos), 0) : 0;
    const int consumed = ink ? r.consumed : s.snap_consumed[static_cast<size_t>(slot)];
    if (consumed < 0)  // Inkling: phrase_after_append_ let the phrase through instead
        throw std::runtime_error("phrase ban: req " + std::to_string(req_id) + " has no state to rewind to");
    return {consumed, slot >= 0 ? static_cast<const void*>(slabs[static_cast<size_t>(slot)].get())
                                : ink->checkpoints().state(n_in + consumed)};
}

}  // namespace

// Hybrids: per request, the recurrent slabs of PhraseBanState::snap_consumed and the logprobs and
// lens of the tokens a rewind replays.
struct StopAndSnapshot::PhraseRecurrent {
    std::array<VramOwned<uint8_t>, kPhraseSnapSlots> slab;
    std::vector<TokenLogprobInfo> replay_lp;
    std::vector<std::vector<LogitLensLayer>> replay_lens;
};

void StopAndSnapshot::PhraseRecurrentFree::operator()(PhraseRecurrent* p) const { delete p; }

StopAndSnapshot::PhraseRecurrent& StopAndSnapshot::phrase_rec_of_(int req_id) {
    auto& p = phrase_rec_[req_id];
    if (!p)
        p.reset(new PhraseRecurrent());
    return *p;
}

void StopAndSnapshot::phrase_release(int req_id) {
    if (!phrase_rec_.contains(req_id))
        return;
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(svc_.decode_stream));  // a snapshot copy may still be queued
    phrase_rec_.erase(req_id);
}

size_t Request::deliverable_tokens() const {
    if (!phrase || status == RequestStatus::FINISHED || status == RequestStatus::CANCELLED)
        return output_tokens.size();
    return std::min(phrase->safe, output_tokens.size());
}

void StopAndSnapshot::phrase_ban_init(Request& req) const {
    if (!req.phrase)
        return;
    if (!svc_.caps.phrase_ban) {  // the server answers 400 first; direct API users get no ban
        IMP_LOG_WARN("phrase ban: req %d dropped, the loaded forward cannot rewind", req.id);
        req.phrase.reset();
        return;
    }
    PhraseBanState& s = *req.phrase;
    s.user_bias = req.logit_bias;
    s.max_len = 0;
    for (const auto& p : s.phrases)
        s.max_len = std::max(s.max_len, p.size());
    if (!s.regex.empty())  // a pattern match may be as long as the whole window
        s.max_len = kMaxBannedPhraseBytes;
    s.in_think0 = req.in_think_block;
    s.think_exit0 = req.think_exit_idx;
    s.content_after0 = req.content_after_think;
    s.think_tail0 = req.think_text_tail;
}

void StopAndSnapshot::phrase_save_logits(Request& req, const Tensor& logits, cudaStream_t stream) {
    if (!req.phrase || logits.data == nullptr)
        return;
    const auto v = static_cast<size_t>(logits.shape[logits.ndim - 1]);
    req.phrase->first_logits.resize(v);
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(req.phrase->first_logits.data(), logits.data, v * sizeof(float),
                                       cudaMemcpyDeviceToHost, stream));
    if (svc_.ssm_state || inkling_slot_of(svc_.executor.get(), req.id))
        phrase_snapshot_(req, 0, 0, stream);  // the prefill's final state, no output token in it yet
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
}

// Copies the request's recurrent slab into slab `slot`, recorded as holding `consumed` output tokens.
// Slot 0 failing to allocate drops the ban: no rewind could restore a state.
void StopAndSnapshot::phrase_snapshot_(Request& req, int slot, int consumed, cudaStream_t stream) {
    PhraseRecurrent& rec = phrase_rec_of_(req.id);
    auto& slab = rec.slab[static_cast<size_t>(slot)];
    InklingForward* ink = svc_.ssm_state ? nullptr : inkling_slot_of(svc_.executor.get(), req.id);
    const size_t bytes = svc_.ssm_state ? svc_.ssm_state->per_seq_bytes() : ink ? ink->conv_state_bytes() : 0;
    // Inkling: the slot must stand at the state's position (no step of this request in flight).
    const bool at = !ink || ink->position() == static_cast<int>(req.input_tokens.size()) + consumed;
    if (slab.count() < bytes && at)
        slab = VramOwned<uint8_t>(svc_.vram, bytes, "phrase_ban_recurrent");
    if (!slab || bytes == 0 || !at) {
        IMP_LOG_WARN("phrase ban: req %d, no %.1f MiB recurrent snapshot after %d tokens%s", req.id,
                     static_cast<double>(bytes) / (1024.0 * 1024.0), consumed,
                     slot == 0 ? ", ban dropped" : "");
        req.phrase->snap_consumed[static_cast<size_t>(slot)] = -1;
        if (slot == 0) {
            phrase_rec_.erase(req.id);
            req.phrase.reset();
        }
        return;
    }
    if (ink)
        ink->conv_snapshot(reinterpret_cast<float*>(slab.get()), stream);
    else
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(slab.get(), svc_.ssm_state->seq_base(decode_slot(req.id)), bytes,
                                           cudaMemcpyDeviceToDevice, stream));
    req.phrase->snap_consumed[static_cast<size_t>(slot)] = consumed;
}

int32_t StopAndSnapshot::phrase_first_token(Request& req, int32_t token, cudaStream_t stream, bool resample) {
    if (!req.phrase)
        return token;
    PhraseBanState& s = *req.phrase;
    Tokenizer* tok = svc_.model->tokenizer();
    const auto v = static_cast<int>(s.first_logits.size());
    std::string text = tok->decode_token(token);
    // resample: the caller already banned `token` at position 0 (a phrase that starts there).
    for (bool redo = resample; v > 0 && (redo || (s.rewinds < kMaxPhraseRewinds && phrase_hit(s, text, 0)));
         redo = false) {
        if (!redo) {
            s.bans.emplace_back(0, token);
            s.rewinds++;
        }
        // Resample position 0 from the saved prefill logits with this position's bans.
        if (phrase_scratch_.count() < s.first_logits.size())
            phrase_scratch_ = VramOwned<float>(svc_.vram, s.first_logits.size(), "phrase_ban_logits");
        if (!phrase_scratch_)
            break;
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(phrase_scratch_.get(), s.first_logits.data(), v * sizeof(float),
                                           cudaMemcpyHostToDevice, stream));
        phrase_bias_at(req, 0);
        InferenceState st;
        fill_sampling_params(req, st);
        upload_penalties(req, st, stream);
        const int64_t shape[2] = {1, v};
        const Tensor lg(phrase_scratch_.get(), QType::F32, 2, shape, true);
        token = svc_.executor->sampler().sample_from_logits(lg, st, stream)[0];
        text = tok->decode_token(token);
        const size_t pos = req.output_tokens.size();  // 0: the token is pushed by the caller
        if (req.logprobs) {
            svc_.executor->sampler().ensure_logits_pinned(v);
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(svc_.executor->sampler().h_logits_pinned(),
                                               phrase_scratch_.get(), v * sizeof(float),
                                               cudaMemcpyDeviceToHost, stream));
            IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
            auto info = engine_internal::build_logprob_info(svc_.executor->sampler().h_logits_pinned(), v,
                                                            token, req.top_logprobs, tok);
            if (req.output_logprobs.size() > pos)
                req.output_logprobs[pos] = std::move(info);
            else
                req.output_logprobs.push_back(std::move(info));
        }
        if (req.logit_lens > 0) {  // the lens read the forward of the token it replaced
            if (req.output_lens.size() > pos)
                req.output_lens[pos].clear();
            else
                req.output_lens.emplace_back();
        }
    }
    s.text = text;
    s.tok_end.assign(1, static_cast<uint32_t>(text.size()));
    s.safe = std::max(s.safe, phrase_safe_tokens(s.tok_end, s.text.size(), s.max_len));
    phrase_bias_at(req, 1);
    return token;
}

std::optional<size_t> StopAndSnapshot::phrase_after_append(Request& req, cudaStream_t stream) {
    if (!req.phrase)
        return std::nullopt;
    PhraseBanState& s = *req.phrase;
    const size_t prev = s.text.size();
    s.text += svc_.model->tokenizer()->decode_token(req.output_tokens.back());
    s.tok_end.push_back(static_cast<uint32_t>(s.text.size()));
    const size_t n_out = req.output_tokens.size();
    const InklingForward* ink = svc_.ssm_state ? nullptr : inkling_slot_of(svc_.executor.get(), req.id);
    if ((svc_.ssm_state || ink) && n_out > 1 &&
        (n_out - 1) % kPhraseSnapEvery == 0)  // the forward just run read n_out - 1
        phrase_snapshot_(req, phrase_snapshot_slot(s.snap_consumed), static_cast<int>(n_out - 1), stream);
    if (s.replaying()) {  // a kept token re-forwarded: its original logprobs and lens, no new match
        auto& rec = phrase_rec_of_(req.id);
        if (s.replay_at < rec.replay_lp.size() && req.output_logprobs.size() == n_out)
            req.output_logprobs.back() = std::move(rec.replay_lp[s.replay_at]);
        if (s.replay_at < rec.replay_lens.size() && req.output_lens.size() == n_out)
            req.output_lens.back() = std::move(rec.replay_lens[s.replay_at]);
        if (++s.replay_at == s.replay.size()) {
            s.replay.clear();
            s.replay_at = 0;
            rec.replay_lp.clear();
            rec.replay_lens.clear();
        }
        phrase_bias_at(req, n_out);
        return std::nullopt;
    }
    const auto hit = s.rewinds < kMaxPhraseRewinds ? phrase_hit(s, s.text, prev) : std::optional<size_t>{};
    const size_t pos = hit ? phrase_token_at(s.tok_end, *hit) : 0;
    const int n_in = static_cast<int>(req.input_tokens.size());
    // Inkling: no slab or own checkpoint its rings still reach lets the phrase through.
    const bool stuck = hit && pos >= s.safe && ink && inkling_restore_for(s, *ink, n_in, pos).consumed < 0;
    if (stuck)
        IMP_LOG_WARN("phrase ban: req %d, no Inkling state reaches token %zu, phrase let through", req.id,
                     pos);
    if (!hit || pos < s.safe || stuck) {  // a delivered token is never taken back
        s.safe = std::max(s.safe, phrase_safe_tokens(s.tok_end, s.text.size(), s.max_len));
        phrase_bias_at(req, req.output_tokens.size());
        return std::nullopt;
    }
    IMP_LOG_DEBUG("phrase ban: req %d rewinds %zu -> %zu tokens (ban id %d at %zu)", req.id,
                  req.output_tokens.size(), pos, req.output_tokens[pos], pos);
    s.bans.emplace_back(static_cast<int>(pos), req.output_tokens[pos]);
    s.rewinds++;
    return pos;
}

void StopAndSnapshot::phrase_rewind(Request& req, size_t pos, cudaStream_t stream) {
    PhraseBanState& s = *req.phrase;
    // Hybrids and Inkling: the recurrent state cannot step back, so restore the latest slab at or before
    // pos - 1 and re-forward the kept tokens after it (replay) before sampling pos.
    size_t keep = pos;
    const int n_in = static_cast<int>(req.input_tokens.size());
    InklingForward* ink = svc_.ssm_state ? nullptr : inkling_slot_of(svc_.executor.get(), req.id);
    if (svc_.ssm_state || ink) {
        auto& rec = phrase_rec_of_(req.id);
        const PhraseSource from = phrase_source(s, ink, rec.slab, n_in, pos, req.id);
        const int consumed = from.consumed;
        keep = pos > 0 ? static_cast<size_t>(consumed) + 1 : 0;
        s.replay.assign(req.output_tokens.begin() + static_cast<std::ptrdiff_t>(keep),
                        req.output_tokens.begin() + static_cast<std::ptrdiff_t>(pos));
        s.replay_at = 0;
        rec.replay_lp.clear();
        rec.replay_lens.clear();
        for (size_t i = keep; i < pos && i < req.output_logprobs.size(); i++)
            rec.replay_lp.push_back(std::move(req.output_logprobs[i]));
        for (size_t i = keep; i < pos && i < req.output_lens.size(); i++)
            rec.replay_lens.push_back(std::move(req.output_lens[i]));
        for (auto& c : s.snap_consumed)  // a slab past pos folded tokens that are gone
            if (c > static_cast<int>(pos))
                c = -1;
        if (!ink)
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(svc_.ssm_state->seq_base(decode_slot(req.id)), from.src,
                                               svc_.ssm_state->per_seq_bytes(), cudaMemcpyDeviceToDevice,
                                               stream));
        else if (!ink->seek(n_in + consumed, static_cast<const float*>(from.src), stream))
            throw std::runtime_error("phrase ban: req " + std::to_string(req.id) +
                                     ", Inkling slot cannot seek to " + std::to_string(n_in + consumed));
        IMP_LOG_DEBUG("phrase ban: req %d restores the slab after %d tokens, replays %zu", req.id, consumed,
                      s.replay.size());
    }
    req.output_tokens.resize(keep);
    if (req.output_logprobs.size() > keep)
        req.output_logprobs.resize(keep);
    if (req.output_lens.size() > keep)
        req.output_lens.resize(keep);
    if (req.output_sae.size() > keep)
        req.output_sae.resize(keep);
    s.text.resize(keep > 0 ? s.tok_end[keep - 1] : 0);
    s.tok_end.resize(keep);
    // Think state: back to its add_request seed, replayed over the kept tokens.
    req.in_think_block = s.in_think0;
    req.think_exit_idx = s.think_exit0;
    req.content_after_think = s.content_after0;
    req.think_text_tail = s.think_tail0;
    req.harmony_force_idx = -1;
    req.pipe_inflight_force = -1;
    std::vector<int32_t> kept = std::move(req.output_tokens);
    req.output_tokens.clear();
    for (const int32_t t : kept) {
        req.output_tokens.push_back(t);
        track_think_state(req, t);
        (void)should_stop(req, t);  // its think side effects; a kept token never stopped
    }
    if (pos > 0) {
        // The next step re-forwards output[keep - 1] at its position; after the replay it samples
        // pos with the ban.
        svc_.kv_manager->rollback(req.id, n_in + static_cast<int>(keep) - 1);
        phrase_bias_at(req, keep);
        return;
    }
    svc_.kv_manager->rollback(req.id, n_in);  // the prompt stays; token 0 comes from the saved logits
    req.output_tokens.push_back(phrase_first_token(req, s.bans.back().second, stream, /*resample=*/true));
}

}  // namespace imp
