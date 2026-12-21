// StopAndSnapshot, stop vocabulary at init: the banned-token list (RuntimeConfig + model tokenizer,
// keeping stop/EOS and trained markers out of the ban set, runtime/banned_tokens.h), the think
// token ids and Harmony opener, the whitespace mask and the stop mask. Uploads run in the loading
// phase (I2).

#include "runtime/stop/stop_and_snapshot.h"
#include "runtime/banned_tokens.h"
#include "runtime/think_stop_logic.h"
#include "model/chat_template.h"
#include "model/model.h"
#include "model/tokenizer.h"
#include "core/logging.h"

#include <algorithm>
#include <string>
#include <vector>

namespace imp {

namespace {
// Cohere2 reasoning markers (added tokens below the 99 % band): <|START_THINKING|> / <|END_THINKING|>.
bool cohere_think_pair(const Tokenizer& tok, int32_t& ts, int32_t& te) {
    const int32_t s = tok.find_token("<|START_THINKING|>");
    const int32_t e = tok.find_token("<|END_THINKING|>");
    if (s < 0 || e < 0 || !tok.is_added_token(s))
        return false;
    ts = s;
    te = e;
    return true;
}

// Inkling2: <|content_thinking|> opens the block, <|end_message|> ends it and every other message.
// Without the pair the engine never saw a block end: a request the server started inside thinking
// stayed there, and the first stop token was taken for the implicit close and passed over.
bool inkling_think_pair(const Tokenizer& tok, int32_t& ts, int32_t& te) {
    const int32_t s = tok.find_token("<|content_thinking|>");
    const int32_t e = tok.find_token("<|end_message|>");
    if (s < 0 || e < 0 || !tok.is_added_token(s) || !tok.is_added_token(e))
        return false;
    ts = s;
    te = e;
    return true;
}

// The thinking pair of a family without <think> tokens. markers: a marker protocol, which closes its
// block without a newline before the closer.
bool think_marker_pair(const Tokenizer& tok, int32_t& ts, int32_t& te, bool& markers) {
    if (cohere_think_pair(tok, ts, te))
        return true;
    markers = inkling_think_pair(tok, ts, te);
    return markers;
}

}  // namespace

void resolve_muse_reasoning(const Tokenizer& tok, StopVocab& v) {
    const int32_t eom = tok.find_token("<|eom|>");
    if (eom < 0)
        return;
    v.think_end_id = eom;
    v.think_open_seq = tok.encode(" to=self<|message|>", /*no_prefix=*/true);
    v.harmony_force_seq = tok.encode("<|eom|><|start|>assistant to=user<|message|>", /*no_prefix=*/true);
    IMP_LOG_INFO("Muse reasoning: <|eom|>=%d, opener %zu ids, forced answer header %zu ids", eom,
                 v.think_open_seq.size(), v.harmony_force_seq.size());
}

namespace {
// The newline the model puts before its own </think> (and the template renders before it in a prior
// turn): a forced think end emits it first. -1 = none.
int32_t think_newline(const Tokenizer& tok, bool markers) {
    const auto nl = tok.encode("\n", /*no_prefix=*/true);
    return nl.size() == 1 && !markers ? nl[0] : -1;
}

// Special/control tokens that must never appear in generated output (e.g. <|im_start|>,
// <|endoftext|>): control-tagged tokens (authoritative GGUF token_types) or heuristic patterns,
// without stop/EOS/think/channel tokens. Logged, then uploaded once.
std::vector<int32_t> banned_list(Tokenizer* tok, const ChatTemplate& ct) {
    std::vector<int32_t> ids = build_banned_token_ids(tok, ct.stop_token_ids(),
                                                      {ct.im_start_id(), ct.start_header_id(),
                                                       ct.end_header_id()});
    if (!ids.empty()) {
        IMP_LOG_INFO("Banned %zu special tokens from generation", ids.size());
        if (tok) {
            constexpr size_t kMaxPrint = 30;
            std::string bl;
            size_t count = std::min(ids.size(), kMaxPrint);
            for (size_t i = 0; i < count; ++i) {
                bl += std::to_string(ids[i]) + "(" + tok->token_text(ids[i]) + ") ";
            }
            if (ids.size() > kMaxPrint)
                bl += "... (+" + std::to_string(ids.size() - kMaxPrint) + " more)";
            IMP_LOG_INFO("  banned: %s", bl.c_str());
        }
    }
    return ids;
}
}  // namespace

const int32_t* StopAndSnapshot::banned_tokens_device(cudaStream_t stream) {
    return upload_id_list_once(vocab_.d_banned_ids, vocab_.banned_ids, svc_.vram, "banned_tokens", stream);
}

void StopAndSnapshot::init_vocabulary(cudaStream_t stream) {
    const ChatTemplate& ct = svc_.chat_template;
    vocab_.banned_ids = banned_list(svc_.model->tokenizer(), ct);
    // Upload once, here in the loading phase: the graph paths and the constrained pipeline read
    // this one engine-owned copy. A first-use upload while serving was a counted I2 violation
    // (scripts/check_alloc_interpose.sh).
    (void)banned_tokens_device(stream);
    (void)banned_tokens_device(stream);  // upload in the loading phase (I2)

    // Cache think token IDs for stop-suppression during reasoning.
    // Only treat as think model if <think> is a CONTROL token (from GGUF metadata),
    // not a regular text piece. Nemotron has "<think>" at ID 12 as normal text.
    {
        Tokenizer* ptok = svc_.model->tokenizer();
        if (ptok) {
            int32_t ts = ptok->find_token("<think>");
            int32_t te = ptok->find_token("</think>");
            int vocab = ptok->vocab_size();
            // Accept CONTROL *and* USER_DEFINED token types: Qwen3 GGUFs tag <think>/</think> as
            // USER_DEFINED (type 4); requiring CONTROL only left think_end_id at -1, so the think-budget
            // enforcement (force </think> via logit manipulation) could never fire and models thought
            // until max_tokens. Nemotron's "<think>" at ID 12 is type NORMAL text and stays excluded.
            bool accept = think_logic::accept_think_token(ts, ptok->has_token_types(),
                                                          ptok->has_token_types() &&
                                                              ptok->is_special_token(ts),
                                                          ptok->is_added_token(ts), vocab);
            bool markers = false;
            accept = accept || think_marker_pair(*ptok, ts, te, markers);
            if (accept) {
                vocab_.think_start_id = ts;
                vocab_.think_end_id = te;
                vocab_.think_newline_id = think_newline(*ptok, markers);
            } else if (ct.family() == ChatTemplateFamily::HARMONY) {
                // gpt-oss Harmony: reasoning lives in the analysis channel and closes with <|end|>;
                // the model emits <|channel|>analysis<|message|> itself (no <think> opener, so
                // `accept` is false). Map <|end|> to think_end so the answer-headroom budget can
                // force the analysis -> final channel switch before max_tokens empties the final
                // channel. think_start stays -1: analysis is the initial state, seeded via started_in_think.
                int32_t he = ptok->find_token("<|end|>");
                if (he >= 0) {
                    vocab_.think_start_id = -1;
                    vocab_.think_end_id = he;
                    vocab_.harmony_reasoning = true;
                    // Forced final-channel opener: <|end|> closes analysis, then
                    // <|start|>assistant<|channel|>final<|message|> commits the model to the answer
                    // channel (bare <|end|> lets it re-open analysis). Encode the literal so ids match this
                    // tokenizer.
                    vocab_.harmony_force_seq = ptok->encode(
                        "<|end|><|start|>assistant<|channel|>final<|message|>");
                    std::string seq;
                    for (int32_t t : vocab_.harmony_force_seq)
                        seq += std::to_string(t) + " ";
                    IMP_LOG_INFO("Harmony reasoning: <|end|>=%d, force opener=[ %s]", he, seq.c_str());
                }
            } else if (ct.family() == ChatTemplateFamily::MUSE) {
                resolve_muse_reasoning(*ptok, vocab_);
            }
            // Build the whitespace-token mask once for any think model (post-</think>/<|end|> grace
            // needs it): a token that decodes to empty/all-whitespace must not count as answer
            // content. Mirrored to device for the conditional-graph loop.
            if (vocab_.think_end_id >= 0) {
                vocab_.token_is_whitespace.assign(vocab, 0);
                for (int32_t id = 0; id < vocab; ++id) {
                    if (think_logic::piece_is_whitespace(ptok->decode_token(id)))
                        vocab_.token_is_whitespace[id] = 1;
                }
                vocab_.d_token_is_whitespace = VramOwned<uint8_t>(svc_.vram, static_cast<size_t>(vocab),
                                                                  "token_is_whitespace");
                if (vocab_.d_token_is_whitespace) {
                    IMP_CUDA_CHECK_LOG(
                        cudaMemcpyAsync(vocab_.d_token_is_whitespace.get(), vocab_.token_is_whitespace.data(),
                                        vocab * sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
                    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
                }
            }
        }
    }
    {
        // After the think ids: the mask excludes the markers the budget forces.
        std::vector<int32_t> exclude = vocab_.harmony_force_seq;
        exclude.push_back(vocab_.think_start_id);
        exclude.push_back(vocab_.think_end_id);
        Tokenizer* tok = svc_.model->tokenizer();
        vocab_.stop_mask.build(vocab_.banned_ids, tok ? tok->eos_ids() : std::vector<int32_t>{},
                               ct.stop_token_ids(), exclude);
        (void)vocab_.stop_mask.device(svc_.vram, stream);  // upload in the loading phase (I2)
    }
}

}  // namespace imp
