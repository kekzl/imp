// StopAndSnapshot, per-token policy: is_stop_token, track_think_state (<think> budget), should_stop
// (aggregate EOS/max_tokens/stop_strings), fill_sampling_params (per-request config ->
// InferenceState), upload_penalties.

#include "runtime/stop/stop_and_snapshot.h"
#include "runtime/config.h"
#include "runtime/engine_internal.h"
#include "exec/inference_state.h"
#include "runtime/think_stop_logic.h"
#include "model/chat_template.h"
#include "core/logging.h"

#include <algorithm>
#include <string>

namespace imp {

bool StopAndSnapshot::is_stop_token(int32_t token) const {
    Tokenizer* tok = svc_.model->tokenizer();
    if (tok && tok->is_eos(token))
        return true;
    for (int32_t stop_id : svc_.chat_template.stop_token_ids()) {
        if (token == stop_id)
            return true;
    }
    // Banned tokens (e.g. <pad>) should also trigger stop: they indicate
    // the model has degenerated and continuing would produce garbage.
    for (int32_t bid : vocab_.banned_ids) {
        if (token == bid)
            return true;
    }
    return false;
}

void StopAndSnapshot::track_think_state(Request& req, int32_t token) const {
    const int32_t think_start_id = vocab_.think_start_id;
    const int32_t think_end_id = vocab_.think_end_id;
    // Fast path: single-token control IDs (GGUF metadata, or tokenizers that
    // promote <think>/</think> to special tokens).
    if (token == think_start_id) {
        req.in_think_block = true;
        return;
    }
    if (token == think_end_id) {
        if (!think_logic::closer_exits_block(req.in_think_block))
            return;
        // A closer the engine forced (client end_thinking, think budget) ends reasoning for the request:
        // the opener is banned, else the post-think grace masked the stop, the model re-opened and the
        // forcing looped to max_tokens (Flint: 16k reasoning tokens after the ack). Keeps it eager.
        const bool banned = std::any_of(req.logit_bias.begin(), req.logit_bias.end(), [&](const auto& b) {
            return b.first == think_start_id && b.second <= -1e29f;
        });
        if (think_start_id >= 0 && req.in_think_block && think_end_due(req) && !banned)
            req.logit_bias.emplace_back(think_start_id, -1e30f);
        req.in_think_block = false;
        req.think_exit_idx = static_cast<int>(req.output_tokens.size());
        req.content_after_think = false;  // fresh post-think grace window
        return;
    }
    if (!vocab_.think_open_seq.empty()) {
        // No text scan: "<think>" in a Muse answer is text, and in_think_block would suppress its stop.
        req.in_think_block = req.in_think_block ||
                             think_logic::ends_with_opener(req.output_tokens, vocab_.think_open_seq);
        return;
    }

    // Text-based fallback: NVFP4 SafeTensors loaders (Qwen3.6, Qwen3-Coder)
    // ship <think>/</think> as added_tokens with special=False; the think ids
    // stay -1, and </think> arrives as a 3-token BPE sequence the single-id
    // compare above can never see. Without this, a chat-template-primed empty think block closes and the next
    // token hits should_stop with in_think_block=false: 0-content completion.
    Tokenizer* ptok = svc_.model ? svc_.model->tokenizer() : nullptr;
    if (!ptok)
        return;
    const std::string piece = ptok->decode_token(token);
    if (piece.empty())
        return;
    // Drive the pure text-tail state machine (see think_stop_logic.h) on the
    // Request's mirrored fields, then sync back. On a block EXIT, record the
    // output index for the post-</think> grace period in should_stop().
    think_logic::TextThinkState ts;
    ts.in_think_block = req.in_think_block;
    ts.think_text_tail = std::move(req.think_text_tail);
    bool was_in_think = ts.in_think_block;
    bool transitioned = ts.feed_piece(piece);
    req.in_think_block = ts.in_think_block;
    req.think_text_tail = std::move(ts.think_text_tail);
    if (transitioned && was_in_think && !req.in_think_block) {
        req.think_exit_idx = static_cast<int>(req.output_tokens.size());
        req.content_after_think = false;  // fresh post-think grace window
    }
}

bool StopAndSnapshot::think_end_due(const Request& req) const {
    return think_logic::end_think_due(req.end_thinking, req.in_think_block, vocab_.think_end_id) ||
           think_logic::should_force_think_end(req.think_budget, vocab_.think_end_id, req.max_tokens,
                                               req.output_tokens, vocab_.think_start_id, req.started_in_think,
                                               svc_.rc.runtime.think_answer_reserve,
                                               svc_.rc.runtime.think_max_tokens, req.think_budget_tokens,
                                               vocab_.think_open_seq);
}

int StopAndSnapshot::think_tokens_left(const Request& req) const {
    return think_logic::think_tokens_left(req.think_budget, vocab_.think_end_id, req.max_tokens,
                                          req.output_tokens, vocab_.think_start_id, req.started_in_think,
                                          svc_.rc.runtime.think_answer_reserve,
                                          svc_.rc.runtime.think_max_tokens, req.think_budget_tokens,
                                          vocab_.think_open_seq);
}

bool StopAndSnapshot::think_closer_pending(const Request& req) const {
    return req.harmony_force_idx >= 0 || think_end_due(req);
}

bool StopAndSnapshot::should_stop(Request& req, int32_t token) const {
    if (req.ignore_eos)
        return false;
    // Inside <think>...</think>: suppress stop tokens so reasoning can complete.
    // The model may generate <|im_end|> during reasoning as part of its internal
    // monologue: stopping here produces empty content (llama.cpp ignores this).
    if (req.in_think_block) {
        // With a think budget the sampler masks stop ids here (stop_mask_active)
        // and this branch is not reached. Without one, a stop token inside
        // thinking is an implicit </think> (NVFP4 quants on Qwen3.6 skip the
        // explicit close); flipping the flag lets the next stop finish the request instead of freezing
        // forever with every EOS masked.
        if (is_stop_token(token)) {
            // A constrained answer must follow the block: force a real </think> (next step, the
            // end_thinking path) so the constraint gate engages and the server splits content.
            if (req.wants_constraints() && vocab_.think_end_id >= 0) {
                req.end_thinking = true;
                return false;
            }
            req.in_think_block = false;
            req.think_exit_idx = static_cast<int>(req.output_tokens.size());
            req.content_after_think = false;  // fresh post-think grace window
            req.think_text_tail.clear();
        }
        return false;
    }
    // After </think>: suppress a too-eager stop ONLY while no real answer
    // content has been emitted yet (content_after_think). NVFP4 quantization
    // noise on Qwen3.6 can close an empty thinking block in ~3 tokens and emit
    // <|im_end|> to a zero-content completion. Once real content appears, honour the stop instantly; the
    // budget stays a HARD CAP for the no-content case.
    if (req.think_exit_idx >= 0 && is_stop_token(token)) {
        if (think_logic::grace_blocks_stop(req.think_exit_idx, static_cast<int>(req.output_tokens.size()),
                                           req.content_after_think))
            return false;
    } else if (req.think_exit_idx >= 0 && static_cast<int>(req.output_tokens.size()) > req.think_exit_idx &&
               !vocab_.is_whitespace(token)) {
        // A non-stop, non-whitespace token after </think> is real answer
        // content: release the grace so the next stop is honoured immediately.
        // Whitespace/newline right after the close must NOT release it, or a stop right after yields a
        // 0-content completion (#798).
        req.content_after_think = true;
    }
    return is_stop_token(token);
}

void StopAndSnapshot::fill_sampling_params(Request& req, InferenceState& state) const {
    state.temperature = req.temperature;
    state.top_p = req.top_p;
    state.top_k = req.top_k;
    state.seed = engine_internal::compute_step_seed(req);
    state.min_p = req.min_p;
    state.typical_p = req.typical_p;
    state.repetition_penalty = req.repetition_penalty;
    state.frequency_penalty = req.frequency_penalty;
    state.presence_penalty = req.presence_penalty;
    state.repeat_last_n = req.repeat_last_n;
    // Remaining output allowance: the JSON constrainer uses it to force the
    // document closed before max_tokens truncates it mid-structure (#1104).
    state.constrain_remaining_tokens = req.max_tokens - static_cast<int>(req.output_tokens.size());
    state.dry_multiplier = req.dry_multiplier;
    state.dry_base = req.dry_base;
    state.dry_allowed_length = req.dry_allowed_length;
    state.dry_penalty_last_n = req.dry_penalty_last_n;
    // Unconditional: a batched row starts as a copy of row 0's state.
    const bool dry = req.dry_multiplier > 0.0f && !req.output_tokens.empty();
    state.host_penalty_tokens = dry ? req.output_tokens.data() : nullptr;
    state.n_host_penalty_tokens = dry ? static_cast<int>(req.output_tokens.size()) : 0;
    state.mirostat = req.mirostat;
    state.mirostat_tau = req.mirostat_tau;
    state.mirostat_eta = req.mirostat_eta;
    state.mirostat_mu = req.mirostat_mu;

    // Logit bias (unconditional for the same reason as the banned list below).
    state.logit_bias = req.logit_bias.empty() ? nullptr : req.logit_bias.data();
    state.n_logit_bias = static_cast<int>(req.logit_bias.size());

    // Banned tokens (chat template special tokens that must not be generated).
    // Assigned unconditionally: batched decode fills every row's state from a
    // copy of the batch state, and an empty list left row 0's stop mask
    // (below) on every other row, so a row that had closed its think block
    // could not stop while row 0 was still thinking (17 x "</think> + answer"
    // measured on Qwen3.8-27B at 8 streams).
    state.banned_tokens = vocab_.banned_ids.empty() ? nullptr : vocab_.banned_ids.data();
    state.n_banned_tokens = static_cast<int>(vocab_.banned_ids.size());
    // Device twin of the same list: the eager sampler bans with one kernel instead of one
    // 4-byte H2D copy per id (gemma-3: ~6250 ids, 50 % GPU idle in pp512).
    state.d_banned_tokens = vocab_.d_banned_ids.get();
    state.n_d_banned_tokens = state.d_banned_tokens ? state.n_banned_tokens : 0;

    // Force </think> via logit manipulation when the budget is exceeded: the
    // model generates it itself so it lands in the KV cache correctly. Scans
    // output_tokens directly; injected <think> prefixes need started_in_think as the recount seed
    // (think_stop_logic.h has the pure logic). Harmony forces the whole final-channel opener (bare <|end|>
    // lets gpt-oss re-open analysis); <think> models force "\n" then </think>, as the template renders a
    // prior turn, so the reply's KV stays reusable. Mid-opener steps keep forcing without a new decision.
    const bool due = req.harmony_force_idx < 0 && think_end_due(req);
    state.force_token = think_logic::next_forced_closer(due, vocab_.think_end_id, vocab_.think_newline_id,
                                                        vocab_.harmony_force_seq,
                                                        !vocab_.harmony_force_seq.empty(),
                                                        req.output_tokens.empty() ? -1
                                                                                  : req.output_tokens.back(),
                                                        req.harmony_force_idx);

    // Sampler-side stop mask (think_logic::stop_mask_active): on steps where
    // should_stop would suppress a stop token, take it out of the logits
    // instead, so it never enters the context. A forced token is the whole distribution already.
    const StopMask& mask = vocab_.stop_mask;
    if (state.force_token < 0 && mask.n() > 0 && stop_mask_active(req, vocab_.think_end_id)) {
        state.banned_tokens = mask.ids.data();
        state.n_banned_tokens = mask.n();
        state.d_banned_tokens = mask.d_ids.get();
        state.n_d_banned_tokens = state.d_banned_tokens ? state.n_banned_tokens : 0;
    }
}

void StopAndSnapshot::upload_penalties(const Request& req, InferenceState& state, cudaStream_t stream) {
    bool needs_penalties = (req.repetition_penalty != 1.0f || req.frequency_penalty != 0.0f ||
                            req.presence_penalty != 0.0f);
    if (!needs_penalties || req.output_tokens.empty())
        return;

    size_t n = req.output_tokens.size();
    if (n > penalty_.capacity) {
        penalty_.d_tokens.reset();  // before the allocation: old and new never coexist
        penalty_.capacity = std::max(n, (size_t)256);
        penalty_.d_tokens = VramOwned<int32_t>(svc_.vram, penalty_.capacity, "penalty_tokens");
        if (!penalty_.d_tokens) {
            IMP_LOG_ERROR("VRAMAllocator failed for penalty tokens (%zu)", penalty_.capacity);
            penalty_.capacity = 0;
            return;
        }
    }
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(penalty_.d_tokens.get(), req.output_tokens.data(), n * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
    state.penalty_tokens = penalty_.d_tokens.get();
    state.n_penalty_tokens = static_cast<int>(n);
}

}  // namespace imp
