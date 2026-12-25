#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace imp {

// Think-close preamble cap: 8192 tokens before the FSM mask engages without a close token.
inline constexpr int kThinkPreambleBudget = 8192;

// Gate allowing a free-form preamble before strict JSON enforcement.
// configure(): think-close (close_token>=0, mask off until </think>, no budget) or budget-only
// (close_token<0, max_tokens>0: exits on the first {/[ or a spent budget).
// configure_tool_calls(): free text of any length, only a tool opener engages the mask (strict tools, #1002).
//   ACTIVE    - preamble running, mask off.
//   TOOL_ARGS - inside a tool call: mask engaged, FSM constrains the body.
//   OFF       - preamble exited, FSM mask applies.
class PreambleGate {
public:
    void configure(int32_t close_token, int max_tokens, bool thinking_open = true) {
        max_tokens_ = max_tokens > 0 ? max_tokens : 0;
        close_token_ = close_token;
        thinking_open_ = thinking_open;
        open_tokens_.clear();
        open_prefix_.clear();
        reset();
    }

    // open_tokens = opener as one vocab token (ChatML <tool_call>); open_prefix = char fallback for
    // multi-token openers (Llama3 <function=). One of them must be set.
    void configure_tool_calls(std::vector<int32_t> open_tokens, std::string open_prefix) {
        max_tokens_ = 0;
        close_token_ = -1;
        thinking_open_ = true;
        open_tokens_ = std::move(open_tokens);
        open_prefix_ = std::move(open_prefix);
        reset();
    }

    void reset() {
        // Reasoning models gate on </think>, but if generation starts with thinking already
        // closed (/no_think: template emits empty <think></think> in the prompt, no </think>
        // generated), waiting for a close token that never comes lets the model ramble
        // unconstrained until budget. Start OFF instead so the structural mask applies immediately.
        // Budget-only mode is unaffected.
        const bool preamble = close_token_ >= 0 ? thinking_open_ : max_tokens_ > 0;
        state_ = (preamble || watches_tools()) ? State::ACTIVE : State::OFF;
        seen_ = 0;
        reasoning_text_seen_ = false;
        char_buf_.clear();
    }

    // true = the FSM mask is bypassed.
    [[nodiscard]] bool active() const noexcept { return state_ == State::ACTIVE; }

    // True once a strict optional tool call opened and its body is now
    // FSM-constrained (#1002) — the constrainer engages its TOOL_CALL body
    // frame on the ACTIVE → TOOL_ARGS transition.
    [[nodiscard]] bool in_tool_args() const noexcept { return state_ == State::TOOL_ARGS; }

    // True once the free preamble ended without a tool call: from here the reply is the constrained answer.
    [[nodiscard]] bool answer_started() const noexcept { return state_ == State::OFF; }

    // Re-arm after a strict tool-call body completes (parallel_tool_calls, #1002): TOOL_ARGS
    // -> ACTIVE so free text/EOS/another tool opener pass again, and the next <tool_call>
    // starts a fresh body FSM. Preamble budget restarts for the inter-call gap.
    void rearm_after_call() noexcept {
        state_ = State::ACTIVE;
        seen_ = 0;
        char_buf_.clear();
    }

    // Returns true if the token was fully consumed by the gate (FSM should
    // NOT process it). Returns false only for the one transition where
    // the token must be forwarded to the FSM: ACTIVE → OFF via `{` or `[`.
    [[nodiscard]] bool absorb(int32_t token, const std::string& text) {
        switch (state_) {
            case State::ACTIVE:
                return watches_tools() ? absorb_until_call(token, text) : absorb_preamble(token, text);
            case State::TOOL_ARGS:
                return false;  // strict body: every token is driven by the FSM
            case State::OFF:
                return false;
        }
        return false;
    }

private:
    enum class State : uint8_t { ACTIVE, TOOL_ARGS, OFF };

    // A `{` / `[` in the text (CSS, code) or a long answer must not hand the mask to the envelope FSM: it
    // admits only the opener or EOS and cut answers mid-sentence (Qwen4 agent runs, 2026-12-07).
    [[nodiscard]] bool absorb_until_call(int32_t token, const std::string& text) {
        bool opened = is_tool_open_token(token);
        if (!opened && !open_prefix_.empty()) {
            append_char_buf(text);
            opened = char_buf_.contains(open_prefix_);
        }
        if (opened) {
            state_ = State::TOOL_ARGS;
            char_buf_.clear();
        }
        return true;
    }

    [[nodiscard]] bool absorb_preamble(int32_t token, const std::string& text) {
        seen_++;
        if (close_token_ >= 0 && token == close_token_) {
            state_ = State::OFF;
            return true;
        }

        // JSON start — exit to FSM and forward this token. Inside an open think block only as the
        // first non-whitespace output (a model skipping its reasoning): a `{` after reasoning text
        // is a draft in the block, and enforcing there ends the request without an answer.
        const bool think_open = close_token_ >= 0;
        if (!think_open || !reasoning_text_seen_) {
            for (char c : text) {
                if (c == '{' || c == '[') {
                    state_ = State::OFF;
                    return false;
                }
            }
        }
        if (think_open && text.find_first_not_of(" \t\n\r") != std::string::npos)
            reasoning_text_seen_ = true;

        // Budget exhausted — give up on preamble. Not inside an open think block: the server ends
        // reasoning at its own think limit (24576 of max_tokens 32768); a cap of 8192 here masked
        // the reasoning mid-sentence into the schema (json_schema + enable_thinking, Qwen4).
        if (max_tokens_ > 0 && seen_ >= max_tokens_ && !think_open) {
            state_ = State::OFF;
            return true;
        }

        return true;
    }

    [[nodiscard]] bool watches_tools() const { return !open_tokens_.empty() || !open_prefix_.empty(); }

    bool is_tool_open_token(int32_t token) const {
        if (token < 0)
            return false;
        for (int32_t t : open_tokens_) {
            if (t == token)
                return true;
        }
        return false;
    }

    void append_char_buf(const std::string& text) {
        // Sliding window: keep up to 32 chars (covers any tag we care about).
        char_buf_ += text;
        if (char_buf_.size() > 32)
            char_buf_.erase(0, char_buf_.size() - 32);
    }

    bool thinking_open_ = true;  // false = thinking already closed at gen start (e.g. /no_think)
    State state_ = State::OFF;
    int32_t close_token_ = -1;
    int max_tokens_ = 0;
    int seen_ = 0;
    bool reasoning_text_seen_ = false;  // a non-whitespace token went by while the block was open

    std::vector<int32_t> open_tokens_;
    std::string open_prefix_;
    std::string char_buf_;
};

}  // namespace imp
