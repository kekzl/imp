// Anthropic Messages API (/v1/messages) <-> OpenAI Chat Completions transforms.
// Allows imp-server to expose a Claude-compatible endpoint by reusing the
// existing OpenAI code path for generation.

#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace imp_server::anthropic {

using json = nlohmann::ordered_json;

// Transforms an Anthropic /v1/messages request body into an equivalent OpenAI
// /v1/chat/completions body, feedable back into handle_chat_completions unchanged. Malformed
// fields default to OpenAI-sensible values; a chat-only field (kChatOnlyKeys: logit_lens, logprobs,
// n, ...) throws RouteUnsupported (sampling_fields.h).
json anthropic_to_openai_body(const json& anth);

// output_config.effort levels against the loaded template's reasoning_effort list: the
// level itself, else the next higher one listed, else the highest listed. An unranked
// value or an empty list returns `want`.
std::string nearest_reasoning_effort(const std::string& want, const std::vector<std::string>& values);

// Inverse: translates an OpenAI non-streaming chat.completion response into an Anthropic
// Messages response. anth_model is used verbatim (the name the client sent, not a resolved
// alias). stop_sequence names the matched text when OpenAI's finish_reason="stop" meant a
// stop sequence rather than end_turn (#1550), read off the shim (g_shim_stop_sequence) or the
// stream loop result. reasoning_content is always a thinking block: vLLM ignores display.
json openai_to_anthropic_response(const json& oai, const std::string& anth_model,
                                  const std::string& stop_sequence = {});

// Anthropic's three prompt fields are disjoint: input + cache_read + cache_creation == prompt (#3055).
struct PromptUsage {
    int input = 0;
    int cache_read = 0;
    int cache_creation = 0;
};

// `cached` and `creation` count from the same prompt: each is clamped to what is left of it.
inline PromptUsage split_prompt_usage(int prompt_tokens, int cached, int creation) {
    PromptUsage u;
    u.cache_read = std::clamp(cached, 0, prompt_tokens);
    u.cache_creation = std::clamp(creation, 0, prompt_tokens - u.cache_read);
    u.input = prompt_tokens - u.cache_read - u.cache_creation;
    return u;
}

// The `signature` a thinking block carries: Anthropic SDKs round-trip and expect the field;
// imp cannot attest anything, so this is a deterministic digest of the block text (#1555),
// proving only that it came back unedited.
std::string thinking_signature(const std::string& thinking);

// The text of one streamed thinking block. A response can hold several (the model thinks again after
// its tool calls): each is signed over its own text, so close() hands the next block an empty one.
class ThinkingBlockText {
public:
    void add(const std::string& text) { text_ += text; }
    [[nodiscard]] bool empty() const { return text_.empty(); }
    // The block's signature; the text starts over.
    [[nodiscard]] std::string close() {
        std::string sig = thinking_signature(text_);
        text_.clear();
        return sig;
    }

private:
    std::string text_;
};

// thinking.type disabled or between_tools: reasoning_effort "none" (enable_thinking=false), or the
// disabled_thinking_effort() fallback, as vLLM maps it.
bool thinking_disabled(const json& anth_body);
// output_config.effort, "" when absent.
std::string requested_effort(const json& anth_body);

// vLLM DisabledThinkingEffortResolver: "none", else "low" when the renderer rejects "none" (Harmony,
// an empty render) or renders it like a thinking effort (render(low..max) == render(none)).
// render(effort): the probe prompt ("Hi") as token ids, empty when rendering failed.
std::string disabled_thinking_effort(bool harmony,
                                     const std::function<std::vector<int32_t>(const std::string&)>& render);

// OpenAI finish_reason -> Anthropic stop_reason, in one place: the streaming and
// non-streaming paths had two copies that disagreed (streaming passed "capacity" straight
// through, not in Anthropic's enum, #1552; neither produced "stop_sequence", #1550).
const char* anthropic_stop_reason(const std::string& openai_finish, bool stop_sequence_matched);

// Generate an Anthropic message id (msg_imp_<counter><64 random bits>). Uses the same atomic counter
// semantics as make_completion_id; callers pass in a fresh integer.
std::string make_message_id(uint64_t counter);

// Generate an Anthropic tool_use id (toolu_XXXX) from an internal tool-call id.
// If the source id already has an anthropic-style prefix, pass it through.
std::string tool_call_id_to_anthropic(const std::string& openai_id);

}  // namespace imp_server::anthropic
