#pragma once

// Top-level request fields no handler reads: a WARN per (route, field), as vLLM warns on fields
// "present in the request but ignored". Until 2026-12 every route dropped them silently.

#include "core/logging.h"
#include "sampling_fields.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

enum class BodyDialect { Chat, Completions, Infill, Messages, Responses };

namespace ignored_body_keys_detail {

// Top-level keys each route reads besides kSamplingKeys (grep of the parse path, 2026-12-02).
inline constexpr std::string_view kChat[] = {"model",
                                             "messages",
                                             "tools",
                                             "tool_choice",
                                             "parallel_tool_calls",
                                             "response_format",
                                             "grammar",
                                             "guided_grammar",
                                             "guided_regex",
                                             "stop",
                                             "max_tokens",
                                             "max_completion_tokens",
                                             "n",
                                             "logprobs",
                                             "top_logprobs",
                                             "prompt_logprobs",
                                             "stream_options",
                                             "reasoning_effort",
                                             "enable_thinking",
                                             "chat_template_kwargs",
                                             "add_generation_prompt",
                                             "continue_final_message",
                                             "cache_prefix_messages",
                                             "prediction",
                                             "logit_lens",
                                             "sae_features"};
inline constexpr std::string_view kCompletions[] = {"model",     "prompt",       "suffix",
                                                    "n",         "best_of",      "max_tokens",
                                                    "echo",      "stop",         "stream_options",
                                                    "logprobs",  "top_logprobs", "prompt_logprobs",
                                                    "prediction"};
inline constexpr std::string_view kInfillOnly[] = {"input_prefix", "input_suffix", "input_extra",
                                                   "n_predict"};
inline constexpr std::string_view kMessages[] = {
    "model",          "messages",       "system",      "max_tokens",      "max_completion_tokens",
    "stop_sequences", "tools",          "tool_choice", "thinking",        "output_config",
    "guided_regex",   "guided_grammar", "grammar",     "response_format", "output_format"};
inline constexpr std::string_view kResponses[] = {
    "model", "input",     "instructions",      "tools", "tool_choice",          "parallel_tool_calls",
    "text",  "reasoning", "max_output_tokens", "store", "previous_response_id", "continue_final_message"};

template <size_t N>
bool listed(const std::string_view (&keys)[N], const std::string& k) {
    return std::find(std::begin(keys), std::end(keys), k) != std::end(keys);
}

// /v1/completions parses the typed sampling rows, speculative and logit_bias; the other
// pass-through rows (lora, control_vector, banned_*, cfg_*, sae_clamp) only the chat parser applies.
inline bool completions_reads_sampling_key(const SamplingKey& s) {
    const std::string_view key = s.key;
    return !std::holds_alternative<std::monostate>(s.member) || key == "speculative" || key == "logit_bias";
}

inline bool read_by(BodyDialect d, const std::string& k) {
    for (const auto& s : kSamplingKeys) {
        if (k != s.key)
            continue;
        switch (d) {
            case BodyDialect::Chat:
                return true;
            case BodyDialect::Completions:
            case BodyDialect::Infill:
                return completions_reads_sampling_key(s);
            case BodyDialect::Messages:
                return (s.via & kViaMessages) != 0;
            case BodyDialect::Responses:
                return (s.via & kViaResponses) != 0;
        }
    }
    // A chat-only key on /v1/messages or /v1/responses is a 400 (refuse_chat_only_keys), not ignored.
    if (d == BodyDialect::Messages || d == BodyDialect::Responses)
        for (const auto& c : kChatOnlyKeys)
            if (k == c.key)
                return true;
    switch (d) {
        case BodyDialect::Chat:
            return listed(kChat, k);
        case BodyDialect::Completions:
            return listed(kCompletions, k);
        case BodyDialect::Infill:
            return listed(kCompletions, k) || listed(kInfillOnly, k);
        case BodyDialect::Messages:
            return listed(kMessages, k);
        case BodyDialect::Responses:
            return listed(kResponses, k);
    }
    return false;
}

}  // namespace ignored_body_keys_detail

// Top-level keys of `body` (after drop_null_fields) the route never reads, in body order.
inline std::vector<std::string> ignored_body_keys(const nlohmann::ordered_json& body, BodyDialect d) {
    std::vector<std::string> out;
    if (!body.is_object())
        return out;
    for (const auto& [k, v] : body.items())
        if (!ignored_body_keys_detail::read_by(d, k))
            out.push_back(k);
    return out;
}

// The same for a route without sampling fields: `reads` is every key its handler looks at.
inline std::vector<std::string> ignored_body_keys(const nlohmann::ordered_json& body,
                                                  std::initializer_list<std::string_view> reads) {
    std::vector<std::string> out;
    if (body.is_object())
        for (const auto& [k, v] : body.items())
            if (std::find(reads.begin(), reads.end(), k) == reads.end())
                out.push_back(k);
    return out;
}

// One WARN per (route, field) per process, at most 256 lines: a client repeating the field each
// request logs it once, a client sending random keys cannot grow the set.
inline void warn_ignored_keys(const std::vector<std::string>& keys, const std::string& route) {
    if (keys.empty())
        return;
    static std::mutex mu;
    static std::set<std::pair<std::string, std::string>> seen;
    constexpr size_t kMaxLines = 256;
    std::lock_guard<std::mutex> lock(mu);
    for (const std::string& k : keys) {
        if (seen.size() >= kMaxLines)
            return;
        std::string shown = k.substr(0, 64);
        for (char& c : shown)
            if (static_cast<unsigned char>(c) < 0x20 || c == '"' || c == '\\' || c == 0x7f)
                c = '?';
        if (!seen.emplace(route, shown).second)
            continue;
        IMP_LOG_WARN(
            "%s: request field \"%s\" is not read by imp and was ignored (logged once per route "
            "and field)",
            route.c_str(), shown.c_str());
    }
}

inline void log_ignored_body_keys(const nlohmann::ordered_json& body, BodyDialect d,
                                  const std::string& route) {
    warn_ignored_keys(ignored_body_keys(body, d), route);
}
inline void log_ignored_body_keys(const nlohmann::ordered_json& body,
                                  std::initializer_list<std::string_view> reads, const std::string& route) {
    warn_ignored_keys(ignored_body_keys(body, reads), route);
}
