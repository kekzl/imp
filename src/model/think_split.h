#pragma once

// Non-streaming "<think>...</think>" split, shared by imp-server (reasoning_content, #557) and
// imp-cli interactive history (AUDIT_UNCOVERED C-7). Split point = the LAST "</think>".

#include <string>
#include <utility>

namespace imp {

// split_last_think: splits `text` at the LAST "</think>" (reasoning = text before, leading
// "<think>" stripped and trimmed; content = text after, trimmed). Returns false, out-params
// untouched, when there is no "</think>". Shared by both non-streaming demuxers so the split
// point cannot drift between them.
[[nodiscard]] inline bool split_last_think(const std::string& text, std::string& reasoning,
                                           std::string& content) {
    auto last_end = text.rfind("</think>");
    if (last_end == std::string::npos)
        return false;

    reasoning = text.substr(0, last_end);
    auto think_start = reasoning.find("<think>");
    if (think_start != std::string::npos)
        reasoning = reasoning.substr(think_start + 7);
    // Markers left inside (a budget-forced </think> the model closed again
    // after, a re-opened block) are structure, not prose: drop them, as the
    // streaming splitter does.
    for (const char* marker : {"</think>", "<think>"}) {
        const size_t len = std::char_traits<char>::length(marker);
        for (size_t p; (p = reasoning.find(marker)) != std::string::npos;)
            reasoning.erase(p, len);
    }
    auto rs = reasoning.find_first_not_of("\n\r\t ");
    auto re = reasoning.find_last_not_of("\n\r\t ");
    reasoning = (rs != std::string::npos && re != std::string::npos) ? reasoning.substr(rs, re - rs + 1)
                                                                     : std::string();

    content = text.substr(last_end + 8);
    auto cs = content.find_first_not_of("\n\r\t ");
    content = (cs != std::string::npos) ? content.substr(cs) : std::string();
    return true;
}

// {reasoning, content}. No "</think>": an unclosed "<think>" makes everything after it reasoning,
// no "<think>" at all makes the text content.
inline std::pair<std::string, std::string> extract_reasoning(const std::string& text) {
    std::string reasoning, content;
    if (split_last_think(text, reasoning, content))
        return {reasoning, content};

    auto think_start = text.find("<think>");
    if (think_start != std::string::npos) {
        std::string reasoning_only = text.substr(think_start + 7);
        auto rs = reasoning_only.find_first_not_of("\n\r\t ");
        auto re = reasoning_only.find_last_not_of("\n\r\t ");
        reasoning_only = (rs != std::string::npos && re != std::string::npos)
                             ? reasoning_only.substr(rs, re - rs + 1)
                             : std::string();
        return {reasoning_only, ""};
    }

    return {"", text};
}

}  // namespace imp
