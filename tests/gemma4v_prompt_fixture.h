#pragma once

// B-177 fixture tests/fixtures/gemma4v_prompt.json (tests/refs/gen_gemma4v_prompt.py): HF Gemma4Processor
// prompts with pictures on gemma-4-E4B-it, and the server's render of the same chats. Used by
// test_gemma4v_template_prompt.cpp (toy vocabulary, text) and test_gemma4v_prompt_tokens.cpp (real ids).

#include "imp-server/vision_inline.h"
#include "model/chat_template.h"
#include "model/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace gemma4v_fx {

inline nlohmann::json load() {
    std::ifstream f(std::filesystem::path(IMP_TEST_FIXTURES_DIR) / "gemma4v_prompt.json");
    return f.good() ? nlohmann::json::parse(f) : nlohmann::json();
}

// The request parser's messages (handlers_chat_params.cpp): two text parts join with "\n", an image
// part leaves kVisionPartMark where it sat.
inline std::vector<imp::ChatMessage> to_msgs(const nlohmann::json& messages) {
    std::vector<imp::ChatMessage> out;
    for (const auto& m : messages) {
        std::string content;
        if (m["content"].is_string()) {
            content = m["content"].get<std::string>();
        } else {
            bool after_text = false;
            for (const auto& p : m["content"]) {
                const bool text = p["type"] == "text";
                if (text && after_text)
                    content += "\n";
                content += text ? p["text"].get<std::string>() : std::string(imp::server::kVisionPartMark);
                after_text = text;
            }
        }
        out.push_back({m["role"].get<std::string>(), content});
    }
    return out;
}

// handlers_chat_core.cpp: parameters as their JSON text.
inline std::vector<imp::ToolFunction> to_tools(const nlohmann::json& tools) {
    std::vector<imp::ToolFunction> out;
    if (tools.is_array())
        for (const auto& t : tools)
            out.push_back({t["function"]["name"].get<std::string>(),
                           t["function"]["description"].get<std::string>(),
                           t["function"]["parameters"].dump()});
    return out;
}

// place_gemma4v_images (vision_parts.cpp): every mark becomes boi + per_image x soft + eoi.
inline bool place_images(const std::string& boi, const std::string& soft, const std::string& eoi,
                         int per_image, std::vector<imp::ChatMessage>& msgs) {
    const std::vector<std::string> blocks(imp::server::count_vision_marks(msgs),
                                          imp::server::gemma4v_image_block(boi, soft, eoi, per_image));
    return imp::server::place_trimmed_vision_blocks(msgs, blocks);
}

}  // namespace gemma4v_fx
