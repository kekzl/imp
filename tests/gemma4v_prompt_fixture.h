#pragma once

// B-177 fixture tests/fixtures/gemma4v_prompt.json (tests/refs/gen_gemma4v_prompt.py): HF Gemma4Processor
// prompts with pictures on gemma-4-E4B-it, and the server's render of the same chats. Used by
// test_gemma4v_template_prompt.cpp (toy vocabulary, text) and test_gemma4v_prompt_tokens.cpp (real ids).

#include "imp-server/audio_mix.h"
#include "imp-server/reasoning_split.h"
#include "imp-server/vision_inline.h"
#include "model/chat_template.h"
#include "model/tokenizer.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace gemma4v_fx {

// {suppress, force} the server passes the Gemma-4 render for a request's explicit enable_thinking (B-178).
inline std::pair<bool, bool> explicit_switch(bool enable_thinking) {
    const int sw = imp::server::template_thinking_switch(false, true, false, true, enable_thinking);
    return {sw < 0, sw > 0};
}

// gemma4_mixed_prompt.json (tests/refs/gen_gemma4_mixed_prompt.py, B-176): pictures and audio clips.
inline nlohmann::json load(const char* name = "gemma4v_prompt.json") {
    std::ifstream f(std::filesystem::path(IMP_TEST_FIXTURES_DIR) / name);
    return f.good() ? nlohmann::json::parse(f) : nlohmann::json();
}

// The request parser's messages (handlers_chat_params.cpp): two text parts join with "\n", an image
// part leaves kVisionPartMark where it sat, an audio part kAudioPartMark.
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
                content += text                   ? p["text"].get<std::string>()
                           : p["type"] == "audio" ? std::string(imp::server::kAudioPartMark)
                                                  : std::string(imp::server::kVisionPartMark);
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

// The server's order on the template route: prepare_audio_parts puts one audio pad per clip at its mark
// (place_audio_pads, in place), then route_vision_prompt the pictures.
inline bool place_media(const nlohmann::json& sp, const std::string& audio_pad, int per_image,
                        std::vector<imp::ChatMessage>& msgs) {
    const size_t n_clips = imp::server::count_vision_marks(msgs, imp::server::kAudioPartMark);
    if (!imp::server::place_audio_pads(msgs, audio_pad, n_clips, true).empty())
        return false;
    return place_images(sp["boi"], sp["image"], sp["eoi"], per_image, msgs);
}

}  // namespace gemma4v_fx
