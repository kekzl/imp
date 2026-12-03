#pragma once

// Where a picture sits in the prompt: the request parser leaves kVisionPartMark at each image or
// video part, the prompt builder swaps mark k for the rendered block of part k. Pictures in the
// first user turn instead moved every later one's tokens when a screenshot was added (prefix
// cache hit 0 of 17312 shared tokens) and showed the model a tool result's picture before the call.
// Qwen3-VL / InternVL and the Gemma-4 SafeTensors tower take the marks; a GGUF mmproj strips them.

#include "model/chat_template.h"

#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace imp::server {

// Control bytes no chat text carries; a prompt holding them by accident fails the count check.
inline constexpr std::string_view kVisionPartMark = "\x1f\x1dimp-vision-part\x1d\x1f";
// An input_audio part's place (B-176); prepare_audio_parts resolves it before any render.
inline constexpr std::string_view kAudioPartMark = "\x1f\x1dimp-audio-part\x1d\x1f";

inline size_t count_vision_marks(const std::vector<imp::ChatMessage>& msgs,
                                 std::string_view mark = kVisionPartMark) {
    size_t n = 0;
    for (const auto& m : msgs)
        for (size_t at = m.content.find(mark); at != std::string::npos;
             at = m.content.find(mark, at + mark.size()))
            ++n;
    return n;
}

inline void strip_vision_marks(std::vector<imp::ChatMessage>& msgs, std::string_view mark = kVisionPartMark) {
    for (auto& m : msgs)
        for (size_t at = m.content.find(mark); at != std::string::npos; at = m.content.find(mark, at))
            m.content.erase(at, mark.size());
}

// Mark k becomes blocks[k], in message order. False when the counts differ: the marks are
// stripped and the caller places the blocks itself.
inline bool place_vision_blocks(std::vector<imp::ChatMessage>& msgs, std::span<const std::string> blocks) {
    if (blocks.empty() || count_vision_marks(msgs) != blocks.size()) {
        strip_vision_marks(msgs);
        return false;
    }
    size_t k = 0;
    for (auto& m : msgs)
        for (size_t at = m.content.find(kVisionPartMark); at != std::string::npos;
             at = m.content.find(kVisionPartMark, at)) {
            m.content.replace(at, kVisionPartMark.size(), blocks[k]);
            at += blocks[k++].size();
        }
    return true;
}

// Gemma-4 SafeTensors tower (B-177): what HF Gemma4Processor puts where the template wrote <|image|>,
// boi + n_soft x soft + eoi with nothing around it.
inline std::string gemma4v_image_block(std::string_view boi, std::string_view soft, std::string_view eoi,
                                       int n_soft) {
    std::string block(boi);
    block.reserve(boi.size() + (static_cast<size_t>(n_soft) * soft.size()) + eoi.size());
    for (int i = 0; i < n_soft; ++i)
        block += soft;
    block += eoi;
    return block;
}

// Mark k becomes blocks[k], the whitespace beside each mark dropped: the Gemma-4 template trims every
// text part, so HF renders text "a ", image, " b" as "a<|image|>b". False on a count mismatch, the
// messages untouched. `mark`: kAudioPartMark for the clips.
inline bool place_trimmed_vision_blocks(std::vector<imp::ChatMessage>& msgs,
                                        std::span<const std::string> blocks,
                                        std::string_view mark = kVisionPartMark) {
    if (count_vision_marks(msgs, mark) != blocks.size())
        return false;
    const auto space = [](char c) { return c == ' ' || (c >= '\t' && c <= '\r'); };
    size_t k = 0;
    for (auto& m : msgs) {
        std::string& s = m.content;
        for (size_t at = s.find(mark); at != std::string::npos; at = s.find(mark, at)) {
            size_t begin = at, end = at + mark.size();
            while (begin > 0 && space(s[begin - 1]))
                --begin;
            while (end < s.size() && space(s[end]))
                ++end;
            s.replace(begin, end - begin, blocks[k]);
            at = begin + blocks[k++].size();
        }
    }
    return true;
}

// Which prompt builder takes a request's pictures. kTemplate: the Gemma-4 SafeTensors tower under its
// Jinja template (B-177); kMmproj: a GGUF mmproj, or that tower under a hard-coded --chat-template.
enum class VisionPromptRoute { kNone, kQwen, kTemplate, kMmproj };
inline VisionPromptRoute vision_prompt_route(bool have_template, bool has_vision, bool has_qwen_patches,
                                             bool jinja_template, bool checkpoint_gemma4v) {
    if (!have_template)
        return VisionPromptRoute::kNone;
    if (has_qwen_patches)
        return VisionPromptRoute::kQwen;
    if (!has_vision)
        return VisionPromptRoute::kNone;
    return jinja_template && checkpoint_gemma4v ? VisionPromptRoute::kTemplate : VisionPromptRoute::kMmproj;
}

// mmproj (Gemma GGUF) renders every picture into the first user turn with a hard-coded turn layout
// (ChatTemplate::apply_with_image), no tools, no thinking switch: "" when the request fits that,
// else the 400 reason (audit V-4: those parts were dropped without a word).
inline std::string mmproj_unsupported(const std::vector<imp::ChatMessage>& msgs, bool has_tools,
                                      bool thinking_on, const std::string& reasoning_effort) {
    if (has_tools)
        return "tools together with image parts are not supported on an mmproj (GGUF) vision model";
    if (thinking_on || !reasoning_effort.empty())
        return "enable_thinking / reasoning_effort with image parts are not supported on an mmproj (GGUF) "
               "vision model";
    bool first_user_seen = false;
    for (const auto& m : msgs) {
        const bool first_user = !first_user_seen && m.role == "user";
        first_user_seen = first_user_seen || m.role == "user";
        if (!first_user && m.content.find(kVisionPartMark) != std::string::npos)
            return "on an mmproj (GGUF) vision model, image parts must sit in the first user message";
    }
    return {};
}

}  // namespace imp::server
