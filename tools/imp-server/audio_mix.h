#pragma once

// Which media may ride with input_audio in one request (B-176). Gemma-4 with both its audio tower
// and its vision tower takes pictures and clips together (MediaFrontend::takes_image_and_audio);
// video never mixes with audio, and no other model does either.

#include "vision_inline.h"

#include <string>
#include <string_view>
#include <vector>

namespace imp::server {

inline constexpr const char* kAudioMixRefusal =
    "input_audio cannot be combined with image or video parts in one request";

// "" when the request may run, else the 400 message.
inline std::string audio_mix_error(bool has_images, bool has_videos, bool model_takes_image_and_audio) {
    if (has_videos || (has_images && !model_takes_image_and_audio))
        return kAudioMixRefusal;
    return {};
}

// Where the clips' placeholders go. In place (HF Gemma4Processor: the template writes <|audio|> at each
// part and trims every text part) when the model's own Jinja template renders the prompt and the pictures,
// if any, take that route too; else one pad per clip ahead of the first user turn's text (the mmproj
// render, a hard-coded --chat-template).
inline bool audio_in_place(bool jinja_template, bool has_pictures, bool pictures_on_template) {
    return jinja_template && (!has_pictures || pictures_on_template);
}

// Mark k (kAudioPartMark) -> one `pad` for clip k. "" or the 400 message.
inline std::string place_audio_pads(std::vector<imp::ChatMessage>& msgs, std::string_view pad, size_t n,
                                    bool in_place) {
    if (in_place) {
        const std::vector<std::string> pads(n, std::string(pad));
        return place_trimmed_vision_blocks(msgs, pads, kAudioPartMark)
                   ? std::string()
                   : std::string("the input_audio parts do not pair with their places in the messages");
    }
    strip_vision_marks(msgs, kAudioPartMark);
    for (auto& m : msgs) {
        if (m.role != "user")
            continue;
        std::string blocks;
        for (size_t i = 0; i < n; ++i)
            blocks += pad;
        m.content = blocks + m.content;
        return {};
    }
    return "input_audio needs a user message to ride in";
}

}  // namespace imp::server
