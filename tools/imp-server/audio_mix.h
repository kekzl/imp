#pragma once

// Which media may ride with input_audio in one request (B-176). Gemma-4 with both its audio tower
// and its vision tower takes pictures and clips together (MediaFrontend::takes_image_and_audio);
// video never mixes with audio, and no other model does either.

#include <string>

namespace imp::server {

inline constexpr const char* kAudioMixRefusal =
    "input_audio cannot be combined with image or video parts in one request";

// "" when the request may run, else the 400 message.
inline std::string audio_mix_error(bool has_images, bool has_videos, bool model_takes_image_and_audio) {
    if (has_videos || (has_images && !model_takes_image_and_audio))
        return kAudioMixRefusal;
    return {};
}

}  // namespace imp::server
