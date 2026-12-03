#pragma once

// Gemma-4 images and audio in one request (B-176): one embedding buffer, row k = the k-th
// placeholder of either id in prompt order, as HF Gemma4Model.forward scatters each modality at
// its own mask. This plans where each picture's and clip's rows start in that buffer.

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

namespace imp {

struct MediaBlock {
    enum class Kind : uint8_t { Image, Audio };
    Kind kind = Kind::Image;
    int index = 0;  // picture or clip number, in the order the request sent them
    int row = 0;    // first row in the prompt-order buffer
    int rows = 0;   // rows it fills
};

// Blocks of `tokens` holding image_rows[k] image_id placeholders for picture k (its own count: Gemma-4
// keeps the aspect ratio, B-175) and audio_rows[k] audio_id placeholders for clip k, in prompt order.
// Refuses (the request must fail, not run text-only): an id < 0 or both ids equal, a placeholder count
// that differs from what the pictures or clips fill, a picture's or clip's run broken by the other
// kind's placeholder.
[[nodiscard]] std::expected<std::vector<MediaBlock>, std::string> plan_media_blocks(
    std::span<const int32_t> tokens, int32_t image_id, std::span<const int> image_rows, int32_t audio_id,
    std::span<const int> audio_rows);

}  // namespace imp
