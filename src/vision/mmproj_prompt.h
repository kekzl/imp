#pragma once

// mmproj (Gemma-3/4 GGUF) image prompt. The encoder splice gives the k-th soft token row k, so a
// soft token the user typed shifted every picture by one row (audit V-5): the server and the engine
// count before they splice.

#include <cstdint>
#include <span>
#include <string>

namespace imp {

struct MmprojImageTokens {
    int32_t soft = -1;  // <image_soft_token> (Gemma-3) / <|image|> (Gemma-4): the splice id
    int32_t boi = -1;   // <start_of_image> / <|image>
    int32_t eoi = -1;   // <end_of_image> / <image|>
    int per_image = 0;  // soft tokens one picture fills (tower config)
};

// "" when `tokens` hold exactly `rows` soft tokens (or none, with allow_none); else the reason.
[[nodiscard]] std::string mmproj_placeholder_error(std::span<const int32_t> tokens, int32_t soft_id,
                                                   int64_t rows, bool allow_none = false);

}  // namespace imp
