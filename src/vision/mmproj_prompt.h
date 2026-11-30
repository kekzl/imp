#pragma once

// mmproj (Gemma-3/4 GGUF) image prompt. The server renders one soft token per picture where its
// part sat, through the model's own template (tools, thinking, effort), then grows each into
// <boi> + N soft + <eoi>. The encoder splice gives the k-th soft token row k, so a soft token the
// user typed shifted every picture by one row (audit V-5): both steps count before they splice.

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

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

// Each soft token of the rendered prompt -> boi + per_image soft + eoi. Refuses when the prompt
// holds another number of soft tokens than n_images; tokens untouched on refusal.
[[nodiscard]] std::expected<void, std::string> expand_mmproj_image_placeholders(std::vector<int32_t>& tokens,
                                                                                const MmprojImageTokens& ids,
                                                                                int n_images);

}  // namespace imp
