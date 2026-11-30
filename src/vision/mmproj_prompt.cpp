#include "vision/mmproj_prompt.h"

#include <algorithm>

namespace imp {

std::string mmproj_placeholder_error(std::span<const int32_t> tokens, int32_t soft_id, int64_t rows,
                                     bool allow_none) {
    if (soft_id < 0)
        return "the image soft token is not configured";
    const auto found = static_cast<int64_t>(std::count(tokens.begin(), tokens.end(), soft_id));
    if (found == rows || (allow_none && found == 0))
        return {};
    return "prompt holds " + std::to_string(found) + " image soft token(s) but the image(s) fill " +
           std::to_string(rows) + " embedding rows";
}

std::expected<void, std::string> expand_mmproj_image_placeholders(std::vector<int32_t>& tokens,
                                                                  const MmprojImageTokens& ids,
                                                                  int n_images) {
    if (ids.soft < 0 || ids.boi < 0 || ids.eoi < 0 || ids.per_image <= 0)
        return std::unexpected("the mmproj image tokens are not configured");
    const auto found = std::count(tokens.begin(), tokens.end(), ids.soft);
    if (found != n_images)
        return std::unexpected("prompt holds " + std::to_string(found) + " image placeholder(s) but " +
                               std::to_string(n_images) +
                               " image(s) were sent (an image token typed into the text is refused)");
    std::vector<int32_t> out;
    out.reserve(tokens.size() + (static_cast<size_t>(n_images) * (ids.per_image + 1)));
    for (int32_t t : tokens) {
        if (t != ids.soft) {
            out.push_back(t);
            continue;
        }
        out.push_back(ids.boi);
        out.insert(out.end(), static_cast<size_t>(ids.per_image), ids.soft);
        out.push_back(ids.eoi);
    }
    tokens = std::move(out);
    return {};
}

}  // namespace imp
