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

}  // namespace imp
