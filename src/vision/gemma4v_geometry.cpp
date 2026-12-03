#include "vision/gemma4v_geometry.h"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace imp {

std::expected<Gemma4vGrid, std::string> gemma4v_aspect_grid(int height, int width, int patch, int max_soft,
                                                            int pooling) {
    if (height <= 0 || width <= 0 || patch <= 0 || max_soft <= 0 || pooling <= 0)
        return std::unexpected(std::string("gemma4v geometry: non-positive size, patch, budget or pooling"));
    const int64_t max_patches = static_cast<int64_t>(max_soft) * pooling * pooling;
    const int64_t target_px = max_patches * patch * patch;
    const double factor = std::sqrt(static_cast<double>(target_px) /
                                    static_cast<double>(static_cast<int64_t>(height) * width));
    const int64_t side = static_cast<int64_t>(pooling) * patch;
    int64_t th = static_cast<int64_t>(std::floor(factor * height / static_cast<double>(side))) * side;
    int64_t tw = static_cast<int64_t>(std::floor(factor * width / static_cast<double>(side))) * side;
    if (th == 0 && tw == 0)
        return std::unexpected("gemma4v geometry: " + std::to_string(height) + " x " + std::to_string(width) +
                               " resizes to 0 x 0");
    const int64_t max_side = (max_patches / (static_cast<int64_t>(pooling) * pooling)) * side;
    if (th == 0) {
        th = side;
        tw = std::min(static_cast<int64_t>(std::floor(static_cast<double>(width) / height)) * side, max_side);
    } else if (tw == 0) {
        tw = side;
        th = std::min(static_cast<int64_t>(std::floor(static_cast<double>(height) / width)) * side, max_side);
    }
    if (th * tw > target_px)
        return std::unexpected("gemma4v geometry: " + std::to_string(height) + " x " + std::to_string(width) +
                               " -> " + std::to_string(th) + " x " + std::to_string(tw) + " exceeds " +
                               std::to_string(max_patches) + " patches");
    Gemma4vGrid g;
    g.px_h = static_cast<int>(th);
    g.px_w = static_cast<int>(tw);
    g.grid_h = g.px_h / patch;
    g.grid_w = g.px_w / patch;
    g.tokens = (g.grid_h / pooling) * (g.grid_w / pooling);
    return g;
}

}  // namespace imp
