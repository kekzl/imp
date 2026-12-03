#pragma once

// Gemma-4 image geometry: the size HF Gemma4ImageProcessor resizes a picture to before
// patchifying (transformers 5.25.1 image_processing_gemma4.py get_aspect_ratio_preserving_size).
// The aspect ratio is kept, both sides are multiples of pooling * patch, and the picture holds at
// most max_soft_tokens * pooling^2 patches; one soft token per pooling x pooling patch cell.

#include <expected>
#include <string>

namespace imp {

struct Gemma4vGrid {
    int px_h = 0;  // resized picture, pixels
    int px_w = 0;
    int grid_h = 0;  // patches
    int grid_w = 0;
    int tokens = 0;  // (grid_h / pooling) * (grid_w / pooling)
};

// HF get_aspect_ratio_preserving_size(height, width, patch, max_soft * pooling^2, pooling), line for
// line, including the thin-picture branch (one side below a cell: one cell, the other side
// floor(long / short) cells, capped at max_soft cells) and HF's two ValueErrors.
[[nodiscard]] std::expected<Gemma4vGrid, std::string> gemma4v_aspect_grid(int height, int width, int patch,
                                                                          int max_soft, int pooling);

}  // namespace imp
