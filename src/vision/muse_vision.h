#pragma once

// Muse Glimmer 1.5 vision tower (muse_glimmer_vision): config parse, tensor load, slot visitor, patch grid.
// Checkpoint names: model.vision_tower.*, model.vision_adapter.{fc1,fc2}.weight,
// model.vision_projection.weight. Linear weights stay as stored: MXFP8 (q/k/v/proj/fc2) and NVFP4 (fc1), BF16
// for the rest. CPU reference: tools/analysis/muse_vision_reference.py.

#include "core/tensor.h"
#include "model/json_util.h"
#include "vision/vision_model.h"

#include <cstdint>
#include <expected>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace imp {

// `root` is the whole config.json (projector sizes and text_config beside vision_config). Refuses what the
// encoder does not implement.
[[nodiscard]] std::expected<VisionConfig, std::string> parse_muse_vision_config(const JValue& root);

// processor_config.json image_processor: max_image_tokens into `cfg`, refuses another resize, normalisation
// or patch geometry than image_processor.h muse_patchify implements.
[[nodiscard]] std::expected<void, std::string> apply_muse_processor_config(const JValue& image_processor,
                                                                           VisionConfig& cfg);

// Fills `out` (config already set). Returns the number of assigned checkpoint tensors, or why not: an unknown
// vision name, a missing slot, a wrong shape or a wrong dtype refuses.
[[nodiscard]] std::expected<int, std::string> load_muse_vision_tensors(
    const std::unordered_map<std::string, Tensor>& tensors, VisionModel& out);

// Every device slot of the tower exactly once (upload, device bytes, release).
void muse_visit_vision_tensors(VisionModel& model,
                               const std::function<void(Tensor&, const std::string&)>& fn);

// Reads the largest exponent byte of every MXFP8 matrix off the host tensors. Call right before the upload:
// it touches 36 MB of the checkpoint that a text-only run never reads.
void muse_scan_exponents(VisionModel& model);

inline constexpr int kMusePosTaps = 4;

// One picture's patches in window order: all pos_embed_grid-sided windows first, then the ragged right edge,
// bottom edge and corner, so every run is `count` windows of `len` consecutive tokens.
struct MuseVisionGrid {
    struct Run {
        int start, count, len;
    };
    int tokens = 0;
    std::vector<int32_t> src;        // [tokens] raster index of token i
    std::vector<int32_t> row, col;   // [tokens] 1-based patch position for the 2-D RoPE
    std::vector<int32_t> pos_taps;   // [tokens, kMusePosTaps] position table rows
    std::vector<float> pos_weights;  // [tokens, kMusePosTaps] bilinear, 0 outside the table
    std::vector<int32_t> merge_src;  // [tokens / 4, 4] tokens of merged token t (raster), 2x2 row-major
    std::vector<Run> windows;
};
// gh x gw patches, both even; `side` = position table side = window side.
[[nodiscard]] std::expected<MuseVisionGrid, std::string> muse_build_vision_grid(int gh, int gw, int side);

}  // namespace imp
