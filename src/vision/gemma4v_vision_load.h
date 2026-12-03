#pragma once

// Gemma-4 vision tower from a SafeTensors checkpoint (model.vision_tower.*, model.embed_vision.*)
// onto the gemma4v VisionModel the mmproj encoder runs (vision_encoder.cu encode_impl_gemma4v,
// docs/internals/VISION_GEMMA4V_SPEC.md). Geometry from config.json vision_config and
// processor_config.json image_processor; HF Gemma4VisionModel + Gemma4MultimodalEmbedder.

#include "core/tensor.h"
#include "model/json_util.h"
#include "vision/vision_model.h"

#include <expected>
#include <functional>
#include <string>
#include <unordered_map>

namespace imp {

// config.json root -> VisionConfig (is_gemma4v). Reads every vision_config key the encoder depends
// on and refuses what it does not implement (clipped linears, attention bias, a non-tanh GELU, GQA
// in the tower, a head_dim that is not hidden / heads). Root image_token_id / boi / eoi land in the
// config. Image geometry stays unset until apply_gemma4v_processor_config.
[[nodiscard]] std::expected<VisionConfig, std::string> parse_gemma4v_vision_config(const JValue& root);

// `ip`: processor_config.json `image_processor` (nullptr = file absent: HF Gemma4ImageProcessor defaults,
// max_soft_tokens = config.json vision_soft_tokens_per_image). gemma4v_max_soft = max_soft_tokens: each
// picture keeps its aspect ratio (gemma4v_aspect_grid). image_size / num_image_tokens are a square
// picture's, floor(sqrt(max_soft_tokens)) * pooling * patch (280 -> 768 px, 256 tokens). Pixel affine
// folds rescale, normalize and the tower's 2 * (x - 0.5) into image_mean / image_std.
[[nodiscard]] std::expected<void, std::string> apply_gemma4v_processor_config(const JValue* ip,
                                                                              VisionConfig& c);

// Visits every tensor slot of a gemma4v tower once with its checkpoint name.
void gemma4v_visit_vision_tensors(VisionModel& model,
                                  const std::function<void(Tensor&, const std::string&)>& fn);

struct Gemma4vLoadStats {
    int assigned = 0;
    int unknown = 0;  // model.vision_tower.* / model.embed_vision.* names no slot takes
};

// Fills the slots from the shard map (host tensors), shape-checked against the config. The patch
// projection is re-laid out from HF's (row, col, channel) patch order to the encoder's
// (channel, row, col) into tower.host_owned. Refuses a missing slot or a wrong shape.
[[nodiscard]] std::expected<Gemma4vLoadStats, std::string> load_gemma4v_vision_tensors(
    const std::unordered_map<std::string, Tensor>& tensors, VisionModel& tower);

// Device bytes of the uploaded tower (FP16), from shapes only.
size_t gemma4v_vision_tower_device_bytes(VisionModel& tower);

// Everything the T2 arena owes this tower: weights + VisionPipeline workspace.
size_t gemma4v_vision_arena_bytes(VisionModel& tower);

}  // namespace imp
