#pragma once

// Vision tower family registry: vision_config.model_type -> the family whose config parser,
// weight names and encoder this build uses. Exact names only: a tower recognised on resemblance
// loads with misread geometry, so an unlisted name stays on the loud text-only path.

#include <cstdint>
#include <expected>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace imp {

class Tokenizer;
struct VideoPlaceholderLayout;

enum class VisionFamily {
    None,      // not listed: text-only, WARN at load
    Qwen3VL,   // qwen3_vl, qwen3_5_moe (Qwen3.6), qwen3_5 / qwen3_5_vision (Qwen3.8), qwen4_exp_vision
    InternVL,  // internvl_vision (InternVL3.5)
    Inkling2,  // inkling2_vision: own encoder (vision/inkling_vision.h), not the Qwen3-VL pipeline
    Gemma4,    // gemma4_vision: the gemma4v encoder behind the mmproj pipeline (vision/gemma4v_vision_load.h)
    Muse,      // muse_glimmer_vision (Muse Glimmer 1.5): vision/muse_encoder.h behind the Qwen3-VL pipeline
};

VisionFamily vision_family_of(std::string_view vision_model_type);
const char* vision_family_name(VisionFamily f);

// True when this build loads and encodes the family (config parser, weight map, encoder).
// The SafeTensors keep-the-vision-tensors gate and the config loader both ask this, so they
// cannot disagree.
[[nodiscard]] bool vision_family_loadable(VisionFamily f);

// A family's prompt layout: the only place vision token strings live. CLI and server render
// vision_prompt_blocks() ahead of the user text, apply the template, then expand_vision_prompt().
struct VisionPromptLayout {
    std::string_view image_block;  // rendered once per image
    std::string_view video_block;  // rendered once per video; "" = family takes no video
    std::string_view image_pad;    // token the image embeddings splice at
    std::string_view video_pad;    // token the video embeddings splice at; "" = no video
    std::string_view start, end;   // vision start / end markers
    // true: each image_pad -> start + n x image_pad + end, n = first image's count (InternVL).
    // false: the k-th image_pad -> counts[k] x image_pad inside the block's own markers.
    bool wrap_each_image = false;
    // true: like wrap_each_image, but each image with its own count (Muse Glimmer).
    bool wrap_with_own_count = false;
    // Non-empty: a video renders as one image block per frame behind "<label><i>: " (InternVL,
    // HF replace_video_token), its frames encoded as images.
    std::string_view frame_label{};
};

// None maps to the Qwen3-VL layout: a build without a tower renders no blocks. Gemma4 never asks: its
// pictures render through the mmproj prompt (GGUF, ChatTemplate::apply_with_image) or, from SafeTensors,
// through the model's own template (place_gemma4v_images, tools/imp-server/vision_parts.h).
const VisionPromptLayout& vision_prompt_layout(VisionFamily f);

// One block per part in `order` ('i' image, 'v' video), content order. video_frames[k]: frames of
// the k-th video, read only by a frame_label family.
std::string vision_prompt_blocks(VisionFamily f, std::string_view order,
                                 std::span<const int> video_frames = {});

// Expands the rendered blocks in `tokens` to image_tokens (one count per image, prompt order) and
// `videos`. Tokens untouched on refusal.
// `find` maps a token string to its id, -1 when absent.
using VisionTokenLookup = std::function<int32_t(std::string_view)>;
[[nodiscard]] std::expected<void, std::string> expand_vision_prompt(
    VisionFamily f, std::vector<int32_t>& tokens, const VisionTokenLookup& find,
    const std::vector<int>& image_tokens, const std::vector<VideoPlaceholderLayout>& videos);
[[nodiscard]] std::expected<void, std::string> expand_vision_prompt(
    VisionFamily f, std::vector<int32_t>& tokens, const Tokenizer& tok, const std::vector<int>& image_tokens,
    const std::vector<VideoPlaceholderLayout>& videos);

// Inkling2: an image is its own message part, <role><|content_image|> pads <|end_message|>. The
// server splices the pads inside a text part; this cuts that part in two around every pad run (the
// role header repeated, an empty text half dropped), which is what the template renders for a
// content list. roles: the message role tokens; ids < 0 leave tokens untouched.
struct InklingPartIds {
    int32_t pad = -1, text = -1, image = -1, end = -1;
    std::vector<int32_t> roles;
};
void inkling_split_image_parts(std::vector<int32_t>& tokens, const InklingPartIds& ids);

}  // namespace imp
