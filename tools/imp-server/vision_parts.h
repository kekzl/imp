#pragma once

// Chat-request vision parts (images and client-frame videos) in content order, Qwen3-VL side:
// prefix-cache salt, CPU patchify. Template blocks and expansion: imp::vision_prompt_blocks,
// imp::expand_vision_prompt.

#include "handlers_internal.h"
#include "vision_inline.h"
#include "vision/mmproj_prompt.h"

#include <string>

namespace imp {
class Engine;
}  // namespace imp

// Normalises params.vision_order (a dialect that fills only `images` gets all-images) and folds
// every image and video frame, in that order, into one prefix-cache salt. A video's EVS rate
// (its "pruning_rate", else the engine's runtime.video_pruning_rate) joins the salt when > 0.
// parts (optional): one hash per image or video in prompt order (Request::vision_part_hashes).
size_t vision_parts_hash(ChatRequestParams& params, const imp::Engine* engine = nullptr,
                         std::vector<size_t>* parts = nullptr);

// Copies the snapshot's vision state onto a request: images, Qwen patches, EVS plans, content salt.
void bind_vision_parts(imp::Request& req, const ChatStateSnapshot& snap);

// The EVS rate a video part runs at: its own "pruning_rate", else the server default.
inline double video_pruning_rate(const ChatVideoInput& v, double default_rate) {
    return v.pruning_rate >= 0.0 ? v.pruning_rate : default_rate;
}

// Patchifies every part into snap.qwen_patches (a video adds one entry per frame pair; on InternVL
// one image per frame), with snap.qwen_image_tokens, snap.qwen_video_layouts and
// snap.video_frame_counts. Returns "" or the 400 message.
std::string qwen_preprocess_vision_parts(imp::Engine& engine, const ChatRequestParams& params,
                                         ChatStateSnapshot& snap);

// Qwen-family prompt: the parser's mark k in `msgs` (vision_inline.h) becomes the template block
// of part k, where the part sat in its turn. Marks that do not pair with the parts: every block
// ahead of the first user turn's text.
void place_qwen_vision_blocks(const ChatRequestParams& params, const ChatStateSnapshot& snap,
                              std::vector<imp::ChatMessage>& msgs);

// mmproj tower: a fixed token count per picture, one block each, encoded back to back. Decodes every
// image into snap.vision_images (CPU). Returns "" or the 400 message.
std::string mmproj_preprocess_images(imp::Engine& engine, const ChatRequestParams& params,
                                     ChatStateSnapshot& snap);

// mmproj prompt (audit V-4, V-5): request_error runs on the still-marked messages and refuses what the
// hard-coded first-user-turn render drops (tools, thinking switch, a picture in a later turn);
// render_mmproj_prompt fills snap.tokens and refuses a soft-token count != picture rows. "" or the 400.
std::string mmproj_request_error(const ChatRequestParams& params);
std::string render_mmproj_prompt(imp::Engine& engine, const ChatRequestParams& params,
                                 ChatStateSnapshot& snap, bool force_thinking);

// Before rendering, on the still-marked messages: which builder takes the pictures (vision_inline.h).
// kTemplate, the Gemma-4 SafeTensors tower under its Jinja template (B-177): mark k becomes picture k's
// HF Gemma4Processor text (boi + its own soft-token count + eoi), so the model's own template renders it
// in any turn, with tools and the thinking switch, as for text. False = 400 sent.
[[nodiscard]] bool route_vision_prompt(httplib::Response& res, const imp::Engine* engine,
                                       ChatRequestParams& params, const ChatStateSnapshot& snap,
                                       imp::server::VisionPromptRoute& route);

// Before rendering: refuses input_audio without a tower (400 audio_unavailable), mixed with video or
// with images on a model that cannot take both (audio_mix.h), or undecodable; else WAV -> log-mel
// into snap.audio_inputs (CPU), salts the prefix cache and puts one audio placeholder per clip at its
// part under the model's Jinja template (HF Gemma4Processor), else ahead of the first user turn's text
// (mmproj render, hard-coded --chat-template). False = 400 sent.
[[nodiscard]] bool prepare_audio_parts(httplib::Response& res, const imp::Engine* engine,
                                       ChatRequestParams& params, ChatStateSnapshot& snap);

// Pictures and clips in one request (B-176): appends every clip's hash to the picture salt and parts
// vision_parts_hash wrote, in kind order: a mixed request takes the prefix-salt path
// (MediaFrontend::bind_cache_key_tokens), its tokens carry the part order. No-op without clips.
void fold_audio_hashes(ChatStateSnapshot& snap);

// After tokenizing: each audio placeholder -> <boa> + n_tokens x <audio> + <eoa>; on the kTemplate route
// the soft tokens must equal the pictures' summed counts (a typed <|image|> shifts every row).
// False = 400 sent.
[[nodiscard]] bool expand_media_parts(httplib::Response& res, const imp::Engine* engine,
                                      ChatStateSnapshot& snap, imp::server::VisionPromptRoute route);
