#include "vision_parts.h"

#include "audio_mix.h"
#include "vision_inline.h"
#include "vision/vision_family.h"

#include "model/image_placeholders.h"
#include "model/tokenizer.h"
#include "utils.h"
#include "runtime/engine.h"
#include "runtime/config.h"

#include <bit>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace {

// runtime.video_pruning_rate as the decimal it was written as; 0 without an engine.
double default_pruning_rate(const imp::Engine* engine) {
    return engine ? imp::evs_rate_from_config(engine->runtime_config().runtime.video_pruning_rate) : 0.0;
}

}  // namespace

size_t vision_parts_hash(ChatRequestParams& params, const imp::Engine* engine, std::vector<size_t>* parts) {
    const double default_rate = default_pruning_rate(engine);
    if (params.vision_order.size() != params.images.size() + params.videos.size())
        params.vision_order = std::string(params.images.size(), 'i') + std::string(params.videos.size(), 'v');
    size_t hash = 0;
    size_t ni = 0, nv = 0;
    if (parts)
        parts->clear();
    for (const char kind : params.vision_order) {
        if (kind == 'i') {
            const size_t h = imp::image_content_hash(params.images[ni++]);
            hash = imp::combine_image_hash(hash, h);
            if (parts)
                parts->push_back(h);
            continue;
        }
        const ChatVideoInput& v = params.videos[nv++];
        size_t vh = 0;
        for (const auto& frame : v.frames)
            vh = imp::combine_image_hash(vh, imp::image_content_hash(frame));
        // Same frames at another rate splice other rows; rate 0 leaves the salt as it was.
        if (const double rate = video_pruning_rate(v, default_rate); rate > 0.0)
            vh = imp::combine_image_hash(vh, static_cast<size_t>(std::bit_cast<uint64_t>(rate)));
        hash = imp::combine_image_hash(hash, vh);
        if (parts)
            parts->push_back(vh);
    }
    return hash;
}

void bind_vision_parts(imp::Request& req, const ChatStateSnapshot& snap) {
    req.images = snap.vision_images;
    req.audios = snap.audio_inputs;
    req.qwen_patches = snap.qwen_patches;  // dynamic-resolution route (empty otherwise)
    req.qwen_video_evs = snap.qwen_video_evs;
    req.vision_content_hash = snap.vision_content_hash;
    req.vision_part_hashes = snap.vision_part_hashes;
}

std::string qwen_preprocess_vision_parts(imp::Engine& engine, const ChatRequestParams& params,
                                         ChatStateSnapshot& snap) {
    snap.vision_family = engine.media().vision_family();
    const imp::VisionPromptLayout& layout = imp::vision_prompt_layout(snap.vision_family);
    if (layout.video_block.empty() && layout.frame_label.empty() && !params.videos.empty())
        return "video parts need a vision model that takes video";
    const double default_rate = default_pruning_rate(&engine);
    size_t ni = 0, nv = 0;
    for (const char kind : params.vision_order) {
        if (kind == 'v' && !layout.frame_label.empty()) {
            const ChatVideoInput& v = params.videos[nv++];
            if (v.frames.size() < 2 || v.frames.size() > imp::MediaFrontend::kQwenVideoMaxFrames)
                return "Failed to process video frames (JPEG or PNG, 2.." +
                       std::to_string(imp::MediaFrontend::kQwenVideoMaxFrames) + " frames)";
            for (const auto& frame : v.frames) {
                auto patches = std::make_shared<imp::QwenPatches>();
                if (!engine.media().preprocess_image_qwen(frame, *patches) ||
                    engine.media().image_tokens_of(*patches) <= 0)
                    return "Failed to process video frames (JPEG or PNG)";
                snap.qwen_image_tokens.push_back(engine.media().image_tokens_of(*patches));
                snap.qwen_patches.push_back(std::move(patches));
            }
            snap.video_frame_counts.push_back(static_cast<int>(v.frames.size()));
            continue;
        }
        if (kind == 'v') {
            const ChatVideoInput& v = params.videos[nv++];
            std::vector<std::span<const uint8_t>> spans(v.frames.begin(), v.frames.end());
            std::vector<imp::QwenPatches> groups;
            if (!engine.media().preprocess_video_qwen(spans, groups) || groups.empty())
                return "Failed to process video frames (same size, JPEG or PNG, 2.." +
                       std::to_string(imp::MediaFrontend::kQwenVideoMaxFrames) + " frames)";
            const int per_group = engine.media().image_tokens_of(groups[0]);
            if (per_group <= 0)
                return "Failed to process video frames";
            const imp::Tokenizer* tok = snap.tok;
            snap.qwen_video_layouts.push_back(
                imp::qwen_video_layout(per_group, v.seconds, 2,
                                       [&](const std::string& s) { return tok->encode(s); }));
            // EVS: the kept count fixes the prompt now; which tokens survive is decided after encode.
            const double rate = video_pruning_rate(v, default_rate);
            const int n_groups = static_cast<int>(groups.size());
            const int keep = imp::evs_retained_count(n_groups, per_group, rate);
            if (keep < n_groups * per_group) {
                imp::evs_prune_layout(snap.qwen_video_layouts.back(), keep);
                snap.qwen_video_evs.push_back(
                    {static_cast<int>(snap.qwen_patches.size()), n_groups, per_group, keep, rate});
            }
            for (auto& g : groups)
                snap.qwen_patches.push_back(std::make_shared<imp::QwenPatches>(std::move(g)));
            continue;
        }
        auto patches = std::make_shared<imp::QwenPatches>();
        if (!engine.media().preprocess_image_qwen(params.images[ni++], *patches))
            return "Failed to process image (accepted formats: JPEG, PNG)";
        const int tokens = engine.media().image_tokens_of(*patches);
        if (tokens <= 0)
            return "Failed to process image (accepted formats: JPEG, PNG)";
        snap.qwen_image_tokens.push_back(tokens);
        snap.qwen_patches.push_back(std::move(patches));
    }
    return {};
}

void place_qwen_vision_blocks(const ChatRequestParams& params, const ChatStateSnapshot& snap,
                              std::vector<imp::ChatMessage>& msgs) {
    std::vector<std::string> part_blocks;
    size_t nv = 0;
    for (const char kind : params.vision_order) {
        const std::span<const int> frames = kind == 'v' && nv < snap.video_frame_counts.size()
                                                ? std::span<const int>(snap.video_frame_counts).subspan(nv, 1)
                                                : std::span<const int>();
        nv += kind == 'v' ? 1 : 0;
        part_blocks.push_back(
            imp::vision_prompt_blocks(snap.vision_family, std::string_view(&kind, 1), frames));
    }
    if (imp::server::place_vision_blocks(msgs, part_blocks))
        return;
    const std::string blocks = imp::vision_prompt_blocks(snap.vision_family, params.vision_order,
                                                         snap.video_frame_counts);
    for (auto& m : msgs)
        if (m.role == "user") {
            m.content = blocks + m.content;
            return;
        }
}

std::string mmproj_preprocess_images(imp::Engine& engine, const ChatRequestParams& params,
                                     ChatStateSnapshot& snap) {
    for (const auto& bytes : params.images) {
        auto img = std::make_shared<imp::ImageData>();
        if (!engine.media().preprocess_image(bytes, *img))
            return "Failed to process image " + std::to_string(snap.vision_images.size() + 1) +
                   " (accepted formats: JPEG, PNG)";
        snap.vision_images.push_back(std::move(img));
    }
    return {};
}

std::string mmproj_request_error(const ChatRequestParams& params) {
    return imp::server::mmproj_unsupported(params.chat_msgs, params.has_tools,
                                           params.enable_thinking_requested, params.reasoning_effort);
}

namespace {

// Soft tokens of each preprocessed picture, content order: a Gemma-4 SafeTensors tower keeps the
// aspect ratio (768 x 768: 256, 480 x 640: 266), every other tower its fixed square.
std::vector<int> picture_soft_tokens(const imp::Engine& engine, const ChatStateSnapshot& snap) {
    std::vector<int> counts;
    counts.reserve(snap.vision_images.size());
    for (const auto& img : snap.vision_images)
        counts.push_back(engine.media().mmproj().image_tokens(*img));
    return counts;
}

int64_t sum_of(const std::vector<int>& counts) {
    int64_t n = 0;
    for (const int c : counts)
        n += c;
    return n;
}

}  // namespace

std::string render_mmproj_prompt(imp::Engine& engine, const ChatRequestParams& params,
                                 ChatStateSnapshot& snap, bool force_thinking) {
    const imp::MmprojImageTokens mm = engine.media().mmproj_image_tokens();
    const std::vector<int> counts = picture_soft_tokens(engine, snap);
    snap.tokens = snap.chat_tpl.apply_with_image(*snap.tok, params.chat_msgs, mm.per_image,
                                                 snap.suppress_thinking, force_thinking,
                                                 snap.reasoning_effort, static_cast<int>(counts.size()),
                                                 counts);
    return imp::mmproj_placeholder_error(snap.tokens, mm.soft, sum_of(counts));
}

namespace {

// Mark k -> picture k's HF Gemma4Processor text. "" or the 400 message.
std::string place_gemma4v_images(const imp::Engine& engine, ChatRequestParams& params,
                                 const ChatStateSnapshot& snap) {
    if (!params.videos.empty())
        return "video parts need a vision model that takes video";
    const imp::MmprojImageTokens mm = engine.media().mmproj_image_tokens();
    if (mm.per_image <= 0)
        return "the vision tower reports no image tokens per picture";
    std::string text[3];
    for (int i = 0; const int32_t id : {mm.boi, mm.soft, mm.eoi}) {
        text[i] = id >= 0 ? snap.tok->token_text(id) : std::string();
        if (text[i].empty() || snap.tok->find_token(text[i]) != id)
            return "the tokenizer has no text for the image token " + std::to_string(id);
        ++i;
    }
    std::vector<std::string> blocks;  // picture k: its own soft-token count (aspect ratio kept)
    for (const int n : picture_soft_tokens(engine, snap))
        blocks.push_back(imp::server::gemma4v_image_block(text[0], text[1], text[2], n));
    if (!imp::server::place_trimmed_vision_blocks(params.chat_msgs, blocks))
        return "the image parts do not pair with their places in the messages";
    return {};
}

}  // namespace

bool route_vision_prompt(httplib::Response& res, const imp::Engine* engine, ChatRequestParams& params,
                         const ChatStateSnapshot& snap, imp::server::VisionPromptRoute& route) {
    route = imp::server::vision_prompt_route(snap.have_template, snap.has_vision_request,
                                             !snap.qwen_patches.empty(), snap.chat_tpl.has_jinja(),
                                             snap.has_vision_request && engine &&
                                                 engine->media().mmproj().checkpoint_gemma4v());
    if (route != imp::server::VisionPromptRoute::kTemplate)
        return true;
    const std::string err = place_gemma4v_images(*engine, params, snap);
    if (err.empty())
        return true;
    send_json_error(res, 400, "invalid_request_error", err, "messages");
    return false;
}

namespace {

std::string preprocess_audio_parts(const imp::AudioPipeline& audio, const ChatRequestParams& params,
                                   ChatStateSnapshot& snap) {
    size_t hash = 0;
    snap.vision_part_hashes.clear();
    for (size_t i = 0; i < params.audios.size(); ++i) {
        auto f = audio.preprocess(params.audios[i]);
        if (!f)
            return "input_audio " + std::to_string(i + 1) + ": " + f.error();
        hash = imp::combine_image_hash(hash, f->content_hash);
        snap.vision_part_hashes.push_back(f->content_hash);
        snap.audio_inputs.push_back(std::make_shared<imp::AudioFeatures>(std::move(*f)));
    }
    // Every audio token shares one id: the prefix cache may only reuse KV built from these clips.
    snap.vision_content_hash = hash;
    return {};
}

// One pad per clip: at the clip's part on the model's own Jinja template (HF parity), else ahead of the
// first user turn's text (audio_mix.h place_audio_pads).
std::string add_audio_placeholders(const imp::Engine& engine, ChatRequestParams& params,
                                   const ChatStateSnapshot& snap) {
    const imp::AudioPipeline& audio = engine.media().audio();
    const std::string& pad = snap.tok->token_text(audio.audio_token_id());
    if (pad.empty() || snap.tok->find_token(pad) != audio.audio_token_id())
        return "the tokenizer has no text for the audio token " + std::to_string(audio.audio_token_id());
    const bool in_place = imp::server::audio_in_place(snap.have_template && snap.chat_tpl.has_jinja(),
                                                      !params.images.empty(),
                                                      engine.media().mmproj().checkpoint_gemma4v());
    return imp::server::place_audio_pads(params.chat_msgs, pad, snap.audio_inputs.size(), in_place);
}

// "" or the 400 message; *code is set for the no-tower refusal.
std::string audio_parts_error(const imp::Engine* engine, ChatRequestParams& params, ChatStateSnapshot& snap,
                              const char** code) {
    if (engine == nullptr || !engine->media().audio().is_ready()) {
        *code = "audio_unavailable";
        return "This model cannot hear audio: it is loaded without an audio tower, so the " +
               std::to_string(params.audios.size()) +
               " input_audio part(s) would be ignored. Audio input needs a Gemma-4 checkpoint that carries "
               "model.audio_tower.* (E2B, E4B).";
    }
    if (std::string err = imp::server::audio_mix_error(!params.images.empty(), !params.videos.empty(),
                                                       engine->media().takes_image_and_audio());
        !err.empty())
        return err;
    if (!params.audio_error.empty())
        return params.audio_error;
    if (std::string err = preprocess_audio_parts(engine->media().audio(), params, snap); !err.empty())
        return err;
    return add_audio_placeholders(*engine, params, snap);
}

}  // namespace

bool prepare_audio_parts(httplib::Response& res, const imp::Engine* engine, ChatRequestParams& params,
                         ChatStateSnapshot& snap) {
    if (params.audios.empty())
        return true;
    const char* code = nullptr;
    const std::string err = audio_parts_error(engine, params, snap, &code);
    if (err.empty())
        return true;
    send_json_error(res, 400, "invalid_request_error", err, "input_audio", code);
    return false;
}

void fold_audio_hashes(ChatStateSnapshot& snap) {
    for (const auto& a : snap.audio_inputs) {
        snap.vision_content_hash = imp::combine_image_hash(snap.vision_content_hash, a->content_hash);
        snap.vision_part_hashes.push_back(a->content_hash);
    }
}

bool expand_media_parts(httplib::Response& res, const imp::Engine* engine, ChatStateSnapshot& snap,
                        imp::server::VisionPromptRoute route) {
    if (route == imp::server::VisionPromptRoute::kTemplate && engine != nullptr) {
        const imp::MmprojImageTokens mm = engine->media().mmproj_image_tokens();
        const std::string err = imp::mmproj_placeholder_error(snap.tokens, mm.soft,
                                                              sum_of(picture_soft_tokens(*engine, snap)));
        if (!err.empty()) {
            send_json_error(res, 400, "invalid_request_error", err, "messages");
            return false;
        }
    }
    if (snap.audio_inputs.empty() || engine == nullptr)
        return true;
    std::vector<int> counts;
    counts.reserve(snap.audio_inputs.size());
    for (const auto& a : snap.audio_inputs)
        counts.push_back(a->n_tokens);
    const imp::AudioPipeline& audio = engine->media().audio();
    auto r = imp::expand_audio_placeholders(snap.tokens, audio.audio_token_id(), audio.boa_token_id(),
                                            audio.eoa_token_id(), counts);
    if (r)
        return true;
    send_json_error(res, 400, "invalid_request_error", r.error(), "input_audio");
    return false;
}
