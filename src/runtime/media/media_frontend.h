#pragma once

// Image, video and audio intake (B-172 step 3): the mmproj, Qwen3-VL/InternVL and Gemma-4 audio
// pipelines, the CLI's pending pictures, and the per-request encode into Request::vision_emb.
// Held by value in Engine; reaches shared engine state only through EngineServices, never a
// back-pointer. Inkling2's own tower lives here too; the rest of Inkling2 stays on Engine.

#include "runtime/engine_services.h"
#include "vision/inkling_vision.h"
#include "vision/vision_family.h"
#include "vision/vision_pipeline.h"
#include "vision/qwen3vl_pipeline.h"
#include "audio/audio_pipeline.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace imp {

struct ImageData;    // src/vision/image_processor.h (per-request vision)
struct QwenPatches;  // src/vision/image_processor.h
struct Request;

class MediaFrontend {
public:
    explicit MediaFrontend(EngineServices svc) : svc_(svc) {}
    MediaFrontend(const MediaFrontend&) = delete;
    MediaFrontend& operator=(const MediaFrontend&) = delete;

    // Load: the mmproj file (empty = none; false only when it fails), then the checkpoint's towers.
    // `lazy`: the engine arena defers its commits, so the Qwen3-VL tower may too.
    [[nodiscard]] bool init(const std::string& mmproj_path, bool lazy);
    // Vision tower of an Inkling2 checkpoint, after the weights and before the sequence slots take
    // their VRAM; text only when it does not load.
    void load_inkling_vision();

    // Server path: CPU-only patchify (safe off the batch worker) and the token
    // count the prompt must reserve for it. Inkling2 or Qwen3-VL/InternVL.
    [[nodiscard]] bool preprocess_image_qwen(std::span<const uint8_t> data, QwenPatches& out) const;
    int image_tokens_of(const QwenPatches& patches) const;
    // Dynamic-resolution in-checkpoint tower: the Qwen3-VL pipeline or the Inkling2 encoder.
    bool has_qwen_vision() const noexcept { return qwen_vision_.is_ready() || inkling_vision_ != nullptr; }
    [[nodiscard]] VisionFamily vision_family() const noexcept {
        return inkling_vision_ ? VisionFamily::Inkling2 : qwen_vision_.family();
    }
    bool has_vision() const noexcept { return vision_.is_available() || has_qwen_vision(); }
    // Inkling2: encodes a request's pictures at its first prefill chunk (pictures that end before the
    // resumed position stay unencoded); true without a tower or pictures, false = the request fails.
    [[nodiscard]] bool inkling_encode_images(Request& req, int resume, cudaStream_t stream);

    // Image tokens the pending Qwen3-VL image expands to, 0 when none. The
    // caller needs this BEFORE tokenizing, because the chat template emits one
    // placeholder and the prompt has to hold this many.
    int pending_image_tokens() const;
    // The same total, split per pending image: what `expand_image_placeholders`
    // needs, since each placeholder expands to its OWN picture's count.
    std::vector<int> pending_image_token_counts() const;
    static constexpr size_t kQwenVideoMaxFrames = 768;  // video: 2..768 frames -> 1 QwenPatches per pair
    [[nodiscard]] bool preprocess_video_qwen(std::span<const std::span<const uint8_t>> frames,
                                             std::vector<QwenPatches>& groups) const;
    void add_pending_qwen_video(std::vector<QwenPatches> groups, size_t content_hash);  // CLI, after images
    // Vision: set image for next generation. Returns false if no mmproj loaded.
    // `set_` replaces whatever was pending; `add_` appends, which only the
    // Qwen3-VL tower supports (the mmproj tower holds exactly one image).
    [[nodiscard]] bool set_image(const std::string& path);
    [[nodiscard]] bool set_image_from_memory(std::span<const uint8_t> data);
    [[nodiscard]] bool add_image(const std::string& path);
    [[nodiscard]] bool add_image_from_memory(std::span<const uint8_t> data);
    void clear_image();
    bool has_vision_input() const noexcept { return vision_.has_input(); }
    // Per-request vision (server batched path). preprocess_image is CPU-only
    // (safe off the worker). encode_image_for runs the GPU encode into
    // req->vision_emb: MUST be called from the batch worker (serialized,
    // shares the encoder workspace). False when no vision model or image.
    [[nodiscard]] bool preprocess_image(std::span<const uint8_t> data, ImageData& out);
    [[nodiscard]] bool encode_image_for(Request& req);
    // Gemma-4 audio: is_ready(), token ids and preprocess() (WAV -> log-mel, CPU, any thread).
    // encode_audio_for: GPU encode of req.audios into req.vision_emb (spliced at the audio soft
    // token), batch worker only; false without a tower.
    const AudioPipeline& audio() const noexcept { return audio_; }
    [[nodiscard]] bool encode_audio_for(Request& req);
    // Pictures and clips in one request (B-176): the Gemma-4 audio tower beside the mmproj / gemma4v
    // tower, two distinct splice ids. Qwen3-VL / InternVL / Inkling2 towers never mix.
    [[nodiscard]] bool takes_image_and_audio() const noexcept {
        return audio_.is_ready() && vision_.is_available() && !has_qwen_vision() &&
               vision_.soft_token_id() >= 0 && vision_.soft_token_id() != audio_.audio_token_id() &&
               vision_.lm_d() == audio_.lm_d();
    }
    // mmproj splice and marker ids, soft tokens per picture (0 without a tower): the server's render check.
    [[nodiscard]] MmprojImageTokens mmproj_image_tokens() const noexcept { return vision_.image_tokens(); }

    // Engine's reads: the two vision pipelines, the splice ids, the CLI's pending pictures.
    const VisionPipeline& mmproj() const noexcept { return vision_; }
    const Qwen3VLPipeline& qwen() const noexcept { return qwen_vision_; }
    int32_t image_pad_id() const noexcept { return qwen_image_pad_id_; }
    int32_t video_pad_id() const noexcept { return qwen_video_pad_id_; }
    bool has_pending_qwen() const noexcept { return !qwen_pending_patches_.empty(); }
    size_t pending_image_hash() const noexcept { return pending_image_hash_; }
    // Request::cache_key_tokens at admission: the pictures' placeholder ids keyed by content (Qwen pad,
    // mmproj soft token, audio token). Empty without a content hash or with pictures and clips mixed.
    void bind_cache_key_tokens(Request& req) const;

    // Moves the CLI's single pending image onto the first request that reserves
    // placeholders for it. The server bypasses this and sets
    // `Request::qwen_patches` itself, because it admits images concurrently.
    [[nodiscard]] bool attach_qwen_image(Request& req);
    // Batch-worker half: patches -> this request's own device buffers.
    // Takes the stream the CALLER will read the result on: encoding on the
    // engine's own stream and reading on the prefill stream is unsynchronised,
    // and the freshly allocated buffer may be RECYCLED memory still holding
    // the previous request's image, so the race surfaces as a wrong answer,
    // not garbage.
    [[nodiscard]] bool encode_qwen_image_for(Request& req, cudaStream_t stream);

private:
    // Prompt-side half: where the image sits and what it costs in positions.
    // kept[v]: ascending kept token indices of req.qwen_video_evs[v] (EVS; empty = nothing pruned).
    [[nodiscard]] bool build_qwen_layout_(Request& req, const std::vector<Qwen3VLImage>& shapes,
                                          const std::vector<std::vector<int32_t>>& kept);
    // Inkling2's CPU half: decode, box-average down to the encoder's token budget.
    [[nodiscard]] bool inkling_preprocess_image_(std::span<const uint8_t> data, QwenPatches& out) const;
    // Gemma-4 pictures and clips in one request (B-176, media_mixed.cpp): one buffer, rows in prompt
    // order across both placeholder ids; encode_image_for hands over when req.audios is non-empty.
    [[nodiscard]] bool encode_image_audio_for_(Request& req);

    EngineServices svc_;
    VisionPipeline vision_;
    // Qwen3-VL's tower rides in the model checkpoint, not in a separate mmproj
    // GGUF, and its token count is per-image, so it gets its own pipeline
    // rather than a mode inside `vision_`.
    Qwen3VLPipeline qwen_vision_;
    // Gemma-4 audio tower from the checkpoint (model->audio_tower); per-clip token counts.
    AudioPipeline audio_;
    std::unique_ptr<InklingVision> inkling_vision_;  // Inkling2 checkpoints only
    // CLI only: images preprocessed on the caller's thread, in the order they
    // were given, waiting for the next request that has placeholders for them.
    std::vector<std::shared_ptr<QwenPatches>> qwen_pending_patches_;
    // Hash over ALL pending images, stamped onto the request that picks them
    // up. Combined rather than per-image because the prefix cache asks one
    // question, "same tokens and same pictures?", and two requests differing
    // only in the order of two images must not share a prefix.
    size_t pending_image_hash_ = 0;
    int32_t qwen_image_pad_id_ = -1, qwen_video_pad_id_ = -1, qwen_vision_end_id_ = -1;
};

}  // namespace imp
