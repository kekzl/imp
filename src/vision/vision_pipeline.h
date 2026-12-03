#pragma once

#include "memory/span.h"
#include "memory/vram_allocator.h"
#include "vision/vision_model.h"
#include "vision/vision_encoder.h"
#include "vision/mmproj_prompt.h"
#include "core/logging.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <memory>
#include <string>
#include <span>
#include <cstdint>

namespace imp {

class Model;
struct ImageData;  // src/vision/image_processor.h

// Encapsulates the vision (multimodal) pipeline: model loading, image
// preprocessing, SigLIP encoding, and embedding buffer management.
class VisionPipeline {
public:
    VisionPipeline() = default;
    ~VisionPipeline();

    // Initialize vision encoder from mmproj GGUF. Returns false on failure.
    [[nodiscard]] bool init(const std::string& mmproj_path, int lm_d_model, Model* model,
                            cudaStream_t stream);

    // Initialize from a gemma4v tower that came in with a SafeTensors checkpoint (Model::vision_tower,
    // gemma4v_vision_load.h): uploads it to the T2 arena if still host-resident. The pipeline does
    // not own the tower.
    [[nodiscard]] bool init_from_tower(VisionModel& tower, Model* model, cudaStream_t stream);

    // Device bytes init() takes from the T2 arena, encoder included. Answerable
    // from the probed config before the mmproj is loaded, which is what lets
    // Engine::init size the arena for it.
    static size_t demand_bytes(const VisionConfig& cfg, int lm_d_model);
    size_t taken_bytes() const;

    // Encode an image from file path. Blocks on stream sync.
    [[nodiscard]] bool set_image(const std::string& path, cudaStream_t stream);

    // Encode an image from memory buffer. Blocks on stream sync.
    [[nodiscard]] bool set_image_from_memory(std::span<const uint8_t> data, cudaStream_t stream);

    void clear_image() { has_input_ = false; }

    // --- Per-request binding API (server batched path) -------------------
    // CPU-only preprocess (decode/resize/normalize) — safe to call off the
    // batch worker (e.g. an HTTP handler thread). Fills `out` with FP16 pixels; a SafeTensors gemma4v
    // tower keeps the aspect ratio and sets out.grid_h / grid_w / tokens (gemma4v_preprocess).
    [[nodiscard]] bool preprocess(std::span<const uint8_t> data, ImageData& out) const;
    // Encodes into the caller's `out` buffer via the STABLE scratch d_embeddings_ first, then
    // copies out (the encoder's CUDA graph is keyed on the output pointer, so a per-request
    // output would force a full recapture every image). Serialized: caller MUST be the sole GPU
    // driver (batch worker). Writes image_tokens(img) rows.
    [[nodiscard]] bool encode_to(const ImageData& img, half* out, cudaStream_t stream);
    // Soft tokens of a preprocessed picture: its own count, else the square's.
    int image_tokens(const ImageData& img) const noexcept;
    size_t embeddings_bytes(int tokens) const noexcept {
        return static_cast<size_t>(tokens) * static_cast<size_t>(lm_d_) * sizeof(half);
    }
    size_t embeddings_bytes() const noexcept { return embeddings_bytes(num_image_tokens()); }
    int lm_d() const noexcept { return lm_d_; }

    // Accessors
    bool is_available() const noexcept { return encoder_ != nullptr; }
    bool has_input() const noexcept { return has_input_; }
    half* embeddings() const noexcept { return d_embeddings_.data(); }
    int num_image_tokens() const noexcept { return model_ ? model_->config.num_image_tokens : 0; }
    // Soft tokens of the largest picture the tower takes (aspect budget, else the square).
    int max_image_tokens() const noexcept { return model_ ? model_->config.max_image_tokens() : 0; }
    // Soft tokens of the image set_image encoded (global C-API / imp-cli path).
    int input_tokens() const noexcept { return input_tokens_ > 0 ? input_tokens_ : num_image_tokens(); }
    int32_t soft_token_id() const noexcept { return soft_token_id_; }
    MmprojImageTokens image_tokens() const noexcept {
        return {soft_token_id_, boi_id_, eoi_id_, num_image_tokens()};
    }
    const VisionModel* vision_model() const noexcept { return model_; }
    // A SafeTensors checkpoint's Gemma-4 tower (init_from_tower), not a GGUF mmproj: its pictures
    // render through the model's own chat template, as HF Gemma4Processor does (B-177).
    [[nodiscard]] bool checkpoint_gemma4v() const noexcept {
        return encoder_ && model_ && !owned_ && model_->config.is_gemma4v;
    }

private:
    std::unique_ptr<VisionModel> owned_;  // the mmproj tower; a checkpoint's tower stays the Model's
    VisionModel* model_ = nullptr;
    std::unique_ptr<VisionEncoder> encoder_;
    size_t taken_bytes_ = 0;

    StableSpan<half> d_embeddings_;  // engine arena slice
    StableSpan<half> d_pixels_;      // engine arena slice
    size_t d_pixels_size_ = 0;

    bool has_input_ = false;
    int input_tokens_ = 0;  // soft tokens of the last encode (d_embeddings_ rows)
    int lm_d_ = 0;          // LLM embedding dim (vision embeddings are [tokens, lm_d_])
    int32_t soft_token_id_ = -1;
    int32_t boi_id_ = -1;
    int32_t eoi_id_ = -1;

    [[nodiscard]] bool init_encoder_(int lm_d, Model* text_model, cudaStream_t stream);
    void drop_model_();

    // Internal: upload pixels and encode
    [[nodiscard]] bool encode_image(const ImageData& img, cudaStream_t stream);
    [[nodiscard]] bool preprocess_rgb_(const uint8_t* rgb, int width, int height, ImageData& out) const;
};

// Arena demand for the mmproj vision path, answerable before the file is loaded.
size_t vision_mmproj_arena_bytes(const std::string& mmproj_path, int lm_d_model);

}  // namespace imp
