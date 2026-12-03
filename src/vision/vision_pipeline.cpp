#include "vision/vision_pipeline.h"
#include "memory/device_owned.h"
#include "memory/engine_arena.h"
#include "vision/gemma4v_vision_load.h"
#include "vision/qwen3vl_vision_upload.h"
#include "vision/vision_loader.h"
#include "vision/image_decode.h"
#include "vision/image_processor.h"
#include "model/model.h"
#include "model/tokenizer.h"

#include <algorithm>
#include <cmath>
#include <tuple>
#include <vector>

namespace imp {

// Arena slices: the arena releases wholesale on close, so this only drops
// pointers (F-12).
VisionPipeline::~VisionPipeline() {
    d_embeddings_ = {};
    d_pixels_ = {};
}

// Everything the T2 arena owes the mmproj (Gemma-3/Gemma-4v) path: SigLIP tower plus
// pipeline/encoder workspace. Engine::init asks this one question before the arena opens;
// the probe runs the real loader in counting mode, so the answer cannot drift from what
// warmup takes.
size_t vision_mmproj_arena_bytes(const std::string& mmproj_path, int lm_d_model) {
    VisionConfig cfg;
    int probed_lm_d = 0;
    const size_t tower = vision_gguf_probe(mmproj_path, &cfg, &probed_lm_d);
    if (tower == 0)
        return 0;
    const int lm_d = probed_lm_d > 0 ? probed_lm_d : lm_d_model;
    return tower + VisionPipeline::demand_bytes(cfg, lm_d);
}

size_t VisionPipeline::taken_bytes() const {
    return taken_bytes_ + (encoder_ ? encoder_->taken_bytes() : 0);
}

size_t VisionPipeline::demand_bytes(const VisionConfig& cfg, int lm_d_model) {
    // Largest picture: the square, or the gemma4v aspect budget (280 tokens, 2520 patches).
    size_t total = static_cast<size_t>(cfg.max_image_tokens()) * lm_d_model * sizeof(half);  // embeddings
    total += static_cast<size_t>(3) * cfg.max_pixels() * sizeof(half);                       // pixels
    return total + VisionEncoder::demand_bytes(cfg);
}

bool VisionPipeline::init(const std::string& mmproj_path, int lm_d_model, Model* text_model,
                          cudaStream_t stream) {
    taken_bytes_ = 0;

    owned_ = load_vision_gguf(mmproj_path);
    model_ = owned_.get();
    if (!model_) {
        IMP_LOG_ERROR("Failed to load vision model: %s", mmproj_path.c_str());
        return false;
    }
    return init_encoder_(model_->lm_d_model > 0 ? model_->lm_d_model : lm_d_model, text_model, stream);
}

bool VisionPipeline::init_from_tower(VisionModel& tower, Model* text_model, cudaStream_t stream) {
    taken_bytes_ = 0;
    if (!tower.config.is_gemma4v || tower.lm_d_model <= 0) {
        IMP_LOG_ERROR("Vision: init_from_tower takes a loaded gemma4v tower");
        return false;
    }
    if (!tower.patch_embd_w.on_device) {
        const auto up = upload_vision_tower_tensors(tower, gemma4v_visit_vision_tensors);
        if (!up) {
            IMP_LOG_ERROR("Vision: %s", up.error().c_str());
            return false;
        }
        taken_bytes_ += *up;
    }
    model_ = &tower;
    return init_encoder_(tower.lm_d_model, text_model, stream);
}

void VisionPipeline::drop_model_() {
    encoder_.reset();
    model_ = nullptr;
    owned_.reset();
}

bool VisionPipeline::init_encoder_(int lm_d, Model* text_model, cudaStream_t stream) {
    lm_d_ = lm_d;
    encoder_ = std::make_unique<VisionEncoder>();
    if (!encoder_->init(*model_, lm_d, stream)) {
        IMP_LOG_ERROR("Failed to init vision encoder");
        drop_model_();
        return false;
    }

    // Allocate device buffer for vision embeddings
    int n_img_tokens = model_->config.max_image_tokens();  // the largest picture's rows
    size_t emb_bytes = static_cast<size_t>(n_img_tokens) * lm_d * sizeof(half);
    {
        StableSpan<std::byte> slab = engine_arena().take_bytes(emb_bytes);
        d_embeddings_ = slab.as<half>();
        if (d_embeddings_.data())
            taken_bytes_ += emb_bytes;
    }
    if (!d_embeddings_.data()) {
        IMP_LOG_ERROR("Failed to allocate vision embedding buffer (%zu bytes)", emb_bytes);
        drop_model_();
        return false;
    }

    // Pre-allocate pixel buffer to avoid per-image cudaMalloc/Free
    d_pixels_size_ = static_cast<size_t>(3) * model_->config.max_pixels() * sizeof(half);
    {
        StableSpan<std::byte> slab = engine_arena().take_bytes(d_pixels_size_);
        d_pixels_ = slab.as<half>();
        if (d_pixels_.data())
            taken_bytes_ += d_pixels_size_;
    }
    if (!d_pixels_.data()) {
        IMP_LOG_WARN("Failed to pre-allocate vision pixel buffer (%.1f MiB), will alloc per-image",
                     d_pixels_size_ / (1024.0 * 1024.0));
        d_pixels_size_ = 0;
    }

    // Resolve vision special token IDs
    Tokenizer* tok = text_model->tokenizer();
    if (tok) {
        const auto& mcfg = text_model->config();
        // Gemma-3: <image_soft_token> / <start_of_image> / <end_of_image>.
        // Gemma-4: <|image|> (repeated soft) / <|image> (begin) / <image|> (end).
        soft_token_id_ = tok->find_token("<image_soft_token>");
        if (soft_token_id_ < 0)
            soft_token_id_ = tok->find_token("<|image|>");
        if (soft_token_id_ < 0 && mcfg.vocab_size > 262144) {
            soft_token_id_ = 262144;
        }
        boi_id_ = tok->find_token("<start_of_image>");
        if (boi_id_ < 0)
            boi_id_ = tok->find_token("<|image>");
        if (boi_id_ < 0 && mcfg.vocab_size > 255999)
            boi_id_ = 255999;
        eoi_id_ = tok->find_token("<end_of_image>");
        if (eoi_id_ < 0)
            eoi_id_ = tok->find_token("<image|>");
        if (eoi_id_ < 0 && mcfg.vocab_size > 256000)
            eoi_id_ = 256000;
        IMP_LOG_INFO("Vision tokens: soft=%d, boi=%d, eoi=%d", soft_token_id_, boi_id_, eoi_id_);
    }
    // A checkpoint's config.json names the ids (Gemma-4 image_token_id / boi / eoi): it wins.
    const VisionConfig& vc = model_->config;
    for (auto [cfg_id, id, what] : {std::tuple{vc.image_token_id, &soft_token_id_, "image_token_id"},
                                    std::tuple{vc.boi_token_id, &boi_id_, "boi_token_id"},
                                    std::tuple{vc.eoi_token_id, &eoi_id_, "eoi_token_id"}}) {
        if (cfg_id < 0 || cfg_id == *id)
            continue;
        if (*id >= 0)
            IMP_LOG_WARN("Vision: config.json %s %d, tokenizer string says %d; using the config", what,
                         cfg_id, *id);
        *id = cfg_id;
    }

    IMP_LOG_INFO("Vision encoder ready: %d image tokens -> %d-dim embeddings", n_img_tokens, lm_d);
    return true;
}

int VisionPipeline::image_tokens(const ImageData& img) const noexcept {
    return img.soft_tokens(num_image_tokens());
}

bool VisionPipeline::encode_image(const ImageData& img, cudaStream_t stream) {
    const half* h_pixels = img.pixels.data();
    const int n_pixels = static_cast<int>(img.pixels.size());
    size_t pixel_bytes = static_cast<size_t>(n_pixels) * sizeof(half);
    half* d_px = d_pixels_.data();
    DeviceOwned<half> oversize;  // an image past the preallocated buffer: freed after the sync below
    if (!d_px || pixel_bytes > d_pixels_size_) {
        oversize = DeviceOwned<half>::allocate_plain(pixel_bytes);
        if (!oversize) {
            IMP_LOG_ERROR("Vision: cudaMalloc failed for %d pixels", n_pixels);
            return false;
        }
        d_px = oversize.get();
    }
    cudaMemcpyAttributes attrs{};
    attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
    attrs.srcLocHint     = { cudaMemLocationTypeHostNumaCurrent, {0} };
    attrs.dstLocHint     = { cudaMemLocationTypeDevice, {0} };
    attrs.flags          = 0;
    const cudaError_t cp = cudaMemcpyWithAttributesAsync(d_px, h_pixels, pixel_bytes, &attrs, stream);
    if (cp != cudaSuccess)
        IMP_LOG_ERROR("Vision: pixel upload failed: %s", cudaGetErrorString(cp));

    bool ok = cp == cudaSuccess &&
              encoder_->encode(d_px, d_embeddings_.data(), stream, img.grid_h, img.grid_w);
    if (const cudaError_t se = cudaStreamSynchronize(stream); se != cudaSuccess) {
        IMP_LOG_ERROR("Vision: encode sync failed: %s", cudaGetErrorString(se));
        ok = false;
    }
    oversize.reset();

    input_tokens_ = ok ? image_tokens(img) : 0;
    if (ok) {
        has_input_ = true;
        IMP_LOG_INFO("Vision: encoded image -> %d tokens", input_tokens_);
    }
    return ok;
}

bool VisionPipeline::preprocess_rgb_(const uint8_t* rgb, int width, int height, ImageData& out) const {
    const VisionConfig& c = model_->config;
    Gemma4vPreprocessConfig g;
    g.square = c.image_size;
    g.patch = c.patch_size;
    g.pooling = c.n_merge;
    g.max_soft = c.gemma4v_max_soft;
    std::copy_n(c.image_mean, 3, g.mean);
    std::copy_n(c.image_std, 3, g.std);
    return gemma4v_preprocess(rgb, width, height, g, out);
}

bool VisionPipeline::preprocess(std::span<const uint8_t> data, ImageData& out) const {
    if (!model_)
        return false;
    if (model_->config.gemma4v_max_soft <= 0)  // one fixed square
        return load_and_preprocess_image_from_memory(data, model_->config.image_size,
                                                     model_->config.image_mean, model_->config.image_std,
                                                     out);
    DecodedImage img;
    if (!decode_image(data, img)) {
        IMP_LOG_ERROR("Vision: failed to decode image from memory (%zu bytes)", data.size());
        return false;
    }
    return preprocess_rgb_(img.rgb.data(), img.width, img.height, out);
}

bool VisionPipeline::encode_to(const ImageData& img, half* out, cudaStream_t stream) {
    if (!encoder_ || !d_embeddings_.data() || !out || img.pixels.empty())
        return false;
    // Encode into the stable scratch d_embeddings_ (the encoder CUDA graph is
    // keyed on the output pointer — encoding straight into a per-request buffer
    // would recapture ~200 kernels every image), then copy to the caller buffer.
    if (!encode_image(img, stream))
        return false;
    cudaError_t e = cudaMemcpyAsync(out, d_embeddings_.data(), embeddings_bytes(image_tokens(img)),
                                    cudaMemcpyDeviceToDevice, stream);
    if (e == cudaSuccess)
        e = cudaStreamSynchronize(stream);
    // encode_image sets the legacy global has_input_ flag as a side effect; the
    // per-request path doesn't use it, so clear it to avoid leaking global state.
    has_input_ = false;
    if (e != cudaSuccess) {
        IMP_LOG_ERROR("Vision: embedding copy failed: %s", cudaGetErrorString(e));
        return false;
    }
    return true;
}

bool VisionPipeline::set_image(const std::string& path, cudaStream_t stream) {
    if (!encoder_) {
        IMP_LOG_ERROR("set_image: no vision model loaded (missing --mmproj)");
        return false;
    }

    ImageData img;
    if (model_->config.gemma4v_max_soft > 0) {
        DecodedImage raw;
        if (!decode_image_file(path, raw)) {
            IMP_LOG_ERROR("Vision: failed to load image: %s", path.c_str());
            return false;
        }
        if (!preprocess_rgb_(raw.rgb.data(), raw.width, raw.height, img))
            return false;
    } else if (!load_and_preprocess_image(path, model_->config.image_size, model_->config.image_mean,
                                          model_->config.image_std, img)) {
        return false;
    }
    return encode_image(img, stream);
}

bool VisionPipeline::set_image_from_memory(std::span<const uint8_t> data, cudaStream_t stream) {
    if (!encoder_) {
        IMP_LOG_ERROR("set_image_from_memory: no vision model loaded");
        return false;
    }

    ImageData img;
    if (!preprocess(data, img))
        return false;
    return encode_image(img, stream);
}

}  // namespace imp
