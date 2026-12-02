// Inkling2's vision tower on the media side: load, the CPU half of an image request, the encode at the
// first prefill chunk, and the Qwen-style dispatch between Inkling2 and Qwen3-VL/InternVL.

#include "runtime/media/media_frontend.h"

#include "core/logging.h"
#include "memory/buffer.h"
#include "model/image_placeholders.h"
#include "model/model.h"
#include "model/tokenizer.h"
#include "runtime/config.h"
#include "runtime/request.h"
#include "vision/image_decode.h"
#include "vision/image_processor.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

namespace imp {

void MediaFrontend::load_inkling_vision() {
    if (svc_.model->config().arch != ModelArch::INKLING2 || svc_.model->inkling_dir.empty() ||
        !svc_.model->tokenizer())
        return;
    if (svc_.rc.runtime.no_vision) {
        IMP_LOG_INFO("runtime.no_vision: inkling vision tower not loaded (1133 MiB), text only");
        return;
    }
    auto v = std::make_unique<InklingVision>();
    const int32_t pad = svc_.model->tokenizer()->find_token(
        std::string(vision_prompt_layout(VisionFamily::Inkling2).image_pad));
    if (pad < 0 || !v->load(svc_.model->inkling_dir, svc_.vram)) {
        IMP_LOG_WARN("inkling2_loop: vision tower not loaded, continuing text-only");
        return;
    }
    qwen_image_pad_id_ = pad;
    inkling_vision_ = std::move(v);
}

bool MediaFrontend::preprocess_image_qwen(std::span<const uint8_t> data, QwenPatches& out) const {
    if (inkling_vision_)
        return inkling_preprocess_image_(data, out);
    return qwen_vision_.is_ready() && qwen_vision_.preprocess(data, out);
}

int MediaFrontend::image_tokens_of(const QwenPatches& patches) const {
    if (inkling_vision_)
        return patches.tokens;
    return qwen_vision_.merged_tokens_of(patches);
}

bool MediaFrontend::inkling_preprocess_image_(std::span<const uint8_t> data, QwenPatches& out) const {
    DecodedImage img;
    if (!inkling_vision_ || !decode_image(data, img) || img.width < 1 || img.height < 1)
        return false;
    int rows = 0, cols = 0;
    inkling_vision_->grid(img.height, img.width, rows, cols);
    // The checkpoint's processor never resizes; a picture over the encoder's token budget is
    // box-averaged down to the largest size that fits.
    int w = img.width, h = img.height;
    while (rows * cols > InklingVision::kMaxTokens) {
        const double s = std::sqrt(static_cast<double>(InklingVision::kMaxTokens) / (rows * cols)) * 0.999;
        w = std::max(1, static_cast<int>(w * s));
        h = std::max(1, static_cast<int>(h * s));
        inkling_vision_->grid(h, w, rows, cols);
    }
    out = QwenPatches{};
    if (w == img.width && h == img.height) {
        out.rgb = std::move(img.rgb);
    } else {
        out.rgb.resize(static_cast<size_t>(w) * h * 3);
        for (int y = 0; y < h; ++y) {
            const int y0 = static_cast<int>(static_cast<int64_t>(y) * img.height / h);
            const int y1 = std::max(y0 + 1, static_cast<int>(static_cast<int64_t>(y + 1) * img.height / h));
            for (int x = 0; x < w; ++x) {
                const int x0 = static_cast<int>(static_cast<int64_t>(x) * img.width / w);
                const int x1 = std::max(x0 + 1,
                                        static_cast<int>(static_cast<int64_t>(x + 1) * img.width / w));
                uint32_t acc[3] = {0, 0, 0};
                for (int yy = y0; yy < y1; ++yy)
                    for (int xx = x0; xx < x1; ++xx)
                        for (int ch = 0; ch < 3; ++ch)
                            acc[ch] += img.rgb[(static_cast<size_t>(yy) * img.width + xx) * 3 + ch];
                const uint32_t n = static_cast<uint32_t>((y1 - y0) * (x1 - x0));
                for (int ch = 0; ch < 3; ++ch)
                    out.rgb[(static_cast<size_t>(y) * w + x) * 3 + ch] = static_cast<uint8_t>(
                        (acc[ch] + n / 2) / n);
            }
        }
    }
    out.px_h = h, out.px_w = w;
    out.grid_h = rows, out.grid_w = cols;
    out.tokens = rows * cols;
    out.features = 3;
    return true;
}

bool MediaFrontend::inkling_encode_images(Request& req, int resume, cudaStream_t stream) {
    if (!inkling_vision_ || req.qwen_patches.empty())
        return true;
    const std::vector<std::shared_ptr<QwenPatches>> pics = std::move(req.qwen_patches);
    req.qwen_patches.clear();  // host pixels are not needed after this call
    std::vector<int> counts;
    for (const auto& p : pics)
        counts.push_back(p ? p->tokens : 0);
    // Prompt positions of the image tokens, in order: picture k owns the next tokens-of-k of them.
    const auto plan = image_pad_positions(req.input_tokens, qwen_image_pad_id_, counts);
    if (!plan) {
        IMP_LOG_ERROR("inkling2_loop: request %d: %s, cancelled", req.id, plan.error().c_str());
        return false;
    }
    const std::vector<int>& at = *plan;
    const size_t total = at.size();
    const size_t dim = static_cast<size_t>(inkling_vision_->config().out);
    auto emb = std::make_shared<Buffer>(Buffer::device(total * dim * sizeof(half)));
    if (!*emb) {
        IMP_LOG_ERROR("inkling2_loop: request %d: no device memory for %zu image tokens, cancelled", req.id,
                      total);
        return false;
    }
    size_t off = 0, encoded = 0;
    for (const auto& p : pics) {
        const size_t n = static_cast<size_t>(p->tokens);
        // Rows before the resumed position are never read: the forward kept that prefix.
        if (at[off + n - 1] >= resume) {
            if (!inkling_vision_->encode(p->rgb.data(), p->px_h, p->px_w, emb->as<half>() + off * dim,
                                         stream)) {
                IMP_LOG_ERROR("inkling2_loop: request %d picture encode failed, cancelled", req.id);
                return false;
            }
            ++encoded;
        }
        off += n;
    }
    req.vision_emb = std::move(emb);
    req.vision_token_id = qwen_image_pad_id_;
    req.n_vision_tokens = static_cast<int>(total);
    IMP_LOG_INFO("inkling2_loop: seq %d, %zu picture(s), %zu image tokens, %zu encoded", req.id, pics.size(),
                 total, encoded);
    return true;
}

}  // namespace imp
