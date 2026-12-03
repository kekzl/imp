// Gemma-4 pictures and audio clips in one request (B-176). HF Gemma4Model.forward scatters image
// features at the image mask and audio features at the audio mask; here both go into one buffer,
// row k = the k-th placeholder of either id in prompt order, which splices to the same embeddings.

#include "runtime/media/media_frontend.h"

#include "core/logging.h"
#include "memory/buffer.h"
#include "model/media_block_plan.h"
#include "runtime/request.h"

#include <memory>
#include <vector>

namespace imp {

bool MediaFrontend::encode_image_audio_for_(Request& req) {
    const auto id = static_cast<unsigned long long>(req.id);
    if (!takes_image_and_audio()) {
        IMP_LOG_ERROR(
            "request %llu: pictures and audio in one request need the Gemma-4 audio and vision "
            "towers; not served",
            id);
        return false;
    }
    std::vector<int> clip_rows;
    clip_rows.reserve(req.audios.size());
    for (const auto& a : req.audios)
        clip_rows.push_back(a->n_tokens);
    std::vector<int> picture_rows;  // each picture its own count (aspect ratio, B-175)
    picture_rows.reserve(req.images.size());
    for (const auto& img : req.images)
        picture_rows.push_back(vision_.image_tokens(*img));
    const auto plan = plan_media_blocks(req.input_tokens, vision_.soft_token_id(), picture_rows,
                                        audio_.audio_token_id(), clip_rows);
    if (!plan) {
        IMP_LOG_ERROR("image + audio: %s, request %llu not served", plan.error().c_str(), id);
        return false;
    }
    size_t total = 0;
    for (const MediaBlock& b : *plan)
        total += static_cast<size_t>(b.rows);
    const auto row = static_cast<size_t>(vision_.lm_d());
    auto buf = std::make_shared<Buffer>(Buffer::device(total * row * sizeof(half)));
    if (total == 0 || !*buf)
        return false;
    for (const MediaBlock& b : *plan) {
        half* at = buf->as<half>() + (static_cast<size_t>(b.row) * row);
        const auto i = static_cast<size_t>(b.index);
        const bool ok = b.kind == MediaBlock::Kind::Image
                            ? vision_.encode_to(*req.images[i], at, svc_.decode_stream)
                            : audio_.encode_to(*req.audios[i], at, svc_.decode_stream);
        if (!ok) {
            IMP_LOG_ERROR("image + audio: %s %zu failed to encode, request %llu not served",
                          b.kind == MediaBlock::Kind::Image ? "picture" : "clip", i, id);
            return false;
        }
    }
    req.vision_emb = std::move(buf);
    req.vision_token_id = vision_.soft_token_id();
    req.vision_token_id2 = audio_.audio_token_id();
    req.n_vision_tokens = static_cast<int>(total);
    req.images.clear();  // host pixels and log-mel features are no longer needed
    req.audios.clear();
    return true;
}

}  // namespace imp
