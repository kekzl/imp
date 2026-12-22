// Image, video and audio intake (B-172 step 3), moved out of engine_qwen3vl.cpp, engine_audio.cpp
// and engine.cpp: entry points, per-request attachment and encode, the Qwen3-VL prompt layout
// (M-RoPE binding per step: runtime/qwen3vl/mrope_binder.h).

#include "runtime/media/media_frontend.h"

#include <fstream>

#include "memory/buffer.h"
#include "core/logging.h"
#include "exec/inference_state.h"
#include "runtime/config.h"
#include "runtime/engine_internal.h"
#include "model/image_placeholders.h"
#include "model/model.h"
#include "model/mrope_positions.h"
#include "model/tokenizer.h"
#include "runtime/request.h"
#include "runtime/vision_cache_keys.h"
#include "vision/video_evs.h"
#include "vision/video_evs_kernels.h"

#include <algorithm>

namespace imp {

// Placeholder id of the request's pictures: Qwen pad (video folded into it), mmproj soft token,
// audio token. Needs a content hash; otherwise the request stays out of the cache (salt path).
void MediaFrontend::bind_cache_key_tokens(Request& req) const {
    req.cache_key_tokens.clear();
    if (req.vision_content_hash == 0)
        return;
    // Images and audio in one request (B-176): one pad id cannot key both kinds; the salt path
    // (RequestSteering::prefix_salt = the hash over every picture and clip) keeps them apart.
    if ((!req.images.empty() && !req.audios.empty()) || req.vision_token_id2 >= 0)
        return;
    int32_t pad = -1;
    if (!req.qwen_patches.empty())
        pad = image_pad_id();
    else if (!req.images.empty())
        pad = mmproj().soft_token_id();
    else if (!req.audios.empty())
        pad = audio().audio_token_id();
    if (pad < 0)
        return;
    req.cache_key_tokens = vision_cache_key_tokens(req.input_tokens, pad, req.vision_part_hashes,
                                                   req.vision_content_hash);
}

bool MediaFrontend::init(const std::string& mmproj_path, bool lazy) {
    Model& model = *svc_.model;
    if (!mmproj_path.empty()) {
        if (!vision_.init(mmproj_path, model.config().d_model, &model, svc_.decode_stream))
            return false;
    }
    // A checkpoint's tower came in with the checkpoint, so there is no mmproj path to key off: its
    // presence IS the signal. A tower that fails to come up is not fatal, the text half of the
    // model works, and refusing to load entirely would be worse than "images are unavailable".
    // Gemma-4's serves through the mmproj pipeline; what is left is Qwen3-VL's, InternVL's or Muse's.
    if (VisionModel* tower = engine_internal::init_gemma4v_vision(vision_, model, !mmproj_path.empty(),
                                                                  svc_.decode_stream)) {
        const int budget = Qwen3VLPipeline::patch_budget(*tower, svc_.rc.runtime.vision_max_patches);
        // Lazy only when the arena is: without a growable arena a deferred
        // take commits nothing later, it just delays the upload.
        if (!qwen_vision_.init(*tower, budget, lazy)) {
            IMP_LOG_WARN("Qwen3-VL vision tower failed to initialise — continuing text-only");
        } else if (model.tokenizer()) {
            // Splice tokens come from the family layout: InternVL and Muse 1-D positions, Qwen3-VL M-RoPE.
            const VisionPromptLayout& layout = vision_prompt_layout(qwen_vision_.family());
            const std::string pad(layout.image_pad);
            qwen_image_pad_id_ = model.tokenizer()->find_token(pad);
            if (qwen_image_pad_id_ < 0)
                IMP_LOG_WARN("vision: no %s in the tokenizer, images unavailable", pad.c_str());
            qwen_video_pad_id_ = model.tokenizer()->find_token(std::string(layout.video_pad));
            qwen_vision_end_id_ = model.tokenizer()->find_token(std::string(layout.end));
        }
    }
    // Gemma-4 audio tower, same rule: a tower that fails leaves the text model serving.
    engine_internal::init_audio_pipeline(audio_, model);
    return true;
}

// ── Image entry points ────────────────────────────────────────────────

// Set-image is CPU-only for Qwen3-VL: it patchifies and stops there. That is
// what lets the caller learn the token count before tokenizing, and it keeps
// GPU work off whichever thread happened to call.
bool MediaFrontend::set_image(const std::string& path) {
    if (qwen_vision_.is_ready()) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            IMP_LOG_ERROR("Qwen3-VL: could not open image '%s'", path.c_str());
            return false;
        }
        const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)),
                                         std::istreambuf_iterator<char>());
        return set_image_from_memory(bytes);
    }
    return vision_.set_image(path, svc_.decode_stream);
}

bool MediaFrontend::set_image_from_memory(std::span<const uint8_t> data) {
    clear_image();
    return add_image_from_memory(data);
}

bool MediaFrontend::add_image(const std::string& path) {
    if (!qwen_vision_.is_ready())
        return false;  // the mmproj tower takes one image; there is nothing to add to
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        IMP_LOG_ERROR("Qwen3-VL: could not open image '%s'", path.c_str());
        return false;
    }
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return add_image_from_memory(bytes);
}

bool MediaFrontend::add_image_from_memory(std::span<const uint8_t> data) {
    if (qwen_vision_.is_ready()) {
        auto patches = std::make_shared<QwenPatches>();
        if (!qwen_vision_.preprocess(data, *patches))
            return false;
        qwen_pending_patches_.push_back(std::move(patches));
        pending_image_hash_ = combine_image_hash(pending_image_hash_, image_content_hash(data));
        return true;
    }
    // The mmproj path stores its image inside VisionPipeline, but the hash
    // has to reach the request either way: see the note at the prefill
    // guard. It holds exactly one image, so adding replaces.
    pending_image_hash_ = image_content_hash(data);
    return vision_.set_image_from_memory(data, svc_.decode_stream);
}

void MediaFrontend::clear_image() {
    qwen_pending_patches_.clear();
    pending_image_hash_ = 0;
    vision_.clear_image();
}

bool MediaFrontend::preprocess_video_qwen(std::span<const std::span<const uint8_t>> frames,
                                          std::vector<QwenPatches>& groups) const {
    if (!qwen_vision_.is_ready())
        return false;
    if (frames.size() < 2 || frames.size() > kQwenVideoMaxFrames) {
        IMP_LOG_ERROR("Qwen3-VL: a video needs 2..%zu frames, got %zu", kQwenVideoMaxFrames, frames.size());
        return false;
    }
    return qwen_vision_.preprocess_video(frames, groups);
}

void MediaFrontend::add_pending_qwen_video(std::vector<QwenPatches> groups, size_t content_hash) {
    for (auto& g : groups)
        qwen_pending_patches_.push_back(std::make_shared<QwenPatches>(std::move(g)));
    pending_image_hash_ = combine_image_hash(pending_image_hash_, content_hash);
}

int MediaFrontend::pending_image_tokens() const {
    int n = 0;
    for (const auto& p : qwen_pending_patches_)
        if (p)
            n += qwen_vision_.merged_tokens_of(*p);
    return n;
}

std::vector<int> MediaFrontend::pending_image_token_counts() const {
    std::vector<int> counts;
    counts.reserve(qwen_pending_patches_.size());
    for (const auto& p : qwen_pending_patches_)
        counts.push_back(p ? qwen_vision_.merged_tokens_of(*p) : 0);
    return counts;
}

namespace {

// EVS: scores every pruned video's tokens on the GPU, picks the kept ones on the host and
// compacts `emb` and every DeepStack tap to them; kept[v] per plan.
bool evs_prune_qwen_videos(const Qwen3VLPipeline& vision, const std::vector<VideoEvsPlan>& plans,
                           const std::vector<int>& tokens_per_item, std::shared_ptr<Buffer>& emb,
                           std::vector<std::shared_ptr<Buffer>>& deep,
                           std::vector<std::vector<int32_t>>& kept, cudaStream_t stream) {
    if (!evs_plans_match(plans, tokens_per_item)) {
        IMP_LOG_ERROR("Qwen3-VL EVS: %zu pruning plan(s) do not match the %zu encoded item(s)", plans.size(),
                      tokens_per_item.size());
        return false;
    }
    const size_t dim = static_cast<size_t>(vision.embedding_dim());
    std::vector<size_t> item_row(tokens_per_item.size() + 1, 0);
    for (size_t i = 0; i < tokens_per_item.size(); ++i)
        item_row[i + 1] = item_row[i] + static_cast<size_t>(tokens_per_item[i]);
    std::vector<size_t> score_at(plans.size() + 1, 0);
    for (size_t v = 0; v < plans.size(); ++v)
        score_at[v + 1] = score_at[v] + static_cast<size_t>(plans[v].groups * plans[v].tokens_per_group);

    // Scores on the GPU, the top-k on the host: one D2H of groups * tokens_per_group floats per video.
    Buffer d_scores = Buffer::device(score_at.back() * sizeof(float));
    if (!d_scores)
        return false;
    for (size_t v = 0; v < plans.size(); ++v)
        launch_evs_dissimilarity(emb->as<half>() + (item_row[static_cast<size_t>(plans[v].first_item)] * dim),
                                 plans[v].groups, plans[v].tokens_per_group, static_cast<int>(dim),
                                 d_scores.as<float>() + score_at[v], stream);
    std::vector<float> scores(score_at.back());
    if (cudaMemcpyAsync(scores.data(), d_scores.ptr(), scores.size() * sizeof(float), cudaMemcpyDeviceToHost,
                        stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        IMP_LOG_ERROR("Qwen3-VL EVS: dissimilarity readback failed");
        return false;
    }

    // Rows to keep, in prompt order: every image row, each pruned video's kept rows ascending.
    kept.assign(plans.size(), {});
    for (size_t v = 0; v < plans.size(); ++v)
        kept[v] = evs_kept_indices(
            evs_retention_mask(std::span<const float>(scores).subspan(score_at[v],
                                                                      score_at[v + 1] - score_at[v]),
                               plans[v].groups, plans[v].tokens_per_group, plans[v].keep));
    const std::vector<int32_t> rows = evs_gather_rows(plans, tokens_per_item, kept);

    const int n_out = static_cast<int>(rows.size());
    Buffer d_rows = Buffer::device(rows.size() * sizeof(int32_t));
    if (!d_rows || cudaMemcpyAsync(d_rows.ptr(), rows.data(), rows.size() * sizeof(int32_t),
                                   cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return false;
    auto compact = [&](std::shared_ptr<Buffer>& src) {
        auto dst = std::make_shared<Buffer>(Buffer::device(vision.embedding_bytes(n_out)));
        if (!*dst)
            return false;
        launch_gather_rows(src->as<half>(), d_rows.as<int32_t>(), n_out, static_cast<int>(dim),
                           dst->as<half>(), stream);
        src = std::move(dst);
        return true;
    };
    // `full` keeps the full-size sources alive until the sync below: the gathers read them.
    std::vector<std::shared_ptr<Buffer>> full{emb};
    full.insert(full.end(), deep.begin(), deep.end());
    if (!compact(emb))
        return false;
    for (auto& d : deep)
        if (!compact(d))
            return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        return false;
    IMP_LOG_INFO("Qwen3-VL EVS: %zu video(s), %zu -> %d vision tokens", plans.size(), item_row.back(), n_out);
    return true;
}

}  // namespace

// Turns a request's CPU-preprocessed image into its own device buffers and its
// own (t, h, w) layout. Runs on the batch worker: it drives the GPU, so it
// cannot be on an HTTP thread.
bool MediaFrontend::encode_qwen_image_for(Request& req, cudaStream_t stream) {
    if (req.qwen_patches.empty() || !qwen_vision_.is_ready() || qwen_image_pad_id_ < 0)
        return false;

    // One buffer for every image, laid out in prompt order. The kernels
    // index it by "the k-th image token in the prompt", so concatenation IS
    // the multi-image representation: no per-image indirection needed.
    std::vector<int> tokens_per_image;
    tokens_per_image.reserve(req.qwen_patches.size());
    int total_tokens = 0;
    for (const auto& p : req.qwen_patches) {
        const int n = p ? qwen_vision_.merged_tokens_of(*p) : 0;
        if (n <= 0) {
            IMP_LOG_ERROR("Qwen3-VL: image %zu produced no tokens", tokens_per_image.size());
            req.qwen_patches.clear();
            return false;
        }
        tokens_per_image.push_back(n);
        total_tokens += n;
    }
    const size_t bytes = qwen_vision_.embedding_bytes(total_tokens);
    if (bytes == 0)
        return false;

    // Per-request buffers, so two concurrent image requests cannot share one
    // encoder output. shared_ptr<Buffer> frees on the last reference, which is
    // what keeps the cancel paths from needing a lifecycle of their own.
    auto emb = std::make_shared<Buffer>(Buffer::device(bytes));
    if (!*emb)
        return false;
    const int taps = qwen_vision_.deepstack_taps();
    std::vector<std::shared_ptr<Buffer>> deep;
    deep.reserve(static_cast<size_t>(taps));
    for (int i = 0; i < taps; ++i) {
        auto b = std::make_shared<Buffer>(Buffer::device(bytes));
        if (!*b)
            return false;
        deep.push_back(std::move(b));
    }

    // The encoder workspace is sized for ONE image (runtime.vision_max_patches),
    // so the images are encoded one at a time, each writing at its own offset.
    std::vector<Qwen3VLImage> shapes;
    shapes.reserve(req.qwen_patches.size());
    size_t token_offset = 0;
    for (size_t i = 0; i < req.qwen_patches.size(); ++i) {
        const size_t elem_offset = token_offset * static_cast<size_t>(qwen_vision_.embedding_dim());
        std::vector<half*> deep_ptrs;
        deep_ptrs.reserve(deep.size());
        for (const auto& b : deep)
            deep_ptrs.push_back(b->as<half>() + elem_offset);
        Qwen3VLImage shape;
        if (!qwen_vision_.encode_patches_to(*req.qwen_patches[i], emb->as<half>() + elem_offset, deep_ptrs,
                                            shape, stream))
            return false;
        shapes.push_back(shape);
        token_offset += static_cast<size_t>(tokens_per_image[i]);
    }
    req.qwen_patches.clear();  // host pixels no longer needed

    // EVS: every pair was encoded at full size; the pruned prompt splices only the kept rows.
    std::vector<std::vector<int32_t>> kept;
    if (!req.qwen_video_evs.empty() && !qwen_vision_.plain_positions() &&
        !evs_prune_qwen_videos(qwen_vision_, req.qwen_video_evs, tokens_per_image, emb, deep, kept, stream))
        return false;

    // InternVL, Muse Glimmer: plain 1-D positions, so the layout is only the splice id and the count.
    if (qwen_vision_.plain_positions()) {
        const char* family = vision_family_name(qwen_vision_.family());
        const auto found = std::count(req.input_tokens.begin(), req.input_tokens.end(), qwen_image_pad_id_);
        if (found != total_tokens) {
            IMP_LOG_ERROR("%s: prompt reserves %lld image tokens but %zu image(s) produced %d", family,
                          static_cast<long long>(found), shapes.size(), total_tokens);
            return false;
        }
        req.vision_token_id = qwen_image_pad_id_;
        req.n_vision_tokens = total_tokens;
        IMP_LOG_INFO("%s: %zu image(s), %d image tokens", family, shapes.size(), total_tokens);
    } else if (!build_qwen_layout_(req, shapes, kept)) {
        return false;
    }
    req.vision_emb = std::move(emb);
    req.deepstack_emb = std::move(deep);
    return true;
}

// The prompt-side half: which positions hold the image, and what that costs the
// M-RoPE sequence. Kept apart from the encode because it is pure bookkeeping
// over the token ids and fails for entirely different reasons.
bool MediaFrontend::build_qwen_layout_(Request& req, const std::vector<Qwen3VLImage>& shapes,
                                       const std::vector<std::vector<int32_t>>& kept) {
    // Token types: from add_request's fold when the prompt held a video, else image pads only.
    std::vector<uint8_t> types = req.qwen_token_types;
    if (types.size() != req.input_tokens.size()) {
        types.assign(req.input_tokens.size(), kMRopeText);
        for (size_t i = 0; i < req.input_tokens.size(); ++i)
            if (req.input_tokens[i] == qwen_image_pad_id_)
                types[i] = kMRopeImage;
    }
    int found = 0;
    for (uint8_t t : types)
        found += (t != kMRopeText);
    int expected = 0;
    for (const auto& s : shapes)
        expected += s.tokens;
    for (const auto& p : req.qwen_video_evs)  // EVS: the pruned rows never reach the prompt
        expected -= (p.groups * p.tokens_per_group) - p.keep;
    if (found != expected) {
        // The prompt and the encoder describe different images. Every position
        // after the mismatch would be shifted, so this is fatal, not tolerated.
        IMP_LOG_ERROR("Qwen3-VL: prompt reserves %d image/video tokens but %zu encoded item(s) produced %d",
                      found, shapes.size(), expected);
        return false;
    }

    // One shape per image and per video frame pair, in prompt order: the k-th vision run takes
    // shapes[k]. qwen_build_mrope_positions_mm then continues the (t, h, w) sequence across runs.
    std::vector<MRopeImageGrid> items;
    items.reserve(shapes.size());
    for (const auto& s : shapes)
        items.push_back({s.grid_rows, s.grid_cols});
    // EVS: positions of the unpruned prompt, kept tokens at their own (t, h, w).
    const auto mrope = req.qwen_video_evs.empty()
                           ? qwen_build_mrope_positions_items(types, items, 0)
                           : qwen_evs_mrope_positions(types, req.input_tokens, qwen_vision_end_id_, items,
                                                      req.qwen_video_evs, kept, 0);
    if (!mrope) {
        IMP_LOG_ERROR("Qwen3-VL: %s", mrope.error().c_str());
        return false;
    }
    req.mrope_positions = std::move(mrope->pos);
    // Negative whenever the prompt held an image: it occupied more tokens
    // than it cost positions, which is what keeps generation continuing
    // where the prompt left off instead of jumping past a gap.
    req.mrope_pos_delta = mrope->next_pos - static_cast<int>(req.input_tokens.size());
    // Its own device copy: decode replays dereference this pointer, and a
    // shared one would let a concurrent request's prefill change it mid-run.
    auto delta_buf = std::make_shared<Buffer>(Buffer::device(sizeof(int)));
    if (!*delta_buf)
        return false;
    // Decode stream: a legacy-stream copy is not ordered before the forward that reads it (#2275).
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(delta_buf->ptr(), &req.mrope_pos_delta, sizeof(int),
                                       cudaMemcpyHostToDevice, svc_.decode_stream));
    req.mrope_delta_dev = std::move(delta_buf);
    req.vision_token_id = qwen_image_pad_id_;
    req.n_vision_tokens = expected;
    if (shapes.size() == 1)
        IMP_LOG_INFO("Qwen3-VL: %d image tokens (%dx%d), position delta %d", expected, shapes[0].grid_rows,
                     shapes[0].grid_cols, req.mrope_pos_delta);
    else
        IMP_LOG_INFO(
            "Qwen3-VL: %zu encoded items (%d video tokens), %d vision tokens total, position delta %d",
            shapes.size(), static_cast<int>(std::count(types.begin(), types.end(), kMRopeVideo)), expected,
            req.mrope_pos_delta);
    return true;
}

// CLI path: one pending image on the engine, moved onto the first request
// that reserves placeholders for it. The server does not use this: it sets
// `req.qwen_patches` directly, because it admits image requests concurrently.
bool MediaFrontend::attach_qwen_image(Request& req) {
    if (qwen_pending_patches_.empty() || !req.qwen_patches.empty() || req.vision_emb)
        return false;
    bool has_pad = false;
    for (int32_t t : req.input_tokens)
        if (t == qwen_image_pad_id_) {
            has_pad = true;
            break;
        }
    if (!has_pad)
        return false;  // this prompt has no image; the pending one may be a later request's
    req.qwen_patches = std::move(qwen_pending_patches_);
    req.vision_content_hash = pending_image_hash_;
    qwen_pending_patches_.clear();
    pending_image_hash_ = 0;
    return true;
}

bool MediaFrontend::encode_image_for(Request& req) {
    if (req.images.empty() || !vision_.is_available())
        return false;
    if (!req.audios.empty())
        return encode_image_audio_for_(req);  // Gemma-4 pictures + clips, one buffer (B-176)
    // One block of rows per picture, in prompt order, each its own soft-token count (Gemma-4 keeps the
    // aspect ratio): the k-th image token of the prompt takes row k (launch_replace_vision_embeddings,
    // across prefill chunks via vision_emb_offset).
    int64_t rows = 0;
    for (const auto& img : req.images)
        rows += vision_.image_tokens(*img);
    if (const std::string why = mmproj_placeholder_error(req.input_tokens, vision_.soft_token_id(), rows);
        !why.empty()) {
        IMP_LOG_ERROR("mmproj: %s, request %llu not served", why.c_str(),
                      static_cast<unsigned long long>(req.id));
        return false;
    }
    auto buf = std::make_shared<Buffer>(Buffer::device(vision_.embeddings_bytes(static_cast<int>(rows))));
    if (!*buf)
        return false;
    size_t row = 0;
    for (const auto& img : req.images) {
        if (!vision_.encode_to(*img, buf->as<half>() + (row * static_cast<size_t>(vision_.lm_d())),
                               svc_.decode_stream))
            return false;
        row += static_cast<size_t>(vision_.image_tokens(*img));
    }
    req.vision_emb = std::move(buf);
    req.vision_token_id = vision_.soft_token_id();
    req.n_vision_tokens = static_cast<int>(rows);
    req.images.clear();  // host pixels no longer needed after encode
    return true;
}

bool MediaFrontend::preprocess_image(std::span<const uint8_t> data, ImageData& out) {
    return vision_.preprocess(data, out);
}

// Audio input: features on the handler thread (AudioPipeline::preprocess), encode on the batch
// worker, spliced like mmproj images (vision_emb at the audio soft token). With pictures too the
// request goes through encode_image_for (one buffer for both, media_mixed.cpp).
bool MediaFrontend::encode_audio_for(Request& req) {
    if (req.audios.empty() || !audio_.is_ready() || !req.images.empty())
        return false;
    // One block of rows per clip, prompt order: the k-th audio token of the prompt takes row k.
    size_t total = 0;
    for (const auto& a : req.audios)
        total += static_cast<size_t>(a->n_tokens);
    const size_t row = static_cast<size_t>(audio_.lm_d());
    auto buf = std::make_shared<Buffer>(Buffer::device(total * row * sizeof(half)));
    if (total == 0 || !*buf)
        return false;
    size_t at = 0;
    for (const auto& a : req.audios) {
        if (!audio_.encode_to(*a, buf->as<half>() + (at * row), svc_.decode_stream)) {
            IMP_LOG_ERROR("audio encode failed (clip of %d frames, %d tokens)", a->n_frames, a->n_tokens);
            return false;
        }
        at += static_cast<size_t>(a->n_tokens);
    }
    req.vision_emb = std::move(buf);
    req.vision_token_id = audio_.audio_token_id();
    req.n_vision_tokens = static_cast<int>(total);
    req.audios.clear();
    return true;
}

}  // namespace imp
