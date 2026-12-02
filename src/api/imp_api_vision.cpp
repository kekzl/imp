// C API's image surface, split out of imp_api.cpp: that file sits at the
// 800-code-LOC hard threshold, and multi-image entry points need more room
// than a single fixed image would; each is a thin guard over Engine.

#include "api/image_entry.h"
#include "api/imp_internal.h"
#include "runtime/engine.h"

#include "core/logging.h"
#include <span>

#include <exception>

namespace imp {

ImageEntryVerdict image_entry_verdict(ImageTower tower, bool append) noexcept {
    switch (tower) {
        case ImageTower::None:
            return {IMP_ERROR_UNSUPPORTED, "model has no vision tower (Gemma-3/4 need mmproj_path)"};
        case ImageTower::Inkling:
            return {IMP_ERROR_UNSUPPORTED,
                    "Inkling-2 encodes images per request in imp-server only (image_url parts); the C API "
                    "image entry points do not reach its encoder"};
        case ImageTower::Mmproj:
            if (append)
                return {IMP_ERROR_UNSUPPORTED, "this vision tower takes one image per request"};
            return {};
        case ImageTower::Qwen:
            return {};
    }
    return {IMP_ERROR_UNSUPPORTED, "unknown vision tower"};
}

}  // namespace imp

namespace {

imp::ImageTower image_tower_of(const imp::Engine& e) {
    if (e.media().vision_family() == imp::VisionFamily::Inkling2)
        return imp::ImageTower::Inkling;
    if (e.media().has_qwen_vision())
        return imp::ImageTower::Qwen;
    return e.media().has_vision() ? imp::ImageTower::Mmproj : imp::ImageTower::None;
}

ImpError check_vision_ready(ImpContext ctx, const char* fn, bool append) {
    if (!ctx)
        return IMP_ERROR_INVALID_ARG;
    if (!ctx->engine)
        return IMP_ERROR_INTERNAL;
    const imp::ImageEntryVerdict v = imp::image_entry_verdict(image_tower_of(*ctx->engine), append);
    if (v.error != IMP_SUCCESS)
        IMP_LOG_ERROR("%s: %s", fn, v.why);
    return v.error;
}

}  // namespace

int imp_pending_image_tokens(ImpContext ctx) {
    return (ctx && ctx->engine) ? ctx->engine->media().pending_image_tokens() : 0;
}

ImpError imp_set_image(ImpContext ctx, const char* image_path) {
    if (!ctx)
        return IMP_ERROR_INVALID_ARG;
    if (!ctx->engine)
        return IMP_ERROR_INTERNAL;
    if (!image_path) {
        ctx->engine->media().clear_image();
        return IMP_SUCCESS;
    }
    if (ImpError e = check_vision_ready(ctx, "imp_set_image", false); e != IMP_SUCCESS)
        return e;
    try {
        return ctx->engine->media().set_image(image_path) ? IMP_SUCCESS : IMP_ERROR_INTERNAL;
    } catch (const std::exception& e) {
        IMP_LOG_ERROR("imp_set_image: %s", e.what());
        return IMP_ERROR_INTERNAL;
    }
}

ImpError imp_set_image_from_memory(ImpContext ctx, const uint8_t* data, size_t len) {
    if (!ctx)
        return IMP_ERROR_INVALID_ARG;
    if (!ctx->engine)
        return IMP_ERROR_INTERNAL;
    if (!data || len == 0) {
        ctx->engine->media().clear_image();
        return IMP_SUCCESS;
    }
    if (ImpError e = check_vision_ready(ctx, "imp_set_image_from_memory", false); e != IMP_SUCCESS)
        return e;
    try {
        return ctx->engine->media().set_image_from_memory(std::span(data, len)) ? IMP_SUCCESS
                                                                                : IMP_ERROR_INTERNAL;
    } catch (const std::exception& e) {
        IMP_LOG_ERROR("imp_set_image_from_memory: %s", e.what());
        return IMP_ERROR_INTERNAL;
    }
}

// Appending is Qwen3-VL-only: the mmproj tower encodes one image into a fixed
// token count, so a second one has nowhere to go. Reporting that beats keeping
// whichever image happened to be last.
ImpError imp_add_image(ImpContext ctx, const char* image_path) {
    if (!image_path)
        return IMP_ERROR_INVALID_ARG;
    if (ImpError e = check_vision_ready(ctx, "imp_add_image", true); e != IMP_SUCCESS)
        return e;
    try {
        return ctx->engine->media().add_image(image_path) ? IMP_SUCCESS : IMP_ERROR_INTERNAL;
    } catch (const std::exception& e) {
        IMP_LOG_ERROR("imp_add_image: %s", e.what());
        return IMP_ERROR_INTERNAL;
    }
}

ImpError imp_add_image_from_memory(ImpContext ctx, const uint8_t* data, size_t len) {
    if (!data || len == 0)
        return IMP_ERROR_INVALID_ARG;
    if (ImpError e = check_vision_ready(ctx, "imp_add_image_from_memory", true); e != IMP_SUCCESS)
        return e;
    try {
        return ctx->engine->media().add_image_from_memory(std::span(data, len)) ? IMP_SUCCESS
                                                                                : IMP_ERROR_INTERNAL;
    } catch (const std::exception& e) {
        IMP_LOG_ERROR("imp_add_image_from_memory: %s", e.what());
        return IMP_ERROR_INTERNAL;
    }
}
