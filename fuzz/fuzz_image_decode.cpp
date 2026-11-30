// Image decoder (AUDIT_SURFACES_2026_11_30 V-2, V-12): decode_image() on the bytes of an image or
// video-frame request part, PNG (stb) and JPEG (libjpeg-turbo). Every header field is attacker-chosen.
// Non-zero when a decoded picture breaks the side / area caps or its buffer size.

#include "fuzz_targets.h"
#include "fuzz_common.h"

#include "vision/image_decode.h"

#include <cstdint>
#include <new>
#include <span>

extern "C" int imp_fuzz_image_decode(const uint8_t* data, size_t size) {
    imp_fuzz::quiet_logs();
    if (size > imp_fuzz::kMaxInput)
        return 0;
    try {
        imp::DecodedImage img;
        if (!imp::decode_image(std::span<const uint8_t>(data, size), img))
            return img.rgb.empty() ? 0 : 1;
        const int64_t px = static_cast<int64_t>(img.width) * img.height;
        if (img.width < 1 || img.height < 1 || img.width > 16384 || img.height > 16384 ||
            px > imp::kMaxImagePixels || img.rgb.size() != static_cast<size_t>(px) * 3)
            return 1;
    } catch (const std::bad_alloc&) {}
    return 0;
}

#ifndef IMP_FUZZ_NO_ENTRY
extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    // libFuzzer has no return-value channel for an invariant: abort instead.
    if (imp_fuzz_image_decode(data, size) != 0)
        __builtin_trap();
    return 0;
}
#endif
