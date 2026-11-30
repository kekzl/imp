#pragma once

// Which vision tower takes an image through the C API (imp_set_image*, imp_add_image*). Inkling-2
// encodes per request inside imp-server only; it took the mmproj route and failed with
// IMP_ERROR_INTERNAL naming --mmproj (audit V-10).

#include "imp/imp.h"

namespace imp {

enum class ImageTower { None, Mmproj, Qwen, Inkling };

struct ImageEntryVerdict {
    ImpError error = IMP_SUCCESS;
    const char* why = "";  // logged on refusal
};

// append: imp_add_image* (a second picture behind the pending one).
[[nodiscard]] ImageEntryVerdict image_entry_verdict(ImageTower tower, bool append) noexcept;

}  // namespace imp
