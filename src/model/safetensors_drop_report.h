#pragma once

#include "core/logging.h"

#include <cstddef>
#include <string>
#include <utility>

namespace imp {

// Header entries load_shard could not use, by reason.
struct SafetensorsDrops {
    int no_dtype = 0;
    int no_shape = 0;
    int too_many_dims = 0;
    int no_offsets = 0;
    int dtype_unsupported = 0;
    int bad_shape = 0;
    int outside_file = 0;
};

// One warning with the malformed entries by reason; false when tensors lie outside the file (cut download).
[[nodiscard]] inline bool report_dropped(const std::string& path, size_t file_size,
                                         const SafetensorsDrops& d) {
    const std::pair<const char*, int> malformed[] = {{"no_dtype", d.no_dtype},
                                                     {"no_shape", d.no_shape},
                                                     {"too_many_dims", d.too_many_dims},
                                                     {"no_offsets", d.no_offsets},
                                                     {"dtype_unsupported", d.dtype_unsupported},
                                                     {"bad_shape", d.bad_shape}};
    std::string why;
    for (const auto& [reason, n] : malformed)
        if (n > 0)
            why += " " + std::string(reason) + "=" + std::to_string(n);
    if (!why.empty())
        IMP_LOG_WARN("SafeTensors %s: dropped malformed tensors:%s", path.c_str(), why.c_str());
    if (d.outside_file > 0)
        IMP_LOG_ERROR("SafeTensors %s: %d tensors do not fit the file (%zu bytes): download it again",
                      path.c_str(), d.outside_file, file_size);
    return d.outside_file == 0;
}

}  // namespace imp
