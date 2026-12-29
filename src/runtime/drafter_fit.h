#pragma once

// Whether a block drafter checkpoint (speculative.dspark_model) belongs to the loaded target. Host only.

#include <string>

namespace imp {

struct DrafterTarget {
    int d_model = 0;
    int vocab_size = 0;
    int n_layers = 0;
};

// One line on what the drafter's config.json says against the target; "" = fits, or no verdict (config.json
// missing, unreadable or without the field: DSparkDrafter::load reports those as errors).
[[nodiscard]] std::string drafter_target_mismatch(const std::string& dir, const DrafterTarget& target);

}  // namespace imp
