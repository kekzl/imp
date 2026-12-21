#pragma once

// Masked verify economics (row 125): a sampled constrained verify builds one host mask per masked row,
// eager builds one per token. Per request, over its MTP-drafted masked verifies.

#include "runtime/spec_gates.h"

#include <algorithm>

namespace imp {

struct MaskedVerifyTally {
    int verifies = 0;
    long long drafted = 0, masked = 0, emitted = 0;
    double wall_ms = 0;  // verify host wall
    // Host mask build per row without each verify's slowest row: one row's pageable H2D waits for the
    // verify forward (tool_required, Qwen3.8: 4.65 ms per row timed, 1.14 ms built on the CPU).
    double clean_ms = 0;
    long long clean_rows = 0;
};

// One verify: drafts, masked rows, emitted tokens, host wall, its row mask timings summed and the slowest.
struct MaskedVerifyStep {
    int drafted = 0, masked = 0, emitted = 0;
    double wall_ms = 0, mask_sum_ms = 0, mask_max_ms = 0;
};

inline void masked_verify_count(MaskedVerifyTally& t, const MaskedVerifyStep& s) {
    t.verifies++;
    t.drafted += s.drafted;
    t.masked += s.masked;
    t.emitted += s.emitted;
    t.wall_ms += s.wall_ms;
    if (s.masked >= 2) {
        t.clean_ms += s.mask_sum_ms - s.mask_max_ms;
        t.clean_rows += s.masked - 1;
    }
}

// M = clean ms per row. Eager step estimate = (wall - masked * M) / verifies / mtp_econ_min_emit + M;
// slower than eager: wall per emitted token >= that. M = 0 equals mtp_econ_uneconomic at that floor.
[[nodiscard]] constexpr bool masked_verify_uneconomic(const MaskedVerifyTally& t, float cfg_min) {
    constexpr int kSample = 8;
    const float min_emit = mtp_econ_min_emit(t.verifies, t.drafted, cfg_min);
    if (min_emit <= 0.0f || t.verifies < kSample || t.clean_rows <= 0 || t.emitted <= 0)
        return false;
    const double row_ms = t.clean_ms / static_cast<double>(t.clean_rows);
    const double gpu_ms = std::max(0.0, t.wall_ms - (row_ms * static_cast<double>(t.masked)));
    const double eager_ms = (gpu_ms / t.verifies / min_emit) + row_ms;
    return t.wall_ms / static_cast<double>(t.emitted) >= eager_ms;
}

}  // namespace imp
