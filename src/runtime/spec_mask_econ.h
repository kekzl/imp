#pragma once

// Masked verify economics (row 125): a sampled constrained verify builds one host mask per masked row,
// eager builds one per token. Per request, over its MTP-drafted masked verifies.

#include "runtime/spec_gates.h"

namespace imp {

struct MaskedVerifyTally {
    int verifies = 0;
    long long drafted = 0, masked = 0, emitted = 0;
    double wall_ms = 0, mask_ms = 0;  // verify host wall, of it the row mask builds
};

inline void masked_verify_count(MaskedVerifyTally& t, int drafted, int masked, int emitted, double wall_ms,
                                double mask_ms) {
    t.verifies++;
    t.drafted += drafted;
    t.masked += masked;
    t.emitted += emitted;
    t.wall_ms += wall_ms;
    t.mask_ms += mask_ms;
}

// Eager step estimate = unmasked verify wall / the MTP break-even emitted (mtp_econ_min_emit), plus one
// mask. Slower than eager: wall per emitted token >= that. mask_ms = 0 reduces to mtp_econ_uneconomic.
[[nodiscard]] constexpr bool masked_verify_uneconomic(const MaskedVerifyTally& t, float cfg_min) {
    constexpr int kSample = 8;
    const float min_emit = mtp_econ_min_emit(t.verifies, t.drafted, cfg_min);
    if (min_emit <= 0.0f || t.verifies < kSample || t.masked <= 0 || t.emitted <= 0)
        return false;
    const double eager_ms = (t.wall_ms - t.mask_ms) / t.verifies / min_emit + t.mask_ms / t.masked;
    return t.wall_ms / static_cast<double>(t.emitted) >= eager_ms;
}

}  // namespace imp
