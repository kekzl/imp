#pragma once

// diagnostics.mtp_alt_probe (roadmap row 128): extra tokens a rank-2 MTP draft per position would have
// verified. A one-token sibling at the first rejected position j accepts it iff the head's best non-draft
// token there equals the target's token: +1 emitted per hit, no other position can add one.

#include "compute/mtp_workspace_bytes.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>

namespace imp {

inline constexpr int kMtpAltProbeDepth = kMtpMaxChainK;  // the deepest device chain
// Draft rows of one pass the top-2 scratch holds (the head pass stages up to this many drafts).
inline constexpr int kAltTop2Rows = kMtpChainSlots * kMtpMaxChainK;
inline constexpr int kMtpAltProbeLogEvery = 64;

// Row `row` of the top-2 scratch (2 ints per row), nullptr with the probe off or past its rows.
[[nodiscard]] constexpr int32_t* alt_top2_row(int32_t* base, int row) {
    return base != nullptr && row >= 0 && row < kAltTop2Rows ? base + (2 * static_cast<std::ptrdiff_t>(row))
                                                             : nullptr;
}

struct MtpAltProbe {
    long long verifies = 0;  // scored: greedy MTP verifies with a rank-2 record for every draft
    long long emitted = 0;   // their emitted tokens (accepted + 1)
    long long drafted = 0;
    long long full = 0;      // every draft accepted
    long long hits = 0;      // rank-2 token at the first rejected position == the target's token
    long long unscored = 0;  // no record for the chain, or a stop / think boundary cut the accept loop
    std::array<long long, kMtpAltProbeDepth> miss_at{}, hit_at{};
    long long logged_at = 0;  // verifies at the last summary line
};

// The head's best token other than the draft from its top-2 (r1, r2); -1 when the record holds neither
// (stale scratch or a failed top-2 pass): rank 1 must be the greedy draft.
[[nodiscard]] constexpr int32_t mtp_alt_token(int32_t r1, int32_t r2, int32_t draft) {
    if (r1 == draft)
        return r2;
    return r2 == draft ? r1 : -1;
}

// draft[0, nd), target[0, nd]: the verify's token per row, alt[j]: mtp_alt_token at position j,
// matched: drafts the accept loop took. False = unscored.
[[nodiscard]] inline bool mtp_alt_probe_score(MtpAltProbe& p, std::span<const int32_t> draft,
                                              const int32_t* target, std::span<const int32_t> alt,
                                              int matched) {
    const int nd = static_cast<int>(draft.size());
    int m = 0;
    while (m < nd && draft[m] == target[m])
        ++m;
    const bool known = alt.size() >= draft.size() &&
                       std::all_of(alt.begin(), alt.begin() + nd, [](int32_t t) { return t >= 0; });
    if (nd == 0 || !known || m != matched) {
        ++p.unscored;
        return false;
    }
    ++p.verifies;
    p.emitted += m + 1;
    p.drafted += nd;
    if (m == nd) {
        ++p.full;
        return true;
    }
    const auto pos = static_cast<size_t>(std::min(m, kMtpAltProbeDepth - 1));
    ++p.miss_at[pos];
    if (alt[m] == target[m]) {
        ++p.hits;
        ++p.hit_at[pos];
    }
    return true;
}

// One summary line: totals, extra tokens per verify (hits / verifies), then 1-based position:miss/hit.
inline std::string mtp_alt_probe_line(const MtpAltProbe& p) {
    const double v = p.verifies > 0 ? static_cast<double>(p.verifies) : 1.0;
    char buf[256];
    std::snprintf(buf, sizeof(buf),
                  "[mtp-alt-probe] verifies=%lld drafted=%lld emitted=%lld full=%lld hits=%lld unscored=%lld "
                  "emitted/verify=%.3f extra/verify=%.3f at(miss/hit):",
                  p.verifies, p.drafted, p.emitted, p.full, p.hits, p.unscored,
                  static_cast<double>(p.emitted) / v, static_cast<double>(p.hits) / v);
    std::string line = buf;
    for (int j = 0; j < kMtpAltProbeDepth; ++j) {
        if (p.miss_at[static_cast<size_t>(j)] == 0)
            continue;
        std::snprintf(buf, sizeof(buf), " %d:%lld/%lld", j + 1, p.miss_at[static_cast<size_t>(j)],
                      p.hit_at[static_cast<size_t>(j)]);
        line += buf;
    }
    return line;
}

}  // namespace imp
