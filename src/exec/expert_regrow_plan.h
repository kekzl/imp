#pragma once

// Expert-cache regrow target (QuantPipeline::regrow_expert_cache_), pure over byte counts:
// tests/test_config.cpp.

#include <algorithm>
#include <cstddef>

namespace imp {

// VRAM the expert-cache regrow leaves beside the KV floor for allocations after it (library reserve and up).
inline constexpr size_t kExpertRegrowTail = 1536ULL << 20;

// Expert cache bytes after the regrow: min(budget + grow, full), or full when slack was measured and the
// shortfall fits the tail margin above the library reserve (KV, sized later, gives it back). Qwen4-35B-A3B
// + MTP head at 2.1 GiB desktop VRAM: 754 -> 768 slots, mtp_k=2 346.0 -> 361.9 tok/s.
constexpr size_t expert_regrow_target(size_t budget, size_t grow, size_t full, bool slack_measured,
                                      size_t library_reserve) {
    const size_t target = std::min(budget + grow, full);
    const size_t margin = kExpertRegrowTail > library_reserve ? kExpertRegrowTail - library_reserve : 0;
    return slack_measured && full - target <= margin ? full : target;
}

}  // namespace imp
