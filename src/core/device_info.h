#pragma once

// Current-device queries, cached once per process: imp drives device 0 only (imp_context_create
// rejects device_id != 0), so one value serves every caller. A failed query stays failed.

#include <string_view>

namespace imp {

// SM count of the current device; 0 when the query failed (no device, CPU test lane).
[[nodiscard]] int device_sm_count_or_0();

// device_sm_count_or_0(), or kSm120SmCount (170) when the query failed.
[[nodiscard]] int device_sm_count();

// Compute capability as major * 10 + minor (RTX 5090: 120); 0 when the query failed.
[[nodiscard]] int device_cc();

// device_cc() >= 120: false when the query failed and on a cc < 12.0 device.
[[nodiscard]] bool device_is_sm120();

// The device runs under WSL2's WDDM driver model: /proc/version names Microsoft or WSL.
// Read once per process; false off Linux and when /proc/version is unreadable.
[[nodiscard]] bool device_under_wddm();

// The /proc/version test device_under_wddm() applies, pure for the CPU lane.
[[nodiscard]] bool proc_version_is_wsl(std::string_view proc_version);

}  // namespace imp
