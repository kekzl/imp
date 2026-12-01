// #2347: "library reserve MISMATCH ... measured 0 MiB" (Qwen3.8-27B) and 6 MiB (Flash-Next): the
// whole-init residual (device use minus the pool ledger) was negative, -253 MiB on the 27B, because
// a pool is counted twice; clamped to 0 it read as a measurement and was recorded for the next start.
#include "runtime/engine_internal.h"
#include "core/device_info.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <initializer_list>

namespace imp {
namespace {

constexpr size_t kMiB = size_t{1} << 20;

TEST(LibraryReserveMeasurement, NoForwardWindowIsNoMeasurement) {
    EXPECT_FALSE(engine_internal::library_reserve_measurement(SIZE_MAX, 4000 * int64_t{1 << 20}).has_value());
}

TEST(LibraryReserveMeasurement, TakesTheLargerOfWindowAndResidual) {
    auto m = engine_internal::library_reserve_measurement(500 * kMiB, 3000 * int64_t{1 << 20});
    ASSERT_TRUE(m.has_value());
    EXPECT_EQ(*m, 3000 * kMiB);
    m = engine_internal::library_reserve_measurement(7500 * kMiB, 100 * int64_t{1 << 20});
    ASSERT_TRUE(m.has_value());
    EXPECT_EQ(*m, 7500 * kMiB);
}

// The 27B start: forward window 0, residual -253 MiB. Not a measurement of 0 MiB.
TEST(LibraryReserveMeasurement, NegativeResidualIsNotAMeasurement) {
    EXPECT_FALSE(engine_internal::library_reserve_measurement(0, -253 * int64_t{1 << 20}).has_value());
    // Flash-Next: forward window 6 MiB, residual negative: 6 MiB is not the library charge either.
    EXPECT_FALSE(
        engine_internal::library_reserve_measurement(6 * kMiB, -27269 * int64_t{1 << 20}).has_value());
}

}  // namespace
}  // namespace imp

// Inkling-2-Mini, 2 x 81920: the first forward took 2048 MiB of device memory, 733 MiB of it
// context rows a tracked pool committed in the window. The residual grew by the difference only.
TEST(LibraryForwardWindow, TrackedGrowthInTheWindowIsNotALibraryClaim) {
    const int64_t mib = int64_t{1} << 20;
    const int64_t before = 0, device_growth = 2048 * mib, pool_growth = 733 * mib;
    EXPECT_EQ(imp::engine_internal::library_forward_window(before, before + device_growth - pool_growth, 0),
              static_cast<size_t>(1315 * mib));
}

// Bytes attributed outside the ledger (IMMA planes) come off as well; a window that explains
// more than the residual grew reads 0, never a wrapped size_t.
TEST(LibraryForwardWindow, NamedBytesComeOffAndTheResultNeverWraps) {
    const int64_t mib = int64_t{1} << 20;
    EXPECT_EQ(imp::engine_internal::library_forward_window(100 * mib, 900 * mib,
                                                           static_cast<size_t>(300 * mib)),
              static_cast<size_t>(500 * mib));
    EXPECT_EQ(imp::engine_internal::library_forward_window(100 * mib, 300 * mib,
                                                           static_cast<size_t>(300 * mib)),
              0u);
    EXPECT_EQ(imp::engine_internal::library_forward_window(500 * mib, 100 * mib, 0), 0u);
    // A ledger above device use before the window (negative residual) still measures the growth.
    EXPECT_EQ(imp::engine_internal::library_forward_window(-200 * mib, 300 * mib, 0),
              static_cast<size_t>(500 * mib));
}

// The default charge per driver model, against the cold-start measurements it was sized from (native
// Linux 2026-12-01, MiB, whole-init: Qwen3-8B-NVFP4 33-47, Qwen3-8B-FP8 50, Qwen3-14B-NVFP4 36-37,
// Qwen3-Coder-30B 23-27, Gemma-4-26B 87, Nemotron-3-Nano 75, Flash-Next 248-252, Qwen3.8-27B 377-404,
// Inkling-2-Mini 328-330, Looped-Qwen3.8-27B 676 at batch 19, 727 at batch 20). main charged 1536 MiB on both
// hosts.
TEST(LibraryReserveDefault, NativeCoversTheMeasuredMaxByThreeSpreads) {
    constexpr size_t kMiB = size_t{1} << 20;
    const std::initializer_list<size_t> native = {47, 50, 37, 27, 87, 75, 252, 404, 330, 727};
    const size_t max_measured = std::max(native) * kMiB;
    const size_t spread = (727 - 676) * kMiB;  // the largest start-to-start move of one model
    const size_t native_default = imp::engine_internal::library_reserve_charge(-1, /*wddm=*/false);
    EXPECT_EQ(native_default, size_t{896} * kMiB);
    EXPECT_GE(native_default, max_measured + (3 * spread));
    EXPECT_LE(native_default - max_measured, size_t{192} * kMiB);
    // WSL2/WDDM measured up to 1251 MiB (Inkling-2-Mini, 2026-11-24) and keeps 1536.
    EXPECT_EQ(imp::engine_internal::library_reserve_charge(-1, /*wddm=*/true), size_t{1536} * kMiB);
    // A pin (or the cached measurement loaded into it) wins on both hosts, 0 included.
    EXPECT_EQ(imp::engine_internal::library_reserve_charge(77, false), size_t{77} * kMiB);
    EXPECT_EQ(imp::engine_internal::library_reserve_charge(0, true), 0u);
}

TEST(LibraryReserveDefault, WslIsReadFromProcVersion) {
    EXPECT_TRUE(imp::proc_version_is_wsl("Linux version 6.6.87.2-microsoft-standard-WSL2 (root@...)"));
    EXPECT_TRUE(imp::proc_version_is_wsl("Linux version 5.10.16.3-Microsoft"));
    EXPECT_FALSE(imp::proc_version_is_wsl("Linux version 7.3.6-arch1-1 (linux@archlinux) (gcc 15.2.1)"));
    EXPECT_FALSE(imp::proc_version_is_wsl(""));
}

// The over-reserve of a default charge is an INFO (warmup re-sizes the pool to the measurement,
// #2436); a pinned over-reserve and any under-reserve past max(charge / 5, 256 MiB) WARN.
TEST(LibraryReserveDefault, VerdictSeparatesTheDefaultFromAPin) {
    using V = imp::engine_internal::LibraryReserveVerdict;
    constexpr size_t kMiB = size_t{1} << 20;
    const auto verdict = [](size_t charged, size_t measured, bool dflt) {
        return imp::engine_internal::library_reserve_verdict(charged * kMiB, measured * kMiB, dflt);
    };
    EXPECT_EQ(verdict(896, 727, true), V::Within);      // Looped-Qwen3.8-27B
    EXPECT_EQ(verdict(896, 23, true), V::DefaultOver);  // Qwen3-Coder-30B
    EXPECT_EQ(verdict(896, 23, false), V::PinnedOver);
    EXPECT_EQ(verdict(896, 1152, true), V::Within);  // 256 MiB under is the tolerance
    EXPECT_EQ(verdict(896, 1153, true), V::Under);
    EXPECT_EQ(verdict(1536, 1840, false), V::Within);  // 1536 / 5 = 307 MiB
    EXPECT_EQ(verdict(1536, 1844, false), V::Under);
}
