#pragma once

// Bounded chunked-prefill K/V (fa2_kv_window.h): the past is gathered to FP16 one window at a time and
// FA2 carries its online-softmax state from window to window, so the FP16 scratch is window + chunk rows,
// not the whole context. CUDA-free: the CPU lane tests the plan, the KV pool clamp sizes the scratch.

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <vector>

namespace imp {

// FA2 KV tile (Bkv of every fmha_sm120_fa2 instance): window bases stay on tile bounds, so the windowed
// scan visits the same tiles in the same order as one call.
inline constexpr int kFa2KvTileRows = 64;
// FP16 bytes per plane (K or V) of one window: Qwen4-35B-A3B (2 kv heads x 256) 57344 rows, Qwen3.8-27B
// (4 x 256) 28672. 56 MiB: window + an 8192 / 4096-row chunk fill one 64 MiB scratch grow step.
inline constexpr size_t kKvWindowPlaneBytes = size_t{56} << 20;

// Rows per window: the plane budget over one FP16 row, a multiple of lcm(KV tile, KV block) (the gather
// starts each window at a block-table entry), at least one such step.
constexpr int kv_window_rows(int nkv, int hd, int kv_block, size_t plane_bytes = kKvWindowPlaneBytes) {
    if (nkv <= 0 || hd <= 0 || kv_block <= 0)
        return 0;
    const int step = std::lcm(kFa2KvTileRows, kv_block);
    const size_t row = static_cast<size_t>(nkv) * static_cast<size_t>(hd) * 2;
    const size_t steps = plane_bytes / row / static_cast<size_t>(step);
    return static_cast<int>(steps > 0 ? steps : 1) * step;
}

struct KvWindow {
    int base = 0;  // absolute row of the window's first K/V row
    int end = 0;   // absolute end (exclusive); the last window ends at att_off + n
};

// Windows over the past [0, att_off) plus the chunk's n rows: [k*window, (k+1)*window) while the past fills
// them, then one last window from the past tail through the chunk. window <= 0: one window.
inline std::vector<KvWindow> plan_kv_windows(int att_off, int n, int window) {
    std::vector<KvWindow> w;
    const int last_base = window > 0 ? (att_off / window) * window : 0;
    for (int b = 0; b < last_base; b += window)
        w.push_back({b, b + window});
    w.push_back({last_base, att_off + n});
    return w;
}

// FP16 rows per plane the windowed chunk needs: its longest window.
constexpr int kv_window_scratch_rows(int att_off, int n, int window) {
    if (window <= 0 || att_off < window)
        return att_off + n;
    return std::max(window, att_off + n - ((att_off / window) * window));
}

}  // namespace imp
