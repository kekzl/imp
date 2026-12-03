#pragma once

#include "core/tensor.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace imp {

// Block-scaled FP8 (Qwen3 / Qwen3.8 FP8 releases, DeepSeek-V3): an F8_E4M3 `<m>.weight` [N,K] beside a
// `<m>.weight_scale_inv` grid [ceil(N/B), ceil(K/B)] (BF16, F16 or F32); each scale multiplies its B x B
// tile.

// The edge B that explains both dimensions, else 0 (a wrong stride loads and generates, just wrong).
[[nodiscard]] int derive_fp8_block_edge(int64_t n, int64_t k, int64_t scale_rows, int64_t scale_cols);

// Widens every pair in `map` to a host BF16 weight (malloc'd, appended to `owned`) and erases the grid;
// `mtp.*` tensors stay for the MTP head's own FP8 path. Returns the pair count. Throws on a grid no edge
// explains, on a `.weight_scale_inv` left without an E4M3 weight (served unscaled it is garbage) and when
// the BF16 copies do not fit in free host RAM (`host_ram_spares`).
// `extra_bytes` (optional) grows by the bytes the BF16 copies add over the E4M3 file.
int widen_fp8_block_pairs(std::unordered_map<std::string, Tensor>& map, std::vector<void*>& owned,
                          size_t* extra_bytes = nullptr);

}  // namespace imp
