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

struct Fp8BlockCounts {
    int requantized = 0;             // dense weights now E4M3 + one F32 `<m>.weight_scale`
    int widened = 0;                 // MoE experts now host BF16
    size_t widened_extra_bytes = 0;  // bytes the BF16 copies add over the E4M3 file
};

// Every pair in `map` (host copies malloc'd, appended to `owned`), grid erased:
// - dense weight: requantized to E4M3 with one scale (amax / 448), the Modelopt per-tensor form; its native
//   FP8 prefill and decode serve it at 1 byte per element. Qwen3-4B-FP8 against BF16 + FP8 decode copy
//   (#3492): decode-step PPL 18.0906 -> 18.0883, own VRAM 11324 -> 4898 MiB, pp512 29142 -> 48506 tok/s.
// - `.experts.` weight: widened to BF16 (no MoE expert path checked on per-tensor FP8).
// `mtp.*` stays for the MTP head's own FP8 path. Throws on a grid no edge explains, on a
// `.weight_scale_inv` left without an E4M3 weight or beside a `.weight_scale`, and when the copies do not
// fit in free host RAM (`host_ram_spares`).
[[nodiscard]] Fp8BlockCounts convert_fp8_block_pairs(std::unordered_map<std::string, Tensor>& map,
                                                     std::vector<void*>& owned);

// BF16 [rows, cols] -> E4M3 `dst` + FP32 grid `scales` [rows / b, cols / b] (rows, cols multiples of b): tile
// scale = amax / 448 (1 on an all-zero tile), dequant = e4m3 * scale, the `weight_scale_inv` form of
// gemv_fp8_block_moe. Qwen4-35B-A3B MTP experts: 1.5 GiB BF16 -> 768 MiB E4M3.
void quantize_bf16_fp8_blocks(const uint16_t* src, int64_t rows, int64_t cols, int b, uint8_t* dst,
                              float* scales);

}  // namespace imp
