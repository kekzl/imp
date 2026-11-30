#pragma once

// Reading an FP8 checkpoint as a quantization SOURCE: DeepSeek-V3 and Qwen3.8's FP8 line ship
// only this way, and the tool's accepted set was BF16/F16.
// Both conventions store an E4M3 weight [N,K] beside a weight_scale_inv block-scale grid
// [N/B,K/B] (a scale multiplies its whole BxB tile); only the scale dtype differs (F32 vs BF16),
// B=128 in both. B is DERIVED from the two shapes, not assumed, since a wrong tile stride still
// loads and generates, just wrong.
// Modelopt FP8 instead stores one scalar weight_scale per tensor (runtime: pre_dequant_phase0);
// fp8_tensor_scaled_to_fp16 reads that form.

#include "model/safetensors_raw.h"

#include <cstdint>
#include <string>
#include <expected>
#include <map>
#include <set>
#include <vector>

namespace imp::quantize {

// True for the FP8 dtypes safetensors spells for E4M3. E5M2 is deliberately
// absent: no checkpoint seen stores weights in it, and guessing would decode
// a different exponent bias into plausible-looking garbage.
bool is_fp8_e4m3_dtype(const std::string& dtype);

// One E4M3 byte as a float. Exposed for the test: the bit layout is the part
// that cannot be checked by looking at a converted checkpoint.
float e4m3_to_float(uint8_t bits);

// The square block edge B implied by a weight [N, K] and a scale grid
// [ceil(N/B), ceil(K/B)]. Returns 0 when no single B explains both dimensions,
// which is the caller's signal to refuse rather than to pick one.
int derive_block_edge(int64_t n, int64_t k, int64_t scale_rows, int64_t scale_cols);

// Widen an FP8 weight to FP16 by multiplying each value with its block scale.
// Returns N*K FP16 values, or the error text on any shape or dtype mismatch.
// A partially converted buffer is not a value this can return.
[[nodiscard]] std::expected<std::vector<uint16_t>, std::string> fp8_block_scaled_to_fp16(
    const RawTensor& weight, const RawTensor& scale_inv);

// #2473: Modelopt-style FP8, one scalar weight_scale ([] or [1]) for the whole tensor.
[[nodiscard]] bool is_per_tensor_scale(const RawTensor& scale);
[[nodiscard]] std::expected<std::vector<uint16_t>, std::string> fp8_tensor_scaled_to_fp16(
    const RawTensor& weight, const RawTensor& scale);

// E4M3 `<m>.weight` paired with `<m>.weight_scale_inv` (block grid) or a scalar `<m>.weight_scale`.
// consumed: the paired scales plus a per-tensor weight's `<m>.input_scale`; none reaches the output
// (the NVFP4 writer emits its own `.weight_scale`).
struct Fp8Pairing {
    std::map<std::string, const RawTensor*> scale_of;
    std::set<std::string> consumed;
    std::vector<std::string> unpaired;  // E4M3 weight without a scale: copied through
    // Q-7 (#3409): E4M3 weight beside a non-scalar `.weight_scale` (per-channel [N,1]): refused, since
    // copied through raw it carries a scale the NVFP4 declaration routes as a micro-scale sibling.
    std::vector<std::string> unsupported_scale;
    size_t n_block = 0, n_tensor = 0;
};
[[nodiscard]] Fp8Pairing pair_fp8_scales(const std::map<std::string, const RawTensor*>& by_name);

// Q-5 (#3409): an unscaled F16/BF16/F32 tensor -> host FP16 bits (__float2half rounding), shared by
// the AWQ planner and the writer. Any other dtype is an error: read as BF16 it was 2x its bytes.
[[nodiscard]] std::expected<std::vector<uint16_t>, std::string> raw_to_fp16(const RawTensor& t);

// Per-tensor when is_per_tensor_scale(scale), else block-scaled.
[[nodiscard]] std::expected<std::vector<uint16_t>, std::string> fp8_scaled_to_fp16(const RawTensor& weight,
                                                                                   const RawTensor& scale);

}  // namespace imp::quantize
