#pragma once

// Mixed NVFP4 + FP8 exports (roadmap rows 101, 132): the most quantization-sensitive projections
// stay FP8 E4M3 with one F32 per-tensor scale (Modelopt FP8: weight * weight_scale), the rest is
// NVFP4. A unit is a set of weights that change format together: fused siblings sharing one NVFP4
// tensor scale, or every routed expert of a layer (the runtime packs a layer's experts into one
// NVFP4 buffer per projection and never reads a partial layer). Host-only part (unit names,
// selection, byte math, score weights, output layout); the device side is fp8_keep_run.h.

#include "model/safetensors_writer.h"
#include "quant/calibration_stats.h"

#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace imp::quantize {

// "<layer>.<group>" for a weight `--fp8-budget` may keep in FP8; "" for anything else (norms,
// embeddings, lm_head, routers, shared experts, MTP head):
//   qkv | o | gate_up | down   dense self_attn / mlp projections
//   gdn_in                     linear_attn in_proj_qkv + in_proj_z (+ in_proj_qkvz), mixer.in_proj
//   gdn_ba                     linear_attn in_proj_a + in_proj_b (+ in_proj_ba)
//   gdn_out                    linear_attn.out_proj, mixer.out_proj
//   experts                    every routed expert's gate/up/down of the layer
std::string fp8_unit_of(const std::string& weight_name);

// The class a unit belongs to, for --fp8-units: "dense", "gdn", "experts"; "" for a bad unit.
std::string fp8_unit_class(const std::string& unit);
// --fp8-units: comma list of dense | gdn | experts. False sets `err`.
bool parse_fp8_unit_classes(const std::string& spec, std::set<std::string>& out, std::string& err);
// Default --fp8-units: experts stay out, the native NVFP4 MoE cache reads NVFP4 experts only
// (pre_dequant_phase3_moe.cpp cache_moe_native_nvfp4_), an FP8 layer has no measured route.
inline constexpr const char* kFp8UnitsDefault = "dense,gdn";

// --fp8-keep: comma list of units, the layer may be `*` ("*.down,27.gate_up"). False sets `err`.
bool parse_fp8_keep_list(const std::string& spec, std::vector<std::string>& out, std::string& err);
bool fp8_keep_list_matches(const std::vector<std::string>& list, const std::string& unit);

// --fp8-budget: "P" = percent over the pure NVFP4 export, "<x>MiB" / "<x>GiB" = absolute extra
// bytes (an export at another checkpoint's byte budget). Exactly one of percent / mib ends >= 0.
bool parse_fp8_budget(const std::string& v, double& percent, double& mib, std::string& err);
// The byte budget of a --fp8-budget over a pure NVFP4 export of `pure_bytes`.
size_t fp8_budget_bytes(size_t pure_bytes, double percent, double mib);

// Calibration kinds (tensor_kind_name, IMPCAL / IMPHES entries) whose input this weight reads, the
// first one primary: q/k/v WQ WK WV, gdn_in SSM_IN GDN_GATE GDN_INPUT_PACKED, an expert's down
// "EXPERT_DOWN.<e>". Empty for a weight without a unit.
std::vector<std::string> fp8_calib_kinds(const std::string& weight_name);

// Per input channel weight w_j of the diagonal output-loss proxy sum_ij dW_ij^2 w_j, from IMPCAL02+
// mean_sq: w_j = E[x_j^2] of the weight's input. A routed expert's rows are a share of the layer's
// tokens, so it is scaled by rows(EXPERT_DOWN.<e>) / tokens (the layer's dense entry rows); gate/up
// read the layer-pooled EXPERT_UP. Empty when no entry of width K carries mean_sq.
std::vector<float> fp8_diag_weights(const CalibrationStats& stats, const std::string& weight_name, int64_t K);
// sum_ij err_ij^2 * w_j / s_j^2 over a row-major [N, K] error, `col_scale` = AWQ column scales
// (empty = none): the error lives in the x' = x / s space. -1 on a size mismatch.
double diag_output_loss(const std::vector<float>& err, const std::vector<float>& w,
                        const std::vector<float>& col_scale, int64_t N, int64_t K);

// --fp8-score as a text file: one "<unit> <score>" per line, '#' comments. False sets `err`.
// A unit missing from the file scores 0 and is never picked by a budget.
bool parse_fp8_rank_text(const std::string& text, std::map<std::string, double>& out, std::string& err);

// Bytes of one FP8 tensor on disk: N*K codes + one F32 scale.
size_t fp8_output_bytes(int64_t N, int64_t K);
// What FP8 costs over NVFP4 for an [N, K] weight.
size_t fp8_extra_bytes(int64_t N, int64_t K);

struct Fp8Unit {
    std::string unit;
    double score = 0.0;      // larger = more worth FP8; scores <= 0 are never picked by a budget
    size_t extra_bytes = 0;  // sum of fp8_extra_bytes over its tensors
};

// Greedy by score per extra byte, largest first; a unit that would cross `budget_bytes` is
// skipped and smaller ones may still fit. Ties keep input order.
std::set<std::string> select_fp8_units(std::vector<Fp8Unit> units, size_t budget_bytes);

// Modelopt MIXED_PRECISION quantized_layers object: module -> {"quant_algo": "NVFP4", "group_size":
// 16} or {"quant_algo": "FP8"}; `indent` prefixes every line after the first.
std::string mixed_precision_layers_json(const std::vector<std::string>& nvfp4_modules,
                                        const std::vector<std::string>& fp8_modules,
                                        const std::string& indent);

// The tensors an FP8 weight becomes: <base>.weight F8_E4M3 [N, K], <base>.weight_scale F32 [1],
// and with `input_scale` <base>.input_scale F32 [1] (static activation scale, amax / 448; without
// it the runtime scales each call's input by its batch absmax). Pointers are borrowed until the
// shard is written.
std::vector<SafeTensorsOut> fp8_weight_outputs(const std::string& weight_name, int64_t N, int64_t K,
                                               const uint8_t* codes, const float* scale,
                                               const float* input_scale = nullptr);

// Static FP8 input_scale for a weight reading an activation with per-channel max |x| `max_abs`
// [K], divided by its AWQ column scale `col_scale` (empty = none): max_c(max_abs[c] / s[c]) / 448.
// 0 when max_abs does not match K or is all zero.
float fp8_input_scale(const std::vector<float>& max_abs, const std::vector<float>& col_scale, int64_t K);

}  // namespace imp::quantize
