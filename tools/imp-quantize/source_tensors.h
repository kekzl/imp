#pragma once

// Host-side reads of source tensors shared by the scale planner and the writer: the FP16 form a
// tensor is quantized from, a kept tensor with the AWQ fold, and the shared tensor scale of fused
// layers. Out of main.cpp so the CPU lane covers them (AUDIT_SURFACES Q-16).

#include "awq.h"
#include "options.h"

#include "model/safetensors_raw.h"
#include "model/safetensors_writer.h"

#include <cstdint>
#include <expected>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace imp::quantize {

// The plan vector for `name`, or an empty one: awq_apply_* treat empty as a no-op.
const std::vector<float>& plan_vec(const std::map<std::string, std::vector<float>>& m,
                                   const std::string& name);

// The FP16 form a tensor is quantized from: an FP8 source widened against its block-scale grid,
// otherwise raw BF16/F16 bits, then the AWQ transform. One function for the scale planner and the
// writer, so they never measure and quantize different tensors.
std::expected<std::vector<uint16_t>, std::string> tensor_as_fp16(
    const RawTensor& t, const std::map<std::string, const RawTensor*>& fp8_scale_of, const awq::Plan& plan);

// A tensor left at source precision: copied through, unless the plan folds into it. A 1-D producer
// (RMSNorm weight, bias) takes AWQ's 1/s in its own dtype; a matrix the plan scales (the activation
// pre-scale's kept producer, GLM kv_b_proj) is written as F16 with the fold. false = refused (printed).
bool write_kept_tensor(const RawTensor& t, const awq::Plan& plan,
                       const std::map<std::string, const RawTensor*>& fp8, bool dry_run,
                       std::vector<std::vector<unsigned char>>& folded_store,
                       std::vector<std::vector<uint16_t>>& widened_store, std::vector<SafeTensorsOut>& out);

// Fused layers share one tensor scale (checkpoint_out.h), decided in a pass over every shard before
// the first member is quantized: members of a group may sit in different shards. A tensor the
// writer keeps at source precision gets no scale. false = a member could not be read (printed).
bool plan_fused_scales(const std::vector<std::unique_ptr<RawSafeTensors>>& opened, const Options& opt,
                       const std::set<std::string>& fp8_scale_names,
                       const std::set<std::string>& gated_q_proj,
                       const std::map<std::string, const RawTensor*>& fp8_scale_of, const awq::Plan& plan,
                       std::map<std::string, float>& forced_scale);

}  // namespace imp::quantize
