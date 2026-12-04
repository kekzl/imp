#pragma once
// Qwen4Exp: config.json's declared PLE / MTP layout (ModelConfig::q4, hf_config/qwen4_declared.cpp)
// against what the load mapped. imp derives every shape from the tensors; a declaration that
// disagrees means the checkpoint is not the layout the kernels were validated on.

#include <string>
#include <vector>

namespace imp {

class Model;
class NGramTable;
struct ModelConfig;

// Mismatches between the declared PLE layout and the opened table / conv weight, one line each.
// ple_layer = layer holding the PLE tensors (-1 none), conv_kernel = conv1d taps (0 = none).
[[nodiscard]] std::vector<std::string> qwen4_ple_mismatches(const ModelConfig& cfg, int ple_layer,
                                                            const NGramTable* table, int conv_kernel);

// Refuses (false, logged) a PLE mismatch; drops a loaded MTP head the config declares a layout of
// that imp does not run (logged, spec-decode off).
[[nodiscard]] bool check_qwen4_declared(Model& model);

}  // namespace imp
