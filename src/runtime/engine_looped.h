#pragma once

// Looped Qwen3.8 engine side (runtime.looped.*, model/looped_adapter.h): fold the adapter before the
// resolvers so every sizing pass counts the extra passes' KV and GDN layers, expand the layer list after
// pre-dequant (copies share weights and TensorIDs), then install the hooks and the LoRAs.

#include "core/config/looped.h"

#include <cuda_runtime.h>

#include <memory>

namespace imp {

class GraphExecutor;
class LoraAdapter;
class Model;
struct LoopedFolded;

struct LoopedEngine {
    std::unique_ptr<LoopedFolded> host;  // the folded adapter until the layer list expands
    std::unique_ptr<LoraAdapter> lora;   // then its LoRAs, the always-active adapter
    LoopedEngine();
    ~LoopedEngine();
};

// Reads and folds runtime.looped.adapter and sets the model's loop plan; *out stays null when no adapter
// is configured or passes is 1. False with an ERROR logged.
[[nodiscard]] bool looped_engine_init(Model& model, const cfg::Looped& lc,
                                      std::unique_ptr<LoopedEngine>* out);
// After pre-dequant: expands the layer list, installs the hooks and makes the LoRAs the active adapter;
// le null = no loop, true.
[[nodiscard]] bool looped_engine_expand(LoopedEngine* le, Model& model, GraphExecutor& ex,
                                        cudaStream_t stream);

}  // namespace imp
