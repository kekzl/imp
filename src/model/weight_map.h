#pragma once

#include "model/model.h"
#include <string>
#include <unordered_map>

namespace imp {

// Maps weight names from file format to internal layer structure
class WeightMap {
public:
    // Why a tensor was not assigned. `total` is what the load summary has always printed; the
    // rest is the breakdown. `audio` is the one class nothing downstream owns (no encoder,
    // input type, or tokenizer route), so those tensors are a lost modality, not a lost weight.
    struct SkipStats {
        int total = 0;
        int vision = 0;        // model.{vision_tower,visual,embed_vision}.*
        int audio = 0;         // model.embed_audio.* / model.audio_tower.*
        int kv_shared = 0;     // Gemma-4 k/v_proj + k_norm of KV-shared layers (unused by HF too)
        int mtp = 0;           // mtp.* / model.mtp.* stripped by the multimodal path
        int unrecognised = 0;  // no matcher claimed the name
    };

    explicit WeightMap(ModelArch arch);

    std::string map_name(const std::string& name) const;
    [[nodiscard]] bool apply_weights(Model& model, const std::unordered_map<std::string, Tensor>& tensors);

    // Valid after apply_weights(); all zero before it.
    const SkipStats& skip_stats() const { return skip_stats_; }
    // Logs and returns true when a layer got no tensor: it would match no mixer and be skipped.
    [[nodiscard]] bool has_empty_layer(int n_layers) const;

private:
    ModelArch arch_;
    std::unordered_map<std::string, std::string> name_map_;
    SkipStats skip_stats_{};
    int first_empty_layer_ = -1;
};

}  // namespace imp
