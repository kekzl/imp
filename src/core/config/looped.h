#pragma once

// RuntimeConfig section [looped]: Looped Qwen3.8 (sliderforthewin/Looped-Qwen3.8-27B), a gated-workspace
// adapter that runs the core layers `passes` times per token, each pass with its own KV and GDN state,
// on a frozen Qwen3.8-27B checkpoint (model/looped_adapter.h).

#include <string>

namespace imp::cfg {

struct Looped {
    // The adapter's ckpt_*.safetensors; its sibling .json holds the loop config. "" = off.
    std::string adapter;
    // Passes over the core layers; 1 = the base model. The adapter was trained up to T_max (4).
    int passes = 3;
    // LoopCD-Hidden extrapolation weight before the coda; < 0 = auto (0.15 at passes >= 3, else 0).
    float cd_omega = -1.0f;
    // LoopCD reference: "prev" (the second-to-last pass) or "first" (pass 0).
    std::string cd_ref = "prev";
};

}  // namespace imp::cfg
