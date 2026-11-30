#pragma once

// Looped Qwen3.8 (sliderforthewin/Looped-Qwen3.8-27B, MIT): a gated-workspace adapter that runs the core
// layers [core_start, core_end) `passes` times per token on a frozen Qwen3.8-27B. Host side: the loop
// plan, the checkpoint reader and the per-pass folding of every gate, exactly as the reference plugin
// pre-folds them (vllm_looped_qwen38/layers.py: stage_from_ckpt, fold_lora_pair).
//
// Forward (modeling_looped_qwen3_5.py, LoopedQwen3_5Model.forward):
//   prelude 0..cs-1 -> anchor; pass 0 = layers cs..ce-1 unchanged -> m0;
//   pass p >= 1: x = entry_p(anchor, m_prev); per core step i: x = mixer_{p,i}(x, m_prev), then layer
//   cs+i with its own KV / GDN state and the pass's LoRAs; m_prev = x;
//   LoopCD-Hidden on m_prev (ref = the second-to-last pass, or m0); coda ce.. with LoRAs on its first
//   coda_lora_layers layers.

#include "model/looped_plan.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace imp {

// Pre-folded parameters of one pass's workspace entry (FP32, row-major).
struct LoopedEntry {
    std::vector<float> norm_s, norm_a;  // [d]
    std::vector<float> a;               // entry_a [rank, 2d]
    std::vector<float> b;               // entry_b [d, rank]
    std::vector<float> gs, gm;          // tanh(g_state), g_mix [d]
};

// One (pass, core step) cross-pass mixer.
struct LoopedMixer {
    std::vector<float> norm;   // [d]
    std::vector<float> a;      // mix_a [rank, d]
    std::vector<float> b;      // mix_b [d, rank]
    std::vector<float> g, dk;  // gamma, delta_kappa [d]
};

// One projection's folded LoRA: B_eff = B * scale * (1 + pass_delta + rem_delta) per rank column.
struct LoopedLora {
    int layer = 0;  // executed index
    std::string
        sub;  // HF module under the layer, e.g. "linear_attn.in_proj_qkv" (runtime maps it to LoraProj)
    int r = 0, K = 0, N = 0;
    std::vector<float> A;  // [r, K]
    std::vector<float> B;  // [N, r]
};

struct LoopedFolded {
    LoopedPlan plan;
    std::vector<LoopedEntry> entries;              // [passes - 1]
    std::vector<std::vector<LoopedMixer>> mixers;  // [passes - 1][core_len]
    std::vector<LoopedLora> loras;
};

// F32 tensors of the adapter checkpoint by name. Bounded: header <= 64 MiB, every offset inside the
// file, element counts from the shape only.
class LoopedTensors {
public:
    [[nodiscard]] bool load(const std::string& path, std::string* why);
    [[nodiscard]] const std::vector<float>* get(const std::string& name) const;
    [[nodiscard]] const std::vector<int64_t>* shape(const std::string& name) const;
    // Test seam: insert a tensor directly.
    void put(const std::string& name, std::vector<int64_t> shape, std::vector<float> data);

private:
    struct T {
        std::vector<int64_t> shape;
        std::vector<float> data;
    };
    std::map<std::string, T> t_;
};

// Reads the sibling <ckpt>.json (loop_config + T_max) into plan; false when it is missing or malformed.
[[nodiscard]] bool looped_read_plan_json(const std::string& ckpt_path, LoopedPlan* plan, std::string* why);

// Slot ceiling of a pass / remainder index: the reference _clamp_slot.
[[nodiscard]] inline int looped_clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0 && max_slot < cap)
        cap = max_slot;
    return idx < 0 ? 0 : (idx > cap ? cap : idx);
}

// Folds every pass's entry, mixers and LoRAs. hidden = d_model; q_rows = q_proj rows with the output
// gate (12288 on Qwen3.8-27B), kv_rows = k / v rows, d_ff = MLP width. False with why on a missing or
// misshapen tensor (nothing partial is returned).
[[nodiscard]] bool looped_fold(const LoopedTensors& t, const LoopedPlan& plan, int hidden, int d_ff,
                               LoopedFolded* out, std::string* why);

}  // namespace imp
