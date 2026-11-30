#pragma once

// Looped Qwen3.8 loop plan: which layers run how often, and where each executed layer reads its weights
// (model/looped_adapter.h has the forward and the checkpoint side).

namespace imp {

struct LoopedPlan {
    int core_start = 24;
    int core_end = 40;
    int passes = 3;  // T; 1 = off
    int base_layers = 0;
    int lora_rank = 16;
    float lora_alpha = 32.0f;
    int entry_rank = 128;
    int mixer_rank = 128;
    int coda_lora_layers = 12;
    bool per_pass = true;
    int max_slot = -1;  // pass / remainder slot ceiling from T_max (T_max - 2), -1 = the table's own
    float cd_omega = 0.0f;
    bool cd_ref_first = false;

    [[nodiscard]] int core_len() const { return core_end - core_start; }
    [[nodiscard]] int total_layers() const { return base_layers + ((passes - 1) * core_len()); }
    // Executed (virtual) index of pass p's core step i, p >= 1.
    [[nodiscard]] int pass_layer(int p, int i) const { return core_end + ((p - 1) * core_len()) + i; }
    // Executed index of base layer l >= core_end (the coda moves behind the extra passes).
    [[nodiscard]] int coda_layer(int l) const { return l + ((passes - 1) * core_len()); }
    [[nodiscard]] int coda_start() const { return coda_layer(core_end); }
    // Base layer an executed index reads its weights from.
    [[nodiscard]] int base_of(int v) const {
        if (v < core_end)
            return v;
        if (v < coda_start())
            return core_start + ((v - core_end) % core_len());
        return v - ((passes - 1) * core_len());
    }
};

}  // namespace imp
