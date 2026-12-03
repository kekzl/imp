#pragma once

// One adapter's pair for one (layer, projection) in the mixed-adapter slot table (roadmap row 129,
// compute/lora_rows.h lora_delta_rows_gathered). No CUDA header: exec/steering holds the host mirror.

namespace imp {

struct LoraSlotPair {
    const void* A = nullptr;  // fp16 [r, K]; nullptr = the adapter does not adapt this projection
    const void* B = nullptr;  // fp16 [N, r]
    int r = 0;
    float scale = 1.0f;
};
static_assert(sizeof(LoraSlotPair) == 24, "lora/lora_batch.cpp sizes the table with 24-byte entries");

}  // namespace imp
