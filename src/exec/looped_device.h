#pragma once

// Device side of a Looped Qwen3.8 executor (model/looped_adapter.h): the folded adapter in one FP32
// slab and the pass buffers the hooks keep between layers. Built once by GraphExecutor::looped_install.

#include "memory/device_owned.h"
#include "model/looped_plan.h"

#include <cuda_fp16.h>

#include <vector>

namespace imp {

struct LoopedDevice {
    struct Entry {
        const float *norm_s = nullptr, *norm_a = nullptr, *A = nullptr, *Bt = nullptr, *gs = nullptr,
                    *gm = nullptr;
    };
    struct Mixer {
        const float *norm = nullptr, *A = nullptr, *Bt = nullptr, *g = nullptr, *dk = nullptr;
    };
    LoopedPlan plan;
    int rank = 0;                           // entry and mixer rank (equal on the released adapter)
    int max_rows = 0;                       // rows a forward may carry
    std::vector<Entry> entry;               // [passes - 1]
    std::vector<std::vector<Mixer>> mixer;  // [passes - 1][core_len]
    DeviceOwned<void> params;               // every pointer above
    DeviceOwned<void> bufs;                 // anchor, m_prev, m0 (cd_ref first) + FP32 scratch
    half* anchor = nullptr;                 // [max_rows, d] stream after layer core_start - 1
    half* m_prev = nullptr;                 // [max_rows, d] output of the previous pass
    half* m0 = nullptr;                     // [max_rows, d] pass-0 output, cd_ref first only
    float* scratch = nullptr;               // looped_scratch_floats(max_rows, d, rank)
};

}  // namespace imp
