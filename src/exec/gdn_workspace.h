#pragma once

#include <cstddef>
#include <cstdint>

#include "memory/device_owned.h"

namespace imp {

// FP8 bytes gemm_via_handle_ hands gemv_fp8 at M=1 (RecurrentMixer::fp8_decode_weight_).
struct Fp8M1Weight {
    const void* data = nullptr;
    float scale = 1.0f;
    const float* row_scales = nullptr;
    int64_t N = 0;
    int64_t K = 0;
};

// GDN layer workspaces of GraphExecutor (allocated in executor_workspace_buffers.cpp for has_gdn_ models) and
// the one-shot activity log flags of the GDN fast paths. Moved verbatim out of executor.h.
struct GdnWorkspace {
    // Chunk-parallel GDN prefill scan workspace (gdn.chunkpar_scan): five
    // per-(chunk,head) strip arrays + FP32 inter-strip state. Engine lifetime,
    // allocated when the model has GDN layers; nullptr degrades to the fused scan.
    DeviceOwned<void> chunkpar;
    size_t chunkpar_bytes = 0;

    // GDN alpha/beta narrow GEMM workspace: split-K
    // partials + per-tile tickets, ~100 KiB, zeroed once at allocation.
    // nullptr keeps the two cuBLAS calls.
    DeviceOwned<void> ab;
    size_t ab_bytes = 0;
    DeviceOwned<void> ab_prefill;  // split-K partials of the prefill launch (own tickets)
    size_t ab_prefill_bytes = 0;
    bool ab_narrow_logged = false;
    bool ab_prefill_logged = false;
    bool m1_input_logged = false;
    bool m1_out_logged = false;
    bool m1_fp8_input_logged = false;
};

}  // namespace imp
