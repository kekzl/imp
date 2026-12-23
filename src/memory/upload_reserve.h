#pragma once

// The VRAM reserve weight upload leaves free (Engine::init_weights -> Model::upload_weights_gpu)
// as a function of max_batch_size, and the largest batch whose reserve fits the weights
// (#2393). Header-only and CUDA-free so the CPU lane pins it.

#include <algorithm>
#include <cstddef>
#include <format>
#include <string>

namespace imp {

// Fixed and batch-shaped charges of the upload reserve.
struct UploadReserve {
    size_t fixed_bytes = 0;           // workspace + recurrent snapshot store + block drafter + safety
    size_t kv_bytes_per_seq = 0;      // one sequence at max_seq_len
    size_t kv_cap_bytes = 0;          // total VRAM / 5 (MoE > 16 experts: / 10)
    size_t state_bytes_per_slot = 0;  // SSM/GDN state slot, 0 without recurrent layers
};

// What a block drafter (speculative.dspark_model) takes after the expert placement: its weights, the FP8 LM
// head it copies from the target, the verify scratch (one state + `snap_slabs`), and the allocator headroom
// no allocation may enter. Qwen4-35B-A3B + DFlash2 at 8192 tokens kept 313 MiB without it: no request
// admitted.
inline size_t drafter_reserve_bytes(size_t drafter_file_bytes, size_t target_head_elems,
                                    size_t state_bytes_per_slot, int snap_slabs, size_t allocator_headroom) {
    return drafter_file_bytes + target_head_elems +
           (state_bytes_per_slot * (1 + static_cast<size_t>(snap_slabs))) + allocator_headroom;
}

// Engine -> upload: the reserve and the configured batch; upload -> Engine: the batch Pass 1 fits.
struct UploadBatchFit {
    UploadReserve reserve;
    int configured = 0;  // <= 1: no clamp, the reserve stays fixed
    int fitted = 0;      // configured, or the clamp
    bool host_experts_unpinned = false;  // NVFP4 host experts left to the host expert tier (RAM short)
};

inline size_t upload_reserve_kv_bytes(const UploadReserve& r, int batch) {
    return std::min(r.kv_bytes_per_seq * static_cast<size_t>(std::max(batch, 0)), r.kv_cap_bytes);
}

// KV the reserve keeps at the least: the batch-1 term Pass 1 uploads against. The paged pool is
// sized by the memory plan later, which clamps the batch itself (clamp_max_batch_to_plan).
inline size_t upload_reserve_kv_floor(const UploadReserve& r) { return upload_reserve_kv_bytes(r, 1); }

inline size_t upload_reserve_bytes(const UploadReserve& r, int batch) {
    const int slots = std::max(batch, 0);
    return r.fixed_bytes + upload_reserve_kv_bytes(r, batch) +
           (r.state_bytes_per_slot * static_cast<size_t>(slots));
}

// Reserve at `batch` with its KV term trimmed toward upload_reserve_kv_floor until weights fit.
inline size_t upload_fit_reserve_bytes(const UploadReserve& r, int batch, size_t free_bytes,
                                       size_t weight_bytes) {
    const size_t full = upload_reserve_bytes(r, batch);
    const size_t kv = upload_reserve_kv_bytes(r, batch);
    const size_t kv_floor = std::min(kv, upload_reserve_kv_floor(r));
    const size_t rest = full - kv;
    const size_t room = free_bytes > weight_bytes + rest ? free_bytes - weight_bytes - rest : 0;
    return rest + std::clamp(room, kv_floor, kv);
}

// Largest batch in [1, configured] whose reserve fits beside the weights with KV at its floor, the
// test checked_cuda_malloc applies; configured when it fits, 0 when batch 1 does not.
inline int upload_fitting_batch(const UploadReserve& r, int configured, size_t free_bytes,
                                size_t weight_bytes) {
    for (int b = configured; b >= 1; --b)
        if (weight_bytes + upload_fit_reserve_bytes(r, b, free_bytes, weight_bytes) <= free_bytes)
            return b;
    return 0;
}

// Whether the MTP head uploads inside Pass 1, so the batch fit sizes slots beside it (B-144: after
// the fit, Qwen3.8-27B-NVFP4-QAD's 810 MiB head met a 29-slot reserve of 11902 MiB, 12479 free). A
// MoE head follows Pass 2 and takes what the device experts leave.
[[nodiscard]] constexpr bool mtp_head_joins_pass1(int n_experts) { return n_experts <= 0; }

inline std::string upload_batch_clamp_message(const UploadReserve& r, int configured, int fitted,
                                              size_t free_bytes, size_t weight_bytes) {
    constexpr double kMiB = 1024.0 * 1024.0;
    return std::format(
        "max_batch_size clamped {} -> {} at weight upload: {:.0f} MiB weights + {:.0f} MiB reserve at {} "
        "slots "
        "exceed {:.0f} MiB free; each slot costs {:.1f} MiB SSM/GDN state, KV reserve {:.0f} MiB. "
        "Set runtime.max_batch_size={} to silence this, or free VRAM to raise it.",
        configured, fitted, weight_bytes / kMiB,
        upload_fit_reserve_bytes(r, configured, free_bytes, weight_bytes) / kMiB, configured,
        free_bytes / kMiB, r.state_bytes_per_slot / kMiB, upload_reserve_kv_floor(r) / kMiB, fitted);
}

// "" unless the configured batch kept its slots by trimming the KV reserve below its cap.
inline std::string upload_kv_trim_message(const UploadReserve& r, int batch, size_t free_bytes,
                                          size_t weight_bytes) {
    constexpr double kMiB = 1024.0 * 1024.0;
    const size_t full = upload_reserve_bytes(r, batch);
    const size_t fit = upload_fit_reserve_bytes(r, batch, free_bytes, weight_bytes);
    if (fit >= full)
        return {};
    return std::format(
        "upload KV reserve trimmed {:.0f} -> {:.0f} MiB to keep max_batch_size {}; the memory "
        "plan sizes the KV pool",
        upload_reserve_kv_bytes(r, batch) / kMiB, (upload_reserve_kv_bytes(r, batch) - (full - fit)) / kMiB,
        batch);
}

}  // namespace imp
