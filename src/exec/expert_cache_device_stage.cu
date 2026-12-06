// Prefill staging of the device expert cache: touched experts into the layer stage buffer, or B/SFB
// pointers at their VRAM slots (in place). Design: expert_cache_device.h.
#include "exec/expert_cache_device.h"
#include "exec/expert_cache.h"
#include "core/logging.h"

#include <cuda_runtime.h>

namespace imp {

namespace {

// Prefill staging source for key: its VRAM slot when resident (no PCIe read), else src[key].
__device__ __forceinline__ DevExpertSrc stage_src(const DevExpertSrc* __restrict__ src, StageSlots v,
                                                  int key) {
    DevExpertSrc s = src[key];
    const int slot = v.slot_of ? v.slot_of[key] : -1;
    if (slot >= 0) {
        s.packed = v.pool + (static_cast<size_t>(slot) * v.slot_bytes);
        s.ms = s.packed + v.ms_off;
    }
    return s;
}

// grid (blocks_per_expert, n_experts, 3): block (x, e, p) copies its share of expert e's
// projection p into the stage buffer when the routing touched e (prefill staging).
__global__ void expert_stage_touched_kernel(const DevExpertSrc* __restrict__ src,
                                            const int32_t* __restrict__ expert_offsets,
                                            char* __restrict__ stage_buf, size_t proj_bytes, size_t pb,
                                            size_t mb, int n_experts, StageSlots slots) {
    const int e = blockIdx.y, p = blockIdx.z;
    if (expert_offsets[e + 1] == expert_offsets[e])
        return;
    const DevExpertSrc s = stage_src(src, slots, (p * n_experts) + e);
    if (!s.packed || !s.ms)
        return;
    char* base = stage_buf + (static_cast<size_t>(p) * proj_bytes);
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t t0 = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    {
        const int4* sp = reinterpret_cast<const int4*>(s.packed);
        int4* dp = reinterpret_cast<int4*>(base + (static_cast<size_t>(e) * pb));
        for (size_t j = t0; j < pb / 16; j += stride)
            dp[j] = sp[j];
    }
    {
        const int4* sm = reinterpret_cast<const int4*>(s.ms);
        int4* dm = reinterpret_cast<int4*>(base + (static_cast<size_t>(n_experts) * pb) +
                                           (static_cast<size_t>(e) * mb));
        for (size_t j = t0; j < mb / 16; j += stride)
            dm[j] = sm[j];
    }
}

// Block wider than the stage buffer (in-place layer): one thread per (slot, expert) writes the B/SFB
// pointers, its VRAM slot or else its mapped source; nothing is copied. A dead key gets any valid address.
__global__ void expert_stage_ptrs_kernel(const DevExpertSrc* __restrict__ src, int n_experts, int e0, int n,
                                         int2 proj_of_slot, StageSlots slots,
                                         const void** __restrict__ b_ptrs, const void** __restrict__ sfb_ptrs,
                                         int ptr_stride, const char* any) {
    const int t = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    const int z = t / n, e = e0 + (t - (z * n));
    const int p = z == 0 ? proj_of_slot.x : proj_of_slot.y;
    if (z > 1 || p < 0 || e >= n_experts)
        return;
    const DevExpertSrc s = stage_src(src, slots, (p * n_experts) + e);
    const bool live = s.packed != nullptr && s.ms != nullptr;
    const size_t pi = (static_cast<size_t>(p) * ptr_stride) + e;
    b_ptrs[pi] = live ? static_cast<const void*>(s.packed) : any;
    sfb_ptrs[pi] = live ? static_cast<const void*>(s.ms) : any;
}

// Expert block [e0, e0 + gridDim.y) of up to two projections: grid (blocks_per_expert, n, slots),
// slot z holds projection proj_of_slot[z] at block-local index y (chunked prefill staging).
// b_ptrs set: an expert resident in a pool slot is not copied, b_ptrs[p * ptr_stride + e] = its
// packed bytes in the slot (the grouped GEMM reads them in place); a missed one is copied and
// points at the stage buffer. sfb_ptrs (set with b_ptrs): the plain micro-scales the same way, read raw by
// the grouped GEMM; without it they are always copied (the SfAtom conversion reads them).
__global__ void expert_stage_touched_range_kernel(const DevExpertSrc* __restrict__ src,
                                                  const int32_t* __restrict__ expert_offsets,
                                                  char* __restrict__ stage_buf, size_t proj_bytes, size_t pb,
                                                  size_t mb, int n_experts, int e0, int2 proj_of_slot,
                                                  StageSlots slots, const void** __restrict__ b_ptrs,
                                                  const void** __restrict__ sfb_ptrs, int ptr_stride) {
    const int i = blockIdx.y, e = e0 + i, z = blockIdx.z;
    const int p = z == 0 ? proj_of_slot.x : proj_of_slot.y;
    if (e >= n_experts)
        return;
    char* base = stage_buf + (static_cast<size_t>(z) * proj_bytes);
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const size_t t0 = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    int4* dp = reinterpret_cast<int4*>(base + (static_cast<size_t>(i) * pb));
    const int key = (p * n_experts) + e;
    const DevExpertSrc s = stage_src(src, slots, key);
    const size_t pi = (static_cast<size_t>(p) * ptr_stride) + e;
    int4* dm = reinterpret_cast<int4*>(base + (static_cast<size_t>(gridDim.y) * pb) +
                                       (static_cast<size_t>(i) * mb));
    if (expert_offsets[e + 1] == expert_offsets[e] || !s.packed || !s.ms) {
        if (b_ptrs != nullptr && t0 == 0)  // no rows: any valid address
            b_ptrs[pi] = base;
        if (sfb_ptrs != nullptr && t0 == 0)
            sfb_ptrs[pi] = base;
        return;
    }
    const bool in_place = b_ptrs != nullptr && slots.slot_of != nullptr && slots.slot_of[key] >= 0;
    if (b_ptrs != nullptr && t0 == 0)
        b_ptrs[pi] = in_place ? static_cast<const void*>(s.packed) : static_cast<const void*>(dp);
    if (sfb_ptrs != nullptr && t0 == 0)
        sfb_ptrs[pi] = in_place ? static_cast<const void*>(s.ms) : static_cast<const void*>(dm);
    if (!in_place) {
        const int4* sp = reinterpret_cast<const int4*>(s.packed);
        for (size_t j = t0; j < pb / 16; j += stride)
            dp[j] = sp[j];
    }
    if (in_place && sfb_ptrs != nullptr)
        return;  // the GEMM reads the slot's plain scales
    const int4* sm = reinterpret_cast<const int4*>(s.ms);
    for (size_t j = t0; j < mb / 16; j += stride)
        dm[j] = sm[j];
}

}  // namespace

StageSlots DeviceExpertCache::stage_slots_(int layer) const {
    if (layer_tiered(layer) || !cache_ || cache_->host_generation_ != seen_host_generation_)
        return {};
    const DevExpertLayer& L = layers_[layer];
    return {L.slot_of, L.pool, L.slot_bytes, ms_off_[(static_cast<size_t>(layer) * 3) + 1]};
}

bool DeviceExpertCache::stage_touched(int layer, const int32_t* expert_offsets, char* stage_buf,
                                      size_t proj_bytes, size_t pb, size_t mb, cudaStream_t stream) {
    if (!layer_ready(layer) || !expert_offsets || !stage_buf || pb % 16 != 0 || mb % 16 != 0)
        return false;
    const DevExpertLayer& L = layers_[layer];
    for (int p = 0; p < 3; ++p) {
        const size_t i = (static_cast<size_t>(layer) * 3) + p;
        if (packed_bytes_[i] != pb || ms_bytes_[i] != mb)
            return false;
    }
    if (static_cast<size_t>(L.n_experts) * (pb + mb) > proj_bytes)
        return false;
    const DevExpertSrc* src = layer_tiered(layer)
                                  ? tier_stage_src_(layer, expert_offsets, 0, L.n_experts, -1, -1, stream)
                                  : L.src;
    if (!src)
        return false;
    const dim3 grid(16, L.n_experts, 3);
    expert_stage_touched_kernel<<<grid, 256, 0, stream>>>(src, expert_offsets, stage_buf, proj_bytes, pb, mb,
                                                          L.n_experts, stage_slots_(layer));
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

bool DeviceExpertCache::stage_touched_range(int layer, const int32_t* expert_offsets, char* stage_buf,
                                            size_t proj_bytes, size_t pb, size_t mb, int e0, int n, int proj0,
                                            int proj1, cudaStream_t stream, const void** b_ptrs,
                                            int ptr_stride, bool* b_ptrs_written, const void** sfb_ptrs) {
    if (b_ptrs_written)
        *b_ptrs_written = false;
    if (!layer_ready(layer) || !expert_offsets || !stage_buf || pb % 16 != 0 || mb % 16 != 0 || n <= 0)
        return false;
    const DevExpertLayer& L = layers_[layer];
    // In place only where no slot is ever evicted (every key has one): a read-in-place slot then
    // cannot change under the GEMM.
    if (!stages_in_place(layer) || !b_ptrs_written)
        b_ptrs = nullptr;
    if (b_ptrs == nullptr)
        sfb_ptrs = nullptr;
    const bool wide = static_cast<size_t>(n) * (pb + mb) > proj_bytes;
    if (wide && sfb_ptrs == nullptr)
        return false;
    for (int p : {proj0, proj1}) {
        if (p < 0)
            continue;
        const size_t i = (static_cast<size_t>(layer) * 3) + p;
        if (packed_bytes_[i] != pb || ms_bytes_[i] != mb)
            return false;
    }
    if (e0 < 0 || e0 >= L.n_experts)
        return false;
    const DevExpertSrc* src = layer_tiered(layer)
                                  ? tier_stage_src_(layer, expert_offsets, e0, n, proj0, proj1, stream)
                                  : L.src;
    if (!src)
        return false;
    if (wide) {
        const int threads = 2 * n;
        expert_stage_ptrs_kernel<<<(threads + 127) / 128, 128, 0, stream>>>(src, L.n_experts, e0, n,
                                                                            make_int2(proj0, proj1),
                                                                            stage_slots_(layer), b_ptrs,
                                                                            sfb_ptrs, ptr_stride, stage_buf);
        IMP_CUDA_CHECK_LAUNCH();
    } else {
        const dim3 grid(16, n, proj1 < 0 ? 1 : 2);
        expert_stage_touched_range_kernel<<<grid, 256, 0, stream>>>(src, expert_offsets, stage_buf,
                                                                    proj_bytes, pb, mb, L.n_experts, e0,
                                                                    make_int2(proj0, proj1),
                                                                    stage_slots_(layer), b_ptrs, sfb_ptrs,
                                                                    ptr_stride);
        IMP_CUDA_CHECK_LAUNCH();
    }
    if (b_ptrs_written)
        *b_ptrs_written = b_ptrs != nullptr;
    return true;
}

}  // namespace imp
