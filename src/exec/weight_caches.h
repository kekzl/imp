#pragma once

#include "core/tensor.h"
#include "exec/weight_cache_entries.h"  // the move-only value types of the maps below
#include "memory/device_owned.h"
#include "quant/nvfp4_quant.h"               // NvFP4QuantResult, NvFP4MoEQuantResult
#include "compute/nvfp4_sfatom_quant.h"      // NvFP4SfAtomWeight
#include "quant/mxfp4_sfatom_weight.h"       // MxFP4SfAtomWeight
#include "quant/mxfp8_sfatom.h"              // MxFP8SfAtomWeight
#include <cuda_fp16.h>
#include <unordered_map>
#include <unordered_set>
#include <cstddef>
#include <vector>

namespace imp {

// FP8 weight cache entry (WeightCaches::fp8, released_fp8_view, lm_head_fp8). A view, copyable:
// every pointer is a slice of a WeightCaches slab (overflow, migrated, SSM sidecar, native
// scales, LM head bulk) or the checkpoint's own bytes. No builder allocates per entry (5 of 5).
struct FP8CacheEntry {
    Tensor weight;     // [N, K] FP8_E4M3 on device
    float host_scale{};  // absmax / 448
    float* d_scale{};    // device-side scale (1 float)
    // Per-row (output-channel) scales — set by the fp8_ssm_proj sidecar
    // (points into fp8_ssm_sidecar_row_scales); null = per-tensor scale.
    const float* d_row_scales{};
    // Static activation scale (checkpoint input_scale, device scalar): prefill quantizes the
    // input with it instead of a per-call absmax. Null = dynamic.
    const float* d_act_scale{};
    // True when `weight` borrows the checkpoint's own FP8 bytes (Modelopt FP8 / MIXED_PRECISION):
    // the entry owns neither weight nor scales (fp8_native_scales). Native FP8 prefill
    // makes it primary (FP8 x FP8 cuBLASLt prefill); off, it is a decode sidecar beside an FP16 copy.
    bool native_source = false;
};

// I8B32 decode copy of a 16-bit weight (gemm.i8_attn_proj): q [N, K] int8, scales [N, K / 32] fp16
// (gemv_i8b32.h). A view into WeightCaches::i8b32_sidecar.
struct I8B32CacheEntry {
    const int8_t* q = nullptr;
    const half* scales = nullptr;
};

// Packed FP4 (2 per byte) plus one FP8 scale per 16 of an NVFP4 entry; 0 when empty.
inline size_t nvfp4_result_bytes(const NvFP4QuantResult& r) {
    return r.packed_data ? (static_cast<size_t>(r.N) * r.K / 2) + (static_cast<size_t>(r.N) * (r.K / 16)) : 0;
}

// WeightCaches: all pre-quantized weight maps for the inference engine. Replaces the
// former WeightCacheManager type. All members public for zero-overhead forward-pass
// access. Lifecycle: built by QuantPipeline during pre_dequant_weights(), released by
// GraphExecutor::free_buffers() (maps cleared before the slabs their entries slice). Move-only.
struct WeightCaches {
    // --- FP16 weight cache ---
    std::unordered_map<const void*, Fp16CacheEntry> fp16;
    size_t fp16_bytes = 0;

    // Bulk allocation for the MXFP4->FP16 decode fallback (plain family): the fp16 entries built
    // from it hold slices and no owner. Reset after fp16 is cleared.
    DeviceOwned<void> fp16_bulk_data;

    // Fused KV: [wk; wv] per layer for strided batched prefill GEMM.
    std::unordered_map<int, Fp16CacheEntry> fused_kv;
    // Fused gate+up: [w_gate; w_up] per layer.
    std::unordered_map<int, Fp16CacheEntry> fused_gate_up;

    // --- FP8 E4M3 weight cache ---
    std::unordered_map<const void*, FP8CacheEntry> fp8;
    size_t fp8_bytes = 0;
    // The part of fp8_bytes the FP8 SSM sidecar contributes: the one FP8 cache allocated
    // through VRAMAllocator rather than raw cudaMallocAsync, so the WEIGHT_CACHE_FP8 note
    // must exclude it or the report double-counts it.
    size_t fp8_sidecar_bytes = 0;
    bool use_fp8 = false;

    // Bulk-allocated buffers for FP16→FP8 migration
    DeviceOwned<float> fp8_migrated_scales;  // plain family, one float per migrated entry
    DeviceOwned<uint8_t> fp8_migrated_data;  // VRAMAllocator

    // Native FP8 checkpoint weights: input_scale per weight (Phase 0 -> Phase 1, then cleared), and
    // one device buffer {weight_scale, input_scale} per native entry that its scale pointers use.
    std::unordered_map<const void*, float> fp8_native_act_scale;
    DeviceOwned<float> fp8_native_scales;  // VRAMAllocator

    // Overflow FP8 cache
    DeviceOwned<float> fp8_overflow_scales;  // plain family, one float per entry
    DeviceOwned<uint8_t> fp8_overflow_data;  // VRAMAllocator

    // FP8 decode sidecar for GDN/SSM projections; entries
    // carry per-row scales (d_row_scales into the bulk below, d_scale = null).
    DeviceOwned<uint8_t> fp8_ssm_sidecar_data;      // VRAMAllocator
    DeviceOwned<float> fp8_ssm_sidecar_row_scales;  // plain family
    // I8B32 decode copies (gemm.i8_attn_proj), keyed by the F16 source: one slab, codes then scales.
    std::unordered_map<const void*, I8B32CacheEntry> i8b32;
    DeviceOwned<uint8_t> i8b32_sidecar;  // VRAMAllocator tag "i8b32_decode_sidecar"
    // FP8 E4M3 per-row LM head (gemm.nvfp4_lm_head=fp8): weight.data null = absent. Kept out of
    // `fp8` so the registry never tiers the head on it. One bulk: [vocab*d_model] codes, then scales.
    FP8CacheEntry lm_head_fp8;
    DeviceOwned<uint8_t> lm_head_fp8_bulk;  // VRAMAllocator; empty for a checkpoint FP8 head
    // Source-head bytes Phase 4b returned to the driver, minus the FP8 head (expert-cache regrow).
    size_t lm_head_released_bytes = 0;
    size_t lm_head_fp8_bytes = 0;  // the FP8 head bulk (codes + scales)
    // MTP draft-only NVFP4 copy of a 16-bit head served as FP8 (speculative.mtp_nvfp4_head), rows
    // [0, speculative.mtp_draft_vocab): 270 MiB at 98304 rows, 682 MiB at all 248320 (Qwen3.8-27B; FP8 head
    // 1213 MiB). Verify keeps the FP8 head. Empty = absent.
    NvFP4CacheEntry mtp_lm_head_nvfp4;
    // Screened FP8 head (gemm.lm_head_screen): NVFP4 copy of the 16-bit head that scores every row, and one
    // bulk of [vocab] per-row bounds plus the decode scratch (kLmHeadScreenScratch floats). Empty = off.
    NvFP4CacheEntry lm_head_screen_nvfp4;
    DeviceOwned<float> lm_head_screen_bound;
    // Bytes Phase 4b freed: GDN (F16 input packs; with host-resident experts also the F16
    // ssm_in / gdn_gate / ssm_out), F16 q/k/v/o with host-resident experts, and what of them
    // reached the driver net of the rebuild scratch: the expert cache grows by it.
    size_t dropped_gdn_bytes = 0;
    size_t dropped_attn_bytes = 0;
    size_t dropped_released_bytes = 0;
    // gemm.mxfp8_gdn_proj_prefill resolved to fp8rows: prefill reads the FP8 sidecar rows, so
    // Phase 4b frees the F16 in/gate/out with VRAM-resident experts too.
    bool gdn_fp8rows = false;
    // Released sources (Phase 4b): the FP8 view each rebuilds from, keyed by handle id, not by the
    // freed pointer (audit D-3).
    std::unordered_map<TensorID, FP8CacheEntry> released_fp8_view;
    // F16 rebuild target for released sources (released_source_gemm_), sized for the largest.
    DeviceOwned<void> released_f16_scratch;  // VRAMAllocator
    // Phase 4c: dense Q8_0 handles whose source is freed, by handle id; their IMMA planes are the
    // only 8-bit copy until mmq_q8_imma_release_all (teardown).
    std::unordered_set<TensorID> q8_planes_only;
    size_t q8_source_freed_bytes = 0;

    // --- NVFP4 decode weight cache ---
    // Mode: 0=off, 1=additive, 2=only
    std::unordered_map<const void*, NvFP4CacheEntry> nvfp4;
    size_t nvfp4_bytes = 0;
    // FP16 LM head re-quantized to NVFP4: ledger only, outside nvfp4_bytes (budget input).
    size_t nvfp4_lm_head_bytes = 0;
    int nvfp4_decode_mode = 0;

    // Per-expert NVFP4
    std::unordered_map<const void*, NvFP4MoECacheEntry> nvfp4_moe;
    size_t nvfp4_moe_bytes = 0;
    // Part of nvfp4_moe_bytes VRAMAllocator already noted under its own tag (native MoE cache):
    // the WEIGHT_CACHE_NVFP4 note excludes it.
    size_t nvfp4_moe_noted_bytes = 0;

    // --- NVFP4, SfAtom block scales (tile GEMM) ---
    std::unordered_map<const void*, NvFP4SfAtomCacheEntry> nvfp4_sfatom;
    size_t nvfp4_sfatom_bytes = 0;
    // Part of nvfp4_sfatom_bytes VRAMAllocator already noted (MoE SfAtom slabs): the
    // WEIGHT_CACHE_CUTLASS_SF note excludes it (gpt-oss-20b GGUF: 1164 MiB counted twice).
    size_t nvfp4_sfatom_noted_bytes = 0;
    // NVFP4 PREFILL copies of full-precision GDN projections (gemm.nvfp4_gdn_proj_prefill),
    // keyed by the F16 source pointer; the source stays the M=1 / M<=32 path. The packed
    // data is owned by the entries of nvfp4_sfatom_prefill_src (micro-scales already freed),
    // the SfAtom buffer by the map entry: clear the map before the vector.
    std::unordered_map<const void*, NvFP4SfAtomCacheEntry> nvfp4_sfatom_prefill;
    std::vector<NvFP4CacheEntry> nvfp4_sfatom_prefill_src;
    size_t nvfp4_sfatom_prefill_bytes = 0;
    // MXFP8 prefill copies (gemm.mxfp8_gdn_proj_prefill), same keying; checked ahead of the
    // NVFP4 map at dispatch. Entries own their data and SfAtom buffers.
    std::unordered_map<const void*, MxFP8SfAtomCacheEntry> mxfp8_sfatom_prefill;
    size_t mxfp8_sfatom_prefill_bytes = 0;

    // Single bulk allocation backing the SfAtom scale factors of the nvfp4_sfatom entries
    // Phase 3b builds (plain family): one slab instead of thousands of per-tensor allocations
    // on large MoE loads. Those entries hold slices and no owner. Reset after the map is cleared.
    DeviceOwned<void> nvfp4_sfatom_slab;
    // Per-(layer, projection) SfAtom slabs built by the MoE phase (VRAMAllocator, forced); their
    // per-expert slices are nvfp4_sfatom entries without an owner. Never in
    // Model::gpu_allocations_ (stream-ordered release, #834).
    std::vector<DeviceOwned<void>> owned_sf_slabs;

    // --- MXFP4, SfAtom block scales ---
    std::unordered_map<const void*, MxFP4SfAtomCacheEntry> mxfp4_sfatom;
    size_t mxfp4_sfatom_bytes = 0;
    // Native MXFP4 GGUF: packed data compacted in place in the source buffers (already WEIGHTS).
    size_t mxfp4_sfatom_inplace_bytes = 0;

    // Dual-path mode: FP8 attention + NVFP4 FFN
    bool dual_path_quant = false;
};

}  // namespace imp
