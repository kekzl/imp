#pragma once

// Internal helpers shared across pre_dequant_*.cu translation units. Not a public API;
// included only by src/exec/pre_dequant_*.cu.

#include "core/storage_tier.h"
#include "core/tensor.h"
#include "exec/quant_pipeline.h"
#include "exec/weight_caches.h"
#include "exec/quant_scratch.h"
#include "model/model.h"
#include "exec/executor_helpers.h"
#include "exec/weight_handle.h"
#include "memory/device_alloc_all.h"
#include "memory/device_owned.h"
#include "memory/vram_allocator.h"
#include "model/model.h"
#include "model/layer_host_keep.h"
#include "model/model_config.h"
#include "core/dispatch_policy_fwd.h"
#include "core/config/lm_head_mode.h"
#include "quant/dequant_gpu.h"

#include <algorithm>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <unordered_map>

namespace imp {
// FP16 [rows, cols] device head -> NVFP4 with its own tensor scale; false = scratch alloc failed.
[[nodiscard]] bool quantize_head_nvfp4(const Tensor& lm, NvFP4Owned& out, const char* pass,
                                       cudaStream_t stream);
}  // namespace imp

namespace imp::pre_dequant_internal {

// FP8 cache buffers: scale scratch (block maxes [max_grid], absmax, scales [n]) all or none, then the
// data bulk. Null bulk = pass skipped, never run on a null scratch (#2446); scratch freed by the caller.
// block_maxes and absmax are scratch of the pass; scales and bulk are released into the cache.
struct Fp8CacheBuffers {
    DeviceOwned<float> block_maxes;
    DeviceOwned<float> absmax;
    DeviceOwned<float> scales;
    DeviceOwned<uint8_t> bulk;
};

[[nodiscard]] inline Fp8CacheBuffers alloc_fp8_cache_buffers(VRAMAllocator* va, size_t max_grid, size_t n,
                                                             size_t bulk_bytes, const char* tag) {
    Fp8CacheBuffers b;
    float* block_maxes = nullptr;
    float* absmax = nullptr;
    float* scales = nullptr;
    if (device_alloc_all(dev_req(block_maxes, max_grid * sizeof(float)), dev_req(absmax, sizeof(float)),
                         dev_req(scales, n * sizeof(float))) == cudaSuccess) {
        b.block_maxes.adopt(block_maxes, max_grid * sizeof(float), nullptr);
        b.absmax.adopt(absmax, sizeof(float), nullptr);
        b.scales.adopt(scales, n * sizeof(float), nullptr);
        b.bulk = DeviceOwned<uint8_t>::allocate(va, bulk_bytes, tag);
    }
    return b;
}

// The MXFP4 -> FP16 fallback bulk (plain family): empty and logged when the driver refuses.
[[nodiscard]] inline DeviceOwned<void> alloc_fp16_bulk(size_t bytes) {
    auto bulk = DeviceOwned<void>::allocate_plain(bytes);
    if (!bulk)
        IMP_LOG_ERROR("MXFP4 FP16 bulk alloc failed: %s (%.1f MiB)", cudaGetErrorString(cudaGetLastError()),
                      bytes / (1024.0 * 1024.0));
    return bulk;
}

// A base allocation leaves the model's list for a stream-ordered owner (#834: these blocks are
// stream-ordered, a plain free would not return them). Empty when `p` is not a base allocation.
[[nodiscard]] inline DeviceOwned<void> take_model_allocation_async(Model& m, void* p, size_t bytes,
                                                                   cudaStream_t stream) {
    DeviceOwned<void> out;
    if (p != nullptr && m.is_base_gpu_allocation(p)) {
        m.release_gpu_allocation(p);
        out.adopt_async(p, bytes, stream);
    }
    return out;
}

// The per-row FP8 head (pre_dequant_fp8_lm_head.cpp) can serve this head: F16 or GPU-dequantable
// source on device, F16 final norm (F16 hidden rows), d_model fp8_head_cols_ok.
[[nodiscard]] inline bool fp8_lm_head_eligible(const Model& m) {
    const Tensor& lm = m.output_proj();
    const bool src_ok = lm.qtype == QType::F16 || dequant_gpu_supported(lm.qtype);
    const bool f16_compute = !m.output_norm().data || m.output_norm().qtype == QType::F16;
    return lm.data && lm.on_device && lm.ndim == 2 && src_ok && f16_compute && fp8_head_cols_ok(lm.shape[1]);
}

// The checkpoint ships the per-row FP8 head (#2479): E4M3 codes + F32 row scales on device. Shape,
// F16 norm and d_model (fp8_head_cols_ok) are refused at upload (upload_lm_head_row_scales).
[[nodiscard]] inline bool lm_head_checkpoint_fp8_rows(const Model& m) {
    const Tensor& lm = m.output_proj();
    const Tensor& sc = m.output_proj_row_scales();
    return lm.data && lm.on_device && lm.qtype == QType::FP8_E4M3 && sc.data && sc.on_device;
}

// This load builds the FP8 head: fp8, or auto with a 16-bit source (#2224), and the head is eligible.
[[nodiscard]] inline bool fp8_lm_head_wanted(LmHeadMode mode, const Model& m) {
    return lm_head_mode_fp8(mode, m.output_proj().qtype) && fp8_lm_head_eligible(m);
}

// #982 net rule for the NVFP4 LM-head decode cache (gemm.nvfp4_lm_head: auto/on/off/fp8,
// legacy bool accepted). auto with an FP8-eligible head (fp8_head) -> no NVFP4 head (#2166).
// 8-bit quantized heads (Q8_0, FP8): auto -> OFF, checkpoint precision (#2224).
// Narrower QUANTIZED (GGUF) heads: auto -> ON iff dense && d_model <= 4096
// (net-positive only on small dense models; net-negative at larger sizes).
// EXCEPTION: GDN/SSM hybrids are owned by gemm.nvfp4_lm_head_gdn (GOAL-listed, default
// ON) instead; the dense/MoE net rule's is_dense=false arm silently voided that flag on
// quantized hybrids, so auto defers to nvfp4_lm_head_gdn via is_gdn_hybrid.
// NATIVE (F16/BF16) heads: auto -> ON unconditionally (cuBLAS GEMV alternative, NVFP4
// cache wins on bytes; GOAL-listed).
// `mode`: lm_head_mode(gemm.nvfp4_lm_head), so this header needs no core/config/gemm.h (B-123).
[[nodiscard]] inline bool nvfp4_lm_head_enabled(LmHeadMode mode, bool quantized_source, QType head_qtype,
                                                bool is_dense, int d_model, bool is_gdn_hybrid,
                                                bool fp8_head) {
    if (mode == LmHeadMode::Nvfp4)
        return true;
    if (mode == LmHeadMode::Source || mode == LmHeadMode::Fp8 || fp8_head ||
        lm_head_auto_keeps_source(mode, head_qtype))
        return false;
    if (!quantized_source)
        return true;
    if (is_gdn_hybrid)
        return true;  // decided by the callers' gemm.nvfp4_lm_head_gdn gate
    return is_dense && d_model <= 4096;
}

// Mode-2 decode caches: VRAM left for the KV pool sized after them. 16384 tokens of FP16 KV over the
// attention layers plus 256 MiB of workspace, within [256 MiB, 1 GiB]. Callers add their own floors or
// overrides.
[[nodiscard]] inline size_t mode2_kv_reserve_bytes(const Model& m, const ModelConfig& cfg) {
    int n_attn = 0;
    for (int i = 0; i < cfg.n_layers; i++)
        if (m.layer(i).wq.data != nullptr && m.layer(i).gdn_gate.data == nullptr)
            n_attn++;
    if (n_attn == 0)
        n_attn = cfg.n_layers;
    const size_t hd = cfg.head_dim > 0 ? cfg.head_dim : cfg.d_model / cfg.n_heads;
    const size_t kv_heads = cfg.n_kv_heads > 0 ? cfg.n_kv_heads : cfg.n_heads;
    const size_t per_token = static_cast<size_t>(n_attn) * 2 * kv_heads * hd * 2;  // K + V, FP16
    return std::clamp((size_t{16384} * per_token) + (size_t{256} << 20), size_t{256} << 20, size_t{1} << 30);
}

// Any MoE layer whose packed experts stay on the host (the expert cache then gets freed VRAM).
inline bool has_host_resident_experts(const Model& m) {
    for (int i = 0; i < m.config().n_layers; ++i) {
        const auto& L = m.layer(i);
        if (L.expert_up_packed.data && !L.expert_up_packed.on_device)
            return true;
        // NVFP4-prequant checkpoints hold per-expert 2-D tensors instead of a packed 3-D one.
        if (!L.expert_w_up.empty() && L.expert_w_up[0].data && !L.expert_w_up[0].on_device)
            return true;
    }
    return false;
}

// F16 experts (BF16 checkpoints, packed or per-expert): their M > 1 MoE runs the host-args legacy path.
inline bool has_f16_experts(const Model& m) {
    for (int i = 0; i < m.config().n_layers; ++i) {
        const auto& L = m.layer(i);
        if (L.expert_up_packed.data && L.expert_up_packed.qtype == QType::F16)
            return true;
        if (!L.expert_w_up.empty() && L.expert_w_up[0].data && L.expert_w_up[0].qtype == QType::F16)
            return true;
    }
    return false;
}

// A dense projection or the LM head in native MXFP4 (the tensors the MXFP4 unpack registers).
[[nodiscard]] inline bool model_has_dense_mxfp4(const Model& m, int n_layers) {
    for (int i = 0; i < n_layers; ++i) {
        const auto& L = m.layer(i);
        for (const Tensor* w : {&L.wq, &L.wk, &L.wv, &L.wo, &L.w_up, &L.w_gate, &L.w_down, &L.ssm_in,
                                &L.ssm_out, &L.gdn_gate, &L.gdn_alpha, &L.gdn_beta})
            if (w->qtype == QType::MXFP4)
                return true;
    }
    return m.output_proj().qtype == QType::MXFP4;
}

// Fill a handle's payload by borrowing pointers from its bound cache entries (h.entries).
inline void borrow_payload_from_entries(WeightHandle& h) {
    const WeightCacheRefs& e = h.entries;
    switch (h.primary_tier) {
        case StorageTier::FP16:
            if (e.fp16 != nullptr)
                h.payload.fp16.data = static_cast<half*>(e.fp16->data);
            break;
        case StorageTier::FP8:
            if (e.fp8 != nullptr) {
                h.payload.fp8.data = static_cast<__nv_fp8_e4m3*>(e.fp8->weight.data);
                h.payload.fp8.d_scale = e.fp8->d_scale;
                h.payload.fp8.d_act_scale = e.fp8->d_act_scale;
            }
            break;
        case StorageTier::NVFP4_LINEAR:
            if (e.nvfp4 != nullptr) {
                h.payload.nvfp4.data = static_cast<uint8_t*>(e.nvfp4->packed_data);
                h.payload.nvfp4.block_scales = static_cast<uint8_t*>(e.nvfp4->micro_scales);
                // Borrow a pointer to the host tensor_scale stored in the wcache entry (stable address in
                // unordered_map). Callers must NOT pass this to cudaMemcpyDeviceToHost: it's a host
                // float, not a device pointer. Read as *tensor_scale.
                h.payload.nvfp4.tensor_scale = const_cast<float*>(&e.nvfp4->tensor_scale);
                h.payload.nvfp4.tensor_scale_2 = nullptr;
            }
            break;
        case StorageTier::NVFP4_SFATOM:
            if (e.nvfp4_sfatom != nullptr) {
                h.payload.nvfp4_sfatom.weight = const_cast<void*>(e.nvfp4_sfatom->data);
                h.payload.nvfp4_sfatom.sf = e.nvfp4_sfatom->scale_factors;
                h.payload.nvfp4_sfatom.global_scale = const_cast<float*>(&e.nvfp4_sfatom->tensor_scale);
            }
            break;
        case StorageTier::MXFP4:
            if (e.mxfp4_sfatom != nullptr) {
                h.payload.mxfp4.weight = const_cast<void*>(e.mxfp4_sfatom->data);
                h.payload.mxfp4.scales = e.mxfp4_sfatom->scale_factors;
                h.payload.mxfp4.linear_scales = e.mxfp4_sfatom->linear_scales;
                h.payload.mxfp4.hadamard_bs = e.mxfp4_sfatom->hadamard_bs;
            }
            break;
        default:
            break;
    }
}

// nvfp4_beneficial() moved to core/qtype.h — the VRAM-budget heuristic
// (vram_budget.cpp) shares the same policy and the two must not drift.
using imp::nvfp4_beneficial;

inline void deduct_budget(size_t& budget, size_t amount) {
    budget = (budget > amount) ? (budget - amount) : 0;
}

[[nodiscard]] inline bool create_fused_weight_pair(
    const Tensor& w_a, const Tensor& w_b, const std::unordered_map<const void*, Fp16CacheEntry>& fp16_cache,
    VRAMAllocator* allocator, size_t& total_cache_bytes, size_t remaining_budget, cudaStream_t stream,
    std::unordered_map<int, Fp16CacheEntry>& out_map, int layer_idx, bool& should_stop) {
    should_stop = false;
    if (!w_a.data || !w_b.data)
        return false;
    auto it_a = fp16_cache.find(w_a.data);
    auto it_b = fp16_cache.find(w_b.data);
    if (it_a == fp16_cache.end() || it_b == fp16_cache.end())
        return false;

    int a_rows = static_cast<int>(w_a.shape[0]);
    int K = static_cast<int>(w_a.shape[1]);
    size_t one_sz = static_cast<size_t>(a_rows) * K * sizeof(half);

    if (total_cache_bytes + (2 * one_sz) > remaining_budget) {
        should_stop = true;
        return false;
    }

    auto fused_own = DeviceOwned<void>::allocate(allocator, 2 * one_sz, "fp16_weight_cache");
    void* fused_buf = fused_own.get();
    if (!fused_buf) {
        should_stop = true;
        return false;
    }

    IMP_CUDA_CHECK_LOG(
        cudaMemcpyAsync(fused_buf, it_a->second.data, one_sz, cudaMemcpyDeviceToDevice, stream));
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(static_cast<char*>(fused_buf) + one_sz, it_b->second.data, one_sz,
                                       cudaMemcpyDeviceToDevice, stream));

    int64_t shape[2] = {2 * static_cast<int64_t>(a_rows), static_cast<int64_t>(K)};
    out_map[layer_idx] = Fp16CacheEntry(Tensor(fused_buf, QType::F16, 2, shape, true), std::move(fused_own));
    total_cache_bytes += 2 * one_sz;
    return true;
}

// Skips host-streamed weights (--gpu-layers, model/layer_host_keep.h).
template <typename Fn>
void for_each_dense_weight(const Model& model, const ModelConfig& cfg, Fn&& fn) {
    imp::for_each_device_dense_weight(model, cfg.n_layers, std::forward<Fn>(fn));
}

}  // namespace imp::pre_dequant_internal
