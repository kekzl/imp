// Pass 2 of the weight upload: MoE expert placement (VRAM vs host) and the expert upload, the
// Gemma-4 fused gate_up split, host pins. weight_upload.cpp calls upload_expert_weights.

#include "model/weight_upload_internal.h"
#include "core/device_info.h"
#include "core/fp_bits.h"
#include "core/logging.h"
#include "core/process_diag.h"
#include "memory/mem_account.h"
#include "memory/vram_query.h"
#include "model/expert_pack.h"
#include "model/expert_placement.h"
#include "model/host_expert_fit.h"
#include "model/host_expert_pin.h"
#include "model/weight_upload_traits.h"
#include "quant/dequant_gpu.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <optional>
#include <utility>
#include <vector>

namespace imp::wupload::detail {

// Pinned pages are not reclaimable, so pinning past what /proc/meminfo reports does not
// slow the host down, it kills the process: host_ram_holds keeps max(6 GiB, 10 % RAM).

// Whether the WHOLE set of host-resident NVFP4 experts fits in pinned memory. Decided once
// per upload (upload_expert_weights) and read by both the weight and the micro-scale slab
// builders: pinning some of them costs that RAM and buys nothing, because the device expert
// cache needs a device view on every host-resident layer or it serves none of them.
bool g_pin_host_experts_fits = true;

// False when the host-resident experts stay unpinned: host RAM short, or moe.host_expert_pool_mib
// caps the host expert tier below them. Either way the tier serves them (#2621).
static bool host_experts_pinnable(const std::vector<size_t>& layer_expert_bytes,
                                  const std::vector<bool>& experts_upload_layer, int n_layers) {
    size_t host_expert_bytes = 0;
    for (int i = 0; i < n_layers; ++i)
        if (!experts_upload_layer[i])
            host_expert_bytes += layer_expert_bytes[i];
    if (host_expert_bytes == 0)
        return true;
    const int pool_mib = process_diag_moe_host_expert_pool_mib();
    if (host_expert_pool_caps(host_expert_bytes, pool_mib)) {
        IMP_LOG_INFO(
            "Host NVFP4 experts: not pinning %.2f GiB, moe.host_expert_pool_mib=%d caps the "
            "host expert tier below them",
            host_expert_bytes / (1024.0 * 1024.0 * 1024.0), pool_mib);
        return false;
    }
    if (host_ram_holds(host_expert_bytes))
        return true;
    IMP_LOG_WARN(
        "Host NVFP4 experts: not pinning %.2f GiB, host RAM available is %.2f GiB (%.2f GiB "
        "headroom kept) - the host expert tier (moe.host_expert_pool_mib) pins what fits "
        "and reads the rest from the checkpoint. Free host RAM or raise the container "
        "memory limit.",
        host_expert_bytes / (1024.0 * 1024.0 * 1024.0),
        host_mem_available_bytes() / (1024.0 * 1024.0 * 1024.0),
        kHostExpertPinHeadroomBytes / (1024.0 * 1024.0 * 1024.0));
    return false;
}

// upload_expert_weights (Pass 2): handles packed 3D and per-expert 2D expert tensors.
// Phase 1 fills layer_expert_bytes (host_expert_fit.h) and returns total_expert_bytes.
static size_t compute_expert_layer_costs_(const std::vector<TransformerLayer>& layers, int n_layers,
                                          std::vector<size_t>& layer_expert_bytes, bool nvfp4_prequant) {
    size_t total_expert_bytes = 0;
    layer_expert_bytes.assign(n_layers, 0);
    for (int i = 0; i < n_layers; ++i) {
        // NVFP4 experts on the card also get their phase-3 SfAtom scales (host_expert_fit.h).
        layer_expert_bytes[i] = layer_host_expert_bytes(layers[i]) +
                                (nvfp4_prequant ? layer_nvfp4_expert_sf_bytes(layers[i]) : 0);
        total_expert_bytes += layer_expert_bytes[i];
    }
    return total_expert_bytes;
}

// Phase 2: picks which MoE layers' experts stay on GPU vs go to host. Honors the VRAM
// reserve Engine passes (KV cache + workspaces + FP16 cache), WSL2/WDDM driver overhead
// (10% aggressive if all fit, else 30% conservative, or an explicit override), and
// moe.force_host_experts=N. Re-arms the g_cached_free_mem/g_total_allocated/g_vram_reserve
// trio so per-expert checked_cuda_malloc calls don't double-count the reserve.
static void decide_expert_layer_placement_(const std::vector<size_t>& layer_expert_bytes,
                                           size_t total_expert_bytes, size_t expert_reserve_bytes,
                                           int n_layers, std::vector<bool>& experts_upload_layer,
                                           bool is_nvfp4_prequant) {
    if (total_expert_bytes == 0)
        return;

    // imp's own books, not the device (I4): the placement is identical on identical starts.
    const size_t free_mem = vram_planned_free_bytes();
    vram_i4_probe("expert_placement");

    // Overhead 10 % (aggressive, former moe.expert_overhead_pct) if ALL experts fit with it, else 30 %
    // (conservative). Saves users from a silent large perf penalty on Qwen3-Coder-30B/
    // Qwen3.6-35B-class MoE models where the conservative default unnecessarily offloads
    // experts to host.
    int overhead_pct = 10;
    {
        size_t aggressive_overhead = static_cast<size_t>(free_mem * 10 / 100);
        size_t aggressive_reserve = expert_reserve_bytes + aggressive_overhead;
        size_t aggressive_budget = (free_mem > aggressive_reserve) ? (free_mem - aggressive_reserve) : 0;
        if (aggressive_budget < total_expert_bytes) {
            overhead_pct = 30;
        } else {
            IMP_LOG_INFO(
                "Expert offload: all experts fit with 10%% overhead "
                "(%.2f GiB experts, %.2f GiB free) — picking aggressive.",
                total_expert_bytes / (1024.0 * 1024.0 * 1024.0), free_mem / (1024.0 * 1024.0 * 1024.0));
        }
    }
    // NVFP4 experts: 10 % like the aggressive pick. Host-resident they are served by the expert
    // cache; at 0 % Kimi-Linear (24.7 GiB experts + SfAtom, 28.5 GiB free) went all-on-card and
    // the phase-3 SfAtom build ran out of memory.
    if (is_nvfp4_prequant)
        overhead_pct = 10;
    size_t overhead = static_cast<size_t>(free_mem * overhead_pct / 100);
    size_t total_reserve = expert_reserve_bytes + overhead;
    size_t budget = (free_mem > total_reserve) ? (free_mem - total_reserve) : 0;
    int force_host_n = process_diag_moe_force_host_experts();
    force_host_n = std::max(force_host_n, 0);

    // NVFP4 experts that do not all fit: every layer goes to the host and the VRAM the
    // partial upload would have taken becomes expert-cache slots. A resident layer buys a
    // 100% hit rate on 1/n_layers of the work for ~1.17 GiB; the same VRAM in the cache
    // buys ~27 slots/layer on EVERY layer. Measured 2026-09-22, Qwen3.8-Flash-Next: the
    // greedy partial upload put 13 layers on the card, left the cache 0 slots and the load
    // was refused outright; all-on-host with the freed VRAM serves 77 tok/s.
    if (is_nvfp4_prequant && budget < total_expert_bytes && force_host_n == 0) {
        int moe_layers = 0;
        for (int i = 0; i < n_layers; ++i)
            if (layer_expert_bytes[i] > 0)
                moe_layers++;
        IMP_LOG_INFO(
            "NVFP4 experts (%.2f GiB) do not fit the %.2f GiB budget: all %d MoE layer(s) stay "
            "host-resident so the expert cache gets the VRAM (a partial upload starves it).",
            total_expert_bytes / (1024.0 * 1024.0 * 1024.0), budget / (1024.0 * 1024.0 * 1024.0), moe_layers);
        return;  // experts_upload_layer stays all-false
    }

    if (budget >= total_expert_bytes && force_host_n == 0) {
        for (int i = 0; i < n_layers; ++i) {
            if (layer_expert_bytes[i] > 0)
                experts_upload_layer[i] = true;
        }
        IMP_LOG_INFO(
            "Expert weights: %.2f GiB -> uploading ALL to GPU "
            "(%.2f GiB free, %.2f GiB reserve)",
            total_expert_bytes / (1024.0 * 1024.0 * 1024.0), free_mem / (1024.0 * 1024.0 * 1024.0),
            expert_reserve_bytes / (1024.0 * 1024.0 * 1024.0));
    } else if (force_host_n > 0) {
        // Debug: force last N MoE layers to host. Still respect budget for
        // the ones we do upload.
        std::vector<int> moe_layer_idxs;
        for (int i = 0; i < n_layers; ++i)
            if (layer_expert_bytes[i] > 0)
                moe_layer_idxs.push_back(i);
        int skip_from = std::max(0, (int)moe_layer_idxs.size() - force_host_n);
        size_t uploaded = 0;
        int n_uploaded = 0;
        for (int k = 0; k < skip_from; ++k) {
            int i = moe_layer_idxs[k];
            if (uploaded + layer_expert_bytes[i] <= budget) {
                experts_upload_layer[i] = true;
                uploaded += layer_expert_bytes[i];
                n_uploaded++;
            }
        }
        IMP_LOG_INFO(
            "Expert weights (IMP_FORCE_HOST_EXPERTS=%d): uploading %d/%zu MoE layers, %d forced to host",
            force_host_n, n_uploaded, moe_layer_idxs.size(), force_host_n);
    } else {
        // Partial upload: greedily upload layers until budget exhausted
        size_t uploaded = 0;
        int n_uploaded = 0, n_total_moe = 0;
        for (int i = 0; i < n_layers; ++i) {
            if (layer_expert_bytes[i] == 0)
                continue;
            n_total_moe++;
            if (uploaded + layer_expert_bytes[i] <= budget) {
                experts_upload_layer[i] = true;
                uploaded += layer_expert_bytes[i];
                n_uploaded++;
            }
        }
        IMP_LOG_INFO(
            "Expert weights: %.2f GiB total, uploading %d/%d MoE layers "
            "(%.2f GiB on GPU, %.2f GiB on host, %.2f GiB free, "
            "%.2f GiB reserve)",
            total_expert_bytes / (1024.0 * 1024.0 * 1024.0), n_uploaded, n_total_moe,
            uploaded / (1024.0 * 1024.0 * 1024.0),
            (total_expert_bytes - uploaded) / (1024.0 * 1024.0 * 1024.0),
            free_mem / (1024.0 * 1024.0 * 1024.0), expert_reserve_bytes / (1024.0 * 1024.0 * 1024.0));
    }

    // Re-arm the cached free-memory window so per-expert checked_cuda_malloc
    // calls don't fall back to a sync cudaMemGetInfo on every tensor.
    g_cached_free_mem = free_mem;
    g_total_allocated = 0;
    g_vram_reserve = 0;  // budget already accounted for above
}

// Host path of a packed quantized expert tensor: pin memory for fast async DMA H2D during decode.
// WSL2: cudaHostRegister on mmap'd memory can succeed and DMA stale data.
static void pin_packed_experts_on_host_(Tensor& packed, QType qtype, int n_experts, size_t total_raw,
                                        const char* name, const UploadCtx& ctx) {
    if (device_under_wddm()) {
        // WSL2: cudaHostRegister fails on mmap'd memory. Instead,
        // allocate fresh pinned memory and copy mmap'd data there.
        // This enables true async DMA H2D (no per-token CPU memcpy).
        // Mapped: the device expert cache gathers misses zero-copy from this slab.
        const void* src_raw = packed.data;
        PinnedBuffer pinned_buf = PinnedBuffer::acquire_filled(total_raw, HostPinnedKind::Mapped,
                                                               [&](void* p) {
                                                                   memcpy(p, src_raw, total_raw);
                                                               });
        if (!pinned_buf.empty()) {
            packed.data = pinned_buf.data();
            ctx.host_pinned_allocs.push_back(std::move(pinned_buf));
            IMP_LOG_INFO("  %s: WSL2 pinned copy (%.2f MiB, DMA-ready)", name, total_raw / (1024.0 * 1024.0));
        } else {
            cudaGetLastError();  // clear sticky CUDA error state
            IMP_LOG_INFO(
                "  %s: WSL2 pinned alloc failed, falling back to "
                "unpinned mmap (%.2f MiB)",
                name, total_raw / (1024.0 * 1024.0));
        }
    } else {
        // T5b: the registration is owned, so an early return between
        // here and teardown cannot leave a page-locked region behind
        // (memory/host_pinned.h). It logs its own failure.
        HostRegistration reg = HostRegistration::acquire_read_only(packed.data, total_raw);
        if (!reg.empty()) {
            ctx.host_pinned.push_back(std::move(reg));
            IMP_LOG_DEBUG("  %s: %d experts, raw %s pinned on host (%.2f MiB)", name, n_experts,
                          qtype == QType::Q6_K   ? "Q6_K"
                          : qtype == QType::Q8_0 ? "Q8_0"
                                                 : "Q4_0",
                          total_raw / (1024.0 * 1024.0));
        }
    }
}

// Path A1: Quantized types -- upload raw bytes to GPU if they fit,
// otherwise keep on host (mmap'd) with optional pinning for H2D.
static bool upload_packed_quant_experts_(Tensor& packed, QType qtype, int n_experts, int64_t rows,
                                         int64_t cols, const char* name, int i, bool upload_layer,
                                         const UploadCtx& ctx) {
    size_t row_bytes = qtype_row_bytes(qtype, cols);
    size_t expert_raw = static_cast<size_t>(rows) * row_bytes;
    size_t total_raw = static_cast<size_t>(n_experts) * expert_raw;

    if (upload_layer) {
        // Suspend-to-RAM warm hit: restore the raw expert bytes from
        // the host snapshot instead of re-copying from mmap.
        char keybuf[96];
        const char* key = (g_warm || g_upload_log) ? make_weight_key(keybuf, name, i) : nullptr;
        if (key && g_warm &&
            g_warm->try_restore(key, packed, ctx.stream, ctx.gpu_allocs, kWarmOps, g_upload_log)) {
            IMP_LOG_DEBUG("  %s: %d experts restored from snapshot (%.2f MiB)", name, n_experts,
                          total_raw / (1024.0 * 1024.0));
            return true;
        }
        // Upload raw quantized bytes to GPU (respects VRAM reserve)
        void* gpu_ptr = nullptr;
        cudaError_t err = checked_cuda_malloc(&gpu_ptr, total_raw, ctx.stream);
        if (err == cudaSuccess) {
            // Freed on ctx.stream if the copy fails, else handed to the model's set.
            WeightOwned gpu = WeightOwned::adopt(gpu_ptr, total_raw, ctx.stream);
            cudaError_t cpy_err = h2d_copy(gpu_ptr, packed.data, total_raw, ctx.stream);
            if (cpy_err != cudaSuccess) {
                IMP_LOG_ERROR("  %s: h2d_copy failed: %s", name, cudaGetErrorString(cpy_err));
                return false;
            }
            const QType src_qtype = packed.qtype;
            const int64_t src_numel = packed.numel();
            packed.data = gpu_ptr;
            packed.on_device = true;
            ctx.gpu_allocs.adopt(gpu.release(), total_raw);
            if (key && g_upload_log) {
                const void* const rec_allocs[] = {gpu_ptr};
                g_upload_log->record(key, rec_allocs, 1, packed, src_qtype, src_numel, total_raw);
            }
            IMP_LOG_DEBUG("  %s: %d experts uploaded to GPU (%.2f MiB)", name, n_experts,
                          total_raw / (1024.0 * 1024.0));
            return true;
        }
        // cudaMalloc failed — fall through to host path
        IMP_LOG_WARN("  %s: cudaMalloc failed for %.2f MiB, falling back to host", name,
                     total_raw / (1024.0 * 1024.0));
    }

    pin_packed_experts_on_host_(packed, qtype, n_experts, total_raw, name, ctx);
    return true;
}

// MoE expert weights, two paths: (A) packed 3D *_exps - quantized types (Q6_K/Q8_0/Q4_0)
// upload raw bytes and dequant on-the-fly in run_moe_ffn; F16/BF16/F32 dequant/upload and
// slice into per-expert views. (B) per-expert 2D tensors upload individually (legacy
// per-expert GGUF format). This is path A for one packed tensor of layer i.
static bool upload_packed_experts_(Tensor& packed, QType qtype, std::vector<Tensor>& expert_vec,
                                   const char* name, int i, bool upload_layer, const UploadCtx& ctx) {
    if (!packed.data || packed.ndim < 3)
        return true;  // nothing to do
    if (packed.on_device)
        return true;  // already on GPU (e.g. from Gemma 4 fused split)

    // gpt-oss MXFP4 experts stay host-resident raw: the executor's pre_dequant phase converts
    // them to NVFP4 and registers the grouped NVFP4 path. Uploading raw MXFP4 here would
    // leave them in a format no MoE kernel consumes (NaN); the F16-slice fallback also
    // mis-strides MXFP4 bytes.
    if (ctx.mxfp4_experts_deferred && qtype == QType::MXFP4) {
        IMP_LOG_DEBUG("  %s: gpt-oss MXFP4 experts kept host-resident for NVFP4 convert", name);
        return true;
    }

    int n_experts = static_cast<int>(packed.shape[0]);
    int64_t rows = packed.shape[1];
    int64_t cols = packed.shape[2];

    if (dequant_gpu_supported(qtype))
        return upload_packed_quant_experts_(packed, qtype, n_experts, rows, cols, name, i, upload_layer, ctx);

    // Path A2: Unquantized (F16/BF16/F32) -- dequant to FP16, slice per-expert.
    int64_t flat_shape[4] = {static_cast<int64_t>(n_experts) * rows, cols, 0, 0};
    Tensor flat(packed.data, packed.qtype, 2, flat_shape, packed.on_device);

    if (!upload_weight(flat, qtype, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs, true, 0.0f, name, i)) {
        IMP_LOG_ERROR("Failed to upload packed %s for layer %d", name, i);
        return false;
    }

    expert_vec.resize(n_experts);
    size_t expert_bytes = static_cast<size_t>(rows) * cols * sizeof(uint16_t);
    for (int e = 0; e < n_experts; e++) {
        char* ptr = static_cast<char*>(flat.data) + (e * expert_bytes);
        int64_t eshape[4] = {rows, cols, 0, 0};
        expert_vec[e] = Tensor(ptr, QType::F16, 2, eshape, true);
    }
    packed = Tensor();
    return true;
}

// Gemma 4: splits the fused ffn_gate_up_exps [n_exp,2*n_ff_exp,d_model] (rows [0,n_ff_exp)
// = gate, [n_ff_exp,2*n_ff_exp) = up) into separate gate/up packed tensors via cudaMemcpy2D
// on GPU, then frees the fused buffer. Host-resident layers get the same split so MoE
// dispatch finds expert_up_packed; without it a host-resident layer's null
// expert_up_packed falls back to an uninitialized expert_w_up[eidx] (garbage output). Gated
// on !experts_upload_layer[i]; upload-destined layers use the GPU split path instead.
static bool split_fused_gate_up_on_host_(TransformerLayer& L, int i, bool upload_layer,
                                         const UploadCtx& ctx) {
    if (!upload_layer && L.expert_gate_packed.data && !L.expert_gate_packed.on_device &&
        L.expert_up_packed.data == nullptr && L.expert_gate_packed.ndim >= 3 &&
        (L.expert_gate_packed.shape[1] & 1) == 0 && dequant_gpu_supported(L.expert_gate_packed.qtype)) {
        int64_t n_exp = L.expert_gate_packed.shape[0];
        int64_t fused_rows = L.expert_gate_packed.shape[1];
        int64_t cols = L.expert_gate_packed.shape[2];
        int64_t half_rows = fused_rows / 2;
        size_t row_bytes = qtype_row_bytes(L.expert_gate_packed.qtype, cols);
        size_t half_raw = static_cast<size_t>(n_exp) * half_rows * row_bytes;
        size_t src_pitch = static_cast<size_t>(fused_rows) * row_bytes;
        size_t dst_pitch = static_cast<size_t>(half_rows) * row_bytes;

        // Allocate two pinned host buffers for the split halves.
        PinnedBuffer gate_pin = PinnedBuffer::acquire(cuda_host_pinned_allocator(), half_raw);
        PinnedBuffer up_pin = PinnedBuffer::acquire(cuda_host_pinned_allocator(), half_raw);
        if (gate_pin.empty() || up_pin.empty()) {
            // Whichever one succeeded releases itself on the way out — the
            // hand-written unwind is gone (T5a/T5b, memory/host_pinned.h).
            IMP_LOG_ERROR("Gemma 4: host split pinned alloc failed (layer %d, %.1f MiB each)", i,
                          half_raw / (1024.0 * 1024.0));
            return false;
        }
        void* gate_buf = gate_pin.data();
        void* up_buf = up_pin.data();

        const char* src_base = static_cast<const char*>(L.expert_gate_packed.data);
        for (int64_t e = 0; e < n_exp; ++e) {
            // gate half = rows [0, half_rows)
            memcpy(static_cast<char*>(gate_buf) + (e * dst_pitch), src_base + (e * src_pitch), dst_pitch);
            // up half = rows [half_rows, fused_rows)
            memcpy(static_cast<char*>(up_buf) + (e * dst_pitch), src_base + (e * src_pitch) + dst_pitch,
                   dst_pitch);
        }

        int64_t split_shape[4] = {n_exp, half_rows, cols, 0};
        L.expert_gate_packed = Tensor(gate_buf, L.expert_gate_packed.qtype, 3, split_shape, false);
        L.expert_up_packed = Tensor(up_buf, L.expert_gate_packed.qtype, 3, split_shape, false);
        L.expert_up_packed.qtype = L.expert_gate_packed.qtype;
        ctx.host_pinned_allocs.push_back(std::move(gate_pin));
        ctx.host_pinned_allocs.push_back(std::move(up_pin));
        IMP_LOG_INFO("Gemma 4: host-split fused gate_up_exps layer %d (n_ff_exp=%ld, %.1f MiB each)", i,
                     (long)half_rows, half_raw / (1024.0 * 1024.0));
    }
    return true;
}

// Gemma 4 fused gate_up already on the GPU: split into a gate and an up buffer on the device.
static bool split_fused_gate_up_on_device_(TransformerLayer& L, int i, const UploadCtx& ctx) {
    if (L.expert_gate_packed.data && L.expert_gate_packed.on_device && L.expert_up_packed.data == nullptr &&
        L.expert_gate_packed.ndim >= 3 && (L.expert_gate_packed.shape[1] & 1) == 0 &&
        dequant_gpu_supported(L.expert_gate_packed.qtype)) {
        int64_t n_exp = L.expert_gate_packed.shape[0];
        int64_t fused_rows = L.expert_gate_packed.shape[1];
        int64_t cols = L.expert_gate_packed.shape[2];
        int64_t half_rows = fused_rows / 2;
        size_t row_bytes = qtype_row_bytes(L.expert_gate_packed.qtype, cols);
        size_t half_raw = static_cast<size_t>(n_exp) * half_rows * row_bytes;

        // Two half buffers, fused freed after the copies: transient 1.0x fused, resident 1.0x.
        void* up_buf = nullptr;
        cudaError_t e2 = checked_cuda_malloc(&up_buf, half_raw, ctx.stream);
        if (e2 != cudaSuccess) {
            IMP_LOG_ERROR("Gemma 4: cudaMalloc failed for fused expert split (layer %d, %.1f MiB)", i,
                          half_raw / (1024.0 * 1024.0));
            return false;
        }
        // Freed on ctx.stream by the 2 copy-failure returns below, else handed to the model's set.
        WeightOwned up = WeightOwned::adopt(up_buf, half_raw, ctx.stream);

        size_t dst_pitch = static_cast<size_t>(half_rows) * row_bytes;
        size_t src_pitch = static_cast<size_t>(fused_rows) * row_bytes;
        const char* src_base = static_cast<const char*>(L.expert_gate_packed.data);

        // Copy up half (rows [half_rows, fused_rows)) into the new up buffer.
        cudaError_t cp = cudaMemcpy2DAsync(up_buf, dst_pitch, src_base + dst_pitch, src_pitch, dst_pitch,
                                           n_exp, cudaMemcpyDeviceToDevice, ctx.stream);
        if (cp != cudaSuccess) {
            IMP_LOG_ERROR("Gemma 4: cudaMemcpy2DAsync failed (layer %d): %s", i, cudaGetErrorString(cp));
            return false;
        }
        // Gate half into its own buffer, then the fused buffer is freed. The in-place fallback
        // keeps the fused allocation with a dead back half (Gemma-4-26B: 30 x 136 MiB).
        void* gate_buf = L.expert_gate_packed.data;
        void* gate_own = nullptr;
        if (checked_cuda_malloc(&gate_own, half_raw, ctx.stream) == cudaSuccess) {
            cp = cudaMemcpy2DAsync(gate_own, dst_pitch, src_base, src_pitch, dst_pitch, n_exp,
                                   cudaMemcpyDeviceToDevice, ctx.stream);
            if (cp != cudaSuccess) {
                IMP_LOG_ERROR("Gemma 4: gate split memcpy failed (layer %d): %s", i, cudaGetErrorString(cp));
                ctx.gpu_allocs.adopt(gate_own, half_raw);  // ctx.gpu_allocs is the model's: freed with it
                ctx.gpu_allocs.adopt(up.release(), half_raw);
                return false;
            }
            release_upload_alloc(ctx.gpu_allocs, gate_buf, 2 * half_raw, ctx.stream);
            gate_buf = gate_own;
            ctx.gpu_allocs.adopt(gate_own, half_raw);
        } else {
            // Compacts the gate half in-place: row e (offset e*src_pitch) moves to e*dst_pitch.
            // With dst_pitch < src_pitch expert e+1's dst overlaps expert e's src region, so
            // experts are walked forward and copied one at a time, not as one 2D launch.
            for (int64_t e = 1; e < n_exp; ++e) {  // e=0 already at the right offset
                cudaError_t cp_e = cudaMemcpyAsync(const_cast<char*>(src_base) + (e * dst_pitch),
                                                   src_base + (e * src_pitch), dst_pitch,
                                                   cudaMemcpyDeviceToDevice, ctx.stream);
                if (cp_e != cudaSuccess) {
                    IMP_LOG_ERROR("Gemma 4: gate compact memcpy failed (layer %d, expert %ld): %s", i,
                                  (long)e, cudaGetErrorString(cp_e));
                    return false;
                }
            }
        }

        // The fused source buffer was compacted in place or freed: a weight snapshot taken later
        // would capture post-split bytes the resume replay would split again. Suspend is
        // unsupported for this model.
        if (ctx.model)
            ctx.model->mark_device_sources_mutated();

        int64_t split_shape[4] = {n_exp, half_rows, cols, 0};
        L.expert_gate_packed = Tensor(gate_buf, L.expert_gate_packed.qtype, 3, split_shape, true);
        L.expert_up_packed = Tensor(up_buf, L.expert_gate_packed.qtype, 3, split_shape, true);
        L.expert_up_packed.qtype = L.expert_gate_packed.qtype;
        ctx.gpu_allocs.adopt(up.release(), half_raw);
        IMP_LOG_INFO("Gemma 4: split fused gate_up_exps layer %d (n_ff_exp=%ld, %.1f MiB each)", i,
                     (long)half_rows, half_raw / (1024.0 * 1024.0));
    }
    return true;
}

// Path B: per-expert 2D tensors (from per-expert GGUF or llm-compressor NVFP4 format), for a
// layer whose experts fit the VRAM budget (experts_upload_layer).
static bool upload_layer_expert_tensors_(TransformerLayer& L, int i, const UploadCtx& ctx) {
    char ename[48];
    for (size_t e = 0; e < L.expert_w_gate.size(); ++e) {
        if (!L.expert_w_gate[e].data || L.expert_w_gate[e].on_device)
            continue;
        snprintf(ename, sizeof(ename), "expert_w_gate.%zu", e);
        if (!upload_weight(L.expert_w_gate[e], L.expert_gate_packed.qtype, ctx.compute_dtype, ctx.stream,
                           ctx.gpu_allocs, true, 0.0f, ename, i)) {
            IMP_LOG_ERROR("Failed to upload expert_w_gate[%zu] for layer %d", e, i);
            return false;
        }
    }
    for (size_t e = 0; e < L.expert_w_up.size(); ++e) {
        if (!L.expert_w_up[e].data || L.expert_w_up[e].on_device)
            continue;
        snprintf(ename, sizeof(ename), "expert_w_up.%zu", e);
        if (!upload_weight(L.expert_w_up[e], L.expert_up_packed.qtype, ctx.compute_dtype, ctx.stream,
                           ctx.gpu_allocs, true, 0.0f, ename, i)) {
            IMP_LOG_ERROR("Failed to upload expert_w_up[%zu] for layer %d", e, i);
            return false;
        }
    }
    for (size_t e = 0; e < L.expert_w_down.size(); ++e) {
        if (!L.expert_w_down[e].data || L.expert_w_down[e].on_device)
            continue;
        snprintf(ename, sizeof(ename), "expert_w_down.%zu", e);
        if (!upload_weight(L.expert_w_down[e], L.expert_down_packed.qtype, ctx.compute_dtype, ctx.stream,
                           ctx.gpu_allocs, true, 0.0f, ename, i)) {
            IMP_LOG_ERROR("Failed to upload expert_w_down[%zu] for layer %d", e, i);
            return false;
        }
    }
    // F16 experts -> one [ne, rows, cols] buffer each (expert_pack.h).
    const ExpertPackAlloc pa = [&](size_t b) {
        void* d = nullptr;
        return checked_cuda_malloc(&d, b, ctx.stream) == cudaSuccess ? d : nullptr;
    };
    const ExpertPackRelease pr = [&](void* p, size_t b) {
        release_upload_alloc(ctx.gpu_allocs, p, b, ctx.stream);
    };
    for (auto [v, pk] :
         {std::pair{&L.expert_w_gate, &L.expert_gate_packed}, std::pair{&L.expert_w_up, &L.expert_up_packed},
          std::pair{&L.expert_w_down, &L.expert_down_packed}})
        (void)pack_device_experts(*v, *pk, ctx.gpu_allocs, pa, pr, ctx.stream);
    return true;
}

// Host-resident per-expert 2D BF16 tensors: converted BF16->FP16 in pinned host memory,
// since the legacy MoE GEMM path's cuBLAS call rejects mixed FP16-activation x BF16-weight
// (status 15). Only fires for unquantized per-expert BF16 (e.g. DeepSeek-V2 SafeTensors);
// quantized types stay raw and go through dequant-on-the-fly instead.
static void convert_host_bf16_experts_(std::vector<Tensor>& expert_vec, const UploadCtx& ctx) {
    for (Tensor& w : expert_vec) {
        if (!w.data || w.on_device || w.qtype != QType::BF16)
            continue;
        int64_t n_elem = w.numel();
        size_t bytes = static_cast<size_t>(n_elem) * sizeof(uint16_t);
        PinnedBuffer pin = PinnedBuffer::acquire(cuda_host_pinned_allocator(), bytes);
        if (pin.empty()) {
            IMP_LOG_WARN(
                "Host expert BF16→FP16: pinned alloc failed "
                "(%.1f MiB) — expert stays BF16, GEMM will fail",
                bytes / (1024.0 * 1024.0));
            continue;
        }
        uint16_t* pinned = pin.as<uint16_t>();
        const uint16_t* src = static_cast<const uint16_t*>(w.data);
        for (int64_t k = 0; k < n_elem; ++k)
            pinned[k] = float_to_fp16(bf16_to_float(src[k]));
        w = Tensor(pinned, QType::F16, w.ndim, w.shape, /*on_device=*/false);
        ctx.host_pinned_allocs.push_back(std::move(pin));
    }
}

// Host-resident NVFP4 experts: copies mmap'd bytes into pinned host memory (same reason as
// the packed-GGUF path - WSL2 can't page-lock an mmap in place, so cudaMemcpyAsync from it
// stages synchronously in-driver at far lower bandwidth). ONE pinned buffer per projection,
// not one per expert: pinning is syscall-heavy, and a per-expert buffer costs orders of
// magnitude more time in cudaHostAlloc/cudaFreeHost than the transfer time it saves; a
// per-projection buffer also lands the experts contiguously as a side benefit.
static void pin_host_nvfp4_experts_(std::vector<Tensor>& expert_vec, HostExpertPinner& pinner,
                                    const UploadCtx& ctx) {
    if (!ctx.is_nvfp4_prequant || expert_vec.empty())
        return;
    size_t total = 0;
    for (const Tensor& w : expert_vec) {
        if (!w.data || w.on_device || w.qtype == QType::BF16)
            return;  // mixed placement: leave the whole projection alone
        total += w.nbytes();
    }
    if (total == 0)
        return;
    // Host-resident NVFP4 experts reach this line, and for them the pinned slab is
    // not the opt-in trade moe.pin_host_experts describes: it is what the device
    // expert cache maps. Without it decode falls to the host LRU path and CUDA
    // graphs stay off - measured 2026-09-22 on Qwen3.8-Flash-Next, real prose:
    // 30.3 tok/s on the host path against 74.5-79.6 with the device cache.
    // Pinning is skipped only when the host cannot spare the pages.
    if (!process_diag_moe_pin_host_experts() && !g_pin_host_experts_fits)
        return;
    pinner.pin(expert_vec, total);  // joined when upload_expert_weights returns
}

// One layer of Pass 2 in upload order: packed gate, the Gemma-4 fused splits, packed up / down,
// then path B (upload_layer) or the host conversions and pins.
static bool upload_layer_experts_(TransformerLayer& L, int i, bool upload_layer, HostExpertPinner& pinner,
                                  const UploadCtx& ctx) {
    {
        // Fused gate_up (Gemma 4) is freed by the split below: its own release-on-free pool, so
        // the freed chunks leave the process instead of parking beside live weights (1134 MiB).
        std::optional<ReleasePoolScope> split_scope;
        if (L.expert_up_packed.data == nullptr && L.expert_gate_packed.ndim >= 3)
            split_scope.emplace(ReleasePool::ExpertSplit);
        if (!upload_packed_experts_(L.expert_gate_packed, L.expert_gate_packed.qtype, L.expert_w_gate,
                                    "expert_gate_exps", i, upload_layer, ctx))
            return false;
    }

    if (!split_fused_gate_up_on_host_(L, i, upload_layer, ctx) || !split_fused_gate_up_on_device_(L, i, ctx))
        return false;

    if (!upload_packed_experts_(L.expert_up_packed, L.expert_up_packed.qtype, L.expert_w_up, "expert_up_exps",
                                i, upload_layer, ctx))
        return false;
    if (!upload_packed_experts_(L.expert_down_packed, L.expert_down_packed.qtype, L.expert_w_down,
                                "expert_down_exps", i, upload_layer, ctx))
        return false;

    // Respect the experts_upload_layer budget flag — skip if experts for this layer
    // don't fit in the remaining VRAM budget.
    if (upload_layer)
        return upload_layer_expert_tensors_(L, i, ctx);
    convert_host_bf16_experts_(L.expert_w_gate, ctx);
    convert_host_bf16_experts_(L.expert_w_up, ctx);
    convert_host_bf16_experts_(L.expert_w_down, ctx);
    pin_host_nvfp4_experts_(L.expert_w_gate, pinner, ctx);
    pin_host_nvfp4_experts_(L.expert_w_up, pinner, ctx);
    pin_host_nvfp4_experts_(L.expert_w_down, pinner, ctx);
    return true;
}

bool upload_expert_weights(std::vector<TransformerLayer>& layers, int n_layers, size_t expert_reserve_bytes,
                           const UploadCtx& ctx) {
    std::vector<size_t> layer_expert_bytes;
    size_t total_expert_bytes = compute_expert_layer_costs_(layers, n_layers, layer_expert_bytes,
                                                            ctx.is_nvfp4_prequant);

    std::vector<bool> experts_upload_layer(n_layers, false);
    decide_expert_layer_placement_(layer_expert_bytes, total_expert_bytes, expert_reserve_bytes, n_layers,
                                   experts_upload_layer, ctx.is_nvfp4_prequant);

    // A host-resident NVFP4 placement is servable: the expert cache stages those experts per
    // layer and the fused kernels address its slot pool. Whether the cache will be big enough
    // cannot be decided here - it's sized in init_weights()' workspace pass, which runs after.
    // This only reports; the refusal lives in GraphExecutor::verify_host_expert_placement(),
    // once both the promotion and the real cache exist.
    // One decision for the whole model, before the first projection is pinned.
    g_pin_host_experts_fits = !ctx.is_nvfp4_prequant ||
                              host_experts_pinnable(layer_expert_bytes, experts_upload_layer, n_layers);
    if (expert_placement_needs_host_path(ctx.is_nvfp4_prequant, layer_expert_bytes, experts_upload_layer)) {
        const int host_layers = expert_placement_host_layers(layer_expert_bytes, experts_upload_layer);
        size_t free_mem = 0;
        (void)vram_diag_mem_info(&free_mem, nullptr);  // log line only
        IMP_LOG_INFO(
            "NVFP4 experts: %d MoE layer(s) stay host-resident (%zu MiB of experts, %zu MiB free) — "
            "they will be served from the expert cache. Decode on those layers is materially "
            "slower than resident; the load is refused later if the cache cannot hold them.",
            host_layers, total_expert_bytes / (size_t{1024} * 1024), free_mem / (size_t{1024} * 1024));
    }

    HostExpertPinner pinner(ctx.host_pinned_allocs);  // joins on every return path

    // Upload expert weights for each layer
    for (int i = 0; i < n_layers; ++i) {
        if (!upload_layer_experts_(layers[i], i, experts_upload_layer[i], pinner, ctx))
            return false;
    }

    return true;
}

}  // namespace imp::wupload::detail
