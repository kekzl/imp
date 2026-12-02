// Phase 2: converts weights to FP8 device tensors for the fp8_prefill path. Mixed
// precision: attention weights (WQ/WK/WV/WO) stay FP16 to avoid precision loss that
// compounds across layers and shifts argmax at large vocab (NVFP4 degeneration root
// cause); FFN/SSM weights tolerate 8-bit and go to FP8 for prefill speed.

#include "exec/quant_pipeline.h"
#include "memory/device_alloc_all.h"
#include "runtime/vram_budget.h"  // VRAMBudget: executor.h forward-declares it
#include "exec/quant_pipeline.h"
#include "exec/pre_dequant_internal.h"
#include "core/dispatch_policy.h"
#include "exec/fp8_decode_sidecar.h"
#include "compute/gemv_i8b32.h"
#include "exec/weight_caches.h"
#include "quant/dequant_gpu.h"
#include "quant/nvfp4_quant.h"
#include "quant/fp8_quant.h"
#include "core/fallback_site.h"
#include "core/logging.h"
#include "memory/vram_allocator.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <vector>

using imp::pre_dequant_internal::deduct_budget;
using imp::pre_dequant_internal::for_each_dense_weight;

namespace imp {

static FallbackSite s_fb_fp8_ssm{"fp8_ssm_sidecar"};

void QuantPipeline::pre_dequant_phase2_fp8_cache_(
    const ModelConfig& cfg, const VRAMBudget& budget,
    size_t& remaining_budget, cudaStream_t stream) {
    size_t fp8_budget = std::min(remaining_budget, budget.fp8_cache_bytes);
    size_t phase2_fp16_bytes = 0;
    if (wcache_->use_fp8) {
        // FP16 weight cache for native NVFP4: FP8 quantization error (~0.5%/layer) compounds
        // over many layers and shifts argmax in a large vocab. Dequantize all NVFP4 dense
        // weights to FP16 for prefill; keep original NVFP4 data for decode GEMV (single-token,
        // doesn't compound).
        int fp16_all_count = 0;
        size_t fp16_all_bytes = 0;
        {
            auto cache_weight_fp16 = [&](const Tensor& w) {
                if (!w.data || wcache_->fp16.contains(w.data))
                    return;
                QType qtype = w.qtype;
                if (qtype != QType::NVFP4)
                    return;

                int rows = static_cast<int>(w.shape[0]);
                int cols = static_cast<int>(w.shape[1]);
                int64_t logical_K = static_cast<int64_t>(cols) * 2;
                size_t fp16_bytes = static_cast<size_t>(rows) * logical_K * sizeof(half);

                if (fp16_all_bytes + fp16_bytes > fp8_budget)
                    return;

                auto fp16_own = DeviceOwned<void>::allocate(vram_alloc_, fp16_bytes, "fp16_nvfp4_cache");
                void* fp16_buf = fp16_own.get();
                if (!fp16_buf)
                    return;

                if (w.scales) {
                    NvFP4QuantResult nv;
                    nv.packed_data = w.data;
                    nv.micro_scales = w.scales;
                    nv.tensor_scale = w.tensor_scale;
                    nv.N = rows;
                    nv.K = static_cast<int64_t>(cols) * 2;
                    dequantize_nvfp4_to_fp16(nv, fp16_buf, stream);
                } else {
                    return;
                }

                int64_t fp16_shape[4] = {static_cast<int64_t>(rows), logical_K, 0, 0};
                Tensor fp16_tensor(fp16_buf, QType::F16, 2, fp16_shape, true);
                wcache_->fp16[w.data] = Fp16CacheEntry(fp16_tensor, std::move(fp16_own));
                fp16_all_count++;
                fp16_all_bytes += fp16_bytes;
            };

            for_each_dense_weight(*model_, cfg, [&](const Tensor& w, QType) {
                cache_weight_fp16(w);
            });
            if (fp16_all_count > 0) {
                IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
                IMP_LOG_INFO("NVFP4→FP16 weight cache: %d tensors, %.2f MiB "
                             "(FP16 prefill, NVFP4 GEMV decode)",
                             fp16_all_count, fp16_all_bytes / (1024.0 * 1024.0));
            }
        }
        phase2_fp16_bytes = fp16_all_bytes;
        // After FP16 caching, remaining budget for FP8 (non-NVFP4 weights only)
        fp8_budget = (fp8_budget > fp16_all_bytes) ? (fp8_budget - fp16_all_bytes) : 0;

        // --- FP8 cache for remaining weights (non-NVFP4 GGUF quants) ---
        size_t fp8_total = 0;
        int fp8_count = 0;
        bool fp8_exhausted = false;

        struct FP8OverflowEntry {
            const void* orig_ptr;
            Tensor weight;
            QType qtype;
            size_t n_elems;
        };
        std::vector<FP8OverflowEntry> fp8_entries;

        auto collect_weight_fp8 = [&](const Tensor& w, QType qtype) {
            if (!w.data)
                return;
            if (!dequant_gpu_supported(qtype) && qtype != QType::NVFP4)
                return;
            if (wcache_->fp16.contains(w.data))
                return;
            if (wcache_->fp8.contains(w.data))
                return;
            if (fp8_exhausted)
                return;

            int64_t logical_K = (qtype == QType::NVFP4) ? w.shape[1] * 2 : w.shape[1];
            size_t n_elems = static_cast<size_t>(w.shape[0]) * logical_K;
            size_t fp8_bytes = n_elems;

            if (fp8_total + fp8_bytes + sizeof(float) > fp8_budget) {
                fp8_exhausted = true;
                IMP_LOG_INFO(
                    "FP8 cache: budget reached after %d tensors (%.1f / %.1f MiB, "
                    "saving %.1f MiB for NVFP4 decode)",
                    fp8_count, fp8_total / (1024.0 * 1024.0), fp8_budget / (1024.0 * 1024.0),
                    (remaining_budget - fp8_budget) / (1024.0 * 1024.0));
                return;
            }

            fp8_entries.push_back({w.data, w, qtype, n_elems});
            fp8_total += fp8_bytes + sizeof(float);
            fp8_count++;
        };

        // Same priority order — attention first, then SSM/FFN
        for_each_dense_weight(*model_, cfg, collect_weight_fp8);

        if (!fp8_entries.empty() && qscratch_->dequant.get()) {
            // Pre-allocate reusable calibration temp buffers
            int max_grid = 0;
            size_t total_fp8_bytes = 0;
            for (auto& e : fp8_entries) {
                int threads_needed = (static_cast<int>(e.n_elems) + 3) / 4;
                int grid = (threads_needed + 255) / 256;
                max_grid = std::max(max_grid, grid);
                total_fp8_bytes += e.n_elems;
            }

            // Scratch + bulk; a failed scratch leaves the bulk null, so the loop below never runs (#2446).
            pre_dequant_internal::Fp8CacheBuffers bufs = pre_dequant_internal::alloc_fp8_cache_buffers(
                vram_alloc_, max_grid, fp8_entries.size(), total_fp8_bytes, "fp8_weight_cache");
            float* d_block_maxes = bufs.block_maxes.get();
            float* d_absmax = bufs.absmax.get();
            float* d_scales_all = bufs.scales.get();
            uint8_t* d_fp8_bulk = bufs.bulk.get();
            if (!d_fp8_bulk) {
                cudaError_t e = cudaGetLastError();
                IMP_LOG_WARN("FP8 weight cache bulk alloc failed (%.1f MiB): %s",
                             total_fp8_bytes / (1024.0 * 1024.0), cudaGetErrorString(e));
            }

            int actual_count = 0;
            size_t fp8_offset = 0;
            for (size_t i = 0; i < fp8_entries.size() && d_fp8_bulk; i++) {
                auto& e = fp8_entries[i];
                int rows = static_cast<int>(e.weight.shape[0]);
                int cols = static_cast<int>(e.weight.shape[1]);

                if (e.qtype == QType::NVFP4 && e.weight.scales) {
                    NvFP4QuantResult nv;
                    nv.packed_data = e.weight.data;
                    nv.micro_scales = e.weight.scales;
                    nv.tensor_scale = e.weight.tensor_scale;
                    nv.N = rows;
                    nv.K = static_cast<int64_t>(cols) * 2;
                    dequantize_nvfp4_to_fp16(nv, qscratch_->dequant.get(), stream);
                } else {
                    dequant_gpu(e.weight.data, qscratch_->dequant.get(), e.qtype, rows, cols, stream);
                }

                void* fp8_buf = d_fp8_bulk + fp8_offset;
                fp8_offset += e.n_elems;

                // Async calibrate + quantize (no host sync)
                calibrate_and_quantize_fp8_async(qscratch_->dequant.get(), fp8_buf,
                                                 static_cast<int64_t>(e.n_elems), d_block_maxes, max_grid,
                                                 d_absmax, d_scales_all + static_cast<ptrdiff_t>(i), stream);

                int64_t fp8_shape[4] = {e.weight.shape[0],
                    (e.qtype == QType::NVFP4) ? e.weight.shape[1] * 2 : e.weight.shape[1],
                    e.weight.shape[2], e.weight.shape[3]};
                Tensor fp8_t(fp8_buf, QType::FP8_E4M3, e.weight.ndim, fp8_shape, true);
                wcache_->fp8[e.orig_ptr] = {fp8_t, 0.0f, d_scales_all + static_cast<ptrdiff_t>(i)};
                actual_count++;
            }

            if (actual_count > 0) {
                IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
                // Read back scales
                std::vector<float> h_scales(actual_count);
                IMP_CUDA_CHECK_LOG(cudaMemcpy(h_scales.data(), d_scales_all, actual_count * sizeof(float),
                                              cudaMemcpyDeviceToHost));
                for (int i = 0; i < actual_count; i++) {
                    auto it = wcache_->fp8.find(fp8_entries[i].orig_ptr);
                    if (it != wcache_->fp8.end()) {
                        it->second.host_scale = h_scales[i];
                    }
                }
            }

            bufs.block_maxes.reset();
            bufs.absmax.reset();
            // The fp8 entries above slice these two slabs.
            wcache_->fp8_overflow_scales = std::move(bufs.scales);
            wcache_->fp8_overflow_data = std::move(bufs.bulk);
            fp8_count = actual_count;
        }

        if (fp8_count > 0) {
            wcache_->fp8_bytes = fp8_total;
            size_t fp16_equivalent = 0;
            for (auto& [ptr, entry] : wcache_->fp8) {
                fp16_equivalent += entry.weight.numel() * sizeof(half);
            }
            IMP_LOG_INFO("FP8 weight cache: %d tensors, %.2f MiB (%.2f MiB saved vs FP16)", fp8_count,
                         fp8_total / (1024.0 * 1024.0), (fp16_equivalent - fp8_total) / (1024.0 * 1024.0));
        } else {
            IMP_LOG_INFO("FP8 prefill: no weights cached (budget=0 or no eligible weights)");
        }
    }

    deduct_budget(remaining_budget, wcache_->fp8_bytes + phase2_fp16_bytes);
}

// gemm.i8_attn_proj / i8_ffn_proj: int8 + fp16-per-32 copies of the F16 q/k/v/o / FFN trio for the decode
// rows (gemv_i8b32_f16, M <= 16); prefill keeps the 16-bit source. Charged like the FP8 sidecar: after the KV
// plan, one slab.
void QuantPipeline::pre_dequant_phase2b_i8b32_attn_(const ModelConfig& cfg, const Fp8SidecarScope& scope,
                                                    cudaStream_t stream) {
    size_t scale_bytes = 0;
    const Fp8SidecarPlan plan = plan_i8b32_sidecar(
        cfg.n_layers, [&](int i) -> const TransformerLayer& { return model_->layer(i); }, scope,
        [&](const void* p) {
            return wcache_->fp8.contains(p) || wcache_->nvfp4.contains(p) ||
                   wcache_->nvfp4_sfatom.contains(p);
        },
        &scale_bytes);
    if (plan.entries.empty())
        return;
    const size_t total = plan.bytes + scale_bytes;
    auto slab = DeviceOwned<uint8_t>::allocate(vram_alloc_, total, "i8b32_decode_sidecar");
    if (!slab.get()) {
        IMP_LOG_WARN("i8b32 decode sidecar alloc failed (%.1f MiB): decode reads the 16-bit weights",
                     total / (1024.0 * 1024.0));
        (void)cudaGetLastError();
        return;
    }
    // Codes first (every K % 256 == 0, so each entry stays 16-byte aligned), then the scales.
    auto* codes = reinterpret_cast<int8_t*>(slab.get());
    auto* scales = reinterpret_cast<half*>(slab.get() + plan.bytes);
    for (const auto& e : plan.entries) {
        quantize_i8b32(static_cast<const half*>(e.ptr), codes, scales, static_cast<size_t>(e.rows), e.cols,
                       stream);
        wcache_->i8b32[e.ptr] = I8B32CacheEntry{.q = codes, .scales = scales};
        codes += e.n_elems;
        scales += e.n_elems / 32;
    }
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
    wcache_->i8b32_bytes = total;
    wcache_->i8b32_sidecar = std::move(slab);
    IMP_LOG_INFO(
        "i8b32 decode sidecar: %zu projections (%.1f MiB, int8 + fp16 per 32; "
        "full-precision source retained for prefill)",
        plan.entries.size(), total / (1024.0 * 1024.0));
}

// Phase 2b: FP8 E4M3 decode sidecar for GDN/Mamba in/out projections.
// On native-NVFP4 hybrids these stay BF16 (decode as FP16 GEMVs, the largest decode
// slice); NVFP4 regresses on these wide GDN shapes, so FP8 halves the bytes instead.
// Serves only the M=1 decode GEMV; prefill/verify keep full precision and the recurrent
// scan state stays FP16, so the exposure is one 8-bit weight read per token.
// GGUF hybrids: Q8_0 recurrent projections are read in place by the dp4a kernel at every decode
// M (#2688); an FP8 copy cost 5280 MiB on Qwen3.8-27B Q4_K_M (66 recurrent slots) and decoded
// 1.2 % slower at batch 1. Only F16 sources qualify.
void QuantPipeline::pre_dequant_phase2b_fp8_ssm_sidecar_(const ModelConfig& cfg,
                                                         cudaStream_t stream) {
    // gemm.fp8_attn_proj (#984): decode-only per-row-scale sidecar for full-precision
    // attention projections. "auto" = q/k/v/o on gpt-oss and Qwen4Exp (BF16 dense projections get
    // no NVFP4 decode cache and decode as FP16 GEMVs). "qo" restricts the sidecar to q/o as a
    // conservative middle mode; "on" forces full q/k/v/o for any full-precision attention weights.
    // gemm.fp8_ffn_proj (B-141): the same for the dense w_gate / w_up / w_down, "auto" = Gemma-4 NVFP4.
    // Selection and byte charge: exec/fp8_decode_sidecar.h.
    const auto& gp = dispatch_policy().gemm;
    const auto& prof = model_->profile();
    const Fp8SidecarScope scope = fp8_sidecar_scope(gp.fp8_attn_proj, prof.fp8_attn_proj_full,
                                                    gp.fp8_ffn_proj, prof.fp8_ffn_proj_auto, gp.i8_attn_proj,
                                                    prof.i8_attn_proj_auto, gp.i8_ffn_proj,
                                                    prof.i8_ffn_proj_auto);
    pre_dequant_phase2b_i8b32_attn_(cfg, scope, stream);
    const bool attn_on = scope.attn_qo || scope.attn_kv;
    const Fp8SidecarPlan plan = plan_fp8_sidecar(
        cfg.n_layers, [&](int i) -> const TransformerLayer& { return model_->layer(i); }, scope,
        [&](const void* p) {
            return wcache_->fp8.contains(p) || wcache_->nvfp4.contains(p) ||
                   wcache_->nvfp4_sfatom.contains(p) || wcache_->i8b32.contains(p);
        });
    const std::vector<Fp8SidecarEntry>& entries = plan.entries;
    const size_t total_bytes = plan.bytes;
    if (entries.empty())
        return;

    auto bulk_own = DeviceOwned<uint8_t>::allocate(vram_alloc_, total_bytes, "fp8_ssm_sidecar");
    uint8_t* d_bulk = bulk_own.get();
    if (!d_bulk) {
        cudaError_t e = cudaGetLastError();
        IMP_FALLBACK_WARN(s_fb_fp8_ssm,
                          "fp8_ssm_proj: sidecar alloc failed (%.1f MiB): %s: FP8 SSM projections off, "
                          "decode reads the FP16 weights (2x the bytes)",
                          total_bytes / (1024.0 * 1024.0), cudaGetErrorString(e));
        return;
    }

    // Per-ROW scales, one per output channel: a single per-tensor scale measurably hurts PPL
    // because the fused GDN input pack concatenates row blocks with very different
    // magnitudes (conv | gate | alpha | beta); one amax wastes e4m3 range on most rows.
    const size_t total_rows = plan.rows;
    auto row_scales_own = DeviceOwned<float>::allocate_plain(total_rows * sizeof(float));
    float* d_row_scales = row_scales_own.get();
    if (!d_row_scales) {
        bulk_own.reset();
        IMP_FALLBACK_WARN(
            s_fb_fp8_ssm,
            "fp8_ssm_proj: row-scale alloc failed (%.1f KiB): FP8 SSM projections off, decode reads "
            "the FP16 weights (2x the bytes)",
            (total_rows * sizeof(float)) / 1024.0);
        return;
    }

    size_t offset = 0, row_offset = 0;
    for (const auto& e : entries) {
        const void* f16_src = e.ptr;  // F16 only (see the phase 2b comment)
        quantize_fp8_rows_async(f16_src, d_bulk + offset, e.rows, e.cols,
                                d_row_scales + row_offset, stream);
        int64_t fp8_shape[4] = {e.rows, e.cols, 0, 0};
        Tensor fp8_t(d_bulk + offset, QType::FP8_E4M3, 2, fp8_shape, true);
        FP8CacheEntry entry{};
        entry.weight = fp8_t;
        entry.d_row_scales = d_row_scales + row_offset;
        wcache_->fp8[e.ptr] = entry;
        offset += e.n_elems;
        row_offset += static_cast<size_t>(e.rows);
    }
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));

    wcache_->fp8_bytes += total_bytes;
    // Attributed by VRAMAllocator under the "fp8_ssm_sidecar" tag; record the
    // amount so the WEIGHT_CACHE_FP8 note can leave it out.
    wcache_->fp8_sidecar_bytes += total_bytes;
    // The fp8 entries above slice these two slabs.
    wcache_->fp8_ssm_sidecar_data = std::move(bulk_own);
    wcache_->fp8_ssm_sidecar_row_scales = std::move(row_scales_own);

    IMP_LOG_INFO(
        "fp8 decode sidecar: %zu projections%s%s%s (%.1f MiB, %zu per-row scales; "
        "full-precision source retained for prefill)",
        entries.size(), " [ssm]", attn_on ? " [attn]" : "", scope.ffn ? " [ffn]" : "",
        total_bytes / (1024.0 * 1024.0), total_rows);
}

}  // namespace imp
