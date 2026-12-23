// MTP head upload: the GGUF block-quant projections, the Qwen4Exp FP8 experts (packed BF16 ones
// requantized), the per-expert restack, and the VRAM-checked Model entry (weight_upload.cpp calls
// upload_mtp_head_checked).

#include "model/weight_upload_internal.h"
#include "core/fp_bits.h"
#include "core/logging.h"
#include "memory/mem_account.h"
#include "memory/vram_query.h"
#include "model/fp8_block_widen.h"
#include "model/mtp_head.h"
#include "quant/dequant_gpu.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace imp::wupload::detail {

// GGUF block-quant MTP projection (UD nextn block): the raw blocks through a scratch, dequantized into a
// WEIGHTS FP16 allocation that replaces the tensor; the MTP forward reads FP16 views only.
static bool upload_dequant_fp16(Tensor& t, cudaStream_t stream, WeightSet& allocs) {
    const int rows = static_cast<int>(t.shape[0]);
    const int cols = static_cast<int>(t.shape[1]);
    const size_t raw_bytes = static_cast<size_t>(rows) * qtype_row_bytes(t.qtype, cols);
    const size_t out_bytes = static_cast<size_t>(rows) * cols * sizeof(half);
    void* d_raw = nullptr;
    void* d_out = nullptr;
    if (checked_cuda_malloc(&d_raw, raw_bytes, stream) != cudaSuccess)
        return false;
    allocs.adopt(d_raw, raw_bytes);
    const bool out_ok = checked_cuda_malloc(&d_out, out_bytes, stream) == cudaSuccess;
    if (out_ok)
        allocs.adopt(d_out, out_bytes);
    const bool ok = out_ok &&
                    cudaMemcpyAsync(d_raw, t.data, raw_bytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
    if (ok)
        dequant_gpu(d_raw, d_out, t.qtype, rows, cols, stream);
    release_upload_alloc(allocs, d_raw, raw_bytes, stream);
    if (!ok)
        return false;
    t.data = d_out;
    t.qtype = QType::F16;
    t.on_device = true;
    return true;
}

// Pointer tables + FP32 scales of the FP8 experts: four small uploads, synchronous so the host vectors
// may die after the call.
static bool upload_fp8_expert_tables(MtpHead& head, const UploadCtx& ctx,
                                     const std::vector<const uint8_t*>& gu_tab,
                                     const std::vector<const uint8_t*>& dn_tab,
                                     const std::vector<float>& gu_s, const std::vector<float>& dn_s,
                                     int64_t eff, int64_t hid) {
    const size_t ne = dn_tab.size();
    const size_t mat = static_cast<size_t>(eff) * hid;
    auto put = [&](const void* src, size_t bytes, const void** out) -> bool {
        void* d = nullptr;
        checked_cuda_malloc(&d, bytes, ctx.stream);
        if (d == nullptr)
            return false;
        ctx.gpu_allocs.adopt(d, bytes);
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d, src, bytes, cudaMemcpyHostToDevice, ctx.stream));
        *out = d;
        return true;
    };
    const void *gt = nullptr, *dt = nullptr, *gs = nullptr, *ds = nullptr;
    const bool ok = put(static_cast<const void*>(gu_tab.data()), gu_tab.size() * sizeof(void*), &gt) &&
                    put(static_cast<const void*>(dn_tab.data()), dn_tab.size() * sizeof(void*), &dt) &&
                    put(gu_s.data(), gu_s.size() * sizeof(float), &gs) &&
                    put(dn_s.data(), dn_s.size() * sizeof(float), &ds);
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(ctx.stream));
    if (!ok)
        return false;
    head.fp8_gate_up_tab = static_cast<const uint8_t* const*>(gt);
    head.fp8_down_tab = static_cast<const uint8_t* const*>(dt);
    head.fp8_gate_up_scales = static_cast<const float*>(gs);
    head.fp8_down_scales = static_cast<const float*>(ds);
    head.fp8_expert_d_ff = static_cast<int>(eff);
    IMP_LOG_INFO("MTP FP8 experts: %zu x (gate, up, down) [%lld x %lld] E4M3 on device, %.1f MiB", ne,
                 (long long)eff, (long long)hid, 3.0 * static_cast<double>(mat * ne) / (1024.0 * 1024.0));
    return true;
}

// Qwen4Exp MTP experts: F8_E4M3 bytes go up unchanged, one allocation per expert (gate|up|down,
// 4.7 MiB) so no multi-GiB request hits the async pool; BF16 128x128 block scales become FP32.
// The forward addresses experts through the device pointer tables (gemv_fp8_block_moe.h).
static bool upload_mtp_fp8_experts(MtpHead& head, const UploadCtx& ctx) {
    const int ne = static_cast<int>(head.experts_fp8.size());
    if (ne == 0)
        return true;
    const MtpFp8Expert& x0 = head.experts_fp8[0];
    const int64_t eff = x0.gate_proj.shape[0];
    const int64_t hid = x0.gate_proj.shape[1];
    const size_t gu_sc = static_cast<size_t>(eff / 128) * (hid / 128);  // scales per [eff, hid] matrix
    auto shape_ok = [&](const Tensor& w, int64_t r, int64_t c, const Tensor& s) {
        return w.data && w.qtype == QType::FP8_E4M3 && w.ndim == 2 && w.shape[0] == r && w.shape[1] == c &&
               s.data && s.qtype == QType::BF16 && s.ndim == 2 && s.shape[0] == r / 128 &&
               s.shape[1] == c / 128;
    };
    if (eff % 128 != 0 || hid % 128 != 0) {
        IMP_LOG_ERROR("MTP FP8 experts: [%lld, %lld] is not a multiple of the 128x128 scale block",
                      (long long)eff, (long long)hid);
        return false;
    }
    const size_t mat = static_cast<size_t>(eff) * hid;  // bytes per E4M3 matrix
    std::vector<const uint8_t*> gu_tab(static_cast<size_t>(ne) * 2), dn_tab(static_cast<size_t>(ne));
    std::vector<float> gu_s(static_cast<size_t>(ne) * 2 * gu_sc), dn_s(static_cast<size_t>(ne) * gu_sc);
    auto widen = [](const Tensor& s, float* dst, size_t n) {
        const uint16_t* p = static_cast<const uint16_t*>(s.data);
        for (size_t i = 0; i < n; ++i)
            dst[i] = bf16_to_float(p[i]);
    };
    for (int e = 0; e < ne; ++e) {
        const MtpFp8Expert& x = head.experts_fp8[static_cast<size_t>(e)];
        if (!shape_ok(x.gate_proj, eff, hid, x.gate_scale_inv) ||
            !shape_ok(x.up_proj, eff, hid, x.up_scale_inv) ||
            !shape_ok(x.down_proj, hid, eff, x.down_scale_inv)) {
            IMP_LOG_ERROR("MTP FP8 expert %d: dtype or shape differs from expert 0", e);
            return false;
        }
        void* d = nullptr;
        checked_cuda_malloc(&d, 3 * mat, ctx.stream);
        if (d == nullptr) {
            IMP_LOG_ERROR("MTP FP8 expert %d: device allocation failed (%zu MiB)", e, 3 * mat >> 20);
            return false;
        }
        ctx.gpu_allocs.adopt(d, 3 * mat);
        uint8_t* b = static_cast<uint8_t*>(d);
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(b, x.gate_proj.data, mat, cudaMemcpyHostToDevice, ctx.stream));
        IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(b + mat, x.up_proj.data, mat, cudaMemcpyHostToDevice, ctx.stream));
        IMP_CUDA_CHECK_LOG(
            cudaMemcpyAsync(b + (2 * mat), x.down_proj.data, mat, cudaMemcpyHostToDevice, ctx.stream));
        gu_tab[size_t{2} * e] = b;
        gu_tab[(size_t{2} * e) + 1] = b + mat;
        dn_tab[e] = b + (2 * mat);
        widen(x.gate_scale_inv, &gu_s[(2 * static_cast<size_t>(e)) * gu_sc], gu_sc);
        widen(x.up_scale_inv, &gu_s[((2 * static_cast<size_t>(e)) + 1) * gu_sc], gu_sc);
        widen(x.down_scale_inv, &dn_s[static_cast<size_t>(e) * gu_sc], gu_sc);
    }
    return upload_fp8_expert_tables(head, ctx, gu_tab, dn_tab, gu_s, dn_s, eff, hid);
}

// Qwen4Exp packed BF16 experts (Qwen4-35B-A3B): gate_up [ne, 2 * eff, hid] (gate rows first), down
// [ne, hid, eff], requantized on the host to E4M3 + FP32 128x128 tile scales (quantize_bf16_fp8_blocks),
// then the per-expert allocations and tables of the FP8 path. Batches of `threads` experts bound the
// host staging to threads x 3 MiB; the stream sync per batch lets the staging be reused.
static bool upload_mtp_packed_bf16_experts(MtpHead& head, const UploadCtx& ctx) {
    const int64_t eff = mtp_packed_expert_d_ff(head);
    if (eff <= 0) {
        IMP_LOG_ERROR(
            "MTP packed experts: dtype or shape not [ne, 2 * eff, hidden] / [ne, hidden, eff] BF16");
        return false;
    }
    const int ne = static_cast<int>(head.router.shape[0]);
    const int64_t hid = head.router.shape[1];
    const size_t mat = static_cast<size_t>(eff) * hid;
    const size_t sc = mat / (size_t{128} * 128);  // scales per [eff, hid] matrix
    const auto* gu_src = static_cast<const uint16_t*>(head.experts_gate_up_packed.data);
    const auto* dn_src = static_cast<const uint16_t*>(head.experts_down_packed.data);
    std::vector<const uint8_t*> gu_tab(static_cast<size_t>(ne) * 2), dn_tab(static_cast<size_t>(ne));
    std::vector<float> gu_s(static_cast<size_t>(ne) * 2 * sc), dn_s(static_cast<size_t>(ne) * sc);
    const int threads = static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 32u));
    std::vector<uint8_t> stage(static_cast<size_t>(threads) * 3 * mat);
    for (int e0 = 0; e0 < ne; e0 += threads) {
        const int n = std::min(threads, ne - e0);
        std::vector<std::thread> pool;
        for (int i = 0; i < n; ++i) {
            const size_t e = static_cast<size_t>(e0) + static_cast<size_t>(i);
            uint8_t* q = stage.data() + (static_cast<size_t>(i) * 3 * mat);
            pool.emplace_back([=, &gu_s, &dn_s] {
                quantize_bf16_fp8_blocks(gu_src + (e * 2 * mat), 2 * eff, hid, 128, q, &gu_s[e * 2 * sc]);
                quantize_bf16_fp8_blocks(dn_src + (e * mat), hid, eff, 128, q + (2 * mat), &dn_s[e * sc]);
            });
        }
        for (auto& t : pool)
            t.join();
        for (int i = 0; i < n; ++i) {
            const int e = e0 + i;
            void* d = nullptr;
            checked_cuda_malloc(&d, 3 * mat, ctx.stream);
            if (d == nullptr) {
                IMP_LOG_ERROR("MTP packed expert %d: device allocation failed (%zu MiB)", e, 3 * mat >> 20);
                return false;
            }
            ctx.gpu_allocs.adopt(d, 3 * mat);
            auto* b = static_cast<uint8_t*>(d);
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(b, stage.data() + (static_cast<size_t>(i) * 3 * mat), 3 * mat,
                                               cudaMemcpyHostToDevice, ctx.stream));
            gu_tab[size_t{2} * e] = b;
            gu_tab[(size_t{2} * e) + 1] = b + mat;
            dn_tab[e] = b + (2 * mat);
        }
        IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(ctx.stream));
    }
    return upload_fp8_expert_tables(head, ctx, gu_tab, dn_tab, gu_s, dn_s, eff, hid);
}

// Qwen4Exp routed experts (no-op on the other layouts), after the uploads so far succeeded (`ok`). Clears
// the packed BF16 host views either way: the FP16 packed-pair upload and the Qwen packed forward must not
// see them (1.5 GiB FP16 on Qwen4-35B-A3B).
static bool upload_mtp_qwen4exp_experts(MtpHead& head, const UploadCtx& ctx, bool ok) {
    if (head.layout != MtpLayout::Qwen4Exp)
        return ok;
    const bool packed = head.experts_gate_up_packed.data != nullptr;
    if (ok)
        ok = packed ? upload_mtp_packed_bf16_experts(head, ctx) : upload_mtp_fp8_experts(head, ctx);
    head.experts_gate_up_packed = Tensor{};
    head.experts_down_packed = Tensor{};
    return ok;
}

// One MTP projection to FP16: a GGUF block quant (UD nextn block) dequantized, else the BF16 / F16 path.
static bool upload_mtp_tensor(Tensor& t, const UploadCtx& ctx, const char* name) {
    if (t.ndim == 2 && dequant_gpu_supported(t.qtype))
        return upload_dequant_fp16(t, ctx.stream, ctx.gpu_allocs);
    return upload_unquantized_weight(t, t.qtype, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs, true, name,
                                     kMtpKeyLayer);
}

// upload_mtp_weights: BF16->FP16 upload of the MTP head. Walks all 19 named MtpHead
// tensors; MoE expert tensors (3D [n_experts,...]) upload raw as 3D FP16, per-expert
// slicing is the forward kernel's concern. CRITICAL: Qwen3.5/3.6 SafeTensors RMSNorm gammas
// are deltas (actual gamma=1+W); without ctx.arch_norm_offset on norm tensors the MTP norms
// run at scale~0, zeroing output and locking the LM-head argmax to a noise token.

static bool upload_mtp_weights(MtpHead& head, const UploadCtx& ctx) {
    if (!head.loaded)
        return true;  // nothing to upload

    // Norm uploader: applies arch_norm_offset for Qwen3.5/3.6's `gamma = 1 + W`
    // convention. Non-norm tensors use the no-offset path.
    auto up_norm = [&](Tensor& t, const char* name) -> bool {
        if (t.data == nullptr || t.on_device)
            return true;
        if (!upload_weight(t, t.qtype, ctx.compute_dtype, ctx.stream, ctx.gpu_allocs,
                           /*raw_quant=*/true, ctx.arch_norm_offset, name, kMtpKeyLayer)) {
            IMP_LOG_ERROR("Failed to upload MTP norm: %s", name);
            return false;
        }
        return true;
    };
    auto up = [&](Tensor& t, const char* name) -> bool {
        if (t.data == nullptr || t.on_device)
            return true;
        if (!upload_mtp_tensor(t, ctx, name)) {
            IMP_LOG_ERROR("Failed to upload MTP tensor: %s", name);
            return false;
        }
        return true;
    };

    bool ok = true;
    // Norm weights — REQUIRE arch_norm_offset for Qwen3.5/3.6
    ok &= up_norm(head.pre_fc_norm_embedding, "pre_fc_norm_embedding");
    ok &= up_norm(head.pre_fc_norm_hidden, "pre_fc_norm_hidden");
    ok &= up_norm(head.input_layernorm, "input_layernorm");
    ok &= up_norm(head.post_attention_layernorm, "post_attention_layernorm");
    ok &= up_norm(head.q_norm, "q_norm");
    ok &= up_norm(head.k_norm, "k_norm");
    ok &= up_norm(head.final_norm, "final_norm");
    // Projection / MoE weights — no offset
    ok &= up(head.fc, "fc");
    ok &= up(head.q_proj, "q_proj");
    ok &= up(head.k_proj, "k_proj");
    ok &= up(head.v_proj, "v_proj");
    ok &= up(head.o_proj, "o_proj");
    ok &= up(head.router, "router");
    ok = upload_mtp_qwen4exp_experts(head, ctx, ok);  // consumes Qwen4Exp packed stacks before the FP16 pair
    ok &= up(head.experts_gate_up_packed, "experts_gate_up_packed");
    ok &= up(head.experts_down_packed, "experts_down_packed");
    ok &= up(head.shared_expert_gate_proj, "shared_expert_gate_proj");
    ok &= up(head.shared_expert_up_proj, "shared_expert_up_proj");
    ok &= up(head.shared_expert_down_proj, "shared_expert_down_proj");
    ok &= up(head.shared_expert_gate, "shared_expert_gate");
    // Qwen4Exp layout: split fc, hyper-connection modules (norm WITHOUT offset: hc_grouped_rmsnorm
    // applies 1 + W itself). The QSA indexer stays on the host (dense draft attention).
    ok &= up(head.fc_embedding, "fc_embedding");
    ok &= up(head.fc_hidden, "fc_hidden");
    // Every name is the tensor's key in the warm weight cache: one per tensor.
    const auto up_as = [&](Tensor& t, const std::string& name) { return up(t, name.c_str()); };
    for (const auto& [hc, prefix] :
         {std::pair{&head.attn_hc, std::string("attn_hc_")}, std::pair{&head.mlp_hc, std::string("mlp_hc_")},
          std::pair{&head.final_mixer, std::string("final_mixer_")}}) {
        ok &= up_as(hc->norm, prefix + "norm");
        ok &= up_as(hc->mix_down, prefix + "mix_down");
        ok &= up_as(hc->mix_up, prefix + "mix_up");
        ok &= up_as(hc->block_inject, prefix + "block_inject");
    }
    // Nemotron layout: per-expert 2-D weights instead of the packed pair above.
    // Left on the host these would be read as device pointers by the draft
    // forward, so they upload here with everything else.
    ok &= up(head.router_score_bias, "router_score_bias");
    for (size_t e = 0; e < head.experts_up.size() && ok; ++e)
        ok &= up_as(head.experts_up[e], "expert_up." + std::to_string(e));
    for (size_t e = 0; e < head.experts_down.size() && ok; ++e)
        ok &= up_as(head.experts_down[e], "expert_down." + std::to_string(e));

    // Restacks per-expert weights into one contiguous slab each so the decode GEMV can address
    // an expert by device-side id; without this the draft has to copy routing D2H and loop on
    // host, which is what makes the draft path uncapturable. Per-expert Tensors are repointed
    // INTO the slab; the originals are NOT freed (stay in gpu_allocs until teardown), so both
    // copies are resident for the process lifetime - mtp_upload_peak_bytes counts the slabs on
    // top of the head for exactly this reason.
    if (ok && !head.experts_up.empty() && head.experts_up[0].data != nullptr) {
        auto stack = [&](std::vector<Tensor>& parts, Tensor& out, const char* what) -> bool {
            const int64_t ne = static_cast<int64_t>(parts.size());
            const int64_t rows = parts[0].shape[0];
            const int64_t cols = parts[0].shape[1];
            const size_t per = static_cast<size_t>(rows) * cols * sizeof(half);
            void* slab = nullptr;
            checked_cuda_malloc(&slab, per * static_cast<size_t>(ne), ctx.stream);
            if (!slab) {
                IMP_LOG_ERROR("MTP %s: slab allocation failed (%zu MiB)", what,
                              per * static_cast<size_t>(ne) / (size_t{1024} * 1024));
                return false;
            }
            ctx.gpu_allocs.adopt(slab, per * static_cast<size_t>(ne));
            for (int64_t e = 0; e < ne; ++e) {
                // A shape mismatch here would silently stride into the wrong
                // expert, so it fails loud instead.
                if (parts[e].shape[0] != rows || parts[e].shape[1] != cols || !parts[e].data) {
                    IMP_LOG_ERROR("MTP %s: expert %lld has shape [%lld,%lld], expected [%lld,%lld]", what,
                                  (long long)e, (long long)parts[e].shape[0], (long long)parts[e].shape[1],
                                  (long long)rows, (long long)cols);
                    return false;
                }
                char* dst = static_cast<char*>(slab) + (static_cast<size_t>(e) * per);
                IMP_CUDA_CHECK_LOG(
                    cudaMemcpyAsync(dst, parts[e].data, per, cudaMemcpyDeviceToDevice, ctx.stream));
            }
            IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(ctx.stream));
            int64_t shape[4] = {ne, rows, cols, 0};
            out = Tensor(slab, QType::F16, 3, shape, /*on_device=*/true);
            // Repoint the per-expert views into the slab; the standalone
            // allocations stay owned by gpu_allocs and are freed at teardown.
            for (int64_t e = 0; e < ne; ++e)
                parts[e].data = static_cast<char*>(slab) + (static_cast<size_t>(e) * per);
            return true;
        };
        ok &= stack(head.experts_up, head.experts_up_stacked, "experts_up");
        ok &= stack(head.experts_down, head.experts_down_stacked, "experts_down");
        if (ok)
            IMP_LOG_INFO("MTP experts restacked contiguously for device-side decode dispatch");
    }
    return ok;
}

// Model MTP head upload with a VRAM pre-check: a head that does not fit is skipped (spec-decode
// off) BEFORE any of it uploads, since a refusal partway through strands what already uploaded.
void upload_mtp_head_checked(MtpHead& head, const UploadCtx& ctx) {
    if (!head.loaded)
        return;
    size_t mtp_free = 0;
    const size_t mtp_need = mtp_upload_peak_bytes(head);
    // The margin covers the reserve every head allocation is checked against (checked_cuda_malloc):
    // a dense model whose batch fit trimmed the KV reserve to the free VRAM failed all 15 tensors of
    // the Qwen3.8-27B-Q8_0 head after passing a headroom-only check (B-140).
    const size_t mtp_headroom = std::max(vram_allocator_headroom(vram_budget_total_bytes()), g_vram_reserve);
    // A failed query skips the head as well (vram_fits is false then).
    if (!vram_fits(mtp_need, mtp_headroom, 0, &mtp_free)) {
        IMP_LOG_WARN(
            "MTP head: needs %zu MiB plus %zu MiB upload reserve / allocator headroom, %zu MiB free. "
            "Skipping the head, spec-decode disabled.",
            mtp_need / (size_t{1024} * 1024), mtp_headroom / (size_t{1024} * 1024),
            mtp_free / (size_t{1024} * 1024));
        head.loaded = false;
        return;
    }
    const size_t allocs_before = ctx.gpu_allocs.size();
    size_t mtp_free_before = 0;
    (void)vram_diag_mem_info(&mtp_free_before, nullptr);  // measurement for the log line below
    if (!upload_mtp_weights(head, ctx)) {
        IMP_LOG_WARN("MTP head: GPU upload failed — spec-decode disabled");
        head.loaded = false;
        return;
    }
    // What the device gave up, not the size on disk: the restacking copy makes it ~2.5x the file.
    size_t mtp_free_after = 0;
    (void)vram_diag_mem_info(&mtp_free_after, nullptr);
    const size_t mtp_used = mtp_free_before > mtp_free_after ? mtp_free_before - mtp_free_after : 0;
    IMP_LOG_INFO("MTP head: uploaded to GPU (%zu allocations, %zu MiB of device free, %.2f GiB on disk)",
                 ctx.gpu_allocs.size() - allocs_before, mtp_used / (size_t{1024} * 1024),
                 static_cast<double>(head.info.file_bytes) / (1024.0 * 1024.0 * 1024.0));
}

}  // namespace imp::wupload::detail

namespace imp {

bool upload_mtp_head(MtpHead& head, QType compute_dtype, float arch_norm_offset, cudaStream_t stream,
                     WeightSet& gpu_allocs) {
    std::vector<HostRegistration> pinned;
    std::vector<PinnedBuffer> pinned_allocs;
    const wupload::detail::UploadCtx ctx{compute_dtype, stream,        gpu_allocs,
                                         pinned,        pinned_allocs, arch_norm_offset};
    return wupload::detail::upload_mtp_weights(head, ctx);
}

}  // namespace imp
