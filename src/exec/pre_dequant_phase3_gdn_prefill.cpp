// Phase 3d (gemm.nvfp4_gdn_proj_prefill, gemm.mxfp8_gdn_proj_prefill): tensor-core prefill
// copies of the full-precision GDN projections. Native-NVFP4 hybrids whose recipe keeps
// in_proj/gate/out_proj in BF16 (Qwen3.6-35B) run those GEMMs through cuBLAS FP16 at prefill,
// ~320 TFLOPS on sm_120 for M=512..4096 (35-40% of the FP16-accumulate peak, tile choice and
// merged N measured flat). The CUTLASS block-scaled GEMMs run the same rows at 65-80% of the
// FP4 peak (NVFP4, W4A4) or on the FP8 pipe (MXFP8, W8A8, E4M3 with UE8M0 per 32). The copies
// sit in their own maps (wcache_.nvfp4_sfatom_prefill / mxfp8_sfatom_prefill): the F16
// source stays the primary tier for M=1 (FP8 sidecar / FP16 GEMV) and the batched decode rows
// (M<=32), so only true prefill changes numerics. A projection named in both flags takes
// MXFP8 (checked first at dispatch).

#include "quant/mxfp8_sfatom.h"
#include "compute/nvfp4_sfatom_owned.h"
#include "compute/nvfp4_sfatom_quant.h"
#include "core/dispatch_policy.h"
#include "core/logging.h"
#include "exec/quant_pipeline.h"
#include "exec/executor_helpers.h"
#include "exec/pre_dequant_internal.h"
#include "exec/quant_pipeline.h"
#include "quant/nvfp4_owned.h"
#include "quant/nvfp4_quant.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <string>

namespace imp {

namespace {

struct ProjSelection {
    bool in = false, gate = false, out = false;
    bool any() const { return in || gate || out; }
};

// "false"/"off"/"0" none, "true"/"all"/"1" every role, else a comma list of in|gate|out.
// A malformed list is reported once and treated as none.
ProjSelection parse_projection_selection(const std::string& sel, const char* flag) {
    ProjSelection s;
    if (sel.empty() || sel == "false" || sel == "off" || sel == "0")
        return s;
    if (sel == "true" || sel == "all" || sel == "1") {
        s.in = s.gate = s.out = true;
        return s;
    }
    const std::string list = "," + sel + ",";
    s.in = list.contains(",in,");
    s.gate = list.contains(",gate,");
    s.out = list.contains(",out,");
    if (!s.any())
        IMP_LOG_WARN("%s=\"%s\": expected false|all|<in,gate,out list>, flag ignored", flag, sel.c_str());
    return s;
}

bool eligible_f16_projection(const Tensor& w) {
    return w.data && w.on_device && w.ndim == 2 && (w.qtype == QType::F16 || w.qtype == QType::BF16) &&
           w.shape[1] % 64 == 0 && w.shape[0] % 16 == 0;
}

struct RowViews {
    int n = 0;
    size_t bytes = 0;
    int64_t max_k = 0;
};

// fp8rows: an MXFP8 view of w.shape[0] rows of an FP8 row-scale entry from row0. Owns only its
// SFB (row power of two) and col_scale (residual in [1, 2)), one allocation.
void borrow_fp8_rows(WeightCaches& wc, VRAMAllocator* alloc, const Tensor& w, const FP8CacheEntry& e,
                     int64_t row0, cudaStream_t stream, RowViews& out) {
    if (!eligible_f16_projection(w) || wc.mxfp8_sfatom_prefill.contains(w.data) || !e.d_row_scales ||
        e.weight.shape[1] != w.shape[1] || row0 + w.shape[0] > e.weight.shape[0])
        return;
    MxFP8SfAtomWeight cw;
    cw.N = w.shape[0];
    cw.K = w.shape[1];
    cw.borrowed_data = true;
    cw.data = static_cast<char*>(e.weight.data) + (row0 * cw.K);
    cw.sf_bytes = mxfp8_sfatom_size(static_cast<int>(cw.N), static_cast<int>(cw.K));
    const size_t sf_aligned = (cw.sf_bytes + 255) & ~size_t{255};
    const size_t bytes = sf_aligned + (cw.N * sizeof(float));
    auto sf_own = DeviceOwned<void>::allocate(alloc, bytes, "mxfp8_rows_sf");
    cw.scale_factors = sf_own.get();
    if (!cw.scale_factors)
        return;
    float* col_scale = reinterpret_cast<float*>(static_cast<char*>(cw.scale_factors) + sf_aligned);
    mxfp8_sf_from_row_scales(e.d_row_scales + row0, cw.scale_factors, col_scale, static_cast<int>(cw.N),
                             static_cast<int>(cw.K), stream);
    cw.col_scale = col_scale;
    // Data: rows of the FP8 sidecar (no owner). SFB + col_scale: one block, the entry's.
    wc.mxfp8_sfatom_prefill[w.data] = MxFP8SfAtomCacheEntry(cw, DeviceOwned<void>{}, std::move(sf_own));
    out.n++;
    out.bytes += bytes;
    out.max_k = std::max(out.max_k, w.shape[1]);
}

// Pack rows: [0, conv_channels) ssm_in, then the gdn_gate rows; ssm_out has its own entry.
RowViews borrow_gdn_fp8_rows(const Model& model, int n_layers, WeightCaches& wc, VRAMAllocator* alloc,
                             cudaStream_t stream) {
    RowViews v;
    for (int i = 0; i < n_layers; i++) {
        const auto& L = model.layer(i);
        if (!L.ssm_in.data || !L.gdn_gate.data)
            continue;
        const auto pk = L.gdn_input_packed.data ? wc.fp8.find(L.gdn_input_packed.data) : wc.fp8.end();
        if (pk != wc.fp8.end() && L.gdn_packed_conv_channels == L.ssm_in.shape[0] &&
            L.gdn_packed_inner == L.gdn_gate.shape[0]) {
            borrow_fp8_rows(wc, alloc, L.ssm_in, pk->second, 0, stream, v);
            borrow_fp8_rows(wc, alloc, L.gdn_gate, pk->second, L.ssm_in.shape[0], stream, v);
        }
        if (const auto so = wc.fp8.find(L.ssm_out.data); so != wc.fp8.end())
            borrow_fp8_rows(wc, alloc, L.ssm_out, so->second, 0, stream, v);
    }
    return v;
}

// F16 q/k/v/o with a gemm.fp8_attn_proj row-scale sidecar under host-resident experts: Phase 4b frees
// their sources (release_f16_attn_sources_) and prefill rebuilt F16 from the same rows for cuBLAS FP16
// (Qwen4-35B-A3B pp3789: 9.7 of 178 ms). The view serves M > 32 on the MXFP8 tile GEMM instead.
RowViews borrow_attn_fp8_rows(const Model& model, int n_layers, WeightCaches& wc, VRAMAllocator* alloc,
                              cudaStream_t stream) {
    RowViews v;
    if (!pre_dequant_internal::has_host_resident_experts(model))
        return v;
    for (int i = 0; i < n_layers; i++) {
        const auto& L = model.layer(i);
        for (const Tensor* t : {&L.wq, &L.wk, &L.wv, &L.wo}) {
            const auto e = t->data ? wc.fp8.find(t->data) : wc.fp8.end();
            if (e != wc.fp8.end() && !e->second.native_source)
                borrow_fp8_rows(wc, alloc, *t, e->second, 0, stream, v);
        }
    }
    if (v.n > 0)
        IMP_LOG_INFO("MXFP8 prefill: %d F16 attention projections -> views of their FP8 sidecar rows", v.n);
    return v;
}

// gemm.mxfp8_shared_ffn_prefill: the shared-expert gate/up/down to `copy` (bumps n_copies); the F16 source
// stays the decode route (M <= 32).
template <class Copy>
void place_shared_ffn(const Model& model, int n_layers, bool on, int& n_copies, const Copy& copy) {
    if (!on)
        return;
    const int before = n_copies;
    for (int i = 0; i < n_layers; i++) {
        const auto& L = model.layer(i);
        for (const Tensor* t : {&L.w_gate_shared, &L.w_up_shared, &L.w_down_shared})
            if (eligible_f16_projection(*t))
                copy(*t);
    }
    IMP_LOG_INFO("MXFP8 prefill: %d F16 shared-expert projections -> MXFP8 copies", n_copies - before);
}

// Activation scratch for the MXFP8 route: E4M3 [max_tokens, max_K] plus SfAtom scales, sized once at the
// largest projection. A refusal leaves every field zero.
void alloc_mxfp8_act_scratch(QuantScratch& qs, VRAMAllocator* alloc, int max_tokens, int64_t max_k) {
    qs.mxfp8_act_data_size = static_cast<size_t>(max_tokens) * max_k;
    qs.mxfp8_act_sf_size = mxfp8_sfatom_size(max_tokens, static_cast<int>(max_k));
    qs.mxfp8_act_data = DeviceOwned<void>::allocate(alloc, qs.mxfp8_act_data_size, "mxfp8_act_data");
    qs.mxfp8_act_sf = DeviceOwned<void>::allocate(alloc, qs.mxfp8_act_sf_size, "mxfp8_act_sf");
    if (!qs.mxfp8_act_data.get() || !qs.mxfp8_act_sf.get()) {
        IMP_LOG_WARN("GDN MXFP8 prefill: activation scratch (%.1f MiB) refused, the copies stay unused",
                     (qs.mxfp8_act_data_size + qs.mxfp8_act_sf_size) / (1024.0 * 1024.0));
        qs.mxfp8_act_data.reset();
        qs.mxfp8_act_sf.reset();
        qs.mxfp8_act_data_size = qs.mxfp8_act_sf_size = 0;
    }
}

}  // namespace

void QuantPipeline::nvfp4_prefill_cache_gdn_projections_(const ModelConfig& cfg, cudaStream_t stream) {
    const auto& gemm_cfg = dispatch_policy().gemm;
    const ProjSelection nv = parse_projection_selection(gemm_cfg.nvfp4_gdn_proj_prefill,
                                                        "gemm.nvfp4_gdn_proj_prefill");
    // "auto" = "fp8rows": in/gate/out run the MXFP8 GEMM on the FP8 decode sidecar's own rows (no
    // second copy), and Phase 4b frees the F16 sources. Qwen3.6-35B-A3B: 26496 -> 23804 MiB, PPL
    // 6.7998 -> 6.7308, pp2048 -4.7 %.
    std::string mx_spec = gemm_cfg.mxfp8_gdn_proj_prefill;
    if (mx_spec == "auto")
        mx_spec = "fp8rows";
    const bool fp8rows = mx_spec == "fp8rows";
    ProjSelection mx = parse_projection_selection(fp8rows ? "all" : mx_spec, "gemm.mxfp8_gdn_proj_prefill");
    const bool shared_mx = gemm_cfg.mxfp8_shared_ffn_prefill == "on";
    if (!nv.any() && !mx.any() && !shared_mx)
        return;

    int n_nv = 0, n_mx = 0;
    size_t nv_bytes = 0, mx_bytes = 0;
    int64_t mx_max_k = 0;

    auto quantize_nvfp4 = [&](const Tensor& w) {
        if (wcache_->nvfp4_sfatom_prefill.contains(w.data))
            return;
        Tensor fp16_view(w.data, QType::F16, 2, w.shape, /*on_device=*/true);
        const float tscale = calibrate_nvfp4_scales(fp16_view, stream);
        NvFP4Owned result;
        quantize_fp16_to_nvfp4_with_scale(fp16_view, tscale, result, stream);
        result.tensor_scale = tscale;
        result.N = static_cast<int>(w.shape[0]);
        result.K = static_cast<int>(w.shape[1]);

        NvFP4SfAtomOwned cw;
        convert_nvfp4_to_sfatom(result, cw, stream);  // owns the SfAtom buffer, borrows packed data
        IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
        // The linear micro-scales only feed the SfAtom conversion; no GEMV reads this copy.
        result.scales_owned.reset();
        result.micro_scales = nullptr;
        nv_bytes += (static_cast<size_t>(w.shape[0]) * w.shape[1] / 2) + cw.sf_bytes;
        wcache_->nvfp4_sfatom_prefill_src.emplace_back(std::move(result));
        wcache_->nvfp4_sfatom_prefill[w.data] = NvFP4SfAtomCacheEntry(std::move(cw));
        n_nv++;
    };

    auto quantize_mxfp8 = [&](const Tensor& w) {
        if (wcache_->mxfp8_sfatom_prefill.contains(w.data))
            return;
        MxFP8SfAtomWeight cw;
        cw.N = w.shape[0];
        cw.K = w.shape[1];
        cw.data_bytes = static_cast<size_t>(cw.N) * cw.K;
        cw.sf_bytes = mxfp8_sfatom_size(static_cast<int>(cw.N), static_cast<int>(cw.K));
        auto data = DeviceOwned<void>::allocate(vram_alloc_, cw.data_bytes, "mxfp8_prefill_copy");
        auto sf = data ? DeviceOwned<void>::allocate(vram_alloc_, cw.sf_bytes, "mxfp8_prefill_sf")
                       : DeviceOwned<void>{};
        if (!data || !sf) {
            IMP_LOG_WARN("MXFP8 prefill: copy of [%lld x %lld] refused (VRAM), kept FP16",
                         (long long)w.shape[0], (long long)w.shape[1]);
            data.reset();  // nothing enqueued yet
            return;
        }
        quantize_fp16_to_mxfp8_sfatom(w.data, data.get(), sf.get(), static_cast<int>(cw.N),
                                      static_cast<int>(cw.K), stream);
        IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
        cw.data = data.get();
        cw.scale_factors = sf.get();
        mx_bytes += cw.data_bytes + cw.sf_bytes;
        wcache_->mxfp8_sfatom_prefill[w.data] = MxFP8SfAtomCacheEntry(cw, std::move(data), std::move(sf));
        n_mx++;
        mx_max_k = std::max(mx_max_k, w.shape[1]);
    };

    // A projection named in both flags gets the MXFP8 copy only; a borrowed view takes neither.
    auto place = [&](const Tensor& w, bool want_mx, bool want_nv) {
        if (!eligible_f16_projection(w) || wcache_->mxfp8_sfatom_prefill.contains(w.data))
            return;  // native NVFP4 / FP8 projections already have their own prefill route
        // fp8rows without FP8 rows for this projection (Qwen3.5-4B GGUF): NVFP4 per its own flag,
        // no MXFP8 copy (pp2048 -6.9 % on the F16 route).
        if (want_mx && !fp8rows)
            quantize_mxfp8(w);
        else if (want_nv)
            quantize_nvfp4(w);
    };

    if (fp8rows) {
        wcache_->gdn_fp8rows = true;
        const RowViews v = borrow_gdn_fp8_rows(*model_, cfg.n_layers, *wcache_, vram_alloc_, stream);
        n_mx += v.n;
        mx_bytes += v.bytes;
        mx_max_k = std::max(mx_max_k, v.max_k);
        const RowViews a = borrow_attn_fp8_rows(*model_, cfg.n_layers, *wcache_, vram_alloc_, stream);
        n_mx += a.n;
        mx_bytes += a.bytes;
        mx_max_k = std::max(mx_max_k, a.max_k);
    }
    for (int i = 0; i < cfg.n_layers; i++) {
        const auto& L = model_->layer(i);
        if (!L.ssm_in.data || !L.gdn_gate.data)
            continue;  // GDN layers only (Mamba2 pure-SSM layers keep the FP16 path)
        place(L.ssm_in, mx.in, nv.in);
        place(L.gdn_gate, mx.gate, nv.gate);
        place(L.ssm_out, mx.out, nv.out);
    }
    place_shared_ffn(*model_, cfg.n_layers, shared_mx, n_mx, quantize_mxfp8);

    wcache_->nvfp4_sfatom_prefill_bytes = nv_bytes;
    wcache_->mxfp8_sfatom_prefill_bytes = mx_bytes;

    if (n_nv > 0)
        IMP_LOG_INFO(
            "GDN NVFP4 prefill: %d F16 in/gate/out projections -> NVFP4 (%.1f MiB), M>32 rows on "
            "the NVFP4 tile GEMM",
            n_nv, nv_bytes / (1024.0 * 1024.0));
    else if (nv.any())
        IMP_LOG_INFO("GDN NVFP4 prefill: no eligible F16 GDN projection (flag on, model has none)");

    if (n_mx > 0) {
        auto& qs = *qscratch_;
        alloc_mxfp8_act_scratch(qs, vram_alloc_, max_tokens_, mx_max_k);
        IMP_LOG_INFO(
            "GDN MXFP8 prefill: %d F16 projections -> %s (%.1f MiB), M>32 rows on the "
            "own MXFP8 tile GEMM; activation scratch %.1f MiB",
            n_mx, fp8rows ? "views of the FP8 sidecar rows, scales only" : "MXFP8 copies",
            mx_bytes / (1024.0 * 1024.0),
            (qs.mxfp8_act_data_size + qs.mxfp8_act_sf_size) / (1024.0 * 1024.0));
    } else if (mx.any()) {
        IMP_LOG_INFO("GDN MXFP8 prefill: no eligible F16 GDN projection (flag on, model has none)");
    }
}

}  // namespace imp
