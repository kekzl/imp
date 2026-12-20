// LM-head pieces GemmRouter serves: the per-row FP8 head (gemm.nvfp4_lm_head=fp8, #2156) and its view,
// the FP8-tier head, lm_head_route() inputs, the NVFP4 head the GEMVs read and the batched-decode SfAtom
// head (#2937).

#include "exec/gemm/gemm_router.h"
#include "exec/gemm_context.h"
#include "exec/activation_calibrator.h"
#include "exec/inkling_forward.h"
#include "exec/quant_scratch.h"
#include "exec/weight_caches.h"
#include "exec/weight_handle.h"
#include "exec/workspace.h"
#include "model/model.h"
#include "exec/executor_kernels.h"
#include "exec/lm_head_route.h"
#include "compute/gemm.h"
#include "compute/layernorm.h"
#include "compute/lm_head_screen.h"
#include "quant/nvfp4_gemm.h"
#include "compute/nvfp4_sfatom_owned.h"
#include "compute/nvfp4_sfatom_quant.h"
#include "core/dispatch_policy.h"
#include "core/logging.h"
#include "core/process_diag.h"
#include "core/qtype.h"
#include "quant/fp8_quant.h"
#include "quant/nvfp4_gemm_tile.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <utility>

namespace imp {

bool GemmRouter::lm_head_fp8_view(const void*& weight, const float*& row_scales) const {
    if (svc_.wcache.lm_head_fp8.weight.data == nullptr)
        return false;
    weight = svc_.wcache.lm_head_fp8.weight.data;
    row_scales = svc_.wcache.lm_head_fp8.d_row_scales;
    return true;
}

// FP8-tier head (registry tier, not the #2156 cache): per-token activation scales, FP32 logits scaled per row
// after the GEMM (beta 0), so a row never depends on the other rows (was a batch-wide absmax).
bool GemmRouter::lm_head_fp8_tier_(const WeightHandle& lm_h, const Tensor& no, Tensor& lg,
                                   cudaStream_t stream) {
    const int n = static_cast<int>(no.shape[0]);
    const int d = static_cast<int>(no.shape[no.ndim - 1]);
    if (!svc_.qscratch.fp8_act.get() || !svc_.qscratch.d_act_row_scales.data() ||
        n > svc_.qscratch.act_row_scales_n || static_cast<size_t>(no.numel()) > svc_.qscratch.fp8_act_size ||
        !quantize_fp8_act_rows(no.data, svc_.qscratch.fp8_act.get(), n, d,
                               svc_.qscratch.d_act_row_scales.data(), stream))
        return false;
    int64_t wshape[2] = {lm_h.shape[0], lm_h.shape[1]};
    Tensor w8(lm_h.payload.fp8.data, QType::FP8_E4M3, 2, wshape, true);
    Tensor a8(svc_.qscratch.fp8_act.get(), QType::FP8_E4M3, no.ndim, no.shape, true);
    gemm_cublaslt(a8, w8, lg, 1.0f, 0.0f, nullptr, lm_h.payload.fp8.d_scale, stream);
    scale_rows_f32(static_cast<float*>(lg.data), svc_.qscratch.d_act_row_scales.data(), n,
                   static_cast<int>(lg.shape[lg.ndim - 1]), stream);
    return true;
}

LmHeadFacts GemmRouter::lm_head_facts_() const {
    // No handle = no head data, so no cache entry either (Phase 4 registers every non-null tensor).
    const WeightHandle* lm_h = (svc_.model->out_proj_id != kInvalidTensorID)
                                   ? &svc_.registry.handle(svc_.model->out_proj_id)
                                   : nullptr;
    LmHeadFacts f;
    f.tier = lm_h ? lm_h->primary_tier : StorageTier::Undefined;
    f.fp8_cache = lm_h != nullptr && lm_h->entries.fp8 != nullptr;
    f.nvfp4_cache = lm_h != nullptr && lm_h->entries.nvfp4 != nullptr;
    f.mxfp4_linear = f.tier == StorageTier::MXFP4 && lm_h->payload.mxfp4.linear_scales != nullptr;
    f.dp4a_ready = svc_.qscratch.q8_1_buf.data() != nullptr && svc_.compute_dtype == QType::F16 &&
                   is_dp4a_qtype(svc_.model->out_proj_.qtype);
    return f;
}

NvFP4QuantResult GemmRouter::lm_head_nvfp4_() const {
    const WeightHandle& h = svc_.registry.handle(svc_.model->out_proj_id);
    if (h.entries.nvfp4 != nullptr)
        // NOLINTNEXTLINE(cppcoreguidelines-slicing): the base is the view (weight_cache_entries.h)
        return *h.entries.nvfp4;
    const auto& cfg = svc_.model->config();
    NvFP4QuantResult r;
    r.packed_data = h.payload.nvfp4.data;
    r.micro_scales = h.payload.nvfp4.block_scales;
    r.tensor_scale = (h.payload.nvfp4.tensor_scale != nullptr) ? *h.payload.nvfp4.tensor_scale : 1.0f;
    r.N = cfg.vocab_size;
    r.K = cfg.d_model;
    return r;
}

bool GemmRouter::inkling_take_logits_(Tensor& lg, cudaStream_t stream) {
    if (!svc_.inkling || !svc_.inkling->logit_src || lg.shape[0] != 1)
        return false;
    const float* src = svc_.inkling->logit_src;
    svc_.inkling->logit_src = nullptr;
    return cudaMemcpyAsync(lg.data, src, static_cast<size_t>(lg.shape[1]) * sizeof(float),
                           cudaMemcpyDeviceToDevice, stream) == cudaSuccess;
}

namespace {
// gemm.lm_head_screen on one normed row x: NVFP4 scores into y, argmax_mask(y), the candidate tiles exact.
// False = no screen built (nothing launched) or K the exact kernel cannot split (y holds the scores).
bool screened_fp8_head(const WeightCaches& wc, const ModelConfig& cfg, const half* x, float* y,
                       const std::function<void(float*)>& argmax_mask, cudaStream_t stream) {
    if (wc.lm_head_screen_nvfp4.packed_data == nullptr || !wc.lm_head_screen_bound)
        return false;
    gemv_nvfp4_kpar_fp32(wc.lm_head_screen_nvfp4, x, y, cfg.vocab_size, cfg.d_model, stream);
    argmax_mask(y);
    float* c = wc.lm_head_screen_bound.get();
    return lm_head_screen_exact(wc.lm_head_fp8.weight.data, wc.lm_head_fp8.d_row_scales, c, x, y,
                                c + cfg.vocab_size, cfg.vocab_size, cfg.d_model, stream);
}
}  // namespace

// LM-head dispatch for the per-row FP8 E4M3 head (gemm.nvfp4_lm_head=fp8, #2156). One kernel
// family for n==1 decode, batched decode, ragged prefill and --perplexity: row bits never depend on n.
// An Inkling2 lookahead row takes its stored logits first.
bool GemmRouter::lm_head_fp8_(const Tensor& h, Tensor& lg, cudaStream_t stream,
                              const std::function<void(float*)>& argmax_mask) {
    const FP8CacheEntry& e = svc_.wcache.lm_head_fp8;
    if (e.weight.data == nullptr)
        return false;
    if (inkling_take_logits_(lg, stream))  // a row of an Inkling2 lookahead call: its logits exist
        return true;
    // Phase 4b may have freed the source head: no fallback exists past this point.
    IMP_CHECK(h.qtype == QType::F16 && lg.qtype == QType::F32,
              "FP8 LM head: hidden %s / logits %s, need F16 / F32", qtype_name(h.qtype),
              qtype_name(lg.qtype));
    const auto& cfg = svc_.model->config();
    const int n = static_cast<int>(h.shape[0]);
    Tensor no = svc_.view_tokens(svc_.norm_out, n);
    rmsnorm(h, svc_.model->output_norm(), no, cfg.rms_norm_eps, stream, svc_.norm_w_off);
    const auto* x = static_cast<const half*>(no.data);
    auto* y = static_cast<float*>(lg.data);
    if (n == 1 && argmax_mask && screened_fp8_head(svc_.wcache, cfg, x, y, argmax_mask, stream))
        return true;
    return gemv_fp8_rowscale_fp32(e.weight.data, e.d_row_scales, x, y, cfg.vocab_size, cfg.d_model, n,
                                  stream);
}

void GemmRouter::build_lm_head_sfatom_(cudaStream_t stream) {
    if (lm_head_sfatom_ready_)
        return;
    // Opt-in (gemm.nvfp4_lm_head_cutlass). Only batched decode (n>1) uses it;
    // single-stream (n==1) keeps the weight-bound M=1 GEMV.
    if (!dispatch_policy().gemm.nvfp4_lm_head_cutlass)
        return;
    // No handle = no head data (Phase 4 registers every non-null tensor).
    if (svc_.model->out_proj_id == kInvalidTensorID)
        return;
    const WeightCacheRefs& lm_e = svc_.registry.handle(svc_.model->out_proj_id).entries;
    if (lm_e.nvfp4 == nullptr)
        return;  // LM head is not in the NVFP4 decode cache (nvfp4_lm_head off / GDN)
    // Phase 3b's prefill cache may already hold the head's SfAtom: borrow it (both freed in
    // free_buffers). Qwen3-14B-NVFP4, gemm.nvfp4_lm_head=on: 46.4 MiB not built twice.
    if (const NvFP4SfAtomCacheEntry* ct = lm_e.nvfp4_sfatom; ct != nullptr && ct->scale_factors != nullptr) {
        NvFP4SfAtomWeight view = *ct;  // NOLINT(cppcoreguidelines-slicing): a sliced entry is a view
        lm_head_sfatom_ = NvFP4SfAtomCacheEntry(std::move(view));
        lm_head_sfatom_ready_ = lm_head_sfatom_.data != nullptr;
        IMP_LOG_INFO("LM head: batched-decode W4A4 GEMM borrows the prefill SfAtom (%zu KiB not duplicated)",
                     lm_head_sfatom_.sf_bytes / 1024);
        return;
    }
    // Borrows the FP4 data from the decode cache; allocates only the SfAtom scales.
    NvFP4SfAtomOwned built;
    convert_nvfp4_to_sfatom(*lm_e.nvfp4, built, stream);
    lm_head_sfatom_ = NvFP4SfAtomCacheEntry(std::move(built));  // owns the SfAtom scales
    if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
        IMP_LOG_WARN("LM head: SfAtom conversion failed (%s), GEMV path stays", cudaGetErrorString(err));
        lm_head_sfatom_ = NvFP4SfAtomCacheEntry{};
        return;
    }
    lm_head_sfatom_ready_ = (lm_head_sfatom_.data != nullptr && lm_head_sfatom_.scale_factors != nullptr);
    if (lm_head_sfatom_ready_)
        IMP_LOG_INFO(
            "LM head: NVFP4 tile GEMM enabled for batched decode "
            "(N=%lld K=%lld, +%zu KiB SfAtom scales)",
            static_cast<long long>(lm_head_sfatom_.N), static_cast<long long>(lm_head_sfatom_.K),
            lm_head_sfatom_.sf_bytes / 1024);
}

bool GemmRouter::lm_head_nvfp4_gemm_f32_(int rows, float* logits, cudaStream_t stream) {
    const auto& cfg = svc_.model->config();
    void* const ws = process_diag_deterministic() ? nullptr : svc_.qscratch.tile_workspace.get();
    return gemm_nvfp4_tile_f32(svc_.qscratch.tile_act_data.get(), svc_.qscratch.tile_act_sf.get(),
                               lm_head_sfatom_.data, lm_head_sfatom_.scale_factors,
                               lm_head_sfatom_.tensor_scale, logits, rows, cfg.vocab_size, cfg.d_model,
                               stream, ws, svc_.qscratch.tile_workspace_size);
}

void GemmRouter::release_lm_head_sfatom() {
    lm_head_sfatom_ = NvFP4SfAtomCacheEntry{};
    lm_head_sfatom_ready_ = false;
}

}  // namespace imp
