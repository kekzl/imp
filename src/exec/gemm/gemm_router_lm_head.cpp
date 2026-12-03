// LM-head pieces GemmRouter serves: the per-row FP8 head view (gemm.nvfp4_lm_head=fp8, #2156; its
// dispatch GraphExecutor::lm_head_fp8_ is in executor_inkling.cu), the FP8-tier head, lm_head_route()
// inputs and the NVFP4 head the GEMVs read.

#include "exec/gemm/gemm_router.h"
#include "exec/gemm_context.h"
#include "exec/activation_calibrator.h"
#include "exec/quant_scratch.h"
#include "exec/weight_caches.h"
#include "exec/weight_handle.h"
#include "exec/workspace.h"
#include "model/model.h"
#include "exec/executor_kernels.h"
#include "exec/lm_head_route.h"
#include "compute/gemm.h"
#include "compute/layernorm.h"
#include "core/logging.h"
#include "core/qtype.h"
#include "quant/fp8_quant.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

}  // namespace imp
