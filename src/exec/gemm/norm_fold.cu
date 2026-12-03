// RMSNorm fold across an M=1 NVFP4 residual GEMV and the next NVFP4 GEMV (quant/nvfp4_gemm.h).
// The residual producer arms the fold for the norm that follows it; that norm's site takes it
// when its GEMV is fold-aware and otherwise runs rmsnorm() as before (the producer's extra
// output is then overwritten). Slots are zeroed once per M=1 forward.
#include "exec/gemm/norm_fold.h"
#include "exec/gemm/gemm_router.h"
#include "exec/layer_shape.h"
#include "model/model.h"
#include "quant/nvfp4_gemm.h"
#include "core/logging.h"
#include "memory/engine_arena.h"
#include <cuda_runtime.h>

namespace imp {

namespace {
// Two producers per layer; the slack covers a final norm and odd layer shapes.
int norm_fold_slots(int n_layers) { return (2 * n_layers) + 4; }
// Kernel, not cudaMemsetAsync: a memset node in imp-server's AsyncGraphLoop conditional body
// faults with an illegal address (degen_suite 8/14 FAIL with memset, 50/50 with this kernel).
__global__ void norm_fold_zero_kernel(unsigned long long* p, int n) {
    const int i = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (i < n)
        p[i] = 0ull;
}
}  // namespace

void NormFold::norm_fold_begin_(int n, cudaStream_t stream) {
    norm_fold_slot_ = 0;
    svc_.norm_fold.clear();
    norm_fold_on_ = n == 1 && !svc_.calib && svc_.lora == nullptr && svc_.looped == nullptr &&
                    svc_.cvec == nullptr && svc_.sae_rows.empty() && svc_.compute_dtype == QType::F16 &&
                    !svc_.model->config().parallel_block;
    if (!norm_fold_on_)
        return;
    const size_t bytes = sizeof(unsigned long long) *
                         static_cast<size_t>(norm_fold_slots(svc_.model->config().n_layers));
    if (!norm_fold_ssq_) {
        StableSpan<std::byte> slab = engine_arena().take_bytes(bytes);
        if (slab.empty()) {
            IMP_LOG_WARN("norm fold: %zu B unavailable from the T2 arena, off", bytes);
            norm_fold_on_ = false;
            return;
        }
        norm_fold_ssq_ = slab.as<unsigned long long>();
    }
    const int n_slots = norm_fold_slots(svc_.model->config().n_layers);
    norm_fold_zero_kernel<<<(n_slots + 255) / 256, 256, 0, stream>>>(norm_fold_ssq_.data(), n_slots);
    IMP_CUDA_CHECK_LAUNCH();
}

NvFP4NormFoldOut NormFold::norm_fold_arm_(int layer, bool after_ffn, const Tensor& no) {
    svc_.norm_fold.clear();
    if (!norm_fold_on_ || norm_fold_slot_ >= norm_fold_slots(svc_.model->config().n_layers))
        return {};
    const int n_layers = svc_.model->config().n_layers;
    const Tensor* gamma = nullptr;
    if (!after_ffn)
        gamma = &ffn_norm_weight(svc_.model->layer(layer));
    else if (layer + 1 < n_layers)
        gamma = &svc_.model->layer(layer + 1).attn_norm;
    else
        gamma = &svc_.model->output_norm();
    if (gamma->data == nullptr || gamma->qtype != QType::F16 || no.qtype != QType::F16 ||
        gamma->numel() != no.shape[no.ndim - 1])
        return {};
    NvFP4NormFoldOut f;
    f.gamma = static_cast<const half*>(gamma->data);
    f.offset = svc_.norm_w_off;
    f.out = static_cast<half*>(no.data);
    f.ssq = norm_fold_ssq_.data() + norm_fold_slot_++;
    svc_.norm_fold.stamp(no.data, gamma->data, 1, f.ssq);
    return f;
}

NvFP4NormFoldIn NormFold::norm_fold_take_(const Tensor& norm_w, const Tensor& no, const Tensor& h,
                                          float eps) {
    NvFP4NormFoldIn f;
    if (svc_.norm_fold.matches(no.data, norm_w.data, 1) && h.shape[0] == 1) {
        f.ssq = svc_.norm_fold.payload;
        f.d = static_cast<float>(h.shape[h.ndim - 1]);
        f.eps = eps;
    }
    svc_.norm_fold.clear();
    return f;
}

NvFP4NormFoldIn NormFold::norm_fold_or_norm_(bool allow, const Tensor& h, const Tensor& w, Tensor& no,
                                             TensorID consumer_id, int n, float eps, const GemmMode& mode,
                                             cudaStream_t stream) {
    NvFP4NormFoldIn f = norm_fold_take_(w, no, h, eps);
    if (!allow)
        f = {};
    if (!f.ssq)
        gemm_.rmsnorm_for_smallm_(h, w, no, consumer_id, n, eps, mode, stream, svc_.norm_w_off);
    return f;
}

}  // namespace imp
