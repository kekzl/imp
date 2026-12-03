#pragma once

// RMSNorm fold across an M=1 NVFP4 residual GEMV and the next NVFP4 GEMV (quant/nvfp4_gemm.h, norm_fold.cu).
// Attention, FFN, GDN and the LM head call it, so it sits beside GemmRouter, not on GraphExecutor (B-173
// step 4). Held by value in GraphExecutor (norm_fold()); the stamp is ExecServices::norm_fold.

#include "core/tensor.h"
#include "core/tensor_kind.h"
#include "exec/exec_services.h"
#include "memory/span.h"
#include "quant/nvfp4_gemm.h"

#include <cuda_runtime.h>

namespace imp {

class GemmRouter;
struct GemmMode;

class NormFold {
public:
    NormFold(ExecServices svc, GemmRouter& gemm) : svc_(svc), gemm_(gemm) {}
    NormFold(const NormFold&) = delete;
    NormFold& operator=(const NormFold&) = delete;

    // begin: per forward. arm: at an M=1 NVFP4 residual producer, targets the next norm. take: at that norm;
    // ssq == nullptr means run rmsnorm() as before.
    void norm_fold_begin_(int n, cudaStream_t stream);
    NvFP4NormFoldOut norm_fold_arm_(int layer, bool after_ffn, const Tensor& no);
    NvFP4NormFoldIn norm_fold_take_(const Tensor& norm_w, const Tensor& no, const Tensor& h, float eps);
    // take (when allow), else rmsnorm_for_smallm_() into no.
    NvFP4NormFoldIn norm_fold_or_norm_(bool allow, const Tensor& h, const Tensor& w, Tensor& no,
                                       TensorID consumer_id, int n, float eps, const GemmMode& mode,
                                       cudaStream_t stream);

private:
    ExecServices svc_;
    GemmRouter& gemm_;
    StableSpan<unsigned long long> norm_fold_ssq_;  // fixed-point slots, engine arena, zeroed per M=1 forward
    int norm_fold_slot_ = 0;
    bool norm_fold_on_ = false;  // this forward: n == 1, flag on, not deterministic
};

}  // namespace imp
