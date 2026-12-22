#pragma once

// Verify-row forms of hc_read / hc_up_mix (gated_residual.h) with one weight read for 2..3 token rows; every
// row's bits equal its n = 1 call. Shapes are checked by the callers in gated_residual.cu. False = nothing
// launched (row count or shared memory outside the form), the caller launches its per-token grid.

#include <cuda_runtime.h>

#include "core/tensor.h"

namespace imp {

[[nodiscard]] bool hc_read_rows_shared(const Tensor& x, const Tensor& w, const Tensor& down,
                                       const Tensor* inject, Tensor& normed, Tensor& low, Tensor& inj, int hc,
                                       int d, float eps, cudaStream_t stream, const Tensor* prefetch,
                                       int n_tok);

[[nodiscard]] bool hc_up_mix_rows_shared(const Tensor& low, const Tensor& up, const Tensor& normed,
                                         Tensor& out, int d, cudaStream_t stream, Tensor* out2, Tensor* out3,
                                         int n_tok);

}  // namespace imp
