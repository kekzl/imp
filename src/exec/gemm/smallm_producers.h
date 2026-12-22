#pragma once

// Producers of the small-M NVFP4 activation scratch outside GemmRouter: the launch that writes a GEMM's FP16
// input also writes its quantize when consumer_id takes the small-M route (2..32 rows); else the plain op.

#include "core/tensor.h"
#include "core/tensor_kind.h"
#include "exec/gemm_mode.h"

#include <cuda_runtime.h>

namespace imp {

struct ExecServices;
class GemmRouter;
struct TransformerLayer;

// Consumer of the MoE input norm's quantize: the shared expert's up. None with a second pre-norm (Gemma-4),
// where the shared expert re-derives its input in the same buffer.
[[nodiscard]] TensorID moe_norm_consumer(const TransformerLayer& ly);

struct SmallMConsumer {
    TensorID id;
    int n;  // rows
    const GemmMode& mode;
};

// group_rmsnorm(y, w) in place [Mamba2 ssm_out input].
void group_rmsnorm_for_smallm(const ExecServices& svc, GemmRouter& gemm, Tensor& y, const Tensor& w,
                              int n_groups, float eps, const SmallMConsumer& to, cudaStream_t stream);

// relu_sqr_inplace(x) [Nemotron-H shared expert down input].
void relu_sqr_for_smallm(const ExecServices& svc, GemmRouter& gemm, Tensor& x, const SmallMConsumer& to,
                         cudaStream_t stream);

}  // namespace imp
