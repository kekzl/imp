#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace imp {

// The legacy group RMSNorm kernel (shared-memory tree, any group size): group_rmsnorm (ssm.h) takes the
// register form for groups of 256 / 512 / 1024 with the same bits; tests compare the two.
void group_rmsnorm_reference(const Tensor& x, const Tensor& weight, Tensor& out, int n_groups, float eps,
                             cudaStream_t stream);

}  // namespace imp
