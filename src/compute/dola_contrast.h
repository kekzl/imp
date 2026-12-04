#pragma once

#include <cuda_runtime.h>

namespace imp {

// DoLa contrast of one row (core/dola.h), in place on `final_row` [V]:
//   lf = log_softmax(final), lp = log_softmax(prem[c*]), c* = argmax_c JS(final, prem[c]) (HF kl_div form,
//   first maximum; c* = 0 when n_prem == 1);
//   final_row[i] = final[i] < max(final) + log(relative_top) ? -1e30 : lf[i] - lp[i].
// prem: [n_prem x V] FP32 rows. work: >= 3 * (n_prem + 1) floats of device scratch. selected (nullable,
// device): receives c*.
void dola_contrast(float* final_row, const float* prem, int n_prem, int V, float relative_top, float* work,
                   int* selected, cudaStream_t stream);

}  // namespace imp
