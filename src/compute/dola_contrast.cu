// DoLa contrast (core/dola.h): row statistics, Jensen-Shannon per candidate, masked log-ratio.
// Three launches over L2-resident rows: (1 + n_prem) stats blocks, n_prem JS blocks, a V-wide write.

#include "compute/dola_contrast.h"
#include "compute/warp_reduce.cuh"
#include "core/logging.h"

#include <cfloat>
#include <cmath>

namespace imp {

namespace {

constexpr int kThreads = 1024;
constexpr float kMasked = -1e30f;  // the ban value of sampling_penalties.cu

// work[r] = max, work[n_rows + r] = logsumexp of row r (0 = final, 1.. = premature).
__global__ void dola_stats_kernel(const float* __restrict__ final_row, const float* __restrict__ prem, int V,
                                  int n_rows, float* __restrict__ work) {
    __shared__ float s_buf[32];
    const int r = static_cast<int>(blockIdx.x);
    const float* x = r == 0 ? final_row : prem + (static_cast<size_t>(r - 1) * V);
    float m = -FLT_MAX;
    for (int i = static_cast<int>(threadIdx.x); i < V; i += kThreads)
        m = fmaxf(m, x[i]);
    m = block_reduce_max(m, s_buf);
    __syncthreads();
    float s = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < V; i += kThreads)
        s += __expf(x[i] - m);
    s = block_reduce_sum(s, s_buf);
    if (threadIdx.x == 0) {
        work[r] = m;
        work[n_rows + r] = m + logf(s);
    }
}

// work[2 * n_rows + c] = sum_i M (log M - lf) + M (log M - lc), M = (pf + pc) / 2 (HF kl_div(log p, M)).
__global__ void dola_js_kernel(const float* __restrict__ final_row, const float* __restrict__ prem, int V,
                               int n_rows, float* __restrict__ work) {
    __shared__ float s_buf[32];
    const int c = static_cast<int>(blockIdx.x);
    const float* p = prem + (static_cast<size_t>(c) * V);
    const float lse_f = work[n_rows];
    const float lse_c = work[n_rows + 1 + c];
    float acc = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < V; i += kThreads) {
        const float lf = final_row[i] - lse_f;
        const float lc = p[i] - lse_c;
        const float mm = 0.5f * (expf(lf) + expf(lc));
        if (mm > 0.0f) {
            const float lm = logf(mm);
            acc += mm * ((lm - lf) + (lm - lc));
        }
    }
    acc = block_reduce_sum(acc, s_buf);
    if (threadIdx.x == 0)
        work[(2 * n_rows) + c] = acc;
}

__global__ void dola_write_kernel(float* __restrict__ final_row, const float* __restrict__ prem, int V,
                                  int n_prem, float log_rt, const float* __restrict__ work,
                                  int* __restrict__ selected) {
    __shared__ int s_sel;
    const int n_rows = n_prem + 1;
    if (threadIdx.x == 0) {
        int best = 0;
        for (int c = 1; c < n_prem; ++c)
            if (work[(2 * n_rows) + c] > work[(2 * n_rows) + best])
                best = c;
        s_sel = best;
        if (selected != nullptr && blockIdx.x == 0)
            *selected = best;
    }
    __syncthreads();
    const int i = (static_cast<int>(blockIdx.x) * blockDim.x) + static_cast<int>(threadIdx.x);
    if (i >= V)
        return;
    const float f = final_row[i];
    const float thresh = work[0] + log_rt;  // max(final) + log(relative_top): the same cut in logit space
    const float lse_f = work[n_rows];
    const float lse_c = work[n_rows + 1 + s_sel];
    final_row[i] = f < thresh ? kMasked : (f - lse_f) - (prem[(static_cast<size_t>(s_sel) * V) + i] - lse_c);
}

}  // namespace

void dola_contrast(float* final_row, const float* prem, int n_prem, int V, float relative_top, float* work,
                   int* selected, cudaStream_t stream) {
    IMP_CHECK(final_row != nullptr && prem != nullptr && work != nullptr && n_prem >= 1 && V > 0 &&
                  relative_top > 0.0f && relative_top <= 1.0f,
              "dola_contrast: bad arguments (n_prem %d, V %d, relative_top %g)", n_prem, V,
              static_cast<double>(relative_top));
    const int n_rows = n_prem + 1;
    dola_stats_kernel<<<n_rows, kThreads, 0, stream>>>(final_row, prem, V, n_rows, work);
    IMP_CUDA_CHECK_LAUNCH();
    if (n_prem > 1) {
        dola_js_kernel<<<n_prem, kThreads, 0, stream>>>(final_row, prem, V, n_rows, work);
        IMP_CUDA_CHECK_LAUNCH();
    } else {
        IMP_CUDA_CHECK_LOG(
            cudaMemsetAsync(work + (static_cast<size_t>(2) * n_rows), 0, sizeof(float), stream));
    }
    constexpr int kWriteThreads = 256;
    dola_write_kernel<<<(V + kWriteThreads - 1) / kWriteThreads, kWriteThreads, 0, stream>>>(
        final_row, prem, V, n_prem, logf(relative_top), work, selected);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp
