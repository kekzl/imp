// Inkling2-Loop attention, the one-pass row form (inkling_ops.h attention_row_form): what attention() runs
// when neither the key-chunked nor the GEMM form serves. Kernel moved verbatim from inkling_attn.cu.

#include "compute/inkling_ops.h"

#include "compute/inkling_detail.cuh"
#include "core/logging.h"

namespace imp::inkling {

namespace {

using namespace detail;

constexpr int kAttnThreads = 64;
constexpr int kAttnMaxHd = 128;

// One block per (token, head): each thread runs an online softmax over its strided keys.
__global__ void attention_k(AttnArgs a) {
    __shared__ float sq[kAttnMaxHd];
    __shared__ float sr[32];
    __shared__ float sh[kAttnThreads / 32];
    __shared__ float sacc[kAttnThreads * kAttnMaxHd];
    const int t = blockIdx.x / a.n_heads, head = blockIdx.x % a.n_heads;
    const int kvh = head / (a.n_heads / a.n_kv);
    const int pos = *a.d_pos + t;
    const int lo = a.window > 0 ? max(0, pos - a.window + 1) : 0;
    const size_t row = (size_t)t * a.stride;
    const float tau = a.log_alpha > 0.0f
                          ? 1.0f + a.log_alpha * logf(fmaxf(static_cast<float>(pos + 1) / a.log_floor, 1.0f))
                          : 1.0f;
    // q = clip(q * scale) * tau
    float ss = 0.0f;
    for (int i = threadIdx.x; i < a.hd; i += blockDim.x) {
        sq[i] = __half2float(a.q[row + (size_t)head * a.hd + i]) * a.q_scale[head * a.hd + i];
        ss += sq[i] * sq[i];
    }
    if ((int)threadIdx.x < a.d_rel)
        sr[threadIdx.x] = __half2float(a.rel[row + (size_t)head * a.d_rel + threadIdx.x]) *
                          a.rel_scale[head * a.d_rel + threadIdx.x];
    const float qf = fminf(a.q_thr / (sqrtf(block_sum(ss, sh)) + 1e-6f), 1.0f) * tau * a.scale;
    float rss = 0.0f;
    for (int i = 0; i < a.d_rel; ++i)
        rss += sr[i] * sr[i];
    const float rf = fminf(a.rel_thr / (sqrtf(rss) + 1e-6f), 1.0f) * tau;

    float acc[kAttnMaxHd];
    for (int i = 0; i < a.hd; ++i)
        acc[i] = 0.0f;
    float m = -FLT_MAX, l = 0.0f;
    for (int k = lo + threadIdx.x; k <= pos; k += blockDim.x) {
        const int slot = kv_slot(k, a.ring, a.blocks, a.kv_block);
        const half* kp = a.k + ((size_t)slot * a.n_kv + kvh) * a.hd;
        const half* vp = a.v + ((size_t)slot * a.n_kv + kvh) * a.hd;
        float dot = 0.0f;
        for (int i = 0; i < a.hd; ++i)
            dot += sq[i] * __half2float(kp[i]);
        const int d = pos - k;
        float bias = 0.0f;
        if (d < a.rel_extent)
            for (int i = 0; i < a.d_rel; ++i)
                bias += sr[i] * a.proj[(size_t)d * a.d_rel + i];
        const float sc = dot * qf + bias * rf;
        if (sc > m) {
            const float f = expf(m - sc);
            l *= f;
            for (int i = 0; i < a.hd; ++i)
                acc[i] *= f;
            m = sc;
        }
        const float p = expf(sc - m);
        l += p;
        for (int i = 0; i < a.hd; ++i)
            acc[i] += p * __half2float(vp[i]);
    }
    const float sink = __half2float(a.sink[row + head]);
    const float gm = fmaxf(block_max(m, sh), sink);
    const float f = l > 0.0f ? expf(m - gm) : 0.0f;
    const float total = block_sum(l * f, sh) + expf(sink - gm);
    for (int i = 0; i < a.hd; ++i)
        sacc[threadIdx.x * kAttnMaxHd + i] = acc[i] * f;
    __syncthreads();
    for (int i = threadIdx.x; i < a.hd; i += blockDim.x) {
        float v = 0.0f;
        for (int th = 0; th < (int)blockDim.x; ++th)
            v += sacc[th * kAttnMaxHd + i];
        const float g = __half2float(a.gate[row + (size_t)head * a.hd + i]);
        a.out[((size_t)t * a.n_heads + head) * a.hd + i] = __float2half(v / total / (1.0f + expf(-g)));
    }
}

}  // namespace

void attention_row_form(const AttnArgs& a, cudaStream_t s) {
    attention_k<<<a.T * a.n_heads, kAttnThreads, 0, s>>>(a);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp::inkling
