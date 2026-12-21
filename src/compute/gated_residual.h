#pragma once

// Qwen4Exp gated residual (hyper-connections). The residual stream is hc x d wide; each block
// reads one d-wide mix of the streams and writes its output back through hc scalar gates.
//
//   normed = grouped_rmsnorm(hidden, w)                       [n, hc*d], (1 + w), one RMS per (row, stream)
//   low    = silu(normed @ down^T / hc)                        [n, lowrank]
//   mixw   = sigmoid(low @ up^T)                               [n, hc*d]
//   mixed  = mean_s(mixw[:, s] * normed[:, s])                 [n, d]         -> block input
//   inj    = 2 * sigmoid(normed @ inject^T / hc)               [n, hc]
//   hidden[:, s] += block_out * inj[:, s]                      for every stream s
//
// The two GEMMs go through gemm(); everything else is here. FP16 in and out, FP32 arithmetic.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "core/tensor.h"

namespace imp {

// out[t, s*d + j] = x[t, s*d + j] / rms(x[t, s*d : s*d + d]) * (1 + w[s*d + j]).
void hc_grouped_rmsnorm(const Tensor& x, const Tensor& w, Tensor& out, int hc, int d, float eps,
                        cudaStream_t stream);

// One row: out[j] = sum over s of grouped_rmsnorm(x, w)[s*d + j], the streams normed with a block's
// weights and mixed uniformly (expert prefetch next-layer router input). False: nothing launched.
[[nodiscard]] bool hc_norm_sum(const half* x, const half* w, half* out, int hc, int d, float eps,
                               cudaStream_t stream);

// x = silu(x / hc), in place. [n, lowrank] FP16.
void hc_silu_div(Tensor& x, int hc, cudaStream_t stream);

// out[t, j] = mean over s of sigmoid(mixw[t, s*d + j]) * normed[t, s*d + j]; out2, out3 (optional) get
// copies.
void hc_mix(const Tensor& mixw, const Tensor& normed, Tensor& out, int hc, int d, cudaStream_t stream,
            Tensor* out2 = nullptr, Tensor* out3 = nullptr);

// n = 1: grouped_rmsnorm + low = silu(normed @ down^T / hc) + inj = 2*sigmoid(normed @ inject^T / hc) in
// one kernel, bit-identical to the separate kernels. False (nothing launched): n != 1, hc > 8, d % 8,
// hc*d % 16, hc*d > 16384, an x/w/normed/weight pointer not 16-byte aligned or a non-FP16 operand. prefetch:
// immutable weights the next kernel reads, pulled into L2 while this latency-bound kernel leaves DRAM idle.
[[nodiscard]] bool hc_read_decode(const Tensor& x, const Tensor& w, const Tensor& down, const Tensor* inject,
                                  Tensor& normed, Tensor& low, Tensor& inj, int hc, int d, float eps,
                                  cudaStream_t stream, const Tensor* prefetch = nullptr);

// n = 1: gemm(low, up) + hc_mix in one kernel, bit-identical to the pair. False (nothing launched):
// hc != 4, n != 1, lowrank % 16, a shape mismatch, low/up not 16-byte aligned or a non-FP16 operand.
[[nodiscard]] bool hc_up_mix_decode(const Tensor& low, const Tensor& up, const Tensor& normed, Tensor& out,
                                    int hc, int d, cudaStream_t stream, Tensor* out2 = nullptr,
                                    Tensor* out3 = nullptr);

// Spec-verify rows: 2..kHcDecodeRowsMax dense token rows, one launch each, grid y = row; row r's bits equal
// its n = 1 call. False (nothing launched) outside that range or where the n = 1 call would decline.
inline constexpr int kHcDecodeRowsMax = 4;
[[nodiscard]] bool hc_read_decode_rows(const Tensor& x, const Tensor& w, const Tensor& down,
                                       const Tensor* inject, Tensor& normed, Tensor& low, Tensor& inj, int hc,
                                       int d, float eps, cudaStream_t stream,
                                       const Tensor* prefetch = nullptr);
[[nodiscard]] bool hc_up_mix_decode_rows(const Tensor& low, const Tensor& up, const Tensor& normed,
                                         Tensor& out, int hc, int d, cudaStream_t stream,
                                         Tensor* out2 = nullptr, Tensor* out3 = nullptr);

// n > 1, hc = 4, (hc*d) % 2048 == 0: grouped_rmsnorm + inj = 2*sigmoid(normed @ inject^T / hc) per row
// in one kernel. normed is bit-identical to hc_grouped_rmsnorm; the inject dot is FP32 (the GEMM it
// replaces accumulates FP16). inject may be null. write_h + write_mixed (inject required): hc_write
// of the previous block first, x updated in place with the gates still in inj, bit-identical to
// hc_write. False: nothing launched.
[[nodiscard]] bool hc_norm_inject(const Tensor& x, const Tensor& w, const Tensor* inject, Tensor& normed,
                                  Tensor& inj, int hc, int d, float eps, cudaStream_t stream,
                                  const Tensor* write_h = nullptr, const Tensor* write_mixed = nullptr);

// n > 1, hc = 4: mixw = low @ up^T (FP16 MMA, FP16 within 64-wide K steps, FP32 across) and hc_mix in
// one kernel; mixw never reaches memory. d % 32, lowrank % 64. False: nothing launched.
// silu_low: low is the raw down output; the kernel applies hc_silu_div (same bits) and leaves low as is.
[[nodiscard]] bool hc_up_mix(const Tensor& low, const Tensor& up, const Tensor& normed, Tensor& out, int hc,
                             int d, cudaStream_t stream, Tensor* out2 = nullptr, Tensor* out3 = nullptr,
                             bool silu_low = false);

// hidden[t, s*d + j] += (h - mixed)[t, j] * inj[t, s]: hc_sub + hc_inject_add in one kernel.
void hc_write(Tensor& hidden, const Tensor& h, const Tensor& mixed, const Tensor& inj, int hc, int d,
              cudaStream_t stream);

// inj = 2 * sigmoid(inj / hc), in place. [n, hc] FP16.
void hc_inject_weights(Tensor& inj, int hc, cudaStream_t stream);

// hidden[t, s*d + j] += out[t, j] * inj[t, s].
void hc_inject_add(Tensor& hidden, const Tensor& out, const Tensor& inj, int hc, int d, cudaStream_t stream);

// out = a - b, elementwise FP16 (block output recovered from the block's h + out convention).
void hc_sub(const Tensor& a, const Tensor& b, Tensor& out, cudaStream_t stream);

// dst[t, s*d + j] = src[t, j] for every stream s (the embedding repeated hc times).
void hc_repeat(const Tensor& src, Tensor& dst, int hc, int d, cudaStream_t stream);

}  // namespace imp
