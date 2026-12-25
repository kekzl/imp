#pragma once

#include "core/tensor.h"
#include "quant/nvfp4_dequant_ws.h"
#include "quant/nvfp4_quant.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace imp {

// RMSNorm folded into an M=1 producer/consumer GEMV pair. Producer (residual GEMV) writes
// out[r] = half(h[r] * (gamma[r] + offset) * kNormFoldPrescale) and adds h[r]^2 to *ssq;
// consumer scales its fp32 dot by rsqrt(*ssq / d + eps) / kNormFoldPrescale. 2^-2 keeps
// |h * gamma| <= 2.71 * 65504 inside FP16. ssq = nullptr disables either side.
// ssq is fixed point (h^2 * 2^20, uint64): integer atomics are order-independent, float
// atomics made decode run-to-run nondeterministic (decode-path PPL 5.1080 / 5.1112).
inline constexpr float kNormFoldPrescale = 0.25f;
inline constexpr float kNormFoldSsqScale = 1048576.0f;
struct NvFP4NormFoldOut {
    const half* gamma = nullptr;
    float offset = 0.0f;
    half* out = nullptr;
    unsigned long long* ssq = nullptr;
};
struct NvFP4NormFoldIn {
    const unsigned long long* ssq = nullptr;
    float d = 1.0f;
    float eps = 0.0f;
};

// NVFP4 GEMV: y = A_nvfp4 @ x. A is packed_data+micro_scales+tensor_scale; x [K] or [K,1]
// FP16; y [M] or [M,1] FP16.
void gemv_nvfp4(const NvFP4QuantResult& A, const Tensor& x, Tensor& y, cudaStream_t stream = nullptr);

// NVFP4 GEMM via cuBLASLt (M>1, e.g. prefill); falls back to dequant+standard GEMM if
// cuBLASLt NVFP4 is unavailable. beta: output accumulation factor (default 0=overwrite);
// beta=1 enables residual-fused GEMM: y = dequant(A)@B + y. ws: the caller's dequant workspace
// (null: the lazy cudaMalloc buffer, refused under capture).
void gemm_nvfp4(const NvFP4QuantResult& A, const Tensor& B, Tensor& C, cudaStream_t stream = nullptr,
                float beta = 0.0f, Nvfp4DequantWorkspace* ws = nullptr);

// K-parallel NVFP4 GEMV host launchers for decode (M=1): raw NvFP4QuantResult+FP16
// pointers, no Tensor overhead. 128 threads (4 warps), 1 row/block, M blocks.

// Basic GEMV: y[M] = A_nvfp4[M,K] @ x[K]
void gemv_nvfp4_kpar(const NvFP4QuantResult& A, const half* x, half* y, int M, int K, cudaStream_t stream);

// FP32 output GEMV for LM head: y[M] = A_nvfp4[M,K] @ x[K] (float output)
void gemv_nvfp4_kpar_fp32(const NvFP4QuantResult& A, const half* x, float* y, int M, int K,
                          cudaStream_t stream, const NvFP4NormFoldIn& fold = {});

// Batched-M FP32 GEMV (LM head at batch>1): y[n_act, N_out] computed in one weight
// pass per launch. x is [n_act, K] row-major, y is [n_act, N_out] row-major.
void gemv_nvfp4_kpar_batched_fp32(const NvFP4QuantResult& A, const half* x, float* y, int N_out, int K,
                                  int n_act, cudaStream_t stream);
// Same result shape, one weight pass for up to 32 rows: above 4 rows the W4A16 GEMM, else the GEMV.
void nvfp4_head_rows_fp32(const NvFP4QuantResult& A, const half* x, float* y, int N_out, int K, int n_act,
                          cudaStream_t stream);

// Batched-M FP16 GEMM for small-M chunk forwards (spec-verify, #998): reads each NVFP4
// weight row once per MR<=4 activation tile instead of dequantizing the source (the M>1
// prefill fallback fully materializes the weight per call). Marlin recipe: dequant-to-FP16
// in smem + FP16 tensor-core MMA. M<=32, K%128==0.
size_t gemm_nvfp4_smallm_workspace_bytes(int N_out);
[[nodiscard]] bool gemm_nvfp4_smallm(const NvFP4QuantResult& W, const half* x, half* y, int M, int N_out, int K,
                       void* d_workspace, cudaStream_t stream, bool accumulate = false);
// A4 variant: both sides packed NVFP4 (activations quantized by the caller).
[[nodiscard]] bool gemm_nvfp4_smallm_a4(const NvFP4QuantResult& W, const NvFP4QuantResult& Xq, half* y, int M,
                          int N_out, int K, void* d_workspace, cudaStream_t stream,
                          bool accumulate = false);
// v2: native block-scaled mxf4nvf4 MMA on both plain-NVFP4 sides, fed by a producer/
// consumer cp.async pipeline (no dequant, no FP16 staging). M<=32, K%256==0, N%64==0; see
// nvfp4_gemm_smallm_v2.cu for design, gemm.h for the v1 postmortem motivating it.
int gemm_nvfp4_smallm_v2_stripes(int N_out, int K);
size_t gemm_nvfp4_smallm_v2_workspace_bytes(int N_out, int K);
[[nodiscard]] bool gemm_nvfp4_smallm_v2_a4(const NvFP4QuantResult& W, const NvFP4QuantResult& Xq, half* y, int M,
                             int N_out, int K, void* d_workspace, cudaStream_t stream,
                             bool accumulate = false);
// FP32-output twin for the batched LM head (samplers read float logits): single-stripe
// shapes only (a vocab-sized N tiles the card many times over), fresh output, no
// workspace; false otherwise. Same accumulators as the FP16 kernel, written before the
// FP16 rounding.
[[nodiscard]] bool gemm_nvfp4_smallm_v2_a4_f32(const NvFP4QuantResult& W, const NvFP4QuantResult& Xq, float* y, int M,
                                 int N_out, int K, cudaStream_t stream);
// Tuning hook (tests only): explicit stage depth {2,3,4,6} and stripe count.
[[nodiscard]] bool gemm_nvfp4_smallm_v2_a4_tuned(const NvFP4QuantResult& W, const NvFP4QuantResult& Xq, half* y, int M,
                                   int N_out, int K, void* d_workspace, cudaStream_t stream,
                                   bool accumulate, int stages, int stripes);
// Sibling variant: two or three weights with the same K sharing one quantized activation
// (FFN gate|up, GDN in|z, attention q|k|v) in ONE launch. Single-stripe policy applies to
// the COMBINED n-tile count (>=80 tiles), fresh outputs; returns false otherwise (caller
// falls back to single calls). Bit-identical per tensor to the single-tensor kernel at
// stripes=1.
constexpr int kSmallMV2MaxSiblings = 3;
struct SmallMV2Sibling {
    const NvFP4QuantResult* w;
    half* y;
    int N;
};
// W4A16 siblings (q|k|v) on one FP16 activation, beta 0, in one launch.
// N % 32 == 0, K % 128 == 0, M <= 32; d_workspace: gemm_nvfp4_smallm_multi_workspace_bytes(sum of N).
size_t gemm_nvfp4_smallm_multi_workspace_bytes(int n_total);
[[nodiscard]] bool gemm_nvfp4_smallm_multi(const SmallMV2Sibling* t, int count, const half* x, int M, int K,
                                           void* d_workspace, cudaStream_t stream);
// One weight, FP32 output (W4A16): residual streams and features past the FP16 range. K % 128 == 0, M <= 32;
// d_workspace: gemm_nvfp4_smallm_multi_workspace_bytes(N_out), or null: one K split straight into y (an LM
// head has enough row tiles to fill the card).
[[nodiscard]] bool gemm_nvfp4_smallm_f32(const NvFP4QuantResult& W, const half* x, float* y, int M, int N_out,
                                         int K, void* d_workspace, cudaStream_t stream);
[[nodiscard]] bool gemm_nvfp4_smallm_v2_multi_a4(const SmallMV2Sibling* t, int count, const NvFP4QuantResult& Xq, int M,
                                   int K, cudaStream_t stream);
[[nodiscard]] bool gemm_nvfp4_smallm_v2_pair_a4(const NvFP4QuantResult& W1, const NvFP4QuantResult& W2,
                                  const NvFP4QuantResult& Xq, half* y1, half* y2, int M, int N1, int N2,
                                  int K, cudaStream_t stream);

// Weight-streaming small-M GEMM (nvfp4_gemm_smallm_ws.cu, kSmallMImpl 3): plain NVFP4 W and
// Xq, y = ts * Xq W^T + beta * y, one launch, no workspace. M 1..32, K % 64 == 0, N % 16 == 0; false
// (y untouched) otherwise. A row's bits depend on K only, never on M, N or its neighbours.
inline constexpr int kNvfp4SmallMWsMaxM = 32;
[[nodiscard]] bool gemm_nvfp4_smallm_ws_supports(int N, int K);
[[nodiscard]] bool gemm_nvfp4_smallm_ws(const NvFP4QuantResult& W, const NvFP4QuantResult& Xq, half* y, int M,
                                        int N, int K, float beta, cudaStream_t stream);
// 2-3 siblings on one Xq (q|k|v, gate|up), beta 0, one launch; per tensor bit-equal to the single call.
[[nodiscard]] bool gemm_nvfp4_smallm_ws_multi(const SmallMV2Sibling* t, int count, const NvFP4QuantResult& Xq,
                                              int M, int K, cudaStream_t stream);
// Bench/test hooks: (rows per CTA, k-steps per warp per load round) in {16, 32} x {1, 2}; rows must divide
// every N. The default picks by M and the combined N (n_gcd: a common divisor).
struct WsCfg {
    int rows, unroll;
};
WsCfg gemm_nvfp4_smallm_ws_cfg(int M, int N_total, int n_gcd);
[[nodiscard]] bool gemm_nvfp4_smallm_ws_tuned(const NvFP4QuantResult& W, const NvFP4QuantResult& Xq, half* y,
                                              int M, int N, int K, float beta, cudaStream_t stream, int rows,
                                              int unroll);
[[nodiscard]] bool gemm_nvfp4_smallm_ws_multi_tuned(const SmallMV2Sibling* t, int count,
                                                    const NvFP4QuantResult& Xq, int M, int K,
                                                    cudaStream_t stream, int rows, int unroll);

void gemm_nvfp4_batched(const NvFP4QuantResult& A, const half* x, half* y, int N_out, int K,
                        int n_act, cudaStream_t stream);
// beta=1 twin: y += A @ x (o/down residual-add verify GEMMs, #1055).
void gemm_nvfp4_batched_acc(const NvFP4QuantResult& A, const half* x, half* y, int N_out, int K,
                            int n_act, cudaStream_t stream);

// Fused QKV: 3 weight matrices, shared input, separate outputs
void gemv_nvfp4_qkv_fused(const NvFP4QuantResult& wq, const NvFP4QuantResult& wk, const NvFP4QuantResult& wv,
                          const half* x, half* yq, half* yk, half* yv, int q_rows, int k_rows, int v_rows,
                          int K, cudaStream_t stream, const NvFP4NormFoldIn& fold = {});

// Fused Gate+Up: 2 weight matrices, shared input, separate outputs
void gemv_nvfp4_gate_up_fused(const NvFP4QuantResult& wg, const NvFP4QuantResult& wu, const half* x, half* yg,
                              half* yu, int rows, int K, cudaStream_t stream, const NvFP4NormFoldIn& fold = {});

// M=1 GDN input projections in one launch: in_proj+gate (NVFP4) and alpha+beta (FP16
// [ab_rows,K]) on one x. Returns false when K%16!=0, K>8192, or a weight's K differs; the
// caller keeps its four-call path. Registered for PDL by nvfp4_gemv_pdl_register().
[[nodiscard]] bool gemv_nvfp4_gdn_input_fused(const NvFP4QuantResult& w_in, const NvFP4QuantResult& w_gate, const half* w_alpha,
                                const half* w_beta, int ab_rows, const half* x, half* y_in, half* y_gate,
                                half* y_alpha, half* y_beta, int K, cudaStream_t stream,
                                const NvFP4NormFoldIn& fold = {});
void nvfp4_gdn_input_pdl_register();

// GEMV with residual add: y[M] = A_nvfp4[M,K] @ x[K] + residual[M]
void gemv_nvfp4_residual(const NvFP4QuantResult& A, const half* x, half* y, const half* residual, int M,
                         int K, cudaStream_t stream, const NvFP4NormFoldOut& fold = {});

// Fused SwiGLU + GEMV + residual: y[M] = A_nvfp4[M,K] @ swiglu(gate,up) + residual[M]
// Eliminates separate SwiGLU kernel launch. gate, up: [K] FP16 on device.
void gemv_nvfp4_swiglu_residual(const NvFP4QuantResult& A, const half* gate, const half* up, half* y,
                                const half* residual, int M, int K, cudaStream_t stream);

// Fused GeGLU + GEMV + residual: y[M] = A_nvfp4[M,K] @ geglu(gate,up) + residual[M]
// For Gemma-3 and similar models using GELU-tanh activation.
void gemv_nvfp4_geglu_residual(const NvFP4QuantResult& A, const half* gate, const half* up, half* y,
                               const half* residual, int M, int K, cudaStream_t stream);

// MoE NVFP4 GEMV: per-expert decode projections. FP16 input (no Q8_1 pre-quantization
// needed).

// MoE decode GEMV: y[expert_slot, rows] = W[expert_id, :, :] @ x[expert_slot, :]
// Slot j reads input row j / x_group at x + row * x_stride: x_stride 0 = shared input, K with x_group 1
// = per-expert input, K with x_group = top_k = one input row per token (batch decode).
// entry_flags (optional): slot j runs only when entry_flags[j] == want (hits beside the miss gather).
void gemv_nvfp4_moe_decode(const NvFP4MoEQuantResult& w, const int32_t* expert_indices, const half* x,
                           half* y, int rows, int K, int x_stride, int top_k, cudaStream_t stream,
                           int x_group = 1, const int32_t* entry_flags = nullptr, int want = 0);

// Two gemv_nvfp4_moe_decode calls of one shape (equal strides), each with its own slot indices, in one
// launch; every output equals the single call's bits. False (nothing launched) when K takes the KPAR
// path, the strides differ or one matrix needs more than 1024 blocks (a wave each already): run the
// two single decodes.
[[nodiscard]] bool gemv_nvfp4_moe_decode_pair(const NvFP4MoEQuantResult& w0, const int32_t* idx0, half* y0,
                                              const NvFP4MoEQuantResult& w1, const int32_t* idx1, half* y1,
                                              const half* x, int rows, int K, int x_stride, int top_k,
                                              cudaStream_t stream, int x_group = 1,
                                              const int32_t* entry_flags = nullptr, int want = 0);

// Fused gate+up MoE GEMV: two weight matrices, shared input, separate outputs.
void gemv_nvfp4_moe_gate_up_fused(const NvFP4MoEQuantResult& gate, const NvFP4MoEQuantResult& up,
                                  const int32_t* expert_indices, const half* x, half* y_gate, half* y_up,
                                  int rows, int K, int top_k, cudaStream_t stream);

// PDL registration for all NVFP4 GEMV kernels (called at init when PDL enabled).
void nvfp4_gemv_pdl_register();
// The batched LM-head GEMV instantiations (nvfp4_gemv_batched.cu); called by
// nvfp4_gemv_pdl_register().
void nvfp4_gemv_batched_pdl_register();

// Test probe: current size of the lazy cudaMalloc'd dequant buffer (the legacy
// non-graph-safe path). A gemm_nvfp4 call whose workspace covers the weight does not grow
// this. Exposed for tests to assert workspace-vs-lazy choice.
size_t nvfp4_lazy_dequant_buf_size_for_testing();

}  // namespace imp
