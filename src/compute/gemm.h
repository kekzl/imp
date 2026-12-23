#pragma once

#include "core/tensor.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <source_location>

namespace imp {

// cuBLASLt workspace + algo-selection bench scratch, taken from the engine-persistent
// (T2) arena by gemm_init() (A7 step 8), charged in exec_t2_demand as `cublas_workspace`
// so Engine::init reserves them before anything else spends the free VRAM they need.
inline constexpr size_t kGemmCublasWorkspaceBytes = 64ull << 20;  // 64 MiB
inline constexpr size_t kGemmBenchScratchBytes = 32ull << 20;     // 32 MiB

// Pre-initialize the cuBLASLt handle and workspace. Call early (before weight upload)
// to ensure workspace is allocated while GPU memory is available.
void gemm_init();

// Graph-captured verify (#847): allows cuBLASLt calls to record into an active stream
// capture. Default off: cold-shape Lt calls fail with status 14 under capture on
// sm_120; the verify capturer warms every shape eagerly first and toggles this around
// its capture.
void gemm_set_lt_capture_allowed(bool allowed);
[[nodiscard]] bool gemm_lt_capture_allowed();

// While alive, this thread's cuBLASLt picks live in the MTP draft head's own cache entries. One entry serves
// a bucket of row counts at the algo of its first M: a head feed of 256 rows picked for the model's 193.
class GemmDraftPins {
public:
    GemmDraftPins();
    ~GemmDraftPins();
    GemmDraftPins(const GemmDraftPins&) = delete;
    GemmDraftPins& operator=(const GemmDraftPins&) = delete;

private:
    bool prev_;
};

// Destroy cached cuBLASLt descriptors. Call at shutdown (e.g. Engine destructor).
void gemm_cleanup();

// Generic GEMM (M=1 GEMV, FP32 TF32, else gemm_cublaslt_generic): C = alpha * A @ B^T + beta * C
// A [M, K]  B [N, K]  C [M, N]   -- all row-major. loc: caller site for lt_route_note (lt_route_trace.h).
void gemm(const Tensor& A, const Tensor& B, Tensor& C, float alpha = 1.0f, float beta = 0.0f,
          cudaStream_t stream = nullptr, const std::source_location& loc = std::source_location::current());

// cuBLASLt GEMM with explicit algorithm selection and FP8 scale support.
// aScale/bScale are optional per-tensor FP32 scales for FP8 operands.
void gemm_cublaslt(const Tensor& A, const Tensor& B, Tensor& C, float alpha = 1.0f, float beta = 0.0f,
                   const float* aScale = nullptr, const float* bScale = nullptr,
                   cudaStream_t stream = nullptr,
                   const std::source_location& loc = std::source_location::current());

// Block-scaled NVFP4 GEMM via cuBLASLt (kNvfp4CublasltMinM): D[M,N] fp16 = alpha * A W^T, A/W packed
// E2M1 row-major with SfAtom UE4M3 scales (same bytes as gemm_nvfp4_tile). False = not run.
[[nodiscard]] bool gemm_nvfp4_cublaslt(const void* a_data, const void* a_sf, const void* w_data,
                                       const void* w_sf, float alpha, void* d_fp16, int M, int N, int K,
                                       cudaStream_t stream);

// Probe whether cuBLASLt supports FP8 E4M3 GEMM on this GPU/driver.
// Runs a tiny 8×64×8 FP8 matmul and returns true if cublasLtMatmul succeeds.
[[nodiscard]] bool gemm_cublaslt_fp8_probe();

// Small batch GEMV for batch_size 1-4
void gemv(const Tensor& A, const Tensor& x, Tensor& y, cudaStream_t stream = nullptr);

// FP8 E4M3 GEMV: y = A_fp8 @ x_fp16 (with per-tensor scale)
// A: [M, K] FP8_E4M3, x: [K] FP16, y: [M] FP16
void gemv_fp8(const Tensor& A, const Tensor& x, Tensor& y, float scale, cudaStream_t stream = nullptr);
// Per-row-scale variant (scale[row] = row_absmax/448, e.g. the fp8_ssm_proj sidecar).
void gemv_fp8_rowscale(const Tensor& A, const Tensor& x, Tensor& y, const float* d_row_scales,
                       cudaStream_t stream = nullptr);
// rows in [2, 4] of x [rows,K] -> y [rows,M], one weight pass, each row's bits = gemv_fp8_rowscale's.
// false: rows outside [2, 4], nothing launched.
[[nodiscard]] bool gemv_fp8_rowscale_rows(const void* A, const float* d_row_scales, const half* x, half* y,
                                          int M, int K, int rows, cudaStream_t stream = nullptr);
// The same launch on a packed weight: its slice s (width[s] weight rows, in order) writes [rows, width[s]] at
// y[s].
inline constexpr int kGemvRowSlices = 4;
[[nodiscard]] bool gemv_fp8_rowscale_rows_sliced(const void* A, const float* d_row_scales, const half* x,
                                                 half* const (&y)[kGemvRowSlices],
                                                 const int (&width)[kGemvRowSlices], int K, int rows,
                                                 cudaStream_t stream = nullptr);
// F16 weight, rows in [2, 4]: one weight pass, each row's bits = its gemv_fp16_kernel (M = 1 gemm) launch.
[[nodiscard]] bool gemv_fp16_rows(const half* A, const half* x, half* y, int M, int K, int rows,
                                  cudaStream_t stream = nullptr);
// Two F16 weights [M, K] on one input in one launch, rows in [1, 4]: y0 / y1 bits = two gemv_fp16_kernel
// calls.
[[nodiscard]] bool gemv_fp16_pair_rows(const half* A0, const half* A1, const half* x, half* y0, half* y1,
                                       int M, int K, int rows, cudaStream_t stream = nullptr);
// FP32-output variant for the FP8 LM head: W [M,K] E4M3, x [n_rows,K] FP16, y [n_rows,M] FP32.
// Tensor-core (mma m16n8k16), one weight pass per 32 rows; row bits independent of n_rows. K % 256 == 0.
[[nodiscard]] bool gemv_fp8_rowscale_fp32(const void* W_fp8, const float* d_row_scales, const half* x, float* y, int M, int K,
                            int n_rows, cudaStream_t stream = nullptr);
// FP16-output twin, same row bits independent of n_rows: GDN projections at 2 <= M <= 32 read the
// FP8 sidecar once instead of rebuilding the F16 weight per call. K % 512 == 0 streams full 128 B lines
// (gemv_fp8_rowscale_f16.cu), else split-K; same bits either way.
[[nodiscard]] bool gemv_fp8_rowscale_f16(const void* W_fp8, const float* d_row_scales, const half* x, half* y,
                                         int M, int K, int n_rows, cudaStream_t stream = nullptr);
// Tests only: 0 = default dispatch, 1 = split-K kernels, 2 = streamed kernel (false unless K % 512 == 0);
// bit-identical.
[[nodiscard]] bool gemv_fp8_rowscale_f16_tuned(const void* W_fp8, const float* d_row_scales, const half* x,
                                               half* y, int M, int K, int n_rows, int variant,
                                               cudaStream_t stream = nullptr);
// Tests only: nt 4 / 8 = split-K kernel with nt * 8 vocab rows per block, 0 = default dispatch;
// bit-identical.
[[nodiscard]] bool gemv_fp8_rowscale_fp32_tuned(const void* W_fp8, const float* d_row_scales, const half* x,
                                                float* y, int M, int K, int n_rows, int nt,
                                                cudaStream_t stream = nullptr);

// Fused quantized GEMV: dequant + dot product in one pass (no intermediate FP16 buffer).
// W: raw quantized bytes [M rows, K cols], x: [K] FP16, y: [M] FP16.
void gemv_q6k(const void* W, const half* x, half* y, int M, int K, cudaStream_t stream = nullptr);
void gemv_q8_0(const void* W, const half* x, half* y, int M, int K, cudaStream_t stream = nullptr);

// FP16 GEMV with FP32 output: y = W @ x. W: [M, K] FP16, x: [K] FP16, y: [M] FP32.
// Designed for MoE gate logits (small M, large K). Replaces cuBLAS + FP16→FP32 cast.
void gemv_gate_fp32(const half* W, const half* x, float* y, int M, int K, cudaStream_t stream = nullptr,
                    bool reference = false);
// Most rows of one gemv_gate_fp32_rows launch.
inline constexpr int kGateRowsMax = 4;
// True when gemv_gate_fp32_rows serves (n, K) with one weight read; else it launches once per row.
[[nodiscard]] constexpr bool gemv_gate_rows_one_read(int n, int K) {
    return n >= 2 && n <= kGateRowsMax && (K == 2048 || K == 2304 || K == 2688);
}
// n rows: each row bit-identical to gemv_gate_fp32 on that row (spec verify vs the decode step).
void gemv_gate_fp32_rows(const half* W, const half* X, float* Y, int n, int M, int K,
                         cudaStream_t stream = nullptr);

// Router logits for n rows, FP32 out: Y[n,M] = X[n,K] @ W[M,K]^T. A row's bits do not depend on
// n or on the other rows (fixed per-row reduction order, #2167). K must be even.
void gemm_gate_fp32_rows(const half* W, const half* X, float* Y, int n, int M, int K,
                         cudaStream_t stream = nullptr);

// FP32-input variant: avoids FP16 truncation of router input (Gemma-4 MoE precision).
void gemv_gate_fp32_fp32input(const half* W, const float* x, float* y, int M, int K,
                              cudaStream_t stream = nullptr,
                              bool reference = false);  // tests: unpipelined kernel

// MMVQ (Mixed-precision Matrix-Vector Quantized) GEMV: quantizes the FP16 input to
// Q8_1, then uses dp4a (INT8x4 dot product) for the accumulation.

// Q8_1 block: 32 int8 quantized values + FP16 scale (d) + FP16 sum (s) (dp4a
// bias-subtraction trick). Layout: qs first + alignas(16) + 48-B stride (#598) so the
// 32-B activation reads compile to 2x LDG.128 instead of 8x LDG.32 (ggml's offset-4 qs
// was never 16-B aligned). mmvq keeps its own ggml_block_q8_1 (imported ggml vec_dot
// kernels expect that layout).
struct alignas(16) block_q8_1 {
    int8_t qs[32];  // quantized values (16-B aligned: offset 0, stride 48)
    half d;         // delta (scale): val = d * qs[i]
    half s;         // sum of qs[0..31] (unused for Q6_K path, used for Q4 variants)
    int8_t pad[12];
};
static_assert(sizeof(block_q8_1) == 48, "block_q8_1: 48-B stride (16-B-aligned qs plane)");

// Quantize FP16 input vector to Q8_1 blocks.
// x: [K] FP16, q8_1_out: [K/32] block_q8_1, d8_out: [K/32] float (block scales for fast access).
void quantize_fp16_to_q8_1(const half* x, block_q8_1* q8_1_out, float* d8_out, int K,
                           cudaStream_t stream = nullptr);

// Fused SwiGLU + Q8_1 quantization: computes silu(gate) * up and quantizes
// the result directly to Q8_1 format, eliminating the intermediate FP16 buffer.
// gate/up: [total_elements] FP16, q8_out: [total_elements/32] Q8_1 blocks.
void swiglu_quantize_q8_1(const half* gate, const half* up, block_q8_1* q8_out, float* d8_out,
                          int total_elements, cudaStream_t stream = nullptr);

// Fused GEGLU + Q8_1 quantization: computes gelu_tanh(gate) * up and quantizes
// directly to Q8_1 format, eliminating the intermediate FP16 buffer for Gemma-3.
void geglu_quantize_q8_1(const half* gate, const half* up, block_q8_1* q8_out, float* d8_out,
                         int total_elements, cudaStream_t stream = nullptr);

// Fused relu² + Q8_1 quantization: applies relu²(x) = max(0,x)² and quantizes
// directly to Q8_1 format. Used by non-gated MoE experts (Nemotron).
// input: [total_elements] FP16, q8_out: [total_elements/32] Q8_1 blocks.
void relu_sqr_quantize_q8_1(const half* input, block_q8_1* q8_out, float* d8_out, int total_elements,
                            cudaStream_t stream = nullptr);

// Fused RMSNorm + Q8_1 quantization: normalises input then quantizes directly to Q8_1,
// eliminating the intermediate FP16 norm_out write+read. Single-row only (n=1 decode).
// If norm_out is non-null, also writes the FP16 normalized output.
void rmsnorm_quantize_q8_1(const half* x, const half* weight, block_q8_1* q8_out, float* d8_out,
                           half* norm_out, int d_model, float eps, cudaStream_t stream = nullptr,
                           float weight_offset = 0.0f);

// dp4a-accelerated GEMV: W_quant @ x_q8_1 using native INT8 SIMD.
// W: raw quantized bytes, q8_1: pre-quantized input, d8: pre-extracted scales, y: [M] FP16.
void gemv_q6k_q8_1(const void* W, const block_q8_1* q8_1, const float* d8, half* y, int M, int K,
                   cudaStream_t stream = nullptr);
void gemv_q8_0_q8_1(const void* W, const block_q8_1* q8_1, const float* d8, half* y, int M, int K,
                    cudaStream_t stream = nullptr);
void gemv_q4_0_q8_1(const void* W, const block_q8_1* q8_1, const float* d8, half* y, int M, int K,
                    cudaStream_t stream = nullptr);
void gemv_q4_k_q8_1(const void* W, const block_q8_1* q8_1, const float* d8, half* y, int M, int K,
                    cudaStream_t stream = nullptr);
void gemv_q5_k_q8_1(const void* W, const block_q8_1* q8_1, const float* d8, half* y, int M, int K,
                    cudaStream_t stream = nullptr);
void gemv_q2_k_q8_1(const void* W, const block_q8_1* q8_1, const float* d8, half* y, int M, int K,
                    cudaStream_t stream = nullptr);
void gemv_q3_k_q8_1(const void* W, const block_q8_1* q8_1, const float* d8, half* y, int M, int K,
                    cudaStream_t stream = nullptr);
void gemv_iq4_nl_q8_1(const void* W, const block_q8_1* q8_1, const float* d8, half* y, int M, int K,
                      cudaStream_t stream = nullptr);
void gemv_iq4_xs_q8_1(const void* W, const block_q8_1* q8_1, const float* d8, half* y, int M, int K,
                      cudaStream_t stream = nullptr);
void gemv_iq3_s_q8_1(const void* W, const block_q8_1* q8_1, const float* d8, half* y, int M, int K,
                     cudaStream_t stream = nullptr);

// Residual-fused variants: y[i] = dot(W[i], x) + residual[i]
void gemv_q6k_q8_1_residual(const void* W, const block_q8_1* q8_1, const float* d8, half* y,
                            const half* residual, int M, int K, cudaStream_t stream = nullptr);
void gemv_q8_0_q8_1_residual(const void* W, const block_q8_1* q8_1, const float* d8, half* y,
                             const half* residual, int M, int K, cudaStream_t stream = nullptr);
void gemv_q4_0_q8_1_residual(const void* W, const block_q8_1* q8_1, const float* d8, half* y,
                             const half* residual, int M, int K, cudaStream_t stream = nullptr);
void gemv_q4_k_q8_1_residual(const void* W, const block_q8_1* q8_1, const float* d8, half* y,
                             const half* residual, int M, int K, cudaStream_t stream = nullptr);
void gemv_q5_k_q8_1_residual(const void* W, const block_q8_1* q8_1, const float* d8, half* y,
                             const half* residual, int M, int K, cudaStream_t stream = nullptr);
void gemv_q2_k_q8_1_residual(const void* W, const block_q8_1* q8_1, const float* d8, half* y,
                             const half* residual, int M, int K, cudaStream_t stream = nullptr);
void gemv_q3_k_q8_1_residual(const void* W, const block_q8_1* q8_1, const float* d8, half* y,
                             const half* residual, int M, int K, cudaStream_t stream = nullptr);
void gemv_iq4_nl_q8_1_residual(const void* W, const block_q8_1* q8_1, const float* d8, half* y,
                               const half* residual, int M, int K, cudaStream_t stream = nullptr);
void gemv_iq4_xs_q8_1_residual(const void* W, const block_q8_1* q8_1, const float* d8, half* y,
                               const half* residual, int M, int K, cudaStream_t stream = nullptr);
void gemv_iq3_s_q8_1_residual(const void* W, const block_q8_1* q8_1, const float* d8, half* y,
                              const half* residual, int M, int K, cudaStream_t stream = nullptr);

// Fused gate+up dense GEMV: both projections in one kernel launch, dispatched
// internally by quant type. M = output rows, K = inner dim.
void gemv_gate_up_fused(const void* gate_weights, const void* up_weights, const block_q8_1* q8_1,
                        const float* d8, half* y_gate, half* y_up, int M, int K, QType qtype,
                        cudaStream_t stream = nullptr);

// Fused QKV GEMV: reads input once, computes Q/K/V projections in one kernel. All
// three weight matrices must share quant type and inner dim K. q_rows/k_rows/v_rows
// are each projection's output dim.
void gemv_qkv_fused_q6k_q8_1(const void* W_q, const void* W_k, const void* W_v, const block_q8_1* q8_1,
                             const float* d8, half* y_q, half* y_k, half* y_v, int q_rows, int k_rows,
                             int v_rows, int K, cudaStream_t stream = nullptr);
void gemv_qkv_fused_q8_0_q8_1(const void* W_q, const void* W_k, const void* W_v, const block_q8_1* q8_1,
                              const float* d8, half* y_q, half* y_k, half* y_v, int q_rows, int k_rows,
                              int v_rows, int K, cudaStream_t stream = nullptr);
void gemv_qkv_fused_q4_0_q8_1(const void* W_q, const void* W_k, const void* W_v, const block_q8_1* q8_1,
                              const float* d8, half* y_q, half* y_k, half* y_v, int q_rows, int k_rows,
                              int v_rows, int K, cudaStream_t stream = nullptr);
void gemv_qkv_fused_q4_k_q8_1(const void* W_q, const void* W_k, const void* W_v, const block_q8_1* q8_1,
                              const float* d8, half* y_q, half* y_k, half* y_v, int q_rows, int k_rows,
                              int v_rows, int K, cudaStream_t stream = nullptr);
void gemv_qkv_fused_q5_k_q8_1(const void* W_q, const void* W_k, const void* W_v, const block_q8_1* q8_1,
                              const float* d8, half* y_q, half* y_k, half* y_v, int q_rows, int k_rows,
                              int v_rows, int K, cudaStream_t stream = nullptr);
void gemv_qkv_fused_q2_k_q8_1(const void* W_q, const void* W_k, const void* W_v, const block_q8_1* q8_1,
                              const float* d8, half* y_q, half* y_k, half* y_v, int q_rows, int k_rows,
                              int v_rows, int K, cudaStream_t stream = nullptr);
void gemv_qkv_fused_q3_k_q8_1(const void* W_q, const void* W_k, const void* W_v, const block_q8_1* q8_1,
                              const float* d8, half* y_q, half* y_k, half* y_v, int q_rows, int k_rows,
                              int v_rows, int K, cudaStream_t stream = nullptr);
void gemv_qkv_fused_iq4_nl_q8_1(const void* W_q, const void* W_k, const void* W_v, const block_q8_1* q8_1,
                                const float* d8, half* y_q, half* y_k, half* y_v, int q_rows, int k_rows,
                                int v_rows, int K, cudaStream_t stream = nullptr);
void gemv_qkv_fused_iq4_xs_q8_1(const void* W_q, const void* W_k, const void* W_v, const block_q8_1* q8_1,
                                const float* d8, half* y_q, half* y_k, half* y_v, int q_rows, int k_rows,
                                int v_rows, int K, cudaStream_t stream = nullptr);
void gemv_qkv_fused_iq3_s_q8_1(const void* W_q, const void* W_k, const void* W_v, const block_q8_1* q8_1,
                               const float* d8, half* y_q, half* y_k, half* y_v, int q_rows, int k_rows,
                               int v_rows, int K, cudaStream_t stream = nullptr);

// Batched K/V projection: input @ [wk; wv]^T → k_out, v_out in a single cuBLASLt batch.
// weight_kv: [2 * nkv_hd, d_model] — wk at rows [0..nkv_hd), wv at [nkv_hd..2*nkv_hd)
// k_out, v_out: [n_tokens, nkv_hd] — must be contiguous (v_out = k_out + stride)
void gemm_kv_batched(const Tensor& input, const Tensor& weight_kv, Tensor& k_out, Tensor& v_out,
                     cudaStream_t stream = nullptr);

// Batched two-way GEMM: input @ [w1; w2]^T → out1, out2 in a single cuBLASLt batch.
// weight_fused: [2 * N, K] — w1 at rows [0..N), w2 at [N..2*N)
// out1, out2: [M, N] — may have arbitrary memory stride between them.
void gemm_pair_batched(const Tensor& input, const Tensor& weight_fused, Tensor& out1, Tensor& out2,
                       cudaStream_t stream = nullptr);

// MoE decode GEMV: processes all top_k experts in one kernel launch. packed_weights:
// base pointer to contiguous packed expert tensors. expert_indices: [top_k] int32 on
// device. x_stride: 0 = shared input (gate/up), K = per-expert input (down). y:
// [top_k,rows] FP16.
void gemv_q6k_moe_decode(const void* packed_weights, const int32_t* expert_indices, const half* x, half* y,
                         int rows, int K, size_t expert_stride_bytes, int x_stride, int top_k,
                         cudaStream_t stream = nullptr);
void gemv_q8_0_moe_decode(const void* packed_weights, const int32_t* expert_indices, const half* x, half* y,
                          int rows, int K, size_t expert_stride_bytes, int x_stride, int top_k,
                          cudaStream_t stream = nullptr);
// FP16 experts (MTP draft head, BF16 main-model experts packed at load). Stride is in
// ELEMENTS not bytes, unlike the quantized variants; the moe_fp16_decode_kernel(F16) table
// entry converts the byte stride.
void gemv_f16_moe_decode(const void* packed_weights, const int32_t* expert_indices, const half* x, half* y,
                         int rows, int K, size_t expert_stride_elems, int x_stride, int top_k,
                         cudaStream_t stream = nullptr);
void gemv_f16_moe_gate_up_fused(const void* gate_weights, const void* up_weights,
                                const int32_t* expert_indices, const half* x, half* y_gate, half* y_up,
                                int rows, int K, size_t gate_stride_elems, size_t up_stride_elems,
                                int x_stride, int top_k, cudaStream_t stream = nullptr);

// dp4a-accelerated MoE decode GEMV: same interface as above but with pre-quantized Q8_1
// input. q8_1_stride: 0 = shared input for all experts (gate/up), K/32 = per-expert
// (down). d8_stride matches (0 shared, K/32 per-expert).
void gemv_q6k_q8_1_moe_decode(const void* packed_weights, const int32_t* expert_indices,
                              const block_q8_1* q8_1, const float* d8, half* y, int rows, int K,
                              size_t expert_stride_bytes, int q8_1_stride, int d8_stride, int top_k,
                              cudaStream_t stream = nullptr);
void gemv_q8_0_q8_1_moe_decode(const void* packed_weights, const int32_t* expert_indices,
                               const block_q8_1* q8_1, const float* d8, half* y, int rows, int K,
                               size_t expert_stride_bytes, int q8_1_stride, int d8_stride, int top_k,
                               cudaStream_t stream = nullptr);
void gemv_q4_k_q8_1_moe_decode(const void* packed_weights, const int32_t* expert_indices,
                               const block_q8_1* q8_1, const float* d8, half* y, int rows, int K,
                               size_t expert_stride_bytes, int q8_1_stride, int d8_stride, int top_k,
                               cudaStream_t stream = nullptr);
void gemv_q5_k_q8_1_moe_decode(const void* packed_weights, const int32_t* expert_indices,
                               const block_q8_1* q8_1, const float* d8, half* y, int rows, int K,
                               size_t expert_stride_bytes, int q8_1_stride, int d8_stride, int top_k,
                               cudaStream_t stream = nullptr);
void gemv_q4_0_q8_1_moe_decode(const void* packed_weights, const int32_t* expert_indices,
                               const block_q8_1* q8_1, const float* d8, half* y, int rows, int K,
                               size_t expert_stride_bytes, int q8_1_stride, int d8_stride, int top_k,
                               cudaStream_t stream = nullptr);
void gemv_q2_k_q8_1_moe_decode(const void* packed_weights, const int32_t* expert_indices,
                               const block_q8_1* q8_1, const float* d8, half* y, int rows, int K,
                               size_t expert_stride_bytes, int q8_1_stride, int d8_stride, int top_k,
                               cudaStream_t stream = nullptr);
void gemv_q3_k_q8_1_moe_decode(const void* packed_weights, const int32_t* expert_indices,
                               const block_q8_1* q8_1, const float* d8, half* y, int rows, int K,
                               size_t expert_stride_bytes, int q8_1_stride, int d8_stride, int top_k,
                               cudaStream_t stream = nullptr);

void gemv_q5_1_q8_1_moe_decode(const void* packed_weights, const int32_t* expert_indices,
                               const block_q8_1* q8_1, const float* d8, half* y, int rows, int K,
                               size_t expert_stride_bytes, int q8_1_stride, int d8_stride, int top_k,
                               cudaStream_t stream = nullptr);

// Fused gate+up MoE GEMV: both projections in a single kernel launch.
// Uses blockIdx.y to select gate(0) or up(1). Saves one launch per MoE layer.
void gemv_q6k_moe_gate_up_fused(const void* gate_weights, const void* up_weights,
                                const int32_t* expert_indices, const half* x, half* y_gate, half* y_up,
                                int rows, int K, size_t gate_stride_bytes, size_t up_stride_bytes,
                                int x_stride, int top_k, cudaStream_t stream = nullptr);
void gemv_q8_0_moe_gate_up_fused(const void* gate_weights, const void* up_weights,
                                 const int32_t* expert_indices, const half* x, half* y_gate, half* y_up,
                                 int rows, int K, size_t gate_stride_bytes, size_t up_stride_bytes,
                                 int x_stride, int top_k, cudaStream_t stream = nullptr);

// dp4a-accelerated fused gate+up MoE GEMV variants: one args struct, fields = the old parameter list
// in order (B-133).
struct MoeDp4aGateUpArgs {
    const void* gate_weights = nullptr;
    const void* up_weights = nullptr;
    const int32_t* expert_indices = nullptr;
    const block_q8_1* q8_1 = nullptr;
    const float* d8 = nullptr;
    half* y_gate = nullptr;
    half* y_up = nullptr;
    int rows = 0;
    int K = 0;
    size_t gate_stride_bytes = 0;
    size_t up_stride_bytes = 0;
    int q8_1_stride = 0;
    int d8_stride = 0;
    int top_k = 0;
    cudaStream_t stream = nullptr;
};
void gemv_q6k_q8_1_moe_gate_up_fused(const MoeDp4aGateUpArgs& a);
void gemv_q8_0_q8_1_moe_gate_up_fused(const MoeDp4aGateUpArgs& a);
void gemv_q4_k_q8_1_moe_gate_up_fused(const MoeDp4aGateUpArgs& a);
void gemv_q5_k_q8_1_moe_gate_up_fused(const MoeDp4aGateUpArgs& a);
void gemv_q4_0_q8_1_moe_gate_up_fused(const MoeDp4aGateUpArgs& a);
void gemv_q2_k_q8_1_moe_gate_up_fused(const MoeDp4aGateUpArgs& a);
void gemv_q3_k_q8_1_moe_gate_up_fused(const MoeDp4aGateUpArgs& a);
void gemv_q5_1_q8_1_moe_gate_up_fused(const MoeDp4aGateUpArgs& a);

// MoE decode kernel selectors (#2444). supported() lists exactly the formats with an arm;
// the kernel getters throw std::invalid_argument for any other qtype (no default arm).
using MoeDp4aDecodeFn = void (*)(const void*, const int32_t*, const block_q8_1*, const float*, half*, int,
                                 int, size_t, int, int, int, cudaStream_t);
using MoeDp4aGateUpFn = void (*)(const MoeDp4aGateUpArgs&);
using MoeFp16DecodeFn = void (*)(const void*, const int32_t*, const half*, half*, int, int, size_t, int, int,
                                 cudaStream_t);
using MoeFp16GateUpFn = void (*)(const void*, const void*, const int32_t*, const half*, half*, half*, int,
                                 int, size_t, size_t, int, int, cudaStream_t);
[[nodiscard]] bool moe_dp4a_decode_supported(QType qt);
MoeDp4aDecodeFn moe_dp4a_decode_kernel(QType qt);
MoeDp4aGateUpFn moe_dp4a_gate_up_kernel(QType qt);
[[nodiscard]] bool moe_fp16_decode_supported(QType qt);
MoeFp16DecodeFn moe_fp16_decode_kernel(QType qt);
MoeFp16GateUpFn moe_fp16_gate_up_kernel(QType qt);

// MoE prefill selectors (#2459), same contract: supported() = has an arm, getters throw otherwise.
using MoeFusedDp4aPrefillFn = void (*)(const void*, const block_q8_1*, const float*, void*, const int32_t*,
                                       int, int, int, size_t, cudaStream_t);
[[nodiscard]] bool moe_fused_dp4a_prefill_supported(QType qt);
MoeFusedDp4aPrefillFn moe_fused_dp4a_prefill_kernel(QType qt);
// qkind argument of mmq_imma_moe_gemm.
[[nodiscard]] bool moe_imma_prefill_supported(QType qt);
[[nodiscard]] int moe_imma_prefill_qkind(QType qt);

// Max-L1 SMEM carveout on every dp4a GEMV kernel template instantiation.
// Called from GraphExecutor::init(), independent of PDL: the kernels carry no
// pdl_wait() and are not registered (AUDIT_ARCH_2026 A1-3 / A2-1).
void gemv_dp4a_set_l1_carveout();

// dp4a-accelerated GEMV with FP32 output: W_quant @ x_q8_1 → y[M] float.
// Designed for the LM head projection where FP32 logits are needed for sampling.
void gemv_q6k_q8_1_fp32(const void* W, const block_q8_1* q8_1, const float* d8, float* y, int M, int K,
                        cudaStream_t stream = nullptr);
void gemv_q8_0_q8_1_fp32(const void* W, const block_q8_1* q8_1, const float* d8, float* y, int M, int K,
                         cudaStream_t stream = nullptr);
void gemv_q4_0_q8_1_fp32(const void* W, const block_q8_1* q8_1, const float* d8, float* y, int M, int K,
                         cudaStream_t stream = nullptr);
void gemv_q4_k_q8_1_fp32(const void* W, const block_q8_1* q8_1, const float* d8, float* y, int M, int K,
                         cudaStream_t stream = nullptr);
void gemv_q5_k_q8_1_fp32(const void* W, const block_q8_1* q8_1, const float* d8, float* y, int M, int K,
                         cudaStream_t stream = nullptr);
void gemv_q2_k_q8_1_fp32(const void* W, const block_q8_1* q8_1, const float* d8, float* y, int M, int K,
                         cudaStream_t stream = nullptr);
void gemv_q3_k_q8_1_fp32(const void* W, const block_q8_1* q8_1, const float* d8, float* y, int M, int K,
                         cudaStream_t stream = nullptr);
void gemv_iq4_nl_q8_1_fp32(const void* W, const block_q8_1* q8_1, const float* d8, float* y, int M, int K,
                           cudaStream_t stream = nullptr);
void gemv_iq4_xs_q8_1_fp32(const void* W, const block_q8_1* q8_1, const float* d8, float* y, int M, int K,
                           cudaStream_t stream = nullptr);
void gemv_iq3_s_q8_1_fp32(const void* W, const block_q8_1* q8_1, const float* d8, float* y, int M, int K,
                          cudaStream_t stream = nullptr);

// Batched-activation LM head GEMV for spec-verify (#847 lever 2): n_act pre-quantized
// rows (row r at q8_1/d8 + r*act_stride_blocks) share one pass over W; logits land at
// y + r*M. Falls back to per-row GEMV when the quant type has no dp4a traits or rows
// don't fit smem.
void gemv_dp4a_fp32_batched(QType qtype, const void* W, const block_q8_1* q8_1, const float* d8,
                            float* y, int M, int K, int n_act, int act_stride_blocks,
                            cudaStream_t stream = nullptr);

}  // namespace imp
