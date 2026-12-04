#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace imp {

// Own NVFP4 x NVFP4 prefill GEMM on the SfAtom operand bytes: D[M,N] fp16 = alpha * A W^T.
// A [M,K/2] / W [N,K/2] packed E2M1 row-major, scales UE4M3 in SfAtom layout
// (nvfp4_sfatom_size, rows padded to 128). K % 64 == 0 (K % 128 = 64: partial last stage), N % 8 == 0;
// false = refused. variant -1 = auto; 0 128x128, 1 128x256, 2 sync, 3 stream-K 128x128, 4 hybrid stream-K
// (whole waves data-parallel, partial-wave tiles in 3 k-pieces; below a wave every tile in 2; else 3),
// 5 128x64, 6 128x64 split in 2 k-pieces (else 5). workspace: stream-K partials
// (SMs x 64 KiB); without it auto never picks stream-K.
[[nodiscard]] bool gemm_nvfp4_tile(const void* a_data, const void* a_sf, const void* w_data, const void* w_sf,
                                   float alpha, void* d_fp16, int M, int N, int K, cudaStream_t stream,
                                   int variant = -1, void* workspace = nullptr, size_t workspace_bytes = 0);
// Same GEMM as the up projection of a SwiGLU MLP: instead of D writes
// quantize(swiglu(gate, fp16(D))) as packed [M,N/2] + SfAtom scales (nvfp4_sfatom_size(M, N)) at
// q_act_scale, the bytes of gemm_nvfp4_tile + swiglu_quantize_fp16_to_nvfp4_sfatom with the same workspace.
// gate [M,N] fp16. N % 16 == 0; false = refused, nothing written. Auto variant.
// Arguments in the old parameter order (audit D-11); workspace nullptr = data-parallel only.
struct GemmNvfp4TileSwigluQuantArgs {
    const void* a_data = nullptr;
    const void* a_sf = nullptr;
    const void* w_data = nullptr;
    const void* w_sf = nullptr;
    float alpha = 0.0f;
    const void* gate_fp16 = nullptr;
    void* q_packed = nullptr;
    void* q_sf = nullptr;
    float q_act_scale = 0.0f;
    int M = 0;
    int N = 0;
    int K = 0;
    cudaStream_t stream = nullptr;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
};
[[nodiscard]] bool gemm_nvfp4_tile_swiglu_quant(const GemmNvfp4TileSwigluQuantArgs& a);
// The SwiGLU-quant epilogue clipped a block scale at 448 (#1544); read at shutdown (synchronises).
[[nodiscard]] bool gemm_nvfp4_tile_scale_clipped();
// Same, fp32 D [M,N] stored per fragment (LM head logits); auto variant.
[[nodiscard]] bool gemm_nvfp4_tile_f32(const void* a_data, const void* a_sf, const void* w_data,
                                       const void* w_sf, float alpha, float* d_fp32, int M, int N, int K,
                                       cudaStream_t stream, void* workspace = nullptr,
                                       size_t workspace_bytes = 0);

// Same kernel on MXFP8 operands (quant/mxfp8_sfatom.h bytes): A [M,K] / W [N,K] E4M3, UE8M0 per 32 K
// in SfAtom layout (mxfp8_sfatom_size). K % 64 == 0, N % 8 == 0. col_scale (may be null): D column n
// times col_scale[n], the FP8 row-scale view. Variants and workspace as above. beta != 0: D = A W^T + beta D
// in fp32 with one rounding (the o_proj residual).
[[nodiscard]] bool gemm_mxfp8_tile(const void* a_data, const void* a_sf, const void* w_data, const void* w_sf,
                                   const float* col_scale, void* d_fp16, int M, int N, int K,
                                   cudaStream_t stream, int variant = -1, void* workspace = nullptr,
                                   size_t workspace_bytes = 0, float beta = 0.0f);

// Same kernel on MXFP4 operands (mxfp4_sfatom_weight.h bytes): A [M,K/2] / W [N,K/2] packed E2M1,
// UE8M0 per 32 K in SfAtom layout (mxfp4_sfatom_size). K % 128 == 0, N % 8 == 0. Variants and workspace
// as above.
[[nodiscard]] bool gemm_mxfp4_tile(const void* a_data, const void* a_sf, const void* w_data, const void* w_sf,
                                   float alpha, void* d_fp16, int M, int N, int K, cudaStream_t stream,
                                   int variant = -1, void* workspace = nullptr, size_t workspace_bytes = 0);

// Same kernel on FP8 (kind::f8f6f4, no SF): D[M,N] fp16 = as(m) * *w_scale * A W^T + beta * D, as(m) =
// a_scale[m] when a_per_row (per-token activation scales), else *a_scale. A [M,K] / W [N,K] E4M3 row-major,
// scales in device memory (graph-capturable). K % 64 == 0, N % 8 == 0. Variants and workspace as above.
// Arguments in the old parameter order (audit D-11); variant -1 = auto.
struct GemmFp8TileArgs {
    const void* a_data = nullptr;
    const void* w_data = nullptr;
    const float* a_scale = nullptr;
    const float* w_scale = nullptr;
    float beta = 0.0f;
    void* d_fp16 = nullptr;
    int M = 0;
    int N = 0;
    int K = 0;
    cudaStream_t stream = nullptr;
    int variant = -1;
    void* workspace = nullptr;
    size_t workspace_bytes = 0;
    bool a_per_row = false;
};
[[nodiscard]] bool gemm_fp8_tile(const GemmFp8TileArgs& a);

// Workspace that lets auto pick stream-K: one fp32 128x128 partial tile per SM (170 x 64 KiB on the 5090).
size_t gemm_tile_streamk_workspace_bytes();

}  // namespace imp
