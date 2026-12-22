#pragma once

#include <cuda_fp16.h>

#include "core/tensor.h"
#include <cuda_runtime.h>

namespace imp {

// Conv1d decode: shift conv_state sliding window, insert new value, compute output.
// conv_state:[conv_channels,conv_kernel] float; x_in:[n_tokens,conv_channels]; weight:
// [conv_channels,conv_kernel]; bias:[conv_channels] (nullable); x_out same shape as x_in.
// FP32-output variant with fused SiLU (GDN FP32 pipeline).
void ssm_conv1d_decode_f32_silu(void* conv_state, const Tensor& x_in, const Tensor& weight,
                                const Tensor& bias, float* x_out_f32, int conv_kernel, cudaStream_t stream);

// Batched conv1d decode over N independent sequences (concurrent GDN decode).
// x_in / x_out_f32 are [n_seq, channels] sequence-major; seq_slots selects each
// sequence's conv state out of the pool.
void ssm_conv1d_decode_f32_silu_batched(void* conv_state_pool, const int* seq_slots,
                                        int64_t conv_state_seq_stride, const half* x_in,
                                        const Tensor& weight, const Tensor& bias, float* x_out_f32,
                                        int n_seq, int channels, int conv_kernel, cudaStream_t stream);

// For decode: n_tokens = 1 per sequence
void ssm_conv1d_decode(void* conv_state, const Tensor& x_in, const Tensor& weight, const Tensor& bias,
                       Tensor& x_out, int conv_kernel, cudaStream_t stream);

// ssm_conv1d_decode + silu_inplace in one PDL launch, same bits (ssm_conv_decode_silu.cu). false = not
// served (conv kernel != 4, non-FP16 tensors): nothing launched, run the pair.
[[nodiscard]] bool ssm_conv1d_decode_silu(void* conv_state, const Tensor& x_in, const Tensor& weight,
                                          const Tensor& bias, Tensor& x_out, int conv_kernel,
                                          cudaStream_t stream);

// Batched Mamba2 conv1d decode: x_in/x_out [n_seq, channels]; row i uses the conv state of
// pool slot seq_slots[i] (device table, stride in floats). Per row bit-identical to ssm_conv1d_decode.
void ssm_conv1d_decode_batched(void* conv_state_pool, const int* seq_slots, int64_t conv_state_seq_stride,
                               const Tensor& x_in, const Tensor& weight, const Tensor& bias, Tensor& x_out,
                               int n_seq, int conv_kernel, cudaStream_t stream);

// Conv1d prefill: causal 1D convolution over the full sequence; also updates conv_state
// with the last conv_kernel values (shorter chunks shift in missing leading values from
// the previous conv_state).
// d_real_n: optional device int, real chunk length when padded for a captured verify graph
// (#847); rows past it still produce outputs, but the conv_state tail comes from real rows only.
// conv_snap/d_snap_n/conv_prev: second commit at d_snap_n rows, the state a fully rejected
// speculative chunk falls back to; conv_prev is needed because a snapshot row shorter than
// kernel_size takes leading values from before the chunk, and the live buffer has moved on.
void ssm_conv1d_prefill(void* conv_state, const Tensor& x_in, const Tensor& weight, const Tensor& bias,
                        Tensor& x_out, int conv_kernel, cudaStream_t stream, const int* d_real_n = nullptr,
                        void* conv_snap = nullptr, const int* d_snap_n = nullptr,
                        const void* conv_prev = nullptr);

// Mamba2 prefill front end in one launch (ssm_conv_split.cu): conv1d + SiLU on the xBC
// columns of rows with stride pitch, written as contiguous x [n, inner], B and C [n, bc].
// Bit-identical to ssm_conv1d_prefill + silu_inplace + split. No conv-state commit (call
// ssm_conv1d_commit after). Returns false (nothing launched) for K != 4 or misaligned input.
[[nodiscard]] bool ssm_conv1d_prefill_silu_split(const void* conv_state, const half* x_in, int64_t pitch,
                                                 const Tensor& weight, const Tensor& bias, half* x_out,
                                                 half* b_out, half* c_out, int n_tokens, int inner, int bc,
                                                 int conv_kernel, cudaStream_t stream);

// Prefill: x/B/C columns of a [n, inner + 2*bc] conv output into contiguous planes
// (x -> x_dst [n, inner], B then C -> bc_dst [2][n, bc]); es = element size in bytes.
void ssm_deinterleave_xbc(const Tensor& xBC_out, void* x_dst, void* bc_dst, int n, int inner, int bc,
                          size_t es, cudaStream_t stream);

// Conv window commit for rows with stride pitch: window = last conv_kernel inputs before
// d_real_n (or n_tokens); shorter chunks shift in the previous window.
void ssm_conv1d_commit(void* conv_state, const half* x_in, int64_t pitch, int n_tokens, int channels,
                       int conv_kernel, const int* d_real_n, cudaStream_t stream);

// Conv window as of `rows` inputs of x_in [n, channels] into dst (the in-pass prefix snapshot); positions
// before the chunk come from conv_state. Launch before the chunk's commit, which overwrites conv_state.
void ssm_conv1d_window_at(const void* conv_state, const half* x_in, int rows, int channels, int conv_kernel,
                          void* dst, cudaStream_t stream);

// ssm_conv1d_prefill_f32_silu_kernel's arguments (compute/ssm_conv_tile.cu): x_in [n_seq * n_tokens,
// channels], seq_slots null = one sequence.
struct ConvTileArgs {
    float* conv_state = nullptr;
    const half* x_in = nullptr;
    const half* weight = nullptr;
    const half* bias = nullptr;
    float* x_out_f32 = nullptr;
    int n_tokens = 0;
    int channels = 0;
    int kernel_size = 0;
    const int* d_real_n = nullptr;
    float* conv_snap = nullptr;
    const int* d_snap_n = nullptr;
    const float* conv_prev = nullptr;
    const int* seq_slots = nullptr;
    int64_t slot_stride = 0;
    int64_t snap2_off = 0;
    int snap_count = 2;      // slabs from conv_snap on, snap2_off bytes apart: slab k at d_snap_n + k rows
    bool rows_only = false;  // tests: the per-token kernel, the tiled kernel's reference
};
// The fused conv1d + SiLU + FP32 prefill launch: 4 taps, even channels take the tiled kernel (2 channels x
// 16 tokens per thread, bit-identical), other shapes the per-token kernel.
void ssm_conv1d_silu_launch(const ConvTileArgs& a, int n_seq, cudaStream_t stream);

// Fused conv1d + SiLU + FP32 output for prefill (GDN layers).
// Replaces 3 separate kernels (conv → SiLU → FP16→FP32) with one launch.
// d_real_n: see ssm_conv1d_prefill.
void ssm_conv1d_prefill_f32_silu(void* conv_state, const Tensor& x_in, const Tensor& weight,
                                 const Tensor& bias, float* x_out_f32, int conv_kernel, cudaStream_t stream,
                                 const int* d_real_n = nullptr, void* conv_snap = nullptr,
                                 const int* d_snap_n = nullptr, const void* conv_prev = nullptr,
                                 // Bytes between snap_count slabs: slab k the window at d_snap_n + k rows.
                                 int64_t snap2_off = 0, int snap_count = 2);

// Grouped form (multi-candidate verify chunk on a hybrid): x_in holds n_seq groups of
// n_tokens rows; group z reads/commits the conv window of pool slot seq_slots[z]
// (slot_stride in floats). d_real_n bounds every group's commit row; the snapshot
// (conv_snap/d_snap_n/conv_prev) is written from group 0 only.
// out_slots/snap_slots (batched speculative verify): group z commits at d_real_n rows into
// out_slots[z] instead of in place, and at d_snap_n rows into snap_slots[z]. snap_slots
// requires out_slots; snap_slots[z] may equal seq_slots[z].
// Arguments in the old parameter order (audit D-11); Tensors by pointer, required up to stream.
struct SsmConv1dGroupedArgs {
    void* conv_state_pool = nullptr;
    const int* seq_slots = nullptr;
    int64_t slot_stride = 0;
    int n_seq = 0;
    const Tensor* x_in = nullptr;
    const Tensor* weight = nullptr;
    const Tensor* bias = nullptr;
    float* x_out_f32 = nullptr;
    int conv_kernel = 0;
    cudaStream_t stream = nullptr;
    const int* d_real_n = nullptr;
    void* conv_snap = nullptr;
    const int* d_snap_n = nullptr;
    const void* conv_prev = nullptr;
    const int* out_slots = nullptr;
    const int* snap_slots = nullptr;
};
void ssm_conv1d_prefill_f32_silu_grouped(const SsmConv1dGroupedArgs& a);

// Mamba2 SSM scan decode (single step/sequence). x:[inner_size]; B,C:[n_groups*state_size];
// dt:[n_heads] (raw, pre-softplus); A_log/D/dt_bias:[n_heads] float;
// h_state:[n_heads,state_size,head_dim_ssm] float/FP16 (transposed for coalescing);
// y:[inner_size]; z:[inner_size] gate (nullptr=no fusion, else y*=SiLU(z), saves 2 kernels).
// h_dtype: FP32 default, FP16 for VRAM savings; computation always FP32, dtype affects
// load/store only.
// Arguments in the old parameter order (audit D-11); Tensors by pointer, all required up to n_groups.
struct SsmScanDecodeArgs {
    const Tensor* x = nullptr;
    const Tensor* B = nullptr;
    const Tensor* C = nullptr;
    const Tensor* dt = nullptr;
    const Tensor* A_log = nullptr;
    const Tensor* D = nullptr;
    const Tensor* dt_bias = nullptr;
    void* h_state = nullptr;
    Tensor* y = nullptr;
    const void* z = nullptr;
    int n_heads = 0;
    int head_dim_ssm = 0;
    int state_size = 0;
    int n_groups = 0;
    QType h_dtype = QType::F32;
    cudaStream_t stream = nullptr;
};
void ssm_scan_decode(const SsmScanDecodeArgs& a);

// Batched Mamba2 scan decode, one token per sequence: x/y/z [n_seq, inner], B/C [n_seq,
// n_groups*state_size], dt [n_seq, n_heads]; row i advances the h_state of pool slot
// seq_slots[i] (device table). Per row bit-identical to ssm_scan_decode.
// Arguments in the old parameter order (audit D-11); Tensors by pointer, all required.
struct SsmScanDecodeBatchedArgs {
    const Tensor* x = nullptr;
    const Tensor* B = nullptr;
    const Tensor* C = nullptr;
    const Tensor* dt = nullptr;
    const Tensor* A_log = nullptr;
    const Tensor* D = nullptr;
    const Tensor* dt_bias = nullptr;
    void* h_state_pool = nullptr;
    const int* seq_slots = nullptr;
    size_t h_slot_stride_bytes = 0;
    Tensor* y = nullptr;
    const void* z = nullptr;
    int n_seq = 0;
    int n_heads = 0;
    int head_dim_ssm = 0;
    int state_size = 0;
    int n_groups = 0;
    QType h_dtype = QType::F32;
    cudaStream_t stream = nullptr;
};
void ssm_scan_decode_batched(const SsmScanDecodeBatchedArgs& a);

// SSM scan prefill: iterates scan_decode over all tokens sequentially. z:[n_tokens,
// inner_size] gate (nullptr=no fusion).
// d_real_n: optional device int, real chunk length for a padded captured verify graph
// (#847); y written for all rows, h_state stops advancing after the real last row.
// h_snap/d_snap_n: second state output at d_snap_n rows alongside the committed one
// (mirrors the GDN scan's snapshot, gdn.cu) - needed when a rejected speculative draft
// falls back to the state after the chunk's first row.
// ssd: chunked SSD tensor-core scan where it covers the shape (gdn.ssd_scan, ssm_scan_ssd.h).
// Arguments in the old parameter order (audit D-11); Tensors by pointer, all required.
struct SsmScanPrefillArgs {
    const Tensor* x = nullptr;
    const Tensor* B = nullptr;
    const Tensor* C = nullptr;
    const Tensor* dt = nullptr;
    const Tensor* A_log = nullptr;
    const Tensor* D = nullptr;
    const Tensor* dt_bias = nullptr;
    void* h_state = nullptr;
    Tensor* y = nullptr;
    const void* z = nullptr;
    int n_tokens = 0;
    int n_heads = 0;
    int head_dim_ssm = 0;
    int state_size = 0;
    int n_groups = 0;
    QType h_dtype = QType::F32;
    cudaStream_t stream = nullptr;
    const int* d_real_n = nullptr;
    void* h_snap = nullptr;
    const int* d_snap_n = nullptr;
    bool ssd = false;
};
void ssm_scan_prefill(const SsmScanPrefillArgs& a);

// Group RMSNorm: normalizes each of n_groups groups independently. x:[n_tokens,dim]
// (dim=n_groups*group_size); weight:[dim]; out same shape as x.
void group_rmsnorm(const Tensor& x, const Tensor& weight, Tensor& out, int n_groups, float eps,
                   cudaStream_t stream);
// group_rmsnorm + the small-M NVFP4 activation quantize of its rounded output, bit-equal to the two launches.
// False (nothing launched) for a group size without a register form (256, 512, 1024).
[[nodiscard]] bool group_rmsnorm_nvfp4(const Tensor& x, const Tensor& weight, Tensor& out, uint8_t* xq_packed,
                                       uint8_t* xq_scales, int n_groups, float eps, cudaStream_t stream,
                                       float act_scale);

// Standalone SiLU: out[i] = x[i] * sigmoid(x[i])
void silu_inplace(Tensor& x, cudaStream_t stream);

// Squared ReLU: out[i] = max(0, x[i])^2  (Nemotron-H expert activation)
void relu_sqr_inplace(Tensor& x, cudaStream_t stream);

// Sigmoid multiply: out[i] = a[i] * sigmoid(b[i])
void sigmoid_mul(const Tensor& a, const Tensor& b, Tensor& out, cudaStream_t stream);

// Factored conv window for the batched speculative verify
// (compute/ssm_conv_tap.cu, docs/archive/plans/2026-09-12-factored-verify-spare.md).
// The drafted row shifts the window by one, so only the single new tap (channels halfs)
// need survive the step, not the whole window (channels*kernel_size floats).
// Mid rows of the bound verify, by batch group: rows d_snap_n .. d_snap_n + n_levels - 1 of group g leave as
// the taps [g * n_levels + level] (rows past n_tokens write nothing).
void ssm_conv_tap_stash_mid(void* tap_pool, const void* x_in, int n_tokens, int channels, const int* d_snap_n,
                            int n_levels, int n_seq, cudaStream_t stream);
// apply over n_layers in one launch: window of win_slots[i] advanced by the n_taps[i] (nullptr = 1) taps
// from row tap_slots[i] on. conv_pool = slot 0, layer 0; strides in bytes, tap_layer_stride in halfs.
void ssm_conv_tap_fold(void* conv_pool, int64_t slot_stride_bytes, int64_t layer_stride_bytes,
                       const void* tap_pool, int64_t tap_layer_stride, int n_layers, int channels,
                       int kernel_size, const int* win_slots, const int* tap_slots, int n,
                       cudaStream_t stream, const int* n_taps = nullptr);

}  // namespace imp
