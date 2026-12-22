// Mamba2 layer forward (RecurrentMixer::run_ssm): in projection, conv1d + SiLU, gated scan, norm, out
// projection.
#include "core/dispatch_policy_fwd.h"
#include "core/config/gdn.h"
#include "exec/gemm/smallm_producers.h"
#include "exec/gemm/gemm_router.h"
#include "exec/recurrent/recurrent_mixer.h"
#include "exec/weight_handle.h"
#include "model/model.h"
#include "exec/executor_kernels.h"
#include "exec/executor_helpers.h"
#include "exec/gemm_context.h"
#include "compute/layernorm.h"
#include "compute/activation.h"
#include "compute/ssm.h"
#include "compute/ssm_decode_rows.h"
#include "core/cuda_errors.h"
#include "core/log_once.h"
#include "core/logging.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <stdexcept>

namespace imp {

// Prefill front end in one launch: conv1d + SiLU + x/B/C split straight from the projection
// rows into the scan's planes (x -> x_out, B/C -> bc_out); replaces 4 copies and the SiLU.
// Returns false when the separate kernels must run; xBC is then copied out to xbc_in.
// The speculative conv snapshot keeps the separate kernels.
static bool ssm_prefill_front_fused(const InferenceState& state, void* conv_st, bool fp16,
                                    const half* xbc_src, int total_dim, const Tensor& w, const Tensor& b,
                                    half* x_out, half* bc_out, void* xbc_in, size_t es, int n, int inner,
                                    int bc, int conv_kernel, cudaStream_t stream) {
    const int conv_channels = inner + (2 * bc);
    const bool snap = state.spec_snap_slab && state.spec_prev_slab;
    if (conv_st && fp16 && state.is_prefill && !snap &&
        ssm_conv1d_prefill_silu_split(conv_st, xbc_src, total_dim, w, b, x_out, bc_out,
                                      bc_out + (static_cast<size_t>(n) * bc), n, inner, bc, conv_kernel,
                                      stream)) {
        ssm_conv1d_commit(conv_st, xbc_src, total_dim, n, conv_channels, conv_kernel, state.d_chunk_len,
                          stream);
        return true;
    }
    IMP_CUDA_CHECK_LOG(cudaMemcpy2DAsync(xbc_in, static_cast<size_t>(conv_channels) * es, xbc_src,
                                         static_cast<size_t>(total_dim) * es,
                                         static_cast<size_t>(conv_channels) * es, n, cudaMemcpyDeviceToDevice,
                                         stream));
    return false;
}

// Batched decode: n sequences, one token each, row i on recurrent
// slot ssm_seq_slots[i]. Any other slot-table form (grouped verify) has no Mamba2 kernel.
static bool ssm_batched_decode_rows(const InferenceState& state, int n, int ssm_idx) {
    if (!state.ssm_seq_slots || state.ssm_n_seq <= 1)
        return false;
    if (state.is_prefill || state.ssm_n_seq != n || !state.ssm_state || ssm_idx < 0)
        throw std::runtime_error("run_ssm: Mamba2 supports the slot table only for one-token batched decode");
    return true;
}

// Decode rows without column copies (ssm_decode_rows.h); one sequence passes its own state, no slot table.
// false = nothing launched, run the split path.
static bool ssm_decode_rows_in_place(const ExecServices& svc, int layer, const InferenceState& state,
                                     const Tensor& proj, int n, cudaStream_t stream) {
    const auto& cfg = svc.model->config();
    const auto& ly = svc.model->layer(layer);
    const int idx = svc.ssm_layer_map[layer];
    const bool one = n == 1 && !state.is_prefill && state.ssm_state && idx >= 0 && !state.spec_snap_slab;
    const bool rows = ssm_batched_decode_rows(state, n, idx);
    if (!(one || rows) || svc.compute_dtype != QType::F16 || cfg.ssm_conv_kernel != 4 ||
        ly.ssm_conv1d_w.qtype != QType::F16 ||
        (ly.ssm_conv1d_b.data != nullptr && ly.ssm_conv1d_b.qtype != QType::F16))
        return false;
    SsmDecodeRowsArgs a;
    a.proj = static_cast<const half*>(proj.data);
    a.conv_w = static_cast<const half*>(ly.ssm_conv1d_w.data);
    a.conv_b = static_cast<const half*>(ly.ssm_conv1d_b.data);
    a.conv_pool = static_cast<float*>(state.ssm_state->conv_state(rows ? 0 : state.ssm_seq_id, idx));
    a.conv_slot_stride = static_cast<int64_t>(state.ssm_state->slot_stride_bytes() / sizeof(float));
    a.xbc = static_cast<half*>(svc.ssm_xBC_buf.data);
    a.A_log = static_cast<const float*>(ly.ssm_a.data);
    a.D = static_cast<const float*>(ly.ssm_d.data);
    a.dt_bias = static_cast<const float*>(ly.ssm_dt_b.data);
    a.h_pool = state.ssm_state->h_state(rows ? 0 : state.ssm_seq_id, idx);
    a.h_slot_stride_bytes = state.ssm_state->slot_stride_bytes();
    a.h_fp16 = state.ssm_state->h_dtype() == QType::F16;
    a.y = static_cast<half*>(svc.ssm_y_buf.data);
    a.seq_slots = rows ? state.ssm_seq_slots : nullptr;
    a.n_seq = n;
    a.n_heads = cfg.ssm_dt_rank;
    a.head_dim = cfg.ssm_inner_size / cfg.ssm_dt_rank;
    a.state_size = cfg.ssm_state_size;
    a.n_groups = cfg.ssm_group_count;
    a.stream = stream;
    return ssm_decode_rows(a);
}

// Separate conv1d (prefill, decode or batched decode) + SiLU over the full xBC output.
static void ssm_conv_silu_separate(const InferenceState& state, bool batched, void* conv_st, int ssm_idx,
                                   const Tensor& xBC_in, Tensor& xBC_out, const Tensor& w, const Tensor& b,
                                   int conv_kernel, cudaStream_t stream) {
    if (batched) {
        ssm_conv1d_decode_batched(state.ssm_state->conv_state(0, ssm_idx), state.ssm_seq_slots,
                                  static_cast<int64_t>(state.ssm_state->slot_stride_bytes() / sizeof(float)),
                                  xBC_in, w, b, xBC_out, state.ssm_n_seq, conv_kernel, stream);
    } else if (conv_st) {
        if (state.is_prefill) {
            // Speculative verify: writes the conv window as of d_snap_n rows into the
            // snapshot slab too, so a fully rejected draft can adopt state after the
            // chunk's first row instead of re-forwarding. Same wiring the GDN path has
            // had since #847; without it the slab stays uninitialised and spec_driver_ngram.cpp's matched==0
            // fast path commits garbage.
            void* conv_snap = (state.spec_snap_slab && state.ssm_state && ssm_idx >= 0)
                                  ? state.ssm_state->conv_state_in(state.spec_snap_slab, ssm_idx)
                                  : nullptr;
            const void* conv_prev = (conv_snap && state.spec_prev_slab)
                                        ? state.ssm_state->conv_state_in(state.spec_prev_slab, ssm_idx)
                                        : nullptr;
            ssm_conv1d_prefill(conv_st, xBC_in, w, b, xBC_out, conv_kernel, stream, state.d_chunk_len,
                               conv_prev ? conv_snap : nullptr, conv_prev ? state.d_snap_n : nullptr,
                               conv_prev);
        } else if (ssm_conv1d_decode_silu(conv_st, xBC_in, w, b, xBC_out, conv_kernel, stream)) {
            return;  // SiLU ran in the conv launch
        } else {
            static LogOnce s_separate_decode;
            if (s_separate_decode.first())  // B-183: every local Mamba2 model takes the fused form (K 4)
                IMP_LOG_WARN(
                    "Mamba2 decode: conv1d + separate SiLU (K=%d): ssm_conv1d_decode_silu does not serve it",
                    conv_kernel);
            ssm_conv1d_decode(conv_st, xBC_in, w, b, xBC_out, conv_kernel, stream);
        }
    }
    // Mamba2 applies SiLU to the ENTIRE conv1d output (x, B and C), as
    // causal_conv1d_fn(..., activation="silu").
    silu_inplace(xBC_out, stream);
}

// ---------------------------------------------------------------------------
// SSM (Mamba2) sub-pass for one layer
// ---------------------------------------------------------------------------

void RecurrentMixer::run_ssm(int layer, const InferenceState& state, cudaStream_t stream) {
    // Mamba2 has no ragged-prefill path (phase 1 covers attention + GDN only);
    // the engine's eligibility gate excludes SSM models from ragged assembly.
    if (state.ragged_prefill())
        throw std::runtime_error("run_ssm: ragged cross-sequence prefill is not supported on Mamba2");

    const auto& cfg = svc_.model->config();
    const auto& ly = svc_.model->layer(layer);
    int n = state.n_tokens;
    float eps = cfg.rms_norm_eps;
    int n_groups = cfg.ssm_group_count;

    Tensor h = svc_.view_tokens(svc_.hidden, n);
    Tensor no = svc_.block_norm_view(n);

    // The verify mode in gemm_ctx_ is load-bearing here (missing until 2026-08-18): without
    // it ctx.spec_verify_small_m stays false, the M<=4 batched-GEMV branch
    // (#998/#1055) is unreachable, and every GDN projection in a speculative
    // verify chunk took the CUTLASS prefill path instead. FFN and attention
    // already threaded it; on a GDN hybrid this is 48 of 64 layers.
    auto ctx = gemm_.gemm_ctx_(stream);

    // 1. RMSNorm; h stays the residual until the add after ssm_out
    // Producer fusion: quantizes into the small-M scratch inside the norm
    // kernel when ssm_in will take that route (batched decode, NVFP4_SFATOM
    // tier); falls back to plain rmsnorm. n==1 packed-input path is unaffected (producer gate requires n>=2).
    gemm_.rmsnorm_for_smallm_(h, ly.attn_norm, no, ly.ssm_in_id, n, eps, ctx.mode, stream, svc_.norm_w_off);

    // 2. ssm_in projection: [n, d_model] @ ssm_in^T -> [n, ssm_in_dim]
    //    ssm_in_dim = inner(z) + conv_channels(xBC) + n_heads(dt)
    Tensor proj = svc_.view_tokens(svc_.ssm_proj_buf, n);
    gemm_.gemm_via_handle_(ly.ssm_in_id, no, proj, ctx);

    if (!ssm_decode_rows_in_place(svc_, layer, state, proj, n, stream))
        ssm_split_conv_scan_(layer, state, proj, n, stream);

    // 9. Group RMSNorm on y  [AFTER gating, per llama.cpp reference]
    Tensor y_buf = svc_.view_tokens(svc_.ssm_y_buf, n);
    group_rmsnorm_for_smallm(svc_, gemm_, y_buf, ly.ssm_norm_w, n_groups, eps, {ly.ssm_out_id, n, ctx.mode},
                             stream);

    // ssm_out projection + residual.
    Tensor out_buf = svc_.view_tokens(svc_.ssm_out_buf, n);
    gemm_.gemm_via_handle_(ly.ssm_out_id, y_buf, out_buf, ctx);
    // h is still this block's input (nothing above writes it): h += out is out + r with the operands
    // swapped (__hadd2 commutes), without the residual save and the copy back (two memcpy nodes per layer).
    elementwise_add(h, out_buf, stream);
}

// Steps 3-8: split the projection rows, conv1d + SiLU, gated scan into ssm_y_buf.
void RecurrentMixer::ssm_split_conv_scan_(int layer, const InferenceState& state, const Tensor& proj, int n,
                                          cudaStream_t stream) {
    const auto& cfg = svc_.model->config();
    const auto& ly = svc_.model->layer(layer);
    const int inner = cfg.ssm_inner_size;
    const int n_groups = cfg.ssm_group_count;
    const int ssize = cfg.ssm_state_size;
    const int conv_kernel = cfg.ssm_conv_kernel;
    const int conv_channels = cfg.ssm_conv_channels();
    const int n_heads = cfg.ssm_dt_rank;
    const int head_dim_ssm = inner / n_heads;

    // 3. Split projection output [n, total_dim] into z, xBC, dt by column slices.
    //    proj layout: each row has [z(inner) | xBC(conv_channels) | dt(n_heads)].
    size_t es = dtype_size(svc_.compute_dtype);
    int total_dim = inner + conv_channels + n_heads;

    Tensor z_buf, xBC_in, dt_buf;
    bool views_into_proj = (n == 1);

    if (views_into_proj) {
        // Decode (n=1): create views directly into proj — no copies needed.
        // Conv1d output is redirected to ssm_xBC_buf_ to preserve z/dt views.
        int64_t z_shape[2] = {1, static_cast<int64_t>(inner)};
        z_buf = Tensor(proj.data, svc_.compute_dtype, 2, z_shape, true);

        char* xbc_ptr = static_cast<char*>(proj.data) + (static_cast<size_t>(inner) * es);
        int64_t xbc_shape[2] = {1, static_cast<int64_t>(conv_channels)};
        xBC_in = Tensor(xbc_ptr, svc_.compute_dtype, 2, xbc_shape, true);

        char* dt_ptr = static_cast<char*>(proj.data) + (static_cast<size_t>(inner + conv_channels) * es);
        int64_t dt_shape2[2] = {1, static_cast<int64_t>(n_heads)};
        dt_buf = Tensor(dt_ptr, svc_.compute_dtype, 2, dt_shape2, true);
    } else {
        // Prefill (n>1): strided column extraction via cudaMemcpy2DAsync.
        size_t src_pitch = static_cast<size_t>(total_dim) * es;

        z_buf = svc_.view_tokens(svc_.ssm_z_buf, n);
        IMP_CUDA_CHECK_LOG(cudaMemcpy2DAsync(z_buf.data, static_cast<size_t>(inner) * es, proj.data,
                                             src_pitch, static_cast<size_t>(inner) * es, n,
                                             cudaMemcpyDeviceToDevice, stream));

        // xBC is copied out in step 4, unless the fused front end reads it from proj.
        xBC_in = svc_.view_tokens(svc_.ssm_xBC_buf, n);

        dt_buf = svc_.view_tokens(svc_.ssm_dt_buf, n);
        char* dt_src = static_cast<char*>(proj.data) + (static_cast<size_t>(inner + conv_channels) * es);
        IMP_CUDA_CHECK_LOG(cudaMemcpy2DAsync(dt_buf.data, static_cast<size_t>(n_heads) * es, dt_src,
                                             src_pitch, static_cast<size_t>(n_heads) * es, n,
                                             cudaMemcpyDeviceToDevice, stream));
    }

    // 4. Conv1d on xBC
    //    For decode with views_into_proj: output to ssm_xBC_buf_ (preserves z/dt in proj).
    //    For prefill: output to ssm_proj_buf_ (proj data already copied out).
    int64_t conv_out_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(conv_channels)};
    void* conv_out_ptr = views_into_proj ? svc_.ssm_xBC_buf.data : svc_.ssm_proj_buf.data;
    Tensor xBC_out(conv_out_ptr, svc_.compute_dtype, 2, conv_out_shape, true);

    int ssm_idx = svc_.ssm_layer_map[layer];
    const bool batched_dec = ssm_batched_decode_rows(state, n, ssm_idx);
    void* conv_st = (state.ssm_state && ssm_idx >= 0) ? state.ssm_state->conv_state(state.ssm_seq_id, ssm_idx)
                                                      : nullptr;

    const int BC_size = n_groups * ssize;
    Tensor y_buf = svc_.view_tokens(svc_.ssm_y_buf, n);

    // 4-5. Conv1d + SiLU: one fused launch on prefill, separate kernels otherwise.
    const bool front_fused =
        !views_into_proj &&
        ssm_prefill_front_fused(state, conv_st, svc_.compute_dtype == QType::F16,
                                reinterpret_cast<const half*>(static_cast<char*>(proj.data) + (inner * es)),
                                total_dim, ly.ssm_conv1d_w, ly.ssm_conv1d_b, static_cast<half*>(y_buf.data),
                                static_cast<half*>(xBC_in.data), xBC_in.data, es, n, inner, BC_size,
                                conv_kernel, stream);
    if (!front_fused)
        ssm_conv_silu_separate(state, batched_dec, conv_st, ssm_idx, xBC_in, xBC_out, ly.ssm_conv1d_w,
                               ly.ssm_conv1d_b, conv_kernel, stream);

    // 6-7. Split conv output into x/B/C per token, run SSM scan.

    void* h_st = (state.ssm_state && ssm_idx >= 0) ? state.ssm_state->h_state(state.ssm_seq_id, ssm_idx)
                                                   : nullptr;
    void* h_snap = (state.spec_snap_slab && state.ssm_state && ssm_idx >= 0)
                       ? state.ssm_state->h_state_in(state.spec_snap_slab, ssm_idx)
                       : nullptr;

    if (h_st) {
        // xBC_out layout is [n, conv_channels] = [x(inner) | B(BC_size) | C(BC_size)]
        // interleaved per row; the fused scan needs contiguous [n,inner]/[n,BC_size]
        // x/B/C. n=1 decode needs no copy (pointer arithmetic); n>1 prefill de-interleaves via
        // cudaMemcpy2DAsync.

        QType h_dtype = state.ssm_state ? state.ssm_state->h_dtype() : QType::F32;

        if (n == 1) {
            // Decode: single token, just pass pointers directly into xBC_out row
            char* row = static_cast<char*>(xBC_out.data);
            int64_t x_shape[1] = {static_cast<int64_t>(inner)};
            Tensor x_t(row, svc_.compute_dtype, 1, x_shape, true);

            int64_t bc_shape[1] = {static_cast<int64_t>(BC_size)};
            Tensor B_t(row + (static_cast<size_t>(inner) * es), svc_.compute_dtype, 1, bc_shape, true);
            Tensor C_t(row + (static_cast<size_t>(inner + BC_size) * es), svc_.compute_dtype, 1, bc_shape,
                       true);

            int64_t dt_shape[1] = {static_cast<int64_t>(n_heads)};
            Tensor dt_t(dt_buf.data, svc_.compute_dtype, 1, dt_shape, true);

            int64_t y_shape[1] = {static_cast<int64_t>(inner)};
            Tensor y_t(y_buf.data, svc_.compute_dtype, 1, y_shape, true);

            ssm_scan_decode({.x = &x_t,
                             .B = &B_t,
                             .C = &C_t,
                             .dt = &dt_t,
                             .A_log = &ly.ssm_a,
                             .D = &ly.ssm_d,
                             .dt_bias = &ly.ssm_dt_b,
                             .h_state = h_st,
                             .y = &y_t,
                             .z = static_cast<const half*>(z_buf.data),
                             .n_heads = n_heads,
                             .head_dim_ssm = head_dim_ssm,
                             .state_size = ssize,
                             .n_groups = n_groups,
                             .h_dtype = h_dtype,
                             .stream = stream});
        } else {
            // Prefill: the scan takes contiguous planes, x in ssm_y_buf_ (overwritten by the
            // scan output), B then C in ssm_xBC_buf_ (conv1d is done with it). The fused front
            // end wrote them already; otherwise de-interleave xBC_out.
            char* x_contig = static_cast<char*>(y_buf.data);
            char* B_contig = static_cast<char*>(xBC_in.data);
            char* C_contig = B_contig + (static_cast<size_t>(n) * BC_size * es);
            if (!front_fused)
                ssm_deinterleave_xbc(xBC_out, x_contig, B_contig, n, inner, BC_size, es, stream);

            // Build tensors for the fused scan
            int64_t x_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(inner)};
            Tensor x_all(x_contig, svc_.compute_dtype, 2, x_shape, true);

            int64_t bc_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(BC_size)};
            Tensor B_all(B_contig, svc_.compute_dtype, 2, bc_shape, true);
            Tensor C_all(C_contig, svc_.compute_dtype, 2, bc_shape, true);

            int64_t dt_shape_all[2] = {static_cast<int64_t>(n), static_cast<int64_t>(n_heads)};
            Tensor dt_all(dt_buf.data, svc_.compute_dtype, 2, dt_shape_all, true);

            // Output goes into y_buf (overwrites x_contig which was temporary)
            Tensor y_all(y_buf.data, svc_.compute_dtype, 2, x_shape, true);

            if (batched_dec)
                ssm_scan_decode_batched({.x = &x_all,
                                         .B = &B_all,
                                         .C = &C_all,
                                         .dt = &dt_all,
                                         .A_log = &ly.ssm_a,
                                         .D = &ly.ssm_d,
                                         .dt_bias = &ly.ssm_dt_b,
                                         .h_state_pool = state.ssm_state->h_state(0, ssm_idx),
                                         .seq_slots = state.ssm_seq_slots,
                                         .h_slot_stride_bytes = state.ssm_state->slot_stride_bytes(),
                                         .y = &y_all,
                                         .z = static_cast<const half*>(z_buf.data),
                                         .n_seq = n,
                                         .n_heads = n_heads,
                                         .head_dim_ssm = head_dim_ssm,
                                         .state_size = ssize,
                                         .n_groups = n_groups,
                                         .h_dtype = h_dtype,
                                         .stream = stream});
            else
                ssm_scan_prefill({.x = &x_all,
                                  .B = &B_all,
                                  .C = &C_all,
                                  .dt = &dt_all,
                                  .A_log = &ly.ssm_a,
                                  .D = &ly.ssm_d,
                                  .dt_bias = &ly.ssm_dt_b,
                                  .h_state = h_st,
                                  .y = &y_all,
                                  .z = static_cast<const half*>(z_buf.data),
                                  .n_tokens = n,
                                  .n_heads = n_heads,
                                  .head_dim_ssm = head_dim_ssm,
                                  .state_size = ssize,
                                  .n_groups = n_groups,
                                  .h_dtype = h_dtype,
                                  .stream = stream,
                                  .d_real_n = state.d_chunk_len,
                                  .h_snap = h_snap,
                                  .d_snap_n = h_snap ? state.d_snap_n : nullptr,
                                  .ssd = gdn_section(svc_.dispatch_policy()).ssd_scan});
        }
    }

    // 8. Gating: y = y * SiLU(z) — fused into ssm_scan kernel above.
}

}  // namespace imp
