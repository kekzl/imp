#include "core/dispatch_policy_fwd.h"
#include "core/config/gdn.h"
#include "exec/executor.h"
#include "exec/executor_kernels.h"
#include "exec/executor_kernels.cuh"
#include "exec/executor_debug.h"
#include "exec/executor_helpers.h"
#include "exec/workspace_sizes.h"
#include "exec/gemm_context.h"
#include "exec/gdn_ragged.h"
#include "compute/layernorm.h"
#include "compute/activation.h"
#include "compute/ssm.h"
#include "compute/gdn.h"
#include "core/cuda_errors.h"
#include "core/logging.h"
#include "core/pdl.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <stdexcept>
#include <type_traits>

namespace imp {

// Map global layer index to SSM/GDN state index.
static inline int get_ssm_layer(const std::vector<int>& ssm_layer_map, int layer) {
    return ssm_layer_map[layer];
}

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
        } else {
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

void GraphExecutor::run_ssm(int layer, const InferenceState& state, cudaStream_t stream) {
    // Mamba2 has no ragged-prefill path (phase 1 covers attention + GDN only);
    // the engine's eligibility gate excludes SSM models from ragged assembly.
    if (state.ragged_prefill())
        throw std::runtime_error("run_ssm: ragged cross-sequence prefill is not supported on Mamba2");
    // Configure shared workspace for SSM phase
    configure_ssm_workspace(ws_.shared_max_tokens());

    const auto& cfg = model_->config();
    const auto& ly = model_->layer(layer);
    int n = state.n_tokens;
    float eps = cfg.rms_norm_eps;
    int inner = cfg.ssm_inner_size;
    int n_groups = cfg.ssm_group_count;
    int ssize = cfg.ssm_state_size;
    int conv_kernel = cfg.ssm_conv_kernel;
    int conv_channels = cfg.ssm_conv_channels();
    int n_heads = cfg.ssm_dt_rank;
    int head_dim_ssm = inner / n_heads;

    Tensor h = view_tokens(hidden_, n);
    Tensor r = view_tokens(residual_, n);
    Tensor no = block_norm_view_(n);

    // The verify mode in gemm_ctx_ is load-bearing here (missing until 2026-08-18): without
    // it ctx.spec_verify_small_m stays false, the M<=4 batched-GEMV branch
    // (#998/#1055) is unreachable, and every GDN projection in a speculative
    // verify chunk took the CUTLASS prefill path instead. FFN and attention
    // already threaded it; on a GDN hybrid this is 48 of 64 layers.
    auto ctx = gemm_ctx_(stream);

    // 1. Save residual + RMSNorm
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(r.data, h.data, h.nbytes(), cudaMemcpyDeviceToDevice, stream));
    // Producer fusion: quantizes into the small-M scratch inside the norm
    // kernel when ssm_in will take that route (batched decode, NVFP4_SFATOM
    // tier); falls back to plain rmsnorm. n==1 packed-input path is unaffected (producer gate requires n>=2).
    rmsnorm_for_smallm_(h, ly.attn_norm, no, ly.ssm_in_id, n, eps, ctx.mode, stream, norm_w_off_);

    // 2. ssm_in projection: [n, d_model] @ ssm_in^T -> [n, ssm_in_dim]
    //    ssm_in_dim = inner(z) + conv_channels(xBC) + n_heads(dt)
    Tensor proj = view_tokens(ssm_proj_buf_, n);
    gemm_via_handle_(ly.ssm_in_id, no, proj, ctx);

    // 3. Split projection output [n, total_dim] into z, xBC, dt by column slices.
    //    proj layout: each row has [z(inner) | xBC(conv_channels) | dt(n_heads)].
    size_t es = dtype_size(compute_dtype_);
    int total_dim = inner + conv_channels + n_heads;

    Tensor z_buf, xBC_in, dt_buf;
    bool views_into_proj = (n == 1);

    if (views_into_proj) {
        // Decode (n=1): create views directly into proj — no copies needed.
        // Conv1d output is redirected to ssm_xBC_buf_ to preserve z/dt views.
        int64_t z_shape[2] = {1, static_cast<int64_t>(inner)};
        z_buf = Tensor(proj.data, compute_dtype_, 2, z_shape, true);

        char* xbc_ptr = static_cast<char*>(proj.data) + (static_cast<size_t>(inner) * es);
        int64_t xbc_shape[2] = {1, static_cast<int64_t>(conv_channels)};
        xBC_in = Tensor(xbc_ptr, compute_dtype_, 2, xbc_shape, true);

        char* dt_ptr = static_cast<char*>(proj.data) + (static_cast<size_t>(inner + conv_channels) * es);
        int64_t dt_shape2[2] = {1, static_cast<int64_t>(n_heads)};
        dt_buf = Tensor(dt_ptr, compute_dtype_, 2, dt_shape2, true);
    } else {
        // Prefill (n>1): strided column extraction via cudaMemcpy2DAsync.
        size_t src_pitch = static_cast<size_t>(total_dim) * es;

        z_buf = view_tokens(ssm_z_buf_, n);
        IMP_CUDA_CHECK_LOG(cudaMemcpy2DAsync(z_buf.data, static_cast<size_t>(inner) * es, proj.data,
                                             src_pitch, static_cast<size_t>(inner) * es, n,
                                             cudaMemcpyDeviceToDevice, stream));

        // xBC is copied out in step 4, unless the fused front end reads it from proj.
        xBC_in = view_tokens(ssm_xBC_buf_, n);

        dt_buf = view_tokens(ssm_dt_buf_, n);
        char* dt_src = static_cast<char*>(proj.data) + (static_cast<size_t>(inner + conv_channels) * es);
        IMP_CUDA_CHECK_LOG(cudaMemcpy2DAsync(dt_buf.data, static_cast<size_t>(n_heads) * es, dt_src,
                                             src_pitch, static_cast<size_t>(n_heads) * es, n,
                                             cudaMemcpyDeviceToDevice, stream));
    }

    // 4. Conv1d on xBC
    //    For decode with views_into_proj: output to ssm_xBC_buf_ (preserves z/dt in proj).
    //    For prefill: output to ssm_proj_buf_ (proj data already copied out).
    int64_t conv_out_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(conv_channels)};
    void* conv_out_ptr = views_into_proj ? ssm_xBC_buf_.data : ssm_proj_buf_.data;
    Tensor xBC_out(conv_out_ptr, compute_dtype_, 2, conv_out_shape, true);

    int ssm_idx = get_ssm_layer(ssm_layer_map_, layer);
    const bool batched_dec = ssm_batched_decode_rows(state, n, ssm_idx);
    void* conv_st = (state.ssm_state && ssm_idx >= 0) ? state.ssm_state->conv_state(state.ssm_seq_id, ssm_idx)
                                                      : nullptr;

    const int BC_size = n_groups * ssize;
    Tensor y_buf = view_tokens(ssm_y_buf_, n);

    // 4-5. Conv1d + SiLU: one fused launch on prefill, separate kernels otherwise.
    const bool front_fused =
        !views_into_proj &&
        ssm_prefill_front_fused(state, conv_st, compute_dtype_ == QType::F16,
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
            Tensor x_t(row, compute_dtype_, 1, x_shape, true);

            int64_t bc_shape[1] = {static_cast<int64_t>(BC_size)};
            Tensor B_t(row + (static_cast<size_t>(inner) * es), compute_dtype_, 1, bc_shape, true);
            Tensor C_t(row + (static_cast<size_t>(inner + BC_size) * es), compute_dtype_, 1, bc_shape, true);

            int64_t dt_shape[1] = {static_cast<int64_t>(n_heads)};
            Tensor dt_t(dt_buf.data, compute_dtype_, 1, dt_shape, true);

            int64_t y_shape[1] = {static_cast<int64_t>(inner)};
            Tensor y_t(y_buf.data, compute_dtype_, 1, y_shape, true);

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
            Tensor x_all(x_contig, compute_dtype_, 2, x_shape, true);

            int64_t bc_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(BC_size)};
            Tensor B_all(B_contig, compute_dtype_, 2, bc_shape, true);
            Tensor C_all(C_contig, compute_dtype_, 2, bc_shape, true);

            int64_t dt_shape_all[2] = {static_cast<int64_t>(n), static_cast<int64_t>(n_heads)};
            Tensor dt_all(dt_buf.data, compute_dtype_, 2, dt_shape_all, true);

            // Output goes into y_buf (overwrites x_contig which was temporary)
            Tensor y_all(y_buf.data, compute_dtype_, 2, x_shape, true);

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
                                  .ssd = gdn_section(dispatch_policy()).ssd_scan});
        }
    }

    // 8. Gating: y = y * SiLU(z) — fused into ssm_scan kernel above.

    // 9. Group RMSNorm on y  [AFTER gating, per llama.cpp reference]
    group_rmsnorm(y_buf, ly.ssm_norm_w, y_buf, n_groups, eps, stream);

    // ssm_out projection + residual.
    Tensor out_buf = view_tokens(ssm_out_buf_, n);
    gemm_via_handle_(ly.ssm_out_id, y_buf, out_buf, ctx);
    elementwise_add(out_buf, r, stream);
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(h.data, out_buf.data, h.nbytes(), cudaMemcpyDeviceToDevice, stream));
}

// Gated DeltaNet (GDN) layer forward: same pipeline as Mamba2 SSM but with
// delta-rule scan and separate gating. Pipeline: ssm_in(attn_qkv) ->
// conv1d -> SiLU -> split(x/B/C) -> delta_rule_scan -> gate(SiLU) -> group_norm -> ssm_out -> residual.

// The alpha|beta pack GEMV serves M=1 unless the fused input GEMV already wrote both projections.
static bool gdn_ab_pack_m1(const TransformerLayer& ly, int n, bool m1_fused_input) {
    return n == 1 && ly.gdn_alpha_beta_packed.data && !m1_fused_input;
}

void GraphExecutor::run_gdn(int layer, const InferenceState& state, cudaStream_t stream) {
    configure_ssm_workspace(ws_.shared_max_tokens());

    // Padded verify chunk (#847): state.d_chunk_len carries the real chunk
    // length on device. conv1d and the delta-rule scan commit conv tail +
    // h_state at the real last row; pad rows only produce their (causally discarded) y values. Same contract
    // as run_ssm.

    const auto& cfg = model_->config();
    const auto& ly = model_->layer(layer);
    int n = cur_n_tokens_;
    float eps = cfg.rms_norm_eps;
    int inner = cfg.ssm_inner_size;
    int n_groups = cfg.ssm_group_count;
    int ssize = cfg.ssm_state_size;
    int conv_kernel = cfg.ssm_conv_kernel;
    int conv_channels = cfg.ssm_conv_channels();
    int n_heads = cfg.ssm_dt_rank;
    int head_dim_ssm = (n_heads > 0) ? inner / n_heads : 0;

    auto ctx = gemm_ctx_(stream);

    Tensor h = view_tokens(hidden_, n);
    Tensor r = view_tokens(residual_, n);
    Tensor no = block_norm_view_(n);
    const GemmContext q8_reuse_ctx = gdn_q8_reuse_ctx_(layer, no, ctx);

    // Save residual + RMSNorm; the M=1 out-projection with the residual in its epilogue
    // (gdn_out_residual_m1_ok_) never reads r, so skip the save there. Kernel copy, not
    // cudaMemcpyAsync: a memcpy node has no programmatic edge, cutting the PDL chain once per layer.
    const bool skip_residual_save = !dump_hidden_dir() && gdn_out_residual_m1_ok_(ly, n, h, ctx.mode);
    if (!skip_residual_save)
        device_copy_async(r.data, h.data, h.nbytes(), stream);
    // Producer fusion: quantizes into the small-M scratch inside the norm
    // kernel when ssm_in will take that route (batched decode, NVFP4_SFATOM
    // tier); falls back to plain rmsnorm. n==1 packed-input path is unaffected (producer gate requires n>=2).
    // M=1 decode 4-way input fusion: when the load-time pack succeeded, runs a
    // single GEMV against [conv_channels+inner+2*n_heads, d_model] and slices
    // the output for proj/gate_out/alpha/beta, saving 3 GEMV launches per
    // layer per decode step. Prefill (n>1) keeps the 4-call path (avoids deinterleaving the GEMM output).
    // A dropped pack (Phase 4b) is served by its FP8 sidecar, which writes F16 only.
    const bool fused_input = (n == 1) && ly.gdn_input_packed.data && gdn_fused_proj_buf_.data &&
                             (!ly.gdn_input_packed.dropped_source || compute_dtype_ == QType::F16);
    // Norm fold: only the M=1 fused NVFP4 input GEMV reads a folded `no`; if it declines, the
    // norm runs right before the fallback projections.
    const NvFP4NormFoldIn in_fold = norm_fold_or_norm_(!fused_input, h, ly.attn_norm, no, ly.ssm_in_id, n,
                                                       eps, ctx.mode, stream);
    int packed_conv_channels = fused_input ? ly.gdn_packed_conv_channels : 0;
    int packed_inner = fused_input ? ly.gdn_packed_inner : 0;
    int packed_n_heads = fused_input ? ly.gdn_packed_n_heads : 0;

    // 2. ssm_in (attn_qkv) projection → [n, conv_channels]
    //    GDN: no z-split, no dt — the full projection goes to conv1d.
    int64_t proj_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(conv_channels)};
    Tensor proj;
    bool gate_paired = false;
    bool m1_fused_input = false;
    int dp4a_done = 0;  // gdn_unpacked_input_ bits (kGdnDp4a*, kGdnGateDone, kGdnM1Fused)
    if (fused_input) {
        // One GEMV produces [proj | gate | alpha | beta] contiguously in
        // gdn_fused_proj_buf_; the views below take offset slices.
        int total_out = packed_conv_channels + packed_inner + (2 * packed_n_heads);
        int64_t fused_shape[2] = {1, total_out};
        Tensor fused_out(gdn_fused_proj_buf_.data, compute_dtype_, 2, fused_shape, true);
        gemm_via_handle_(ly.gdn_input_packed_id, no, fused_out, ctx);
        proj = Tensor(gdn_fused_proj_buf_.data, compute_dtype_, 2, proj_shape, true);
    } else {
        // Original path: ssm_proj_buf_ is [max_tokens, ssm_in_dim] but we only
        // need [n, conv_channels].
        proj = Tensor(ssm_proj_buf_.data, compute_dtype_, 2, proj_shape, true);
        dp4a_done = gdn_unpacked_input_(ly, h, no, proj, inner, n_heads, eps, in_fold, ctx, stream);
        gate_paired = (dp4a_done & kGdnGateDone) != 0;
        m1_fused_input = (dp4a_done & kGdnM1Fused) != 0;
    }
    // LoRA (in_proj_qkv) before the conv reads it. Under an adapter every arm materializes `no` (norm
    // fold off) and the dp4a / m1 fusions decline; the fused n==1 slice is one contiguous row.
    lora_on_(layer, LoraProj::GDN_QKV, no.data, proj.data, n, stream);
    dump_tensor_npy("gdn_ssm_in_out", proj, stream, layer, cur_decode_step_);

    // 3. Conv1d on full projection output [n, conv_channels]
    int64_t conv_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(conv_channels)};
    Tensor xBC_in(proj.data, compute_dtype_, 2, conv_shape, true);
    Tensor xBC_out(ssm_xBC_buf_.data, compute_dtype_, 2, conv_shape, true);

    int ssm_idx = get_ssm_layer(ssm_layer_map_, layer);
    void* conv_st = (state.ssm_state && ssm_idx >= 0) ? state.ssm_state->conv_state(state.ssm_seq_id, ssm_idx)
                                                      : nullptr;

    // conv_f32 destination for FP32 pipeline (conv+SiLU output). At n == 1 it
    // sits past the FP16 input row, so the decode conv reads proj in place
    // (no xBC copy); every tail scratch below is relative to conv_f32.
    float* conv_f32 = reinterpret_cast<float*>(
        static_cast<char*>(ssm_proj_buf_.data) +
        exec_ssm_conv_f32_offset(n, conv_channels, dtype_size(compute_dtype_), /*kda=*/false));

    if (conv_st) {
        if (state.ragged_prefill()) {
            // Ragged cross-sequence prefill: prompt members on the per-sequence prefill conv,
            // mixed-step riders on one batched decode conv (exec/gdn_ragged.h).
            IMP_CUDA_CHECK_LOG(
                cudaMemcpyAsync(xBC_out.data, xBC_in.data,
                                static_cast<size_t>(n) * conv_channels * dtype_size(compute_dtype_),
                                cudaMemcpyDeviceToDevice, stream));
            gdn_ragged_conv(gdn_ragged_rows(state), *state.ssm_state, ssm_idx, xBC_out, ly.ssm_conv1d_w,
                            ly.ssm_conv1d_b, conv_f32, conv_kernel, stream);
        } else if (state.ssm_grouped_chunk()) {
            // Multi-candidate verify chunk: ssm_n_seq candidate groups of
            // ssm_seq_tokens rows, group c on the conv window of slot
            // ssm_seq_slots[c] (a DEVICE slot table, like the scan's), so a partial-
            // accept replay can swap the winner onto the live slot without
            // re-capturing the graph. d_chunk_len is the per-group real row count; the
            // snapshot (state after row 0) comes from group 0 only, since every
            // group's row 0 is the same committed-state token.
            device_copy_async(xBC_out.data, xBC_in.data,
                              static_cast<size_t>(n) * conv_channels * dtype_size(compute_dtype_), stream);
            const int T = state.ssm_seq_tokens;
            void* conv_snap = (state.spec_snap_slab && state.ssm_state && ssm_idx >= 0)
                                  ? state.ssm_state->conv_state_in(state.spec_snap_slab, ssm_idx)
                                  : nullptr;
            const void* conv_prev = (conv_snap && state.spec_prev_slab)
                                        ? state.ssm_state->conv_state_in(state.spec_prev_slab, ssm_idx)
                                        : nullptr;
            int64_t grp_shape[2] = {static_cast<int64_t>(state.ssm_n_seq) * T,
                                    static_cast<int64_t>(conv_channels)};
            Tensor xBC_g(xBC_out.data, compute_dtype_, 2, grp_shape, true);
            // Batched verify: per-group commit/snapshot slots replace the slab
            // snapshot (ssm_out_slots/ssm_snap_slots). Taps (bound verify, 2+ drafts, always with
            // ssm_out_slots): the commits stay, the taps are the ssm_tap_levels rows from d_snap_n on,
            // by group: a partial accept folds them (ssm_conv_tap_fold).
            const bool per_group = state.ssm_out_slots != nullptr && state.ssm_snap_slots != nullptr;
            ssm_conv1d_prefill_f32_silu_grouped(
                {.conv_state_pool = state.ssm_state->conv_state(0, ssm_idx),
                 .seq_slots = state.ssm_seq_slots,
                 .slot_stride = static_cast<int64_t>(state.ssm_state->slot_stride_bytes() / sizeof(float)),
                 .n_seq = state.ssm_n_seq,
                 .x_in = &xBC_g,
                 .weight = &ly.ssm_conv1d_w,
                 .bias = &ly.ssm_conv1d_b,
                 .x_out_f32 = conv_f32,
                 .conv_kernel = conv_kernel,
                 .stream = stream,
                 .d_real_n = state.d_chunk_len,
                 .conv_snap = (conv_prev && !per_group) ? conv_snap : nullptr,
                 .d_snap_n = (conv_prev || per_group) ? state.d_snap_n : nullptr,
                 .conv_prev = per_group ? nullptr : conv_prev,
                 .out_slots = state.ssm_out_slots,
                 .snap_slots = per_group ? state.ssm_snap_slots : nullptr});
            void* const tap_out = state.ssm_tap_out == nullptr
                                      ? nullptr
                                      : static_cast<char*>(state.ssm_tap_out) +
                                            (state.ssm_tap_layer_stride * ssm_idx * 2);
            ssm_conv_tap_stash_mid(tap_out, xBC_g.data, T, conv_channels, state.d_snap_n,
                                   state.ssm_tap_levels, state.ssm_n_seq, stream);
            // Bucket pad rows past the last group belong to no sequence: no conv ran
            // for them and the scan writes no y for them. Both are zeroed so the
            // (discarded) pad outputs read finite values instead of stale buffer contents.
            const int grouped_rows = state.ssm_n_seq * T;
            if (grouped_rows < n) {
                const size_t pad_rows = static_cast<size_t>(n - grouped_rows);
                IMP_CUDA_CHECK_LOG(
                    cudaMemsetAsync(conv_f32 + (static_cast<size_t>(grouped_rows) * conv_channels), 0,
                                    pad_rows * conv_channels * sizeof(float), stream));
                IMP_CUDA_CHECK_LOG(cudaMemsetAsync(
                    static_cast<char*>(ssm_y_buf_.data) + (static_cast<size_t>(grouped_rows) * n_heads *
                                                           head_dim_ssm * dtype_size(compute_dtype_)),
                    0, pad_rows * n_heads * head_dim_ssm * dtype_size(compute_dtype_), stream));
            }
        } else if (state.is_prefill) {
            // Fused: conv1d + SiLU + FP32 output in one kernel (saves 2 launches).
            // Copy FP16 input to xBC_out first to avoid aliasing (conv_f32 = ssm_proj_buf_ = xBC_in).
            IMP_CUDA_CHECK_LOG(
                cudaMemcpyAsync(xBC_out.data, xBC_in.data,
                                static_cast<size_t>(n) * conv_channels * dtype_size(compute_dtype_),
                                cudaMemcpyDeviceToDevice, stream));
            // Speculative verify: also write the conv window as of d_snap_n
            // rows into the snapshot slab, so a partial acceptance landing on
            // that row can adopt the state instead of re-forwarding to it.
            void* conv_snap = (state.spec_snap_slab && state.ssm_state && ssm_idx >= 0)
                                  ? state.ssm_state->conv_state_in(state.spec_snap_slab, ssm_idx)
                                  : nullptr;
            const void* conv_prev = (conv_snap && state.spec_prev_slab)
                                        ? state.ssm_state->conv_state_in(state.spec_prev_slab, ssm_idx)
                                        : nullptr;
            ssm_conv1d_prefill_f32_silu(conv_st, xBC_out, ly.ssm_conv1d_w, ly.ssm_conv1d_b, conv_f32,
                                        conv_kernel, stream, state.d_chunk_len,
                                        conv_prev ? conv_snap : nullptr, conv_prev ? state.d_snap_n : nullptr,
                                        conv_prev, state.spec_snap2_off);
        } else {
            // Decode: FP32 fused conv+SiLU (matches llama.cpp precision). Copies FP16
            // input to xBC_out first to avoid aliasing (conv_f32 writes FP32 back into
            // ssm_proj_buf_, which overlaps xBC_in). Copies n rows, not one: at
            // batched decode each sequence has one row, and copying a single row left
            // other sequences reading stale buffer contents (coherent output for seq 0, garbage for the
            // rest).
            if (n > 1)
                device_copy_async(xBC_out.data, xBC_in.data,
                                  static_cast<size_t>(n) * conv_channels * dtype_size(compute_dtype_), stream);
            // Batched decode: ssm_n_seq sequences, one token each, each with
            // its own conv state. Falls through to the single-sequence call
            // when the step carries one sequence.
            if (state.ssm_seq_slots && state.ssm_n_seq > 1) {
                ssm_conv1d_decode_f32_silu_batched(
                    state.ssm_state->conv_state(0, ssm_idx), state.ssm_seq_slots,
                    static_cast<int64_t>(state.ssm_state->slot_stride_bytes() / sizeof(float)),
                    static_cast<const half*>(xBC_out.data), ly.ssm_conv1d_w, ly.ssm_conv1d_b, conv_f32,
                    state.ssm_n_seq, conv_channels, conv_kernel, stream);
            } else {
                ssm_conv1d_decode_f32_silu(conv_st, n == 1 ? xBC_in : xBC_out, ly.ssm_conv1d_w, ly.ssm_conv1d_b,
                                           conv_f32, conv_kernel, stream);
            }
        }
    } else {
        // Fallback: copy input to output + SiLU + FP32 conversion
        IMP_CUDA_CHECK_LOG(
            cudaMemcpyAsync(xBC_out.data, xBC_in.data,
                            static_cast<size_t>(n) * conv_channels * dtype_size(compute_dtype_),
                            cudaMemcpyDeviceToDevice, stream));
        silu_inplace(xBC_out, stream);
        int64_t total = static_cast<int64_t>(n) * conv_channels;
        int threads = 256;
        int blocks = static_cast<int>((total + threads - 1) / threads);
        fp16_to_fp32_kernel<<<blocks, threads, 0, stream>>>(static_cast<const half*>(xBC_out.data), conv_f32,
                                                            total);
        IMP_CUDA_CHECK_LAUNCH();
    }

    // Per-element dump: post-conv1d post-SiLU FP32 scan input.
    // Compare to llama's `conv_output_silu-{layer}` tensor.
    {
        int64_t cf_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(conv_channels)};
        Tensor conv_f32_t(conv_f32, QType::F32, 2, cf_shape, true);
        dump_tensor_npy("gdn_conv_f32", conv_f32_t, stream, layer, cur_decode_step_);
    }

    // 5. Run delta rule scan
    Tensor y_buf = view_tokens(ssm_y_buf_, n);

    void* h_st = (state.ssm_state && ssm_idx >= 0) ? state.ssm_state->h_state(state.ssm_seq_id, ssm_idx)
                                                   : nullptr;
    void* h_snap = (state.spec_snap_slab && state.ssm_state && ssm_idx >= 0)
                       ? state.ssm_state->h_state_in(state.spec_snap_slab, ssm_idx)
                       : nullptr;

    // Gate projection — computed before scan, used after in RMSNormGated.
    // Fused-input path: the gate slice is already in gdn_fused_proj_buf_ from
    // the single up-front GEMV, no dispatch needed.
    int64_t gate_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(inner)};
    Tensor gate_out;
    if (fused_input) {
        size_t es_loc = dtype_size(compute_dtype_);
        char* gate_ptr = static_cast<char*>(gdn_fused_proj_buf_.data) +
                         (static_cast<size_t>(packed_conv_channels) * es_loc);
        gate_out = Tensor(gate_ptr, compute_dtype_, 2, gate_shape, true);
    } else {
        gate_out = Tensor(ssm_z_buf_.data, compute_dtype_, 2, gate_shape, true);
        // Pair path already produced it in step 2 (one launch with ssm_in).
        if (!gate_paired) {
            // ssm_in already quantized the same normed input into the activation
            // scratch with no GEMM dispatches in between, so mark it shared (the
            // dispatch verifies against its scratch tag before skipping).
            GemmContext gate_ctx = q8_reuse_ctx;
            if (n > 1 && prefill_routes_nvfp4_sfatom_(ly.ssm_in_id, n, ctx.mode) &&
                prefill_routes_nvfp4_sfatom_(ly.gdn_gate_id, n, ctx.mode))
                gate_ctx = ctx.with_act_quant_hint(no.data, n, static_cast<int>(no.shape[1]));
            gemm_via_handle_(ly.gdn_gate_id, no, gate_out, gate_ctx);
        }
    }
    lora_on_(layer, LoraProj::GDN_Z, no.data, gate_out.data, n, stream);

    if (h_st) {
        size_t es = dtype_size(compute_dtype_);

        // Compute alpha/beta projections from norm_out (input to this layer)
        Tensor alpha_proj_out, beta_proj_out;
        {
            int64_t ab_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(n_heads)};

            if (fused_input) {
                // Step 2: alpha and beta slices are at the tail of the fused
                // GEMV output. No dispatch, no copies.
                char* alpha_ptr = static_cast<char*>(gdn_fused_proj_buf_.data) +
                                  (static_cast<size_t>(packed_conv_channels + packed_inner) * es);
                char* beta_ptr = alpha_ptr + (static_cast<size_t>(packed_n_heads) * es);
                alpha_proj_out = Tensor(alpha_ptr, compute_dtype_, 2, ab_shape, true);
                beta_proj_out = Tensor(beta_ptr, compute_dtype_, 2, ab_shape, true);
            } else if (gdn_ab_pack_m1(ly, n, m1_fused_input)) {
                // Step 1: alpha+beta-only fusion. One GEMV against [2*n_heads,
                // d_model] produces [α | β] contiguous in ssm_dt_buf_.
                int64_t ab2_shape[2] = {1, static_cast<int64_t>(2 * n_heads)};
                Tensor ab_packed_out(ssm_dt_buf_.data, compute_dtype_, 2, ab2_shape, true);
                alpha_proj_out = Tensor(ssm_dt_buf_.data, compute_dtype_, 2, ab_shape, true);
                beta_proj_out = Tensor(static_cast<char*>(ssm_dt_buf_.data) + (n_heads * es), compute_dtype_,
                                       2, ab_shape, true);
                gemm_via_handle_(ly.gdn_alpha_beta_packed_id, no, ab_packed_out, ctx);
            } else {
                // 4-call fallback: ssm_dt_buf_ for alpha, +offset for beta. Batched decode
                // and prefill run both in one narrow FP16 launch first (alpha/beta narrow GEMM,
                // alpha/beta prefill); the two calls remain for every shape/tier declined.
                alpha_proj_out = Tensor(ssm_dt_buf_.data, compute_dtype_, 2, ab_shape, true);
                char* beta_ptr = static_cast<char*>(ssm_dt_buf_.data) + exec_gdn_beta_offset(n, n_heads, es);
                beta_proj_out = Tensor(beta_ptr, compute_dtype_, 2, ab_shape, true);
                // m1_fused_input / kGdnDp4aAb: step 2 already wrote both into this layout.
                if (!m1_fused_input && (dp4a_done & kGdnDp4aAb) == 0 &&
                    !try_gdn_alpha_beta_narrow_(ly.gdn_alpha_id, ly.gdn_beta_id, no, alpha_proj_out,
                                                beta_proj_out, stream)) {
                    gemm_via_handle_(ly.gdn_alpha_id, no, alpha_proj_out, q8_reuse_ctx);
                    gemm_via_handle_(ly.gdn_beta_id, no, beta_proj_out, q8_reuse_ctx);
                }
            }
            // LoRA on the raw projections: in_proj_a is the decay (alpha), in_proj_b the rate (beta).
            lora_on_(layer, LoraProj::GDN_A, no.data, alpha_proj_out.data, n, stream);
            lora_on_(layer, LoraProj::GDN_B, no.data, beta_proj_out.data, n, stream);
            // Per-element dump: pre-softplus alpha and pre-sigmoid beta projections.
            // Compare to llama's `alpha-{layer}` and `beta-{layer}`.
            dump_tensor_npy("gdn_alpha", alpha_proj_out, stream, layer, cur_decode_step_);
            dump_tensor_npy("gdn_beta", beta_proj_out, stream, layer, cur_decode_step_);
        }

        // Multi-token delta rule scan: default is the fused kernel with
        // register-cached state (n*32 fewer launches, far less state traffic).
        // gdn.ref_kernel: reference kernel with shared-memory state, no fusion
        // (use when debugging new architectures to isolate fused-kernel bugs).
        const bool use_ref = gdn_section(dispatch_policy()).ref_kernel;
        // BF16 recurrent state (gdn.state_bf16): only the fused scan has a
        // BF16-state kernel — the chunkwise route stays FP32-only, so a BF16
        // pool drops it here (the init resolver already refused ref_kernel).
        const bool state_bf16 = (state.ssm_state && state.ssm_state->h_dtype() == QType::BF16);
        const bool use_chunkwise = gdn_section(dispatch_policy()).chunkwise_scan && !use_ref && !state_bf16;
        // Ragged prefill only exists for the fused batched scan (half y);
        // the ref route has no ragged entry and the engine's
        // assembly gate refuses those configs — defense in depth here.
        if (state.ragged_prefill() && use_ref)
            throw std::runtime_error("run_gdn: ragged prefill incompatible with gdn.ref_kernel");
        // Same for the grouped verify chunk: only the fused batched scan has
        // the per-sequence slot form (the engine's route gate refuses these
        // configs before staging; this is the in-executor check).
        if (state.ssm_grouped_chunk() && use_ref)
            throw std::runtime_error("run_gdn: grouped verify chunk incompatible with gdn.ref_kernel");
        if (use_ref) {
            const int gl = cfg.gdn_grouped_head_layout ? 1 : 0;
            gdn_scan_reference_f32({.conv_f32 = conv_f32,
                                    .conv_channels = conv_channels,
                                    .alpha = static_cast<const half*>(alpha_proj_out.data),
                                    .beta = static_cast<const half*>(beta_proj_out.data),
                                    .A_log = static_cast<const float*>(ly.ssm_a.data),
                                    .dt_bias = static_cast<const float*>(ly.ssm_dt_b.data),
                                    .h_state = static_cast<float*>(h_st),
                                    .y = static_cast<half*>(y_buf.data),
                                    .n_tokens = n,
                                    .n_heads = n_heads,
                                    .head_dim_ssm = head_dim_ssm,
                                    .state_size = ssize,
                                    .n_groups = n_groups,
                                    .stream = stream,
                                    .grouped_layout = gl,
                                    .d_real_n = state.d_chunk_len});
        } else if ((state.ssm_seq_slots && state.ssm_n_seq > 1) || state.ssm_grouped_chunk()) {
            // Batched over independent sequences. Two callers: batched decode (n rows
            // = n sequences, one token each) and ragged cross-sequence prefill (rows =
            // concatenated sequence chunks, seq_offsets carries prefix sums,
            // n_tokens ignored per the gdn.h ragged contract). Grouped verify chunk:
            // ssm_n_seq candidates of ssm_seq_tokens rows, uniform seq*n_tokens rebase,
            // committed row bounded by d_chunk_len per group, snapshot from group 0.
            // The chunkwise path (single-sequence prefill only) does not apply to either.
            const int gl = cfg.gdn_grouped_head_layout ? 1 : 0;
            const bool ragged = state.ragged_prefill();
            const bool grouped = state.ssm_grouped_chunk();
            const int* row_offs = ragged ? state.seq_offsets : nullptr;
            if (ragged && !state.seq_offsets)
                throw std::runtime_error("run_gdn: ragged prefill without device seq_offsets");
            const int scan_n_tokens = grouped ? state.ssm_seq_tokens : 1;  // ignored when row_offs != nullptr
            const int* real_n = grouped ? state.d_chunk_len : nullptr;
            // Factor rows: this layer's slice of the [layer][row][head] buffer, written only on a grouped
            // verify chunk.
            const int64_t fac_off = state.ssm_fac_layer_stride * static_cast<int64_t>(ssm_idx);
            float* const fac_out = (grouped && state.ssm_fac_out) ? state.ssm_fac_out + fac_off : nullptr;
            // Batched verify: per-group snapshot slots (ssm_snap_slots) replace
            // the group-0 slab; d_snap_n still names the row.
            const bool per_group_snap = grouped && state.ssm_out_slots && state.ssm_snap_slots;
            void* snap = (grouped && !per_group_snap) ? h_snap : nullptr;
            const int* snap_n = (snap || per_group_snap) ? state.d_snap_n : nullptr;
            // Ragged prefill on the chunk-parallel scan runs one member at a time
            // (gdn.chunkpar_scan): the fused batched kernel walks every token of every
            // member serially on n_heads x n_seq CTAs. Riders share one batched decode launch.
            bool ragged_split = false;
            if (ragged && !grouped && gdn_section(dispatch_policy()).chunkpar_scan) {
                GdnRaggedScanIo io;
                io.conv_f32 = conv_f32;
                io.conv_channels = conv_channels;
                io.alpha = static_cast<const half*>(alpha_proj_out.data);
                io.beta = static_cast<const half*>(beta_proj_out.data);
                io.A_log = static_cast<const float*>(ly.ssm_a.data);
                io.dt_bias = static_cast<const float*>(ly.ssm_dt_b.data);
                io.y = static_cast<half*>(y_buf.data);
                io.n_heads = n_heads;
                io.head_dim = head_dim_ssm;
                io.state_size = ssize;
                io.n_groups = n_groups;
                io.grouped_layout = gl;
                io.chunkpar_ws = static_cast<float*>(gdn_ws_.chunkpar.get());
                io.chunkpar_bytes = gdn_ws_.chunkpar_bytes;
                io.chunkpar_strip = imp::cfg::kGdnChunkparStrip;
                ragged_split = gdn_ragged_scan_split(gdn_ragged_rows(state), *state.ssm_state, ssm_idx, io,
                                                     stream);
            }
            auto scan = [&](const int* rows_n, void* snap_p, const int* snap_p_n, const int* outs,
                            const int* snaps) {
                // tag: a null StateT* picking the state element type (float or BF16).
                auto args = [&](auto* tag) {
                    using S = std::remove_pointer_t<decltype(tag)>;
                    return GdnScanBatchedArgs<S>{.conv_f32 = conv_f32,
                                                 .conv_channels = conv_channels,
                                                 .alpha = static_cast<const half*>(alpha_proj_out.data),
                                                 .beta = static_cast<const half*>(beta_proj_out.data),
                                                 .A_log = static_cast<const float*>(ly.ssm_a.data),
                                                 .dt_bias = static_cast<const float*>(ly.ssm_dt_b.data),
                                                 .h_state_pool = static_cast<S*>(
                                                     state.ssm_state->h_state(0, ssm_idx)),
                                                 .seq_slots = state.ssm_seq_slots,
                                                 .h_state_seq_stride = static_cast<int64_t>(
                                                     state.ssm_state->slot_stride_bytes() / sizeof(S)),
                                                 .y = static_cast<half*>(y_buf.data),
                                                 .n_seq = state.ssm_n_seq,
                                                 .n_tokens = scan_n_tokens,
                                                 .n_heads = n_heads,
                                                 .head_dim_ssm = head_dim_ssm,
                                                 .state_size = ssize,
                                                 .n_groups = n_groups,
                                                 .stream = stream,
                                                 .grouped_layout = gl,
                                                 .d_real_n = rows_n,
                                                 .seq_row_offsets = row_offs,
                                                 .h_snap = static_cast<S*>(snap_p),
                                                 .d_snap_n = snap_p_n,
                                                 .out_slots = outs,
                                                 .snap_slots = snaps,
                                                 .fac_out = fac_out,
                                                 .fac_stride = state.ssm_fac_stride};
                };
                if (state_bf16)
                    gdn_scan_fused_bf16_batched(args(static_cast<__nv_bfloat16*>(nullptr)));
                else
                    gdn_scan_fused_f32_batched(args(static_cast<float*>(nullptr)));
            };
            if (!ragged_split)
                scan(real_n, snap, snap_n, grouped ? state.ssm_out_slots : nullptr,
                     grouped ? state.ssm_snap_slots : nullptr);
        } else {
            const int gl = cfg.gdn_grouped_head_layout ? 1 : 0;
            // Chunk-parallel prefill scan (gdn.chunkpar_scan): per-chunk WY factors on
            // grid (chunks x heads) plus a cheap sequential state pass, instead of 32
            // CTAs walking every token. Single-sequence prefill only (n>=128); padded
            // verify chunks and short inputs stay on the routes below. Works for both state dtypes.
            const bool use_chunkpar = gdn_section(dispatch_policy()).chunkpar_scan && !use_ref && n >= 128 &&
                                      state.d_chunk_len == nullptr && gdn_ws_.chunkpar.get() != nullptr &&
                                      head_dim_ssm == 128 && ssize == 128 && h_snap == nullptr;
            // The fields every route below passes; StateT follows the state pointer (FP32 or BF16 state).
            auto scan_args = [&](auto* h_state, auto* snap) {
                return GdnScanArgs<std::remove_pointer_t<decltype(h_state)>>{
                    .conv_f32 = conv_f32,
                    .conv_channels = conv_channels,
                    .alpha = static_cast<const half*>(alpha_proj_out.data),
                    .beta = static_cast<const half*>(beta_proj_out.data),
                    .A_log = static_cast<const float*>(ly.ssm_a.data),
                    .dt_bias = static_cast<const float*>(ly.ssm_dt_b.data),
                    .h_state = h_state,
                    .y = static_cast<half*>(y_buf.data),
                    .n_tokens = n,
                    .n_heads = n_heads,
                    .head_dim_ssm = head_dim_ssm,
                    .state_size = ssize,
                    .n_groups = n_groups,
                    .stream = stream,
                    .grouped_layout = gl,
                    .d_real_n = state.d_chunk_len,
                    .h_snap = snap,
                    .d_snap_n = h_snap ? state.d_snap_n : nullptr,
                    .snap2_off = state.spec_snap2_off};
            };
            auto chunkpar_args = [&](auto* h_state) {
                return GdnChunkparArgs<std::remove_pointer_t<decltype(h_state)>>{
                    .conv_f32 = conv_f32,
                    .conv_channels = conv_channels,
                    .alpha = static_cast<const half*>(alpha_proj_out.data),
                    .beta = static_cast<const half*>(beta_proj_out.data),
                    .A_log = static_cast<const float*>(ly.ssm_a.data),
                    .dt_bias = static_cast<const float*>(ly.ssm_dt_b.data),
                    .h_state = h_state,
                    .y = static_cast<half*>(y_buf.data),
                    .n_tokens = n,
                    .n_heads = n_heads,
                    .head_dim_ssm = head_dim_ssm,
                    .state_size = ssize,
                    .n_groups = n_groups,
                    .stream = stream,
                    .grouped_layout = gl,
                    .ws = static_cast<float*>(gdn_ws_.chunkpar.get()),
                    .ws_bytes = gdn_ws_.chunkpar_bytes,
                    .strip_chunks = imp::cfg::kGdnChunkparStrip};
            };
            if (use_chunkpar) {
                if (state_bf16)
                    gdn_scan_chunkpar_bf16(chunkpar_args(static_cast<__nv_bfloat16*>(h_st)));
                else
                    gdn_scan_chunkpar_f32(chunkpar_args(static_cast<float*>(h_st)));
            } else if (use_chunkwise) {
                gdn_scan_chunkwise_f32(scan_args(static_cast<float*>(h_st), static_cast<float*>(h_snap)),
                                       /*chunk_size=*/64);
            } else if (state_bf16) {
                gdn_scan_fused_bf16(
                    scan_args(static_cast<__nv_bfloat16*>(h_st), static_cast<__nv_bfloat16*>(h_snap)));
            } else {
                // The verify snapshot (h_snap) goes to every default-path scan: without it a
                // matched==0 verify adopted an unwritten slab.
                gdn_scan_fused_f32(scan_args(static_cast<float*>(h_st), static_cast<float*>(h_snap)));
            }
        }
    }

    debug_tensor_stats("gdn_after_scan_y", y_buf, stream);
    debug_tensor_stats("gdn_gate_out", gate_out, stream);

    // Per-element dump of the raw scan output (FP16), pre-rmsnorm_gated_silu.
    // Compare against llama's attn_output-{layer}.
    dump_tensor_npy("gdn_y_post_scan", y_buf, stream, layer, cur_decode_step_);

    // Fused RMSNormGated + SiLU: y = rmsnorm(y)*silu(gate), one kernel launch
    // for all tokens x heads (replaces n*32*2 launches).
    gdn_rmsnorm_gated_silu(static_cast<half*>(y_buf.data), static_cast<const half*>(gate_out.data),
                           static_cast<const half*>(ly.ssm_norm_w.data), eps, n, n_heads, head_dim_ssm,
                           stream, cfg.gdn_gate_sigmoid);

    // Per-element dump: post-rmsnorm-gated scan output (FP16), pre-ssm_out GEMM.
    // Compare to llama's final_output tensor before build_lora_mm(ssm_out, ...).
    dump_tensor_npy("gdn_y_post_norm", y_buf, stream, layer, cur_decode_step_);

    // ssm_out projection [n,inner]->[n,d_model] + residual.
    Tensor out_buf = view_tokens(ssm_out_buf_, n);
    if (gdn_out_residual_m1_ok_(ly, n, h, ctx.mode) && !dump_hidden_dir()) {
        // M=1: h = out_proj(y) + h in the GEMV epilogue; the residual save above was skipped
        // under the same gate.
        gdn_out_residual_m1_(layer, ly, y_buf, h, stream);
    } else {
        gemm_via_handle_(ly.ssm_out_id, y_buf, out_buf, ctx);
        // The M=1 residual epilogue above declines under an adapter.
        lora_on_(layer, LoraProj::GDN_OUT, y_buf.data, out_buf.data, n, stream);
        // Per-element dump: linear_attn_out post-ssm_out GEMM, pre-residual.
        // Compare to llama's `linear_attn_out-{layer}` from eval-callback.
        dump_tensor_npy("gdn_linear_attn_out", out_buf, stream, layer, cur_decode_step_);
        elementwise_add(out_buf, r, stream);
        device_copy_async(h.data, out_buf.data, h.nbytes(), stream);
    }
}

}  // namespace imp
