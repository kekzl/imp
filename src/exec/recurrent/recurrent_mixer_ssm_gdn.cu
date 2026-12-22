#include "core/dispatch_policy_fwd.h"
#include "core/config/gdn.h"
#include "exec/activation_calibrator.h"
#include "exec/gemm/gemm_router.h"
#include "exec/gemm/norm_fold.h"
#include "exec/recurrent/recurrent_mixer_gdn_pass.h"
#include "exec/steering/exec_steering.h"
#include "exec/weight_handle.h"
#include "lora/lora_adapter.h"
#include "model/model.h"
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
#include "core/log_once.h"
#include "core/logging.h"
#include "core/pdl.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <stdexcept>
#include <type_traits>

namespace imp {

// Gated DeltaNet (GDN) layer forward: same pipeline as Mamba2 SSM but with
// delta-rule scan and separate gating. Pipeline: ssm_in(attn_qkv) ->
// conv1d -> SiLU -> split(x/B/C) -> delta_rule_scan -> gate(SiLU) -> group_norm -> ssm_out -> residual.

// The alpha|beta pack GEMV serves M=1 unless the fused input GEMV already wrote both projections.
static bool gdn_ab_pack_m1(const TransformerLayer& ly, int n, bool m1_fused_input) {
    return n == 1 && ly.gdn_alpha_beta_packed.data && !m1_fused_input;
}

void RecurrentMixer::run_gdn(int layer, const InferenceState& state, cudaStream_t stream) {
    // Padded verify chunk (#847): state.d_chunk_len carries the real chunk
    // length on device. conv1d and the delta-rule scan commit conv tail +
    // h_state at the real last row; pad rows only produce their (causally discarded) y values. Same contract
    // as run_ssm.
    GdnLayerPass pass{*this, layer, state, stream};
    pass.run();
}

// Phases in the historical statement order: input projection -> conv1d -> gate -> alpha/beta + scan -> out.
void GdnLayerPass::run() {
    resolve();
    if (state.prefill_snap_slab != nullptr &&
        (!state.is_prefill || state.ragged_prefill() || state.ssm_grouped_chunk() ||
         state.d_chunk_len != nullptr || state.ssm_n_seq > 1))
        throw std::runtime_error(
            "run_gdn: the in-pass prefix snapshot needs a single-sequence eager prefill chunk");
    input_projection();
    conv1d();

    // Per-element dump: post-conv1d post-SiLU FP32 scan input.
    // Compare to llama's `conv_output_silu-{layer}` tensor.
    {
        int64_t cf_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(conv_channels)};
        Tensor conv_f32_t(conv_f32, QType::F32, 2, cf_shape, true);
        dump_tensor_npy("gdn_conv_f32", conv_f32_t, stream, layer, mx.svc_.cur_decode_step);
    }

    bind_scan_state();
    gate_projection();
    if (h_st) {
        alpha_beta();
        scan();
    }
    out_projection();
}

void GdnLayerPass::resolve() {
    n = mx.svc_.cur_n_tokens;
    eps = cfg.rms_norm_eps;
    inner = cfg.ssm_inner_size;
    n_groups = cfg.ssm_group_count;
    ssize = cfg.ssm_state_size;
    conv_kernel = cfg.ssm_conv_kernel;
    conv_channels = cfg.ssm_conv_channels();
    n_heads = cfg.ssm_dt_rank;
    head_dim_ssm = (n_heads > 0) ? inner / n_heads : 0;

    ctx = mx.gemm_.gemm_ctx_(stream);

    h = mx.svc_.view_tokens(mx.svc_.hidden, n);
    r = mx.svc_.view_tokens(mx.svc_.residual, n);
    no = mx.svc_.block_norm_view(n);
    q8_reuse_ctx = mx.gdn_q8_reuse_ctx_(layer, no, ctx);
}

void GdnLayerPass::input_projection() {
    // Save residual + RMSNorm; the M=1 out-projection with the residual in its epilogue
    // (gdn_out_residual_m1_ok_) never reads r, so skip the save there. Kernel copy, not
    // cudaMemcpyAsync: a memcpy node has no programmatic edge, cutting the PDL chain once per layer.
    // Gated residual: hc_read_ already left h in r.
    const bool skip_residual_save = mx.svc_.hc_ledger.holds_input() ||
                                    (!dump_hidden_dir() && mx.gdn_out_residual_m1_ok_(ly, n, h, ctx.mode));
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
    fused_input = (n == 1) && ly.gdn_input_packed.data && mx.svc_.gdn_fused_proj_buf.data &&
                  (!ly.gdn_input_packed.dropped_source || mx.svc_.compute_dtype == QType::F16);
    // Verify and decode rows (2..4) read the dropped pack's FP8 rows like the M=1 step: row r's bits equal
    // the step's.
    const bool verify_packed = gdn_verify_packed_rows(ly, n, ctx.mode, mx.svc_);
    // Norm fold: only the M=1 fused NVFP4 input GEMV reads a folded `no`; if it declines, the
    // norm runs right before the fallback projections.
    in_fold = mx.fold_.norm_fold_or_norm_(!fused_input && !verify_packed, h, ly.attn_norm, no, ly.ssm_in_id,
                                          n, eps, ctx.mode, stream);
    packed_conv_channels = fused_input ? ly.gdn_packed_conv_channels : 0;
    packed_inner = fused_input ? ly.gdn_packed_inner : 0;
    packed_n_heads = fused_input ? ly.gdn_packed_n_heads : 0;

    // 2. ssm_in (attn_qkv) projection → [n, conv_channels]
    //    GDN: no z-split, no dt — the full projection goes to conv1d.
    int64_t proj_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(conv_channels)};
    mx.l2pf_.join(stream);  // gdn.l2_prefetch: an earlier layer's fork, before this layer reads weights
    if (fused_input) {
        // One GEMV produces [proj | gate | alpha | beta] contiguously in
        // gdn_fused_proj_buf_; the views below take offset slices.
        int total_out = packed_conv_channels + packed_inner + (2 * packed_n_heads);
        int64_t fused_shape[2] = {1, total_out};
        Tensor fused_out(mx.svc_.gdn_fused_proj_buf.data, mx.svc_.compute_dtype, 2, fused_shape, true);
        mx.gemm_.gemm_via_handle_(ly.gdn_input_packed_id, no, fused_out, ctx);
        mx.l2pf_.fork(mx.svc_, layer, stream);
        proj = Tensor(mx.svc_.gdn_fused_proj_buf.data, mx.svc_.compute_dtype, 2, proj_shape, true);
    } else if (verify_packed) {
        proj = Tensor(gdn_verify_packed_input(ly, no, n, n_heads, inner, conv_channels, mx.svc_, mx.gemm_,
                                              ctx, stream),
                      mx.svc_.compute_dtype, 2, proj_shape, true);
        mx.l2pf_.fork(mx.svc_, layer, stream);
        dp4a_done = RecurrentMixer::kGdnM1Fused | RecurrentMixer::kGdnGateDone;
        gate_paired = true;
        m1_fused_input = true;  // alpha/beta already in the 4-call layout
    } else {
        // Original path: ssm_proj_buf_ is [max_tokens, ssm_in_dim] but we only
        // need [n, conv_channels].
        proj = Tensor(mx.svc_.ssm_proj_buf.data, mx.svc_.compute_dtype, 2, proj_shape, true);
        dp4a_done = mx.gdn_unpacked_input_(ly, h, no, proj, inner, n_heads, eps, in_fold, ctx, stream);
        gate_paired = (dp4a_done & RecurrentMixer::kGdnGateDone) != 0;
        m1_fused_input = (dp4a_done & RecurrentMixer::kGdnM1Fused) != 0;
    }
    // LoRA (in_proj_qkv) before the conv reads it. Under an adapter every arm materializes `no` (norm
    // fold off) and the dp4a / m1 fusions decline; the fused n==1 slice is one contiguous row.
    mx.steering_.lora_on_(layer, LoraProj::GDN_QKV, no.data, proj.data, n, stream);
    dump_tensor_npy("gdn_ssm_in_out", proj, stream, layer, mx.svc_.cur_decode_step);
}

// 3. Conv1d on full projection output [n, conv_channels]
void GdnLayerPass::conv1d() {
    int64_t conv_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(conv_channels)};
    xBC_in = Tensor(proj.data, mx.svc_.compute_dtype, 2, conv_shape, true);
    xBC_out = Tensor(mx.svc_.ssm_xBC_buf.data, mx.svc_.compute_dtype, 2, conv_shape, true);

    ssm_idx = mx.svc_.ssm_layer_map[layer];
    conv_st = (state.ssm_state && ssm_idx >= 0) ? state.ssm_state->conv_state(state.ssm_seq_id, ssm_idx)
                                                : nullptr;

    // conv_f32 destination for FP32 pipeline (conv+SiLU output). At n == 1 it
    // sits past the FP16 input row, so the decode conv reads proj in place
    // (no xBC copy); every tail scratch below is relative to conv_f32.
    conv_f32 = reinterpret_cast<float*>(static_cast<char*>(mx.svc_.ssm_proj_buf.data) +
                                        exec_ssm_conv_f32_offset(n, conv_channels,
                                                                 dtype_size(mx.svc_.compute_dtype),
                                                                 /*kda=*/false));

    if (conv_st) {
        if (state.ragged_prefill()) {
            // Ragged cross-sequence prefill: prompt members on the per-sequence prefill conv,
            // mixed-step riders on one batched decode conv (exec/gdn_ragged.h).
            IMP_CUDA_CHECK_LOG(
                cudaMemcpyAsync(xBC_out.data, xBC_in.data,
                                static_cast<size_t>(n) * conv_channels * dtype_size(mx.svc_.compute_dtype),
                                cudaMemcpyDeviceToDevice, stream));
            gdn_ragged_conv(gdn_ragged_rows(state), *state.ssm_state, ssm_idx, xBC_out, ly.ssm_conv1d_w,
                            ly.ssm_conv1d_b, conv_f32, conv_kernel, stream);
        } else if (state.ssm_grouped_chunk()) {
            conv1d_grouped();
        } else if (state.is_prefill) {
            conv1d_prefill();
        } else {
            conv1d_decode();
        }
    } else {
        conv1d_fallback();
    }
}

// Multi-candidate verify chunk: ssm_n_seq candidate groups of
// ssm_seq_tokens rows, group c on the conv window of slot
// ssm_seq_slots[c] (a DEVICE slot table, like the scan's), so a partial-
// accept replay can swap the winner onto the live slot without
// re-capturing the graph. d_chunk_len is the per-group real row count; the
// snapshot (state after row 0) comes from group 0 only, since every
// group's row 0 is the same committed-state token.
void GdnLayerPass::conv1d_grouped() {
    if (xBC_out.data != xBC_in.data)
        device_copy_async(xBC_out.data, xBC_in.data,
                          static_cast<size_t>(n) * conv_channels * dtype_size(mx.svc_.compute_dtype), stream);
    const int T = state.ssm_seq_tokens;
    void* conv_snap = (state.spec_snap_slab && state.ssm_state && ssm_idx >= 0)
                          ? state.ssm_state->conv_state_in(state.spec_snap_slab, ssm_idx)
                          : nullptr;
    const void* conv_prev = (conv_snap && state.spec_prev_slab)
                                ? state.ssm_state->conv_state_in(state.spec_prev_slab, ssm_idx)
                                : nullptr;
    int64_t grp_shape[2] = {static_cast<int64_t>(state.ssm_n_seq) * T, static_cast<int64_t>(conv_channels)};
    Tensor xBC_g(xBC_out.data, mx.svc_.compute_dtype, 2, grp_shape, true);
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
    void* const tap_out = state.ssm_tap_out == nullptr ? nullptr
                                                       : static_cast<char*>(state.ssm_tap_out) +
                                                             (state.ssm_tap_layer_stride * ssm_idx * 2);
    ssm_conv_tap_stash_mid(tap_out, xBC_g.data, T, conv_channels, state.d_snap_n, state.ssm_tap_levels,
                           state.ssm_n_seq, stream);
    // Bucket pad rows past the last group belong to no sequence: no conv ran
    // for them and the scan writes no y for them. Both are zeroed so the
    // (discarded) pad outputs read finite values instead of stale buffer contents.
    const int grouped_rows = state.ssm_n_seq * T;
    if (grouped_rows < n) {
        const size_t pad_rows = static_cast<size_t>(n - grouped_rows);
        IMP_CUDA_CHECK_LOG(cudaMemsetAsync(conv_f32 + (static_cast<size_t>(grouped_rows) * conv_channels), 0,
                                           pad_rows * conv_channels * sizeof(float), stream));
        IMP_CUDA_CHECK_LOG(cudaMemsetAsync(
            static_cast<char*>(mx.svc_.ssm_y_buf.data) + (static_cast<size_t>(grouped_rows) * n_heads *
                                                          head_dim_ssm * dtype_size(mx.svc_.compute_dtype)),
            0, pad_rows * n_heads * head_dim_ssm * dtype_size(mx.svc_.compute_dtype), stream));
    }
}

// Fused: conv1d + SiLU + FP32 output in one kernel (saves 2 launches).
// Copy FP16 input to xBC_out first to avoid aliasing (conv_f32 = ssm_proj_buf_ = xBC_in).
void GdnLayerPass::conv1d_prefill() {
    if (xBC_out.data != xBC_in.data)  // equal: the packed verify input already wrote it there
        IMP_CUDA_CHECK_LOG(
            cudaMemcpyAsync(xBC_out.data, xBC_in.data,
                            static_cast<size_t>(n) * conv_channels * dtype_size(mx.svc_.compute_dtype),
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
    // In-pass prefix snapshot: the window at the boundary row, read before the commit below overwrites
    // conv_st.
    if (state.prefill_snap_slab != nullptr)
        ssm_conv1d_window_at(conv_st, static_cast<const half*>(xBC_out.data), state.prefill_snap_row,
                             conv_channels, conv_kernel,
                             state.ssm_state->conv_state_in(state.prefill_snap_slab, ssm_idx), stream);
    ssm_conv1d_prefill_f32_silu(conv_st, xBC_out, ly.ssm_conv1d_w, ly.ssm_conv1d_b, conv_f32, conv_kernel,
                                stream, state.d_chunk_len, conv_prev ? conv_snap : nullptr,
                                conv_prev ? state.d_snap_n : nullptr, conv_prev, state.spec_snap2_off,
                                state.spec_snap_count);
}

// Decode: FP32 fused conv+SiLU (matches llama.cpp precision). Copies FP16
// input to xBC_out first to avoid aliasing (conv_f32 writes FP32 back into
// ssm_proj_buf_, which overlaps xBC_in). Copies n rows, not one: at
// batched decode each sequence has one row, and copying a single row left
// other sequences reading stale buffer contents (coherent output for seq 0, garbage for the
// rest).
void GdnLayerPass::conv1d_decode() {
    if (n > 1 && xBC_out.data != xBC_in.data)
        device_copy_async(xBC_out.data, xBC_in.data,
                          static_cast<size_t>(n) * conv_channels * dtype_size(mx.svc_.compute_dtype), stream);
    // Batched decode: ssm_n_seq sequences, one token each, each with
    // its own conv state. Falls through to the single-sequence call
    // when the step carries one sequence.
    if (state.ssm_seq_slots && state.ssm_n_seq > 1) {
        ssm_conv1d_decode_f32_silu_batched(state.ssm_state->conv_state(0, ssm_idx), state.ssm_seq_slots,
                                           static_cast<int64_t>(state.ssm_state->slot_stride_bytes() /
                                                                sizeof(float)),
                                           static_cast<const half*>(xBC_out.data), ly.ssm_conv1d_w,
                                           ly.ssm_conv1d_b, conv_f32, state.ssm_n_seq, conv_channels,
                                           conv_kernel, stream);
    } else {
        ssm_conv1d_decode_f32_silu(conv_st, n == 1 ? xBC_in : xBC_out, ly.ssm_conv1d_w, ly.ssm_conv1d_b,
                                   conv_f32, conv_kernel, stream);
    }
}

// Fallback: copy input to output + SiLU + FP32 conversion
void GdnLayerPass::conv1d_fallback() {
    if (xBC_out.data != xBC_in.data)
        IMP_CUDA_CHECK_LOG(
            cudaMemcpyAsync(xBC_out.data, xBC_in.data,
                            static_cast<size_t>(n) * conv_channels * dtype_size(mx.svc_.compute_dtype),
                            cudaMemcpyDeviceToDevice, stream));
    silu_inplace(xBC_out, stream);
    int64_t total = static_cast<int64_t>(n) * conv_channels;
    int threads = 256;
    int blocks = static_cast<int>((total + threads - 1) / threads);
    fp16_to_fp32_kernel<<<blocks, threads, 0, stream>>>(static_cast<const half*>(xBC_out.data), conv_f32,
                                                        total);
    IMP_CUDA_CHECK_LAUNCH();
}

// 5. Run delta rule scan
void GdnLayerPass::bind_scan_state() {
    y_buf = mx.svc_.view_tokens(mx.svc_.ssm_y_buf, n);

    h_st = (state.ssm_state && ssm_idx >= 0) ? state.ssm_state->h_state(state.ssm_seq_id, ssm_idx) : nullptr;
    h_snap = (state.spec_snap_slab && state.ssm_state && ssm_idx >= 0)
                 ? state.ssm_state->h_state_in(state.spec_snap_slab, ssm_idx)
                 : nullptr;
}

// Gate projection — computed before scan, used after in RMSNormGated.
// Fused-input path: the gate slice is already in gdn_fused_proj_buf_ from
// the single up-front GEMV, no dispatch needed.
void GdnLayerPass::gate_projection() {
    int64_t gate_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(inner)};
    if (fused_input) {
        size_t es_loc = dtype_size(mx.svc_.compute_dtype);
        char* gate_ptr = static_cast<char*>(mx.svc_.gdn_fused_proj_buf.data) +
                         (static_cast<size_t>(packed_conv_channels) * es_loc);
        gate_out = Tensor(gate_ptr, mx.svc_.compute_dtype, 2, gate_shape, true);
    } else {
        gate_out = Tensor(mx.svc_.ssm_z_buf.data, mx.svc_.compute_dtype, 2, gate_shape, true);
        // Pair path already produced it in step 2 (one launch with ssm_in).
        if (!gate_paired) {
            // ssm_in already quantized the same normed input into the activation
            // scratch with no GEMM dispatches in between, so mark it shared (the
            // dispatch verifies against its scratch tag before skipping).
            GemmContext gate_ctx = q8_reuse_ctx;
            if (n > 1 && mx.gemm_.prefill_routes_nvfp4_sfatom_(ly.ssm_in_id, n, ctx.mode) &&
                mx.gemm_.prefill_routes_nvfp4_sfatom_(ly.gdn_gate_id, n, ctx.mode))
                gate_ctx = ctx.with_act_quant_hint(no.data, n, static_cast<int>(no.shape[1]));
            mx.gemm_.gemm_via_handle_(ly.gdn_gate_id, no, gate_out, gate_ctx);
        }
    }
    mx.steering_.lora_on_(layer, LoraProj::GDN_Z, no.data, gate_out.data, n, stream);
}

// Compute alpha/beta projections from norm_out (input to this layer)
void GdnLayerPass::alpha_beta() {
    size_t es = dtype_size(mx.svc_.compute_dtype);
    int64_t ab_shape[2] = {static_cast<int64_t>(n), static_cast<int64_t>(n_heads)};

    if (fused_input) {
        // Step 2: alpha and beta slices are at the tail of the fused
        // GEMV output. No dispatch, no copies.
        char* alpha_ptr = static_cast<char*>(mx.svc_.gdn_fused_proj_buf.data) +
                          (static_cast<size_t>(packed_conv_channels + packed_inner) * es);
        char* beta_ptr = alpha_ptr + (static_cast<size_t>(packed_n_heads) * es);
        alpha_proj_out = Tensor(alpha_ptr, mx.svc_.compute_dtype, 2, ab_shape, true);
        beta_proj_out = Tensor(beta_ptr, mx.svc_.compute_dtype, 2, ab_shape, true);
    } else if (gdn_ab_pack_m1(ly, n, m1_fused_input)) {
        // Step 1: alpha+beta-only fusion. One GEMV against [2*n_heads,
        // d_model] produces [α | β] contiguous in ssm_dt_buf_.
        int64_t ab2_shape[2] = {1, static_cast<int64_t>(2 * n_heads)};
        Tensor ab_packed_out(mx.svc_.ssm_dt_buf.data, mx.svc_.compute_dtype, 2, ab2_shape, true);
        alpha_proj_out = Tensor(mx.svc_.ssm_dt_buf.data, mx.svc_.compute_dtype, 2, ab_shape, true);
        beta_proj_out = Tensor(static_cast<char*>(mx.svc_.ssm_dt_buf.data) + (n_heads * es),
                               mx.svc_.compute_dtype, 2, ab_shape, true);
        mx.gemm_.gemm_via_handle_(ly.gdn_alpha_beta_packed_id, no, ab_packed_out, ctx);
    } else {
        // 4-call fallback: ssm_dt_buf_ for alpha, +offset for beta. Batched decode
        // and prefill run both in one narrow FP16 launch first (alpha/beta narrow GEMM,
        // alpha/beta prefill); the two calls remain for every shape/tier declined.
        alpha_proj_out = Tensor(mx.svc_.ssm_dt_buf.data, mx.svc_.compute_dtype, 2, ab_shape, true);
        char* beta_ptr = static_cast<char*>(mx.svc_.ssm_dt_buf.data) + exec_gdn_beta_offset(n, n_heads, es);
        beta_proj_out = Tensor(beta_ptr, mx.svc_.compute_dtype, 2, ab_shape, true);
        // m1_fused_input / kGdnDp4aAb: step 2 already wrote both into this layout.
        if (!m1_fused_input && (dp4a_done & RecurrentMixer::kGdnDp4aAb) == 0 &&
            !mx.try_gdn_alpha_beta_narrow_(ly.gdn_alpha_id, ly.gdn_beta_id, no, alpha_proj_out, beta_proj_out,
                                           stream)) {
            mx.gemm_.gemm_via_handle_(ly.gdn_alpha_id, no, alpha_proj_out, q8_reuse_ctx);
            mx.gemm_.gemm_via_handle_(ly.gdn_beta_id, no, beta_proj_out, q8_reuse_ctx);
        }
    }
    // LoRA on the raw projections: in_proj_a is the decay (alpha), in_proj_b the rate (beta).
    mx.steering_.lora_on_(layer, LoraProj::GDN_A, no.data, alpha_proj_out.data, n, stream);
    mx.steering_.lora_on_(layer, LoraProj::GDN_B, no.data, beta_proj_out.data, n, stream);
    // Per-element dump: pre-softplus alpha and pre-sigmoid beta projections.
    // Compare to llama's `alpha-{layer}` and `beta-{layer}`.
    dump_tensor_npy("gdn_alpha", alpha_proj_out, stream, layer, mx.svc_.cur_decode_step);
    dump_tensor_npy("gdn_beta", beta_proj_out, stream, layer, mx.svc_.cur_decode_step);
}

void GdnLayerPass::scan() {
    // Multi-token delta rule scan: default is the fused kernel with
    // register-cached state (n*32 fewer launches, far less state traffic).
    // gdn.ref_kernel: reference kernel with shared-memory state, no fusion
    // (use when debugging new architectures to isolate fused-kernel bugs).
    const bool use_ref = gdn_section(mx.svc_.dispatch_policy()).ref_kernel;
    // BF16 recurrent state (gdn.state_bf16): only the fused scan has a
    // BF16-state kernel — the chunkwise route stays FP32-only, so a BF16
    // pool drops it here (the init resolver already refused ref_kernel).
    const bool state_bf16 = (state.ssm_state && state.ssm_state->h_dtype() == QType::BF16);
    const bool use_chunkwise = gdn_section(mx.svc_.dispatch_policy()).chunkwise_scan && !use_ref &&
                               !state_bf16;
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
        scan_reference();
    } else if ((state.ssm_seq_slots && state.ssm_n_seq > 1) || state.ssm_grouped_chunk()) {
        scan_batched(state_bf16);
    } else {
        scan_single(state_bf16, use_ref, use_chunkwise);
    }
}

void GdnLayerPass::scan_reference() {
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
}

// Batched over independent sequences. Two callers: batched decode (n rows
// = n sequences, one token each) and ragged cross-sequence prefill (rows =
// concatenated sequence chunks, seq_offsets carries prefix sums,
// n_tokens ignored per the gdn.h ragged contract). Grouped verify chunk:
// ssm_n_seq candidates of ssm_seq_tokens rows, uniform seq*n_tokens rebase,
// committed row bounded by d_chunk_len per group, snapshot from group 0.
// The chunkwise path (single-sequence prefill only) does not apply to either.
void GdnLayerPass::scan_batched(bool state_bf16) {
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
    if (ragged && !grouped && gdn_section(mx.svc_.dispatch_policy()).chunkpar_scan)
        ragged_split = scan_ragged_split(gl);
    if (!ragged_split)
        scan_batched_launch(state_bf16, gl, scan_n_tokens, row_offs, fac_out, real_n, snap, snap_n,
                            grouped ? state.ssm_out_slots : nullptr,
                            grouped ? state.ssm_snap_slots : nullptr);
}

bool GdnLayerPass::scan_ragged_split(int gl) {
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
    io.chunkpar_ws = static_cast<float*>(mx.svc_.gdn_ws.chunkpar.get());
    io.chunkpar_bytes = mx.svc_.gdn_ws.chunkpar_bytes;
    io.chunkpar_strip = imp::cfg::kGdnChunkparStrip;
    return gdn_ragged_scan_split(gdn_ragged_rows(state), *state.ssm_state, ssm_idx, io, stream);
}

void GdnLayerPass::scan_batched_launch(bool state_bf16, int gl, int scan_n_tokens, const int* row_offs,
                                       float* fac_out, const int* rows_n, void* snap_p, const int* snap_p_n,
                                       const int* outs, const int* snaps) {
    // tag: a null StateT* picking the state element type (float or BF16).
    auto args = [&](auto* tag) {
        using S = std::remove_pointer_t<decltype(tag)>;
        return GdnScanBatchedArgs<S>{.conv_f32 = conv_f32,
                                     .conv_channels = conv_channels,
                                     .alpha = static_cast<const half*>(alpha_proj_out.data),
                                     .beta = static_cast<const half*>(beta_proj_out.data),
                                     .A_log = static_cast<const float*>(ly.ssm_a.data),
                                     .dt_bias = static_cast<const float*>(ly.ssm_dt_b.data),
                                     .h_state_pool = static_cast<S*>(state.ssm_state->h_state(0, ssm_idx)),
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
}

void GdnLayerPass::out_projection() {
    debug_tensor_stats("gdn_after_scan_y", y_buf, stream);
    debug_tensor_stats("gdn_gate_out", gate_out, stream);

    // Per-element dump of the raw scan output (FP16), pre-rmsnorm_gated_silu.
    // Compare against llama's attn_output-{layer}.
    dump_tensor_npy("gdn_y_post_scan", y_buf, stream, layer, mx.svc_.cur_decode_step);

    // Fused RMSNormGated + SiLU: y = rmsnorm(y)*silu(gate), one kernel launch
    // for all tokens x heads (replaces n*32*2 launches).
    gdn_rmsnorm_gated_silu(static_cast<half*>(y_buf.data), static_cast<const half*>(gate_out.data),
                           static_cast<const half*>(ly.ssm_norm_w.data), eps, n, n_heads, head_dim_ssm,
                           stream, cfg.gdn_gate_sigmoid);

    // Per-element dump: post-rmsnorm-gated scan output (FP16), pre-ssm_out GEMM.
    // Compare to llama's final_output tensor before build_lora_mm(ssm_out, ...).
    dump_tensor_npy("gdn_y_post_norm", y_buf, stream, layer, mx.svc_.cur_decode_step);

    // ssm_out projection [n,inner]->[n,d_model] + residual.
    Tensor out_buf = mx.svc_.view_tokens(mx.svc_.ssm_out_buf, n);
    if (mx.gdn_out_residual_m1_ok_(ly, n, h, ctx.mode) && !dump_hidden_dir()) {
        // M=1: h = out_proj(y) + h in the GEMV epilogue; the residual save above was skipped
        // under the same gate.
        mx.gdn_out_residual_m1_(layer, ly, y_buf, h, stream);
    } else if (!dump_hidden_dir() && mx.gdn_out_residual_rows_(ly, y_buf, h, n, ctx.mode, stream)) {
        mx.gemm_.record_dense_({ly.ssm_out_id}, DensePath::GEMV_FP8_RESIDUAL);
    } else {
        mx.gemm_.gemm_via_handle_(ly.ssm_out_id, y_buf, out_buf, ctx);
        // The M=1 residual epilogue above declines under an adapter.
        mx.steering_.lora_on_(layer, LoraProj::GDN_OUT, y_buf.data, out_buf.data, n, stream);
        // Per-element dump: linear_attn_out post-ssm_out GEMM, pre-residual.
        // Compare to llama's `linear_attn_out-{layer}` from eval-callback.
        dump_tensor_npy("gdn_linear_attn_out", out_buf, stream, layer, mx.svc_.cur_decode_step);
        if (out_buf.qtype == QType::F16) {
            elementwise_add_store(out_buf, r, h, stream);  // h = out + r: the add and the copy in one launch
        } else {
            elementwise_add(out_buf, r, stream);
            device_copy_async(h.data, out_buf.data, h.nbytes(), stream);
        }
    }
}

}  // namespace imp
