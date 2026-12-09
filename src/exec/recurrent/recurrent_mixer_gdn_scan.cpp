// Single-sequence GDN scan of GdnLayerPass (recurrent_mixer_ssm_gdn.cu): chunk-parallel, chunkwise or fused
// route by row count, and the in-pass prefix snapshot that scans the rows before and after
// InferenceState::prefill_snap_row as two launches.

#include "compute/gdn.h"
#include "core/config/gdn.h"
#include "core/dispatch_policy_fwd.h"
#include "exec/executor_kernels.h"
#include "exec/recurrent/recurrent_mixer_gdn_pass.h"
#include "memory/ssm_state.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstddef>
#include <type_traits>

namespace imp {

void GdnLayerPass::scan_single(bool state_bf16, bool use_ref, bool use_chunkwise) {
    (void)use_ref;  // scan() routes the reference kernel before this
    const int row = state.prefill_snap_row;
    if (state.prefill_snap_slab == nullptr || row <= 0 || row >= n) {
        scan_rows(state_bf16, use_chunkwise, 0, n);
        return;
    }
    // In-pass prefix snapshot: the rows before and after the boundary scan as two launches, each on
    // the route a pass of that many rows takes, so the saved state is the one a prefill split at the
    // boundary stores, and the rows after it scan as a restore re-prefills them.
    scan_rows(state_bf16, use_chunkwise, 0, row);
    device_copy_async(state.ssm_state->h_state_in(state.prefill_snap_slab, ssm_idx), h_st,
                      state.ssm_state->h_bytes(), stream);
    scan_rows(state_bf16, use_chunkwise, row, n - row);
}

void GdnLayerPass::scan_rows(bool state_bf16, bool use_chunkwise, int row0, int rows) {
    const int gl = cfg.gdn_grouped_head_layout ? 1 : 0;
    const float* conv_rows = conv_f32 + (static_cast<size_t>(row0) * conv_channels);
    const half* alpha_rows = static_cast<const half*>(alpha_proj_out.data) +
                             (static_cast<size_t>(row0) * n_heads);
    const half* beta_rows = static_cast<const half*>(beta_proj_out.data) +
                            (static_cast<size_t>(row0) * n_heads);
    half* y_rows = static_cast<half*>(y_buf.data) + (static_cast<size_t>(row0) * n_heads * head_dim_ssm);
    // Chunk-parallel prefill scan (gdn.chunkpar_scan): per-chunk WY factors on
    // grid (chunks x heads) plus a cheap sequential state pass, instead of 32
    // CTAs walking every token. Single-sequence prefill only (n>=128); padded
    // verify chunks and short inputs stay on the routes below. Works for both state dtypes.
    const bool use_chunkpar = gdn_section(mx.svc_.dispatch_policy()).chunkpar_scan && rows >= 128 &&
                              state.d_chunk_len == nullptr && mx.svc_.gdn_ws.chunkpar.get() != nullptr &&
                              head_dim_ssm == 128 && ssize == 128 && h_snap == nullptr;
    // The fields every route below passes; StateT follows the state pointer (FP32 or BF16 state).
    auto scan_args = [&](auto* h_state, auto* snap) {
        return GdnScanArgs<std::remove_pointer_t<decltype(h_state)>>{
            .conv_f32 = conv_rows,
            .conv_channels = conv_channels,
            .alpha = alpha_rows,
            .beta = beta_rows,
            .A_log = static_cast<const float*>(ly.ssm_a.data),
            .dt_bias = static_cast<const float*>(ly.ssm_dt_b.data),
            .h_state = h_state,
            .y = y_rows,
            .n_tokens = rows,
            .n_heads = n_heads,
            .head_dim_ssm = head_dim_ssm,
            .state_size = ssize,
            .n_groups = n_groups,
            .stream = stream,
            .grouped_layout = gl,
            .d_real_n = state.d_chunk_len,
            .h_snap = snap,
            .d_snap_n = h_snap ? state.d_snap_n : nullptr,
            .snap2_off = state.spec_snap2_off,
            .snap_count = state.spec_snap_count};
    };
    auto chunkpar_args = [&](auto* h_state) {
        return GdnChunkparArgs<std::remove_pointer_t<decltype(h_state)>>{
            .conv_f32 = conv_rows,
            .conv_channels = conv_channels,
            .alpha = alpha_rows,
            .beta = beta_rows,
            .A_log = static_cast<const float*>(ly.ssm_a.data),
            .dt_bias = static_cast<const float*>(ly.ssm_dt_b.data),
            .h_state = h_state,
            .y = y_rows,
            .n_tokens = rows,
            .n_heads = n_heads,
            .head_dim_ssm = head_dim_ssm,
            .state_size = ssize,
            .n_groups = n_groups,
            .stream = stream,
            .grouped_layout = gl,
            .ws = static_cast<float*>(mx.svc_.gdn_ws.chunkpar.get()),
            .ws_bytes = mx.svc_.gdn_ws.chunkpar_bytes,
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

}  // namespace imp
