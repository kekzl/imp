#pragma once

// Per-call state and phases of RecurrentMixer::run_gdn (recurrent_mixer_ssm_gdn.cu, the single-sequence
// scan in recurrent_mixer_gdn_scan.cpp). A friend, not
// members: keeps the per-call state off the component. Built on the stack once per layer
// call; no heap allocation, no virtual call.

#include "exec/recurrent/recurrent_mixer.h"
#include "model/model.h"
#include "exec/gemm_context.h"

namespace imp {

// Spec verify rows 2..kSpecVerifyA16MaxRows on a dropped (FP8-row) input pack: one pack GEMV, then the
// proj / gate / alpha / beta slices where the unpacked route writes them
// (recurrent_mixer_gdn_alpha_beta.cpp).
[[nodiscard]] bool gdn_verify_packed_rows(const TransformerLayer& ly, int n, const GemmMode& mode,
                                          const ExecServices& svc);
[[nodiscard]] void* gdn_verify_packed_input(const TransformerLayer& ly, const Tensor& no, int n, int n_heads,
                                            int inner, int conv_channels, const ExecServices& svc,
                                            GemmRouter& gemm, const GemmContext& ctx, cudaStream_t stream);

struct GdnLayerPass {
    GdnLayerPass(RecurrentMixer& m, int l, const InferenceState& s, cudaStream_t st)
        : mx(m), layer(l), state(s), stream(st) {}

    RecurrentMixer& mx;
    const int layer;
    const InferenceState& state;
    const cudaStream_t stream;
    const ModelConfig& cfg = mx.svc_.model->config();
    const TransformerLayer& ly = mx.svc_.model->layer(layer);

    // Geometry and views (resolve).
    int n = 0;
    float eps = 0.0f;
    int inner = 0;
    int n_groups = 0;
    int ssize = 0;
    int conv_kernel = 0;
    int conv_channels = 0;
    int n_heads = 0;
    int head_dim_ssm = 0;
    GemmContext ctx;
    Tensor h, r, no;
    GemmContext q8_reuse_ctx;

    // Input projection (input_projection).
    bool fused_input = false;
    NvFP4NormFoldIn in_fold{};
    int packed_conv_channels = 0;
    int packed_inner = 0;
    int packed_n_heads = 0;
    Tensor proj;
    bool gate_paired = false;
    bool m1_fused_input = false;
    int dp4a_done = 0;  // gdn_unpacked_input_ bits (kGdnDp4a*, kGdnGateDone, kGdnM1Fused)

    // Conv1d and scan state (conv1d, bind_scan_state).
    Tensor xBC_in, xBC_out;
    int ssm_idx = -1;
    void* conv_st = nullptr;
    float* conv_f32 = nullptr;
    Tensor y_buf;
    void* h_st = nullptr;
    void* h_snap = nullptr;
    Tensor gate_out;
    Tensor alpha_proj_out, beta_proj_out;

    void run();
    void resolve();
    void input_projection();
    void conv1d();
    void conv1d_grouped();
    void conv1d_prefill();
    void conv1d_decode();
    void conv1d_fallback();
    void bind_scan_state();
    void gate_projection();
    void alpha_beta();
    void scan();
    void scan_reference();
    void scan_batched(bool state_bf16);
    [[nodiscard]] bool scan_ragged_split(int gl);
    void scan_batched_launch(bool state_bf16, int gl, int scan_n_tokens, const int* row_offs, float* fac_out,
                             const int* rows_n, void* snap_p, const int* snap_p_n, const int* outs,
                             const int* snaps);
    void scan_single(bool state_bf16, bool use_ref, bool use_chunkwise);
    // Rows [row0, row0 + rows) of the chunk on the single-sequence route a pass of `rows` rows takes.
    void scan_rows(bool state_bf16, bool use_chunkwise, int row0, int rows);
    void out_projection();
};

}  // namespace imp
