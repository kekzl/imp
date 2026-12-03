#include "compute/layernorm.h"
#include "compute/shortconv.h"
#include "core/cuda_errors.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "exec/activation_calibrator.h"
#include "exec/gemm/gemm_router.h"
#include "exec/recurrent/recurrent_mixer.h"
#include "exec/weight_handle.h"
#include "model/model.h"
#include "exec/executor_kernels.h"
#include "exec/gemm_context.h"

#include <stdexcept>

namespace imp {

void RecurrentMixer::run_ssm_layer_(int layer, const InferenceState& state, cudaStream_t stream) {
    if (svc_.model->config().ssm_short_conv)
        run_shortconv(layer, state, stream);
    else
        run_ssm(layer, state, stream);
}

// LFM2 short-conv layer: h += out_proj(C * conv3(B * x)) with [B | C | x] = in_proj(rmsnorm(h)).
// The conv window lives in the SSM pool (inner = hidden, kernel = conv_L_cache).
void RecurrentMixer::run_shortconv(int layer, const InferenceState& state, cudaStream_t stream) {
    if (state.ragged_prefill())
        throw std::runtime_error("run_shortconv: ragged cross-sequence prefill is not supported on LFM2");
    const auto& cfg = svc_.model->config();
    const auto& ly = svc_.model->layer(layer);
    const int n = state.n_tokens;
    const int hidden = cfg.ssm_inner_size;
    Tensor h = svc_.view_tokens(svc_.hidden, n);
    Tensor r = svc_.view_tokens(svc_.residual, n);
    Tensor no = svc_.block_norm_view(n);

    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(r.data, h.data, h.nbytes(), cudaMemcpyDeviceToDevice, stream));
    auto ctx = gemm_.gemm_ctx_(stream);
    gemm_.rmsnorm_for_smallm_(h, ly.attn_norm, no, ly.ssm_in_id, n, cfg.rms_norm_eps, ctx.mode, stream,
                              svc_.norm_w_off);
    Tensor bcx = svc_.view_tokens(svc_.ssm_proj_buf, n);  // [n, 3 * hidden]
    gemm_.gemm_via_handle_(ly.ssm_in_id, no, bcx, ctx);

    const int ssm_idx = svc_.ssm_layer_map[layer];
    if (!state.ssm_state || ssm_idx < 0)
        throw std::runtime_error("run_shortconv: no conv window for this layer");
    Tensor y = svc_.view_tokens(svc_.ssm_y_buf, n);  // [n, hidden]
    const bool batched = state.ssm_seq_slots != nullptr && !state.is_prefill;
    static LogOnce logged_batched;
    if (batched && logged_batched.first()) {
        IMP_LOG_INFO("shortconv: batched decode over %d sequences (slot table)", n);
    }
    void* win = batched ? state.ssm_state->conv_state(0, ssm_idx)
                        : state.ssm_state->conv_state(state.ssm_seq_id, ssm_idx);
    shortconv_forward(win, batched ? state.ssm_seq_slots : nullptr,
                      static_cast<int64_t>(state.ssm_state->slot_stride_bytes()),
                      static_cast<const half*>(bcx.data), static_cast<const half*>(ly.ssm_conv1d_w.data),
                      static_cast<half*>(y.data), batched ? n : 1, batched ? 1 : n, hidden,
                      cfg.ssm_conv_kernel, stream);

    Tensor out_buf = svc_.view_tokens(svc_.ssm_out_buf, n);
    gemm_.gemm_via_handle_(ly.ssm_out_id, y, out_buf, ctx);
    elementwise_add(out_buf, r, stream);
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(h.data, out_buf.data, h.nbytes(), cudaMemcpyDeviceToDevice, stream));
}

}  // namespace imp
