#pragma once
// forward_logits diagnostics (executor_forward_diag.cpp): input/layer debug dumps, the GDN state
// dump, the sparse key min/max update and the diagnostics.profile timer. Host-side phases only.

#include "core/cuda_raii.h"

#include <cuda_runtime.h>
#include <vector>

namespace imp {

class GraphExecutor;
struct DispatchPolicy;
struct InferenceState;
struct Tensor;

namespace forward_diag {

// ---- Optional per-component profiling (diagnostics.profile config flag, was IMP_PROFILE env) ----
// Profiling disables CUDA graph capture (they are incompatible).
// Use the diagnostics.profile config flag (was IMP_PROFILE env) for diagnostic runs only.
// CudaEvent members: destroyed on every return path.
struct ForwardProfile {
    CudaEvent ev_start, ev_emb, ev_lm;
    std::vector<CudaEvent> ev_attn, ev_ffn;
    int profile_idx = 0;
    bool active = false;

    void begin(const DispatchPolicy& dp, int n_layers, cudaStream_t stream);
    void emb_done(cudaStream_t stream);
    void attn_done(int i, cudaStream_t stream);
    void ffn_done(int i, cudaStream_t stream);
    void report(int n_layers, cudaStream_t stream);
};

void debug_dump_inputs(const InferenceState& state, int n, int decode_step);
void dump_embedding_bin(const DispatchPolicy& dp, const Tensor& h, int n, int d_model, int decode_step,
                        cudaStream_t stream);
void debug_after_mixer(const GraphExecutor& ex, int i, int n, int decode_step, bool gdn, bool ssm, bool attn,
                       cudaStream_t stream);
void debug_after_ffn(const GraphExecutor& ex, int i, int n, int decode_step, bool moe, bool dense_ffn,
                     int d_model, cudaStream_t stream);
void debug_layer_out_scale(const GraphExecutor& ex, const Tensor& scale, int i, int n, int decode_step,
                           cudaStream_t stream);
void update_sparse_key_minmax(const InferenceState& state, cudaStream_t stream);
void dump_gdn_state(const DispatchPolicy& dp, const InferenceState& state, int n, cudaStream_t stream);

}  // namespace forward_diag
}  // namespace imp
