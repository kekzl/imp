#pragma once
// LM-head execution for GraphExecutor::forward_logits (lm_head_exec.cpp, host C++, 0 kernel launches):
// ragged last-row compaction and the Mxfp4Gemv / Fp8Cache / Nvfp4 / Dp4a route bodies. The route
// itself is lm_head_route() (exec/lm_head_route.h); FP8 head and route Handle stay in forward_logits.

#include "exec/lm_head_route.h"

#include <cuda_runtime.h>

#include <functional>

namespace imp {

class GraphExecutor;
class Model;
class WeightRegistry;
struct DispatchPolicy;
struct ExecServices;
struct GemmMode;
struct InferenceState;
struct QuantScratch;
struct Tensor;
struct WeightHandle;

namespace lm_head_exec {

// What every LM-head route body reads.
struct LmHeadArgs {
    const DispatchPolicy& dp;
    const Model& model;
    const WeightHandle* lm_h;
    QuantScratch& qs;
    float norm_w_off;
    cudaStream_t stream;
    const ExecServices& svc;  // block_norm_view: route Nvfp4's stamp-carrying view of norm_out
    const Tensor& norm_out;   // GraphExecutor::norm_out_; row views via svc.view_tokens(norm_out, rows)
};

// Registry handle for the LM head; nullptr without out_proj.
const WeightHandle* lm_head_handle(const Model& model, const WeightRegistry& registry);
// L2 evict-on-touch window over output_proj (QW3, #604).
void stream_lm_head_through_l2(const Model& model, cudaStream_t stream);
// Ragged prefill: each sequence's last row to [0, n_sequences) of hidden, n = n_sequences. true = ragged.
[[nodiscard]] bool compact_ragged_lm_rows(const InferenceState& state, const Tensor& hidden, int d_model,
                                          int& n, cudaStream_t stream);
// A non-ragged prefill: only the last row goes through the LM head.
[[nodiscard]] bool lm_head_last_row_only(const InferenceState& state, bool ragged_lm);
// InferenceState::lm_head_argmax_only: the step's device bans and stop mask on a [vocab] row, for
// GemmRouter::lm_head_fp8_'s screened head. Empty otherwise (the full head runs).
[[nodiscard]] std::function<void(float*)> argmax_bans(const InferenceState& state, int vocab,
                                                      cudaStream_t stream);

// Prefill last row after the FP8 head declined: cached, Nvfp4 or Dp4a route; false = generic head.
[[nodiscard]] bool lm_head_quant_last_row(GraphExecutor& ex, const LmHeadArgs& a, LmHeadRoute route,
                                          const Tensor& h_last, Tensor& lg, const GemmMode& mode);
// Decode rows after the FP8 head declined: cached, Nvfp4 or Dp4a route; false = generic head.
[[nodiscard]] bool lm_head_quant_rows(GraphExecutor& ex, const LmHeadArgs& a, LmHeadRoute route,
                                      const Tensor& h_final, Tensor& lg, int n, const GemmMode& mode,
                                      bool lm_head_sfatom_ready);

}  // namespace lm_head_exec
}  // namespace imp
