#pragma once

// Verify-chunk InferenceState binders (spec_verify_capture.cpp), called by SpecVerifyDriver::bind_.

#include "exec/attention/decode_attn_plan.h"
#include "runtime/spec/spec_verify_driver.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace imp {

class KVCache;
class Model;
struct InferenceState;
struct SpecVerifyBuffers;  // spec/spec_verifier.h

// Device pointers the verify forward reads (staged by upload_chunk).
struct VerifyDevPtrs {
    int32_t* tokens;
    int* positions;
    int* block_table;
    int* block_table_swa;  // nullptr without an SWA table
    int* context_len;
    int* past_len;
    int* chunk_len;
};

// false + "<tag>: <op> failed: ..." at ERROR.
[[nodiscard]] bool spec_cuda_ok(const char* tag, cudaError_t err, const char* op);
[[nodiscard]] bool decode_attn_route_ok(const Model& model, bool hybrid, bool swa_sizing);
// Draft-tree rows (speculative.dspark_tree): the dense route on an FP16 cache of a served shape.
[[nodiscard]] bool tree_route_ok(const EngineServices& svc);
[[nodiscard]] bool attn_rows_route_ok(const Model& model, bool decode_attn_route, bool mc_on,
                                      bool swa_sizing);
void fill_verify_state(InferenceState& state, const SpecVerifyDriver::Chunk& ch, KVCache* kv,
                       const VerifyDevPtrs& d, bool skip_lm_head, int ctx_tier);
void bind_decode_attn_route(InferenceState& state, const SpecVerifyDriver::Chunk& ch,
                            const std::vector<int>& block_table, SpecVerifyBuffers& vb, int ctx_tier,
                            cudaStream_t stream, bool attn_only, const DecodeAttnPlan& step_plan);

}  // namespace imp
