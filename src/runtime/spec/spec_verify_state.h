#pragma once

// Verify-chunk InferenceState binders (spec_verify_capture.cpp), called by SpecVerifyDriver::bind_.

#include "exec/attention/decode_attn_plan.h"
#include "runtime/spec/spec_verify_driver.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace imp {

class KVCache;
class KVCacheManager;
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
// The chunk rows ride paged decode attention. Window-only KV (kv_cache.swa_sizing): where the shared walk
// serves the cache, and not for multi-candidate chunks (no private window blocks).
// Longest n-gram draft: kSpecDenseKMax where a 33rd row leaves the small-M GEMMs for a dearer one; MoE,
// hybrids and streamed weights pay less per row up to kSpecSuffixKMax.
[[nodiscard]] int ngram_k_max(const EngineServices& svc);
// Drafts go on behind a difference (SuffixDraftIndex::draft_resumed). Not on MoE: Qwen3-Coder-30B-A3B decodes
// a token in 3 ms, a verify takes 30, short copied stretches lose up to 31 %.
[[nodiscard]] bool ngram_resume_ok(const EngineServices& svc);
[[nodiscard]] bool decode_attn_route_ok(const EngineServices& svc, bool mc_on);
// Draft-tree rows (speculative.dspark_tree): the dense route on an FP16 or NVFP4 cache of a served shape.
[[nodiscard]] bool tree_route_ok(const EngineServices& svc);
[[nodiscard]] bool attn_rows_route_ok(const Model& model, bool decode_attn_route, bool mc_on,
                                      bool swa_sizing);
void fill_verify_state(InferenceState& state, const SpecVerifyDriver::Chunk& ch, KVCache* kv,
                       const VerifyDevPtrs& d, bool skip_lm_head, int ctx_tier);
void bind_decode_attn_route(InferenceState& state, const SpecVerifyDriver::Chunk& ch,
                            const std::vector<int>& block_table, SpecVerifyBuffers& vb, int ctx_tier,
                            cudaStream_t stream, bool attn_only, const DecodeAttnPlan& step_plan);
[[nodiscard]] bool grow_chunk_kv(KVCacheManager& kv, int seq, const SpecVerifyDriver::Chunk& ch,
                                 bool swa_sizing);
// Window layers' row tables (kv_cache.swa_sizing): sends blocks [first_block, end of the chunk) of every row
// of the chunk, from device row row0 on.
[[nodiscard]] bool send_swa_row_tables(InferenceState& state, const SpecVerifyDriver::Chunk& ch,
                                       const std::vector<int>& swa_table, int first_block,
                                       SpecVerifyBuffers& vb, cudaStream_t stream, int row0 = 0);

}  // namespace imp
