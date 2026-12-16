#pragma once

// Non-sampling outputs and output shaping (B-172 step 8b, docs/archive/plans/2026-12-02-engine-split.md):
// decoder embeddings, rerank scores, teacher-forced perplexity, the encoder embedder and the
// pooled ConstraintManagers. Held by value in Engine; reads engine state through EngineServices,
// never an Engine*. Engine keeps the request lifecycle (finish, cancel) around these calls.

#include "runtime/engine_services.h"
#include "memory/device_owned.h"
#include "memory/vram_owned.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace imp {

struct Request;
struct Tensor;
struct EncoderWorkspace;  // src/compute/encoder_forward.h
class ConstraintManager;  // src/runtime/constraint_manager.h

// Typed owner of the forward-declared workspace: operator() = delete, in output_capture.cpp.
struct EncoderWorkspaceDeleter {
    void operator()(EncoderWorkspace* ws) const noexcept;
};

class OutputCapture {
public:
    explicit OutputCapture(EngineServices svc) : svc_(svc) {}
    OutputCapture(const OutputCapture&) = delete;
    OutputCapture& operator=(const OutputCapture&) = delete;

    // ── Decoder embeddings (#1005), output_capture.cpp ──
    void embed_prepare(Request& req) const;  // append the end token
    // Pool the chunk that hidden_ currently holds and accumulate into req.embedding_out (host,
    // fp32). Synchronizes the stream (one ~20KB D2H per chunk). Last-token models write only on
    // the last chunk.
    void embed_accumulate_chunk(Request& req, int chunk_len, cudaStream_t stream, bool last_chunk);
    void embed_finish(Request& req) const;  // mean pool: divide by the token count
    void free_embed_scratch() { d_embed_pool_scratch_.reset(); }
    // Read the logits of req.score_token_ids at the LAST position of `logits`
    // into req.score_out (host, fp32). Rerank scoring only; synchronizes.
    static void score_capture(Request& req, const Tensor& logits, cudaStream_t stream);

    // ── Encoder embedder (#836), output_capture.cpp ──
    // Workspace on the uploaded encoder weights, then the projection-source drop; false = init fails.
    [[nodiscard]] bool init_encoder();
    // Pooled + L2-normalized embedding for `tokens`. Only valid when the loaded model is
    // encoder-only (profile().is_encoder).
    [[nodiscard]] bool encoder_embed(std::span<const int32_t> tokens, std::vector<float>& out);
    bool is_encoder_model() const noexcept { return encoder_ws_ != nullptr; }
    // Tokens one encoder_embed call can take, [CLS]/[SEP] included (0 = not an encoder).
    int encoder_max_tokens() const;
    void free_encoder();

    // ── Chunked-prefill-aware teacher-forced perplexity (imp_perplexity), output_perplexity.cpp ──
    // begin: uploads tokens + zeroes the per-position NLL buffer; prefix-cache
    // reuse is bypassed while active so every position is forwarded (avoids
    // stale reads from step_prefill_one's chunk-only hidden_ retention).
    // end: fixed-order host reduction (bit-reproducible), returns exp(mean
    // NLL) in *out_ppl, always frees the buffers.
    [[nodiscard]] bool begin_perplexity_capture(std::span<const int32_t> tokens);
    [[nodiscard]] bool end_perplexity_capture(double* out_ppl);
    [[nodiscard]] bool perplexity_active() const noexcept { return ppl_.active; }
    // Per-position NLL of the chunk [offset, offset + chunk_len) the executor's logits hold.
    void perplexity_chunk(int offset, int chunk_len, cudaStream_t stream);

    // ── Constraint pool, output_constraints.cpp ──
    // Lazily check out + prepare the request's constraint manager (json_mode,
    // json_schema or enforced tool call, #1002). No-op when none apply or
    // the request already holds one.
    void ensure_constraints(const std::shared_ptr<Request>& req);
    void constraints_return(std::shared_ptr<ConstraintManager> cm);

private:
    std::shared_ptr<ConstraintManager> constraints_checkout_(const std::string& json_schema);

    EngineServices svc_;
    // Embedding pooling scratch (#1005): [d_model] fp32 chunk partial sums,
    // consumed synchronously per chunk (host accumulation on the request) so
    // interleaved chunks of concurrent embedding requests can share it.
    VramOwned<float> d_embed_pool_scratch_;
    std::unique_ptr<EncoderWorkspace, EncoderWorkspaceDeleter> encoder_ws_;  // #836, free_encoder in ~Engine
    // Teacher-forced perplexity capture (begin/end_perplexity_capture).
    // Device buffers of length n; step_prefill_one writes per-position NLL
    // for every forwarded chunk while active.
    struct PplCapture {
        bool active = false;
        int n = 0;
        DeviceOwned<int32_t> d_tokens;
        DeviceOwned<double> d_nll;
        DeviceOwned<int32_t> d_match;  // per-pos greedy-argmax == next-token
    } ppl_;
    // Constraint FSM state lives per-request (Request::constraints): a
    // single engine-global manager clobbers FSMs across concurrent
    // prefill/finish and drops enforcement at decode batch>1. The pool
    // recycles idle managers so repeat json_schema requests reuse the
    // classified-token tables instead of re-classifying ~151K vocab tokens.
    std::vector<std::shared_ptr<ConstraintManager>> constraint_pool_;
};

}  // namespace imp
