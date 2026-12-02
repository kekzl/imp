#pragma once

// M-RoPE position binding (Qwen3-VL family, B-172 step 3): turns a request's (t, h, w) layout into
// the per-step device array the rotary kernels read. A no-op for a model without M-RoPE. For a model
// with it, the array is bound on every step, even text-only: the rope dispatch branches on this
// pointer, and a branch flipping between graph capture and replay bakes the wrong rotation in.

#include "runtime/engine_services.h"
#include "memory/vram_owned.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace imp {

struct InferenceState;
struct Request;

class MropeBinder {
public:
    explicit MropeBinder(EngineServices svc) : svc_(svc) {}

    // The prompt's own (t, h, w) rows for one prefill chunk.
    void bind_prefill(InferenceState& state, const Request& req, int offset, int chunk_len,
                      cudaStream_t stream);
    // Ragged prefill: the per-request axis rows of K chunks in one [3, total_rows] device array.
    void bind_prefill_ragged(InferenceState& state, const std::vector<std::shared_ptr<Request>>& reqs,
                             const std::vector<int>& offsets, const std::vector<int>& lens, int total_rows,
                             cudaStream_t stream);
    // A SINGLE-request decode state (graph templates, the speculative chunk): generated text needs
    // only the scalar delta, so this is the whole binding for every single-row decode path.
    void bind_single(InferenceState& state, const Request& req) const;
    // One token per request: its position plus that request's continuation delta on all three axes.
    void bind_decode(InferenceState& state, const std::vector<std::shared_ptr<Request>>& reqs,
                     cudaStream_t stream);
    void free_buffers();
    // Sizes both device buffers once at init (prefill rows, decode rows); bind_* never regrows a fitting one.
    void reserve(int prefill_rows, int decode_rows);

private:
    // Uploads scratch_ ([3, n]) into buf and points state.mrope at it, with the model's section split.
    void bind_(InferenceState& state, int n_tokens, VramOwned<int32_t>& buf, int& cap, bool fixed,
               cudaStream_t stream);

    EngineServices svc_;
    // Two device buffers: a captured decode graph bakes in the POINTER, so growing one shared buffer
    // would leave replayed graphs reading freed memory. The decode buffer is sized once to the batch
    // ceiling and never moves; only the prefill one grows.
    VramOwned<int32_t> d_prefill_;
    int prefill_cap_ = 0;
    VramOwned<int32_t> d_decode_;
    int decode_cap_ = 0;
    std::vector<int32_t> scratch_;
};

}  // namespace imp
