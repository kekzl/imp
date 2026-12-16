#pragma once

// Cross-sequence ragged prefill and mixed riders
// (B-172 step 9b, docs/archive/plans/2026-12-02-engine-split.md):
// gates, per-member chunk geometry, the concatenated metadata upload and forward, the last-chunk
// epilogue. Held by value in Engine; reads engine state through EngineServices and its sibling
// components (stop, spec, M-RoPE) by reference, never an Engine*. KV allocation, cancel, finish and
// the riders' decode sampling stay on Engine (engine_prefill_ragged.cpp), which acts on the returns.

#include "runtime/engine_services.h"
#include "exec/inference_state.h"
#include "memory/device_owned.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace imp {

struct Request;
struct Tensor;
struct SnapshotInputs;
class StopAndSnapshot;
class SpecDecoder;
class MropeBinder;

class RaggedPrefill {
public:
    // Read by the metrics snapshot (imp_mixed_decode_steps_total) and tests (#2198).
    struct Counters {
        std::atomic<uint64_t> mixed_decode_steps{0};  // steps whose decoders rode the ragged forward
        std::atomic<int> max_seqs{0};                 // most members one forward carried since the reset
    };

    // Ragged regions of the serving metadata pool (Engine::init_serving_metadata_pool_); unbound = the
    // wave allocates its six arrays (fallback for a pool that failed at init).
    struct MetaPool {
        int rows_cap = 0;  // rows per wave
        int seq_cap = 0;   // members per wave
        int bt_cap = 0;    // ints per block-table region
        int32_t* tok = nullptr;
        int* pos = nullptr;
        int* bt = nullptr;  // [seq_cap x bt_cap]
        int* ctx = nullptr;
        int* soff = nullptr;  // [seq_cap + 1]
        int* slots = nullptr;
    };

    struct Seq {
        std::shared_ptr<Request> req;
        int offset = 0;
        int chunk_len = 0;
        int ctx_len = 0;
        bool is_last = false;
        int snap_end = 0;
        int slot = 0;
        bool rider = false;  // decoding request riding as a one-row member
    };

    // One member's chunk before and after Engine's KV allocation (which may advance offset).
    struct Chunk {
        int total = 0;  // prompt tokens
        int eff = 0;    // chunk cap after the attention-workspace clamp
        int offset = 0;
        int chunk_len = 0;
        int ctx_len = 0;
        int snap_end = 0;
        bool is_last = true;
    };

    // One ragged forward. The host tables back raw pointers in `state` until the forward returns;
    // meta_own (the fallback allocations) releases stream-ordered when the wave leaves scope, also on a
    // throw from forward_logits or the sampling epilogue.
    struct Wave {
        std::vector<Seq> geoms;  // prefill members, then riders (trailing)
        InferenceState state;
        int effective_chunk = 0;
        int kv_bs = 0;
        int rows_left = 0;
        int n_pf = 0;
        int n_riders = 0;
        size_t deferred = 0;  // members left in the prefill batch for the next step (row cap)
        int total = 0;
        size_t max_blocks = 0;
        std::vector<int32_t> h_tok;
        std::vector<int> h_pos, h_soff, h_qoff, h_slots, h_ctx, h_bt;
        DeviceOwned<void> meta_own[6];
    };

    RaggedPrefill(EngineServices svc, StopAndSnapshot& stop, const SpecDecoder& spec, MropeBinder& mrope)
        : svc_(svc), stop_(stop), spec_(spec), mrope_(mrope) {}
    RaggedPrefill(const RaggedPrefill&) = delete;
    RaggedPrefill& operator=(const RaggedPrefill&) = delete;

    const Counters& counters() const noexcept { return counters_; }
    int max_seqs() const noexcept { return counters_.max_seqs.load(std::memory_order_relaxed); }
    void reset_max_seqs() noexcept { counters_.max_seqs.store(0, std::memory_order_relaxed); }
    void note_mixed_step() noexcept { counters_.mixed_decode_steps.fetch_add(1, std::memory_order_relaxed); }
    void bind_pool(const MetaPool& pool) noexcept { pool_ = pool; }

    // ── Gates ──
    // Engine-level gate (lazily probes the layer stack once: Mamba2 and MLA are out of scope, GDN
    // requires the fused batched scan route).
    [[nodiscard]] bool enabled(bool perplexity_active, bool vision_input);
    // Per-request gate (Request::ragged_prefill_allowed): vision, embeddings, logprobs and constrained
    // decoding keep the serial path, as does the prompt that takes the MTP head.
    [[nodiscard]] bool member_ok(const Request& req, int prompts_this_step) const;
    // Mixed step: a decoder rides as a one-row member. Dense or GDN hybrid with a live slot only.
    [[nodiscard]] bool rider_ok(const Request& r) const;
    // Every decoder may ride (nothing else owns the decode batch); logs the refusal otherwise.
    [[nodiscard]] bool riders_admitted(const std::vector<std::shared_ptr<Request>>& decode_batch,
                                       bool pipeline_in_flight, bool constrained_active) const;

    // ── Wave ──
    void begin(Wave& w, size_t n_reqs, const std::vector<std::shared_ptr<Request>>* riders,
               int effective_chunk, int kv_bs) const;
    // Chunk geometry before the KV allocation; false = skip (deferred, or cancelled with req.status set).
    [[nodiscard]] bool plan_chunk(Wave& w, Request& req, const SnapshotInputs& in, Chunk& c) const;
    // Row-budget clamp after the allocation, recurrent state, member push. false = the recurrent state
    // could not be filled: the caller cancels the sequence.
    [[nodiscard]] bool admit_chunk(Wave& w, const std::shared_ptr<Request>& req, Chunk& c,
                                   cudaStream_t stream);
    // Appends the riders behind the prefill members (n_pf = members before them).
    void add_riders(Wave& w, const std::vector<std::shared_ptr<Request>>* riders) const;
    // Tables, upload, M-RoPE, the forward. false = metadata allocation failed (logged): cancel every member.
    [[nodiscard]] bool forward(Wave& w, Tensor& logits_out, cudaStream_t stream);
    // Prefill member s after the forward: offset, snapshots, last-chunk sample or score.
    // true = the request ends here: the caller finishes it before the next row.
    [[nodiscard]] bool finish_row(Wave& w, int s, const Tensor& logits, cudaStream_t stream);
    // Decode sampling template of the riders (the first rider's params and step seed).
    [[nodiscard]] InferenceState rider_state(const std::vector<std::shared_ptr<Request>>& riders) const;

private:
    void build_tables_(Wave& w) const;
    [[nodiscard]] bool upload_(Wave& w, cudaStream_t stream, int32_t*& d_tok, int*& d_pos, int*& d_bt,
                               int*& d_ctx, int*& d_soff, int*& d_slots);
    // PLE models: each member's n-gram context from its request history, its rows staged before the
    // forward. true without PLE; false = staging refused (the forward would skip the PLE block).
    [[nodiscard]] bool stage_ple_(Wave& w, cudaStream_t stream) const;
    [[nodiscard]] bool last_row_(Request& req, const Tensor& row, cudaStream_t stream);

    EngineServices svc_;
    StopAndSnapshot& stop_;    // snapshot boundaries, recurrent state, sampling params, stop checks
    const SpecDecoder& spec_;  // MTP head ownership of a prompt or decoder
    MropeBinder& mrope_;       // concatenated M-RoPE axis rows
    int model_ok_ = -1;        // lazy probe: -1 unknown, 0 no, 1 yes
    MetaPool pool_;
    Counters counters_;
};

}  // namespace imp
