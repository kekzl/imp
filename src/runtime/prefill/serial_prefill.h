#pragma once

// Serial (one request per forward) chunked prefill
// (B-172 step 10b, docs/archive/plans/2026-12-02-engine-split.md):
// chunked-prefill scope and chunk size, chunk geometry, KV allocation, SWA window, metadata upload, the
// forward (graph-replayed offset-0 chunks) and the per-chunk epilogue. Held by value in Engine; reads
// engine state through EngineServices and its sibling components by reference, never an Engine*. Engine
// keeps the Inkling slot resume and the request lifecycle (cancel, finish), applied from the Outcome.

#include "runtime/engine_services.h"
#include "runtime/prefill_graph_cache.h"
#include "core/cuda_raii.h"
#include "memory/device_owned.h"
#include "memory/host_pinned.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace imp {

struct Request;
struct Tensor;
struct InferenceState;
struct SnapshotInputs;
class StopAndSnapshot;
class SpecDecoder;
class MropeBinder;
class MediaFrontend;
class OutputCapture;
class RequestSteering;
struct RecurrentSnapshotEntry;

class SerialPrefill {
public:
    // What Engine does after a phase, in the order the inline code had.
    enum class Outcome {
        Continue,        // go on (after the last phase: Engine trims the SWA window)
        Cancelled,       // req.status = CANCELLED already, nothing to release
        CancelSequence,  // Engine: RequestTeardown::cancel_sequence, then CANCELLED
        KvRefused,  // Engine: kv_pressure_rejections_ + 1, CancelReason::KvCapacity, then as CancelSequence
        Finish,     // Engine: RequestTeardown::finish, then trims the SWA window
    };

    // Serial regions of the serving metadata pool (Engine::init_serving_metadata_pool_); unbound = each
    // chunk allocates its five arrays. Also one chunk's device metadata.
    struct MetaPool {
        int32_t* tok = nullptr;
        int* pos = nullptr;
        int* bt = nullptr;
        int* bt_swa = nullptr;  // SWA-group mirror (kv_cache.swa_sizing)
        int* ctx = nullptr;
    };

    // Pinned host staging (T5b) and the event guarding its reuse: records after the H2D copies are
    // enqueued; the next chunk host-waits on it before rewriting the source (#548: catastrophic
    // chunked-prefill NLL on Llama). Allocated in init_kv_cache; empty = no staging.
    struct Staging {
        PinnedBuffer positions;
        PinnedBuffer token_ids;
        CudaEvent evt;
    };

    // The prefill metadata buffers of one chunk when the pre-allocated pool was not used: 5
    // stream-ordered owners (the SWA table is null without SWA, #1644), all empty on the pool path.
    // reset() only after the last kernel reading them is enqueued on that stream.
    struct MetaFallback {
        struct Buf {
            void* ptr;
            size_t bytes;
        };
        DeviceOwned<void> own[5];
        void adopt(cudaStream_t stream, const std::array<Buf, 5>& bufs) {
            for (size_t i = 0; i < bufs.size(); ++i)
                own[i].adopt_async(bufs[i].ptr, bufs[i].bytes, stream);
        }
        void reset() {
            for (auto& o : own)
                o.reset();
        }
    };

    // One chunk through the phases. Engine owns it, so the fallback buffers release after its
    // cancel, as the inline code did.
    struct Chunk {
        int kv_bs = 0;
        int total = 0;   // prompt tokens
        int eff = 0;     // chunk cap after the S-matrix clamp
        int offset = 0;  // advanced past a reused prefix by allocate_kv
        int chunk_len = 0;
        int ctx_len = 0;
        int snap_end = 0;
        int snap_row = 0;  // in-pass prefix snapshot: snap_end - offset inside this chunk, 0 = none
        std::shared_ptr<RecurrentSnapshotEntry> snap_stage;  // its store slab, staged by run()
        bool is_last = true;
        MetaPool dev;
        bool pool_used = false;
        MetaFallback meta;
    };

    SerialPrefill(EngineServices svc, const EngineConfig& config, StopAndSnapshot& stop, SpecDecoder& spec,
                  MropeBinder& mrope, MediaFrontend& media, OutputCapture& output, RequestSteering& steering)
        : svc_(svc),
          config_(config),
          stop_(stop),
          spec_(spec),
          mrope_(mrope),
          media_(media),
          output_(output),
          steering_(steering) {}
    SerialPrefill(const SerialPrefill&) = delete;
    SerialPrefill& operator=(const SerialPrefill&) = delete;

    void bind_pool(const MetaPool& pool) noexcept { pool_ = pool; }
    Staging& staging() noexcept { return staging_; }
    // Offset-0 prefill graphs keyed by (chunk_len, block count, FP8 KV calibration generation, recurrent
    // slot or -1): the recurrent kernels bake their slot's state pointers. One runner per short length
    // (runtime.prefill_graph_prewarm).
    PrefillGraphCache& graphs() noexcept { return graphs_; }
    const PrefillGraphCache& graphs() const noexcept { return graphs_; }
    // Pinned staging for the event-synced greedy sample (memory/host_pinned.h); not the executor's
    // same-named member (AUDIT B59). Allocated by warmup's init_features.
    PinnedBuffer& sample_pinned() noexcept { return sample_pinned_; }

    // ── Scope ──
    // Model arch + KV dtype support chunked prefill: full attention and hybrid GDN/Mamba2 MoE with a
    // KV dtype that has a paged_kv_gather kernel; not Llama-4 nor dtypes without one.
    [[nodiscard]] bool chunked_supported() const;
    // config prefill_chunk_size by arch + KV dtype: -1 -> 2048 if chunked prefill is supported, else 0;
    // 0 -> 0 (single chunk); > 0 -> that value if supported, else 0 with WARN.
    [[nodiscard]] int chunk_size() const;
    // Largest chunk_size() this load can reach, for the arena opened before the upload: a default chunk on a
    // MoE model rises to kHostExpertPrefillChunk when the upload leaves experts on the host.
    [[nodiscard]] int max_chunk_size() const;
    // The mmproj image soft token on a ModelConfig::vision_bidir_sliding model with its tower, else -1.
    [[nodiscard]] int32_t bidir_image_token() const;
    // What StopAndSnapshot's prefix-snapshot decisions read: chunking, the C-API picture, the prefill grid.
    [[nodiscard]] SnapshotInputs snapshot_inputs() const;

    // ── Phases (Engine::step_prefill_one) ──
    // Scope and servability checks, chunk geometry, snapshot boundary, workspace resize.
    [[nodiscard]] Outcome plan(Request& req, int offset, int effective_chunk, const SnapshotInputs& in,
                               cudaStream_t stream, Chunk& c);
    // KV blocks for the chunk: prefix-cache reuse (advances offset, chunk_len, is_last, ctx_len past the
    // reused prefix) or plain allocation. Also the ragged wave's allocation.
    [[nodiscard]] Outcome allocate_kv(Request& req, const SnapshotInputs& in, int kv_bs, int total_input,
                                      int effective_chunk, int& offset, int& chunk_len, bool& is_last_chunk,
                                      int& ctx_len, cudaStream_t stream);
    // SWA window, metadata upload, state, forward, epilogue (sample, score or embed on the last chunk).
    [[nodiscard]] Outcome run(std::shared_ptr<Request>& req, Chunk& c, cudaStream_t stream);

private:
    [[nodiscard]] bool servable_(Request& req, Chunk& c) const;
    // The chunk holding the snapshot boundary runs as one pass (runtime.prefill_snapshot_in_pass).
    [[nodiscard]] bool snapshot_in_pass_ok_() const;
    // Stages c.snap_row's store slab, or splits the chunk at snap_end when none is free.
    void stage_snapshot_(const Request& req, Chunk& c, cudaStream_t pf_stream);
    [[nodiscard]] Outcome prepare_window_(Request& req, const Chunk& c, cudaStream_t stream);
    [[nodiscard]] bool select_meta_(Request& req, Chunk& c, bool want_swa, size_t bt_ints, size_t bt_swa_ints,
                                    cudaStream_t stream);
    [[nodiscard]] bool upload_(Request& req, Chunk& c, const std::vector<int>& block_table,
                               const std::vector<int>& swa_block_table, cudaStream_t stream);
    void stage_tokens_(Request& req, const Chunk& c, cudaStream_t stream);
    [[nodiscard]] bool media_ready_(Request& req, int offset, cudaStream_t stream);
    void bind_request_vision_(const Request& req, int offset, InferenceState& state) const;
    [[nodiscard]] Outcome build_state_(std::shared_ptr<Request>& req, const Chunk& c, InferenceState& state,
                                       cudaStream_t stream);
    void bind_prompt_vision_(const Request& req, int offset, InferenceState& state) const;
    [[nodiscard]] bool can_capture_(const Chunk& c, const InferenceState& state, bool& kv_append_capturable,
                                    bool& ends_at_snapshot) const;
    void log_no_capture_(const Chunk& c, bool kv_append_capturable, bool ends_at_snapshot);
    void forward_logits_(const Chunk& c, InferenceState& state, const std::vector<int>& block_table,
                         Tensor& logits_out, cudaStream_t stream);
    void mid_chunk_(Request& req, Chunk& c, InferenceState& state, const std::vector<int>& block_table,
                    cudaStream_t stream);
    [[nodiscard]] int32_t sample_synced_(Chunk& c, InferenceState& state, const std::vector<int>& block_table,
                                         cudaStream_t stream);
    [[nodiscard]] int32_t sample_first_(Request& req, Chunk& c, InferenceState& state,
                                        const std::vector<int>& block_table, Tensor& prefill_logits_out,
                                        cudaStream_t stream);
    void first_logprobs_(Request& req, const Tensor& prefill_logits_out, int32_t next_token,
                         cudaStream_t stream);
    [[nodiscard]] Outcome last_chunk_(std::shared_ptr<Request>& req, Chunk& c, InferenceState& state,
                                      const std::vector<int>& block_table, cudaStream_t stream);

    EngineServices svc_;
    const EngineConfig& config_;  // prefill_chunk_size (CLI flag, per-request override)
    StopAndSnapshot& stop_;       // snapshot boundaries, sampling params, penalties, recurrent state, stop
    SpecDecoder& spec_;           // MTP and DSpark prompt feed
    MropeBinder& mrope_;          // M-RoPE positions of the chunk
    MediaFrontend& media_;        // per-request and global pictures
    OutputCapture& output_;       // constraints, perplexity, embeddings, rerank scores
    RequestSteering& steering_;   // SAE, lens, CFG, prompt logprobs
    MetaPool pool_;
    Staging staging_;
    PrefillGraphCache graphs_;
    PinnedBuffer sample_pinned_;
    CudaEvent done_;                  // event-synced greedy sample of the last chunk
    bool logged_no_capture_ = false;  // which condition kept the prefill graph off, once per engine
};

}  // namespace imp
