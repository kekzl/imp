#pragma once

// Decode graph state (B-172 step 6, docs/archive/plans/2026-12-02-engine-split.md): the pipelined batched
// decode (one step in flight), the constrained single-row pipeline and the async graph loop, with
// their launches and host steps. Held by value in Engine; reads engine state through EngineServices
// and its sibling components (stop, MTP, M-RoPE) by reference, never an Engine*. A finish goes back
// to Engine (out-param, deferred-release list); the release glue stays in engine_decode_pipeline.cpp.

#include "runtime/engine_services.h"
#include "core/cuda_raii.h"
#include "core/tensor.h"
#include "exec/inference_state.h"
#include "memory/device_owned.h"
#include "memory/host_pinned.h"
#include "memory/vram_owned.h"
#include "runtime/batch.h"
#include "runtime/cuda_graph.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace imp {

struct Request;
class StopAndSnapshot;
class SpecDecoder;
class MropeBinder;

class DecodeGraphRunner {
public:
    static constexpr int kMaxGraphPoolSize = 64;  // decode graph pool, index = n_sequences - 1

    // Engine fields the launches read, filled per launch by Engine::launch_inputs_ (init-time values).
    struct LaunchInputs {
        int swa_burst_cap = 0;  // SWA group's sized burst span (prepare_graph_loop)
        int pool_bt_cap = 0;    // ints per serving-pool block-table region
        int* agl_bt = nullptr;  // serving pool: async loop tables
        int* agl_bt_swa = nullptr;
        int* cp_bt = nullptr;  // serving pool: constrained pipeline
        int32_t* cp_token = nullptr;
        int* cp_pos = nullptr;
        int* cp_ctx = nullptr;
        bool experts_on_host = false;  // loop_blocked
    };

    // Async conditional graph loop: the runner, the request of the running burst, its harvested
    // tokens, and the park (a bounded burst keeps its graph for the same request's next launch).
    struct AsyncLoop {
        CudaGraphConditionalRunner runner;
        std::shared_ptr<Request> req;
        std::vector<int32_t> pending_tokens;
        int pending_cursor = 0;
        long long tokens_delivered = 0;  // tokens the loop delivered (decode_graph_replays)
        // Burst-hybrid speculation: after a bounded (step_limit) burst drains,
        // the runner stays "parked" with its captured graph + block-table buffer
        // so the next burst of the SAME request can rearm instead of recapture.
        int parked_req_id = -1;
    };

    // Pipelined batched decode: step N+1 (device token chain + forward-graph replay + sampler
    // enqueue into the other slot-parity half) is enqueued BEFORE step N's tokens are read back;
    // the host event-waits on step N's gather only and does its bookkeeping while the GPU runs N+1.
    struct BatchedPipeline {
        // final_forwarded: a step after the row's last token was enqueued, so that token has a KV row and a
        // state. False = the chain ended with this row (drain, prefill arrived): nothing ever forwarded it.
        struct Deferred {
            std::shared_ptr<Request> req;
            bool final_forwarded = false;
        };
        bool in_flight = false;
        bool release_includes_final = false;               // the running release's Deferred::final_forwarded
        int parity = 0;                                    // slot-set parity of the IN-FLIGHT step
        int n = 0;
        int graph_idx = -1;
        std::vector<std::shared_ptr<Request>> rows;  // batch composition (order fixed)
        GPUBatch gpu;                                // pool pointers of the entered batch
        InferenceState base_state;                   // sampling-field template (entry copy)
        // Rows that host-finished while a chained step was still in flight:
        // their KV must stay allocated until that step's writes completed
        // (the chained forward writes their next KV slot), so free_sequence
        // et al. are deferred to the drain (finish_request_release_).
        std::vector<Deferred> deferred_release;
        // #1003: chained steps since the last spec-yield probe: the chain
        // breaks every N steps so the plain path's round-robin verify can run.
        int steps_since_spec_yield = 0;
    };

    // Pipelined constrained decode (json_mode / json_schema, single sequence).
    // Constrained requests can't run the conditional graph loop (the grammar
    // FSM lives on the host), but the eager path leaves the GPU idle during
    // every host turnaround (FSM update + mask compute + relaunch). This mode
    // keeps the host FSM authoritative and hides its latency instead: each
    // tick enqueues [mask + sample + advance] for the in-flight forward AND
    // the NEXT forward (which reads the freshly sampled token from device
    // memory), so the GPU is already deep in forward N+1 while the host
    // processes token N.
    struct ConstrainedPipeline {
        bool active = false;
        std::shared_ptr<Request> req;
        CudaGraphRunner runner;      // captures forward_logits only
        InferenceState state{};      // stable device pointers for the whole run
        Tensor logits;               // fixed-address logits view (workspace buffer)
        int32_t* d_token = nullptr;  // SAMPLE_SCRATCH_BYTES (token + multi-block sampler scratch)
        int* d_pos = nullptr;        // [1] current position
        int* d_ctx = nullptr;        // [1] current context length
        int* d_bt = nullptr;         // uploaded block table
        int* d_bt_swa = nullptr;     // SWA-group mirror (kv_cache.swa_sizing)
        // d_bt / d_token / d_pos / d_ctx point into the serving metadata pool (d_cp_*) or at
        // these four owners, which are empty on the pool path.
        DeviceOwned<void> own[4];
        int32_t* d_banned =
            nullptr;  // banned token ids (engine-owned StopVocab::d_banned_ids, not freed here)
        PinnedBuffer h_token;         // pinned landing for the sampled token (T5b)
        CudaEvent ev;                 // sampled-token-ready event
        int budget = 0;               // tokens coverable by pre-allocated KV
        int produced = 0;             // tokens harvested by this pipeline
        bool forward_in_flight = false;
    };

    // Block tables of one async graph-loop launch: views into the serving metadata pool
    // (d_agl_block_tables_*) or into the two owners, which hold a table only on the fallback.
    struct AsyncTables {
        int* d_bt = nullptr;
        int* d_bt_swa = nullptr;  // SWA-group mirror (kv_cache.swa_sizing)
        int capacity = 0;         // block-table slots baked into the graph
        DeviceOwned<int> own, swa_own;
    };

    // stop, mtp, mrope: sibling members of Engine, bound in its member initializer (not used there).
    DecodeGraphRunner(EngineServices svc, StopAndSnapshot& stop, SpecDecoder& spec, MropeBinder& mrope)
        : svc_(svc), stop_(stop), spec_(spec), mrope_(mrope) {}
    DecodeGraphRunner(const DecodeGraphRunner&) = delete;
    DecodeGraphRunner& operator=(const DecodeGraphRunner&) = delete;

    // ── Pipelined batched decode (decode_graph_pipeline.cpp) ─────────
    BatchedPipeline& pipe() noexcept { return pipe_; }
    const BatchedPipeline& pipe() const noexcept { return pipe_; }
    // Static per-row / per-batch eligibility for the one-step-in-flight pipeline (the clean serving case).
    [[nodiscard]] bool row_eligible(const Request& r) const;
    [[nodiscard]] bool batch_eligible(const std::vector<std::shared_ptr<Request>>& rows) const;
    // Why a batch did not enter: logged once per process, at the first batch that reaches the check.
    void log_gate_once(const std::vector<std::shared_ptr<Request>>& rows) const;
    // Lazily allocate the mapped-pinned patch/pos staging + the per-row
    // device history. False = allocation failed (pipeline stays off).
    [[nodiscard]] bool staging_ensure();
    int32_t* hist_row(int row) const noexcept {
        return d_pipe_hist_.get() + (static_cast<size_t>(row) * pipe_hist_stride_);
    }
    int hist_stride() const noexcept { return pipe_hist_stride_; }
    // Device half of a chained step: KV pre-booking, history positions, the advance kernel and the
    // forward replay of `runner` (captured up to `captured_max_ctx`). False = nothing usable enqueued.
    [[nodiscard]] bool chain_forward(int parity, CudaGraphRunner& runner, int captured_max_ctx,
                                     cudaStream_t stream);
    // Per-row sampling state of a CHAINED step from `per` (fill_sampling_params applied): seed one
    // step ahead of the host-visible output count, penalties read the device-side history.
    void finish_row_state(Request& req, int row_idx, InferenceState& per, int32_t think_end_id,
                          int32_t think_newline_id) const;
    void free_pipeline_staging();
    // Enqueue the next chained step: advance kernel + replay of `runner` + per-row sampler enqueue
    // (slot parity `parity`) + async gather. False = could not enqueue (nothing put on the stream
    // beyond the advance guard).
    [[nodiscard]] bool enqueue_next(int parity, CudaGraphRunner& runner, int captured_max_ctx,
                                    cudaStream_t stream);
    // Entry from step_decode_forward: gather step N async, chain N+1 (replay of `runner`) if
    // possible, wait N's event and return its tokens. False = caller must use the legacy
    // synchronous collect path.
    [[nodiscard]] bool enter(std::vector<std::shared_ptr<Request>>& rows, const GPUBatch& gpu_batch,
                             int graph_idx, CudaGraphRunner& runner, int captured_max_ctx,
                             const InferenceState& state, const Tensor& logits, cudaStream_t stream,
                             std::vector<int32_t>& tokens_out);
    // The chain continues only with the EXACT same composition and order (any join/leave/cancel
    // changes the set), no prefill this step, and the static gates still holding.
    [[nodiscard]] bool chain_continues(const std::vector<std::shared_ptr<Request>>& decode_batch,
                                       bool prefill_empty) const;
    // Collect the in-flight step and distribute its tokens (rows no longer DECODING have their
    // token discarded). Marks newly stopped rows FINISHED with deferred KV release.
    void collect_in_flight(bool successor_enqueued);
    [[nodiscard]] bool any_row_decoding() const;
    // Nothing in flight any more: the per-step path sees every token it forced.
    void stop_chain();
    // Back to the non-pipelined state: sample parity 0, no rows.
    void clear_chain();

    // ── Constrained pipeline (decode_graph_constrained.cpp) ──────────
    ConstrainedPipeline& constrained() noexcept { return cpipe_; }
    const ConstrainedPipeline& constrained() const noexcept { return cpipe_; }
    void teardown_constrained(bool synchronize);
    // Launch after the first decode step of an eligible json/schema request. False = eager.
    [[nodiscard]] bool launch_constrained(const std::shared_ptr<Request>& req, cudaStream_t stream,
                                          const LaunchInputs& in);
    // One tick harvests one token. 0 = inactive/exhausted (fall through to eager), 1 = produced a
    // token and continues, -1 = generation finished: `finished` is the request Engine finishes.
    int step_constrained(std::shared_ptr<Request>& finished);

    // ── Async graph loop (decode_graph_runner.cpp, decode_graph_loop.cpp) ──
    AsyncLoop& loop() noexcept { return loop_; }
    const AsyncLoop& loop() const noexcept { return loop_; }
    // Pre-allocate KV blocks and check preconditions for graph loop.
    // Returns remaining tokens (>0 = ok, <=0 = cannot use graph).
    // step_limit > 0 books KV for that burst only; 0 books the whole
    // remaining generation. swa_burst_cap: the SWA group's sized burst span.
    int prepare_graph_loop(const Request& req, int swa_burst_cap, int step_limit = 0);
    // Graph loop refused: PLE host n-gram rows, host-resident experts and teacher-forced requests
    // (the host substitutes every token) decode per step.
    [[nodiscard]] bool loop_blocked(const Request& r, bool experts_on_host) const;
    // Rearm: refreshes the parked tables' contents for req (verify steps may have appended blocks).
    // False, nothing uploaded, when they cannot serve it (none, SWA length mismatch, outgrown).
    [[nodiscard]] bool refresh_parked_tables(const Request& req, cudaStream_t stream);
    // Fresh launch: tables sized for everything req can still reach, from the pool views when they
    // fit (pool_cap ints each), else a fallback allocation. False = allocation failed.
    [[nodiscard]] bool stage_async_tables(const Request& req, int* pool_bt, int* pool_bt_swa, int pool_cap,
                                          AsyncTables& out, cudaStream_t stream);
    void adopt_async_tables(AsyncTables&& t);
    // Drops the async loop's block tables: nulls the views, resets the owners. The one release
    // for the teardown sites (scheduler, rearm rebuild, warmup, ~Engine).
    void release_async_block_tables();
    // Launch (or rearm a parked runner of the same request) for up to step_limit steps (0 = the
    // whole remaining generation). False = the per-step path decodes.
    [[nodiscard]] bool launch_loop(const std::shared_ptr<Request>& req, int32_t first_token,
                                   cudaStream_t stream, int step_limit, const LaunchInputs& in);
    // Harvest one token of the running burst. 0 = no loop active, 1 = still running, -1 = generation
    // done: `finished` is the request Engine finishes.
    int resume_loop(std::shared_ptr<Request>& finished);
    // Ends the async graph loop: waits out an in-flight burst, frees the runner and its tables.
    void abandon_loop();

    // NVFP4 prequant MoE: logs the decode-cache coverage that decides decode graph capture; `demote`
    // runs first when a device-resident layer is uncovered (#2180). Init time, once per load.
    void check_moe_decode_cache_coverage(const std::function<void()>& demote) const;

    // The batch-1 step graph's attention split plan, recorded at its capture (DecodeStep); spec-verify rows
    // plan on it (decode_attn_row_plan_ctx) so each row's bits are the step's.
    DecodeAttnPlan step1_attn_plan;

private:
    // Append KV blocks needed for the chained step (host ctx + 1) and stage
    // the block-table patches into the mapped-pinned set of `parity`.
    // Returns -1 on allocation failure / stride overflow, else patch count.
    int prebook_kv_(int parity);
    // Fast relaunch of the parked runner for the same request: reseeds device state instead of
    // recapturing (~10-20 ms per capture). False = cannot rearm; the caller tears down and rebuilds.
    [[nodiscard]] bool rearm_parked_(const std::shared_ptr<Request>& req, int32_t first_token, int step_limit,
                                     cudaStream_t stream);
    // Build the CudaGraphConditionalRunner::Config for a graph loop over `remaining` steps.
    CudaGraphConditionalRunner::Config loop_config_(const Request& req, int remaining) const;

    EngineServices svc_;
    StopAndSnapshot& stop_;  // sampling params, stop/think checks, banned ids, recurrent state
    SpecDecoder& spec_;      // chained rows: MTP carry, block drafter feature row
    MropeBinder& mrope_;     // Qwen3-VL single-row M-RoPE positions
    BatchedPipeline pipe_;
    // Mapped-pinned block-table patch staging for the chain-advance kernel
    // (parity-alternated so a set is never rewritten while a kernel may
    // still read it). Allocated lazily on first pipeline entry.
    PinnedBuffer h_bt_patch_off_[2];  // mapped (T5b); d_* below is .device()
    PinnedBuffer h_bt_patch_val_[2];
    int* d_bt_patch_off_[2] = {nullptr, nullptr};
    int* d_bt_patch_val_[2] = {nullptr, nullptr};
    int bt_patch_cap_ = 0;
    // Per-row device output-token history for penalty rows: the server
    // defaults to repetition_penalty 1.05, so the common serving row DOES
    // carry penalties: chained steps sample against this history (host
    // upload at entry, advance-kernel append per step). Mapped-pinned
    // per-row append positions, parity-alternated like the patches.
    VramOwned<int32_t> d_pipe_hist_;
    int pipe_hist_stride_ = 0;
    PinnedBuffer h_hist_pos_[2];  // mapped (T5b)
    int* d_hist_pos_[2] = {nullptr, nullptr};

    ConstrainedPipeline cpipe_;

    // Async conditional graph loop: the runner state and the tables of the running or parked launch.
    AsyncLoop loop_;
    AsyncTables async_;
};

}  // namespace imp
