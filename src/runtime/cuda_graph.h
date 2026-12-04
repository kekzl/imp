#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <functional>
#include <vector>
#include <cstdint>

#include "core/cuda_raii.h"
#include "core/graph_epoch.h"
#include "memory/device_owned.h"
#include "memory/graph_slots.h"

namespace imp {

class GraphExecutor;
struct InferenceState;

// Low-level CUDA graph capture/replay wrapper.
// Close a stray open capture on `stream`, if any (no-op otherwise). Safety
// net for exception paths that unwound past an active capture (#874).
void abort_stream_capture(cudaStream_t stream);

// Shared graph-capture helpers: the process-wide capture mode (relaxed by default; global
// deadlocked the CUTLASS grouped GEMM, removed #2929), and the kernel→kernel PDL edge rewrite.
cudaStreamCaptureMode get_capture_mode();
int apply_pdl_edges(cudaGraph_t graph);
// Teardown trim of the current device's graph memory pool: best effort, logged (cuda_graph_capture.cpp).
void trim_graph_mem();

class CudaGraphCapture {
public:
    CudaGraphCapture() = default;
    ~CudaGraphCapture();

    [[nodiscard]] bool begin_capture(cudaStream_t stream);
    [[nodiscard]] bool end_capture();
    [[nodiscard]] bool replay(cudaStream_t stream);
    bool is_captured() const { return captured_; }
    void reset();

    // End capture and update the existing exec in-place if possible; falls back to full
    // re-instantiate if topology changed or no exec exists. Skips cudaDeviceGraphMemTrim on the
    // fast path to avoid churn during frequent re-captures (e.g. KV block table growth).
    [[nodiscard]] bool end_capture_and_update();

    // Release graph_ only (keep graph_exec_ alive for in-place update).
    // Called between reusing an exec and the next capture.
    void drop_graph_keep_exec();

    // Mark captured_ as false (but keep exec / graph alive if held).
    // Used by CudaGraphRunner to force a re-capture pass while still
    // enabling cudaGraphExecUpdate against the retained exec.
    void mark_needs_recapture() { captured_ = false; }

    // Close an in-flight capture without keeping its graph (#874): called when the captured fn
    // throws mid-capture, since the stream must be taken out of capture state or every later
    // async op fails with cudaErrorStreamCaptureInvalidated until process restart.
    void abort_capture();

private:
    CudaGraph graph_;
    CudaGraphExec graph_exec_;
    cudaStream_t capture_stream_ = nullptr;  // non-owning (engine's stream)
    bool captured_ = false;
};

// High-level decode iteration graph runner.
// Manages capture/replay lifecycle for decode forward passes.
//
// Usage:
//   runner.set_decode_fn(decode_function);
//   runner.execute(stream);  // First call: runs normally (warmup)
//                             // Second call: captures graph
//                             // Subsequent calls: replays graph
//
// Call invalidate() when batch configuration changes.
class CudaGraphRunner {
public:
    CudaGraphRunner() = default;
    ~CudaGraphRunner() = default;

    // Set the decode function to capture. This function will be called
    // on the given stream and its kernel launches will be captured.
    using DecodeFn = std::function<void(cudaStream_t)>;
    void set_decode_fn(DecodeFn fn) { decode_fn_ = std::move(fn); }

    // Execute: runs the decode function, managing capture/replay.
    [[nodiscard]] bool execute(cudaStream_t stream);

    // Mark the current graph as invalid (e.g., batch size changed).
    // Next execute() will re-capture. Fully destroys exec_ and graph_.
    void invalidate();

    // Soft invalidate: keep graph_exec_ alive so the next capture can try cudaGraphExecUpdate
    // in-place. Use when topology is unchanged (e.g. only kernel params / grid dims differ);
    // skips the warmup step on the next execute() since cuBLAS algorithms are already tuned.
    void invalidate_for_update();

    // Same, but a runner that never ran keeps its eager warmup step: the first decode at a batch
    // size probes cuBLASLt at that M outside the capture (#2396).
    void invalidate_for_update_keep_cold() {
        const bool cold = step_count_ == 0 && capture_count_ == 0;
        invalidate_for_update();
        if (cold)
            step_count_ = 0;
    }

    // Check if graph is ready for replay: captured, and under the current graph epoch (I3).
    bool is_ready() const { return graph_.is_captured() && captured_epoch_ == graph_epoch(); }

    // Replay the captured graph WITHOUT the capture/warmup state machine or a decode_fn: used
    // by the pipelined batched decode to re-enqueue the forward for step N+1 after the
    // device-side chain advance. Returns false (and resets, so next execute() re-captures) when
    // no captured graph exists or the replay fails; caller falls back to the per-step path.
    [[nodiscard]] bool replay_only(cudaStream_t stream);
    // True when the next execute() runs graph kernels: either already captured, or it will
    // capture immediately (process-warm via mark_process_warm, no eager warmup steps pending,
    // no prior capture failure). Scheduler gates that pick the async loop / pipelines by pool
    // readiness must use THIS, not is_ready(): gating on is_captured() enters those paths one
    // step later on the process's FIRST request, a numerically different kernel mix that flips
    // greedy output on near-ties (the 30B-NVFP4-MoE temp=0 flipper).
    [[nodiscard]] bool graph_path_available() const {
        return !capture_failed_ && (graph_.is_captured() || step_count_ >= warmup_steps_);
    }

    int replay_count() const { return replay_count_; }
    int capture_count() const { return capture_count_; }

    void set_warmup_steps(int n) { warmup_steps_ = n; }
    // Mark process-level lazy init (cuBLAS autotuning, workspaces) as already done: the next
    // execute() captures immediately instead of running the once-per-runner eager warmup step.
    // Engine::warmup() calls this after tearing down the warmup graphs; otherwise that eager step
    // lands only in the FIRST real request with a numerically different kernel mix (FP order),
    // making greedy output request-order dependent on near-tie logits (30B-NVFP4-MoE flipper).
    void mark_process_warm() { step_count_ = std::max(step_count_, warmup_steps_); }

    // Test-only: make the next post-capture replay report failure, so the first-replay-failure
    // path can be exercised. A genuine cudaGraphLaunch failure right after a successful
    // cudaGraphInstantiate cannot be provoked from outside without UB (see cuda_graph_capture.cpp).
    // Never set in production code.
    void set_fail_next_replay_for_test() { fail_next_replay_for_test_ = true; }

private:
    DecodeFn decode_fn_;
    CudaGraphCapture graph_;

    int step_count_ = 0;
    int warmup_steps_ = 1;  // Number of warmup steps before capture
    int replay_count_ = 0;
    int capture_count_ = 0;
    bool capture_failed_ = false;  // Set when capture fails; prevents infinite retry
    bool fail_next_replay_for_test_ = false;  // see set_fail_next_replay_for_test()
    // I3: graph_epoch() read before the capture began; a replay under another epoch is refused
    // and the step recaptures through invalidate_for_update(). 0 = nothing captured.
    uint64_t captured_epoch_ = 0;
    int epoch_moved_in_capture_ = 0;  // consecutive captures the epoch moved inside; 2 = stay eager

    // Track batch config to detect changes
    int last_batch_size_ = -1;
    int last_max_blocks_ = -1;
};

// ---------------------------------------------------------------------------
// Conditional WHILE graph runner: GPU-autonomous multi-token decode loop. For single-sequence
// decode, captures the entire loop as a CUDA graph with a conditional WHILE node; the GPU
// generates N tokens with no host interaction, streamed via a mapped pinned memory ring buffer.
// Requires CUDA 12.4+ (conditional graph nodes); falls back gracefully if construction fails.
// ---------------------------------------------------------------------------
class CudaGraphConditionalRunner {
public:
    CudaGraphConditionalRunner() = default;
    ~CudaGraphConditionalRunner();

    struct Config {
        int max_steps = 0;              // max tokens to generate
        // Position/context of the loop's FIRST forward, identical semantics to the eager decode
        // step and rearm(): first_token is processed at slot initial_position with
        // initial_context_len covering it (callers pass req.context_len()-1 / req.context_len()).
        int initial_context_len = 0;
        int initial_position = 0;
        int eos_id = -1;                // EOS token ID
        std::vector<int32_t> stop_ids;  // additional stop token IDs (chat template)
        float temperature = 1.0f;
        float top_p = 1.0f;
        int top_k = 0;
        int seed = -1;                  // sampler seed of the first step; step j uses seed + j
        // Think budget: break loop when reasoning tokens exceed limit.
        // CPU then takes over with force_token for </think> injection.
        int think_budget_limit = 0;     // 0 = no limit
        int32_t think_start_id = -1;    // <think> token ID
        int32_t think_end_id = -1;      // </think> token ID
        bool initial_in_think = false;  // true if already inside <think> block
        // Post-</think> grace: suppress EOS/stop for this many tokens after the think block closes,
        // matching think_logic::kMinAnswerAfterThink on the eager path. Guards against
        // numerically-noisy NVFP4 quants that close an empty think block in ~3 tokens then EOS to
        // a 0-content completion. 0 = no think tracking (set >0 whenever think_end_id >= 0).
        int think_grace_tokens = 0;
        // Device per-token "decodes to whitespace-only" mask (size vocab_size,
        // nullptr = treat nothing as whitespace). A whitespace/newline token
        // after </think> must not release the grace (post-#798 0-content fix).
        const uint8_t* token_is_whitespace = nullptr;
        int vocab_size = 0;
        bool ignore_eos = false;        // don't stop on EOS/stop tokens (benchmark mode)
        // Per-launch step cap read from device memory (0 = unbounded, i.e. max_steps). Unlike
        // max_steps it is NOT baked into the captured graph: rearm() can change it between launches,
        // making bounded "burst" launches cheap (no recapture); max_steps stays the capacity ceiling.
        int step_limit = 0;
        // Penalty parameters (applied to logits before sampling each iteration)
        float repetition_penalty = 1.0f;
        float frequency_penalty = 0.0f;
        float presence_penalty = 0.0f;
        int repeat_last_n = 0;  // 0 = all generated tokens
        // Pre-existing output tokens to seed the penalty history (copied to ring buffer prefix)
        std::vector<int32_t> penalty_history;
    };

    // Build the conditional graph and all device state.
    // first_token: the first decode token (prefill output).
    // state_template: InferenceState with stable device pointers.
    //   - d_position[0] and d_context_len[0] will be set by setup.
    //   - block_tables must cover the full generation (pre-allocated).
    //   - max_context_len should be set to initial_ctx + max_steps.
    [[nodiscard]] bool setup(GraphExecutor* executor, const InferenceState& state_template,
                             int32_t first_token, Config config, cudaStream_t stream);

    // Launch the graph. Returns immediately.
    [[nodiscard]] bool launch(cudaStream_t stream);

    // Re-seed device state for another bounded launch WITHOUT recapturing the graph. first_token
    // is forwarded at `position` with context length `context_len` (physical values, no +1
    // applied inside). step_limit bounds this launch (0 = max_steps); think_limit is the
    // REMAINING think budget (0 = no budget; device counter restarts at 0 every launch, so the
    // caller passes full_budget - tokens_already_thought). penalty_history is the request's whole
    // output so far (ignored without penalties). Returns false when no graph is built, a launch is
    // in flight, or context_len or the penalty history would exceed the captured ceiling; caller
    // falls back to a full setup().
    [[nodiscard]] bool rearm(int32_t first_token, int position, int context_len, int step_limit,
                             bool in_think, int think_limit, const std::vector<int32_t>& penalty_history,
                             cudaStream_t stream);

    // Context ceiling baked into the captured graph (attention workspace
    // sizing): initial_context_len + max_steps at setup time.
    int captured_context_ceiling() const {
        return config_.initial_context_len + config_.max_steps;
    }

    // Synchronize and return all generated tokens.
    std::vector<int32_t> wait_and_get_tokens(cudaStream_t stream);

    // Poll for new tokens without blocking (for streaming).
    // Appends new tokens to out_tokens. Returns count of new tokens.
    int poll_new_tokens(std::vector<int32_t>& out_tokens);

    // Non-blocking burst-completion check: true once the device loop publishes its done flag
    // (the kernel stop path is the only loop exit), then drains the epilogue and clears the
    // launched flag. Stream errors surface like wait_and_get_tokens (F-A17); tokens already read
    // via poll_new_tokens stand. Deliberately NOT cudaStreamQuery-based: it reports the stream
    // idle while a conditional WHILE graph is still iterating.
    [[nodiscard]] bool try_finish_burst(cudaStream_t stream);

    // Blocking fallback when the device loop stops making progress without
    // publishing done (graph error paths): sync the stream, end the burst.
    void finish_burst_blocking(cudaStream_t stream);

    // A conditional-loop burst is currently running on the device.
    [[nodiscard]] bool launch_in_flight() const { return launched_; }

    void cleanup();

    // cleanup() parks the instantiated exec instead of destroying it, so the next setup() can
    // patch it in place with cudaGraphExecUpdate (same topology: one WHILE node around one
    // captured decode step) instead of paying cudaGraphInstantiate (10-44 ms per request, a
    // stall right after the first token). Engine teardown and a poisoned context drop it here.
    void drop_spare() { spare_exec_.reset(); }

    bool is_setup() const { return static_cast<bool>(exec_); }

private:
    // setup() step 5a-5c: decode forward + post-step kernel into the capturing body, then ends the
    // capture. false = sampler not enqueued (#2307) or EndCapture failed; the capture is closed either way.
    [[nodiscard]] bool capture_decode_body_(GraphExecutor* executor, const InferenceState& body_state,
                                            cudaStream_t stream);

    CudaGraph graph_;
    CudaGraphExec exec_;
    CudaGraphExec spare_exec_;  // last request's exec, reused by the next setup()
    cudaGraphConditionalHandle handle_{};

    // Device-side state (allocated by setup, freed by cleanup)
    int32_t* d_token_id_ = nullptr;  // [1] current token on device
    int* d_position_ = nullptr;      // [1] current position on device
    int* d_context_len_ = nullptr;   // [1] current context length on device
    int* d_step_counter_ = nullptr;  // [1] step counter on device
    int* d_step_limit_ = nullptr;    // [1] per-launch step cap (0 = max_steps)
    int* d_think_limit_ = nullptr;   // [1] per-launch remaining think budget (0 = off)
    int32_t* d_stop_ids_ = nullptr;  // [n_stop_ids] stop token IDs on device

    // Think budget tracking (device-side)
    int* d_think_count_ = nullptr;      // [1] reasoning token counter
    int* d_in_think_ = nullptr;         // [1] currently inside <think> block
    int* d_think_exit_step_ = nullptr;  // [1] step at which </think> last closed (-1 = never)
    int* d_content_after_think_ = nullptr;  // [1] real answer token seen since </think> (0/1)
    int* d_stop_mask_active_ = nullptr;     // [1] next step masks stop ids (think_logic::stop_mask_active)

    // Penalty token history: the request's output so far (setup and every rearm upload it), then
    // post_decode_step_kernel appends at *d_penalty_count_. Capacity: history at setup + max_steps.
    int32_t* d_penalty_ring_ = nullptr;  // device penalty ring buffer
    int* d_penalty_count_ = nullptr;     // [1] device-side total penalty token count
    int penalty_capacity_ = 0;           // ring slots

    // Mapped pinned memory for zero-copy host readback. The four buffers below are EITHER views
    // into a graph-slot lease (pool-owned) or owned here when the pool declines; owners are these
    // T5b buffers, so "did I own this?" is answered by the type, not by which teardown branch
    // you are in (memory/host_pinned.h).
    PinnedBuffer owned_ring_, owned_step_counter_, owned_burst_done_, owned_decode_scratch_;
    int32_t* h_ring_buffer_ = nullptr;      // host pointer to ring buffer
    int32_t* d_ring_buffer_ = nullptr;      // device pointer to same ring buffer
    int* h_step_counter_ = nullptr;         // host pointer to step counter mirror
    int* d_step_counter_mapped_ = nullptr;  // device pointer to mapped step counter
    // Burst-done flag, published by post_decode_step_kernel's stop path (the
    // only WHILE-loop exit). cudaStreamQuery reports the stream idle while a
    // conditional WHILE graph is still iterating on this platform, so the
    // host must not use it to decide teardown.
    int* h_burst_done_ = nullptr;           // host pointer to done flag
    int* d_burst_done_mapped_ = nullptr;    // device pointer to same flag
    // Dedicated scratch for forward_decode_async's per-iteration D2H token copy: must not alias
    // h_step_counter_, or a polling host could read the transient token id as the step counter
    // and over-read the ring.
    int32_t* h_decode_scratch_ = nullptr;

    // T2 slot backing every pointer above (A7 step 5.3): when the lease is valid nothing here is
    // individually owned and cleanup() only returns the lease; when the pool declines, setup()
    // allocates and cleanup() frees. Pointers are identical either way.
    GraphSlotLease slot_;
    // The fallback allocations behind the device pointers above (up to 14), empty when
    // slot-backed: setup() adopts each all-or-none call here, cleanup() clears the list.
    std::vector<DeviceOwned<void>> owned_dev_;
    template <typename... R>
    [[nodiscard]] cudaError_t alloc_owned_(R... reqs) {
        const cudaError_t err = device_alloc_all(reqs...);
        if (err == cudaSuccess)
            (owned_dev_.emplace_back().adopt(*reqs.ptr, reqs.bytes, nullptr), ...);
        return err;
    }

    Config config_;
    int last_read_step_ = 0;
    bool launched_ = false;
    // I3: graph_epoch() at setup(); rearm() and launch() refuse under another epoch, the caller
    // tears down and runs a full setup() (rearm) or decodes per step (launch).
    uint64_t captured_epoch_ = 0;
};

// Advance the device-side decode cursor for the pipelined constrained loop:
// (*d_pos)++ and (*d_ctx)++ after a token was sampled, so the next (already
// enqueued) forward replay reads the new position without host involvement.
void launch_pipeline_advance(int* d_pos, int* d_ctx, cudaStream_t stream);

}  // namespace imp
