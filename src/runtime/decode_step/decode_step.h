#pragma once

// The batched decode step (was Engine::step_decode and its sub-phases): per-row KV block and the >90 %
// valve, the speculative verify routing (#1003 round-robin), the forward through the per-batch-size
// graph pool, sampling, token distribution, the async-loop / constrained-pipeline hand-off, and the
// pipelined step's deferred release. Held by value in Engine after the components it drives; reads
// engine state through EngineServices and Wiring references, never an Engine*.

#include "runtime/batch.h"
#include "runtime/decode_graph/decode_graph_runner.h"
#include "runtime/engine_services.h"
#include "memory/vram_owned.h"
#include "runtime/spec/joint_verify.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace imp {

struct Request;
struct Tensor;
struct InferenceState;
struct PenaltyHistory;
class Scheduler;
class Tokenizer;
class GraphGate;
class SpecDecoder;
class SpecVerifyDriver;
class StopAndSnapshot;
class RequestSteering;
class MropeBinder;
class OutputCapture;
class KvPressure;
class SerialPrefill;
class RequestTeardown;

class DecodeStep {
public:
    static constexpr int kMaxGraphPoolSize = DecodeGraphRunner::kMaxGraphPoolSize;

    // Engine members the step reads or writes, bound in Engine's member initializer.
    struct Wiring {
        std::vector<std::shared_ptr<Request>>& decode_batch;         // this step's decoders (scheduler)
        const std::vector<std::shared_ptr<Request>>& prefill_batch;  // this step's ingests
        const std::unique_ptr<Scheduler>& scheduler;
        GPUBatchPool& batch_pool;
        std::span<CudaGraphRunner, kMaxGraphPoolSize> graph_pool;  // index = n_sequences - 1
        const VramOwned<int>& d_ssm_seq_slots;                     // batched GDN decode slot table
        std::vector<int>& h_ssm_seq_slots;
        PenaltyHistory& penalty_hist;                   // shared with the batched verify
        std::atomic<uint64_t>& kv_pressure_rejections;  // shared with the prefill cancels
        const int& kv_ahead_tokens;                     // EngineInitPlan: KV rows ahead of a step
        const int& swa_burst_cap;                       // SWA group's sized burst span
        const bool& experts_on_host;
        RuntimeConfig& runtime_config;  // the batched verify clamps speculative.mtp_batch_verify_k
        GraphGate& graphs;
        DecodeGraphRunner& graph;
        SpecDecoder& spec;
        SpecVerifyDriver& spec_verify;
        StopAndSnapshot& stop;
        RequestSteering& steering;
        MropeBinder& mrope;
        OutputCapture& output;
        KvPressure& kv_pressure;
        const SerialPrefill& serial;
        RequestTeardown& teardown;
    };

    DecodeStep(EngineServices svc, const Wiring& w);
    DecodeStep(const DecodeStep&) = delete;
    DecodeStep& operator=(const DecodeStep&) = delete;

    // Process all decode requests in the step's decode batch.
    void step_decode(cudaStream_t stream);
    // One decoder: KV block for this step's token, SWA window, StreamingLLM valves. False = cancelled,
    // skip it this step. Idempotent; shared with the mixed step's riders.
    [[nodiscard]] bool prepare_kv(std::shared_ptr<Request>& req, int kv_bs);
    // Mixed step: the riders' logits rows sampled and delivered by the decode path; no async-loop launch.
    void deliver_riders(InferenceState& state, std::vector<std::shared_ptr<Request>>& riders,
                        const Tensor& logits, cudaStream_t stream);
    // Collect + process an in-flight pipelined step and release deferred KV. MUST run before any external
    // KV free while a chained step may be in flight (cancel_request does), and before prefill work.
    void drain_pipeline();
    // Exception-path variant: drops the in-flight step without waiting on the (possibly poisoned) device;
    // still runs the deferred KV releases.
    void abandon_pipeline();
    // Graph-loop regions of the serving metadata pool (Engine::init_serving_metadata_pool_); unbound =
    // each burst allocates its tables.
    void bind_pool(const DecodeGraphRunner::LaunchInputs& views) noexcept { pool_views_ = views; }

private:
    // Recurrent decode time slice when batched GDN decode has no slot table: a rotation re-captures the
    // decode graph for the next state slot (~10-20 ms); 128 tokens keep that at ~1-2 % of decode time.
    static constexpr int kHybridDecodeQuantum = 128;

    // Speculative verify glue over spec_verify_: true when it handled this decode step. A hard stop is
    // finished between the accept loop and the settle. min_draft > 0 (#1003 batch-RR): soft-decline.
    [[nodiscard]] bool step_spec_verify_(std::shared_ptr<Request>& req, cudaStream_t stream,
                                         int min_draft = 0);
    [[nodiscard]] bool step_spec_verify_batched_(std::vector<std::shared_ptr<Request>>& batch,
                                                 cudaStream_t stream);
    // prepare_kv's exhaustion branch: swap out, else cancel the row. Returns false.
    [[nodiscard]] bool decode_kv_exhausted_(std::shared_ptr<Request>& req, int blocks_needed, int blocks_have,
                                            int ctx_len);
    // The >90 % valve (kv_pressure_.valve_check) plus the graph demotion or promotion it decided.
    // rescues: on an append that found the pool dry, arm and evict before the cancel; true = freed.
    void kv_valve_check_();
    [[nodiscard]] bool kv_valve_rescues_(Request& req, int kv_bs);
    // Populates `state` from the uploaded batch: residual metadata, sampling params, recurrent state,
    // constrainers. needs_logprobs / needs_constrained: what the outputs pass must do.
    void decode_build_inference_state_(GPUBatch& gpu_batch,
                                       std::vector<std::shared_ptr<Request>>& valid_decode, int max_ctx,
                                       cudaStream_t dec_stream, InferenceState& state, bool& needs_logprobs,
                                       bool& needs_constrained);
    // Pool graph for n_seq rows: graphs on, pool slot exists, and no 2+ row F16-expert MoE (B-170).
    [[nodiscard]] bool decode_graph_usable_(int n_seq) const;
    // Build batched decode state, run the forward, sample tokens.
    void step_decode_forward(std::vector<std::shared_ptr<Request>>& valid_decode, cudaStream_t dec_stream);
    // One token per decode row of `logits` (row i = valid_decode[i]) with each request's own sampling
    // state (async batched sampler, device penalty histories, per-row constraints, sync-only rows).
    std::vector<int32_t> sample_decode_rows_(InferenceState& state,
                                             std::vector<std::shared_ptr<Request>>& valid_decode,
                                             const Tensor& logits, cudaStream_t dec_stream);
    // Logprobs, token distribution; allow_loop = false: never hand a single decoder to the async graph
    // loop or the constrained pipeline (the mixed step's riders).
    void step_decode_process_outputs(std::vector<std::shared_ptr<Request>>& valid_decode,
                                     const std::vector<int32_t>& tokens, const Tensor& decode_logits_out,
                                     bool needs_logprobs, bool needs_constrained, cudaStream_t dec_stream,
                                     bool allow_loop = true);
    // One decode row's sampled token: append, phrase check, think state, FSM, finish.
    void decode_append_row_(std::shared_ptr<Request>& req, int32_t next_token, Tokenizer* tok,
                            cudaStream_t stream);
    // Banned phrases glue (StopAndSnapshot::phrase_after_append decides): drains the pipeline, resyncs
    // the penalty history, then rewinds. true = rewound to the phrase start.
    [[nodiscard]] bool phrase_after_append_(Request& req, cudaStream_t stream);
    // Steady state while a pipelined step is in flight: enqueue N+1 (composition unchanged) or drain,
    // then collect + process the in-flight step. Always completes one decode step.
    void step_decode_pipeline_(cudaStream_t stream);
    // Deferred releases once no chained step references those rows' KV.
    void pipeline_run_deferred_releases_();
    // The init-time inputs of the graph launches (pool views, SWA burst cap, host experts).
    [[nodiscard]] DecodeGraphRunner::LaunchInputs launch_inputs_() const;

    EngineServices svc_;
    std::vector<std::shared_ptr<Request>>& sched_decode_batch_;
    const std::vector<std::shared_ptr<Request>>& sched_prefill_batch_;
    const std::unique_ptr<Scheduler>& scheduler_;
    GPUBatchPool& decode_batch_pool_;
    std::span<CudaGraphRunner, kMaxGraphPoolSize> decode_graph_pool_;
    const VramOwned<int>& d_ssm_seq_slots_;
    std::vector<int>& h_ssm_seq_slots_;
    PenaltyHistory& penalty_hist_;
    std::atomic<uint64_t>& kv_pressure_rejections_;
    const int& kv_ahead_tokens_;
    const int& swa_burst_cap_;
    const bool& experts_on_host_;
    RuntimeConfig& runtime_config_;
    GraphGate& graphs_;
    DecodeGraphRunner& graph_;
    SpecDecoder& spec_;
    SpecVerifyDriver& spec_verify_;
    StopAndSnapshot& stop_;
    RequestSteering& steering_;
    MropeBinder& mrope_;
    OutputCapture& output_;
    KvPressure& kv_pressure_;
    const SerialPrefill& serial_;
    RequestTeardown& teardown_;
    JointVerify joint_;  // after stop_, spec_, spec_verify_

    BatchBuilder decode_builder_;
    std::vector<int> padded_block_table_;
    std::vector<int> padded_swa_block_table_;
    std::vector<std::shared_ptr<Request>> valid_decode_;
    std::vector<int> h_seq_ids_;  // per decode row: request id
    DecodeGraphRunner::LaunchInputs pool_views_{};
    int last_decode_max_blocks_per_graph_[kMaxGraphPoolSize] = {};
    // pow2-bucketed context HIGH-WATER MARK at the last (re)capture: the decode-attention launch topology
    // (split-K num_splits, GQA vs split kernel) derives from max_context_len on the HOST, so a graph
    // captured at a small context replays a stale topology at a much larger one (#948 IMA). Monotonic.
    int last_decode_max_ctx_per_graph_[kMaxGraphPoolSize] = {};
    // Request-id key of the batch at the last (re)capture; read under runtime.deterministic only.
    uint64_t last_decode_batch_key_per_graph_[kMaxGraphPoolSize] = {};
    // InferenceState::lm_head_argmax_only and its ban list at the last (re)capture, 0 = full head.
    uint64_t last_screen_key_per_graph_[kMaxGraphPoolSize] = {};
    // Recurrent slot whose state pointers the decode graph pool captured: a replay for a request in a
    // DIFFERENT slot would read/write the wrong sequence's state, so a slot change re-captures.
    int decode_graph_recurrent_slot_ = -1;
    // Hybrid decode fairness: round-robin rotation of the batch-1 recurrent decode (quantum-based).
    int hybrid_active_req_ = -1;          // request id currently holding the decode slice
    int hybrid_slice_start_ = 0;          // its output_tokens.size() at slice start
    bool hybrid_decode_waiting_ = false;  // other hybrid requests wait this step
    // #1003: id of the request that ran the last verify turn at batch > 1 (cyclic id order).
    int spec_rr_last_id_ = -1;
    // Adaptive yield cadence: the pipeline breaks its chain every this many steps to offer a verify
    // turn; doubles (up to 64) on an empty turn, resets to 8 on a successful verify.
    int spec_rr_yield_interval_ = 8;
    // One-time diagnoses per engine (audit C-12): a swapped-in model logs them again.
    struct LogLatches {
        bool spec_gate = false;         // why n-gram speculation is off
        bool pipeline_entered = false;  // first eligible batch entered or declined the pipeline
    };
    LogLatches log_latch_;
};

}  // namespace imp
