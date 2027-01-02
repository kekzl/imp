#pragma once

// The speculative verify drivers (B-172 step 10a): per-step gates, the single-stream verify
// (spec_driver_ngram.cpp) and the bound batched verify (spec_driver_batched.cpp). Held by value in Engine
// after graph_; binds stop_, spec_, graph_. A hard stop in the accept loop comes back as a decision:
// Engine finishes the request, then calls settle / batch_settle (the finish order is unchanged).

#include "exec/inference_state.h"
#include "memory/vram_owned.h"
#include "runtime/draft_tree.h"
#include "runtime/engine_services.h"
#include "runtime/ngram_draft.h"
#include "runtime/spec_accept.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace imp {

struct Request;
class StopAndSnapshot;
class SpecDecoder;
class DecodeGraphRunner;
class CudaGraphRunner;
struct PenaltyHistory;
class RequestSteering;

class SpecVerifyDriver {
public:
    // kBurst: Engine launches the bounded loop burst. kFinish: Engine finishes the request, then settle().
    enum class Verdict : uint8_t { kDeclined, kBurst, kAccepted, kFinish };

    // Verify chunk geometry. Linear: [t0, d1..dK], positions p0..p0+K. mc (route a): one (1 + mc_depth)-row
    // group per candidate; K doubles as the stats/economics depth (winner-depth proxy in mc mode).
    struct Chunk {
        int32_t t0 = 0;
        int p0 = 0;
        int K = 0;
        int kv_bs = 0;
        bool mc_on = false;
        int mc_depth = 0;
        int mc_rows_per_cand = 0;  // 1 + mc_depth in mc mode, else 0
        int chunk_len = 0;         // real rows
        bool capture_on = false;
        int chunk_pad = 0;     // forwarded rows: the capture bucket when captured
        int ctx_len = 0;       // context including the full (padded) chunk
        int mc_bp = 0;         // first block index the mc rows write
        int mc_n_priv = 0;     // private blocks per candidate
        int mc_priv_base = 0;  // first private block in the table (= blocks needed by the chunk)
        int blocks_target = 0;
        bool tree = false;  // rows 1.. are draft-tree nodes (Step::tree); linear again after the argmax
    };

    // One single-stream verify step, from the draft to the accept loop and on to settle().
    struct Step {
        NgramDraft nd;                         // draft + the history index it came from
        std::vector<std::vector<int32_t>> mc;  // multi-candidate rows (route a, token recycling)
        int mc_depth = 0;
        bool draft_from_mtp = false;
        bool ngram_turn = false;  // n-gram drafts in place of the block drafter (ngram_turn.h)
        DraftTree tree;         // block drafter's tree, nd.tokens = its nodes in chunk order
        std::vector<int> path;  // chunk rows of the verified path (tree only)
        bool draft_from_prediction = false;
        std::chrono::steady_clock::time_point t0;
        Chunk ch;
        bool decode_attn_route = false;  // decode_attn_route_ok, set by plan_
        bool attn_rows_route = false;    // attn_rows_route_ok, set by plan_
        bool swa_table = false;  // SWA sizing with a live SWA table: the chunk uploads it
        bool hybrid = false;
        int rec_slot = -1;
        InferenceState state;
        int recycle_m = 0;
        bool sampled = false;
        int mask_rows = 0;       // sampled constrained: rows masked on the host (0 = none)
        double mask_ms = 0;      // their host mask build wall
        double mask_max_ms = 0;  // the slowest row of them
        int mc_row0 = 0;
        SpecAccept acc;
    };

    // One batched verify step: N requests, T = D + 1 rows each.
    struct Batch {
        std::chrono::steady_clock::time_point t0;
        std::vector<std::shared_ptr<Request>> reqs;
        int n = 0;
        int depth = 0;  // D
        int rows = 0;   // T
        bool solo = false;
        std::vector<int> live, spare;
        std::vector<int32_t> draft;
        std::vector<int> n_draft;
        std::vector<uint8_t> from_mtp;
        // Per-row penalty histories (h_row_hist / _n / _pens of greedy_argmax_all).
        std::vector<const int32_t*> pen_hist;
        std::vector<int> pen_n, pen_slot, pen_need;
        std::vector<float> pen_v;
        bool any_pen = false;
        std::vector<int> p0;
        int max_ctx = 0;
        bool sampled = false;
        long long acc_total = 0, emit_total = 0, drafted_total = 0;
        bool any_mtp = false;
        int full_nd = 0;
        std::vector<int> row0, emitted_of, fold_of, matched_of, id_of;
        SpecAccept acc;  // the group batch_accept just ran
    };

    SpecVerifyDriver(EngineServices svc, StopAndSnapshot& stop, SpecDecoder& spec, DecodeGraphRunner& graph,
                     const CudaGraphRunner& decode_graph0, const bool& experts_on_host,
                     const VramOwned<int>& d_ssm_seq_slots, PenaltyHistory& pen, RequestSteering& steering)
        : svc_(svc),
          stop_(stop),
          spec_(spec),
          graph_(graph),
          decode_graph0_(decode_graph0),
          experts_on_host_(experts_on_host),
          d_ssm_seq_slots_(d_ssm_seq_slots),
          pen_(pen),
          steering_(steering) {}
    SpecVerifyDriver(const SpecVerifyDriver&) = delete;
    SpecVerifyDriver& operator=(const SpecVerifyDriver&) = delete;

    // ── Gates (spec_driver_batched.cpp) ──
    // Which gate refuses this request, or nullptr when none does: a stable gate-name string (#1538, #1539).
    // The n-gram matcher's draft from the request's own tokens, empty when that source is off.
    [[nodiscard]] NgramDraft matcher_draft(Request& req) const;
    // ignore_given_up: the joint verify judges its speed itself (spec/joint_econ.h).
    const char* gate_refusal(const Request& req, bool ignore_think = false,
                             bool ignore_given_up = false) const;
    [[nodiscard]] bool gates_ok(const Request& req, bool ignore_think = false) const;
    // A bounded async-loop burst may launch from the spec hook (mirrors step_decode_process_outputs).
    [[nodiscard]] bool burst_launch_ok(const Request& req) const;
    // Which gate refuses the batched verify for this batch, or nullptr; logged once per reason.
    const char* batch_refusal(const std::vector<std::shared_ptr<Request>>& batch) const;
    // A pipelined plain chain yields for the RR verify (#1003, every rr_yield_interval steps) or the bound
    // batched verify (speculative.mtp_batch_verify). True = end the chain.
    [[nodiscard]] bool pipeline_yields(const std::vector<std::shared_ptr<Request>>& rows,
                                       int rr_yield_interval);

    // ── Single-stream verify (spec_driver_ngram.cpp) ──
    // Draft, chunk, forward, verify argmax, accept loop. min_draft > 0 (#1003 batch-RR): soft-decline a
    // shallower draft. kAccepted / kFinish: call settle() (after RequestTeardown::finish on kFinish).
    [[nodiscard]] Verdict verify(Step& st, std::shared_ptr<Request>& req, cudaStream_t stream, int min_draft);
    // mc winner KV, recycling feed, MTP / DSpark bookkeeping, rollback, hybrid restore, stats, economics.
    void settle(Step& st, std::shared_ptr<Request>& req, bool other_stream_may_reuse, cudaStream_t stream);

    // ── Batched verify (spec_driver_batched.cpp) ──
    // Rows, slots, drafts, penalties, KV, forward, argmax. false = declined (plain decode this step).
    // mtp_batch_verify_k: the config key, which the buffer sizing clamps (SpecVerifier::ensure_batch_bufs).
    [[nodiscard]] bool batch_begin(Batch& b, std::vector<std::shared_ptr<Request>>& batch,
                                   int& mtp_batch_verify_k, cudaStream_t stream);
    // Group g's accept loop. true = hard stop: the caller finishes b.reqs[g], then batch_settle(b, g).
    [[nodiscard]] bool batch_accept(Batch& b, int g, cudaStream_t stream);
    void batch_settle(Batch& b, int g, cudaStream_t stream);
    // Factor-row fold, MTP head pass, price log, stats.
    void batch_end(Batch& b, cudaStream_t stream);

private:
    void draft_(Step& st, Request& req, bool in_batch);
    [[nodiscard]] bool plan_(Step& st, Request& req, cudaStream_t stream);
    [[nodiscard]] bool bind_(Step& st, Request& req, cudaStream_t stream);
    [[nodiscard]] Verdict accept_(Step& st, std::shared_ptr<Request>& req, cudaStream_t stream);
    [[nodiscard]] bool batch_rows_(Batch& b, std::vector<std::shared_ptr<Request>>& batch);
    [[nodiscard]] bool batch_penalties_(Batch& b, cudaStream_t stream);
    [[nodiscard]] bool batch_stage_(Batch& b, cudaStream_t stream);
    [[nodiscard]] bool batch_forward_(Batch& b, cudaStream_t stream);
    [[nodiscard]] bool batch_argmax_(Batch& b, cudaStream_t stream);
    [[nodiscard]] bool batch_decline_(Batch& b, const char* why);
    // A verify left the state after 1 + matched rows in `slot` (role 0 = the live slot already).
    void adopt_slot_(int req_id, int role, int live, int slot);
    void settle_slot_at_stop_(Batch& b, int g, cudaStream_t stream);

    EngineServices svc_;
    StopAndSnapshot& stop_;                 // stop, think state, recurrent slots, banned / stop masks
    SpecDecoder& spec_;                     // draft sources, verifier buffers, MTP, stats
    DecodeGraphRunner& graph_;              // async loop (burst gate, parked slot), pipeline yield counter
    const CudaGraphRunner& decode_graph0_;  // Engine::decode_graph_pool_[0]: graph path availability
    const bool& experts_on_host_;
    const VramOwned<int>& d_ssm_seq_slots_;  // GDN slot table (batched verify gate)
    PenaltyHistory& pen_;                    // device penalty histories shared with the batched decode
    RequestSteering& steering_;  // diagnostics.decode_logits_verify: the forced rows' decode-gate diag
};

}  // namespace imp
