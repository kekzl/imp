// spec_driver_batched.cpp: the per-step verify gates and the batched speculative verify on the GDN hybrid.
// speculative.mtp_sibling (spec_sibling.cpp, mtp_sibling.h): a lone greedy MTP request adds a second group.
//
// One forward per decode step for N requests, D + 1 rows each: the request's
// last emitted token and up to D drafts (D = 1; the bound verify takes
// speculative.mtp_batch_verify_k, up to 8). Group g runs the GDN layers on its
// live slot L_g, commits the (D + 1)-row state into the spare P_g, the 1-row
// state in place into L_g and the states between as factor rows (compute/gdn.h
// out_slots / snap_slots). Accepting all D drafts swaps P_g with L_g on the host,
// accepting k < D folds k factor rows into L_g. No state copies, no replay
// (docs/archive/plans/2026-09-11-batched-mtp-verify.md).
// Attention rows take the decode-attention route with per-row block tables
// and context lengths, the same shape as the multi-candidate chunk.
// Buffers, spare slots and drafts live in spec/spec_batch_verify.cpp (SpecVerifier,
// SpecDecoder::batch_draft); a hard stop returns to Engine (batch_accept), which finishes the request before
// batch_settle.

#include "runtime/spec/spec_verify_driver.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/ssm_state.h"
#include "memory/vram_allocator.h"
#include "model/model.h"
#include "model/mtp_head.h"
#include "runtime/config.h"
#include "core/config/diagnostics.h"
#include "core/config/speculative.h"
#include "runtime/constraint_manager.h"
#include "runtime/engine_internal.h"
#include "compute/gdn_factor.cuh"
#include "runtime/ngram_draft.h"
#include "runtime/penalty_history.h"
#include "runtime/lora/lora_rows_bind.h"
#include "runtime/request.h"
#include "runtime/spec/spec_decoder.h"
#include "runtime/spec_accept.h"
#include "runtime/spec_trace.h"
#include "runtime/spec_verify_factor_rows.h"
#include "runtime/stop/stop_and_snapshot.h"
#include "runtime/stop_mask.h"
#include "runtime/suffix_draft.h"
#include "runtime/think_stop_logic.h"
#include "runtime/decode_graph/decode_graph_runner.h"
#include "runtime/cuda_graph.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <span>

namespace imp {

namespace {
// Per-row conditions the batched verify replicates: rep / freq / presence
// penalties over the unbounded window (per-row device histories), no logit
// shaping, no constraint FSM, no logprobs. Sampling: SpecDecoder::sampling_refusal.
bool batch_verify_row_ok(const Request& r) {
    if ((r.lane_needs_now() & lane_refuses::kBatchVerifyRow) != 0)
        return false;  // a bounded penalty window slides per chunk row; not replicated either
    return r.status == RequestStatus::DECODING && !r.output_tokens.empty();
}

// speculative.mtp_batch_verify refusals that flip from step to step: never logged.
constexpr const char* kAboveBoundRows = "above_bound_rows";
constexpr const char* kTooFewBound = "too_few_bound";

int bound_rows(const std::vector<std::shared_ptr<Request>>& batch, const MtpBind& active,
               const MtpBindPool& pool) {
    return static_cast<int>(std::count_if(batch.begin(), batch.end(),
                                          [&](const auto& r) { return mtp_bound(active, pool, r->id); }));
}

// A lone bound request verifies in the bound batched step, a group of one.
bool bound_solo(const BatchVerifyState& bv, const MtpBind& active, const MtpBindPool& pool,
                const std::vector<std::shared_ptr<Request>>& batch) {
    return bv.bound_only && !batch.empty() &&
           mtp_bound_verify_solo(static_cast<int>(batch.size()), mtp_bound(active, pool, batch[0]->id));
}

// Mode and batch-shape gates ahead of the per-row ones: up to the bound rows (speculative.mtp_batch_verify),
// with a loaded head and enough bound rows; solo = a lone bound request.
const char* batch_mode_refusal(const BatchVerifyState& bv, int rows, int bound, bool head_on, bool solo) {
    if (!bv.bound_only)
        return "off";
    if (rows < 2 && !solo)
        return "batch_of_one";
    if (!head_on || rows > bv.cap_seq)
        return kAboveBoundRows;
    return mtp_bound_verify_fits(bv.cap_seq, rows, bound, solo) ? nullptr : kTooFewBound;
}

bool refusal_logged(const BatchVerifyState& bv, const char* why) {
    return bv.bound_only && why != kAboveBoundRows && why != kTooFewBound;
}

// After drafting: nothing to verify, or (bound verify) too few drafted rows to pay for the pads.
const char* draft_refusal(const BatchVerifyState& bv, int rows, int drafted, bool solo) {
    if (drafted == 0)
        return "no_draft_in_batch";
    return bv.bound_only && !mtp_bound_verify_fits(bv.cap_seq, rows, drafted, solo) ? "too_few_drafts"
                                                                                    : nullptr;
}

// Group g's T rows: t0 at p0, then its nd drafts; rows past them are pads (token t0, attending one token).
void stage_group_rows(int32_t* tok, int32_t* pos, int32_t* ctx, int T, int g, int32_t t0, const int32_t* dr,
                      int nd, int p0) {
    for (int j = 0; j < T; ++j) {
        const size_t r = (static_cast<size_t>(T) * g) + j;
        const bool pad = j > nd;
        tok[r] = j == 0 || pad ? t0 : dr[j - 1];
        pos[r] = p0 + j;
        ctx[r] = pad ? 1 : p0 + 1 + j;
    }
}

// Step price per request count, logged every 100 verify steps: forward + argmax (host wall through the argmax
// sync), the MTP head pass after it (feed, drafts, sync) and the tokens emitted per step.
void log_step_price(int n, int rows_per_req, double fwd_ms, double head_ms, long long emitted) {
    constexpr int kMaxN = 8;
    struct Price {
        double fwd_ms = 0.0, head_ms = 0.0;
        long long steps = 0, emitted = 0;
    };
    static Price price[kMaxN + 1];
    static long long total = 0;
    Price& p = price[std::clamp(n, 0, kMaxN)];
    p.fwd_ms += fwd_ms;
    p.head_ms += head_ms;
    p.emitted += emitted;
    p.steps++;
    if (++total % 100 != 0)
        return;
    for (int i = 2; i <= kMaxN; ++i) {
        const Price& q = price[i];
        if (q.steps > 0)
            IMP_LOG_INFO(
                "spec-batch price: %d requests x %d rows, %lld steps: forward+argmax %.2f ms, head %.2f "
                "ms, %.2f tokens/step",
                i, rows_per_req, q.steps, q.fwd_ms / q.steps, q.head_ms / q.steps,
                static_cast<double>(q.emitted) / q.steps);
    }
}

// Every row of group g attends through the request's block table.
void stage_group_tables(int32_t* tab, int table_cap, int T, int g, const std::vector<int>& bt) {
    for (int j = 0; j < T; ++j)
        std::copy(bt.begin(), bt.end(), tab + (((static_cast<size_t>(T) * g) + j) * table_cap));
}

// speculative.mtp_sibling: group 1 = [t0, alt, pads] on the live slot, committing and snapshotting into S1,
// its rows' K/V into the private tail blocks; group 0 snapshots into S0. Nobody writes the live slot.
void stage_sibling_group(int32_t* h, int32_t* h_tab, int cap_rows, int cap_seq, int table_cap, int T,
                         const SpecVerifyDriver::Batch& b, const std::vector<int>& bt) {
    int32_t* h_seq = h + (3ull * cap_rows);
    int32_t* h_out = h_seq + cap_seq;
    int32_t* h_snap = h_out + cap_seq;
    stage_group_rows(h, h + cap_rows, h + (2ull * cap_rows), T, 1, b.reqs[0]->output_tokens.back(),
                     &b.sib.alt, 1, b.p0[0]);
    h_seq[1] = b.live[0];
    h_out[1] = b.sib.s1;
    h_snap[1] = b.sib.s1;
    h_snap[0] = b.sib.s0;
    stage_group_tables(h_tab, table_cap, T, 1, bt);
    mtp_sibling_alias_tables(h_tab + (static_cast<size_t>(T) * table_cap), table_cap, T, b.sib.kv, bt.data());
}

bool batch_cuda_ok(cudaError_t err, const char* op) {
    if (err != cudaSuccess) {
        IMP_LOG_ERROR("spec-batch: %s failed: %s", op, cudaGetErrorString(err));
        return false;
    }
    return true;
}

// Group KV up to blocks_needed, growing the pool toward its ceiling on exhaustion. false = exhausted, or
// the table outgrew the staged row-table stride (table_cap).
bool grow_group_kv(KVCacheManager& kvm, KVCache* kv, int seq, int blocks_needed, int table_cap) {
    while (static_cast<int>(kvm.block_table(seq).size()) < blocks_needed) {
        int nb = kvm.append_block(seq);
        if (nb < 0 && kv != nullptr) {
            const int have = kv->total_blocks();
            if (kv->ceiling_blocks() > have) {
                kv->try_grow_to_now(have + std::max(64, have / 4));
                nb = kvm.append_block(seq);
            }
        }
        if (nb < 0)
            return false;
    }
    return static_cast<int>(kvm.block_table(seq).size()) <= table_cap;
}

// Groups [0, upto) back to their pre-step KV length.
void rollback_groups(KVCacheManager& kvm, const SpecVerifyDriver::Batch& b, int upto) {
    for (int h = 0; h < upto; ++h)
        kvm.rollback(b.reqs[h]->id, b.p0[h]);
}
}  // namespace

// Whether a bounded async-loop burst may be launched directly from the spec
// hook (mirrors the launch conditions in step_decode_process_outputs).
bool SpecVerifyDriver::burst_launch_ok(const Request& req) const {
    // IMP_SPEC_TRACE: dump every term. The launch decision decides WHICH
    // kernel mix (loop vs pooled/eager) serves the next tokens, so an
    // asymmetric term here shows up as a greedy flip between requests.
    if (svc_.rc.diagnostics->spec_trace) {
        IMP_LOG_INFO(
            "[burst-ok?] req=%d out=%zu pool_avail=%d offload=%d graphs=%d setup=%d parked=%d "
            "think=%d think_end=%d status=%d",
            req.id, req.output_tokens.size(), (int)decode_graph0_.graph_path_available(),
            (int)(svc_.offload_mgr != nullptr), (int)svc_.rt.cuda_graphs,
            (int)graph_.loop().runner.is_setup(), (int)graph_.loop().parked_req_id, (int)req.in_think_block,
            (int)stop_.vocab().think_end_id, (int)req.status);
    }
    if (!decode_graph0_.graph_path_available() || svc_.offload_mgr || !svc_.rt.cuda_graphs)
        return false;
    // A runner that is setup but NOT parked is in flight: blocked. Parked
    // for a DIFFERENT request is fine: DecodeGraphRunner::launch_loop tears the
    // stale park down and rebuilds (a parked warmup request would otherwise
    // lock every later server request out of the loop entirely).
    if (graph_.loop().runner.is_setup() && graph_.loop().parked_req_id < 0)
        return false;
    // Text-fallback think tracking needs host-side per-token matching.
    if (req.in_think_block && stop_.vocab().think_end_id < 0)
        return false;
    if (req.output_tokens.empty() || req.status != RequestStatus::DECODING)
        return false;
    return true;
}

// Which gate refuses this request, or nullptr when none does.
//
// Split out of gates_ok so "why is speculation off" (#1538,
// #1539) can be answered by grepping a stable gate-name string instead of
// re-deriving this function from a log line.
const char* SpecVerifyDriver::gate_refusal(const Request& req, bool ignore_think) const {
    if (req.spec_ngram_given_up)
        return "given_up";
    // Greedy: verify compares argmax tokens; sampled: drawn tokens (spec/spec_sampled.cpp).
    if (const char* why = spec_.sampling_refusal(req))
        return why;
    // rep/freq/presence penalties are replicated in the verify
    // (greedy_argmax_all) for the unbounded window; a bounded repeat_last_n
    // window slides per chunk row and is not replicated: stay eager there.
    const LaneNeeds needs = req.lane_needs_now();
    if ((needs & lane_refuses::kNgramWindow) != 0)
        return "bounded_repeat_window";
    // Logit-shaping the verify chunk does not replicate disqualifies.
    if ((needs & lane_refuses::kNgramShaping) != 0)
        return "logit_shaping";
    if ((needs & lane_refuses::kNgramHostLogits) != 0 ||
        SpecDecoder::constrained_refused(req, *svc_.rc.speculative))
        return "constrained_decode";  // greedy rows mask-checked, sampled rows masked
                                      // (spec/spec_constrained.cpp)
    // Think budget forces tokens INSIDE the think block (loop/host-side);
    // verify runs only outside it, since think interior loop bursts handle
    // the budget device-side. Exception: an MTP-bound request runs the
    // interior eager already (a loop burst would desync the MTP cache for
    // the rest of the generation, #847), so verifies between forcing points
    // are legal there; the accept loop ends a chunk at the budget (spec_accept_rows think_left).
    if (!ignore_think && req.think_budget > 0.0f && req.in_think_block) {
        if (!spec_.mtp().holds_eager(req))
            return "think_budget_in_block";
        // Forcing due: the eager step must run NOW to force </think>; a
        // verify would emit past the exhausted budget instead.
        if (stop_.think_tokens_left(req) == 0)
            return "think_budget_in_block";
    }
    if (req.status != RequestStatus::DECODING || req.output_tokens.empty())
        return "not_decoding";
    // Recurrent state (SSM/GDN) advances on every forwarded token. The
    // hybrid verify path (speculative.hybrid) rides SSMState's contiguous
    // per-sequence slab for snapshot/restore.
    if (svc_.ssm_state && !svc_.rc.speculative->hybrid)
        return "recurrent_without_hybrid";
    // MoE speculation engages only for native-NVFP4 experts: the batched
    // verify forward reads the NVFP4 expert cache directly. GGUF-MoE verify
    // re-dequants every activated expert per step, which is net-negative, so
    // those stay on the async conditional-graph loop (as does everything
    // when speculative.moe=false).
    if (!spec_.model_capable())
        return "model_not_capable";
    return nullptr;
}

bool SpecVerifyDriver::gates_ok(const Request& req, bool ignore_think) const {
    return !stop_.think_closer_pending(req) && gate_refusal(req, ignore_think) == nullptr;
}

// A verify left the state after 1 + matched rows in `live` (bound_verify_kept_slot: the spare on a full
// accept; mtp_sibling_slot_plan): it becomes the request's live slot, `spare` its spare.
void SpecVerifyDriver::adopt_slot_(int req_id, int old_live, int live, int spare) {
    BatchVerifyState& bv = spec_.verifier().bv();
    svc_.recurrent_slot_of[req_id] = live;
    bv.spare_of[req_id] = spare;
    // A parked graph loop of the request baked the old live slot.
    if (live != old_live && graph_.loop().parked_req_id == req_id) {
        graph_.loop().runner.cleanup();
        graph_.release_async_block_tables();
        graph_.loop().parked_req_id = -1;
    }
}

// Which gate refuses the batched verify for this batch, or nullptr. Logged
// once per reason: a batch that never verifies must not look like one that
// does (the pipeline gates had the same blind spot, #1646).
const char* SpecVerifyDriver::batch_refusal(const std::vector<std::shared_ptr<Request>>& batch) const {
    const BatchVerifyState& bv = spec_.verifier().bv();
    const char* why = [&]() -> const char* {
        if (!svc_.ssm_state)
            return "off";
        if (const char* mode = batch_mode_refusal(bv, static_cast<int>(batch.size()),
                                                  bound_rows(batch, spec_.mtp().active(), spec_.mtp().pool()),
                                                  spec_.mtp().enabled(),
                                                  bound_solo(bv, spec_.mtp().active(), spec_.mtp().pool(),
                                                             batch)))
            return mode;
        if (svc_.ssm_state->n_reserved() <= 0)
            return "no_spare_slots";
        if (svc_.swa_sizing_active || svc_.rt.streaming_kv)
            return "swa_or_streaming_kv";
        if (!d_ssm_seq_slots_)
            return "no_gdn_slot_table";
        // A think budget whose forcing is due needs the eager step (it forces
        // </think>); any such row sends the whole batch to the plain step.
        for (const auto& r : batch) {
            if (r->status != RequestStatus::DECODING)
                continue;
            if (!batch_verify_row_ok(*r))
                return "row_shaped";
            if (const char* sampled = spec_.sampling_refusal(*r))
                return sampled;
            if (stop_.think_closer_pending(*r))
                return "think_forcing_due";
            if (r->think_budget > 0.0f && r->in_think_block &&
                think_logic::should_force_think_end(r->think_budget, stop_.vocab().think_end_id,
                                                    r->max_tokens, r->output_tokens,
                                                    stop_.vocab().think_start_id, r->started_in_think,
                                                    svc_.rc.runtime.think_answer_reserve,
                                                    svc_.rc.runtime.think_max_tokens, r->think_budget_tokens))
                return "think_forcing_due";
        }
        return nullptr;
    }();
    if (why != nullptr && batch.size() >= 2 && bv.last_refusal != why && refusal_logged(bv, why)) {
        bv.last_refusal = why;
        IMP_LOG_INFO("spec-batch: batched verify refused by '%s' (n=%zu)", why, batch.size());
    }
    return why;
}

// A pipelined plain chain never reaches the per-step verify entries: #1003 yields it periodically for the
// round-robin spec verify (dense models), speculative.mtp_batch_verify when the bound rows could verify
// together (every yield_every-th continuation).
bool SpecVerifyDriver::pipeline_yields(const std::vector<std::shared_ptr<Request>>& rows,
                                       int rr_yield_interval) {
    BatchVerifyState& bv = spec_.verifier().bv();
    if (bv.bound_only && ++bv.since_yield >= bv.yield_every) {
        bv.since_yield = 0;
        if (batch_refusal(rows) == nullptr)
            return true;
    }
    if (svc_.ssm_state || ++graph_.pipe().steps_since_spec_yield < rr_yield_interval)
        return false;
    graph_.pipe().steps_since_spec_yield = 0;
    return std::any_of(rows.begin(), rows.end(), [this](const auto& r) {
        return r->status == RequestStatus::DECODING && spec_.any_drafter_enabled(*r) &&
               !r->spec_ngram_given_up;
    });
}

bool SpecVerifyDriver::batch_decline_(Batch& b, const char* why) {
    BatchVerifyState& bv = spec_.verifier().bv();
    bv.yield_every = std::min(64, 2 * bv.yield_every);
    if (bv.last_refusal != why) {
        bv.last_refusal = why;
        IMP_LOG_INFO("spec-batch: step declined by '%s' (n=%d)", why, b.n);
    }
    return false;
}

bool SpecVerifyDriver::batch_begin(Batch& b, std::vector<std::shared_ptr<Request>>& batch,
                                   int& mtp_batch_verify_k, cudaStream_t stream) {
    BatchVerifyState& bv = spec_.verifier().bv();
    b.t0 = std::chrono::steady_clock::now();
    if (!spec_.verifier().ensure_batch_bufs(mtp_batch_verify_k, stream))
        return false;
    if (!batch_rows_(b, batch))
        return false;

    // Drafts. A batch without a single draft is a plain decode step.
    const int N = b.n, D = b.depth;
    b.draft.assign(static_cast<size_t>(N) * D, -1);
    b.n_draft.assign(N, 0);
    b.from_mtp.assign(N, 0);
    int n_drafted = 0;
    for (int g = 0; g < N; ++g) {
        bool mtp = false;
        b.n_draft[g] = spec_.batch_draft(*b.reqs[g], D, b.draft.data() + (static_cast<size_t>(g) * D), mtp);
        b.from_mtp[g] = mtp ? 1 : 0;
        n_drafted += static_cast<int>(b.n_draft[g] > 0);
    }
    if (const char* why = draft_refusal(bv, N, n_drafted, b.solo))
        return batch_decline_(b, why);
    sibling_decide_(b);
    const bool ok = batch_penalties_(b, stream) && batch_stage_(b, stream) && batch_forward_(b, stream) &&
                    batch_argmax_(b, stream);
    if (!ok)
        sibling_return_(b);
    return ok;
}

bool SpecVerifyDriver::batch_rows_(Batch& b, std::vector<std::shared_ptr<Request>>& batch) {
    BatchVerifyState& bv = spec_.verifier().bv();
    // The resolved batch: runtime.max_batch_size 0 = auto (a default server) took no row at all.
    const int max_bs = std::min(svc_.rt.max_batch_size, bv.cap_seq);
    for (auto& r : batch) {
        if (static_cast<int>(b.reqs.size()) >= max_bs)
            break;
        if (r->status != RequestStatus::DECODING || r->output_tokens.empty())
            continue;
        b.reqs.push_back(r);
    }
    b.n = static_cast<int>(b.reqs.size());
    b.solo = bound_solo(bv, spec_.mtp().active(), spec_.mtp().pool(), b.reqs);
    if (b.n + static_cast<int>(b.solo) < 2)
        return batch_decline_(b, "fewer_than_two_decoding");

    // Slots: the live one must exist (acquired at prefill), the spare is
    // taken now and kept for the request's lifetime.
    // Rows per request: the last token plus up to D drafts (D >= 2 only on the bound verify).
    b.depth = bound_verify_stage_depth(bv, b.n);
    b.rows = b.depth + 1;
    b.live.assign(b.n, 0);
    b.spare.assign(b.n, 0);
    for (int g = 0; g < b.n; ++g) {
        b.live[g] = stop_.decode_slot(b.reqs[g]->id);
        if (b.live[g] < 0)
            return batch_decline_(b, "no_live_slot");
        b.spare[g] = spec_.verifier().acquire_spare_slot(b.reqs[g]->id);
        if (b.spare[g] < 0)
            return batch_decline_(b, "spare_slot_unavailable");
    }
    return true;
}

// Per-row penalties use the sampler's device history slots (host
// output_tokens is the truth). Row T*g + j penalizes the history (ends
// with t0) plus drafts 0..j-1 (written at the slot's end below); emitted
// tokens land there afterward, keeping the slot in sync.
bool SpecVerifyDriver::batch_penalties_(Batch& b, cudaStream_t stream) {
    const int N = b.n, T = b.rows;
    b.pen_hist.assign(static_cast<size_t>(T) * N, nullptr);
    b.pen_n.assign(static_cast<size_t>(T) * N, 0);
    b.pen_slot.assign(N, -1);
    b.pen_need.assign(N, 0);
    b.pen_v.assign(static_cast<size_t>(3 * T) * N, 0.0f);
    for (int g = 0; g < N; ++g) {
        const Request& req = *b.reqs[g];
        const bool needs = req.repetition_penalty != 1.0f || req.frequency_penalty != 0.0f ||
                           req.presence_penalty != 0.0f;
        if (!needs)
            continue;
        const int need = static_cast<int>(req.output_tokens.size());
        if (!pen_.d || pen_.slots <= 0 || need + T > pen_.cap)
            return batch_decline_(b, "penalty_history_unavailable");
        const int slot = pen_.slot(req.id, b.reqs);
        if (slot < 0)
            return batch_decline_(b, "penalty_history_unavailable");
        auto& hs = pen_.state[static_cast<size_t>(slot)];
        int32_t* base = pen_.d.get() + (static_cast<size_t>(slot) * pen_.cap);
        if (hs.synced != need) {
            // Full (re)sync: first batch entry of this request or a diverged
            // host history (pageable source, the same copy the plain step does).
            if (cudaMemcpyAsync(base, req.output_tokens.data(), static_cast<size_t>(need) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess)
                return batch_decline_(b, "penalty_history_h2d");
            hs.synced = need;
        }
        b.pen_slot[g] = slot;
        b.pen_need[g] = need;
        for (int j = 0; j < T; ++j) {
            const size_t r = (static_cast<size_t>(T) * g) + j;
            b.pen_hist[r] = base;
            b.pen_n[r] = need + j;
            b.pen_v[(r * 3) + 0] = req.repetition_penalty;
            b.pen_v[(r * 3) + 1] = req.frequency_penalty;
            b.pen_v[(r * 3) + 2] = req.presence_penalty;
        }
        b.any_pen = true;
    }
    return true;
}

// KV blocks for every row of every request (positions p0 .. p0 + D), then the staged rows and tables.
bool SpecVerifyDriver::batch_stage_(Batch& b, cudaStream_t stream) {
    BatchVerifyState& bv = spec_.verifier().bv();
    KVCacheManager& kvm = *svc_.kv_manager;
    const int N = b.n, D = b.depth, T = b.rows;
    const int kv_bs = svc_.kv_cache ? svc_.kv_cache->block_size() : kKVBlockSize;
    b.p0.assign(N, 0);
    for (int g = 0; g < N; ++g) {
        b.p0[g] = b.reqs[g]->context_len() - 1;
        const int blocks_needed = (b.p0[g] + T + kv_bs - 1) / kv_bs;
        if (!grow_group_kv(kvm, svc_.kv_cache, b.reqs[g]->id, blocks_needed, bv.table_cap)) {
            rollback_groups(kvm, b, g + 1);
            return false;
        }
        b.max_ctx = std::max(b.max_ctx, b.p0[g] + T);
        if (b.sib.staged) {  // the sibling's private tail blocks, past the step's own (rollback frees them)
            b.sib.kv = mtp_sibling_kv(b.p0[g], T, kv_bs, blocks_needed);
            const int with_priv = blocks_needed + b.sib.kv.n_priv;
            b.sib.staged = with_priv <= bv.table_cap &&
                           grow_group_kv(kvm, svc_.kv_cache, b.reqs[g]->id, with_priv, bv.table_cap);
        }
    }
    b.sib.staged = b.sib.staged && sibling_borrow_(b, stream);
    b.groups = b.sib.staged ? 2 : N;

    // Stage: [tokens | positions | row ctx lens | seq slots | out slots |
    // snap slots | chunk_len, snap_n], one H2D; row tables, one H2D.
    const int cap_rows = bv.cap_rows, cap_seq = bv.cap_seq, table_cap = bv.table_cap;
    int32_t* h = bv.h_stage.as<int32_t>();
    int32_t* h_tok = h;
    int32_t* h_pos = h + cap_rows;
    int32_t* h_ctx = h + (2ull * cap_rows);
    int32_t* h_seq = h + (3ull * cap_rows);
    int32_t* h_out = h_seq + cap_seq;
    int32_t* h_snap = h_out + cap_seq;
    int32_t* h_misc = h_snap + cap_seq;
    int32_t* h_tab = bv.h_row_tables.as<int32_t>();
    for (int g = 0; g < N; ++g) {
        stage_group_rows(h_tok, h_pos, h_ctx, T, g, b.reqs[g]->output_tokens.back(),
                         b.draft.data() + (static_cast<size_t>(g) * D), b.n_draft[g], b.p0[g]);
        h_seq[g] = b.live[g];
        h_out[g] = b.spare[g];
        h_snap[g] = b.live[g];
        stage_group_tables(h_tab, table_cap, T, g, kvm.block_table(b.reqs[g]->id));
    }
    if (b.sib.staged)
        stage_sibling_group(h, h_tab, cap_rows, cap_seq, table_cap, T, b, kvm.block_table(b.reqs[0]->id));
    h_misc[0] = T;  // real rows per group
    h_misc[1] = 1;  // snapshot row (live slot in place; S0 with the sibling)
    const size_t stage_ints = batch_verify_stage_ints(cap_rows, cap_seq);
    if (!batch_cuda_ok(cudaMemcpyAsync(bv.d_stage.get(), h, stage_ints * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream),
                       "stage H2D") ||
        !batch_cuda_ok(cudaMemcpyAsync(bv.d_row_tables.get(), h_tab,
                                       static_cast<size_t>(T) * b.groups * table_cap * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream),
                       "row tables H2D")) {
        rollback_groups(kvm, b, N);
        return false;
    }
    // The draft tokens behind each penalized request's history (pinned
    // source: the staged chunk tokens).
    for (int g = 0; g < N && b.any_pen; ++g) {
        if (b.pen_slot[g] < 0)
            continue;
        int32_t* base = pen_.d.get() + (static_cast<size_t>(b.pen_slot[g]) * pen_.cap);
        if (!batch_cuda_ok(cudaMemcpyAsync(base + b.pen_need[g], h_tok + (static_cast<size_t>(T) * g) + 1,
                                           static_cast<size_t>(D) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                           stream),
                           "penalty draft H2D")) {
            rollback_groups(kvm, b, N);
            return false;
        }
    }
    return true;
}

bool SpecVerifyDriver::batch_forward_(Batch& b, cudaStream_t stream) {
    SpecVerifier& ver = spec_.verifier();
    BatchVerifyState& bv = ver.bv();
    const int N = b.n, D = b.depth, T = b.rows, G = b.groups;
    // Workspace pinned to the largest batch: every N's graph then bakes the
    // same activation carve, and growing N never reallocates (which would
    // drop every cached graph).
    if (!svc_.executor->workspace().arena().try_resize_workspace(bv.cap_rows, stream)) {
        rollback_groups(*svc_.kv_manager, b, N);
        return false;
    }
    // Graph replay (spec/spec_verify_capture.cpp): one graph per (rows, ctx tier).
    // Everything that varies per step is device data the H2D above refreshed;
    // the split-K grid bakes the tier ceiling.
    const bool capture_on = ver.capture_ready(b.max_ctx, T * G, /*paged_attn=*/true);

    const int cap_rows = bv.cap_rows, cap_seq = bv.cap_seq;
    int32_t* d = bv.d_stage.get();
    int32_t* d_seq = d + (3ull * cap_rows);
    int32_t* d_out = d_seq + cap_seq;
    int32_t* d_snap = d_out + cap_seq;
    int32_t* d_misc = d_snap + cap_seq;
    InferenceState state;
    state.token_ids = d;
    state.positions = d + cap_rows;
    state.n_tokens = T * G;
    state.kv_cache = svc_.kv_cache;
    state.block_tables = bv.d_row_tables.get();
    state.context_lens = d + (2ull * cap_rows);
    state.max_context_len = b.max_ctx;
    state.n_sequences = T * G;
    state.max_blocks_per_seq = bv.table_cap;
    state.is_prefill = true;
    state.prefill_offset = 0;
    state.spec_verify_chunk = true;
    state.skip_lm_head = true;  // greedy_argmax_all below projects every row
    state.chunk_decode_attn = true;
    state.ssm_state = svc_.ssm_state.get();
    state.ssm_seq_id = b.live[0];
    state.ssm_seq_slots = d_seq;
    state.ssm_n_seq = G;  // the sibling: 2 groups of one request, the same graph key as n = 2
    state.ssm_group_verify = true;
    state.ssm_seq_tokens = T;
    state.ssm_out_slots = d_out;
    state.ssm_snap_slots = d_snap;
    // Factor rows: 1 row in place, all T rows into the spare, rows 2 .. D as factor rows + taps by group
    // and level. d_fac is null unless factor_row.
    state.ssm_fac_out = bv.d_fac.get();
    state.ssm_fac_stride = bv.fac_stride;
    state.ssm_fac_layer_stride = bv.fac_layer_stride;
    state.ssm_tap_out = bv.d_tap.get();
    state.ssm_tap_layer_stride = bv.tap_layer_stride;
    state.ssm_tap_levels = bv.factor_row ? D - 1 : 0;
    state.d_chunk_len = d_misc;
    state.d_snap_n = d_misc + 1;
    if (capture_on) {
        state.ctx_capacity = ver.capture_ctx_tier(b.max_ctx, /*paged_attn=*/true);
        state.max_context_len = state.ctx_capacity;
    }

    if (b.sib.staged)  // row 129
        lora_bind_uniform(*svc_.executor, *b.reqs[0], T * G, stream);
    else
        lora_bind_groups(*svc_.executor, std::span(b.reqs.data(), static_cast<size_t>(N)), T, stream);
    Tensor logits_out;
    bool replayed = false;
    if (capture_on && !ver.capture_doomed())
        replayed = ver.captured_forward(state, logits_out, stream);
    if (!replayed) {
        if (ver.capture_doomed()) {
            state.ctx_capacity = 0;
            state.max_context_len = b.max_ctx;
        }
        svc_.executor->forward_logits(state, logits_out, stream);
    }
    return true;
}

// Argmax over every row. Rows of a request inside a budgeted think block
// take the stop mask, the others the plain banned list.
bool SpecVerifyDriver::batch_argmax_(Batch& b, cudaStream_t stream) {
    BatchVerifyState& bv = spec_.verifier().bv();
    GraphExecutor& ex = *svc_.executor;
    const int N = b.n, T = b.rows;
    const int n_rows = T * b.groups;
    std::vector<uint8_t> row_alt(static_cast<size_t>(n_rows), 0);
    bool any_alt = false;
    for (int g = 0; g < b.groups; ++g) {
        if (stop_mask_active(*b.reqs[b.sib.staged ? 0 : g], stop_.vocab().think_end_id)) {
            std::fill_n(row_alt.begin() + (static_cast<ptrdiff_t>(T) * g), T, 1);
            any_alt = true;
        }
    }
    const int32_t* d_ban = stop_.banned_tokens_device(stream);
    const int n_ban = d_ban ? static_cast<int>(stop_.vocab().banned_ids.size()) : 0;
    const int32_t* d_alt = (any_alt && stop_.vocab().stop_mask.n() > 0)
                               ? stop_.vocab().stop_mask.device(svc_.vram, stream)
                               : nullptr;
    const int n_alt = d_alt ? stop_.vocab().stop_mask.n() : 0;
    const std::vector<VerifySampling> row_draw =
        engine_internal::verify_row_draws(b.reqs, T, svc_.model->config().vocab_size);
    b.sampled = !row_draw.empty();
    ex.sampler().set_verify_sampling_rows(row_draw.data(), static_cast<int>(row_draw.size()));
    ex.sampler().greedy_argmax_all({.n_rows = n_rows,
                                    .d_out = bv.d_argmax.get(),
                                    .stream = stream,
                                    .d_banned = d_ban,
                                    .n_banned = n_ban,
                                    .allow_w4a4_head = true,
                                    .d_banned_alt = d_alt,
                                    .n_banned_alt = n_alt,
                                    .h_row_alt = any_alt ? row_alt.data() : nullptr,
                                    .h_row_hist = b.any_pen ? b.pen_hist.data() : nullptr,
                                    .h_row_hist_n = b.any_pen ? b.pen_n.data() : nullptr,
                                    .h_row_pens = b.any_pen ? b.pen_v.data() : nullptr});
    ex.sampler().set_verify_sampling(nullptr);
    int32_t* h_am = bv.h_argmax.as<int32_t>();
    if (!batch_cuda_ok(cudaMemcpyAsync(h_am, bv.d_argmax.get(), static_cast<size_t>(n_rows) * sizeof(int32_t),
                                       cudaMemcpyDeviceToHost, stream),
                       "argmax D2H") ||
        !batch_cuda_ok(cudaStreamSynchronize(stream), "verify sync")) {
        // The forward ran: every live slot already holds the post-t0 state and
        // no token can be emitted for it. A failed D2H on this stream is a
        // dead context; say so rather than pretend the step never happened.
        IMP_LOG_ERROR("spec-batch: verify step lost after the forward; recurrent state and tokens diverge");
        rollback_groups(*svc_.kv_manager, b, N);
        return false;
    }
    b.row0.assign(N, 0);
    b.emitted_of.assign(N, 0);
    b.fold_of.assign(b.groups, 0);
    b.fold_dst = b.live;
    b.fold_dst.resize(b.groups, b.live[0]);
    b.matched_of.assign(N, 0);
    b.id_of.assign(N, 0);
    return true;
}

bool SpecVerifyDriver::batch_accept(Batch& b, int g) {
    auto& req = b.reqs[g];
    const int nd = b.n_draft[g];
    const int32_t* dr = b.draft.data() + (static_cast<size_t>(g) * b.depth);
    const int32_t* h_am = spec_.verifier().bv().h_argmax.as<int32_t>();
    // A hard stop ends the accept loop (spec_accept_rows breaks on it): Engine finishes the request next.
    bool finish = false;
    const auto emit = [&](int, int32_t tok) {
        req->output_tokens.push_back(tok);
        stop_.track_think_state(*req, tok);
        const bool hard_stop = stop_.should_stop(*req, tok) ||
                               static_cast<int>(req->output_tokens.size()) >= req->max_tokens;
        if (req->constraints)
            req->constraints->update(tok);
        finish = hard_stop;
        return hard_stop;
    };
    // speculative.mtp_sibling: group 1 takes the loop when the target at draft 1 is the head's rank-2 token.
    const MtpSiblingAccept r = mtp_sibling_accept_rows(h_am + (static_cast<size_t>(b.rows) * g), b.rows, dr,
                                                       nd, b.sib.staged ? b.sib.alt : -1,
                                                       req->think_budget > 0.0f, req->in_think_block,
                                                       stop_.think_tokens_left(*req), emit);
    b.acc = r.acc;
    b.sib.won = r.won;
    b.sib.matched0 = r.matched0;
    return finish;
}

void SpecVerifyDriver::batch_settle(Batch& b, int g, cudaStream_t stream) {
    BatchVerifyState& bv = spec_.verifier().bv();
    KVCacheManager& kvm = *svc_.kv_manager;
    auto& req = b.reqs[g];
    const int nd = b.n_draft[g];
    const int D = b.depth, T = b.rows;
    const auto [matched, emitted] = b.acc;
    const int32_t* h_am = bv.h_argmax.as<int32_t>();
    // A sibling win emitted alt and group 1 row 1's token: its hidden rows feed the head.
    b.row0[g] = b.sib.won ? T : T * g;
    b.emitted_of[g] = emitted;
    b.matched_of[g] = matched;
    b.id_of[g] = req->id;
    // The binding's economics tally (judged at its lone verifies); a finished request has none.
    if (b.from_mtp[g] && nd > 0)
        if (MtpBind* bind = mtp_find_bind(spec_.mtp().active(), spec_.mtp().pool(), req->id))
            mtp_econ_count(*bind, emitted, nd, /*batched=*/true);
    // diagnostics.mtp_alt_probe, before batch_end's head pass replaces the verified chain.
    spec_.mtp().alt_probe_score(*req, b.from_mtp[g] != 0, engine_internal::greedy_request(*req),
                                {b.draft.data() + (static_cast<size_t>(g) * D), static_cast<size_t>(nd)},
                                h_am + (static_cast<size_t>(T) * g), b.sib.matched0);
    // Device penalty history: the emitted tokens are rows T*g.. of the
    // pinned argmax buffer, in order (the sibling never stages with penalties).
    if (b.pen_slot[g] >= 0 && emitted > 0) {
        int32_t* base = pen_.d.get() + (static_cast<size_t>(b.pen_slot[g]) * pen_.cap);
        auto& hs = pen_.state[static_cast<size_t>(b.pen_slot[g])];
        if (cudaMemcpyAsync(base + b.pen_need[g], h_am + (static_cast<size_t>(T) * g),
                            static_cast<size_t>(emitted) * sizeof(int32_t), cudaMemcpyHostToDevice,
                            stream) == cudaSuccess)
            hs.synced = b.pen_need[g] + emitted;
        else
            hs.synced = -1;
    }
    kvm.touch(req->id);
    // State after 1 + matched rows: the live slot holds row 1 (in-place snapshot), the spare all T rows;
    // taking the spare swaps it with the live slot.
    // Factor rows (D >= 2): 1 .. D - 1 accepted drafts fold their rows into the live slot.
    // The sibling (mtp_sibling_slot_plan): row 1 sits in S0, a win folds group 1's alt row into it.
    const bool done = req->status == RequestStatus::FINISHED;
    if (b.sib.staged) {
        sibling_settle_(b, done, stream);  // before the rollback frees group 1's private KV blocks
    } else {
        b.fold_of[g] = bound_verify_factor_row_folds(bv.factor_row, done, matched, D);
        if (!done && bound_verify_kept_slot(matched, D) == 1)
            adopt_slot_(req->id, b.live[g], b.spare[g], b.live[g]);
    }
    kvm.rollback(req->id, b.p0[g] + 1 + matched);
    if (mtp_bound_verify_full_accept(nd, b.sib.matched0, done))
        b.full_nd = std::max(b.full_nd, nd);
    if (svc_.rc.diagnostics->spec_trace)
        bv.sfx_shadow.trace_step(req->id, b.n, T, nd, matched, emitted, req->output_tokens, done);
    if (nd > 0) {
        req->spec_verifies++;
        req->spec_drafted += nd;
        req->spec_accepted += matched;
        req->spec_emitted += emitted;
        req->spec_consecutive_misses = matched == 0 ? req->spec_consecutive_misses + 1 : 0;
    }
    b.acc_total += matched;
    b.emit_total += emitted;
    b.drafted_total += nd;
    b.any_mtp = b.any_mtp || b.from_mtp[g];
}

void SpecVerifyDriver::batch_end(Batch& b, cudaStream_t stream) {
    BatchVerifyState& bv = spec_.verifier().bv();
    const int N = b.n, D = b.depth, T = b.rows;
    bound_verify_factor_row_fold(svc_.model->config(), *svc_.ssm_state, bv, D - 1, b.fold_dst.data(),
                                 b.fold_of.data(), b.groups, stream);

    // MTP: feed every bound request's emitted pairs and draft its next token
    // in one head pass (the chunk's hidden rows are still in place).
    const auto feed_t0 = std::chrono::steady_clock::now();
    bv.streak = mtp_bound_verify_streak_next(b.full_nd, bv.streak_depth);
    if (spec_.mtp().enabled())
        spec_.mtp().batched_feed(b.reqs, b.row0, b.emitted_of, bv, stream);
    const double fwd_ms = std::chrono::duration<double, std::milli>(feed_t0 - b.t0).count();
    const double head_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - feed_t0).count();
    log_step_price(N, T, fwd_ms, head_ms, b.emit_total);
    sibling_count_(b, fwd_ms);
    spec_trace_emit_batch_step(svc_.rc.diagnostics->spec_trace, T, fwd_ms, head_ms, b.id_of, b.n_draft,
                               b.matched_of, b.emitted_of);
    spec_.record(b.any_mtp, b.drafted_total, b.acc_total, b.emit_total,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b.t0).count(),
                 /*sampled=*/b.sampled);
    static LogOnce logged;
    if (logged.first()) {
        IMP_LOG_INFO("spec-batch: first batched verify n=%d rows=%d drafted=%lld accepted=%lld emitted=%lld",
                     N, T * N, b.drafted_total, b.acc_total, b.emit_total);
    }
    bv.yield_every = 1;
}

}  // namespace imp
