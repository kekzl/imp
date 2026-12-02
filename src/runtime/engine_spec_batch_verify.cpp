// engine_spec_batch_verify.cpp: batched speculative verify on the GDN hybrid.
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
// Engine glue (B-172 step 4c): buffers, spare slots and drafts live in spec/spec_batch_verify.cpp
// (SpecVerifier, SpecDecoder::batch_draft); this step emits through should_stop / finish_request.

#include "core/log_once.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "memory/kv_cache_manager.h"
#include "model/mtp_head.h"
#include "runtime/engine.h"
#include "runtime/config.h"
#include "core/config/diagnostics.h"
#include "core/config/speculative.h"
#include "runtime/constraint_manager.h"
#include "runtime/engine_internal.h"
#include "compute/gdn_factor.cuh"
#include "runtime/ngram_draft.h"
#include "runtime/request.h"
#include "runtime/spec_accept.h"
#include "runtime/spec_trace.h"
#include "runtime/spec_verify_factor_rows.h"
#include "runtime/stop_mask.h"
#include "runtime/suffix_draft.h"
#include "runtime/think_stop_logic.h"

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
}  // namespace

// A verify left the state after 1 + matched rows in `slot` (role from bound_verify_kept_slot, 0 = the live
// slot already): that slot becomes the live one and the old live slot takes its place as the spare.
void Engine::bound_verify_adopt_slot_(int req_id, int role, int live, int slot) {
    BatchVerifyState& bv = spec_.verifier().bv();
    if (role == 0)
        return;
    recurrent_slot_of_[req_id] = slot;
    bv.spare_of[req_id] = live;
    if (graph_.loop().parked_req_id == req_id) {  // its parked graph loop baked the old live slot
        graph_.loop().runner.cleanup();
        graph_.release_async_block_tables();
        graph_.loop().parked_req_id = -1;
    }
}

// Which gate refuses the batched verify for this batch, or nullptr. Logged
// once per reason: a batch that never verifies must not look like one that
// does (the pipeline gates had the same blind spot, #1646).
const char* Engine::batch_verify_refusal_(const std::vector<std::shared_ptr<Request>>& batch) const {
    const BatchVerifyState& bv = spec_.verifier().bv();
    const char* why = [&]() -> const char* {
        if (!ssm_state_)
            return "off";
        if (const char* mode = batch_mode_refusal(bv, static_cast<int>(batch.size()),
                                                  bound_rows(batch, spec_.mtp().active(), spec_.mtp().pool()),
                                                  spec_.mtp().enabled(),
                                                  bound_solo(bv, spec_.mtp().active(), spec_.mtp().pool(),
                                                             batch)))
            return mode;
        if (ssm_state_->n_reserved() <= 0)
            return "no_spare_slots";
        if (swa_sizing_active_ || rt_.streaming_kv)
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
                                                    runtime_config_.runtime.think_answer_reserve,
                                                    runtime_config_.runtime.think_max_tokens,
                                                    r->think_budget_tokens))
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
bool Engine::pipeline_yields_(const std::vector<std::shared_ptr<Request>>& rows) {
    BatchVerifyState& bv = spec_.verifier().bv();
    if (bv.bound_only && ++bv.since_yield >= bv.yield_every) {
        bv.since_yield = 0;
        if (batch_verify_refusal_(rows) == nullptr)
            return true;
    }
    if (ssm_state_ || ++graph_.pipe().steps_since_spec_yield < spec_rr_yield_interval_)
        return false;
    graph_.pipe().steps_since_spec_yield = 0;
    return std::any_of(rows.begin(), rows.end(), [this](const auto& r) {
        return r->status == RequestStatus::DECODING && spec_.any_drafter_enabled(*r) &&
               !r->spec_ngram_given_up;
    });
}

bool Engine::step_spec_verify_batched_(std::vector<std::shared_ptr<Request>>& batch, cudaStream_t stream) {
    BatchVerifyState& bv = spec_.verifier().bv();
    const auto verify_t0 = std::chrono::steady_clock::now();
    const int kv_bs = kv_cache_raw_ ? kv_cache_raw_->block_size() : kKVBlockSize;
    if (!spec_.verifier().ensure_batch_bufs(runtime_config_.speculative->mtp_batch_verify_k, stream))
        return false;
    // The resolved batch: runtime.max_batch_size 0 = auto (a default server) took no row at all.
    const int max_bs = std::min(rt_.max_batch_size, bv.cap_seq);
    std::vector<std::shared_ptr<Request>> reqs;
    for (auto& r : batch) {
        if (static_cast<int>(reqs.size()) >= max_bs)
            break;
        if (r->status != RequestStatus::DECODING || r->output_tokens.empty())
            continue;
        reqs.push_back(r);
    }
    const int N = static_cast<int>(reqs.size());
    auto decline = [&](const char* why) {
        bv.yield_every = std::min(64, 2 * bv.yield_every);
        if (bv.last_refusal != why) {
            bv.last_refusal = why;
            IMP_LOG_INFO("spec-batch: step declined by '%s' (n=%d)", why, N);
        }
        return false;
    };
    const bool solo = bound_solo(bv, spec_.mtp().active(), spec_.mtp().pool(), reqs);
    if (N + static_cast<int>(solo) < 2)
        return decline("fewer_than_two_decoding");

    // Slots: the live one must exist (acquired at prefill), the spare is
    // taken now and kept for the request's lifetime.
    // Rows per request: the last token plus up to D drafts (D >= 2 only on the bound verify).
    const int D = bound_verify_stage_depth(bv, N);
    const int T = D + 1;
    std::vector<int> live(N), spare(N);
    for (int g = 0; g < N; ++g) {
        live[g] = stop_.decode_slot(reqs[g]->id);
        if (live[g] < 0)
            return decline("no_live_slot");
        spare[g] = spec_.verifier().acquire_spare_slot(reqs[g]->id);
        if (spare[g] < 0)
            return decline("spare_slot_unavailable");
    }

    // Drafts. A batch without a single draft is a plain decode step.
    std::vector<int32_t> draft(static_cast<size_t>(N) * D, -1);
    std::vector<int> n_draft(N, 0);
    std::vector<uint8_t> from_mtp(N, 0);
    int n_drafted = 0;
    for (int g = 0; g < N; ++g) {
        bool mtp = false;
        n_draft[g] = spec_.batch_draft(*reqs[g], D, draft.data() + (static_cast<size_t>(g) * D), mtp);
        from_mtp[g] = mtp ? 1 : 0;
        n_drafted += static_cast<int>(n_draft[g] > 0);
    }
    if (const char* why = draft_refusal(bv, N, n_drafted, solo))
        return decline(why);

    // Per-row penalties use the sampler's device history slots (host
    // output_tokens is the truth). Row T*g + j penalizes the history (ends
    // with t0) plus drafts 0..j-1 (written at the slot's end below); emitted
    // tokens land there afterward, keeping the slot in sync.
    std::vector<const int32_t*> pen_hist(static_cast<size_t>(T) * N, nullptr);
    std::vector<int> pen_n(static_cast<size_t>(T) * N, 0), pen_slot(N, -1), pen_need(N, 0);
    std::vector<float> pen_v(static_cast<size_t>(3 * T) * N, 0.0f);
    bool any_pen = false;
    for (int g = 0; g < N; ++g) {
        const Request& req = *reqs[g];
        const bool needs = req.repetition_penalty != 1.0f || req.frequency_penalty != 0.0f ||
                           req.presence_penalty != 0.0f;
        if (!needs)
            continue;
        const int need = static_cast<int>(req.output_tokens.size());
        if (!d_penalty_hist_ || penalty_hist_slots_ <= 0 || need + T > penalty_hist_cap_)
            return decline("penalty_history_unavailable");
        const int slot = penalty_hist_slot_(req.id, reqs);
        if (slot < 0)
            return decline("penalty_history_unavailable");
        auto& hs = penalty_hist_state_[static_cast<size_t>(slot)];
        int32_t* base = d_penalty_hist_.get() + (static_cast<size_t>(slot) * penalty_hist_cap_);
        if (hs.synced != need) {
            // Full (re)sync: first batch entry of this request or a diverged
            // host history (pageable source, the same copy the plain step does).
            if (cudaMemcpyAsync(base, req.output_tokens.data(), static_cast<size_t>(need) * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess)
                return decline("penalty_history_h2d");
            hs.synced = need;
        }
        pen_slot[g] = slot;
        pen_need[g] = need;
        for (int j = 0; j < T; ++j) {
            const size_t r = (static_cast<size_t>(T) * g) + j;
            pen_hist[r] = base;
            pen_n[r] = need + j;
            pen_v[(r * 3) + 0] = req.repetition_penalty;
            pen_v[(r * 3) + 1] = req.frequency_penalty;
            pen_v[(r * 3) + 2] = req.presence_penalty;
        }
        any_pen = true;
    }

    // KV blocks for every row of every request (positions p0 .. p0 + D).
    std::vector<int> p0(N);
    int max_ctx = 0;
    auto rollback_all = [&](int upto) {
        for (int h = 0; h < upto; ++h)
            kv_manager_->rollback(reqs[h]->id, p0[h]);
    };
    for (int g = 0; g < N; ++g) {
        p0[g] = reqs[g]->context_len() - 1;
        const int blocks_needed = (p0[g] + T + kv_bs - 1) / kv_bs;
        while (static_cast<int>(kv_manager_->block_table(reqs[g]->id).size()) < blocks_needed) {
            int nb = kv_manager_->append_block(reqs[g]->id);
            if (nb < 0 && kv_cache_raw_ != nullptr) {
                const int have = kv_cache_raw_->total_blocks();
                if (kv_cache_raw_->ceiling_blocks() > have) {
                    kv_cache_raw_->try_grow_to_now(have + std::max(64, have / 4));
                    nb = kv_manager_->append_block(reqs[g]->id);
                }
            }
            if (nb < 0) {
                rollback_all(g + 1);
                return false;
            }
        }
        if (static_cast<int>(kv_manager_->block_table(reqs[g]->id).size()) > bv.table_cap) {
            rollback_all(g + 1);
            return false;
        }
        max_ctx = std::max(max_ctx, p0[g] + T);
    }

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
        stage_group_rows(h_tok, h_pos, h_ctx, T, g, reqs[g]->output_tokens.back(),
                         draft.data() + (static_cast<size_t>(g) * D), n_draft[g], p0[g]);
        h_seq[g] = live[g];
        h_out[g] = spare[g];
        h_snap[g] = live[g];
        stage_group_tables(h_tab, table_cap, T, g, kv_manager_->block_table(reqs[g]->id));
    }
    h_misc[0] = T;  // real rows per group
    h_misc[1] = 1;  // snapshot row (live slot, in place)
    int32_t* d = bv.d_stage.get();
    int32_t* d_tok = d;
    int32_t* d_pos = d + cap_rows;
    int32_t* d_ctx = d + (2ull * cap_rows);
    int32_t* d_seq = d + (3ull * cap_rows);
    int32_t* d_out = d_seq + cap_seq;
    int32_t* d_snap = d_out + cap_seq;
    int32_t* d_misc = d_snap + cap_seq;
    auto check = [&](cudaError_t err, const char* op) {
        if (err != cudaSuccess) {
            IMP_LOG_ERROR("spec-batch: %s failed: %s", op, cudaGetErrorString(err));
            return false;
        }
        return true;
    };
    const size_t stage_ints = batch_verify_stage_ints(cap_rows, cap_seq);
    if (!check(cudaMemcpyAsync(d, h, stage_ints * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
               "stage H2D") ||
        !check(cudaMemcpyAsync(bv.d_row_tables.get(), h_tab,
                               static_cast<size_t>(T) * N * table_cap * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream),
               "row tables H2D")) {
        rollback_all(N);
        return false;
    }
    // The draft tokens behind each penalized request's history (pinned
    // source: the staged chunk tokens).
    for (int g = 0; g < N && any_pen; ++g) {
        if (pen_slot[g] < 0)
            continue;
        int32_t* base = d_penalty_hist_.get() + (static_cast<size_t>(pen_slot[g]) * penalty_hist_cap_);
        if (!check(cudaMemcpyAsync(base + pen_need[g], h_tok + (static_cast<size_t>(T) * g) + 1,
                                   static_cast<size_t>(D) * sizeof(int32_t), cudaMemcpyHostToDevice, stream),
                   "penalty draft H2D")) {
            rollback_all(N);
            return false;
        }
    }

    // Workspace pinned to the largest batch: every N's graph then bakes the
    // same activation carve, and growing N never reallocates (which would
    // drop every cached graph).
    if (!executor_->try_resize_workspace(bv.cap_rows, stream)) {
        rollback_all(N);
        return false;
    }
    // Graph replay (spec/spec_verify_capture.cpp): one graph per (rows, ctx tier).
    // Everything that varies per step is device data the H2D above refreshed;
    // the split-K grid bakes the tier ceiling.
    const bool capture_on = spec_.verifier().capture_ready(max_ctx, T * N, /*paged_attn=*/true);

    InferenceState state;
    state.token_ids = d_tok;
    state.positions = d_pos;
    state.n_tokens = T * N;
    state.kv_cache = kv_cache_raw_;
    state.block_tables = bv.d_row_tables.get();
    state.context_lens = d_ctx;
    state.max_context_len = max_ctx;
    state.n_sequences = T * N;
    state.max_blocks_per_seq = table_cap;
    state.is_prefill = true;
    state.prefill_offset = 0;
    state.spec_verify_chunk = true;
    state.skip_lm_head = true;  // greedy_argmax_all below projects every row
    state.chunk_decode_attn = true;
    state.ssm_state = ssm_state_.get();
    state.ssm_seq_id = live[0];
    state.ssm_seq_slots = d_seq;
    state.ssm_n_seq = N;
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
        state.ctx_capacity = spec_.verifier().capture_ctx_tier(max_ctx, /*paged_attn=*/true);
        state.max_context_len = state.ctx_capacity;
    }

    Tensor logits_out;
    bool replayed = false;
    if (capture_on && !spec_.verifier().capture_doomed())
        replayed = spec_.verifier().captured_forward(state, logits_out, stream);
    if (!replayed) {
        if (spec_.verifier().capture_doomed()) {
            state.ctx_capacity = 0;
            state.max_context_len = max_ctx;
        }
        executor_->forward_logits(state, logits_out, stream);
    }

    // Argmax over every row. Rows of a request inside a budgeted think block
    // take the stop mask, the others the plain banned list.
    const int n_rows = T * N;
    std::vector<uint8_t> row_alt(static_cast<size_t>(n_rows), 0);
    bool any_alt = false;
    for (int g = 0; g < N; ++g) {
        if (stop_mask_active(*reqs[g], stop_.vocab().think_end_id)) {
            std::fill_n(row_alt.begin() + (static_cast<ptrdiff_t>(T) * g), T, 1);
            any_alt = true;
        }
    }
    const int32_t* d_ban = stop_.banned_tokens_device(stream);
    const int n_ban = d_ban ? static_cast<int>(stop_.vocab().banned_ids.size()) : 0;
    const int32_t* d_alt = (any_alt && stop_.vocab().stop_mask.n() > 0)
                               ? stop_.vocab().stop_mask.device(vram_alloc_, stream)
                               : nullptr;
    const int n_alt = d_alt ? stop_.vocab().stop_mask.n() : 0;
    const std::vector<VerifySampling> row_draw =
        engine_internal::verify_row_draws(reqs, T, model_->config().vocab_size);
    executor_->set_verify_sampling_rows(row_draw.data(), static_cast<int>(row_draw.size()));
    executor_->greedy_argmax_all({.n_rows = n_rows,
                                  .d_out = bv.d_argmax.get(),
                                  .stream = stream,
                                  .d_banned = d_ban,
                                  .n_banned = n_ban,
                                  .allow_w4a4_head = true,
                                  .d_banned_alt = d_alt,
                                  .n_banned_alt = n_alt,
                                  .h_row_alt = any_alt ? row_alt.data() : nullptr,
                                  .h_row_hist = any_pen ? pen_hist.data() : nullptr,
                                  .h_row_hist_n = any_pen ? pen_n.data() : nullptr,
                                  .h_row_pens = any_pen ? pen_v.data() : nullptr});
    executor_->set_verify_sampling(nullptr);
    int32_t* h_am = bv.h_argmax.as<int32_t>();
    if (!check(cudaMemcpyAsync(h_am, bv.d_argmax.get(), static_cast<size_t>(n_rows) * sizeof(int32_t),
                               cudaMemcpyDeviceToHost, stream),
               "argmax D2H") ||
        !check(cudaStreamSynchronize(stream), "verify sync")) {
        // The forward ran: every live slot already holds the post-t0 state and
        // no token can be emitted for it. A failed D2H on this stream is a
        // dead context; say so rather than pretend the step never happened.
        IMP_LOG_ERROR("spec-batch: verify step lost after the forward; recurrent state and tokens diverge");
        rollback_all(N);
        return false;
    }

    long long acc_total = 0, emit_total = 0, drafted_total = 0;
    bool any_mtp = false;
    int full_nd = 0;
    std::vector<int> row0(N), emitted_of(N, 0), fold_of(N, 0), matched_of(N, 0), id_of(N, 0);
    for (int g = 0; g < N; ++g) {
        auto& req = reqs[g];
        const int nd = n_draft[g];
        const int32_t* dr = draft.data() + (static_cast<size_t>(g) * D);
        const auto emit = [&](int, int32_t tok) {
            req->output_tokens.push_back(tok);
            stop_.track_think_state(*req, tok);
            const bool hard_stop = stop_.should_stop(*req, tok) ||
                                   static_cast<int>(req->output_tokens.size()) >= req->max_tokens;
            if (req->constraints)
                req->constraints->update(tok);
            if (hard_stop)
                finish_request(req);
            return hard_stop;
        };
        const auto [matched, emitted] = spec_accept_rows(h_am + (static_cast<size_t>(T) * g), dr, nd, nd + 1,
                                                         req->think_budget > 0.0f, req->in_think_block,
                                                         stop_.think_tokens_left(*req), emit,
                                                         [](int) { return true; });
        row0[g] = T * g;
        emitted_of[g] = emitted;
        matched_of[g] = matched;
        id_of[g] = req->id;
        // The binding's economics tally (judged at its lone verifies); a finished request has none.
        if (from_mtp[g] && nd > 0)
            if (MtpBind* b = mtp_find_bind(spec_.mtp().active(), spec_.mtp().pool(), req->id))
                mtp_econ_count(*b, emitted, nd, /*batched=*/true);
        // Device penalty history: the emitted tokens are rows T*g.. of the
        // pinned argmax buffer, in order.
        if (pen_slot[g] >= 0 && emitted > 0) {
            int32_t* base = d_penalty_hist_.get() + (static_cast<size_t>(pen_slot[g]) * penalty_hist_cap_);
            auto& hs = penalty_hist_state_[static_cast<size_t>(pen_slot[g])];
            if (cudaMemcpyAsync(base + pen_need[g], h_am + (static_cast<size_t>(T) * g),
                                static_cast<size_t>(emitted) * sizeof(int32_t), cudaMemcpyHostToDevice,
                                stream) == cudaSuccess)
                hs.synced = pen_need[g] + emitted;
            else
                hs.synced = -1;
        }
        kv_manager_->touch(req->id);
        kv_manager_->rollback(req->id, p0[g] + 1 + matched);
        // State after 1 + matched rows: the live slot holds row 1 (in-place snapshot), the spare all T rows;
        // taking the spare swaps it with the live slot.
        // Factor rows (D >= 2): 1 .. D - 1 accepted drafts fold their rows into the live slot.
        const bool done = req->status == RequestStatus::FINISHED;
        const int role = done ? 0 : bound_verify_kept_slot(matched, D);
        fold_of[g] = bound_verify_factor_row_folds(bv.factor_row, done, matched, D);
        if (mtp_bound_verify_full_accept(nd, matched, done))
            full_nd = std::max(full_nd, nd);
        if (runtime_config_.diagnostics->spec_trace)
            bv.sfx_shadow.trace_step(req->id, N, T, nd, matched, emitted, req->output_tokens, done);
        bound_verify_adopt_slot_(req->id, role, live[g], spare[g]);
        if (nd > 0) {
            req->spec_verifies++;
            req->spec_drafted += nd;
            req->spec_accepted += matched;
            req->spec_emitted += emitted;
            req->spec_consecutive_misses = matched == 0 ? req->spec_consecutive_misses + 1 : 0;
        }
        acc_total += matched;
        emit_total += emitted;
        drafted_total += nd;
        any_mtp = any_mtp || from_mtp[g];
    }
    bound_verify_factor_row_fold(model_->config(), *ssm_state_, bv, D - 1, live.data(), fold_of.data(), N,
                                 stream);

    // MTP: feed every bound request's emitted pairs and draft its next token
    // in one head pass (the chunk's hidden rows are still in place).
    const auto feed_t0 = std::chrono::steady_clock::now();
    bv.streak = mtp_bound_verify_streak_next(full_nd, bv.streak_depth);
    if (spec_.mtp().enabled())
        spec_.mtp().batched_feed(reqs, row0, emitted_of, bv, stream);
    const double fwd_ms = std::chrono::duration<double, std::milli>(feed_t0 - verify_t0).count();
    const double head_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - feed_t0).count();
    log_step_price(N, T, fwd_ms, head_ms, emit_total);
    spec_trace_emit_batch_step(runtime_config_.diagnostics->spec_trace, T, fwd_ms, head_ms, id_of, n_draft,
                               matched_of, emitted_of);
    spec_.record(
        any_mtp, drafted_total, acc_total, emit_total,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - verify_t0).count(),
        /*sampled=*/!row_draw.empty());
    static LogOnce logged;
    if (logged.first()) {
        IMP_LOG_INFO("spec-batch: first batched verify n=%d rows=%d drafted=%lld accepted=%lld emitted=%lld",
                     N, n_rows, drafted_total, acc_total, emit_total);
    }
    bv.yield_every = 1;
    return true;
}

}  // namespace imp
