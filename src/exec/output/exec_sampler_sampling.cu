// Per-row and row-batched sampling family of ExecSampler: apply_constraint_mask comes from
// executor_sampling_internal.h; the in-family ban_logits_kernel call goes through launch_ban_logits.

#include "exec/output/exec_sampler.h"
#include "exec/executor_helpers.h"
#include "exec/executor_sampling_internal.h"
#include "compute/sampling.h"
#include "core/cuda_errors.h"
#include "core/logging.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <vector>

namespace imp {

std::vector<int32_t> ExecSampler::sample_from_logits(const Tensor& logits, const InferenceState& state,
                                                     cudaStream_t stream) {
    int n_seq = state.n_sequences;
    std::vector<int32_t> tokens(n_seq);

    // Helper: flatten [1, V] to [V] for sampling
    auto flatten_logits = [](Tensor t) -> Tensor {
        int64_t vocab_shape[1] = {t.shape[t.ndim - 1]};
        return t.reshape(1, vocab_shape);
    };

    // Helper: apply penalties + filters to logits before sampling
    auto apply_pre_sample = [&](Tensor& seq_logits, const InferenceState& st) {
        float* lp = static_cast<float*>(seq_logits.data);
        int vocab = static_cast<int>(seq_logits.shape[0]);

        if (st.penalty_tokens != nullptr && st.n_penalty_tokens > 0) {
            const int32_t* pen_ptr = st.penalty_tokens;
            int pen_n = st.n_penalty_tokens;
            if (st.repeat_last_n > 0 && pen_n > st.repeat_last_n) {
                pen_ptr += (pen_n - st.repeat_last_n);
                pen_n = st.repeat_last_n;
            }
            apply_penalties(lp, vocab, pen_ptr, pen_n, st.repetition_penalty, st.frequency_penalty,
                            st.presence_penalty, stream);
        }
        if (st.dry_multiplier > 0.0f && st.host_penalty_tokens != nullptr && st.n_penalty_tokens > 0) {
            apply_dry_penalty(lp, vocab, st.host_penalty_tokens, st.n_penalty_tokens, st.dry_multiplier,
                              st.dry_base, st.dry_allowed_length, st.dry_penalty_last_n, stream);
        }
        if (st.n_logit_bias > 0 && st.logit_bias != nullptr)
            apply_logit_bias(lp, vocab, st.logit_bias, st.n_logit_bias, stream);
        apply_constraint_mask(st, lp, vocab, stream);
        // Bans special tokens before sampling, MUST happen first: without it
        // greedy can pick a banned token (e.g. Gemma-4 NVFP4 picks <|channel>) and
        // the request finishes immediately since is_stop_token treats banned
        // tokens as stop tokens. forward() already does this; match its impl in every sampling entry point.
        if (st.banned_tokens != nullptr && st.n_banned_tokens > 0 && st.d_banned_tokens != nullptr &&
            st.n_d_banned_tokens == st.n_banned_tokens) {
            launch_ban_logits(lp, st.d_banned_tokens, st.n_banned_tokens, vocab, stream);
        } else if (st.banned_tokens != nullptr && st.n_banned_tokens > 0) {
            float neg_inf = -1e30f;
            for (int bi = 0; bi < st.n_banned_tokens; bi++) {
                int32_t tid = st.banned_tokens[bi];
                if (tid >= 0 && tid < vocab) {
                    // Failed ban copy leaves the token samplable: throw (#2313).
                    cuda_call_or_throw(cudaMemcpyAsync(lp + tid, &neg_inf, sizeof(float),
                                                       cudaMemcpyHostToDevice, stream),
                                       "sample_tokens ban copy");
                }
            }
        }
        if (st.min_p > 0.0f) {
            apply_min_p(lp, vocab, st.min_p, stream);
        }
        if (st.typical_p > 0.0f && st.typical_p < 1.0f) {
            apply_typical_p(lp, vocab, st.typical_p, stream);
        }
    };

    if (state.is_prefill || n_seq <= 1) {
        // Single sequence or prefill: logits is [1, V] (forward_logits already sliced)
        Tensor last_logits = flatten_logits(logits.slice(0, 1));
        apply_pre_sample(last_logits, state);

        int32_t* slot = d_sample_result_.data();
        if (state.mirostat == 2) {
            unsigned int seed = state.seed >= 0 ? static_cast<unsigned int>(state.seed) : 42u;
            tokens[0] = slot ? sample_mirostat_v2(last_logits, state.temperature, state.mirostat_tau,
                                                  state.mirostat_eta, &state.mirostat_mu, seed, slot, stream)
                             : sample_mirostat_v2(last_logits, state.temperature, state.mirostat_tau,
                                                  state.mirostat_eta, &state.mirostat_mu, seed, stream);
        } else {
            tokens[0] =
                (state.temperature <= 0.0f || state.top_k == 1)
                    ? (slot ? sample_greedy(last_logits, slot, stream) : sample_greedy(last_logits, stream))
                    : (slot ? sample_topk_topp(last_logits, state.top_k > 0 ? state.top_k : 50,
                                               state.top_p > 0.0f ? state.top_p : 1.0f, state.temperature,
                                               state.seed >= 0 ? static_cast<unsigned int>(state.seed) : 42u,
                                               slot, stream)
                            : sample_topk_topp(last_logits, state.top_k > 0 ? state.top_k : 50,
                                               state.top_p > 0.0f ? state.top_p : 1.0f, state.temperature,
                                               state.seed >= 0 ? static_cast<unsigned int>(state.seed) : 42u,
                                               stream));
        }
    } else {
        // Batched decode: enqueues every sequence's penalty+sampler chain into
        // per-sequence scratch slots, then gathers ALL tokens with ONE pinned D2H
        // + ONE stream sync, replacing a per-sequence readback that serialized the
        // batch against host round-trips. Kernels, normalization and seeds match the fallback loop, so tokens
        // are bit-identical.
        const bool greedy = (state.temperature <= 0.0f || state.top_k == 1);
        const int top_k = state.top_k > 0 ? state.top_k : 50;
        const float top_p = state.top_p > 0.0f ? state.top_p : 1.0f;
        // Eligibility is batch-uniform (depends only on shared sampling params +
        // vocab), decided BEFORE applying any penalties, so no sequence is ever
        // half-processed across the two paths. sample_topk_topp_async now enqueues
        // the CUB regime too (#1654), so a large top_k no longer drops the whole batch onto the synchronous
        // path.
        const bool can_batch = d_sample_result_.data() && h_sample_pinned_.as<int32_t>() &&
                               n_seq <= sample_slots_;
        if (can_batch) {
            for (int i = 0; i < n_seq; i++) {
                Tensor seq_logits = flatten_logits(logits.slice(i, i + 1));
                apply_pre_sample(seq_logits, state);
                auto* slot = reinterpret_cast<int32_t*>(reinterpret_cast<char*>(d_sample_result_.data()) +
                                                        (static_cast<size_t>(i) * SAMPLE_SCRATCH_BYTES));
                if (greedy) {
                    sampler_enqueued_or_throw(sample_greedy_async(seq_logits, slot, stream),
                                              "sample_tokens");  // false = launch failed (#2310)
                } else {
                    unsigned int seed = state.seed >= 0 ? static_cast<unsigned int>(state.seed + i)
                                                        : (42u + i);
                    bool ok = sample_topk_topp_async(seq_logits, top_k, top_p, state.temperature, seed, slot,
                                                     stream);
                    sampler_enqueued_or_throw(ok,
                                              "sample_tokens");  // false = CUB scratch unavailable (#2307)
                }
            }
            // Slots are SAMPLE_SCRATCH_BYTES apart; the token is the first
            // int32 of each slot — one strided D2H gathers the whole batch.
            // Failed gather enqueue + good sync = stale pinned tokens: throw (#2313).
            cuda_call_or_throw(cudaMemcpy2DAsync(h_sample_pinned_.as<int32_t>(), sizeof(int32_t),
                                                 d_sample_result_.data(), SAMPLE_SCRATCH_BYTES,
                                                 sizeof(int32_t), n_seq, cudaMemcpyDeviceToHost, stream),
                               "sample_tokens gather");
            cuda_sync_or_throw(cudaStreamSynchronize(stream), "sample_tokens");
            for (int i = 0; i < n_seq; i++)
                tokens[i] = h_sample_pinned_.as<int32_t>()[i];
        } else {
            // Fallback: per-sequence synchronous sampling (no slot buffers, or
            // top_k in the CUB regime).
            for (int i = 0; i < n_seq; i++) {
                Tensor seq_logits = flatten_logits(logits.slice(i, i + 1));
                apply_pre_sample(seq_logits, state);
                tokens[i] = greedy ? (d_sample_result_.data()
                                          ? sample_greedy(seq_logits, d_sample_result_.data(), stream)
                                          : sample_greedy(seq_logits, stream))
                                   : (d_sample_result_.data()
                                          ? sample_topk_topp(seq_logits, top_k, top_p, state.temperature,
                                                             state.seed >= 0
                                                                 ? static_cast<unsigned int>(state.seed + i)
                                                                 : (42u + i),
                                                             d_sample_result_.data(), stream)
                                          : sample_topk_topp(seq_logits, top_k, top_p, state.temperature,
                                                             state.seed >= 0
                                                                 ? static_cast<unsigned int>(state.seed + i)
                                                                 : (42u + i),
                                                             stream));
            }
        }
    }

    return tokens;
}

// Device copy of the engine-static banned-token list (same host array
// every step): uploaded once per list identity, then served from cache for
// every row of every step. nullptr when the list is empty; alloc or upload
// failure throws, since a skipped ban lets a banned token be sampled (#2313).
const int32_t* ExecSampler::banned_cache_(const InferenceState& state, cudaStream_t stream) {
    if (state.banned_tokens == nullptr || state.n_banned_tokens <= 0)
        return nullptr;
    for (const auto& e : banned_cache_entries_)
        if (e.d && e.src == state.banned_tokens && e.n == state.n_banned_tokens)
            return e.d.get();
    // Miss: a fresh entry per list (round-robin past kBannedCacheEntries lists;
    // the engine has two: the special-token bans and the think stop mask).
    BannedCacheEntry& e = banned_cache_entries_[banned_cache_next_];
    banned_cache_next_ = (banned_cache_next_ + 1) % kBannedCacheEntries;
    const size_t ban_bytes = static_cast<size_t>(state.n_banned_tokens) * sizeof(int32_t);
    if (e.cap < static_cast<size_t>(state.n_banned_tokens)) {
        // I3-not-bakeable: the 2 callers (sample_single_from_logits{,_async}) run eager after the
        // forward; captured forwards read the engine-owned state.d_banned_tokens instead.
        e.d.reset();  // the undersized old buffer; nothing reads it after
        e.cap = 0;
        e.d = DeviceOwned<int32_t>::allocate(svc_.vram, ban_bytes, "banned_cache");
        if (!e.d) {
            e.src = nullptr;
            e.n = 0;
            cuda_call_or_throw(cudaErrorMemoryAllocation, "banned_cache_ alloc");
        }
        e.cap = static_cast<size_t>(state.n_banned_tokens);
    }
    if (const cudaError_t err = cudaMemcpyAsync(e.d.get(), state.banned_tokens, ban_bytes,
                                                cudaMemcpyHostToDevice, stream);
        err != cudaSuccess) {
        e.src = nullptr;  // not cached: the next call uploads again
        e.n = 0;
        cuda_call_or_throw(err, "banned_cache_ upload");
    }
    e.src = state.banned_tokens;
    e.n = state.n_banned_tokens;
    return e.d.get();
}

// Shared per-row logits filter chain (penalties, DRY, token bans, logit
// bias, forced token, schema/json masks, min-p, typical-p), used by both
// the synchronous sample_single_from_logits and the enqueue-only async variant.
void ExecSampler::apply_row_filters_(float* lp, int vocab, const InferenceState& state, cudaStream_t stream) {
    if (state.penalty_tokens != nullptr && state.n_penalty_tokens > 0) {
        const int32_t* pen_ptr = state.penalty_tokens;
        int pen_n = state.n_penalty_tokens;
        if (state.repeat_last_n > 0 && pen_n > state.repeat_last_n) {
            pen_ptr += (pen_n - state.repeat_last_n);
            pen_n = state.repeat_last_n;
        }
        apply_penalties(lp, vocab, pen_ptr, pen_n, state.repetition_penalty, state.frequency_penalty,
                        state.presence_penalty, stream);
    }
    if (state.dry_multiplier > 0.0f && state.host_penalty_tokens != nullptr && state.n_penalty_tokens > 0) {
        apply_dry_penalty(lp, vocab, state.host_penalty_tokens, state.n_penalty_tokens, state.dry_multiplier,
                          state.dry_base, state.dry_allowed_length, state.dry_penalty_last_n, stream);
    }
    // Bans special tokens; the list is engine-static, so the device copy is
    // cached instead of re-allocated/re-uploaded per row per step (was 16
    // cudaMallocAsync/H2D/FreeAsync triplets per decode step at n=16 for identical bytes).
    if (state.banned_tokens != nullptr && state.n_banned_tokens > 0) {
        if (const int32_t* d_ban = banned_cache_(state, stream))
            launch_ban_logits(lp, d_ban, state.n_banned_tokens, vocab, stream);
    }
    // Apply logit bias
    if (state.n_logit_bias > 0 && state.logit_bias != nullptr)
        apply_logit_bias(lp, vocab, state.logit_bias, state.n_logit_bias, stream);
    // Force token (think-budget)
    if (state.force_token >= 0 && state.force_token < vocab) {
        force_single_token(lp, vocab, state.force_token, stream);
    }
    if (state.force_token < 0) {
        apply_constraint_mask(state, lp, vocab, stream);
    }
    if (state.min_p > 0.0f)
        apply_min_p(lp, vocab, state.min_p, stream);
    if (state.typical_p > 0.0f && state.typical_p < 1.0f)
        apply_typical_p(lp, vocab, state.typical_p, stream);
}

int32_t ExecSampler::sample_single_from_logits(const Tensor& logits, const InferenceState& state,
                                               cudaStream_t stream) {
    // Flatten [1, V] to [V]
    int64_t vocab_shape[1] = {logits.shape[logits.ndim - 1]};
    Tensor flat = logits.slice(0, 1).reshape(1, vocab_shape);

    float* lp = static_cast<float*>(flat.data);
    int vocab = static_cast<int>(flat.shape[0]);
    apply_row_filters_(lp, vocab, state, stream);

    // Sample
    if (state.mirostat == 2) {
        unsigned int seed = state.seed >= 0 ? static_cast<unsigned int>(state.seed) : 42u;
        return d_sample_result_.data()
                   ? sample_mirostat_v2(flat, state.temperature, state.mirostat_tau, state.mirostat_eta,
                                        &state.mirostat_mu, seed, d_sample_result_.data(), stream)
                   : sample_mirostat_v2(flat, state.temperature, state.mirostat_tau, state.mirostat_eta,
                                        &state.mirostat_mu, seed, stream);
    }
    return (state.temperature <= 0.0f || state.top_k == 1)
               ? (d_sample_result_.data() ? sample_greedy(flat, d_sample_result_.data(), stream)
                                          : sample_greedy(flat, stream))
               : (d_sample_result_.data()
                      ? sample_topk_topp(flat, state.top_k > 0 ? state.top_k : 50,
                                         state.top_p > 0.0f ? state.top_p : 1.0f, state.temperature,
                                         state.seed >= 0 ? static_cast<unsigned int>(state.seed) : 42u,
                                         d_sample_result_.data(), stream)
                      : sample_topk_topp(flat, state.top_k > 0 ? state.top_k : 50,
                                         state.top_p > 0.0f ? state.top_p : 1.0f, state.temperature,
                                         state.seed >= 0 ? static_cast<unsigned int>(state.seed) : 42u,
                                         stream));
}

bool ExecSampler::sample_single_from_logits_async(const Tensor& logits, const InferenceState& state,
                                                  int slot_idx, cudaStream_t stream) {
    // Enqueue-only per-row sampling for batched decode: filters+sampler write
    // into scratch slot `slot_idx`; caller gathers ALL rows with
    // collect_sampled_tokens (one pinned D2H + one sync). Replaces a
    // synchronous per-row readback that cost significant blocked host time at n=16 sustained serving.
    if (!d_sample_result_.data() || !h_sample_pinned_.as<int32_t>() || slot_idx < 0 ||
        slot_idx >= sample_slots_)
        return false;
    // Parity offset: the pipelined decode enqueues into the half selected by
    // set_sample_parity while the other half's gather is still in flight.
    const int abs_slot = (sample_parity_ * sample_slots_) + slot_idx;
    // Sync-only sampling modes (mirostat, logit_bias) decline BEFORE any
    // filter is applied, so the caller can re-run this row through
    // sample_single_from_logits untouched: both need host-side read-modify-write per step.
    if (state.mirostat == 2)
        return false;
    if (state.n_logit_bias > 0 && state.logit_bias != nullptr)
        return false;

    int64_t vocab_shape[1] = {logits.shape[logits.ndim - 1]};
    Tensor flat = logits.slice(0, 1).reshape(1, vocab_shape);
    float* lp = static_cast<float*>(flat.data);
    const int vocab = static_cast<int>(flat.shape[0]);

    const bool greedy = (state.temperature <= 0.0f || state.top_k == 1);
    const int top_k = state.top_k > 0 ? state.top_k : 50;
    const int eff_top_k = (top_k <= 0 || top_k > vocab) ? vocab : top_k;
    // Penalty stash: when a row's filter chain is empty past penalties + the
    // engine-static ban list, its penalty launch is order-free against other
    // stashed rows and joins one batched vocab sweep at flush (ban rides the
    // same sweep). Any active later stage (DRY/bias/forced/constrainer/min-p/
    // typical-p) keeps the whole chain inline, since per-row order (penalties first) must hold.
    const bool ban_present = state.banned_tokens != nullptr && state.n_banned_tokens > 0;
    const int32_t* d_ban = ban_present ? banned_cache_(state, stream) : nullptr;
    const bool tail_empty = !(state.dry_multiplier > 0.0f && state.host_penalty_tokens != nullptr &&
                              state.n_penalty_tokens > 0) &&
                            (!ban_present || d_ban != nullptr) && state.force_token < 0 &&
                            state.grammar_constrainer == nullptr && state.regex_constrainer == nullptr &&
                            state.schema_constrainer == nullptr && state.json_constrainer == nullptr &&
                            state.min_p <= 0.0f && !(state.typical_p > 0.0f && state.typical_p < 1.0f);
    const bool pen_active = state.penalty_tokens != nullptr && state.n_penalty_tokens > 0 &&
                            (state.repetition_penalty != 1.0f || state.frequency_penalty != 0.0f ||
                             state.presence_penalty != 0.0f);
    // The penalty stash is only sound when the row's SAMPLER is also batched
    // (flush order: penalties -> greedy -> top-k). A sampler that launches
    // immediately (top_k > SAMPLE_MAX_TOP_K) would read logits before the stashed penalty sweep, so that
    // row's chain stays inline.
    const bool sampler_batches = greedy ? (d_greedy_args_.data() && !h_greedy_args_.empty())
                                        : (h_row_args_.as<TopkRowArgs>() && d_row_args_.data() &&
                                           eff_top_k <= SAMPLE_MAX_TOP_K);
    bool stashed_filters = false;
    if (tail_empty && sampler_batches && d_pen_args_.data() && !h_pen_args_.empty()) {
        if (pen_active || d_ban != nullptr) {
            const int32_t* pen_ptr = state.penalty_tokens;
            int pen_n = pen_active ? state.n_penalty_tokens : 0;
            if (pen_active && state.repeat_last_n > 0 && pen_n > state.repeat_last_n) {
                pen_ptr += (pen_n - state.repeat_last_n);
                pen_n = state.repeat_last_n;
            }
            PenaltyRowArgs& p =
                h_pen_args_.as<PenaltyRowArgs>()[(sample_parity_ * sample_slots_) + n_pending_pen_rows_++];
            p.logits = lp;
            p.token_ids = pen_ptr;
            p.n_tokens = pen_n;
            p.repetition_penalty = state.repetition_penalty;
            p.frequency_penalty = state.frequency_penalty;
            p.presence_penalty = state.presence_penalty;
            p.banned = d_ban;
            p.n_banned = d_ban ? state.n_banned_tokens : 0;
        }
        stashed_filters = true;  // chain past penalties (+ban) is empty: nothing to enqueue
    }
    // No blanket CUB-regime refusal (#1654): sample_topk_topp_async enqueues
    // that regime now. Only the ROW-PARALLEL stash is limited to
    // SAMPLE_MAX_TOP_K (launch_topk_topp_rows's contract); a larger k skips
    // the stash and enqueues per row instead of dropping onto a synchronous path.
    if (!stashed_filters)
        apply_row_filters_(lp, vocab, state, stream);
    pending_sample_vocab_ = vocab;

    auto* slot = reinterpret_cast<int32_t*>(reinterpret_cast<char*>(d_sample_result_.data()) +
                                            (static_cast<size_t>(abs_slot) * SAMPLE_SCRATCH_BYTES));
    if (greedy) {
        // Greedy stash: the argmax always runs LAST for its row, so it is
        // batchable whether the filters were stashed or ran inline (single
        // stream, and the flush happens after every row is enqueued).
        if (d_greedy_args_.data() && !h_greedy_args_.empty()) {
            GreedyRowArgs& g = h_greedy_args_.as<GreedyRowArgs>()[(sample_parity_ * sample_slots_) +
                                                                  n_pending_greedy_rows_++];
            g.logits = lp;
            g.d_result = slot;
            return true;
        }
        sampler_enqueued_or_throw(sample_greedy_async(flat, slot, stream),
                                  "sample_single_from_logits_async");  // false = launch failed (#2310)
        return true;
    }
    unsigned int seed = state.seed >= 0 ? static_cast<unsigned int>(state.seed) : 42u;
    float temperature = state.temperature <= 0.0f ? 1.0f : state.temperature;
    if (h_row_args_.as<TopkRowArgs>() && d_row_args_.data() && eff_top_k <= SAMPLE_MAX_TOP_K) {
        // STASH the row for the row-parallel batched launch in
        // collect_sampled_tokens — n serialized <<<64>>>+<<<1>>> launch pairs
        // become ONE partial + ONE finalize launch for the whole batch.
        TopkRowArgs& a =
            h_row_args_.as<TopkRowArgs>()[(sample_parity_ * sample_slots_) + n_pending_topk_rows_++];
        a.logits = lp;
        a.d_result = slot;
        a.inv_temperature = 1.0f / temperature;
        a.top_p = state.top_p > 0.0f ? state.top_p : 1.0f;
        a.seed = seed;
        a.top_k = eff_top_k;
        pending_topk_max_k_ = std::max(pending_topk_max_k_, eff_top_k);
        pending_topk_vocab_ = vocab;
        return true;
    }
    bool ok = sample_topk_topp_async(flat, top_k, state.top_p > 0.0f ? state.top_p : 1.0f, state.temperature,
                                     seed, slot, stream);
    sampler_enqueued_or_throw(ok,
                              "sample_single_from_logits_async");  // false = CUB scratch unavailable (#2307)
    return true;
}

// Flush the stashed penalty rows of the ACTIVE parity half: one pinned H2D +
// one batched vocab sweep. Must run BEFORE the greedy/top-k flushes (each
// row's penalties precede its sampler on the stream).
// Failed args upload: no launch on stale args, rows reset, error returned (#2313).
cudaError_t ExecSampler::flush_pending_penalty_rows_(cudaStream_t stream) {
    if (n_pending_pen_rows_ <= 0)
        return cudaSuccess;
    PenaltyRowArgs* h_base = h_pen_args_.as<PenaltyRowArgs>() +
                             (static_cast<ptrdiff_t>(sample_parity_) * sample_slots_);
    PenaltyRowArgs* d_base = d_pen_args_.data() + (static_cast<ptrdiff_t>(sample_parity_) * sample_slots_);
    const cudaError_t copied = cudaMemcpyAsync(d_base, h_base, sizeof(PenaltyRowArgs) * n_pending_pen_rows_,
                                               cudaMemcpyHostToDevice, stream);
    if (copied == cudaSuccess)
        launch_penalties_rows(d_base, n_pending_pen_rows_, pending_sample_vocab_, stream);
    n_pending_pen_rows_ = 0;
    return copied;
}

// Flush the stashed greedy rows: one pinned H2D, one batched partial + one
// batched reduce covering every row (bit-identical per row to
// sample_greedy_async — same geometry, same slot scratch).
cudaError_t ExecSampler::flush_pending_greedy_rows_(cudaStream_t stream) {
    if (n_pending_greedy_rows_ <= 0)
        return cudaSuccess;
    GreedyRowArgs* h_base = h_greedy_args_.as<GreedyRowArgs>() +
                            (static_cast<ptrdiff_t>(sample_parity_) * sample_slots_);
    GreedyRowArgs* d_base = d_greedy_args_.data() + (static_cast<ptrdiff_t>(sample_parity_) * sample_slots_);
    const cudaError_t copied = cudaMemcpyAsync(d_base, h_base, sizeof(GreedyRowArgs) * n_pending_greedy_rows_,
                                               cudaMemcpyHostToDevice, stream);
    const cudaError_t launched = copied == cudaSuccess ? launch_greedy_rows(d_base, n_pending_greedy_rows_,
                                                                            pending_sample_vocab_, stream)
                                                       : copied;
    n_pending_greedy_rows_ = 0;
    return launched;
}

// Flush the stashed top-k rows of the ACTIVE parity half: one pinned H2D of
// the args, one partial + one finalize launch covering every row.
cudaError_t ExecSampler::flush_pending_topk_rows_(cudaStream_t stream) {
    if (n_pending_topk_rows_ <= 0)
        return cudaSuccess;
    TopkRowArgs* h_base = h_row_args_.as<TopkRowArgs>() +
                          (static_cast<ptrdiff_t>(sample_parity_) * sample_slots_);
    TopkRowArgs* d_base = d_row_args_.data() + (static_cast<ptrdiff_t>(sample_parity_) * sample_slots_);
    const cudaError_t copied = cudaMemcpyAsync(d_base, h_base, sizeof(TopkRowArgs) * n_pending_topk_rows_,
                                               cudaMemcpyHostToDevice, stream);
    const cudaError_t launched = copied == cudaSuccess
                                     ? launch_topk_topp_rows(d_base, n_pending_topk_rows_,
                                                             pending_topk_max_k_, pending_topk_vocab_, stream)
                                     : copied;
    n_pending_topk_rows_ = 0;
    pending_topk_max_k_ = 0;
    return launched;
}

bool ExecSampler::append_sampled_history(const PenaltyAppendArgs& args, int32_t* d_hist,
                                         cudaStream_t stream) {
    if (!d_sample_result_.data() || args.n <= 0 || args.n > sample_slots_ || d_hist == nullptr)
        return false;
    const char* base = reinterpret_cast<const char*>(d_sample_result_.data()) +
                       (static_cast<size_t>(sample_parity_) * sample_slots_ * SAMPLE_SCRATCH_BYTES);
    penalty_hist_append(base, SAMPLE_SCRATCH_BYTES, args, d_hist, stream);
    return true;
}

const int32_t* ExecSampler::collect_sampled_tokens(int n_slots, cudaStream_t stream) {
    if (!d_sample_result_.data() || !h_sample_pinned_.as<int32_t>() || n_slots <= 0 ||
        n_slots > sample_slots_) {
        n_pending_topk_rows_ = 0;
        pending_topk_max_k_ = 0;
        n_pending_greedy_rows_ = 0;
        n_pending_pen_rows_ = 0;
        return nullptr;
    }
    const cudaError_t pen_flushed = flush_pending_penalty_rows_(stream);
    // All three flushes run (pending counts reset) before an upload or launch failure throws (#2310, #2313).
    const cudaError_t greedy_launched = flush_pending_greedy_rows_(stream);
    const cudaError_t topk_launched = flush_pending_topk_rows_(stream);
    cuda_call_or_throw(pen_flushed, "collect_sampled_tokens penalty rows");
    cuda_call_or_throw(greedy_launched, "collect_sampled_tokens greedy rows");
    cuda_call_or_throw(topk_launched, "collect_sampled_tokens top-k rows");
    // Slots are SAMPLE_SCRATCH_BYTES apart; the token is the first int32 of
    // each slot — one strided D2H gathers the whole batch.
    const size_t base = static_cast<size_t>(sample_parity_) * sample_slots_;
    cuda_call_or_throw(cudaMemcpy2DAsync(h_sample_pinned_.as<int32_t>() + base, sizeof(int32_t),
                                         reinterpret_cast<char*>(d_sample_result_.data()) +
                                             (base * SAMPLE_SCRATCH_BYTES),
                                         SAMPLE_SCRATCH_BYTES, sizeof(int32_t), n_slots,
                                         cudaMemcpyDeviceToHost, stream),
                       "collect_sampled_tokens gather");
    cuda_sync_or_throw(cudaStreamSynchronize(stream), "collect_sampled_tokens");
    return h_sample_pinned_.as<int32_t>() + base;
}

// Event-based split of collect_sampled_tokens for pipelined decode: flush
// + strided D2H + event record, NO stream sync. The engine enqueues the
// next step's work after this and only waits on the event, so the wait covers exactly this gather.
bool ExecSampler::gather_sampled_tokens_async(int n_slots, cudaStream_t stream) {
    if (!sample_pipeline_ready() || n_slots <= 0 || n_slots > sample_slots_) {
        n_pending_topk_rows_ = 0;
        pending_topk_max_k_ = 0;
        n_pending_greedy_rows_ = 0;
        n_pending_pen_rows_ = 0;
        return false;
    }
    const cudaError_t pen_flushed = flush_pending_penalty_rows_(stream);
    // All three flushes run (pending counts reset) before an upload or launch failure throws (#2310, #2313).
    const cudaError_t greedy_launched = flush_pending_greedy_rows_(stream);
    const cudaError_t topk_launched = flush_pending_topk_rows_(stream);
    cuda_call_or_throw(pen_flushed, "gather_sampled_tokens_async penalty rows");
    cuda_call_or_throw(greedy_launched, "gather_sampled_tokens_async greedy rows");
    cuda_call_or_throw(topk_launched, "gather_sampled_tokens_async top-k rows");
    const size_t base = static_cast<size_t>(sample_parity_) * sample_slots_;
    cuda_call_or_throw(cudaMemcpy2DAsync(h_sample_pinned_.as<int32_t>() + base, sizeof(int32_t),
                                         reinterpret_cast<char*>(d_sample_result_.data()) +
                                             (base * SAMPLE_SCRATCH_BYTES),
                                         SAMPLE_SCRATCH_BYTES, sizeof(int32_t), n_slots,
                                         cudaMemcpyDeviceToHost, stream),
                       "gather_sampled_tokens_async gather");
    // Unrecorded event: wait_gathered_tokens would return before this gather lands (#2313).
    cuda_call_or_throw(cudaEventRecord(sample_gather_evt_[sample_parity_], stream),
                       "gather_sampled_tokens_async event");
    return true;
}

const int32_t* ExecSampler::wait_gathered_tokens(int parity) {
    parity &= 1;
    if (!h_sample_pinned_.as<int32_t>() || !sample_gather_evt_[parity])
        return nullptr;
    cuda_sync_or_throw(cudaEventSynchronize(sample_gather_evt_[parity]), "wait_gathered_tokens");
    return h_sample_pinned_.as<int32_t>() + (static_cast<size_t>(parity) * sample_slots_);
}

const int32_t* ExecSampler::sample_slot_base(int parity) const {
    if (!d_sample_result_.data())
        return nullptr;
    return reinterpret_cast<const int32_t*>(
        reinterpret_cast<const char*>(d_sample_result_.data()) +
        (static_cast<size_t>(parity & 1) * sample_slots_ * SAMPLE_SCRATCH_BYTES));
}

}  // namespace imp
