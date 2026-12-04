#pragma once

// Outputs of the forward pass (B-173 step 2): per-row and row-batched sampling, sampled speculative verify,
// coupled MTP draft draws, perplexity, prompt logprobs and the eval-side LM-head batch driver.
// Held by value in GraphExecutor (sampler()); reads executor state through ExecServices and the LM head
// through GemmRouter, no back-pointer.

#include "compute/sampling.h"
#include "core/cuda_raii.h"
#include "core/tensor.h"
#include "exec/exec_services.h"
#include "exec/greedy_argmax_args.h"
#include "exec/inference_state.h"
#include "memory/device_owned.h"
#include "memory/host_pinned.h"
#include "memory/span.h"
#include "memory/vram_owned.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

namespace imp {

class GemmRouter;  // exec/gemm/gemm_router.h
struct NvFP4QuantResult;

class ExecSampler {
public:
    ExecSampler(ExecServices svc, GemmRouter& gemm) : svc_(svc), gemm_(gemm) {}
    ExecSampler(const ExecSampler&) = delete;
    ExecSampler& operator=(const ExecSampler&) = delete;

    // Teacher-forced perplexity over tokens[0..n-1]. Call AFTER a SINGLE-CHUNK
    // prefill of the same tokens (uses the persistent hidden_). Bench/eval
    // only. For chunked prefill use OutputCapture::begin/end_perplexity_capture,
    // which accumulates via perplexity_nll_partial after every chunk.
    double perplexity_nll(std::span<const int32_t> tokens, cudaStream_t stream = nullptr);

    // Per-chunk NLL accumulation: applies the tier-aware LM head to
    // hidden_[0..chunk_len-1] (absolute corpus positions chunk_start..+len-1),
    // writes -log p(next token) into d_nll[global_pos]. Enqueues on `stream`
    // only; caller reduces after a sync. Overwrites logits_: call only after
    // all reads of the chunk's logits are done. Optional d_match: greedy argmax == actual next token.
    void perplexity_nll_partial(const int32_t* d_tokens, int n_total, int chunk_start, int chunk_len,
                                double* d_nll, cudaStream_t stream, int32_t* d_match = nullptr);

    // Prompt logprobs (#2207) for hidden_[0..n_rows): row r scores d_targets[r]; writes logprob,
    // 1-based rank and top_n (id, logprob) per row. Enqueue only; overwrites logits_ like the above.
    // d_logits [chunk_rows x vocab] FP32: one LM-head GEMM per chunk (#2257); null = per-batch driver.
    void prompt_logprobs_partial(const int32_t* d_targets, int n_rows, int top_n, float* d_lp,
                                 int32_t* d_rank, int32_t* d_top_ids, float* d_top_lp, float* d_logits,
                                 int chunk_rows, cudaStream_t stream);

    // Greedy verify for n-gram speculative decoding: applies the tier-aware LM
    // head to hidden_[0..n_rows-1] (same logits as production greedy, incl.
    // softcap), writes argmax to d_out. Overwrites logits_.
    // Optional penalties: d_hist ends with the chunk's t0; d_draft holds chunk
    // tokens after t0, so row j also penalizes d_draft[0..j-1] (production parity).
    // d_topm/topm: writes each row's top-M post-penalty logit ids, harvested by
    // the Token-Recycling adjacency drafter.
    // allow_w4a4_head: batched-decode W4A4 LM head instead of the per-row GEMV.
    // d_banned_alt/h_row_alt: per-request think-stop mask for rows where
    // h_row_alt[row]!=0, in place of d_banned.
    // h_row_hist/h_row_pens: per-row penalty histories for a batched chunk's
    // mixed-request rows, applied before the ban and argmax. Exclusive with d_hist.
    // set_verify_sampling(s): until reset with nullptr, row r draws from s instead of the argmax.
    void set_verify_sampling(const VerifySampling* s) {
        verify_sampling_ = s ? std::optional(*s) : std::nullopt;
        verify_rows_.clear();
    }
    // set_verify_sampling_rows(rows, n): a mixed-request chunk (batched verify) until reset with
    // set_verify_sampling(nullptr). Row r draws with rows[r], seed rows[r].seed0 as given; top_k 0 = argmax
    // row.
    void set_verify_sampling_rows(const VerifySampling* rows, int n) {
        verify_sampling_.reset();
        verify_rows_.assign(rows, rows + n);
    }
    void greedy_argmax_all(const GreedyArgmaxArgs& a);

    // LM head + argmax over EXTERNAL, already-normed rows ([n_rows,d_model]
    // FP16, e.g. MTP head output): draft_nvfp4 (W4A16, one weight pass per 4 rows) when given, else the
    // batched-decode W4A4 LM head, else the FP8 head, no output norm applied. False (nothing written) when
    // none is built or on a GEMM failure.
    // draft_vocab > 0: the draft copy or the FP8 head scores rows [0, draft_vocab) only (mtp_draft_vocab).
    // draw_top_k > 0: rows draw_row0.. of stage_draft_draws are drawn instead of the argmax.
    // d_top2: ranks 1-2 of every scored row, 2 ints per row (diagnostics.mtp_alt_probe), nullptr = none.
    [[nodiscard]] bool lm_head_rows_argmax(const void* d_rows, int n_rows, int32_t* d_out,
                                           cudaStream_t stream, const NvFP4QuantResult* draft_nvfp4 = nullptr,
                                           int draft_vocab = 0, int draw_row0 = 0, int draw_top_k = 0,
                                           int32_t* d_top2 = nullptr);
    // Coupled MTP drafts (coupled MTP drafts): stages draws[n] (row lv * m + i = the i-th row of
    // the lv-th lm_head_rows_argmax call of one head pass, top_k in [1, SAMPLE_MAX_TOP_K]) and uploads the
    // args. Returns the largest top_k, 0 = nothing staged (the pass takes the argmax).
    static constexpr int kDraftDrawRows = 32;  // 4 draft levels x 8 requests, 2.02 MiB
    [[nodiscard]] int stage_draft_draws(const VerifySampling* draws, int n, int m,
                                        const NvFP4QuantResult* draft_nvfp4, int draft_vocab,
                                        cudaStream_t stream);

    // Materializes the LM-head projection of hidden_[0..n_rows) into
    // d_out[n_rows,vocab_size] fp32 (same re-projection as greedy_argmax_all,
    // but copying rows instead of reducing). Consumed by the spec trace
    // (spec_trace.cpp). Call while the chunk-forward workspace is still active.
    void project_logits_all(int n_rows, float* d_out, cudaStream_t stream);

    // Sample tokens from pre-computed logits (for use after CUDA graph execution).
    std::vector<int32_t> sample_from_logits(const Tensor& logits, const InferenceState& state,
                                            cudaStream_t stream = nullptr);

    // Single-token sampling, avoids a vector alloc; use for single-sequence
    // decode. Enqueue-only per-row sampling into scratch slot slot_idx (no
    // readback/sync); returns false for sync-only modes (mirostat, logit_bias,
    // CUB top_k) without touching the row. Gather via collect_sampled_tokens.
    [[nodiscard]] bool sample_single_from_logits_async(const Tensor& logits, const InferenceState& state,
                                                       int slot_idx, cudaStream_t stream = nullptr);
    // collect / gather: a failed row-sampler launch throws, never a stale slot as a token (#2310).
    const int32_t* collect_sampled_tokens(int n_slots, cudaStream_t stream = nullptr);
    // One-launch append of this step's sampled tokens (strided slots, ACTIVE
    // parity half) into per-request device penalty histories: row i maps
    // slot i -> hist[slots[i]*cap+offs[i]]; offs[i]<0 skips. Enqueue after the
    // row samplers, before the parity flip.
    [[nodiscard]] bool append_sampled_history(const PenaltyAppendArgs& args, int32_t* d_hist,
                                              cudaStream_t stream = nullptr);

    // Parity-buffered sampling for pipelined batched decode: slot region,
    // pinned gather buffer, and top-k staging are allocated x2; parity selects
    // the active half so step N+1's sampler chains enqueue into p^1 while step
    // N's tokens (p) are still in flight to host. gather_sampled_tokens_async
    // replaces the stream sync with an event; wait_gathered_tokens waits only
    // that event. Non-pipelined callers run at parity 0.
    void set_sample_parity(int parity) { sample_parity_ = parity & 1; }
    int sample_parity() const { return sample_parity_; }
    [[nodiscard]] bool gather_sampled_tokens_async(int n_slots, cudaStream_t stream = nullptr);
    const int32_t* wait_gathered_tokens(int parity);
    // Device pointer of slot 0 of the given parity set (the chain-advance
    // kernel reads sampled tokens strided by SAMPLE_SCRATCH_BYTES from here).
    const int32_t* sample_slot_base(int parity) const;
    [[nodiscard]] bool sample_pipeline_ready() const {
        return d_sample_result_.data() && !h_sample_pinned_.empty() && !h_row_args_.empty() &&
               d_row_args_.data() && sample_gather_evt_[0] && sample_gather_evt_[1];
    }
    int32_t sample_single_from_logits(const Tensor& logits, const InferenceState& state,
                                      cudaStream_t stream = nullptr);

    // Grow-once scratch for the speculative verify path (argmax partials,
    // per-vocab penalty counts), sized from init-time constants so the engine
    // pre-warms it instead of letting the first verify step allocate while serving.
    [[nodiscard]] bool ensure_verify_scratch(bool with_penalties);
    // Sampled-verify rows: TopkRowArgs + SAMPLE_SCRATCH_BYTES per row (~64.5 KiB).
    [[nodiscard]] bool ensure_verify_sample_scratch(int rows);
    void prewarm_verify_scratch(int sample_rows = 0, bool draft_draws = false);

    // Pre-allocated device buffer for sampling output (stable address for CUDA graph).
    int32_t* d_sample_result() const { return d_sample_result_.data(); }
    // Pinned twin of slot 0 per parity (forward(): async D2H of the sampled token); null when absent.
    int32_t* h_sample_pinned() const { return h_sample_pinned_.as<int32_t>(); }

    // Pinned host buffer for logprobs extraction.
    float* h_logits_pinned() const { return h_logits_pinned_.as<float>(); }

    // Ensure pinned logits buffer is allocated for the given number of floats.
    // For single sequence: pass vocab_size. For batched logprobs: pass vocab_size * n_sequences.
    void ensure_logits_pinned(int total_floats);

    // Shared eval-side LM-head driver: applies the tier-aware LM head to
    // hidden_[0..n_rows) in batches of max_logit_tokens_, calling
    // consume(logits_view, row0, csz) per batch (softcap already applied).
    // Used by perplexity_nll_partial and greedy_argmax_all. allow_w4a4_head
    // routes NVFP4 LM heads through the NVFP4-activation tile GEMM (true
    // only for the perplexity harness); spec-decode verify passes false so
    // batch=1 output stays bit-identical to the FP16-activation GEMV.
    void for_each_lm_head_batch_(int n_rows, cudaStream_t stream, bool allow_w4a4_head,
                                 const std::function<void(const Tensor&, int, int)>& consume);
    // The LM-head driver's input: lm_rows_ (logit lens, FP16 [n x d_model]) while set, else hidden_[0..n).
    const Tensor* lm_rows_ = nullptr;
    // While set the driver skips the final norm and the logit softcap (DoLa premature rows, core/dola.h).
    bool lm_raw_ = false;

    // allocate_auxiliary_buffers: slots, pinned gather, row-sampler args, gather events (T2 arena + pinned).
    void allocate_sample_buffers(int max_logit_tokens);
    // free_buffers, at the points the fields were released before: verify argmax/penalty scratch first,
    // the sampler slots, args, ban cache, events and pinned logits later.
    void release_verify_scratch();
    void release_sample_buffers();

private:
    [[nodiscard]] Tensor lm_head_rows_(int n) const;
    // Prompt logprobs (#2257): LM head for hidden_[row0, row0 + csz) into lg (FP32, vocab slabs of
    // slab_w columns, compute/prompt_logprobs_rows.h). False = no one-GEMM route, nothing written.
    [[nodiscard]] bool prompt_lm_head_chunk_(int row0, int csz, float* lg, int& slab_w, cudaStream_t stream);
    // greedy_argmax_all's per-batch pick: argmax, or a draw per row under set_verify_sampling.
    void pick_verify_rows_(const Tensor& lg, int row0, int csz, int n_rows, int32_t* d_out,
                           cudaStream_t stream);
    // Under set_verify_sampling_rows: each run of sampled rows in [row0, row0 + csz) overwrites the argmax.
    void draw_verify_row_runs_(const Tensor& lg, int row0, int csz, int n_rows, int32_t* d_out,
                               cudaStream_t stream);

    // Spec-decode verify argmax partials (lazy, grows only; freed in
    // free_buffers).
    DeviceOwned<void> verify_argmax_scratch_;
    size_t verify_argmax_scratch_sz_ = 0;
    // Spec-decode verify penalty counts: [vocab] int32 occurrence counts of
    // the shared history (lazy; freed in free_buffers).
    DeviceOwned<int32_t> verify_pen_counts_;
    int verify_pen_counts_cap_ = 0;
    // Sampled verify: device [rows x TopkRowArgs (256-aligned) | rows x SAMPLE_SCRATCH_BYTES], pinned args
    // twin.
    std::optional<VerifySampling> verify_sampling_;
    std::vector<VerifySampling> verify_rows_;  // set_verify_sampling_rows, indexed by chunk row
    VramOwned<char> verify_sample_scratch_;
    PinnedBuffer h_verify_sample_args_;
    int verify_sample_rows_cap_ = 0;
    // Coupled MTP draft draws, same layout for kDraftDrawRows rows. Allocated once, never regrown: a
    // head-pass graph bakes the pointers.
    VramOwned<char> draft_draw_scratch_;
    PinnedBuffer h_draft_draw_args_;
    [[nodiscard]] bool ensure_draft_draw_scratch_();
    // Logit columns lm_head_rows_argmax scores per row (the FP8 head's draft_vocab prefix, else the vocab).
    [[nodiscard]] int draft_rows_vocab_(const NvFP4QuantResult* draft_nvfp4, int draft_vocab) const;

    // Pre-allocated sampling result buffers (avoids cudaMalloc/cudaFree per token).
    void apply_row_filters_(float* lp, int vocab, const InferenceState& state, cudaStream_t stream);
    // nullptr only for an empty list; alloc or upload failure throws (#2313).
    const int32_t* banned_cache_(const InferenceState& state, cudaStream_t stream);
    // Flushes return the args-upload or launch status; != cudaSuccess = those rows
    // hold stale tokens (#2310, #2313).
    [[nodiscard]] cudaError_t flush_pending_topk_rows_(cudaStream_t stream);
    // Row-batched top-k/top-p staging: sample_single_from_logits_async stashes
    // eligible rows here instead of launching; collect_sampled_tokens uploads
    // args (one pinned H2D) and fires ONE partial + ONE finalize launch for
    // the whole batch. Greedy rows launch immediately.
    PinnedBuffer h_row_args_;             // pinned, 2 x sample_slots_ entries (parity halves, T5b)
    StableSpan<TopkRowArgs> d_row_args_;  // device mirror (same layout)
    int n_pending_topk_rows_ = 0;
    int pending_topk_max_k_ = 0;
    int pending_topk_vocab_ = 0;
    // Greedy + penalty row staging, same stash/flush contract as top-k above.
    // Flush order in the collectors is penalties -> greedy -> top-k, preserving
    // each row's own penalties-before-sampler order on the single stream.
    [[nodiscard]] cudaError_t flush_pending_greedy_rows_(cudaStream_t stream);
    [[nodiscard]] cudaError_t flush_pending_penalty_rows_(cudaStream_t stream);
    PinnedBuffer h_greedy_args_;               // pinned, 2 x sample_slots_ (parity halves)
    StableSpan<GreedyRowArgs> d_greedy_args_;  // device mirror
    int n_pending_greedy_rows_ = 0;
    PinnedBuffer h_pen_args_;                // pinned, 2 x sample_slots_ (parity halves)
    StableSpan<PenaltyRowArgs> d_pen_args_;  // device mirror
    int n_pending_pen_rows_ = 0;
    int pending_sample_vocab_ = 0;
    // Static banned-token list cache (see apply_row_filters_): one device copy
    // PER list, keyed on host pointer + count, freed in free_buffers. The
    // penalty stash keeps a row's pointer until the flush, so two lists in one
    // step (stop mask on a thinking row, plain bans on a closed one) must not
    // share a buffer: a closed row then read the mask and never sampled EOS (#2019).
    struct BannedCacheEntry {
        const int32_t* src = nullptr;
        int n = 0;
        DeviceOwned<int32_t> d;
        size_t cap = 0;
    };
    static constexpr int kBannedCacheEntries = 4;
    BannedCacheEntry banned_cache_entries_[kBannedCacheEntries];
    int banned_cache_next_ = 0;
    StableSpan<int32_t> d_sample_result_;  // device buffer for argmax/sample kernel output
                                           // (2 x sample_slots_ x SAMPLE_SCRATCH_BYTES parity
                                           // halves; slot 0 of parity 0 = single-seq)
    PinnedBuffer h_sample_pinned_;         // async D2H sample result staging (T5b)
                                           // (2 x sample_slots_ int32s, parity halves)
    int sample_slots_ = 0;                 // batched sampling slots per parity set (= max_batch_size)
    int sample_parity_ = 0;                // active parity half for async enqueue/flush/gather
    CudaEvent sample_gather_evt_[2];       // per-parity gather-done events

    // Pinned host buffer for logprobs extraction (D2H copy of logits)
    PinnedBuffer h_logits_pinned_;  // [vocab_size] pinned host memory (T5b)
    int h_logits_pinned_size_ = 0;  // vocab_size used for allocation

    ExecServices svc_;
    GemmRouter& gemm_;
};

}  // namespace imp
