// ExecSampler scratch and host staging: the sampler slots, row-sampler args and gather events
// (allocate_auxiliary_buffers), the coupled MTP draft draws lm_head_rows_argmax draws inside the head
// pass, the pinned logprob logits, and their release in free_buffers. No kernel launch in this TU.

#include "compute/mtp_draft_rows.h"
#include "compute/sampling.h"
#include "exec/output/exec_sampler.h"
#include "exec/gemm/gemm_router.h"
#include "model/model.h"
#include "exec/executor_sampling_internal.h"
#include "exec/lm_head_route.h"
#include "quant/nvfp4_quant.h"
#include "core/logging.h"
#include "memory/engine_arena.h"
#include "memory/host_pinned.h"

#include <cuda_runtime.h>

#include <algorithm>

namespace imp {

namespace {

// ExecSampler's sampling buffers, by reference (member name minus the trailing underscore).
struct SampleBuffers {
    int& sample_slots;
    StableSpan<int32_t>& d_sample_result;
    PinnedBuffer& h_sample_pinned;
    PinnedBuffer& h_row_args;
    StableSpan<TopkRowArgs>& d_row_args;
    PinnedBuffer& h_greedy_args;
    StableSpan<GreedyRowArgs>& d_greedy_args;
    PinnedBuffer& h_pen_args;
    StableSpan<PenaltyRowArgs>& d_pen_args;
    CudaEvent (&sample_gather_evt)[2];
};

// Row-batched sampler args: pinned staging + device mirror (one H2D per
// decode step for the whole batch).
void take_row_sampler_args(SampleBuffers& s) {
    // Device mirror is engine-persistent (T2), sized from max_logit_tokens_, ~115 KiB, reused
    // every decode step. No direct-allocation fallback: null falls back to per-row sampling
    // (AUDIT B47, A7 step 4b.2).
    // A reconfigure strands the superseded slab in the bump arena (bounded, one-time; same
    // trade as the MMVQ tenant): 115 KiB against 120 MiB arena slack.
    StableSpan<std::byte> slab = engine_arena().take_bytes(2 * sizeof(TopkRowArgs) * s.sample_slots);
    s.h_row_args = PinnedBuffer::acquire(cuda_host_pinned_allocator(),
                                         2 * sizeof(TopkRowArgs) * s.sample_slots);
    if (s.h_row_args.empty() || slab.empty()) {
        IMP_LOG_WARN("row-batched sampler args alloc failed — falling back to per-row sampling");
        s.h_row_args.reset();
        s.d_row_args = {};
    } else {
        s.d_row_args = slab.as<TopkRowArgs>();
    }
    // Greedy + penalty row staging (same tier, same fallback contract:
    // an empty slab just means those rows launch per-row as before).
    StableSpan<std::byte> gslab = engine_arena().take_bytes(2 * sizeof(GreedyRowArgs) * s.sample_slots);
    s.h_greedy_args = PinnedBuffer::acquire(cuda_host_pinned_allocator(),
                                            2 * sizeof(GreedyRowArgs) * s.sample_slots);
    if (s.h_greedy_args.empty() || gslab.empty()) {
        s.h_greedy_args.reset();
        s.d_greedy_args = {};
    } else {
        s.d_greedy_args = gslab.as<GreedyRowArgs>();
    }
    StableSpan<std::byte> pslab = engine_arena().take_bytes(2 * sizeof(PenaltyRowArgs) * s.sample_slots);
    s.h_pen_args = PinnedBuffer::acquire(cuda_host_pinned_allocator(),
                                         2 * sizeof(PenaltyRowArgs) * s.sample_slots);
    if (s.h_pen_args.empty() || pslab.empty()) {
        s.h_pen_args.reset();
        s.d_pen_args = {};
    } else {
        s.d_pen_args = pslab.as<PenaltyRowArgs>();
    }
}

void alloc_sampling_buffers(SampleBuffers& s, int max_logit_tokens) {
    // One SAMPLE_SCRATCH_BYTES slot per batched decode sequence (result + multi-block
    // partial scratch, greedy and top-k/top-p; SAMPLE_SCRATCH_BYTES >= ARGMAX_SCRATCH_BYTES).
    // Slot 0 is the single-sequence layout. Allocated x2 (parity halves) so pipelined decode
    // can enqueue step N+1 while step N's gather is still in flight.
    {
        s.sample_slots = std::max(1, max_logit_tokens);
        // T2 (A7 step 4b.2): max_logit_tokens_ = max(max_batch, 8), the batch not the context,
        // ~1 MiB; exec_t2_demand charges it as sample_scratch. No fallback: a null buffer means
        // "no batched sampling", zeroing sample_slots_ (AUDIT B53).
        StableSpan<std::byte> slab = engine_arena().take_bytes(2 * static_cast<size_t>(s.sample_slots) *
                                                               SAMPLE_SCRATCH_BYTES);
        if (slab.empty()) {
            IMP_LOG_ERROR("Failed to obtain the sampling result buffer from the T2 arena");
            s.d_sample_result = {};
            s.sample_slots = 0;
        } else {
            s.d_sample_result = slab.as<int32_t>();
        }
    }

    // Pinned host buffer for async sampling D2H copy (avoids stack-variable
    // sync) — one int32 per batched slot.
    if (s.h_sample_pinned.empty() && s.d_sample_result) {
        // T5b (memory/host_pinned.h). Same failure contract as before: an empty
        // buffer disables the async D2H path, which every consumer tests for.
        s.h_sample_pinned = PinnedBuffer::acquire(cuda_host_pinned_allocator(),
                                                  2 * sizeof(int32_t) * s.sample_slots);
        if (s.h_sample_pinned.empty())
            IMP_LOG_WARN("pinned sample buffer unavailable — async sample D2H disabled");
    }

    if (s.h_row_args.empty() && s.d_sample_result && s.sample_slots > 0)
        take_row_sampler_args(s);

    // Per-parity gather-done events for the pipelined split gather/wait.
    for (int p = 0; p < 2; ++p) {
        if (!s.sample_gather_evt[p])
            (void)s.sample_gather_evt[p].create(cudaEventDisableTiming);  // stays null on failure
    }
}

}  // namespace

bool ExecSampler::ensure_draft_draw_scratch_() {
    if (draft_draw_scratch_ && !h_draft_draw_args_.empty())
        return true;
    if (svc_.vram == nullptr || draft_draw_scratch_)
        return false;
    draft_draw_scratch_ = VramOwned<char>(*svc_.vram,
                                          verify_sample_args_bytes(kDraftDrawRows) +
                                              (static_cast<size_t>(kDraftDrawRows) * SAMPLE_SCRATCH_BYTES),
                                          "mtp_draft_draw_rows");
    h_draft_draw_args_ = PinnedBuffer::acquire(cuda_host_pinned_allocator(),
                                               static_cast<size_t>(kDraftDrawRows) * sizeof(TopkRowArgs));
    return draft_draw_scratch_ && !h_draft_draw_args_.empty();
}

int ExecSampler::draft_rows_vocab_(const NvFP4QuantResult* draft_nvfp4, int draft_vocab) const {
    const void* w8 = nullptr;
    const float* s8 = nullptr;
    const bool w4a16 = draft_nvfp4 != nullptr && draft_nvfp4->packed_data != nullptr;
    // Same route as lm_head_rows_argmax; the FP8 arm does not depend on the tile scratch.
    const bool fp8 = draft_head_route(w4a16, gemm_.lm_head_fp8_view(w8, s8), gemm_.lm_head_sfatom_ready_,
                                      /*tile_scratch=*/true) == DraftHeadRoute::Fp8Head;
    // A draft copy over a head prefix (QuantPipeline::mtp_draft_lm_head_nvfp4_) holds N < vocab rows.
    return mtp_draft_pass_rows(svc_.model->config().vocab_size, w4a16 ? draft_nvfp4->N : 0, fp8, draft_vocab);
}

int ExecSampler::stage_draft_draws(const VerifySampling* draws, int n, int m,
                                   const NvFP4QuantResult* draft_nvfp4, int draft_vocab,
                                   cudaStream_t stream) {
    if (!svc_.initialized || draws == nullptr || n <= 0 || m <= 0 || n > kDraftDrawRows ||
        !ensure_draft_draw_scratch_())
        return 0;
    // Row lv * m + i reads chunk row i % mb of its call's logits (lm_head_rows_argmax packs V to a row).
    const size_t V = static_cast<size_t>(draft_rows_vocab_(draft_nvfp4, draft_vocab));
    const int mb = svc_.max_logit_tokens > 0 ? svc_.max_logit_tokens : 1;
    auto* h_args = h_draft_draw_args_.as<TopkRowArgs>();
    char* slots = draft_draw_scratch_.get() + verify_sample_args_bytes(kDraftDrawRows);
    int max_top_k = 0;
    for (int r = 0; r < n; ++r) {
        if (draws[r].top_k < 1 || draws[r].top_k > SAMPLE_MAX_TOP_K)
            return 0;
        max_top_k = std::max(max_top_k, draws[r].top_k);
        stage_draft_row(static_cast<const float*>(svc_.logits.data) + (static_cast<size_t>((r % m) % mb) * V),
                        draws[r], slots + (static_cast<size_t>(r) * SAMPLE_SCRATCH_BYTES), h_args[r]);
    }
    if (cudaMemcpyAsync(draft_draw_scratch_.get(), h_args, static_cast<size_t>(n) * sizeof(TopkRowArgs),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return 0;
    return max_top_k;
}

void ExecSampler::allocate_sample_buffers(int max_logit_tokens) {
    SampleBuffers sample{sample_slots_,  d_sample_result_, h_sample_pinned_, h_row_args_, d_row_args_,
                         h_greedy_args_, d_greedy_args_,   h_pen_args_,      d_pen_args_, sample_gather_evt_};
    alloc_sampling_buffers(sample, max_logit_tokens);
}

void ExecSampler::release_verify_scratch() {
    if (verify_argmax_scratch_) {
        verify_argmax_scratch_.reset();
        verify_argmax_scratch_sz_ = 0;
    }
    if (verify_pen_counts_) {
        verify_pen_counts_.reset();
        verify_pen_counts_cap_ = 0;
    }
}

void ExecSampler::release_sample_buffers() {
    if (d_sample_result_) {
        // Arena-owned since A7 step 4b.2 — no free here; ~Engine closes the arena
        // after every executor teardown.
        d_sample_result_ = {};
    }
    // T5b owners: reset() releases, and doing it twice is a no-op — the
    // hand-written cudaFreeHost pairs are gone (memory/host_pinned.h).
    h_sample_pinned_.reset();
    h_row_args_.reset();
    h_greedy_args_.reset();
    h_pen_args_.reset();
    d_greedy_args_ = {};  // arena-owned, like d_row_args_ below
    d_pen_args_ = {};
    n_pending_greedy_rows_ = 0;
    n_pending_pen_rows_ = 0;
    for (auto& e : banned_cache_entries_)
        e = BannedCacheEntry{};  // releases e.d
    banned_cache_next_ = 0;
    if (d_row_args_) {
        // Arena-owned since A7 step 4b.2 — no free here. The arena is closed by
        // ~Engine, after every executor teardown.
        d_row_args_ = {};
    }
    for (int p = 0; p < 2; ++p) {
        sample_gather_evt_[p].reset();
    }
    sample_parity_ = 0;
    h_logits_pinned_.reset();
    h_logits_pinned_size_ = 0;
}

void ExecSampler::ensure_logits_pinned(int total_floats) {
    if (!h_logits_pinned_.empty() && h_logits_pinned_size_ >= total_floats)
        return;
    // Move-assignment releases the previous buffer, so the grow path has no
    // free of its own to get wrong (T5b, memory/host_pinned.h).
    h_logits_pinned_ = PinnedBuffer::acquire(cuda_host_pinned_allocator(),
                                             static_cast<size_t>(total_floats) * sizeof(float));
    h_logits_pinned_size_ = h_logits_pinned_.empty() ? 0 : total_floats;
}

}  // namespace imp
