// Device-buffer lifecycle for the speculative paths (SpecVerifier, B-172 step 4c).

#include "runtime/spec/spec_verifier.h"

#include "compute/rowwise_topm.h"
#include "core/config/diagnostics.h"
#include "core/config/speculative.h"
#include "core/logging.h"
#include "exec/recurrent/recurrent_mixer.h"  // writes_later_snapshots
#include "memory/ssm_state.h"
#include "memory/vram_allocator.h"
#include "model/model.h"
#include "model/mtp_head.h"
#include "runtime/config.h"
#include "runtime/spec/mtp_drafter.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <utility>
#include <vector>

namespace imp {

SpecVerifier::SpecVerifier(EngineServices svc, const MtpDrafter& mtp) : svc_(svc), mtp_(mtp) {}
SpecVerifier::~SpecVerifier() = default;

bool SpecVerifier::ensure_buffers(int chunk_cap, int max_blocks) {
    if (bufs_.chunk_cap >= chunk_cap && bufs_.table_cap >= max_blocks)
        return true;
    free_buffers();
    // #1055 consolidated staging: tokens/positions/row_ctx_lens (chunk_cap
    // each) plus {ctx_len, past_len, chunk_len, snap_n}
    // live in ONE device block with a PINNED host twin: one H2D per
    // verify step instead of six (pageable sources stage through a driver
    // buffer on WSL2). Captured graphs bake the sub-pointers, so the block
    // must stay stable per capacity. Same trick for argmax+topm D2H.
    const size_t stage_ints = spec_stage_ints(chunk_cap, /*tree=*/true);
    const size_t out_ints = static_cast<size_t>(chunk_cap) * (1 + kRowwiseTopMMax);
    // T5b for the pinned twins (memory/host_pinned.h). Wrapped in a lambda so the
    // && chain still SHORT-CIRCUITS: acquiring them up front would allocate host
    // memory even when an earlier device allocation had already failed.
    auto pin = [](PinnedBuffer& b, size_t bytes) {
        b = PinnedBuffer::acquire(cuda_host_pinned_allocator(), bytes);
        return !b.empty();
    };
    const size_t n_blocks = static_cast<size_t>(max_blocks);
    VRAMAllocator& vram = svc_.vram;
    bool ok = (bufs_.d_stage = VramOwned<int32_t>(vram, stage_ints, "spec_buffers")) &&
              pin(bufs_.h_stage, stage_ints * sizeof(int32_t)) &&
              (bufs_.d_argmax = VramOwned<int32_t>(vram, out_ints, "spec_buffers")) &&
              pin(bufs_.h_argmax, out_ints * sizeof(int32_t)) &&
              (bufs_.d_block_table = VramOwned<int>(vram, n_blocks, "spec_buffers")) &&
              // SWA-group mirror (kv_cache.swa_sizing): same capacity as the
              // main table. Allocated unconditionally so a mid-session gate
              // flip can't leave it null; tiny (max_blocks ints).
              (bufs_.d_block_table_swa = VramOwned<int>(vram, n_blocks, "spec_buffers")) &&
              // #964 decode-attention verify route staging (see spec_verifier.h).
              (bufs_.d_row_block_tables = VramOwned<int>(vram, static_cast<size_t>(chunk_cap) * n_blocks,
                                                         "spec_buffers")) &&
              pin(bufs_.h_row_tables_pinned, static_cast<size_t>(chunk_cap) * max_blocks * sizeof(int32_t));
    if (ok && svc_.swa_sizing_active) {
        const size_t ints = static_cast<size_t>(chunk_cap) * n_blocks;
        ok = (bufs_.d_row_block_tables_swa = VramOwned<int>(vram, ints, "spec_buffers")) &&
             pin(bufs_.h_row_tables_swa, ints * sizeof(int32_t));
        bufs_.row_tables_swa_cleared = false;
    }
    if (!ok) {
        IMP_LOG_WARN("spec-ngram: buffer allocation failed — speculation disabled this step");
        free_buffers();
        return false;
    }
    // Sub-pointer layout (all int32): [tokens | positions | row_ctx_lens |
    // ctx_len, past_len, chunk_len] and [argmax | topm].
    bufs_.d_tokens = bufs_.d_stage.get();
    bufs_.d_positions = bufs_.d_stage.get() + chunk_cap;
    bufs_.d_row_ctx_lens = bufs_.d_stage.get() + (2ull * chunk_cap);
    bufs_.d_context_len = bufs_.d_stage.get() + (3ull * chunk_cap);
    bufs_.d_past_len = bufs_.d_context_len + 1;
    bufs_.d_chunk_len = bufs_.d_context_len + 2;
    bufs_.d_snap_n = bufs_.d_context_len + 3;
    bufs_.d_tree = bufs_.d_stage.get() + spec_stage_ints(chunk_cap, /*tree=*/false);
    bufs_.d_kv_slots = bufs_.d_tree + 1 + chunk_cap;
    bufs_.d_topm = bufs_.d_argmax.get() + chunk_cap;
    bufs_.h_topm = bufs_.h_argmax.as<int32_t>() + chunk_cap;
    bufs_.chunk_cap = chunk_cap;
    bufs_.table_cap = max_blocks;

    // diagnostics.spec_trace only: room for the chunk's full logits, so the
    // trace can report the TOP-2 GAP per row, not just the argmax id.
    // Allocated here (not lazily at the trace site) to avoid a serving-phase
    // allocation (docs/internals/MEMORY.md A3.2; the check_alloc_pairs gate
    // would flag it). Off by default: memory is taken only when asked for.
    if (svc_.rc.diagnostics->spec_trace && !bufs_.d_logits) {
        const size_t v = static_cast<size_t>(svc_.model->config().vocab_size);
        const size_t bytes = static_cast<size_t>(chunk_cap) * v * sizeof(float);
        // VramOwned, not vram.allocate() plus a matching free in
        // free_buffers(): the handle carries the allocator that produced
        // it and releases through that one, so the pair cannot be written wrong
        // and cannot be forgotten. It was correct before; it is now structural.
        bufs_.d_logits = VramOwned<float>(vram, bytes / sizeof(float), "spec_trace_logits");
        if (!bufs_.d_logits) {
            IMP_LOG_WARN(
                "spec_trace: could not allocate %.1f MiB for the logit dump - the trace "
                "will report argmax only, without the top-2 gap",
                bytes / (1024.0 * 1024.0));
        } else {
            bufs_.h_logits.assign(static_cast<size_t>(chunk_cap) * v, 0.0f);
        }
    }
    return true;
}

void SpecVerifier::stage_prev_state(int req_id, int rec_slot, int context_len, cudaStream_t stream) {
    prev_state_ = {};
    SSMState* const ssm = svc_.ssm_state.get();
    if (ssm == nullptr || rec_slot < 0 || !bufs_.state_scratch ||
        bufs_.state_scratch_bytes < ssm->per_seq_bytes())
        return;
    if (cudaMemcpyAsync(bufs_.state_scratch.get(), ssm->seq_base(rec_slot), ssm->per_seq_bytes(),
                        cudaMemcpyDeviceToDevice, stream) == cudaSuccess)
        prev_state_ = {req_id, rec_slot, context_len, mtp_.chain_serial()};
}

bool SpecVerifier::take_prev_state(int req_id, int rec_slot, int context_len) {
    return std::exchange(prev_state_, {}) == PrevState{req_id, rec_slot, context_len, mtp_.chain_serial()};
}

// Hybrid verify: scratch slab holding the committed recurrent state across
// the speculative chunk forward. Sized once (per_seq_bytes is fixed after
// init); freed with the other spec buffers.
bool SpecVerifier::ensure_state_scratch() {
    SSMState* ssm = svc_.ssm_state.get();
    if (!ssm)
        return false;
    const size_t bytes = ssm->per_seq_bytes();
    if (bufs_.state_scratch && bufs_.state_scratch_bytes >= bytes)
        return true;
    bufs_.state_scratch.reset();  // before the allocation: old and new never coexist
    prev_state_ = {};
    bufs_.state_scratch_bytes = 0;
    bufs_.state_scratch = VramOwned<char>(svc_.vram, bytes, "spec_state_scratch");
    if (!bufs_.state_scratch) {
        IMP_LOG_WARN(
            "spec-hybrid: state scratch alloc failed (%zu bytes) — "
            "speculation disabled this step",
            bytes);
        return false;
    }
    bufs_.state_scratch_bytes = bytes;
    // A second slab for the mid-chunk snapshot: the chunk writes state as of
    // its first row here (alongside the committed one at the last row), so a
    // rejected draft adopts it instead of re-forwarding a full pass (17.2 ms
    // vs a 28.5 ms verify). Optional: an allocation failure only warns, the
    // replay path still stands.
    // Through the VRAM allocator, not cudaMalloc: invariant I1 confines
    // direct driver calls to src/memory/, and this file's alloc-site
    // allowlist only ever shrinks (a raw pair here broke the Alloc-sites
    // gate, #1459).
    if (!bufs_.state_snap) {
        // One slab per row the kernels snapshot (snap_rows): slab k = state after chunk row k.
        bufs_.state_snap = VramOwned<char>(svc_.vram, bytes * static_cast<size_t>(snap_rows()),
                                           "spec_state_snapshot");
        bufs_.state_snap2_off = (bufs_.state_snap && snap_rows() >= 2) ? static_cast<int64_t>(bytes) : 0;
        bufs_.state_snap_count = bufs_.state_snap ? snap_rows() : 1;
        if (!bufs_.state_snap)
            IMP_LOG_WARN(
                "spec-hybrid: snapshot slab alloc failed (%zu bytes) — partial acceptances "
                "will re-forward instead of adopting the snapshot",
                bytes);
    }
    return true;
}

// Slab k holds the state after chunk row k. The block drafter (speculative.dspark_model) gets one slab per
// partial acceptance, kSpecBlockSnapSlabs.
int SpecVerifier::snap_rows() const {
    const Model* model = svc_.model.get();
    if (!model || !RecurrentMixer::writes_later_snapshots(*model))
        return 1;
    return svc_.rc.speculative->dspark_model.empty() ? 2 : cfg::kSpecBlockSnapSlabs;
}

bool SpecVerifier::state_scratch_wanted() const {
    const auto& scfg = *svc_.rc.speculative;
    const Model* model = svc_.model.get();
    const bool mtp = scfg.mtp_k != 0 && model && model->mtp_ && model->mtp_->loaded;
    return scfg.ngram || scfg.suffix || scfg.capture || mtp || mtp_.enabled();
}

// KV plan charge for the scratch: (1 + snapshot rows) x (pool footprint / pool slots), 0 without recurrent
// state. Plus the bound verify's factor rows, one per verify group and draft before the last
// (speculative.mtp_batch_verify_factor_row).
size_t SpecVerifier::state_scratch_plan_bytes(size_t ssm_footprint_bytes, int reserved_slots) const {
    const size_t slots = static_cast<size_t>(std::max(0, svc_.rt.max_batch_size)) +
                         static_cast<size_t>(std::max(0, reserved_slots));
    if (ssm_footprint_bytes == 0 || slots == 0 || !state_scratch_wanted())
        return 0;
    return ((1 + static_cast<size_t>(snap_rows())) * (ssm_footprint_bytes / slots)) +
           mtp_bound_verify_factor_row_plan_bytes(svc_.rc, svc_.model.get(), svc_.rt.max_batch_size);
}

// Init-time allocation of the hybrid verify scratch; a no-op once sized or on a non-hybrid model.
void SpecVerifier::prewarm_state_scratch() {
    if (!svc_.ssm_state || bufs_.state_scratch)
        return;
    if (!ensure_state_scratch())
        return;
    const int slabs = 1 + (bufs_.state_snap ? snap_rows() : 0);
    IMP_LOG_INFO("[spec] hybrid state scratch prewarmed: %.1f MiB (%d x %.1f MiB recurrent slot%s)",
                 (bufs_.state_scratch_bytes * static_cast<size_t>(slabs)) / (1024.0 * 1024.0), slabs,
                 bufs_.state_scratch_bytes / (1024.0 * 1024.0),
                 bufs_.state_snap ? "" : ", snapshot slab failed");
}

void SpecVerifier::free_buffers() {
    // The spec_trace logit dump releases itself: VramOwned frees through the
    // allocator it was built from. reset() rather than waiting for ~Engine,
    // because this function's contract is that the buffers are gone after it.
    bufs_.d_logits.reset();
    bufs_.h_logits.clear();
    bufs_.h_logits.shrink_to_fit();
    bufs_.state_snap.reset();
    bufs_.state_snap2_off = 0;
    bufs_.state_snap_count = 1;
    // Captured verify graphs bake these buffer pointers — drop them first.
    free_graphs();
    bufs_.state_scratch.reset();
    bufs_.state_scratch_bytes = 0;
    prev_state_ = {};
    bufs_.row_tables_rows = 0;
    bufs_.row_tables_ints = 0;
    bufs_.block_table_sent.clear();
    bufs_.joint_tables.clear();
    // d_tokens/positions/row_ctx_lens/context_len/past_len/
    // chunk_len are sub-pointers into d_stage; d_topm into
    // d_argmax: only the block heads own.
    bufs_.d_stage.reset();
    bufs_.d_block_table.reset();
    bufs_.d_block_table_swa.reset();
    bufs_.d_row_block_tables.reset();
    bufs_.d_row_block_tables_swa.reset();
    bufs_.d_argmax.reset();
    bufs_.h_stage.reset();
    bufs_.d_tokens = nullptr;
    bufs_.d_positions = nullptr;
    bufs_.d_row_ctx_lens = nullptr;
    bufs_.h_row_tables_pinned.reset();
    bufs_.h_row_tables_swa.reset();
    bufs_.d_context_len = nullptr;
    bufs_.d_past_len = nullptr;
    bufs_.d_chunk_len = nullptr;
    bufs_.h_argmax.reset();
    bufs_.d_topm = nullptr;
    bufs_.h_topm = nullptr;
    bufs_.chunk_cap = 0;
    bufs_.table_cap = 0;
}

}  // namespace imp
