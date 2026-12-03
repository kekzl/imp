#pragma once

// Device row masks of one sampled constrained verify chunk (row 125): runtime/spec_masked_rows.h over
// the request's ConstraintManager, applied by ExecSampler::greedy_argmax_all through row_mask.

#include "exec/greedy_argmax_args.h"
#include "runtime/constraint_manager.h"
#include "runtime/spec_masked_rows.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace imp {

// MaskedVerifyRows' FSM on the device: row j masked by apply_constraint_mask with the remaining
// output allowance of output index size() + j (the JSON force-close budget, #1104).
struct DeviceRowFsm {
    ConstraintManager& cm;
    int vocab = 0;
    int remaining0 = 0;  // req.max_tokens - req.output_tokens.size() at row 0
    cudaStream_t stream = nullptr;
    double mask_ms = 0;      // host wall of the row mask builds (spec_mask_econ.h)
    double mask_max_ms = 0;  // the slowest row of them

    [[nodiscard]] ConstraintManager::Snapshot snapshot() const { return cm.snapshot(); }
    void restore(const ConstraintManager::Snapshot& s) { cm.restore(s); }
    void mask(float* d_row, int j);
    [[nodiscard]] bool last_mask_allows(int32_t tok) const { return cm.last_mask_allows(tok); }
    void update(int32_t tok) { cm.update(tok); }
};

class SpecConstrainedRows {
public:
    // draft: the chunk's drafts (row j checks draft[j]); n_rows: real chunk rows (drafts + bonus).
    SpecConstrainedRows(ConstraintManager& cm, std::span<const int32_t> draft, int n_rows, int vocab,
                        int remaining0, cudaStream_t stream)
        : fsm_{cm, vocab, remaining0, stream, 0.0, 0.0},
          rows_(fsm_, draft, n_rows),
          hook_([this](float* d_row, int row) { rows_.mask(d_row, row); }) {}
    SpecConstrainedRows(const SpecConstrainedRows&) = delete;
    SpecConstrainedRows& operator=(const SpecConstrainedRows&) = delete;

    // GreedyArgmaxArgs::row_mask.
    [[nodiscard]] const VerifyRowMask* hook() const { return &hook_; }
    [[nodiscard]] bool extends(int j) const { return rows_.extends(j); }
    [[nodiscard]] int masked() const { return rows_.masked(); }
    [[nodiscard]] double mask_ms() const { return fsm_.mask_ms; }
    [[nodiscard]] double mask_max_ms() const { return fsm_.mask_max_ms; }
    // The FSM back where it was before row 0 (also on destruction).
    void finish() { rows_.finish(); }

private:
    DeviceRowFsm fsm_;
    MaskedVerifyRows<DeviceRowFsm> rows_;
    VerifyRowMask hook_;
};

}  // namespace imp
