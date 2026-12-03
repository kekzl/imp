#pragma once

// Constraint masks of a sampled verify chunk (row 125), shared by the engine (device rows,
// spec/spec_constrained.cpp) and tests/test_spec_masked_rows.cpp (host rows, on a CPU).
//
// Row j draws from the request's masked distribution in the FSM state after draft[0..j-1], the state
// the eager step would mask in had it emitted those drafts. Row j's draw is what the eager step
// samples there, so accepting while draw == draft is exact rejection sampling with a masked p.
// The first draft its own row's mask disallows ends the masking: that row never draws it, later rows
// are unreachable and stay unmasked (extends() keeps them out of the accept loop).

#include <cstdint>
#include <span>
#include <utility>

namespace imp {

// Fsm: Snap snapshot() const; void restore(const Snap&); void mask(Row, int j) (the row's mask in the
// current state, j = row index); bool last_mask_allows(int32_t) const (that mask's verdict);
// void update(int32_t). The FSM leaves this object in the state it entered (restore in finish()).
template <class Fsm>
class MaskedVerifyRows {
public:
    MaskedVerifyRows(Fsm& fsm, std::span<const int32_t> draft, int n_rows)
        : fsm_(fsm), snap_(fsm.snapshot()), draft_(draft), n_rows_(n_rows) {}
    ~MaskedVerifyRows() { finish(); }
    MaskedVerifyRows(const MaskedVerifyRows&) = delete;
    MaskedVerifyRows& operator=(const MaskedVerifyRows&) = delete;

    // Row j, called in row order 0, 1, ...: masked when reachable, else left as is.
    template <class Row>
    void mask(Row&& row, int j) {
        if (done_ || j != masked_ || j >= n_rows_) {
            done_ = true;  // out of order or past the chunk: nothing after it is masked
            return;
        }
        fsm_.mask(std::forward<Row>(row), j);
        ++masked_;
        if (j >= static_cast<int>(draft_.size()) || !fsm_.last_mask_allows(draft_[j])) {
            done_ = true;  // bonus row, or row j never draws draft[j]: later rows unreachable
            return;
        }
        fsm_.update(draft_[j]);
    }
    // Rows [0, masked()) were masked in their own state.
    [[nodiscard]] int masked() const { return masked_; }
    // spec_accept_rows' extends(j): row j + 1 holds a draw from its masked distribution.
    [[nodiscard]] bool extends(int j) const { return j + 1 < masked_; }
    // Back to the state before row 0; the emit loop then advances it with the accepted tokens.
    void finish() {
        if (!restored_)
            fsm_.restore(snap_);
        restored_ = true;
    }

private:
    Fsm& fsm_;
    decltype(std::declval<const Fsm&>().snapshot()) snap_;
    std::span<const int32_t> draft_;
    int n_rows_ = 0;
    int masked_ = 0;
    bool done_ = false;
    bool restored_ = false;
};

}  // namespace imp
