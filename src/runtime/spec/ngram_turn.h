#pragma once

// N-gram drafts beside a block drafter (speculative.dspark_model): which of the two fills the next verify.
// Host only (tests/test_spec_gates.cpp).

#include <algorithm>

namespace imp {

// A copied stretch fills up to 31 drafts at no cost; the DFlash2 tree of Muse-Glimmer-1.5-30B matches 4 per
// verify in prose and 15 (its whole block) in a table. A copy that matched fewer than the block drafter did
// lately hands the next 1, 2, 4 .. 32 verifies over.
struct NgramTurn {
    static constexpr int kMinDraft = 16;  // a shorter draft ends at a source end or has weak evidence
    float block = 15.0f;  // matched drafts per block-drafter verify, halving mean; starts at a full block
    int hold = 0;         // block-drafter verifies left before the next copy
    int poor = 0;         // copies in a row that did not pay

    // One verify is due and the matcher has draft_len tokens: true = verify them.
    constexpr bool serves(int draft_len) {
        if (draft_len < kMinDraft)
            return false;
        if (hold > 0) {
            --hold;
            return false;
        }
        return true;
    }
    constexpr void judge_copy(int matched) {
        if (static_cast<float>(matched) >= block) {
            hold = poor = 0;
            return;
        }
        hold = 1 << std::min(poor, 5);
        ++poor;
    }
    // The block is accepted whole: a 16-row chain buys the same tokens as the 32-row tree, 17 instead of 20
    // ms.
    [[nodiscard]] constexpr bool chain_enough() const { return block >= 14.0f; }
    constexpr void judge_block(int matched) { block = (block + static_cast<float>(matched)) / 2.0f; }
};

}  // namespace imp
