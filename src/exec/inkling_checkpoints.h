#pragma once
// Conv-state checkpoints of one Inkling slot's sequence (prefix reuse, B-111 S4): the state at every
// kGrid-th position in a pinned host ring planned at init (I2, I5), which of them still belong to the
// sequence, its token history and the highest position written since its start.

#include "exec/inkling_slab_layout.h"
#include "memory/host_pinned.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace imp {

class InklingCheckpoints {
public:
    static constexpr int kGrid = 256;  // checkpoint distance

    // inkling_checkpoint_slots of sl's conv state (n_apps applications) in one pinned ring; the sliding
    // rings keep sl.ring positions, window of them read behind a position, seg rows per segment.
    void plan(const InklingSlabLayout& sl, int window, int seg, int n_apps);
    // Pinned host bytes planned at init, and the checkpoints a rewind can still reach.
    [[nodiscard]] size_t bytes() const { return host_.bytes(); }
    [[nodiscard]] int held() const;
    // True when a checkpoint exists: recycling the slot would lose a prefix another prompt could reuse.
    [[nodiscard]] bool reusable() const { return valid_ > 0; }
    // The own checkpoint at pos (on the grid, still held), pinned host; null = none.
    [[nodiscard]] const float* state(int pos) const;

    // Ring slots planned; checkpoint g's state in the ring; holds: g is this sequence's and its window of
    // the sliding rings not overwritten.
    [[nodiscard]] int slots() const { return n_; }
    [[nodiscard]] float* at(int g) const;
    [[nodiscard]] bool holds(int g) const;
    // The last checkpoint the sequence can resume from.
    [[nodiscard]] int last() const { return valid_; }
    // Host copy of state (device) as checkpoint g, synchronizing s; marks the ones it outlived dead.
    void store(int g, cudaStream_t s, const float* state);
    // The highest checkpoint position, at most the first lim tokens of tokens that agree with the history
    // computed up to pos; 0 = none.
    [[nodiscard]] int find(std::span<const int32_t> tokens, size_t lim, int pos) const;
    // Ring rows of [p - window, p) intact and the sequence's own, p <= pos.
    [[nodiscard]] bool reaches(int p, int pos) const;

    // A start at position 0: every checkpoint void; the history survives a rewind() that armed it.
    void clear();
    // rewind(): tokens become the history of the run that follows (armed); resume: it goes on at
    // checkpoint g, not from scratch.
    void arm(std::span<const int32_t> tokens);
    void resume(int g);
    void disarm() { armed_ = false; }
    // restore(): tokens go on at checkpoint g of another slot's sequence; every earlier one is not this
    // one's.
    void adopt(std::span<const int32_t> tokens, int g);
    // seek(): rows from pos on are void.
    void cut(int pos);
    // run(): T rows from pos0 with tokens ids (null = unknown) join the history past its end.
    void record(int pos0, const int32_t* ids, int T);
    void wrote(int pos) { hw_ = std::max(hw_, pos); }

private:
    [[nodiscard]] int agree(std::span<const int32_t> tokens, size_t lim, int pos) const;

    PinnedBuffer host_;
    size_t floats_ = 0;  // one checkpoint
    int n_ = 0, ring_ = 0, window_ = 0, seg_ = 0;
    int valid_ = 0;              // checkpoints lo_..valid_ belong to this sequence
    int free_ = 0;               // checkpoints 1..free_ are dead: too far back to resume, or overwritten
    int lo_ = 1;                 // a restore at checkpoint g: the ones before it are another sequence's
    int hw_ = 0;                 // highest position written since the last start at 0
    std::vector<int32_t> hist_;  // tokens of the sequence; rows [0, pos) are computed
    bool armed_ = false;         // rewind() set hist_ for the run that follows
};

}  // namespace imp
