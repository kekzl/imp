#pragma once

// Per-request device-resident penalty histories for the n>1 decode loop (#1755) and the batched verify. A
// slot holds the history on device; one kernel appends each step's sampled tokens from the sample slots.
// req_id-keyed with lazy evict; a synced-length guard resyncs divergence (host output_tokens is the truth).

#include "memory/vram_owned.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace imp {

struct Request;

struct PenaltyHistory {
    struct Slot {
        int req_id = -1;
        int synced = -1;  // tokens of req->output_tokens present on device
    };
    VramOwned<int32_t> d;
    int cap = 0;    // tokens per slot (= max_seq_len)
    int slots = 0;  // = max_batch_size, <= PenaltyAppendArgs::kMaxRows
    std::vector<Slot> state;
    // Find/assign the slot for req_id (decode_step/decode_step_sample.cpp); evicts a slot whose owner
    // is not in the current batch when full. Returns -1 only if the pool is absent.
    int slot(int req_id, const std::vector<std::shared_ptr<Request>>& batch);
};

}  // namespace imp
