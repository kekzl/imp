#pragma once

#include <cuda_runtime.h>

namespace imp {

class KVCache;

inline constexpr int kKvMoveMaxRows = 31;

// Moves n token rows (block * block_size + slot) of every layer, all read before any is written: the accepted
// path of a draft tree goes to consecutive rows. FP16 cache with one K/V geometry only, false = refused.
[[nodiscard]] bool kv_move_rows(KVCache& kv, const int* srcs, const int* dsts, int n, cudaStream_t stream);

}  // namespace imp
