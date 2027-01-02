#pragma once

#include <cuda_runtime.h>

namespace imp {

class KVCache;

inline constexpr int kKvMoveMaxRows = 31;

// Rows as block * block_size + slot, src[i] goes to dst[i].
struct KvRowMoves {
    int src[kKvMoveMaxRows] = {};
    int dst[kKvMoveMaxRows] = {};
    int n = 0;
};

// Moves token rows of every layer, all read before any is written: the accepted path of a draft tree goes to
// consecutive rows. swa: the same moves in the window layers' block ids (kv_cache.swa_sizing), as many as in
// `rows`. FP16 or NVFP4 cache with one K/V geometry only, false = refused, nothing moved.
[[nodiscard]] bool kv_move_rows(KVCache& kv, const KvRowMoves& rows, const KvRowMoves* swa,
                                cudaStream_t stream);

}  // namespace imp
