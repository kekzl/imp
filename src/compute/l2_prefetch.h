#pragma once

// Paced L2 prefetch of an immutable range (gdn.l2_prefetch): `blocks` x 256 threads, each lane issues one
// prefetch.global.L2::evict_last per 128-byte line, then sleeps sleep_ns. Run on a side stream.

#include <cuda_runtime.h>

#include <cstddef>

namespace imp {

void l2_prefetch(const void* p, size_t bytes, int blocks, cudaStream_t stream, unsigned sleep_ns = 0);

}  // namespace imp
