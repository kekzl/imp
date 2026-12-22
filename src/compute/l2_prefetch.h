#pragma once

// Paced L2 prefetch of an immutable range (gdn.l2_prefetch): `blocks` x 256 threads, each lane issues one
// prefetch.global.L2::evict_last per 128-byte line, then sleeps sleep_ns. Run on a side stream.

#include <cuda_runtime.h>

#include <cstddef>

namespace imp {

void l2_prefetch(const void* p, size_t bytes, int blocks, cudaStream_t stream, unsigned sleep_ns = 0);

// Up to kMax ranges read as one line sequence, first range first (interleaved over all lanes).
struct L2PrefetchRanges {
    static constexpr int kMax = 6;
    const char* p[kMax] = {};
    size_t lines[kMax] = {};
    int n = 0;
    void add(const void* ptr, size_t bytes) {
        if (ptr == nullptr || bytes < 128 || n == kMax)
            return;
        p[n] = static_cast<const char*>(ptr);
        lines[n++] = bytes / 128;
    }
};
void l2_prefetch_ranges(const L2PrefetchRanges& r, int blocks, cudaStream_t stream, unsigned sleep_ns = 0);

}  // namespace imp
