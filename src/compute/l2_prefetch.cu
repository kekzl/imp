// Paced L2 prefetch of an immutable weight range (see l2_prefetch.h).

#include "compute/l2_prefetch.h"

#include <cstdint>

#include "core/logging.h"

namespace imp {

namespace {

// Warp w owns lines [w * per, (w + 1) * per): one 128-byte line per lane per round, then sleep_ns.
__global__ void l2_prefetch_kernel(const char* __restrict__ p, size_t lines, unsigned sleep_ns) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const size_t warps = (static_cast<size_t>(gridDim.x) * blockDim.x) / 32;
    const size_t w = ((static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x) / 32;
    const size_t per = (lines + warps - 1) / warps;
    const size_t lo = w * per;
    const size_t hi = lo + per < lines ? lo + per : lines;
    for (size_t i = lo + lane; i < hi; i += 32) {
        asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(p + (i * 128)));
        if (sleep_ns)
            __nanosleep(sleep_ns);
    }
}

// Lane t of the grid takes every (grid threads)-th line of the concatenated ranges.
__global__ void l2_prefetch_ranges_kernel(L2PrefetchRanges r, unsigned sleep_ns) {
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t i = (static_cast<size_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
#pragma unroll  // compile-time k: a runtime index copies the list to the stack (104 B)
    for (int k = 0; k < L2PrefetchRanges::kMax; k++) {
        if (k >= r.n)
            return;
        const char* p = r.p[k];
        const size_t lines = r.lines[k];
        for (; i < lines; i += stride) {
            asm volatile("prefetch.global.L2::evict_last [%0];" ::"l"(p + (i * 128)));
            if (sleep_ns)
                __nanosleep(sleep_ns);
        }
        i -= lines;
    }
}

}  // namespace

void l2_prefetch_ranges(const L2PrefetchRanges& r, int blocks, cudaStream_t stream, unsigned sleep_ns) {
    if (r.n == 0 || blocks <= 0)
        return;
    l2_prefetch_ranges_kernel<<<blocks, 256, 0, stream>>>(r, sleep_ns);
    IMP_CUDA_CHECK_LAUNCH();
}

void l2_prefetch(const void* p, size_t bytes, int blocks, cudaStream_t stream, unsigned sleep_ns) {
    if (p == nullptr || bytes == 0 || blocks <= 0)
        return;
    l2_prefetch_kernel<<<blocks, 256, 0, stream>>>(static_cast<const char*>(p), bytes / 128, sleep_ns);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp
