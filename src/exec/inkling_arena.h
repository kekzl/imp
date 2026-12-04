#pragma once
// Device buffers of one InklingForward under the tag inkling_state. While open, the per-call buffers are
// recorded in allocation order; an arena opened over another one hands that one's buffers out again (the
// slots of a runtime run one after the other on one stream).

#include "memory/vram_owned.h"

#include <cuda_fp16.h>

#include <cstddef>
#include <vector>

namespace imp {

class InklingArena {
public:
    // va: what owned buffers come from; share: an arena of the same sizes whose recorded buffers this one
    // hands out while open (null = allocate); ok: the owner's health flag, cleared by a failed buffer.
    void open(VRAMAllocator& va, const InklingArena* share, bool* ok);
    // The per-call buffers end: later buffers are owned and never shared.
    void close() { open_ = false; }
    // bytes of device memory; null (and *ok = false) when the allocation or the shared list runs out.
    [[nodiscard]] void* alloc(size_t bytes);
    [[nodiscard]] float* f32(size_t n) { return static_cast<float*>(alloc(n * sizeof(float))); }
    [[nodiscard]] half* f16(size_t n) { return static_cast<half*>(alloc(n * sizeof(half))); }
    [[nodiscard]] bool ok() const { return *ok_; }
    // I5: the owner frees its buffers before its graphs go.
    void release() { owned_.clear(); }

private:
    VRAMAllocator* va_ = nullptr;
    bool* ok_ = nullptr;
    std::vector<VramOwned<std::byte>> owned_;
    std::vector<void*> recorded_;  // per-call buffers in allocation order
    const InklingArena* share_ = nullptr;
    size_t next_ = 0;
    bool open_ = false;
};

}  // namespace imp
