// InklingForward's device buffers (inkling_arena.h).

#include "exec/inkling_arena.h"

#include "core/logging.h"

#include <utility>

namespace imp {

void InklingArena::open(VRAMAllocator& va, const InklingArena* share, bool* ok) {
    va_ = &va;
    share_ = share;
    ok_ = ok;
    open_ = true;
}

void* InklingArena::alloc(size_t bytes) {
    if (open_ && share_) {
        if (next_ < share_->recorded_.size())
            return share_->recorded_[next_++];
        *ok_ = false;
        return nullptr;
    }
    VramOwned<std::byte> buf(*va_, bytes, "inkling_state");
    void* p = buf.get();
    if (!p) {
        IMP_LOG_ERROR("inkling: workspace allocation of %.1f MiB failed", bytes / 1048576.0);
        *ok_ = false;
        return nullptr;
    }
    owned_.push_back(std::move(buf));
    if (open_)
        recorded_.push_back(p);
    return p;
}

}  // namespace imp
