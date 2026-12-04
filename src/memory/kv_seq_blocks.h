#pragma once

#include "memory/block_pool.h"
#include <cstddef>
#include <utility>
#include <vector>

namespace imp {

// A sequence's positional block table. refs_[i] is the OWNING reference; an empty ref is
// a hole, which StreamingLLM's evict_middle_blocks() creates deliberately (the table
// LENGTH must not change, since attention kernels derive positional alignment from it).
// ids() still returns a plain vector<int> so the ~10 runtime/ consumers are
// untouched; it's derived from refs_ and rebuilt lazily, so the two cannot drift.
class KvSeqBlocks {
public:
    size_t size() const { return refs_.size(); }
    bool empty() const { return refs_.empty(); }
    int id_at(size_t i) const { return i < refs_.size() && refs_[i] ? refs_[i].id() : -1; }
    int back_id() const { return refs_.empty() ? -1 : id_at(refs_.size() - 1); }

    void push(BlockRef r) {
        refs_.push_back(std::move(r));
        dirty_ = true;
    }
    void pop_back() {
        refs_.pop_back();
        dirty_ = true;
    }
    // Shrinking drops the references, which is what frees the blocks.
    void resize(size_t n) {
        refs_.resize(n);
        dirty_ = true;
    }
    // Move the reference out, leaving a hole. Used when ownership passes
    // to the prefix cache.
    BlockRef take(size_t i) {
        dirty_ = true;
        return i < refs_.size() ? std::move(refs_[i]) : BlockRef();
    }
    // Drop the reference, leaving a hole (StreamingLLM eviction).
    void make_hole(size_t i) {
        if (i < refs_.size())
            refs_[i].reset();
        dirty_ = true;
    }

    const std::vector<int>& ids() const {
        if (dirty_) {
            ids_.resize(refs_.size());
            for (size_t i = 0; i < refs_.size(); ++i)
                ids_[i] = refs_[i] ? refs_[i].id() : -1;
            dirty_ = false;
        }
        return ids_;
    }

private:
    std::vector<BlockRef> refs_;
    mutable std::vector<int> ids_;
    mutable bool dirty_ = true;
};

}  // namespace imp
