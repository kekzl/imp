// Prefix block pins and session pins (#2407), moved out of KVCacheManager (class-size gate).

#include "memory/kv_pin_set.h"

#include "core/logging.h"

#include <algorithm>
#include <string>
#include <vector>

namespace imp {

void KvPinSet::pin(int owner, std::span<const int> table, int num_blocks, bool sink) {
    if (pin_budget_blocks_ == 0 && !sink)
        return;  // server.prefix_pin_budget_pct = 0: no cache_control or session pins (#2503)

    int to_pin = std::min(num_blocks, static_cast<int>(table.size()));
    if (to_pin <= 0)
        return;

    // Re-pinning replaces the owner's previous pin set.
    if (owner_blocks_.contains(owner))
        unpin_prefix(owner);

    // Budget: cap the request to the budget, then unpin the oldest owners
    // (FIFO) until the new pin fits. Evicted pins degrade to normal cached
    // blocks — still reusable, just no longer eviction-protected.
    if (pin_budget_blocks_ > 0) {
        to_pin = std::min(to_pin, pin_budget_blocks_);
        while (static_cast<int>(pin_refcount_.size()) + to_pin > pin_budget_blocks_ && !pin_fifo_.empty())
            release_owner(pin_fifo_.front());
    }

    std::vector<int> owned;
    owned.reserve(to_pin);
    for (int i = 0; i < to_pin; ++i) {
        int bid = table[static_cast<size_t>(i)];
        if (bid < 0)
            continue;  // StreamingLLM sentinel — physical block already freed
        bool already_pinned = pinned_blocks_.contains(bid);
        if (++pin_refcount_[bid] == 1 && !already_pinned) {
            pinned_blocks_.insert(bid);
            // Pinned blocks stay in the cached LRU (if there) so reuse and
            // reporting keep working, but they are excluded from the
            // reclaimable count; reclaim_cached_block() rotates past them.
            on_change_(bid, true);
        }
        owned.push_back(bid);
    }
    if (owned.empty())
        return;

    int n_owned = static_cast<int>(owned.size());
    owner_blocks_[owner] = std::move(owned);
    pin_fifo_.push_back(owner);
    if (owner < 0)
        session_pinned_blocks_.fetch_add(n_owned, std::memory_order_relaxed);

    IMP_LOG_DEBUG("PinPrefix: owner %d pinned %d blocks (%zu unique pinned total)", owner, n_owned,
                  pin_refcount_.size());
}

void KvPinSet::unpin_prefix(int seq_id) {
    auto it = owner_blocks_.find(seq_id);
    if (it == owner_blocks_.end())
        return;

    for (int bid : it->second) {
        auto rc = pin_refcount_.find(bid);
        if (rc == pin_refcount_.end())
            continue;
        if (--rc->second > 0)
            continue;  // still pinned by another owner
        pin_refcount_.erase(rc);
        pinned_blocks_.erase(bid);
        // While pinned the block was excluded from the reclaimable count; if it sits in the
        // cached LRU it is reclaimable again now. Blocks currently referenced by an active seq
        // are not in the LRU; their free_sequence() takes the normal hashed-block path later.
        on_change_(bid, false);
    }

    if (seq_id < 0)
        session_pinned_blocks_.fetch_sub(static_cast<int>(it->second.size()), std::memory_order_relaxed);
    owner_blocks_.erase(it);
    pin_fifo_.remove(seq_id);
    IMP_LOG_DEBUG("UnpinPrefix: seq %d unpinned (%zu unique pinned remain)", seq_id, pin_refcount_.size());
}

void KvPinSet::release_owner(int owner) {
    unpin_prefix(owner);
    if (owner < 0)
        forget_session_owner_(owner);
}

// ─── Session pins (#2407) ────────────────────────────────────────────

void KvPinSet::pin_session(const std::string& session_id, std::span<const int> table, int num_blocks,
                           int64_t now_ms) {
    if (session_id.empty() || num_blocks <= 0)
        return;
    auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        const int owner = next_session_owner_;
        next_session_owner_ = owner == -0x7fffffff ? -1 : owner - 1;
        it = sessions_.emplace(session_id, SessionPin{owner, now_ms}).first;
        session_of_owner_[owner] = session_id;
        num_sessions_.store(static_cast<int>(sessions_.size()), std::memory_order_relaxed);
    }
    const int owner = it->second.owner;
    it->second.last_pin_ms = now_ms;
    pin(owner, table, num_blocks);  // may unpin + forget other sessions (budget FIFO)
    if (!owner_blocks_.contains(owner))
        forget_session_owner_(owner);  // nothing pinnable (seq gone or no full block)
}

int KvPinSet::close_session(const std::string& session_id) {
    auto it = sessions_.find(session_id);
    if (it == sessions_.end())
        return 0;
    const int owner = it->second.owner;
    const int released = owned_blocks(owner);
    release_owner(owner);  // session owners are negative
    IMP_LOG_DEBUG("Session '%s' closed: %d pinned blocks released", session_id.c_str(), released);
    return released;
}

int KvPinSet::expire_sessions(int64_t now_ms, int64_t ttl_ms) {
    if (ttl_ms <= 0 || sessions_.empty())
        return 0;
    std::vector<std::string> idle;
    for (const auto& [id, s] : sessions_)
        if (now_ms - s.last_pin_ms > ttl_ms)
            idle.push_back(id);
    for (const auto& id : idle)
        (void)close_session(id);
    if (!idle.empty())
        IMP_LOG_DEBUG("Session TTL: %zu idle session(s) released", idle.size());
    return static_cast<int>(idle.size());
}

void KvPinSet::forget_session_owner_(int owner) {
    auto it = session_of_owner_.find(owner);
    if (it == session_of_owner_.end())
        return;
    sessions_.erase(it->second);
    session_of_owner_.erase(it);
    num_sessions_.store(static_cast<int>(sessions_.size()), std::memory_order_relaxed);
}

}  // namespace imp
