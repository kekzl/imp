#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <list>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace imp {

// Prefix block pinning (MEMORY.md A5.1): an eviction-policy overlay, not a holder. Pin owners name
// the blocks no reclaim may take, under a cap on unique pinned blocks (FIFO by owner). Sessions
// (#2407) are named owners with negative ids. KVCacheManager supplies the block tables.
class KvPinSet {
public:
    // A block entering (true) or leaving (false) the pinned set; the manager's reclaimable count follows.
    using OnChange = std::function<void(int block_id, bool pinned)>;
    explicit KvPinSet(OnChange on_change) : on_change_(std::move(on_change)) {}

    // Pin table[0, num_blocks) as owner (holes skipped): never freed by evict_lru(),
    // reclaim_cached_block(), or free_sequence(). After free_sequence(), pinned blocks stay
    // in the cache pool with ref_count=1 for reuse. Re-pinning the same owner replaces its
    // previous pin set; when a pin budget is set, the oldest pin owners are unpinned (FIFO)
    // until the new pin fits, degrading their blocks to normal cached blocks.
    // sink = StreamingLLM sink pin: still pins at budget 0.
    void pin(int owner, std::span<const int> table, int num_blocks, bool sink = false);

    // Remove pinning for all blocks pinned by owner. Does NOT free the blocks; they remain
    // allocated as normal (or cached if the sequence was already freed). Blocks shared with
    // other pin owners stay pinned.
    void unpin_prefix(int owner);
    // unpin_prefix, then drop the session bookkeeping of a session owner.
    void release_owner(int owner);

    [[nodiscard]] bool contains(int block_id) const { return pinned_blocks_.contains(block_id); }
    [[nodiscard]] bool has_owner(int owner) const { return owner_blocks_.contains(owner); }
    [[nodiscard]] int owned_blocks(int owner) const {
        auto it = owner_blocks_.find(owner);
        return it == owner_blocks_.end() ? 0 : static_cast<int>(it->second.size());
    }
    // Pin owners in pin order.
    const std::list<int>& owners() const { return pin_fifo_; }
    // Number of blocks currently pinned across all owners.
    int num_pinned_blocks() const { return static_cast<int>(pinned_blocks_.size()); }

    // Cap on unique pinned blocks (cache_control + session pins). 0 = no pins (#2503);
    // kPinBudgetUnlimited (default, no engine config) = no cap. StreamingLLM sink pins ignore 0.
    static constexpr int kPinBudgetUnlimited = -1;
    void set_pin_budget_blocks(int blocks) { pin_budget_blocks_ = blocks; }

    // One pin owner per session_id, same budget + FIFO as pin(); each turn replaces the pin
    // and moves the session to the FIFO back. Released by close_session, expire_sessions or budget.
    void pin_session(const std::string& session_id, std::span<const int> table, int num_blocks,
                     int64_t now_ms);
    // Returns blocks released; 0 for an unknown id.
    int close_session(const std::string& session_id);
    // Closes every session idle (no pin) for more than ttl_ms. ttl_ms <= 0: no-op. Returns count.
    int expire_sessions(int64_t now_ms, int64_t ttl_ms);
    // Sessions holding a pin, and the per-session sum of their pinned blocks. Safe from any thread.
    int num_sessions() const { return num_sessions_.load(std::memory_order_relaxed); }
    int num_session_pinned_blocks() const { return session_pinned_blocks_.load(std::memory_order_relaxed); }

private:
    // Drops session bookkeeping for owner (after its pins are gone).
    void forget_session_owner_(int owner);

    OnChange on_change_;
    // Block IDs that are pinned and must never be evicted or freed.
    std::unordered_set<int> pinned_blocks_;
    // Pin owner -> exact block IDs it pinned. Survives free_sequence()
    // (pins usually belong to finished seqs).
    std::unordered_map<int, std::vector<int>> owner_blocks_;
    // block_id -> number of pin owners. A block leaves pinned_blocks_
    // only when its last owner unpins.
    std::unordered_map<int, int> pin_refcount_;
    // Pin owners in pin order; budget eviction unpins from the front.
    std::list<int> pin_fifo_;
    // Cap on unique pinned blocks: 0 = no pins, kPinBudgetUnlimited = no cap.
    int pin_budget_blocks_ = kPinBudgetUnlimited;
    // Session pins: owner ids are negative (request ids are >= 0), one per session_id.
    struct SessionPin {
        int owner;
        int64_t last_pin_ms;
    };
    std::unordered_map<std::string, SessionPin> sessions_;
    std::unordered_map<int, std::string> session_of_owner_;
    int next_session_owner_ = -1;
    std::atomic<int> num_sessions_{0};
    std::atomic<int> session_pinned_blocks_{0};
};

}  // namespace imp
