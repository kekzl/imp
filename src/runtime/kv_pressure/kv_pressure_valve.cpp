// The >90 % KV valve (arm StreamingLLM, or lift it) and the StreamingLLM middle-block eviction.

#include "runtime/kv_pressure/kv_pressure.h"
#include "runtime/graph_eligibility.h"
#include "runtime/request.h"
#include "runtime/scheduler.h"
#include "exec/executor.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "model/model.h"
#include "core/logging.h"
#include "core/qtype.h"

#include <algorithm>

namespace imp {

KvPressure::ValveAction KvPressure::valve_check(Scheduler& sched, bool auto_demoted) {
    KVCacheManager* const kv_manager = svc_.kv_manager.get();
    KVCache* const kv_cache = svc_.kv_cache;
    // Auto-activate StreamingLLM when KV cache is nearly exhausted.
    // Only fires once (guards on !streaming_kv_enabled). Every KV dtype's
    // decode kernels skip the -1 sentinels (#1704), so every pool has the valve.
    // Never under SWA sizing (streaming_kv_auto is cleared at init there).
    if (!rt_.streaming_kv && rt_.streaming_kv_auto) {
        // Reclaimable prefix-cache blocks are free for this purpose: the
        // allocator takes them before it fails. Counting only the free list
        // against blocks LIVE sequences hold fires falsely on a pool that is
        // mostly cached-but-reclaimable, and the one-way graph demotion below
        // then costs real decode throughput for the rest of the process.
        auto st = kv_manager->stats();
        int reclaimable = kv_manager->num_reclaimable_cached_blocks();
        int pool_total = kv_cache ? kv_cache->total_blocks()
                                  : st.total_blocks + st.free_blocks + st.cached_blocks;
        // O(live sequences), so only read once the 10 % line is crossed.
        const int unmet = st.free_blocks + reclaimable < pool_total / 10 ? sched.active_unmet_kv_blocks() : 0;
        // A pool below its ceiling is not under pressure, it is under-committed:
        // pressure on the committed part is the growth trigger, and the valve
        // reads the pool after the growth. Without this a pool starting at 25 %
        // (kv_cache.growable_initial_pct) armed StreamingLLM and demoted graphs
        // once while filling and once more near its real end.
        if (kv_cache && kv_cache->ceiling_blocks() > pool_total &&
            kv_pressure_demotes_graphs(st.free_blocks, reclaimable, pool_total, unmet)) {
            kv_cache->growth().try_grow_to(pool_total + std::max(64, pool_total / 4));
            st = kv_manager->stats();
            reclaimable = kv_manager->num_reclaimable_cached_blocks();
            pool_total = kv_cache->total_blocks();
        }
        if (valve_armed(st.free_blocks, reclaimable, pool_total, unmet, st.active_sequences) &&
            kv_manager->release_idle_pins() > 0) {
            st = kv_manager->stats();
            reclaimable = kv_manager->num_reclaimable_cached_blocks();
        }
        if (valve_armed(st.free_blocks, reclaimable, pool_total, unmet, st.active_sequences)) {
            rt_.streaming_kv = true;
            counters_.auto_enables.fetch_add(1, std::memory_order_relaxed);
            int n_sinks = (config_.streaming_kv_n_sinks > 0) ? config_.streaming_kv_n_sinks : 4;
            int win = (rt_.streaming_kv_window > 0) ? rt_.streaming_kv_window
                                                    : svc_.model->config().sliding_window;
            if (win <= 0)
                win = 4096;
            rt_.streaming_kv_window = win;
            svc_.executor->attention().set_streaming_kv(n_sinks, win);
            IMP_LOG_WARN(
                "KV cache >90%% full (%d free + %d reclaimable of %d blocks, live sequences need "
                "%d more) - auto-enabling StreamingLLM (sinks=%d, window=%d, kv_cache.dtype=%s)",
                st.free_blocks, reclaimable, pool_total, unmet, n_sinks, win,
                kv_cache ? qtype_name(kv_cache->qtype()) : "unknown");
            return ValveAction::Armed;
        }
    } else if (rt_.streaming_kv && auto_demoted) {
        // The way back (AUDIT_ARCH_2026 C-3): the valve above armed
        // StreamingLLM and dropped graphs on a pool that was momentarily
        // full. Once a fifth of it is free again and no live sequence
        // carries an evicted window (a sentinel in a block table would be
        // read by a replayed graph), both are undone. Runs only while the
        // auto-arm is the demotion reason, so a configured StreamingLLM stays.
        auto st = kv_manager->stats();
        const int reclaimable = kv_manager->num_reclaimable_cached_blocks();
        const int pool_total = kv_cache ? kv_cache->total_blocks()
                                        : st.total_blocks + st.free_blocks + st.cached_blocks;
        if (kv_pressure_repromotes_graphs(st.free_blocks, reclaimable, pool_total,
                                          sched.active_evicted_count())) {
            rt_.streaming_kv = false;
            svc_.executor->attention().set_streaming_kv(0, 0);
            IMP_LOG_INFO(
                "KV cache pressure cleared (%d free + %d reclaimable of %d blocks, no live "
                "sequence evicted) - StreamingLLM auto-enable lifted",
                st.free_blocks, reclaimable, pool_total);
            return ValveAction::Lifted;
        }
    }
    return ValveAction::None;
}

int KvPressure::streaming_evict(Request& req, int kv_bs) {
    // StreamingLLM smart KV cache: once context exceeds the threshold,
    // free middle blocks while keeping sinks + window. The decode kernel
    // skips the freed (-1 sentinel) slots via its own n_sinks logic.
    if (!rt_.streaming_kv)
        return 0;
    int n_sinks = (config_.streaming_kv_n_sinks > 0) ? config_.streaming_kv_n_sinks : 4;
    int win = (rt_.streaming_kv_window > 0) ? rt_.streaming_kv_window : svc_.model->config().sliding_window;
    if (n_sinks <= 0 || win <= 0)
        return 0;
    int threshold = (config_.streaming_kv_threshold > 0) ? config_.streaming_kv_threshold
                                                         : (n_sinks + win + (2 * kv_bs));
    if (req.context_len() <= threshold)
        return 0;
    // Idempotent: returns 0 once this sequence is fully
    // streamed, so accumulating gives the total context this
    // request lost, which is what the caller is told.
    const int freed = svc_.kv_manager->evict_middle_blocks(req.id, n_sinks, win);
    if (freed > 0) {
        req.evicted_kv_tokens += freed * kv_bs;
        // Pins the graph demotion while this sequence lives: a
        // sentinel now sits in its block table (graph_eligibility.h).
        counters_.evicted_blocks.fetch_add(static_cast<uint64_t>(freed), std::memory_order_relaxed);
    }
    return freed;
}

}  // namespace imp
