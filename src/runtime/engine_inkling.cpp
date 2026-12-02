// Inkling2-Loop in the engine: what the first serving path of the arch runs without.

#include "memory/buffer.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "exec/inkling_kv_layout.h"
#include "exec/inkling_slab_layout.h"
#include "memory/kv_cache_manager.h"
#include "memory/recurrent_snapshot_store.h"
#include "model/image_placeholders.h"
#include "runtime/config.h"
#include "core/config/kv_cache.h"
#include "core/config/speculative.h"
#include "runtime/engine.h"
#include "runtime/prompt_tail.h"
#include "runtime/request.h"
#include "vision/image_decode.h"
#include "vision/image_processor.h"
#include "vision/vision_family.h"

#include <climits>
#include <cmath>
#include <stdexcept>

#include <algorithm>
#include <vector>

namespace imp {

// A snapshot entry without the draft's rows (saved by a slot that runs no draft beside slots that do) is
// filed under its key ^ this: a slot with a draft never finds it.
constexpr size_t kInklingNoDraftKey = 0x9e3779b97f4a7c15ull;

// Pictures reach the forward's history as image-pad ids, the cache keys as content: no cross-slot snapshot.
static bool inkling_has_images(const Request& req) {
    return req.n_vision_tokens > 0 || !req.images.empty() || !req.qwen_patches.empty() || req.vision_emb;
}

void Engine::inkling_unbind_stale_() {
    InklingSlotTable* t = executor_ ? executor_->inkling_slots() : nullptr;
    for (size_t i = 0; t && i < t->size(); ++i)
        if (const int id = t->req_of(i); id >= 0 && !held_request_(id)) {
            IMP_LOG_ERROR("inkling2_loop: slot %zu still bound to ended request %d, unbound", i, id);
            t->release(id);
        }
}

// The slot's ring and conv state resume only its own sequence (InklingForward::match), the pool holds the
// full-attention K/V of the cached blocks: reuse the shorter, on the checkpoint grid. Binds the slot now so
// the first prefill chunk rewinds the same one (inkling_resume_).
int Engine::inkling_prefix_reuse_limit_(Request& req) {
    InklingRuntime* rt = executor_ ? executor_->inkling_runtime() : nullptr;
    req.recurrent_restore.reset();
    if (req.bypass_prefix_cache || output_.perplexity_active() || !rt || !kv_manager_)
        return 0;
    const std::span<const int32_t> key = req.key_tokens();
    int match = rt->bind_match(req.id, key);
    if (match < 0) {
        inkling_unbind_stale_();
        match = rt->bind_match(req.id, key);
    }
    if (match < 0)
        return 0;
    const int bs = kv_cache_raw_ ? kv_cache_raw_->block_size() : kKVBlockSize;
    std::vector<size_t> hashes;
    const int cached = kv_manager_->longest_cached_prefix_blocks(key, hashes, req.prefix_salt);
    const int cap = prompt_reuse_cap_blocks(static_cast<int>(req.input_tokens.size()), bs);
    const int own = inkling_prefix_cap_blocks(match, cached, cap, bs, InklingForward::kGrid);
    // Any slot's state from the store, on the checkpoint grid past what this slot resumes, paired with the KV
    // blocks its forward wrote (#2174).
    const bool images = inkling_has_images(req);
    if (!recurrent_snapshots_ || !recurrent_snapshots_->enabled() || images)
        return own;
    const int step = InklingForward::kGrid / bs;
    // A slot with a draft takes only entries that hold the draft's rows; one without takes either.
    const InklingForward& f = *rt->slots[static_cast<size_t>(rt->table.find(req.id))];
    const bool either = f.snapshot_plans_draft() && !f.snapshot_has_draft();
    for (int b = inkling_prefix_cap_blocks(INT_MAX, cached, cap, bs, InklingForward::kGrid); b > own;
         b -= step) {
        const size_t h = hashes[static_cast<size_t>(b) - 1];
        auto e = recurrent_snapshots_->find(h);
        if (!e && either)
            e = recurrent_snapshots_->find(h ^ kInklingNoDraftKey);
        if (e && e->n_tokens == b * bs && kv_manager_->chain_intact(e->kv_chain)) {
            IMP_LOG_DEBUG(
                "inkling2_loop: seq %d may restore %d tokens from a snapshot (%s), its slot reaches %d",
                req.id, b * bs, e->on_host ? "host tier" : "device", own * bs);
            req.recurrent_restore = std::move(e);
            return b;
        }
    }
    return own;
}

void Engine::inkling_init_snapshots_() {
    InklingRuntime* rt = executor_ ? executor_->inkling_runtime() : nullptr;
    const int mb = runtime_config_.server.recurrent_snapshot_mb;
    if (!rt || rt->slots.empty() || ssm_state_ || recurrent_snapshots_ || mb <= 0)
        return;
    // 179994624 B per entry (conv state, 40 x 2 x 1024 sliding rows, the draft's 2 x 2 x 1024): 256 MiB buys
    // 1 device slot. No host tier unless server.recurrent_snapshot_host_mb is set: each finish demoted the
    // last entry and the refill worker pinned 171.7 MiB beside the next decode (mix10: 236.7 -> 219.8 tok/s).
    const size_t host =
        runtime_config_.was_set("server.recurrent_snapshot_host_mb")
            ? static_cast<size_t>(std::max(runtime_config_.server.recurrent_snapshot_host_mb, 0)) << 20
            : 0;
    auto store = std::make_unique<RecurrentSnapshotStore>();
    store->init(rt->slots[0]->snapshot_bytes(), static_cast<size_t>(mb) << 20, host);
    if (!store->enabled()) {
        IMP_LOG_INFO("inkling2_loop: snapshot store off, prefix reuse stays on the slot that ran the prefix");
        return;
    }
    IMP_LOG_INFO("inkling2_loop: cross-slot prefix snapshots, %d device + up to %d host x %.1f MiB",
                 store->capacity(), store->host_capacity(), store->entry_bytes() / 1048576.0);
    recurrent_snapshots_ = std::move(store);
}

void Engine::inkling_save_snapshot_(const Request& req, std::span<const int32_t> tokens,
                                    cudaStream_t stream) {
    InklingRuntime* rt = executor_ ? executor_->inkling_runtime() : nullptr;
    const bool images = inkling_has_images(req);
    if (!rt || !recurrent_snapshots_ || !recurrent_snapshots_->enabled() || images || !kv_manager_)
        return;
    const int slot = rt->table.find(req.id);
    if (slot < 0)
        return;
    InklingForward& f = *rt->slots[static_cast<size_t>(slot)];
    const int bs = kv_cache_raw_ ? kv_cache_raw_->block_size() : kKVBlockSize;
    const int pos = f.snapshot_pos(tokens);
    size_t key = inkling_snapshot_key(tokens, pos, bs, req.prefix_salt, &KVCacheManager::compute_block_hash);
    if (key == 0 || f.snapshot_bytes() != recurrent_snapshots_->entry_bytes())
        return;
    if (f.snapshot_plans_draft() && !f.snapshot_has_draft())
        key ^= kInklingNoDraftKey;  // no draft rows: only a slot without a draft restores it
    if (auto e = recurrent_snapshots_->find(key);
        e && e->n_tokens == pos && kv_manager_->chain_intact(e->kv_chain))
        return;  // this prefix's state is stored already (e.g. restored from it)
    std::vector<SnapshotPiece> pieces;
    if (!f.snapshot_pieces(pos, pieces, stream))
        return;
    auto chain = kv_manager_->adopt_chain(req.id, tokens, pos / bs, req.prefix_salt, 0);
    if (chain.empty())
        return;
    recurrent_snapshots_->erase(key);
    if (!recurrent_snapshots_->save_gather(key, pos, pieces, stream, std::move(chain)))
        return;
    // The restore log names the saving slot; keys the store dropped go once the map outgrows it.
    if (inkling_snap_origin_.size() > 64)
        std::erase_if(inkling_snap_origin_,
                      [this](const auto& kv) { return !recurrent_snapshots_->contains(kv.first); });
    inkling_snap_origin_[key] = slot;
    // The slot is unbound right after; the next tenant's prefill writes its rings.
    IMP_CUDA_CHECK_LOG(cudaStreamSynchronize(stream));
    IMP_LOG_DEBUG("inkling2_loop: seq %d saved its state at %d of %zu tokens (%d/%d device, %d host)", req.id,
                  pos, tokens.size(), recurrent_snapshots_->size(), recurrent_snapshots_->capacity(),
                  recurrent_snapshots_->host_size());
}

int Engine::inkling_resume_(Request& req, int offset, cudaStream_t stream) {
    InklingRuntime* rt = executor_ ? executor_->inkling_runtime() : nullptr;
    if (!rt)
        return offset;
    // A slot is busy while a request is bound to it: the request_tables row "inkling_slot" unbinds it on
    // finish and cancel. An empty span makes the slot forget its sequence.
    const bool reuse = req.prefix_reuse_allowed() && !output_.perplexity_active();
    const std::span<const int32_t> key = reuse ? req.key_tokens() : std::span<const int32_t>();
    // inkling_prefix_reuse_limit_'s snapshot, saved at exactly the reused prefix.
    const RecurrentSnapshotEntry* e = req.recurrent_restore.get();
    const void* snap = reuse && e && e->n_tokens == offset && recurrent_snapshots_ && e->data &&
                               recurrent_snapshots_->entry_bytes() == rt->slots[0]->snapshot_bytes()
                           ? e->data
                           : nullptr;
    const int bs = kv_cache_raw_ ? kv_cache_raw_->block_size() : kKVBlockSize;
    const bool snap_draft = snap && e->key == inkling_snapshot_key(key, offset, bs, req.prefix_salt,
                                                                   &KVCacheManager::compute_block_hash);
    bool first = false, restored = false;
    int r = rt->resume(req.id, key, offset, stream, first, snap, snap_draft, &restored);
    if (r < 0) {
        inkling_unbind_stale_();
        r = rt->resume(req.id, key, offset, stream, first, snap, snap_draft, &restored);
    }
    if (r < 0) {
        IMP_LOG_ERROR("inkling2_loop: no free sequence slot for request %d, cancelled", req.id);
        return -1;
    }
    if (!first)
        return offset;
    const int slot = rt->table.find(req.id);
    if (restored) {
        const auto o = inkling_snap_origin_.find(e->key);
        IMP_LOG_INFO(
            "inkling2_loop: seq %d restores %d of %zu prompt tokens on slot %d from a snapshot saved on "
            "slot %d (%s tier, %s)",
            req.id, r, req.input_tokens.size(), slot, o != inkling_snap_origin_.end() ? o->second : -1,
            e->on_host ? "host" : "device", snap_draft ? "target and draft" : "target");
    } else if (r > 0) {
        IMP_LOG_INFO(
            "inkling2_loop: seq %d resumes at %d of %zu prompt tokens on slot %d, its own checkpoint", req.id,
            r, req.input_tokens.size(), slot);
    }
    req.recurrent_restore.reset();  // InklingForward::restore synchronized the stream behind its copies
    if (r < offset) {
        // The cached blocks below offset get rewritten with the same tokens' K/V (scheduler.cpp F-A10).
        IMP_LOG_WARN("inkling2_loop: seq %d slot resumes at %d, below the %d cached tokens", req.id, r,
                     offset);
        req.prefill_offset = req.cached_tokens = r;
    }
    if (!media_.inkling_encode_images(req, r, stream))
        return -1;  // the caller cancels, like Qwen-VL's failed encode (engine_prefill.cpp)
    return r;
}

void Engine::inkling_attach_pool_() {
    InklingRuntime* rt = executor_ ? executor_->inkling_runtime() : nullptr;
    if (!rt)
        return;
    if (!rt->bind_kv(*kv_cache_raw_))
        throw std::runtime_error("inkling2_loop: the KV pool does not hold the forward's layers");
    kv_cache_raw_->set_grow_step_blocks(kInklingKvGrowTokens / kv_cache_raw_->block_size());
    // A re-plan would move the pool under the slots' bound pointers.
    kv_replan_.armed = false;
    // Draft weights and contexts now, not at the first forward (B-111): Phase 4 built the FP8 LM head they
    // read, the draft's full-context layer is the pool layer bound above.
    executor_->inkling_attach_draft(stream_);
    // runtime.inkling_slot_batch=false: one forward per decode row, the A/B arm of #3389.
    rt->batch_rows = runtime_config_.runtime.inkling_slot_batch;
    if (!rt->batch_rows)
        IMP_LOG_INFO(
            "inkling2_loop: slot batching off (runtime.inkling_slot_batch), one call per decode row");
    // Reuse stops where the slot can resume, or where a snapshot of any slot's state does (B-111 S4).
    if (kv_manager_->prefix_caching_enabled()) {
        inkling_init_snapshots_();
        scheduler_->set_prefix_reuse_limit([this](Request& r) { return inkling_prefix_reuse_limit_(r); });
    }
}

}  // namespace imp
