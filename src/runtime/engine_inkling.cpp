// Inkling2-Loop in the engine: what the first serving path of the arch runs without.

#include "memory/buffer.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "exec/inkling_kv_layout.h"
#include "exec/inkling_slab_layout.h"
#include "memory/kv_cache_manager.h"
#include "memory/recurrent_snapshot_store.h"
#include "memory/vram_query.h"
#include "model/image_placeholders.h"
#include "runtime/config.h"
#include "core/config/kv_cache.h"
#include "core/config/speculative.h"
#include "runtime/engine.h"
#include "runtime/model_source_bytes.h"
#include "runtime/prompt_tail.h"
#include "runtime/request.h"
#include "vision/image_decode.h"
#include "vision/image_processor.h"
#include "vision/vision_family.h"

#include <climits>
#include <cmath>
#include <filesystem>
#include <stdexcept>

#include <algorithm>
#include <vector>

namespace imp {

// A snapshot entry without the draft's rows (saved by a slot that runs no draft beside slots that do) is
// filed under its key ^ this: a slot with a draft never finds it.
constexpr size_t kInklingNoDraftKey = 0x9e3779b97f4a7c15ull;

// Context when it is neither asked nor auto, and the floor of auto under a --max-batch count (auto alone at
// 4 slots: 12288 on the 32 GB card).
constexpr int kInklingDefaultCtx = 32768;
static int inkling_ctx_floor(const EngineConfig& c, int ctx) {
    return c.max_batch_size > 0 ? std::min(kInklingDefaultCtx, ctx) : 0;
}

// Pictures reach the forward's history as image-pad ids, the cache keys as content: no cross-slot snapshot.
static bool inkling_has_images(const Request& req) {
    return req.n_vision_tokens > 0 || !req.images.empty() || !req.qwen_patches.empty() || req.vision_emb;
}

// One kept sequence per slot (exec/inkling_forward.h): conv state and 40 sliding rings (1124 MiB) per slot
// in the engine's slab (inkling_slab_, exec/inkling_slab.h, one allocation for every slot; the first 2 slots
// also hold a 187 MiB lookahead region there: draft rings, lookahead planes),
// full-attention K/V in the paged pool at 36 KiB per position (8 x 4 KiB + the draft's), capped at slots x
// max_seq_len. Context unset: the largest multiple of 2048 every slot fills, a --max-batch count included
// (bound here, cut to the KV plan in inkling_fit_context_; 32 GB card, 2 slots: 75776); at most
// model_max_length (1048576). 2 slots by default, 4 at most.
void Engine::init_inkling_limits_() {
    if (model_->config().arch != ModelArch::INKLING2)
        return;
    constexpr int kInklingMaxSlots = 4;
    const int model_ctx = model_->config().max_seq_len > 0 ? model_->config().max_seq_len
                                                           : kInklingDefaultCtx;
    const int slots = config_.max_batch_size > 0 ? std::min(config_.max_batch_size, kInklingMaxSlots) : 2;
    rt_.max_batch_size = slots;
    runtime_config_.runtime.max_batch_size = slots;  // runs before Engine::init creates the scheduler
    demote_graphs_(GraphDemotionReason::InklingOwnForward);
    rt_.streaming_kv_auto = false;  // dropping middle blocks would cut the forward's context
    // The checkpoint's draft runs inside the forward (exec/inkling_draft.h), not as engine speculation;
    // an explicit speculative.mtp_k = 0 turns it off.
    inkling_lookahead_ = !(runtime_config_.was_set("speculative.mtp_k") &&
                           runtime_config_.speculative->mtp_k == 0);
    runtime_config_.speculative->mtp_k = 0;
    runtime_config_.speculative->ngram = false;
    runtime_config_.speculative->capture = false;
    runtime_config_.runtime.prefill_graph = false;
    runtime_config_.runtime.prefill_batch = false;
    // Prefill runs at about 440 rows/s here and a decode step waits for the whole chunk: 8 rows per
    // waiter (x4 fairness = 32 for one ingest beside one stream) instead of 1024.
    runtime_config_.runtime.prefill_chunk_decode_cap =
        std::min(std::max(runtime_config_.runtime.prefill_chunk_decode_cap, 1), 8);
    const int asked = config_.max_seq_len > 0 ? config_.max_seq_len : runtime_config_.runtime.max_seq_len;
    inkling_ctx_auto_ = asked <= 0;
    const int unset = inkling_ctx_auto_ ? std::max(inkling_ctx_bound_(slots, model_ctx),
                                                   inkling_ctx_floor(config_, model_ctx))
                                        : kInklingDefaultCtx;
    rt_.max_seq_len = std::min(asked > 0 ? asked : unset, model_ctx);
    runtime_config_.runtime.max_seq_len = rt_.max_seq_len;
    kv_ahead_tokens_ = kInklingKvAhead;
    // The forward writes its pool K/V as fp16: no other dtype (before the dtype resolver reads either).
    const std::string& kv_dt = runtime_config_.kv_cache->dtype;
    if (config_.kv_cache_dtype != QType::F16 || (kv_dt != "auto" && kv_dt != "fp16" && !kv_dt.empty()))
        IMP_LOG_WARN("inkling2_loop: KV cache fp16, kv_cache.dtype %s ignored", kv_dt.c_str());
    rt_.kv_cache_dtype = QType::F16;
    runtime_config_.kv_cache->dtype = "fp16";
    // What Inkling forces over the operator's EngineConfig (config_ keeps it, C-9).
    IMP_LOG_INFO(
        "inkling2_loop: up to %d sequences (asked %d), context %d (asked %d), K/V fp16 in the paged pool "
        "(asked %s), StreamingLLM auto off (asked %s), no speculation",
        slots, config_.max_batch_size, rt_.max_seq_len, asked, qtype_name(config_.kv_cache_dtype),
        config_.streaming_kv_auto ? "on" : "off");
}

void Engine::inkling_fit_slots_() {
    const InklingSlotTable* t = executor_ ? executor_->inkling_slots() : nullptr;
    const int got = t ? static_cast<int>(t->size()) : 0;
    if (got == 0 || got >= rt_.max_batch_size)
        return;
    IMP_LOG_WARN("inkling2_loop: %d of %d sequence slots fit, batch size lowered", got, rt_.max_batch_size);
    rt_.max_batch_size = got;
    runtime_config_.runtime.max_batch_size = got;
    if (scheduler_)
        scheduler_->clamp_max_batch_size(got);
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
    if (req.bypass_prefix_cache || ppl_capture_.active || !rt || !kv_manager_)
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
    const bool reuse = req.prefix_reuse_allowed() && !ppl_capture_.active;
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
    if (!inkling_encode_images_(req, r, stream))
        return -1;  // the caller cancels, like Qwen-VL's failed encode (engine_prefill.cpp)
    return r;
}

int Engine::inkling_kv_layers_() const {
    const InklingRuntime* rt = executor_ ? executor_->inkling_runtime() : nullptr;
    if (!rt)
        return -1;
    // The draft's layer only when it can run (InklingForward lookahead, the checkpoint's mtp.safetensors).
    const bool draft = inkling_lookahead_ &&
                       std::filesystem::exists(model_->inkling_dir + "/mtp.safetensors");
    return inkling_kv_apps(rt->w.cfg, draft).n_layers();
}

int Engine::inkling_pool_cap_(int kv_bs) const {
    return executor_ && executor_->inkling_runtime()
               ? inkling_pool_blocks(rt_.max_batch_size, rt_.max_seq_len, kv_bs)
               : INT_MAX;
}

int Engine::inkling_initial_blocks_(int max_blocks, int ceiling, int kv_bs) const {
    // What the slots committed before the pool held their K/V: one growth step each; the pool grows.
    if (!executor_ || !executor_->inkling_runtime() || ceiling <= 0)
        return max_blocks;
    return std::min(max_blocks, std::max(16, rt_.max_batch_size * kInklingKvGrowTokens / kv_bs));
}

int Engine::inkling_ctx_bound_(int slots, int model_ctx) const {
    // Upper bound before any upload, from the install snapshot: the checkpoint's shards and the allocator
    // headroom fixed, the slab per slot, the pool's K/V and the decode attention work per position.
    namespace fs = std::filesystem;
    const std::string& dir = model_->inkling_dir;
    InklingConfig c;
    if (dir.empty() || !parse_inkling_config(dir, c))
        return kInklingKvGrowTokens;
    std::error_code ec;
    const std::string mtp = dir + "/mtp.safetensors";
    const bool draft = inkling_lookahead_ && fs::exists(mtp, ec);
    size_t fixed = model_source_bytes(dir);
    if (!draft && fs::exists(mtp, ec))
        fixed -= std::min(fixed, static_cast<size_t>(fs::file_size(mtp, ec)));
    fixed += vram_allocator_headroom(vram_budget_total_bytes());
    const size_t slot = inkling_slab_layout(c, kInklingSeg).slot_bytes;
    const size_t kv = static_cast<size_t>(inkling_kv_apps(c, draft).n_layers()) * c.n_kv_heads * c.head_dim *
                      4;
    constexpr int a = 65536, b = 131072;
    const size_t part = (inkling::attention_part_floats(c.n_heads, c.head_dim, c.window, b) -
                         inkling::attention_part_floats(c.n_heads, c.head_dim, c.window, a)) *
                        sizeof(float);
    const size_t rows = inkling::attention_rows_bytes(c.n_heads, c.n_kv_heads, c.head_dim, c.d_rel, c.window,
                                                      b, kInklingSeg) -
                        inkling::attention_rows_bytes(c.n_heads, c.n_kv_heads, c.head_dim, c.d_rel, c.window,
                                                      a, kInklingSeg);
    const size_t token = kv + (part + rows / static_cast<size_t>(std::max(slots, 1)) + (b - a) - 1) / (b - a);
    const size_t free_b = vram_free_at_install_bytes();
    const int bound = inkling_auto_context(free_b, fixed, slot, token, slots, model_ctx);
    IMP_LOG_INFO(
        "inkling2_loop: auto context bound %d (%.0f MiB free at install, %.0f MiB checkpoint + headroom, "
        "%d slots x %.0f MiB slab, %zu B per position and slot)",
        bound, free_b / 1048576.0, fixed / 1048576.0, slots, slot / 1048576.0, token);
    return std::max(bound, kInklingKvGrowTokens);
}

void Engine::inkling_fit_context_(int plan_blocks, size_t block_bytes, int kv_bs) {
    InklingRuntime* rt = executor_ ? executor_->inkling_runtime() : nullptr;
    if (!inkling_ctx_auto_ || !rt || plan_blocks <= 0 || block_bytes == 0 || kv_bs <= 0)
        return;
    // The draft loads after the pool (inkling_attach_pool_): its shard stands for its weights and contexts.
    // Per slot one block more: the rows a decode step writes past the context.
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string mtp = model_->inkling_dir + "/mtp.safetensors";
    const size_t draft = inkling_lookahead_ && fs::exists(mtp, ec)
                             ? static_cast<size_t>(fs::file_size(mtp, ec))
                             : 0;
    const size_t pool = static_cast<size_t>(plan_blocks) * block_bytes;
    const int fit = std::max(inkling_auto_context(pool, ec ? 0 : draft, block_bytes, block_bytes / kv_bs,
                                                  rt_.max_batch_size, rt_.max_seq_len),
                             std::max(kInklingKvGrowTokens, inkling_ctx_floor(config_, rt_.max_seq_len)));
    IMP_LOG_INFO(
        "inkling2_loop: auto context %d -> %d (plan pool %d blocks = %.0f MiB, draft %.0f MiB after it, "
        "%d slots)",
        rt_.max_seq_len, std::min(fit, rt_.max_seq_len), plan_blocks, pool / 1048576.0, draft / 1048576.0,
        rt_.max_batch_size);
    if (fit >= rt_.max_seq_len)
        return;
    rt_.max_seq_len = fit;
    runtime_config_.runtime.max_seq_len = fit;
    rt->max_ctx = fit;  // the draft contexts size from it at inkling_attach_pool_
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

void Engine::inkling_load_vision_() {
    if (model_->config().arch != ModelArch::INKLING2 || model_->inkling_dir.empty() || !model_->tokenizer())
        return;
    if (runtime_config_.runtime.no_vision) {
        IMP_LOG_INFO("runtime.no_vision: inkling vision tower not loaded (1133 MiB), text only");
        return;
    }
    auto v = std::make_unique<InklingVision>();
    const int32_t pad = model_->tokenizer()->find_token(
        std::string(vision_prompt_layout(VisionFamily::Inkling2).image_pad));
    if (pad < 0 || !v->load(model_->inkling_dir, vram_alloc_)) {
        IMP_LOG_WARN("inkling2_loop: vision tower not loaded, continuing text-only");
        return;
    }
    media_.set_image_pad_id(pad);
    inkling_vision_ = std::move(v);
}

bool Engine::preprocess_image_qwen(std::span<const uint8_t> data, QwenPatches& out) const {
    if (inkling_vision_)
        return inkling_preprocess_image_(data, out);
    return media_.qwen().is_ready() && media_.qwen().preprocess(data, out);
}

int Engine::image_tokens_of(const QwenPatches& patches) const {
    if (inkling_vision_)
        return patches.tokens;
    return media_.qwen().merged_tokens_of(patches);
}

bool Engine::inkling_preprocess_image_(std::span<const uint8_t> data, QwenPatches& out) const {
    DecodedImage img;
    if (!inkling_vision_ || !decode_image(data, img) || img.width < 1 || img.height < 1)
        return false;
    int rows = 0, cols = 0;
    inkling_vision_->grid(img.height, img.width, rows, cols);
    // The checkpoint's processor never resizes; a picture over the encoder's token budget is
    // box-averaged down to the largest size that fits.
    int w = img.width, h = img.height;
    while (rows * cols > InklingVision::kMaxTokens) {
        const double s = std::sqrt(static_cast<double>(InklingVision::kMaxTokens) / (rows * cols)) * 0.999;
        w = std::max(1, static_cast<int>(w * s));
        h = std::max(1, static_cast<int>(h * s));
        inkling_vision_->grid(h, w, rows, cols);
    }
    out = QwenPatches{};
    if (w == img.width && h == img.height) {
        out.rgb = std::move(img.rgb);
    } else {
        out.rgb.resize(static_cast<size_t>(w) * h * 3);
        for (int y = 0; y < h; ++y) {
            const int y0 = static_cast<int>(static_cast<int64_t>(y) * img.height / h);
            const int y1 = std::max(y0 + 1, static_cast<int>(static_cast<int64_t>(y + 1) * img.height / h));
            for (int x = 0; x < w; ++x) {
                const int x0 = static_cast<int>(static_cast<int64_t>(x) * img.width / w);
                const int x1 = std::max(x0 + 1,
                                        static_cast<int>(static_cast<int64_t>(x + 1) * img.width / w));
                uint32_t acc[3] = {0, 0, 0};
                for (int yy = y0; yy < y1; ++yy)
                    for (int xx = x0; xx < x1; ++xx)
                        for (int ch = 0; ch < 3; ++ch)
                            acc[ch] += img.rgb[(static_cast<size_t>(yy) * img.width + xx) * 3 + ch];
                const uint32_t n = static_cast<uint32_t>((y1 - y0) * (x1 - x0));
                for (int ch = 0; ch < 3; ++ch)
                    out.rgb[(static_cast<size_t>(y) * w + x) * 3 + ch] = static_cast<uint8_t>(
                        (acc[ch] + n / 2) / n);
            }
        }
    }
    out.px_h = h, out.px_w = w;
    out.grid_h = rows, out.grid_w = cols;
    out.tokens = rows * cols;
    out.features = 3;
    return true;
}

bool Engine::inkling_encode_images_(Request& req, int resume, cudaStream_t stream) {
    if (!inkling_vision_ || req.qwen_patches.empty())
        return true;
    const std::vector<std::shared_ptr<QwenPatches>> pics = std::move(req.qwen_patches);
    req.qwen_patches.clear();  // host pixels are not needed after this call
    std::vector<int> counts;
    for (const auto& p : pics)
        counts.push_back(p ? p->tokens : 0);
    // Prompt positions of the image tokens, in order: picture k owns the next tokens-of-k of them.
    const auto plan = image_pad_positions(req.input_tokens, media_.image_pad_id(), counts);
    if (!plan) {
        IMP_LOG_ERROR("inkling2_loop: request %d: %s, cancelled", req.id, plan.error().c_str());
        return false;
    }
    const std::vector<int>& at = *plan;
    const size_t total = at.size();
    const size_t dim = static_cast<size_t>(inkling_vision_->config().out);
    auto emb = std::make_shared<Buffer>(Buffer::device(total * dim * sizeof(half)));
    if (!*emb) {
        IMP_LOG_ERROR("inkling2_loop: request %d: no device memory for %zu image tokens, cancelled", req.id,
                      total);
        return false;
    }
    size_t off = 0, encoded = 0;
    for (const auto& p : pics) {
        const size_t n = static_cast<size_t>(p->tokens);
        // Rows before the resumed position are never read: the forward kept that prefix.
        if (at[off + n - 1] >= resume) {
            if (!inkling_vision_->encode(p->rgb.data(), p->px_h, p->px_w, emb->as<half>() + off * dim,
                                         stream)) {
                IMP_LOG_ERROR("inkling2_loop: request %d picture encode failed, cancelled", req.id);
                return false;
            }
            ++encoded;
        }
        off += n;
    }
    req.vision_emb = std::move(emb);
    req.vision_token_id = media_.image_pad_id();
    req.n_vision_tokens = static_cast<int>(total);
    IMP_LOG_INFO("inkling2_loop: seq %d, %zu picture(s), %zu image tokens, %zu encoded", req.id, pics.size(),
                 total, encoded);
    return true;
}

}  // namespace imp
