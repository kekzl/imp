// Engine init resolve phase on Inkling2-Loop (B-172 step 7): slots, context, K/V dtype, the KV pool's
// layers, cap and first commit. Free functions over explicit inputs (init/engine_init_plan.h); the
// serving half (slot binding, snapshots, the pool attach) stays in runtime/engine_inkling.cpp.

#include "runtime/init/engine_init_plan.h"

#include "core/config/kv_cache.h"
#include "core/config/speculative.h"
#include "core/logging.h"
#include "exec/executor.h"
#include "exec/inkling_kv_layout.h"
#include "exec/inkling_slab_layout.h"
#include "memory/vram_query.h"
#include "model/model.h"
#include "runtime/config.h"
#include "runtime/model_source_bytes.h"
#include "runtime/scheduler.h"

#include <algorithm>
#include <climits>
#include <filesystem>
#include <string>

namespace imp {

namespace {

// Context when it is neither asked nor auto, and the floor of auto under a --max-batch count (auto alone at
// 4 slots: 12288 on the 32 GB card).
constexpr int kInklingDefaultCtx = 32768;
int inkling_ctx_floor(const EngineConfig& c, int ctx) {
    return c.max_batch_size > 0 ? std::min(kInklingDefaultCtx, ctx) : 0;
}

// Auto context (no runtime.max_seq_len, no --max-batch): an upper bound before the upload sizes the
// workspaces, the KV plan's pool then cuts it to what every slot fills.
int inkling_ctx_bound(const Model& model, bool lookahead, int slots, int model_ctx) {
    // Upper bound before any upload, from the install snapshot: the checkpoint's shards and the allocator
    // headroom fixed, the slab per slot, the pool's K/V and the decode attention work per position.
    namespace fs = std::filesystem;
    const std::string& dir = model.inkling_dir;
    InklingConfig c;
    if (dir.empty() || !parse_inkling_config(dir, c))
        return kInklingKvGrowTokens;
    std::error_code ec;
    const std::string mtp = dir + "/mtp.safetensors";
    const bool draft = lookahead && fs::exists(mtp, ec);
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

}  // namespace

// One kept sequence per slot (exec/inkling_forward.h): conv state and 40 sliding rings (1124 MiB) per slot
// in the engine's slab (inkling_slab_, exec/inkling_slab.h, one allocation for every slot; the first 2 slots
// also hold a 187 MiB lookahead region there: draft rings, lookahead planes),
// full-attention K/V in the paged pool at 36 KiB per position (8 x 4 KiB + the draft's), capped at slots x
// max_seq_len. Context unset: the largest multiple of 2048 every slot fills, a --max-batch count included
// (bound here, cut to the KV plan in inkling_fit_context; 32 GB card, 2 slots: 75776); at most
// model_max_length (1048576). 2 slots by default, 4 at most.
void resolve_inkling_limits(const InitResolveCtx& c, const std::function<void()>& demote_graphs) {
    if (c.model.config().arch != ModelArch::INKLING2)
        return;
    constexpr int kInklingMaxSlots = 4;
    const int model_ctx = c.model.config().max_seq_len > 0 ? c.model.config().max_seq_len
                                                           : kInklingDefaultCtx;
    const int slots = c.config.max_batch_size > 0 ? std::min(c.config.max_batch_size, kInklingMaxSlots) : 2;
    c.rt.max_batch_size = slots;
    c.rc.runtime.max_batch_size = slots;  // runs before Engine::init creates the scheduler
    demote_graphs();
    c.rt.streaming_kv_auto = false;  // dropping middle blocks would cut the forward's context
    // The checkpoint's draft runs inside the forward (exec/inkling_draft.h), not as engine speculation;
    // an explicit speculative.mtp_k = 0 turns it off.
    c.plan.inkling_lookahead = !(c.rc.was_set("speculative.mtp_k") && c.rc.speculative->mtp_k == 0);
    c.rc.speculative->mtp_k = 0;
    c.rc.speculative->ngram = false;
    c.rc.speculative->capture = false;
    c.rc.runtime.prefill_graph = false;
    c.rc.runtime.prefill_batch = false;
    // Prefill runs at about 440 rows/s here and a decode step waits for the whole chunk: 8 rows per
    // waiter (x4 fairness = 32 for one ingest beside one stream) instead of 1024.
    c.rc.runtime.prefill_chunk_decode_cap = std::min(std::max(c.rc.runtime.prefill_chunk_decode_cap, 1), 8);
    const int asked = c.config.max_seq_len > 0 ? c.config.max_seq_len : c.rc.runtime.max_seq_len;
    c.plan.inkling_ctx_auto = asked <= 0;
    const int unset = c.plan.inkling_ctx_auto
                          ? std::max(inkling_ctx_bound(c.model, c.plan.inkling_lookahead, slots, model_ctx),
                                     inkling_ctx_floor(c.config, model_ctx))
                          : kInklingDefaultCtx;
    c.rt.max_seq_len = std::min(asked > 0 ? asked : unset, model_ctx);
    c.rc.runtime.max_seq_len = c.rt.max_seq_len;
    c.plan.kv_ahead_tokens = kInklingKvAhead;
    // The forward writes its pool K/V as fp16: no other dtype (before the dtype resolver reads either).
    const std::string& kv_dt = c.rc.kv_cache->dtype;
    if (c.config.kv_cache_dtype != QType::F16 || (kv_dt != "auto" && kv_dt != "fp16" && !kv_dt.empty()))
        IMP_LOG_WARN("inkling2_loop: KV cache fp16, kv_cache.dtype %s ignored", kv_dt.c_str());
    c.rt.kv_cache_dtype = QType::F16;
    c.rc.kv_cache->dtype = "fp16";
    // What Inkling forces over the operator's EngineConfig (config_ keeps it, C-9).
    IMP_LOG_INFO(
        "inkling2_loop: up to %d sequences (asked %d), context %d (asked %d), K/V fp16 in the paged pool "
        "(asked %s), StreamingLLM auto off (asked %s), no speculation",
        slots, c.config.max_batch_size, c.rt.max_seq_len, asked, qtype_name(c.config.kv_cache_dtype),
        c.config.streaming_kv_auto ? "on" : "off");
}

void fit_inkling_slots(const GraphExecutor* executor, EngineRuntimeState& rt, RuntimeConfig& rc,
                       Scheduler* scheduler) {
    const InklingSlotTable* t = executor ? executor->inkling_slots() : nullptr;
    const int got = t ? static_cast<int>(t->size()) : 0;
    if (got == 0 || got >= rt.max_batch_size)
        return;
    IMP_LOG_WARN("inkling2_loop: %d of %d sequence slots fit, batch size lowered", got, rt.max_batch_size);
    rt.max_batch_size = got;
    rc.runtime.max_batch_size = got;
    if (scheduler)
        scheduler->clamp_max_batch_size(got);
}

int inkling_kv_layers(const InitResolveCtx& c, const GraphExecutor* executor) {
    const InklingRuntime* rt = executor ? executor->inkling_runtime() : nullptr;
    if (!rt)
        return -1;
    // The draft's layer only when it can run (InklingForward lookahead, the checkpoint's mtp.safetensors).
    const bool draft = c.plan.inkling_lookahead &&
                       std::filesystem::exists(c.model.inkling_dir + "/mtp.safetensors");
    return inkling_kv_apps(rt->w.cfg, draft).n_layers();
}

int inkling_pool_cap(const GraphExecutor* executor, const EngineRuntimeState& rt, int kv_bs) {
    return executor && executor->inkling_runtime()
               ? inkling_pool_blocks(rt.max_batch_size, rt.max_seq_len, kv_bs)
               : INT_MAX;
}

int inkling_initial_blocks(const GraphExecutor* executor, const EngineRuntimeState& rt, int max_blocks,
                           int ceiling, int kv_bs) {
    // What the slots committed before the pool held their K/V: one growth step each; the pool grows.
    if (!executor || !executor->inkling_runtime() || ceiling <= 0)
        return max_blocks;
    return std::min(max_blocks, std::max(16, rt.max_batch_size * kInklingKvGrowTokens / kv_bs));
}

void inkling_fit_context(const InitResolveCtx& c, const GraphExecutor* executor, int plan_blocks,
                         size_t block_bytes, int kv_bs) {
    InklingRuntime* rt = executor ? executor->inkling_runtime() : nullptr;
    if (!c.plan.inkling_ctx_auto || !rt || plan_blocks <= 0 || block_bytes == 0 || kv_bs <= 0)
        return;
    // The draft loads after the pool (Engine::inkling_attach_pool_): its shard stands for its weights and
    // contexts. Per slot one block more: the rows a decode step writes past the context.
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string mtp = c.model.inkling_dir + "/mtp.safetensors";
    const size_t draft = c.plan.inkling_lookahead && fs::exists(mtp, ec)
                             ? static_cast<size_t>(fs::file_size(mtp, ec))
                             : 0;
    const size_t pool = static_cast<size_t>(plan_blocks) * block_bytes;
    const int fit = std::max(inkling_auto_context(pool, ec ? 0 : draft, block_bytes, block_bytes / kv_bs,
                                                  c.rt.max_batch_size, c.rt.max_seq_len),
                             std::max(kInklingKvGrowTokens, inkling_ctx_floor(c.config, c.rt.max_seq_len)));
    IMP_LOG_INFO(
        "inkling2_loop: auto context %d -> %d (plan pool %d blocks = %.0f MiB, draft %.0f MiB after it, "
        "%d slots)",
        c.rt.max_seq_len, std::min(fit, c.rt.max_seq_len), plan_blocks, pool / 1048576.0, draft / 1048576.0,
        c.rt.max_batch_size);
    if (fit >= c.rt.max_seq_len)
        return;
    c.rt.max_seq_len = fit;
    c.rc.runtime.max_seq_len = fit;
    rt->max_ctx = fit;  // the draft contexts size from it at Engine::inkling_attach_pool_
}

}  // namespace imp
