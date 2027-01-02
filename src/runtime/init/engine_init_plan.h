#pragma once

// Engine::init's resolve phase (B-172 step 7, docs/archive/plans/2026-12-02-engine-split.md):
// free functions of
// explicit inputs that read the model, EngineConfig and RuntimeConfig and write the plan (rt, the
// RuntimeConfig keys they settle, EngineInitPlan). Engine owns every target and applies them in init order.

#include "exec/executor_fwd.h"
#include "runtime/engine_config.h"
#include "runtime/vram_budget.h"

#include <cstddef>
#include <cstdint>
#include <functional>

namespace imp {

class MtpDrafter;

struct RuntimeConfig;
struct ShadowPlanProbe;  // runtime/plan_shadow.h
struct PlanResult;       // memory/plan.h
class Model;
class Scheduler;
class KVCache;
class SSMState;
class MoeRunner;  // exec/moe/moe_runner.h
class SpecDecoder;
class ChatTemplate;
class Tokenizer;
enum class ChatTemplateFamily;

// What the resolve phase decides beyond EngineRuntimeState; Engine holds it as init_plan_.
struct EngineInitPlan {
    // max_seq_len came from the operator (--max-seq-len / runtime.max_seq_len / C-API), not the auto
    // resolver. The KV pool check needs the two apart: an auto value is a projection the measured residual
    // may undercut; an explicit one is a request that must be honoured or refused out loud.
    bool max_seq_len_explicit = false;
    bool inkling_ctx_auto = false;  // Inkling2-Loop context unset: bounded at init, cut to the KV plan
    // Inkling2-Loop draft runs; an explicit speculative.mtp_k = 0 turns it off.
    bool inkling_lookahead = true;
    // Rows a decode step writes past its position (Inkling2-Loop lookahead: kInklingKvAhead), 0 elsewhere:
    // DecodeStep::prepare_kv holds the blocks for them.
    int kv_ahead_tokens = 0;
    // compute_native_cache_demand(model), scanned on first use (auto batch/context, VRAM plan): a pure
    // function of the checkpoint's tensor shapes, stable pre- and post-upload by contract.
    NativeCacheDemand native_demand{};
    bool native_demand_valid = false;
};

// The resolve phase's inputs and targets, bound to Engine's owning members.
struct InitResolveCtx {
    Model& model;  // the rope override and the Gemma-4 MMVQ carve-out write its config
    const EngineConfig& config;
    RuntimeConfig& rc;  // keys the resolvers settle in place (deterministic_gemm, prefill_graph, ...)
    EngineRuntimeState& rt;
    EngineInitPlan& plan;
};

// init_resolver.cpp: the front half of Engine::init in order: RoPE override, KV dtype policy and the auto
// batch, prefill graph, SSM dtype, FP8 prefill, quant flags, KV block size, sparse attention, max_seq_len.
// `scheduler` is the admission cap the batch clamps reach (null before Engine::init creates it).
void resolve_engine_init(const InitResolveCtx& c, Scheduler* scheduler);

// init_plan.cpp: max_batch_size auto (or the configured value) and its QSA / graph-pool checks; part of
// the KV dtype policy step, after the dtype is final.
void resolve_max_batch_size(const InitResolveCtx& c, Scheduler* scheduler);
// The native-NVFP4 decode cache demand, scanned once into c.plan.
[[nodiscard]] const NativeCacheDemand& native_cache_demand(const InitResolveCtx& c);
// The SSM/GDN state is batch-shaped and mandatory: clamps the batch to what the memory plan fits (MEMORY.md
// I4, D14); an auto batch also yields to one max_seq_len sequence. Re-plans probe/plan at the clamped
// batch, writes rt, the runtime config, the admission cap, the spare slots, the flex slots (plan.h
// long_context_slots) and the SWA group.
void clamp_max_batch_to_plan(const InitResolveCtx& c, Scheduler* scheduler, ShadowPlanProbe& probe,
                             PlanResult& plan, int& ssm_reserved_slots, int& ssm_flex_slots,
                             VRAMBudget& vram_budget);
// Raised MTP verify rows (mtp_verify_rows_auto) give way while the plan's KV pool does not hold one
// max_seq_len sequence, the context comes first: an unset head window shrinks to kMtpAutoKvWindow, then rows
// go, down to `floor` (0 = not raised). A row costs a spare recurrent slot and a head KV slot.
void fit_mtp_verify_rows(const InitResolveCtx& c, MtpDrafter& mtp, int floor, int blocks_per_seq,
                         ShadowPlanProbe& probe, PlanResult& plan, int& ssm_reserved_slots);
// DSpark (spec/spec_dspark.cpp) drafts for one bound sequence at a time: loads it before the KV pool and the
// decode graphs are sized; the batch is not clamped. false = the load failed.
[[nodiscard]] bool init_dspark(SpecDecoder& spec, bool offloaded, const EngineRuntimeState& rt);
// Auto max_seq_len down to what the KV pool reaches once init is done (no-op for an operator value).
// chunk_rows: the largest prefill chunk (executor max_tokens), sizing the windowed K/V gather beside the
// pool.
// Sequences whose window KV the plan charges; the others commit on demand. 0 = all.
[[nodiscard]] int planned_window_seqs(const RuntimeConfig& rc, bool swa_active);

void clamp_auto_max_seq_len_to_reachable_kv(const EngineInitPlan& plan, KVCache* kv, EngineRuntimeState& rt,
                                            const Model& model, const RuntimeConfig& rc, int chunk_rows);
// Decode graph pool sizes the warmup ladder captures: 0 = none, 1 = only size 1 (F16 experts).
[[nodiscard]] int graph_prewarm_sizes(const EngineRuntimeState& rt, SSMState* ssm_state,
                                      const MoeRunner& moe);
// init(family), else an unrecognised checkpoint template (GLM-4.7) renders as its own Jinja.
[[nodiscard]] bool init_chat_template(ChatTemplate& chat_template, ChatTemplateFamily family,
                                      const Tokenizer& tok);
// Stable identity hash of the loaded model (config scalars + a sample of real weight bytes) used to gate
// the persisted prefix cache so KV from a different model/tokenizer/quant is never restored.
[[nodiscard]] uint64_t model_fingerprint(const Model& model);

// init_inkling.cpp, Inkling2-Loop only (no-ops elsewhere). Limits: slots, context, fp16 K/V, no
// speculation; runs before the dtype resolver and before Engine::init creates the scheduler.
// `demote_graphs` turns CUDA graphs off (the forward replaces the layer loop).
void resolve_inkling_limits(const InitResolveCtx& c, const std::function<void()>& demote_graphs);
// After the executor allocated its workspaces: the batch to the slots that fit.
void fit_inkling_slots(const GraphExecutor* executor, EngineRuntimeState& rt, RuntimeConfig& rc,
                       Scheduler* scheduler);
// init_kv_cache: pool layers (-1 = another arch), the block cap (INT_MAX = none), the blocks committed at
// start, and an auto context cut to what the plan's pool holds for every slot.
[[nodiscard]] int inkling_kv_layers(const InitResolveCtx& c, const GraphExecutor* executor);
[[nodiscard]] int inkling_pool_cap(const GraphExecutor* executor, const EngineRuntimeState& rt, int kv_bs);
[[nodiscard]] int inkling_initial_blocks(const GraphExecutor* executor, const EngineRuntimeState& rt,
                                         int max_blocks, int ceiling, int kv_bs);
void inkling_fit_context(const InitResolveCtx& c, const GraphExecutor* executor, int plan_blocks,
                         size_t block_bytes, int kv_bs);

}  // namespace imp
