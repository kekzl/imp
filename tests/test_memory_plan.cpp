// Planner (MEMORY.md A4), invariants V7 (determinism) and V8 (sufficiency). CPU-only:
// plan_memory() is a pure function, unlike compute_vram_budget() which needs a live device.

#include <gtest/gtest.h>

#include "memory/plan.h"

#include <random>
#include <string>

using namespace imp;

namespace {

constexpr size_t kMiB = 1024ull * 1024;
constexpr size_t kGiB = 1024ull * kMiB;

// Roughly the measured dense reference config: Qwen3-4B Q8_0, 36 layers,
// n_kv_heads 8, head_dim 128, block 16 -> 8*128*2*2 = 4096 B per block-layer.
PlanInput dense_input() {
    PlanInput in;
    in.model.n_layers = 36;
    in.model.n_kv_layers = 36;
    in.model.n_kv_heads = 8;
    in.model.head_dim = 128;
    in.model.weight_bytes = 4076 * kMiB;
    in.model.weight_cache_bytes = 2158 * kMiB;
    in.model.mandatory_cache_bytes = 0;

    in.limits.max_batch_size = 8;
    in.limits.max_seq_len = 4096;
    in.limits.kv_block_size = 16;
    in.limits.kv_block_bytes_per_layer = 16ull * 8 * 128 * 2 * 2;
    in.limits.min_kv_tokens = 16384;

    in.engine_persistent_bytes = 397 * kMiB;
    in.forward_scratch_bytes = 64 * kMiB;
    in.context_bytes = 1680 * kMiB;
    in.library = LibraryReserve{3900 * kMiB, "measured 2026-07-28"};
    in.budget_bytes = 32607 * kMiB;
    return in;
}

size_t kv_bytes_for(const PlanInput& in, int blocks) {
    return static_cast<size_t>(blocks) * in.limits.kv_block_bytes_per_layer *
           static_cast<size_t>(in.model.n_kv_layers);
}

}  // namespace

// ── The plan is a plan, not a measurement ─────────────────────────────

TEST(MemoryPlan, FitsTheDenseReferenceConfig) {
    auto res = plan_memory(dense_input());
    ASSERT_TRUE(res) << res.failure.report();
    EXPECT_LE(res.plan.total(), dense_input().budget_bytes);
    EXPECT_GT(res.plan.kv.blocks, 0);
    EXPECT_FALSE(res.plan.kv.below_floor);
}

TEST(MemoryPlan, ChargesTheLibraryReserveAsAFirstClassLineItem) {
    // A1.5: ~3.9 GiB claimed on the first forward pass must be charged or the KV pool is sized
    // too optimistically. Only binds when residual is scarce; at the full 32 GiB budget both
    // arms hit KV's ceiling (2048 blocks) and the comparison proves nothing.
    auto in = dense_input();
    in.budget_bytes = 16 * kGiB;
    auto with = plan_memory(in);
    ASSERT_TRUE(with);

    in.library.bytes = 0;
    auto without = plan_memory(in);
    ASSERT_TRUE(without);

    EXPECT_GT(without.plan.kv.blocks, with.plan.kv.blocks)
        << "ignoring the library reserve must visibly over-allocate KV — that is the bug";
    EXPECT_EQ(with.plan.library_reserve, 3900 * kMiB);

    bool named = false;
    for (const auto& l : with.plan.lines())
        if (std::string(l.name).find("library") != std::string::npos)
            named = true;
    EXPECT_TRUE(named) << "I7: it has to be attributed, not buried in a residual";
}

TEST(MemoryPlan, KvTakesTheComputedResidualAndNeverMoreThanItNeeds) {
    auto in = dense_input();
    auto res = plan_memory(in);
    ASSERT_TRUE(res);

    // 8 seqs x 4096 tokens at block 16 = 2048 blocks. The card can hold more,
    // so the plan must stop at what is actually needed rather than filling.
    EXPECT_EQ(res.plan.kv.blocks_per_seq, 256);
    EXPECT_EQ(res.plan.kv.blocks, 256 * 8);
    EXPECT_EQ(res.plan.kv.bytes, kv_bytes_for(in, 256 * 8));
}

TEST(MemoryPlan, KvShrinksToTheResidualWhenTheBudgetIsTight) {
    // 16 GiB leaves a residual between the admission floor (1024 blocks) and
    // what 8x4096 wants (2048), so the pool is genuinely residual-bound.
    auto in = dense_input();
    in.budget_bytes = 16 * kGiB;
    auto res = plan_memory(in);
    ASSERT_TRUE(res) << res.failure.report();

    EXPECT_LT(res.plan.kv.blocks, res.plan.kv.blocks_per_seq * 8)
        << "a tight budget must reduce the pool, not overcommit it";
    EXPECT_FALSE(res.plan.kv.below_floor);
    EXPECT_LE(res.plan.total(), in.budget_bytes);
}

TEST(MemoryPlan, ATooTightBudgetFailsInsteadOfServingAnUnusablePool) {
    // At 12 GiB, fixed charges leave only a few MiB residual. The old planner clamped KV to its
    // 16-block floor and served anyway; every longer prompt was then cancelled at runtime.
    // I4: fail at load instead.
    auto in = dense_input();
    in.budget_bytes = 12 * kGiB;
    auto res = plan_memory(in);
    ASSERT_FALSE(res.ok);
    EXPECT_TRUE(res.plan.kv.below_floor);
    EXPECT_NE(res.failure.report().find("Cannot fit"), std::string::npos);
}

// ── V7: determinism ───────────────────────────────────────────────────

TEST(MemoryPlan, IsDeterministicAcrossRandomisedConfigs) {
    std::mt19937 rng(4242);
    for (int i = 0; i < 1000; ++i) {
        PlanInput in = dense_input();
        in.limits.max_batch_size = 1 + static_cast<int>(rng() % 32);
        in.limits.max_seq_len = 512 * (1 + static_cast<int>(rng() % 64));
        in.limits.kv_block_size = (rng() % 2) ? 16 : 32;
        in.model.weight_bytes = (1 + rng() % 24) * kGiB;
        in.model.weight_cache_bytes = (rng() % 4) * kGiB;
        in.budget_bytes = (8 + rng() % 25) * kGiB;
        in.library.bytes = (rng() % 5) * kGiB;

        auto a = plan_memory(in);
        auto b = plan_memory(in);
        ASSERT_EQ(a.ok, b.ok) << "i=" << i;
        ASSERT_EQ(a.plan.total(), b.plan.total()) << "i=" << i;
        ASSERT_EQ(a.plan.kv.blocks, b.plan.kv.blocks) << "i=" << i;
        ASSERT_EQ(a.plan.model_resident, b.plan.model_resident) << "i=" << i;
        if (!a.ok) {
            ASSERT_EQ(a.failure.over_by, b.failure.over_by) << "i=" << i;
        }
    }
}

// ── V8: the plan is sufficient — it never promises what does not fit ──

TEST(MemoryPlan, NeverProducesAnOverBudgetPlan) {
    std::mt19937 rng(99);
    for (int i = 0; i < 2000; ++i) {
        PlanInput in = dense_input();
        in.limits.max_batch_size = 1 + static_cast<int>(rng() % 64);
        in.limits.max_seq_len = 1024 * (1 + static_cast<int>(rng() % 128));
        in.model.weight_bytes = (rng() % 30) * kGiB;
        in.model.weight_cache_bytes = (rng() % 8) * kGiB;
        in.features.ssm_state_bytes = (rng() % 512) * kMiB;
        in.features.vision_tower_bytes = (rng() % 2000) * kMiB;
        in.budget_bytes = (4 + rng() % 29) * kGiB;

        auto res = plan_memory(in);
        if (res.ok) {
            ASSERT_LE(res.plan.total(), in.budget_bytes)
                << "i=" << i << ": a successful plan that does not fit is the whole failure mode";
        } else {
            ASSERT_GT(res.failure.requested, 0u) << "i=" << i;
            ASSERT_EQ(res.failure.budget, in.budget_bytes) << "i=" << i;
        }
    }
}

// ── Failure is a load-time report, not a mid-generation surprise ──────

TEST(MemoryPlan, FailsWithAnItemisedReportAndActionableLevers) {
    auto in = dense_input();
    in.model.weight_bytes = 28 * kGiB;  // will not fit alongside the fixed charges
    auto res = plan_memory(in);
    ASSERT_FALSE(res.ok);

    EXPECT_GT(res.failure.over_by, 0u);
    EXPECT_FALSE(res.failure.lines.empty());
    ASSERT_FALSE(res.failure.levers.empty()) << "a failure the operator cannot act on is useless";
    EXPECT_LE(res.failure.levers.size(), 3u);

    const std::string report = res.failure.report();
    EXPECT_NE(report.find("Cannot fit"), std::string::npos);
    EXPECT_NE(report.find("over by"), std::string::npos);
    EXPECT_NE(report.find("levers"), std::string::npos);
    // Named line items, not a single number (I7).
    EXPECT_NE(report.find("model weights"), std::string::npos);
    EXPECT_NE(report.find("library reserve"), std::string::npos);

    // The levers are sorted by how much they actually free.
    for (size_t i = 1; i < res.failure.levers.size(); ++i)
        EXPECT_GE(res.failure.levers[i - 1].frees, res.failure.levers[i].frees);
}

// Fixed charges alone overrun: KV and optional caches are charged 0, so shrinking them frees 0.
// Was "runtime.max_seq_len 76800 -> 38400 frees 43200 MiB" against a 3807 MiB budget (2026-09-23).
TEST(MemoryPlan, LeversNeverFreeMoreThanTheItemisationCharges) {
    auto in = dense_input();
    in.model.weight_bytes = 28 * kGiB;
    in.limits.max_seq_len = 76800;
    in.limits.max_batch_size = 16;
    auto res = plan_memory(in);
    ASSERT_FALSE(res.ok);
    ASSERT_EQ(res.failure.levers.size(), 1u);
    EXPECT_NE(res.failure.levers[0].change.find("more VRAM"), std::string::npos);
    EXPECT_EQ(res.failure.levers[0].frees, res.failure.over_by);
    for (const auto& lv : res.failure.levers)
        EXPECT_LE(lv.frees, res.failure.requested);
}

namespace {

// Shadow probe, Qwen3.8-27B-NVFP4 at max_batch_size=64: distributable 9683 MiB, SSM/GDN
// state 4968 MiB, library 3900, mandatory caches 1602, engine-persistent 949. Live pass never
// charged the state; pool probe read 528 GB/s (spilled).
PlanInput hybrid_64_slots() {
    PlanInput in;
    in.model.n_layers = 64;
    in.model.n_kv_layers = 16;
    in.model.n_kv_heads = 4;
    in.model.head_dim = 256;
    in.model.weight_bytes = 0;  // already uploaded: the budget is post-weight
    in.model.weight_cache_bytes = 1602 * kMiB;
    in.model.mandatory_cache_bytes = 1602 * kMiB;
    in.features.ssm_state_bytes = 64ull * 77 * kMiB + 40 * kMiB;  // 4968 MiB
    in.limits.max_batch_size = 64;
    in.limits.max_seq_len = 4096;
    in.limits.kv_block_size = 16;
    in.limits.kv_block_bytes_per_layer = 16ull * 4 * 256 * 2 / 2 + 1024;  // NVFP4 + scales
    in.limits.min_kv_tokens = 16384;
    in.engine_persistent_bytes = 949 * kMiB;
    in.library = LibraryReserve{3900 * kMiB, "measured 2026-09-08"};
    in.budget_bytes = 9683 * kMiB;
    return in;
}

const PlanLever* batch_lever(const PlanResult& res) {
    for (const auto& lv : res.failure.levers)
        if (lv.change.rfind("runtime.max_batch_size", 0) == 0)
            return &lv;
    return nullptr;
}

}  // namespace

TEST(MemoryPlan, BatchLeverCountsTheBatchShapedSsmState) {
    const auto in = hybrid_64_slots();
    const auto res = plan_memory(in);
    ASSERT_FALSE(res.ok);
    const PlanLever* lv = batch_lever(res);
    ASSERT_NE(lv, nullptr) << "the batch lever must be offered when the state is the overrun";
    // Was "runtime.max_batch_size 64 -> 63 frees 0 MiB": the KV pool was
    // already at its floor and the per-slot state was not counted.
    EXPECT_GE(lv->frees, in.features.ssm_state_bytes / 64);
}

TEST(MemoryPlan, FittingBatchIsTheLargestThePlanAccepts) {
    const auto in = hybrid_64_slots();
    const size_t per_slot = in.features.ssm_state_bytes / 64;
    const int fit = plan_fitting_batch(in, per_slot);
    ASSERT_GE(fit, 1);
    ASSERT_LT(fit, 64);
    auto at = [&](int b) {
        PlanInput t = in;
        t.limits.max_batch_size = b;
        t.features.ssm_state_bytes = in.features.ssm_state_bytes - per_slot * static_cast<size_t>(64 - b);
        return plan_memory(t).ok;
    };
    EXPECT_TRUE(at(fit));
    EXPECT_FALSE(at(fit + 1));
    // A configuration that fits keeps its batch.
    EXPECT_EQ(plan_fitting_batch(dense_input(), 0), 8);
    // Nothing fits: says so instead of inventing a slot.
    PlanInput none = in;
    none.budget_bytes = 1 * kMiB;
    EXPECT_EQ(plan_fitting_batch(none, per_slot), 0);
}

// Flint geometry (35 of 49 layers SWA, 721 live tokens): 32 auto slots leave the global pool short of one
// 131072-token sequence; hold_one_sequence picks the largest batch that still holds it.
TEST(MemoryPlan, AutoBatchYieldsToOneFullSequence) {
    PlanInput in;
    in.model.n_layers = 49;
    in.model.n_kv_layers = 49;
    in.model.n_kv_heads = 4;
    in.model.head_dim = 128;
    in.model.weight_bytes = 21 * kGiB;
    in.limits.max_batch_size = 32;
    in.limits.max_seq_len = 131072;
    in.limits.kv_block_size = 16;
    in.limits.kv_block_bytes_per_layer = 16ull * 4 * 128 * 2 * 2;
    in.features.n_swa_layers = 35;
    in.features.swa_live_tokens = 721;
    const size_t one_seq = 8192ull * in.limits.kv_block_bytes_per_layer * 14;
    const size_t swa_slot = 47ull * in.limits.kv_block_bytes_per_layer * 35;
    in.budget_bytes = in.model.weight_bytes + one_seq + 20 * swa_slot;
    ASSERT_TRUE(plan_memory(in).ok);
    EXPECT_EQ(plan_fitting_batch(in, 0), 32) << "without the hold the plan takes every slot";
    auto holds = [&](int b) {
        PlanInput t = in;
        t.limits.max_batch_size = b;
        const PlanResult r = plan_memory(t);
        return r.ok && r.plan.kv.blocks >= r.plan.kv.blocks_per_seq;
    };
    EXPECT_FALSE(holds(32));
    const int fit = plan_fitting_batch(in, 0, /*hold_one_sequence=*/true);
    EXPECT_EQ(fit, 20);
    EXPECT_TRUE(holds(fit));
    EXPECT_FALSE(holds(fit + 1));
}

TEST(MemoryPlan, RefusesToServeAPoolBelowTheAdmissionFloor) {
    // Qwen3.6-35B-A3B-NVFP4 at --max-batch 64: KV collapsed to 16 blocks (512 tokens), every
    // longer prompt cancelled with no hint while /v1/models still advertised max_seq_len.
    auto in = dense_input();
    in.model.weight_bytes = 24 * kGiB;
    in.limits.min_kv_tokens = 16384;

    auto res = plan_memory(in);
    ASSERT_FALSE(res.ok) << "a pool below the floor must not be reported as a working plan";
    EXPECT_GT(res.failure.over_by, 0u);
}

// ── SWA layers are charged batch-shaped, not context-shaped ───────────

TEST(MemoryPlan, SwaLayersAreChargedTheirWindowNotTheContext) {
    auto in = dense_input();
    in.features.n_swa_layers = 24;      // 24 of 36 are sliding-window
    in.features.swa_live_tokens = 1024;

    auto res = plan_memory(in);
    ASSERT_TRUE(res) << res.failure.report();
    EXPECT_GT(res.plan.kv.swa_blocks, 0);
    EXPECT_GT(res.plan.kv.swa_bytes, 0u);

    // The global pool now covers 12 layers, so it must be markedly cheaper
    // than the all-global plan for the same context.
    auto all_global = plan_memory(dense_input());
    ASSERT_TRUE(all_global);
    EXPECT_LT(res.plan.kv.bytes, all_global.plan.kv.bytes)
        << "SWA sizing has to actually reduce the context-scaled part";
}

TEST(MemoryPlan, SwaSharedChunkIsChargedOncePerPool) {
    auto in = dense_input();
    in.features.n_swa_layers = 24;
    in.features.swa_live_tokens = 1024;
    auto base = plan_memory(in);
    ASSERT_TRUE(base) << base.failure.report();

    in.features.swa_shared_tokens = 1920;
    auto res = plan_memory(in);
    ASSERT_TRUE(res) << res.failure.report();
    const int bs = in.limits.kv_block_size;
    EXPECT_EQ(res.plan.kv.swa_blocks - base.plan.kv.swa_blocks, (1920 + bs - 1) / bs + 1)
        << "the shared chunk is one pool-wide term, not one per sequence slot";
}

TEST(MemoryPlan, SwaSizingIsIgnoredWhenTheLayerCountIsNonsensical) {
    auto in = dense_input();
    in.features.n_swa_layers = 999;  // more SWA layers than the model has
    in.features.swa_live_tokens = 1024;
    auto res = plan_memory(in);
    ASSERT_TRUE(res);
    EXPECT_EQ(res.plan.kv.swa_blocks, 0) << "a bad hint must degrade to the safe plan";
}

// ── Edges ─────────────────────────────────────────────────────────────

TEST(MemoryPlan, ZeroBudgetFailsCleanly) {
    auto in = dense_input();
    in.budget_bytes = 0;
    auto res = plan_memory(in);
    EXPECT_FALSE(res.ok);
    EXPECT_EQ(res.plan.kv.blocks, 0);
}

TEST(MemoryPlan, NoKvLayersIsNotADivideByZero) {
    auto in = dense_input();
    in.model.n_kv_layers = 0;
    in.limits.kv_block_bytes_per_layer = 0;
    in.limits.min_kv_tokens = 0;
    auto res = plan_memory(in);
    EXPECT_EQ(res.plan.kv.blocks, 0);
    EXPECT_EQ(res.plan.kv.bytes, 0u);
}

// ── Every FeatureSet field the plan reads must reach a line ───────────

TEST(MemoryPlan, EveryFeatureFieldReachesALine) {
    // plan_memory() reads 5 FeatureSet byte fields; only ssm_state_bytes was ever written
    // (shadow_plan_input), so the 256 MiB recurrent snapshot, spec staging and vision tower were
    // uncharged and taken after KV sizing (MEMORY.md D14). Distinct values rule out coincidence.
    auto in = dense_input();
    in.features.ssm_state_bytes = 101 * kMiB;
    in.features.recurrent_snapshot_bytes = 102 * kMiB;
    in.features.spec_decode_bytes = 104 * kMiB;
    in.features.vision_tower_bytes = 105 * kMiB;
    in.features.mtp_workspace_bytes = 106 * kMiB;

    auto res = plan_memory(in);
    ASSERT_TRUE(res) << res.failure.report();

    const auto lines = res.plan.lines();
    auto line_with = [&](size_t bytes) -> const PlanLine* {
        for (const auto& l : lines)
            if (l.bytes == bytes)
                return &l;
        return nullptr;
    };
    EXPECT_NE(line_with(101 * kMiB), nullptr) << "features.ssm_state_bytes";
    EXPECT_NE(line_with(102 * kMiB), nullptr) << "features.recurrent_snapshot_bytes";
    EXPECT_NE(line_with(104 * kMiB), nullptr) << "features.spec_decode_bytes";
    EXPECT_NE(line_with(105 * kMiB), nullptr) << "features.vision_tower_bytes";
    EXPECT_NE(line_with(106 * kMiB), nullptr) << "features.mtp_workspace_bytes";
}

// The MTP draft workspace (Qwen3.8-27B: 360 MiB) was taken after the plan with no row (#3038): KV
// was sized over it. Its row must exist by name and cost KV exactly its bytes.
TEST(MemoryPlan, MtpWorkspaceRowIsChargedBeforeKv) {
    auto in = dense_input();
    in.limits.max_batch_size = 64;
    in.limits.max_seq_len = 131072;  // residual-bound, not want-bound: the charge must show in blocks
    const auto without = plan_memory(in);
    ASSERT_TRUE(without) << without.failure.report();
    in.features.mtp_workspace_bytes = 360 * kMiB;
    const auto with = plan_memory(in);
    ASSERT_TRUE(with) << with.failure.report();

    const PlanLine* row = nullptr;
    const auto lines = with.plan.lines();  // by value: `row` must not outlive the vector
    for (const auto& l : lines)
        if (std::string(l.name) == "MTP draft workspace")
            row = &l;
    ASSERT_NE(row, nullptr) << "the MTP workspace lost its plan row";
    EXPECT_EQ(row->bytes, 360 * kMiB);

    const size_t per_block = in.limits.kv_block_bytes_per_layer * static_cast<size_t>(in.model.n_kv_layers);
    const size_t freed = without.plan.kv.bytes - with.plan.kv.bytes;
    EXPECT_GE(freed, 360 * kMiB);
    EXPECT_LT(freed, (360 * kMiB) + per_block) << "KV gave up more than the workspace costs";
    EXPECT_EQ(with.plan.total(), without.plan.total() - freed + (360 * kMiB));
}

TEST(MemoryPlan, MtpWorkspaceIsALeverWhenThePlanFails) {
    auto in = dense_input();
    in.budget_bytes = 10 * kGiB;  // under the fixed charges
    in.features.mtp_workspace_bytes = 360 * kMiB;
    const auto res = plan_memory(in);
    ASSERT_FALSE(res);
    bool named = false;
    for (const auto& l : res.failure.lines)
        named |= std::string(l.name) == "MTP draft workspace";
    EXPECT_TRUE(named) << res.failure.report();
}

TEST(MemoryPlan, TotalEqualsTheSumOfItsLines) {
    auto in = dense_input();
    in.features.ssm_state_bytes = 128 * kMiB;
    in.features.vision_tower_bytes = 1610 * kMiB;
    auto res = plan_memory(in);
    ASSERT_TRUE(res) << res.failure.report();

    size_t sum = 0;
    for (const auto& l : res.plan.lines())
        sum += l.bytes;
    EXPECT_EQ(sum, res.plan.total())
        << "criterion 6 is >=95% accounted; a plan that does not add up cannot get there";
}

// ── The SSM/GDN state byte formula, one copy ──────────────────────────

#include "memory/ssm_state_size.h"

namespace {

// Qwen3.8-27B-NVFP4 (Qwen3.8-27B-NVFP4-vllm export config.json): 64 layers, 48 linear_attention,
// linear_conv_kernel_dim 4, 48 value heads x128 -> ssm_inner_size 6144, key_head_dim 128 ->
// ssm_state_size, 16 key heads -> groups; conv_channels = 6144 + 2*16*128 = 10240.
SsmStateGeometry qwen38_gdn(QType h_dtype) {
    return SsmStateGeometry{/*n_ssm_layers=*/48,   /*conv_channels=*/10240, /*conv_kernel=*/4,
                            /*n_heads=*/48,        /*head_dim=*/128,        /*state_size=*/128,
                            h_dtype};
}

}  // namespace

TEST(SsmStatePool, PinsTheQwen38GeometryTheAllocatorTakes) {
    // vram_budget.cpp charged conv_channels*(conv_kernel-1)*4 unaligned; ssm_state.cpp allocated
    // align256(conv_channels*conv_kernel*4)+align256(h). 4968 MiB planned vs 5088 MiB taken at
    // 64 slots (MEMORY.md D14): short in the direction that oversubscribes the card.
    const auto g = qwen38_gdn(QType::F16);
    EXPECT_EQ(ssm_conv_bytes_per_layer(g), 10240ull * 4 * 4);          // already 256-aligned
    EXPECT_EQ(ssm_h_bytes_per_layer(g), 48ull * 128 * 128 * 2);        // already 256-aligned
    EXPECT_EQ(ssm_bytes_per_slot(g), 48ull * (163840 + 1572864));      // 79.5 MiB
    EXPECT_EQ(ssm_pool_bytes(g, 64, 0), 5088ull * kMiB);
    EXPECT_EQ(ssm_pool_bytes(g, 41, 0), 41ull * 79 * kMiB + 41 * kMiB / 2);

    // The retired charge, so a revert to it cannot pass unnoticed.
    const size_t old_charge = 48ull * 64 *
                              (10240ull * (4 - 1) * sizeof(float) + 48ull * 128 * 128 * 2);
    EXPECT_GT(ssm_pool_bytes(g, 64, 0), old_charge)
        << "the plan must never charge less than the allocator takes";

    // Reserved verify slots are priced with the pool, not on top of it.
    EXPECT_EQ(ssm_pool_bytes(g, 41, 3), ssm_pool_bytes(g, 44, 0));

    // F32 h state doubles the dominant term.
    EXPECT_EQ(ssm_h_bytes_per_layer(qwen38_gdn(QType::F32)), 2 * ssm_h_bytes_per_layer(g));
}

TEST(SsmStatePool, ExtraTailIsNeutralAtZeroAndAlignedOtherwise) {
    // Non-PLE models: extra_bytes_per_slot = 0 leaves the slot at the pre-tail 48 x 1736704 B.
    auto g = qwen38_gdn(QType::F16);
    ASSERT_EQ(g.extra_bytes_per_slot, 0u);
    EXPECT_EQ(ssm_bytes_per_slot(g), 83361792ull);
    EXPECT_EQ(ssm_pool_bytes(g, 64, 0), 5088ull * kMiB);
    // Qwen4Exp PLE conv rows: 9 rows x 4*2560 ch x FP16 = 184320 B (256-aligned), per slot.
    g.extra_bytes_per_slot = 9ull * 4 * 2560 * 2;
    EXPECT_EQ(ssm_bytes_per_slot(g), 83361792ull + 184320ull);
    EXPECT_EQ(ssm_pool_bytes(g, 32, 0), 32ull * (83361792ull + 184320ull));
    // An unaligned tail is charged at the next 256 B.
    g.extra_bytes_per_slot = 1;
    EXPECT_EQ(ssm_bytes_per_slot(g), 83361792ull + 256ull);
}

TEST(SsmStatePool, AFailedPoolIsFatalOnlyForModelsThatHaveRecurrentLayers) {
    // "Failed to init SSM state, continuing without it" served a hybrid whose GDN layers then
    // read a null slab: fluent garbage every request, one WARN at startup. Decision is pure and
    // pinned in the CPU lane even though the triggering allocation needs a device.
    EXPECT_TRUE(must_refuse_without_ssm_state(/*n_ssm_layers=*/48, /*pool_init_ok=*/false));
    EXPECT_FALSE(must_refuse_without_ssm_state(48, true)) << "a pool that came up is not a refusal";
    EXPECT_FALSE(must_refuse_without_ssm_state(0, false))
        << "a dense model has no recurrent layers and must not be refused";
    EXPECT_FALSE(must_refuse_without_ssm_state(0, true));
    EXPECT_TRUE(must_refuse_without_ssm_state(1, false)) << "one GDN layer is enough to corrupt";
}

TEST(SsmStatePool, FailureMessageNamesSlotsLayersFreeAndTheLever) {
    // `Failed to allocate SSM state pool (5335154688 bytes)` was the whole
    // message: no slot count, no free figure, no knob.
    const std::string m = ssm_pool_failure_message(ssm_pool_bytes(qwen38_gdn(QType::F16), 64, 0),
                                                  /*slots=*/64, /*reserved_slots=*/3,
                                                  /*n_ssm_layers=*/48, /*free_bytes=*/312 * kMiB);
    EXPECT_NE(m.find("5088 MiB"), std::string::npos) << m;
    EXPECT_NE(m.find("67 slots"), std::string::npos) << m;
    EXPECT_NE(m.find("64 live + 3 reserved"), std::string::npos) << m;
    EXPECT_NE(m.find("48 layers"), std::string::npos) << m;
    EXPECT_NE(m.find("312 MiB free"), std::string::npos) << m;
    EXPECT_NE(m.find("runtime.max_batch_size"), std::string::npos)
        << "a refusal without the lever is a stack trace with better grammar: " << m;
}

// ── A7 step 2b: the shadow plan run next to the live budget ───────────

#include "runtime/plan_shadow.h"

namespace {

// The measured dense reference point, expressed the way the engine sees it at
// budget time: weights and context are already spent, so what is left is the
// distributable residual.
ShadowPlanProbe dense_probe() {
    ShadowPlanProbe p;
    p.distributable_bytes = 22290 * kMiB;  // logged by the live pass on this config
    p.weight_cache_demand = 2158 * kMiB;
    p.ssm_state_bytes = 0;
    p.engine_persistent_bytes = 397 * kMiB;
    p.workspace_estimate_available = true;
    p.library_reserve_bytes = kLibraryReserveWddmBytes;  // the 1536 MiB these numbers were logged at
    p.n_kv_layers = 36;
    p.max_batch_size = 8;
    p.max_seq_len = 4096;
    p.kv_block_size = 16;
    p.min_kv_tokens = 16384;
    p.kv_block_bytes_per_layer = 16ull * 8 * 128 * 2 * 2;
    return p;
}

// The hybrid the ceiling line exists for: 48 GDN layers of per-slot recurrent
// state against 16 attention layers of paged KV (Qwen3.8-27B-NVFP4, block 16),
// after the #1958 clamp took the batch from 64 to 41 slots.
ShadowPlanProbe hybrid_probe() {
    ShadowPlanProbe p;
    p.distributable_bytes = 9760 * kMiB;
    p.weight_cache_demand = 1602 * kMiB;
    p.mandatory_cache_bytes = 1602 * kMiB;
    p.ssm_state_bytes = 41ull * 77 * kMiB + 26 * kMiB;  // 41 slots x 77.625 MiB
    p.engine_persistent_bytes = 949 * kMiB;
    p.workspace_estimate_available = true;
    p.library_reserve_bytes = 3900 * kMiB;
    p.n_kv_layers = 16;
    p.max_batch_size = 41;
    p.max_seq_len = 4096;
    p.kv_block_size = 16;
    p.min_kv_tokens = 4096;
    p.kv_block_bytes_per_layer = 16ull * 4 * 256 * 2 / 2 + 1024;  // NVFP4 + scales
    return p;
}

}  // namespace

// ── E1: the report states BOTH pool ceilings ──────────────────────────

TEST(MemoryPlan, KvSeqCeilingIsBlocksOverBlocksPerSeq) {
    // KV pool's ceiling in sequences (blocks/blocks_per_seq) is known but never reported. Hybrid
    // sizes state (fixed pre-charge per slot) and KV (residual) by different rules, so they can
    // disagree, and state ends up bought for slots KV cannot serve.
    const auto res = plan_memory(shadow_plan_input(hybrid_probe()));
    ASSERT_TRUE(res) << res.failure.report();
    ASSERT_GT(res.plan.kv.blocks_per_seq, 0);
    const int kv_seqs = res.plan.kv.blocks / res.plan.kv.blocks_per_seq;
    const int recurrent_seqs = hybrid_probe().max_batch_size;
    EXPECT_EQ(res.plan.kv.blocks_per_seq, 4096 / 16);
    // Either the batch fits both pools, or the ceiling line has to warn.
    const int fit = plan_fitting_batch(shadow_plan_input(hybrid_probe()),
                                       hybrid_probe().ssm_state_bytes / 41);
    EXPECT_TRUE(fit <= kv_seqs || kv_seqs < recurrent_seqs)
        << "a batch the plan accepts (" << fit << ") above the KV ceiling (" << kv_seqs
        << ") must be reported, not left to the first long request";
}

TEST(ShadowPlan, ReportStatesBothPoolCeilings) {
    const auto p = hybrid_probe();
    const auto res = plan_memory(shadow_plan_input(p));
    ASSERT_TRUE(res) << res.failure.report();
    const std::string r = shadow_plan_report(p, res, /*live_kv_blocks=*/896);

    const int kv_seqs = res.plan.kv.blocks / res.plan.kv.blocks_per_seq;
    EXPECT_NE(r.find("ceiling: recurrent 41 seqs"), std::string::npos)
        << "startup must REPORT the recurrent ceiling, not only the KV one:\n" << r;
    EXPECT_NE(r.find("KV " + std::to_string(kv_seqs) + " seqs at max_seq_len 4096"), std::string::npos) << r;
    EXPECT_NE(r.find("(256 blocks/seq)"), std::string::npos) << r;
    ASSERT_LT(kv_seqs, 41) << "fixture no longer reproduces the over-subscribed shape";
    EXPECT_NE(r.find("WARN"), std::string::npos)
        << "state paid for 41 slots the KV pool cannot serve at full context, silently:\n" << r;
}

TEST(ShadowPlan, NoCeilingWarningWhenBothPoolsServeTheBatch) {
    // Same hybrid, a batch both pools serve. The warning has to be a statement
    // about THIS configuration, not about hybrids.
    auto p = hybrid_probe();
    p.max_batch_size = 3;
    p.ssm_state_bytes = 3ull * 77 * kMiB + 2 * kMiB;
    const auto res = plan_memory(shadow_plan_input(p));
    ASSERT_TRUE(res) << res.failure.report();
    const std::string r = shadow_plan_report(p, res, /*live_kv_blocks=*/768);
    EXPECT_NE(r.find("ceiling: recurrent 3 seqs, KV 3 seqs"), std::string::npos) << r;
    EXPECT_EQ(r.find("WARN"), std::string::npos)
        << "a plan whose pools agree must not cry wolf:\n" << r;

    // A dense pool holding fewer full-context sequences than max_batch_size is
    // ordinary continuous batching: no per-slot pre-charge, nothing wasted.
    auto d = dense_probe();
    d.max_batch_size = 64;
    const auto dres = plan_memory(shadow_plan_input(d));
    ASSERT_TRUE(dres) << dres.failure.report();
    const std::string dr = shadow_plan_report(d, dres, /*live_kv_blocks=*/2048);
    EXPECT_NE(dr.find("ceiling: recurrent 64 seqs"), std::string::npos) << dr;
    EXPECT_EQ(dr.find("WARN"), std::string::npos) << "no state was bought per slot:\n" << dr;
}

// Admission capped under the engine batch (runtime.max_batch_size 1 at engine batch 2): the pool holds
// the admitted sequences, 256 blocks instead of 512, and the report names the cap.
TEST(ShadowPlan, CappedAdmissionSizesKvForTheAdmittedSequences) {
    auto p = hybrid_probe();
    p.max_batch_size = 2;
    p.ssm_state_bytes = 2ull * 77 * kMiB + 1 * kMiB;
    const auto full = plan_memory(shadow_plan_input(p));
    ASSERT_TRUE(full) << full.failure.report();
    EXPECT_EQ(full.plan.kv.blocks, 2 * 256);

    p.kv_seqs = 1;
    const auto res = plan_memory(shadow_plan_input(p));
    ASSERT_TRUE(res) << res.failure.report();
    EXPECT_EQ(res.plan.kv.blocks, 256);
    EXPECT_EQ(res.plan.kv.bytes * 2, full.plan.kv.bytes);
    const std::string r = shadow_plan_report(p, res, /*live_kv_blocks=*/256);
    EXPECT_NE(r.find("ceiling: recurrent 1 seqs, KV 1 seqs"), std::string::npos) << r;
    EXPECT_NE(r.find("admission 1 of engine batch 2"), std::string::npos) << r;
    EXPECT_EQ(r.find("WARN"), std::string::npos) << "the idle engine row is not an unserved slot:\n" << r;

    p.kv_seqs = 8;  // a cap above the batch changes nothing
    const auto over = plan_memory(shadow_plan_input(p));
    ASSERT_TRUE(over) << over.failure.report();
    EXPECT_EQ(over.plan.kv.blocks, 2 * 256);
    EXPECT_EQ(shadow_plan_report(p, over, 512).find("admission"), std::string::npos);
}

TEST(ShadowPlan, CeilingAtZeroKvSeqsNamesTheContextThatFits) {
    // A 131072-token max_seq_len against a pool of a few thousand blocks makes blocks_per_seq
    // exceed blocks, so M is 0. The pool still serves all N slots at a shorter context, and the
    // error must name that answer, not just the two knobs that could change it.
    auto p = hybrid_probe();
    p.max_seq_len = 131072;
    const auto res = plan_memory(shadow_plan_input(p));
    ASSERT_TRUE(res) << res.failure.report();
    ASSERT_GT(res.plan.kv.blocks, 0) << "fixture must still buy a pool, only a short one";
    ASSERT_GT(res.plan.kv.blocks_per_seq, res.plan.kv.blocks) << "this arm exists for M == 0";
    const int kv_seqs = res.plan.kv.blocks / res.plan.kv.blocks_per_seq;
    ASSERT_EQ(kv_seqs, 0);

    const int ctx_all = res.plan.kv.blocks * p.kv_block_size / p.max_batch_size;
    ASSERT_GT(ctx_all, 0);
    const std::string r = shadow_plan_report(p, res, /*live_kv_blocks=*/res.plan.kv.blocks);
    EXPECT_NE(r.find("all 41 seqs at <= " + std::to_string(ctx_all) + " tokens"), std::string::npos)
        << "the ceiling line must state what the pool DOES serve:\n" << r;
    EXPECT_NE(r.find("Set runtime.max_seq_len=" + std::to_string(ctx_all)), std::string::npos)
        << "a WARN that names a knob without a target is not actionable:\n" << r;
    // The whole WARN has to survive the emit buffer: its last words are the
    // second lever, so a truncation loses exactly the actionable half.
    EXPECT_NE(r.find("lower runtime.max_batch_size"), std::string::npos)
        << "the WARN was truncated by the emit buffer:\n" << r;
}

// #2365: a growable pool whose ceiling holds a full-length sequence is not a WARN: admission grows
// the pool there (Qwen3.8-27B default boot: plan 3192 blocks, ceiling 13599, 8192 per sequence).
TEST(ShadowPlan, GrowableCeilingServingOneSequenceIsANoteNotAWarn) {
    auto p = hybrid_probe();
    p.max_seq_len = 131072;
    const auto res = plan_memory(shadow_plan_input(p));
    ASSERT_TRUE(res) << res.failure.report();
    ASSERT_EQ(res.plan.kv.blocks / res.plan.kv.blocks_per_seq, 0);
    p.kv_growable_ceiling_blocks = res.plan.kv.blocks_per_seq + 16;
    const std::string r = shadow_plan_report(p, res, /*live_kv_blocks=*/p.kv_growable_ceiling_blocks);
    EXPECT_EQ(r.find("WARN"), std::string::npos) << r;
    EXPECT_NE(r.find("growable ceiling (" + std::to_string(p.kv_growable_ceiling_blocks) +
                     " blocks) serves 1"),
              std::string::npos)
        << r;
    p.kv_growable_ceiling_blocks = res.plan.kv.blocks_per_seq - 1;  // ceiling too short as well
    EXPECT_NE(shadow_plan_report(p, res, res.plan.kv.blocks).find("WARN"), std::string::npos);
}

// #2365: workspace bytes allocated before distributable is read are not charged a second time.
TEST(ShadowPlan, ResidentWorkspaceIsNotChargedAgain) {
    auto p = hybrid_probe();
    const auto full = plan_memory(shadow_plan_input(p));
    ASSERT_TRUE(full) << full.failure.report();
    p.engine_persistent_resident_bytes = p.engine_persistent_bytes;
    p.engine_persistent_bytes = 0;
    const auto split = plan_memory(shadow_plan_input(p));
    ASSERT_TRUE(split) << split.failure.report();
    EXPECT_GT(split.plan.kv.blocks, full.plan.kv.blocks);
    EXPECT_NE(shadow_plan_report(p, split, split.plan.kv.blocks).find("already resident, not charged again"),
              std::string::npos);
}

TEST(ShadowPlan, RejectedPlanReportsTheLivePoolNotApplied) {
    // #2347, Flash-Next: the plan rejected, the pool used the live pass's 8192 blocks, yet the
    // header said "APPLIED" and the ceiling read the rejected plan's 0 blocks: "all 1 seqs at
    // <= 0 tokens ... Set runtime.max_seq_len=0".
    auto p = hybrid_probe();
    p.max_seq_len = 131072;
    p.distributable_bytes = 1 * kMiB;
    const auto res = plan_memory(shadow_plan_input(p));
    ASSERT_FALSE(res) << "fixture must be rejected";
    const std::string r = shadow_plan_report(p, res, /*live_kv_blocks=*/8192);
    EXPECT_EQ(r.find("APPLIED"), std::string::npos) << r;
    EXPECT_NE(r.find("REJECTED: the pool uses the live pass's 8192 blocks"), std::string::npos) << r;
    const int ctx_all = 8192 * p.kv_block_size / p.max_batch_size;
    EXPECT_NE(r.find("all 41 seqs at <= " + std::to_string(ctx_all) + " tokens"), std::string::npos) << r;
    EXPECT_NE(r.find("(8192 blocks/seq)"), std::string::npos) << r;
    EXPECT_EQ(r.find("max_seq_len=0"), std::string::npos) << r;
    // The fixture charges the 3900 MiB constant, never a measurement (#2347).
    EXPECT_EQ(r.find("library reserve (measured)"), std::string::npos) << r;
    EXPECT_NE(r.find("library reserve (charged)"), std::string::npos) << r;
}

TEST(ShadowPlan, ChargesTheRecurrentSnapshotStoreAgainstTheKvPool) {
    // MEMORY.md D15: recurrent_snapshot_mb cudaMallocs AFTER the KV pool is sized; if the probe
    // field does not reach the plan, the pool is sized over those bytes unnoticed. Uses 64 MiB
    // instead of the 256 MiB default so both arms fit and compare pool size, not a rejection.
    const size_t snap = 64 * kMiB;
    auto base = hybrid_probe();
    base.distributable_bytes += snap;
    auto with = base;
    with.recurrent_snapshot_bytes = snap;
    const auto res_with = plan_memory(shadow_plan_input(with));
    ASSERT_TRUE(res_with) << res_with.failure.report();
    const auto res_without = plan_memory(shadow_plan_input(base));
    ASSERT_TRUE(res_without) << res_without.failure.report();

    // Its own line, carrying exactly the probe's bytes.
    // lines() returns by value: keep the vector alive past the loop or `line`
    // dangles (ASan heap-use-after-free at the EXPECT below).
    const auto lines = res_with.plan.lines();
    const PlanLine* line = nullptr;
    for (const auto& l : lines)
        if (l.tag == RegionTag::RecurrentSnapshots)
            line = &l;
    ASSERT_NE(line, nullptr) << "the snapshot store has no plan line";
    EXPECT_EQ(line->bytes, snap);

    // And it comes out of the KV residual, not out of nothing.
    EXPECT_LT(res_with.plan.kv.bytes, res_without.plan.kv.bytes)
        << "a charge that does not shrink the pool was not charged";
    EXPECT_EQ(res_without.plan.kv.bytes - res_with.plan.kv.bytes,
              static_cast<size_t>(res_without.plan.kv.blocks - res_with.plan.kv.blocks) *
                  with.kv_block_bytes_per_layer * static_cast<size_t>(with.n_kv_layers));

    const std::string r = shadow_plan_report(with, res_with, /*live_kv_blocks=*/0);
    EXPECT_NE(r.find("recurrent snapshots"), std::string::npos) << r;
    EXPECT_NE(r.find("server.recurrent_snapshot_mb"), std::string::npos) << r;
}

TEST(ShadowPlan, ARejectedPlanStillStatesTheCeilings) {
    // The rejected branch is exactly where the operator has to see which of the
    // two ceilings binds - the failure text names bytes, not sequences.
    auto p = hybrid_probe();
    p.distributable_bytes = 9683 * kMiB;  // 19 MiB short, the pre-clamp shape
    const auto res = plan_memory(shadow_plan_input(p));
    ASSERT_FALSE(res.ok);
    const std::string r = shadow_plan_report(p, res, /*live_kv_blocks=*/16);
    EXPECT_NE(r.find("plan REJECTS"), std::string::npos) << r;
    EXPECT_NE(r.find("ceiling: recurrent 41 seqs"), std::string::npos)
        << "a rejection without the ceilings leaves the operator guessing which pool to cut:\n"
        << r;
}

TEST(ShadowPlan, DoesNotChargeWeightsOrContextASecondTime) {
    // At budget time the weights and the CUDA context are already resident.
    // Charging them again would make the shadow plan reject configurations the
    // engine is happily running.
    const auto in = shadow_plan_input(dense_probe());
    EXPECT_EQ(in.model.weight_bytes, 0u);
    EXPECT_EQ(in.context_bytes, 0u);
    EXPECT_EQ(in.budget_bytes, dense_probe().distributable_bytes);
}

TEST(ShadowPlan, FeedsTheLivePassOwnDemandFigureSoThePoliciesAreComparable) {
    auto p = dense_probe();
    p.weight_cache_demand = 1234 * kMiB;
    const auto in = shadow_plan_input(p);
    EXPECT_EQ(in.model.weight_cache_bytes, 1234u * kMiB)
        << "the comparison is of allocation policy, not of demand estimation";
}

TEST(ShadowPlan, TheLibraryReserveIsWhatSeparatesItFromTheLivePass) {
    auto with = plan_memory(shadow_plan_input(dense_probe()));
    ASSERT_TRUE(with) << with.failure.report();

    auto p = dense_probe();
    p.library_reserve_bytes = 0;
    auto without = plan_memory(shadow_plan_input(p));
    ASSERT_TRUE(without);

    EXPECT_LE(with.plan.kv.blocks, without.plan.kv.blocks);
    EXPECT_LE(with.plan.total(), dense_probe().distributable_bytes);
}

TEST(ShadowPlan, ReportSaysWhatItDoesNotModel) {
    auto p = dense_probe();
    p.workspace_estimate_available = false;
    p.vision_tower_unmodelled = true;
    const auto res = plan_memory(shadow_plan_input(p));
    const std::string r = shadow_plan_report(p, res, /*live_kv_blocks=*/2048);

    // The report used to say "shadow plan … computed, NOT applied". It is
    // applied now — the KV block count it prints is the one the pool uses — so
    // the wording must not claim otherwise (AUDIT B69).
    EXPECT_NE(r.find("memory plan"), std::string::npos);
    EXPECT_NE(r.find("APPLIED"), std::string::npos);
    EXPECT_EQ(r.find("NOT applied"), std::string::npos)
        << "the report still describes itself as a shadow";
    EXPECT_NE(r.find("workspaces not modelled"), std::string::npos)
        << "a probe that hides its gaps is worse than no probe";
    // The note says the shadow plan does not model the tower — it no longer claims
    // the size is unknowable, because since F-12 the arena reserves it from a
    // pre-load probe. Match on what stayed true, not on the old reason.
    EXPECT_NE(r.find("vision tower not in the shadow plan"), std::string::npos);
    EXPECT_NE(r.find("forward scratch not modelled"), std::string::npos);
}

TEST(ShadowPlan, ReportShowsBothKvDecisions) {
    const auto p = dense_probe();
    const auto res = plan_memory(shadow_plan_input(p));
    ASSERT_TRUE(res);
    const std::string r = shadow_plan_report(p, res, /*live_kv_blocks=*/4096);
    EXPECT_NE(r.find("live pass 4096 blocks"), std::string::npos);
    EXPECT_NE(r.find("library reserve"), std::string::npos);
}

TEST(ShadowPlan, ReportsARejectionWithTheFullFailureText) {
    auto p = dense_probe();
    p.distributable_bytes = 6 * 1024 * kMiB;  // not enough for the floor
    const auto res = plan_memory(shadow_plan_input(p));
    ASSERT_FALSE(res.ok);
    const std::string r = shadow_plan_report(p, res, /*live_kv_blocks=*/16);
    EXPECT_NE(r.find("plan REJECTS"), std::string::npos);
    EXPECT_NE(r.find("Cannot fit"), std::string::npos)
        << "the operator needs the itemisation, not just the verdict";
}

// ── Per-block KV metadata (sparse decode key min/max, #2360) ──────────

#include "memory/kv_cache.h"
#include "runtime/vram_budget.h"

// The pool KVCache::enable_key_minmax allocates after the sizing is charged per block:
// the plan shrinks the block count instead of overcommitting by the metadata share.
TEST(MemoryPlan, KvMetadataIsChargedPerBlock) {
    auto in = dense_input();
    in.budget_bytes = 16 * kGiB;  // residual-bound pool, see KvShrinksToTheResidual...
    const auto bare = plan_memory(in);
    ASSERT_TRUE(bare) << bare.failure.report();

    in.limits.kv_meta_block_bytes_per_layer = KVCache::minmax_block_bytes(8, 128);
    const auto priced = plan_memory(in);
    ASSERT_TRUE(priced) << priced.failure.report();

    const size_t kv_layer = in.limits.kv_block_bytes_per_layer;
    const size_t meta_layer = in.limits.kv_meta_block_bytes_per_layer;
    EXPECT_LT(priced.plan.kv.blocks, bare.plan.kv.blocks);
    EXPECT_LE(static_cast<size_t>(priced.plan.kv.blocks) * (kv_layer + meta_layer),
              static_cast<size_t>(bare.plan.kv.blocks) * kv_layer + kv_layer + meta_layer);
    EXPECT_EQ(priced.plan.kv.meta_bytes,
              static_cast<size_t>(priced.plan.kv.blocks) * meta_layer * in.model.n_kv_layers);
    EXPECT_EQ(priced.plan.kv.bytes, kv_bytes_for(in, priced.plan.kv.blocks));
    EXPECT_LE(priced.plan.total(), in.budget_bytes);
    size_t sum = 0;
    for (const auto& l : priced.plan.lines())
        sum += l.bytes;
    EXPECT_EQ(sum, priced.plan.total());
    EXPECT_EQ(bare.plan.kv.meta_bytes, 0u);
}

// Qwen3.8-27B NVFP4 KV (block 32, 4 KV heads, head_dim 256): 4096 B metadata vs 36864 B K+V.
TEST(MemoryPlan, SparseMinmaxRuleCoversEveryDtypeTheGateAdmits) {
    EXPECT_EQ(KVCache::minmax_block_bytes(4, 256), 4096u);
    EXPECT_EQ(kv_block_bytes_per_layer(QType::NVFP4, 32, 4, 256), 36864u);
    for (QType t : {QType::F16, QType::FP8_E4M3, QType::NVFP4})
        EXPECT_EQ(sparse_minmax_refusal(t, false, false), nullptr);
    for (QType t : {QType::INT8, QType::INT4, QType::MXFP4_KV})
        EXPECT_NE(sparse_minmax_refusal(t, false, false), nullptr);
    EXPECT_NE(sparse_minmax_refusal(QType::NVFP4, true, false), nullptr);
    EXPECT_NE(sparse_minmax_refusal(QType::NVFP4, false, true), nullptr);
}

// ── MTP draft workspace: the probe carries it into the plan and the report ──

#include "compute/mtp_workspace_bytes.h"
#include "compute/mtp_forward.h"  // mtp_body_nvfp4_bytes

TEST(ShadowPlan, MtpWorkspaceReachesThePlanAndTheReport) {
    auto p = dense_probe();
    p.max_batch_size = 64;
    p.max_seq_len = 32768;  // residual-bound with the optional caches granted whole
    const auto without = plan_memory(shadow_plan_input(p));
    p.mtp_workspace_bytes = 360 * kMiB;
    const auto with = plan_memory(shadow_plan_input(p));
    ASSERT_TRUE(without);
    ASSERT_TRUE(with);
    EXPECT_LT(with.plan.kv.blocks, without.plan.kv.blocks) << "KV still sized over the MTP workspace";
    const std::string r = shadow_plan_report(p, with, /*live_kv_blocks=*/4096);
    EXPECT_NE(r.find("MTP draft workspace"), std::string::npos) << r;
}

// Qwen3.8-27B-NVFP4 head (H 5120, vocab 248320, 24/4 heads x 256, SwiGLU 17408), server defaults:
// 4 head KV ring slots x 16384 rows, carry 256 rows. KV 256 MiB + feed 56 MiB + carry 10 MiB + small.
static MtpWorkspaceShape qwen38_27b_head() {
    MtpWorkspaceShape s;
    s.hidden_dim = 5120;
    s.vocab_size = 248320;
    s.shared_d_ff = 17408;
    s.num_heads = 24;
    s.num_kv_heads = 4;
    s.head_dim = 256;
    s.max_seq_len = 16384;
    s.n_kv_slots = 4;
    s.carry_rows = 256;
    return s;
}

TEST(MtpWorkspaceBytes, Qwen38HeadAtServerDefaults) {
    const auto s = qwen38_27b_head();
    EXPECT_EQ(mtp_workspace_bytes(s), 363543176u);  // 2 MiB page rounding included; scan partials 8 MiB
    EXPECT_EQ(mtp_alloc_footprint(size_t{1} << 20), size_t{1} << 20);
    EXPECT_EQ(mtp_alloc_footprint(2621440), size_t{4} << 20);
    auto no_kv = s;
    no_kv.max_seq_len = 0;  // also drops the batched feed and the carry that needs it
    EXPECT_EQ(mtp_workspace_bytes(s) - mtp_workspace_bytes(no_kv),
              268435456u + 74448896u + 15360u + 10485760u);
    auto prenorm = s;
    prenorm.prenorm_rows = 4096;
    EXPECT_EQ(mtp_workspace_bytes(prenorm) - mtp_workspace_bytes(s), 4096u * 5120 * 2);
    auto hc = prenorm;
    hc.hc_count = 4;  // Qwen4Exp layout: no carry, no prenorm scratch
    hc.hc_lowrank = 0;
    EXPECT_EQ(mtp_workspace_bytes(hc), mtp_workspace_bytes(s) - 10485760u);
}

// The NVFP4 body copy (packed nibbles + E4M3 micro-scales) and its small-M scratch, priced with the head
// before the weights are on the device.
TEST(MtpWorkspaceBytes, BodyNvfp4CopyIsPricedForADenseHead) {
    auto w = [](int64_t rows, int64_t k) {
        const int64_t shape[2] = {rows, k};
        return Tensor(nullptr, QType::BF16, 2, shape, false);
    };
    MtpHead head;
    head.fc = w(5120, 10240);
    head.q_proj = w(12288, 5120);
    head.k_proj = w(1024, 5120);
    head.v_proj = w(1024, 5120);
    head.o_proj = w(5120, 6144);
    head.shared_expert_gate_proj = w(17408, 5120);
    head.shared_expert_up_proj = w(17408, 5120);
    head.shared_expert_down_proj = w(5120, 17408);
    EXPECT_EQ(mtp_body_nvfp4_bytes(head), 238878976u);
    EXPECT_EQ(mtp_body_nvfp4_ws_bytes(head), 6684672u);
    const auto s = qwen38_27b_head();
    auto nv = s;
    nv.body_nvfp4_bytes = mtp_body_nvfp4_bytes(head);
    nv.body_nvfp4_ws_bytes = mtp_body_nvfp4_ws_bytes(head);
    EXPECT_EQ(mtp_workspace_bytes(nv) - mtp_workspace_bytes(s), 247463936u);
    auto moe = head;
    moe.router = w(256, 5120);
    EXPECT_EQ(mtp_body_nvfp4_bytes(moe), 0u) << "an MoE head keeps its FP16 body";
    EXPECT_EQ(mtp_body_nvfp4_ws_bytes(moe), 0u);
    auto odd = head;
    odd.o_proj = w(5120, 6000);
    EXPECT_EQ(mtp_body_nvfp4_bytes(odd), 0u) << "K % 128 != 0 has no small-M NVFP4 GEMM";
}

// Context first, as vLLM auto-fits max_model_len: an auto batch whose per-slot state keeps one max_seq_len
// sequence out of the pool takes 8 slots, whatever count the plan would hold (Qwen4-35B-A3B, 32 GB: 1..25).
TEST(LongContextAutoBatch, EightSlotsUnlessTheCapOrTheStateAllowFewer) {
    EXPECT_EQ(long_context_auto_batch(32, 32), 8) << "the state plan holds all slots: still 8";
    EXPECT_EQ(long_context_auto_batch(25, 32), 8);
    EXPECT_EQ(long_context_auto_batch(1, 32), 1) << "the state plan holds only 1";
    EXPECT_EQ(long_context_auto_batch(32, 2), 2) << "the cap bounds it";
    EXPECT_EQ(long_context_auto_batch(3, 32), 3) << "the state plan holds 3";
    EXPECT_EQ(long_context_auto_batch(0, 32), 0) << "no slot's state fits stays nothing";
}
