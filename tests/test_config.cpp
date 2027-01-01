#include <gtest/gtest.h>
#include "runtime/auto_context_plan.h"
#include "exec/expert_regrow_plan.h"
#include "runtime/config.h"
#include "core/dispatch_policy.h"
#include "core/dispatch_policy_fwd.h"
#include "runtime/model_source_bytes.h"
#include "core/process_diag.h"
#include "model/model_arch.h"
#include "runtime/engine_config.h"
#include "runtime/resolver_estimates.h"
#include "model/model_config.h"
#include "model/model_profile.h"
#include "runtime/process_diag_install.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <utility>

namespace imp {
namespace {

// Helper to write a temporary config file and clean it up.
struct TempFile {
    std::string path;
    explicit TempFile(const std::string& body) {
        path = "/tmp/imp_test_config_" + std::to_string(::getpid()) + ".conf";
        std::ofstream ofs(path);
        ofs << body;
    }
    ~TempFile() { std::remove(path.c_str()); }
};

// Apply overrides and fail if any of them bound to nothing — the contract the
// tool mains enforce. Going through this helper means a typo in a test is a red
// test rather than an assertion that quietly stops testing anything.
void set_(RuntimeConfig& cfg, const std::vector<std::string>& kvs) {
    const std::vector<std::string> rejected = cfg.apply_overrides(kvs);
    ASSERT_TRUE(rejected.empty()) << "unbound override: " << rejected.front();
}

TEST(RuntimeConfigTest, DefaultsAreSane) {
    RuntimeConfig cfg;
    EXPECT_FALSE(cfg.runtime.deterministic_gemm);
    EXPECT_EQ(cfg.runtime.cuda_graphs, "auto");
    EXPECT_TRUE(cfg.runtime.warmup);  // default ON: greedy request-order independence (docs/DETERMINISM.md)
    EXPECT_EQ(cfg.kv_cache->dtype, "auto");
    EXPECT_EQ(cfg.kv_cache->swa_sizing, "auto");
    EXPECT_EQ(cfg.kv_cache->swa_sizing_mode(), SwaSizingMode::Auto);
    EXPECT_EQ(cfg.moe->reserve_mib, 0);
    EXPECT_FALSE(cfg.gdn->ref_kernel);
}

// kv_cache.block_size: the operator surface AUDIT_ARCH_2026 B-5 found missing.
// 0 = auto stays the default; the value binds through --set like every key.
TEST(RuntimeConfigTest, KvBlockSizeBindsAndDefaultsToAuto) {
    RuntimeConfig cfg;
    EXPECT_EQ(cfg.kv_cache->block_size, 0);
    set_(cfg, {"kv_cache.block_size=32"});
    EXPECT_EQ(cfg.kv_cache->block_size, 32);
}

// AUDIT_ARCH_2026 A2-9: the LM-head bisect key lives under diagnostics.*; the old
// generation.* spelling is unknown and --set rejects it.
TEST(RuntimeConfigTest, LmDequantBisectBindsUnderDiagnosticsOnly) {
    RuntimeConfig cfg;
    EXPECT_FALSE(cfg.diagnostics->lm_dequant_fp16);
    set_(cfg, {"diagnostics.lm_dequant_fp16=true"});
    EXPECT_TRUE(cfg.diagnostics->lm_dequant_fp16);
    EXPECT_EQ(cfg.apply_overrides({"generation.lm_dequant_fp16=true"}).size(), 1u);
}

// kv_cache.swa_sizing tri-state: "auto"/"on"/"off" plus legacy bool literals
// (the key was a bool until 2026-07-24 — existing imp.conf files keep parsing).
TEST(RuntimeConfigTest, SwaSizingTriState) {
    RuntimeConfig cfg;
    set_(cfg, {"kv_cache.swa_sizing=on"});
    EXPECT_EQ(cfg.kv_cache->swa_sizing_mode(), SwaSizingMode::On);
    set_(cfg, {"kv_cache.swa_sizing=off"});
    EXPECT_EQ(cfg.kv_cache->swa_sizing_mode(), SwaSizingMode::Off);
    set_(cfg, {"kv_cache.swa_sizing=auto"});
    EXPECT_EQ(cfg.kv_cache->swa_sizing_mode(), SwaSizingMode::Auto);
    // Legacy bool spellings map to On/Off.
    set_(cfg, {"kv_cache.swa_sizing=true"});
    EXPECT_EQ(cfg.kv_cache->swa_sizing_mode(), SwaSizingMode::On);
    set_(cfg, {"kv_cache.swa_sizing=false"});
    EXPECT_EQ(cfg.kv_cache->swa_sizing_mode(), SwaSizingMode::Off);
    // An unknown value is refused and the previous one (off) stays.
    EXPECT_EQ(cfg.apply_overrides({"kv_cache.swa_sizing=banana"}).size(), 1u);
    EXPECT_EQ(cfg.kv_cache->swa_sizing_mode(), SwaSizingMode::Off);
    // SWA snapshot budget: off by default, plain int binder.
    EXPECT_EQ(RuntimeConfig{}.kv_cache->swa_snapshot_mb, 0);
    set_(cfg, {"kv_cache.swa_snapshot_mb=512"});
    EXPECT_EQ(cfg.kv_cache->swa_snapshot_mb, 512);
}

// An unset kv_cache.swa_snapshot_mb takes the arch default only where it matters: prefix caching on.
TEST(RuntimeConfigTest, SwaSnapshotAutoFollowsTheArchDefault) {
    using imp::cfg::swa_snapshot_auto_mb;
    EXPECT_EQ(swa_snapshot_auto_mb(/*key_set=*/false, /*prefix_caching=*/true, 256), 256);
    EXPECT_EQ(swa_snapshot_auto_mb(true, true, 256), 0) << "an operator value, 0 included, stands";
    EXPECT_EQ(swa_snapshot_auto_mb(false, false, 256), 0)
        << "no prefix caching: SWA sizing needs no snapshots";
    EXPECT_EQ(swa_snapshot_auto_mb(false, true, 512, /*dense_drafter=*/true), 0) << "full KV for the verify";
    EXPECT_EQ(swa_snapshot_auto_mb(false, true, 0), 0) << "an arch without a default keeps the key at 0";
    RuntimeConfig cfg;
    EXPECT_FALSE(cfg.was_set("kv_cache.swa_snapshot_mb"));
    set_(cfg, {"kv_cache.swa_snapshot_mb=0"});
    EXPECT_TRUE(cfg.was_set("kv_cache.swa_snapshot_mb"));
}

// max_seq_len auto on a native-NVFP4 checkpoint holds back the shards on disk, not a larger shape estimate.
TEST(RuntimeConfigTest, Nvfp4WeightReserveTakesTheSmallerOfDiskAndEstimate) {
    constexpr size_t kGb = 1000ULL * 1000 * 1000;
    EXPECT_EQ(imp::nvfp4_weight_reserve_bytes(268 * kGb / 10, 0, 233 * kGb / 10), 233 * kGb / 10) << "Flint";
    EXPECT_EQ(imp::nvfp4_weight_reserve_bytes(20 * kGb, 0, 21 * kGb), 20 * kGb)
        << "a checkpoint with a tower that does not load keeps the estimate";
    EXPECT_EQ(imp::nvfp4_weight_reserve_bytes(20 * kGb, 0, 0), 20 * kGb) << "size unknown";
    EXPECT_EQ(imp::nvfp4_weight_reserve_bytes(9 * kGb, 12, 80 * kGb), 9 * kGb);
    EXPECT_EQ(imp::nvfp4_weight_reserve_bytes(90 * kGb, 12, 80 * kGb), 90 * kGb)
        << "host experts: the estimate already left them out, the disk size does not";
}

// A block of context costs only the layers that grow: Flint 49 KV layers, 35 windowed.
TEST(RuntimeConfigTest, KvPoolBlockCostCountsOnlyGrowingLayers) {
    using imp::cfg::kv_pool_block_bytes;
    using imp::cfg::kv_pool_swa_fixed_bytes;
    constexpr size_t kLayerBlock = 32768;  // 16 tokens x 4 KV heads x 128 x (K + V) x 2 bytes
    EXPECT_EQ(kv_pool_block_bytes(49, 35, /*swa_active=*/false, kLayerBlock), 49u * kLayerBlock);
    EXPECT_EQ(kv_pool_block_bytes(49, 35, true, kLayerBlock), 14u * kLayerBlock);
    EXPECT_EQ(kv_pool_block_bytes(49, 49, true, kLayerBlock), 0u) << "every layer windowed: nothing grows";
    EXPECT_EQ(kv_pool_block_bytes(49, 0, true, kLayerBlock), 49u * kLayerBlock);
    EXPECT_EQ(kv_pool_swa_fixed_bytes(35, true, 168, kLayerBlock), 35u * 168u * kLayerBlock);  // 183.8 MiB
    EXPECT_EQ(kv_pool_swa_fixed_bytes(35, false, 168, kLayerBlock), 0u);
    EXPECT_EQ(kv_pool_swa_fixed_bytes(35, true, 0, kLayerBlock), 0u);
}

// One gate for the max_seq_len resolver and init_kv_cache: auto + prefix caching + a snapshot
// budget sizes SWA, so the resolver must exclude windowed layers too (Gemma-4: 15254 tokens).
TEST(RuntimeConfigTest, SwaSizingWantedCoversSnapshotBudget) {
    RuntimeConfig cfg;
    EXPECT_TRUE(cfg.kv_cache->swa_sizing_wanted(false));
    EXPECT_FALSE(cfg.kv_cache->swa_sizing_wanted(true));
    set_(cfg, {"kv_cache.swa_snapshot_mb=512"});
    EXPECT_TRUE(cfg.kv_cache->swa_sizing_wanted(true));
    set_(cfg, {"kv_cache.swa_sizing=off"});
    EXPECT_FALSE(cfg.kv_cache->swa_sizing_wanted(false));
    set_(cfg, {"kv_cache.swa_sizing=on", "kv_cache.swa_snapshot_mb=0"});
    EXPECT_TRUE(cfg.kv_cache->swa_sizing_wanted(true));
}

// The long-context FP8-KV quality gate (kv_cache.dtype=auto): only arch families
// empirically verified safe honor the model author's kv_cache_quant_algo=FP8 hint
// by default. Keep this allowlist conservative — see model.cpp for the evidence.
TEST(RuntimeConfigTest, KvFp8HintDefaultSafeAllowlist) {
    EXPECT_TRUE(kv_fp8_hint_default_safe(ModelArch::QWEN3));
    EXPECT_TRUE(kv_fp8_hint_default_safe(ModelArch::QWEN3_MOE));
    // LLAMA: verified via Phi-4-reasoning-plus-NVFP4 (+0.25% PPL, PR #749).
    EXPECT_TRUE(kv_fp8_hint_default_safe(ModelArch::LLAMA));
    // NEMOTRON_H_MOE: verified via Nemotron-3-Nano-30B — FP8 vs FP16 mean PPL
    // ~0.00% over a 26.5k-token corpus, 5 runs each (the 2026-06-23 single A/B
    // was run-to-run noise on this MoE+Mamba2 hybrid).
    EXPECT_TRUE(kv_fp8_hint_default_safe(ModelArch::NEMOTRON_H_MOE));
    // Not yet verified on this box → must stay FP16 by default. GEMMA4 baseline
    // PPL broken on the gate corpus; QWEN36_MOE quality fine but no hint declared.
    EXPECT_FALSE(kv_fp8_hint_default_safe(ModelArch::GEMMA4));
    EXPECT_FALSE(kv_fp8_hint_default_safe(ModelArch::QWEN35));
    EXPECT_FALSE(kv_fp8_hint_default_safe(ModelArch::QWEN36_MOE));
    EXPECT_FALSE(kv_fp8_hint_default_safe(ModelArch::QWEN4_EXP));  // unmeasured
    EXPECT_FALSE(kv_fp8_hint_default_safe(ModelArch::GENERIC));
}

// NVFP4-KV capacity gate (kv_cache.dtype=auto): a deliberate trade of ~0.3% PPL for 2.7x
// context, since on a GDN hybrid only the attention layers hold a KV cache that bounds
// max_seq_len. Measured on Qwen3.8-27B-NVFP4 (+0.29..0.35%) and Qwen3.5-4B mxfp4
// (+0.15..0.18%), alternating arms; see model.cpp.
TEST(RuntimeConfigTest, KvNvfp4DefaultSafeAllowlist) {
    EXPECT_TRUE(kv_nvfp4_default_safe(ModelArch::QWEN35));
    // Qwen3.6-35B-A3B-NVFP4: 6.7939 -> 6.7998 PPL (45k, deterministic), ceiling 3.2x (#2415).
    EXPECT_TRUE(kv_nvfp4_default_safe(ModelArch::QWEN36_MOE));
    // Qwen3.8-Flash-Next-NVFP4: 4.4999 -> 4.5123 PPL (45k, deterministic), pool 95024 -> 262144.
    EXPECT_TRUE(kv_nvfp4_default_safe(ModelArch::QWEN4_EXP));
    EXPECT_FALSE(kv_nvfp4_default_safe(ModelArch::QWEN3_NEXT));  // ceiling only +12 %
    EXPECT_FALSE(kv_nvfp4_default_safe(ModelArch::QWEN35_MOE));  // unmeasured
    // Families the FP8 lists already serve must not be flipped by this gate.
    EXPECT_FALSE(kv_nvfp4_default_safe(ModelArch::QWEN3));
    EXPECT_FALSE(kv_nvfp4_default_safe(ModelArch::QWEN3_MOE));
    EXPECT_FALSE(kv_nvfp4_default_safe(ModelArch::LLAMA));
    EXPECT_FALSE(kv_nvfp4_default_safe(ModelArch::NEMOTRON_H_MOE));
    // GPT_OSS carries learned attention sinks; a quantised KV drops the sink
    // term, and the resolver's sink fallback is the backstop — this gate must
    // not walk into it in the first place.
    EXPECT_FALSE(kv_nvfp4_default_safe(ModelArch::GPT_OSS));
    EXPECT_FALSE(kv_nvfp4_default_safe(ModelArch::GEMMA4));
    EXPECT_FALSE(kv_nvfp4_default_safe(ModelArch::GENERIC));
}

// QWEN4_EXP serves its model window (Qwen4-35B-A3B: 1048576); the NIAH-gated families 262144, the rest
// 131072.
TEST(RuntimeConfigTest, AutoMaxSeqLenCapPerFamily) {
    EXPECT_EQ(auto_max_seq_len_cap(ModelArch::QWEN4_EXP), kModelWindowAutoCap);
    EXPECT_EQ(resolve_auto_max_seq_len(1048576, 2000000, kModelWindowAutoCap), 1048576);
    EXPECT_EQ(resolve_auto_max_seq_len(262144, 2000000, kModelWindowAutoCap), 262144) << "Flash-Next window";
    EXPECT_EQ(auto_max_seq_len_cap(ModelArch::QWEN35), kLongContextAutoCap);
    EXPECT_EQ(auto_max_seq_len_cap(ModelArch::QWEN3_MOE), kLongContextAutoCap);
    EXPECT_EQ(auto_max_seq_len_cap(ModelArch::NEMOTRON_H_MOE), kLongContextAutoCap);
    EXPECT_EQ(auto_max_seq_len_cap(ModelArch::QWEN3), kLongContextAutoCap);
    EXPECT_EQ(auto_max_seq_len_cap(ModelArch::MUSE_GLIMMER), kLongContextAutoCap);
    EXPECT_EQ(auto_max_seq_len_cap(ModelArch::FLINT), 0);   // NIAH 0/3 at 235447 tokens
    EXPECT_EQ(auto_max_seq_len_cap(ModelArch::GEMMA4), 0);  // untested past 131072
    EXPECT_EQ(auto_max_seq_len_cap(ModelArch::QWEN36_MOE), 0);
}

// Same model on three cards: the family ceiling binds on a big card, VRAM on a small one.
// vram_cap 441261 = Qwen3.8-27B NVFP4 KV on the RTX 5090 (log of 2026-11-30).
TEST(RuntimeConfigTest, AutoMaxSeqLenPerCard) {
    const int qwen38 = auto_max_seq_len_cap(ModelArch::QWEN35);
    EXPECT_EQ(resolve_auto_max_seq_len(262144, 441261, qwen38), 262144);  // 32 GB and up
    EXPECT_EQ(resolve_auto_max_seq_len(262144, 441261, 0), 131072);       // family not lifted
    EXPECT_EQ(resolve_auto_max_seq_len(262144, 57000, qwen38), 57000);    // small card: VRAM binds
    EXPECT_EQ(resolve_auto_max_seq_len(262144, 0, qwen38), 4096);         // floor
    EXPECT_EQ(resolve_auto_max_seq_len(40960, 441261, qwen38), 40960);    // declared context binds
    EXPECT_EQ(auto_max_seq_len_cap(ModelArch::GENERIC), 0);
}

// Qwen4-35B-A3B-NVFP4 (1048576 declared), planned for three cards. RTX 5090 inputs from its log of
// 2026-12-04: 29926 MiB free at install, 6738 MiB weights + decode caches, 17280 MiB host experts (40 layers
// x 768 slots x 0.5625 MiB), NVFP4 KV 5120 + 640 B/token. 48 / 96 GB: 46000 / 94000 MiB free, experts
// resident. The init clamp then cuts to what one sequence reaches: 401824 tokens measured on the 5090 (NIAH
// 3/3).
TEST(RuntimeConfigTest, AutoContextQwen4PerCard) {
    constexpr size_t kMiB = 1ULL << 20;
    constexpr size_t kExperts = 17280 * kMiB, kDense = 6738 * kMiB, kKvTok = 5120 + 640;
    // Chunked prefill gathers to FP16 K and V beside the pool. Whole context: 2048 B/token plus one 64 MiB
    // step per plane, 0 for FP16 KV. Windowed (fa2_kv_window.h): 57344 window + 2048 chunk rows in one
    // 64 MiB step per plane plus the f32-bound FA2 state, 2048 rows x 16 heads x 1056 B, at any context.
    const KvGatherCharge whole = kv_gather_charge(QType::NVFP4, 16, 2, 256, false, 2048, 16);
    EXPECT_EQ(whole.per_block, 32768u);
    EXPECT_EQ(whole.keep_bytes, 128 * kMiB);
    EXPECT_EQ(kv_gather_charge(QType::F16, 16, 2, 256, false, 2048, 16).per_block, 0u);
    const KvGatherCharge windowed = kv_gather_charge(QType::NVFP4, 16, 2, 256, true, 2048, 16);
    EXPECT_EQ(windowed.per_block, 0u);
    EXPECT_EQ(windowed.keep_bytes, (128 * kMiB) + (size_t{2048} * 16 * 1056));
    // One 1048576-token sequence: 5760 MiB of pool + 2048 MiB of gather. On the 5090 the full-coverage
    // cache leaves 25114 x (92160 + 32768) B = 2992 MiB for both: 401824 tokens.
    EXPECT_EQ(size_t{1048576} * (kKvTok + 2048) / kMiB, 7808u);
    EXPECT_EQ(size_t{25114} * (92160 + 32768) / kMiB, 2992u);
    const auto card = [&](size_t free_mib, bool host_experts) {
        const size_t reserved = kDense + (host_experts ? 0 : kExperts);
        return plan_auto_context({.free_for_kv = free_mib * kMiB - reserved,
                                  .expert_full_bytes = host_experts ? kExperts : 0,
                                  .expert_share_pct = 55,  // kExpertCacheAutoPctHostResident
                                  .kv_bytes_per_token = kKvTok,
                                  .kv_use = 0.75,
                                  .model_ctx = 1048576,
                                  .arch_cap = auto_max_seq_len_cap(ModelArch::QWEN4_EXP)});
    };
    // 32 GB: the full-coverage cache first (768 slots/layer), the KV room left plans 806638 tokens.
    const AutoContextPlan rtx5090 = card(29926, true);
    EXPECT_TRUE(rtx5090.expert_cache_full);
    EXPECT_EQ(rtx5090.expert_cache_bytes * 2 / (45 * kMiB), 768u);  // slots/layer: 40 x 0.5625 MiB each
    EXPECT_EQ(rtx5090.max_seq_len, 806638);
    EXPECT_EQ(rtx5090.kv_room_bytes, 5908 * kMiB);
    // Before: 55 % share, 5120 B/token and the 262144 family ceiling.
    EXPECT_EQ(resolve_auto_max_seq_len(1048576, 1602758, kLongContextAutoCap), 262144);
    // 48 / 96 GB: experts resident, the model window binds (KV room 3001275 / 9554545 tokens).
    const AutoContextPlan pro48 = card(46000, false);
    EXPECT_EQ(pro48.max_seq_len, 1048576);
    EXPECT_EQ(pro48.max_by_vram, 3001275);
    EXPECT_EQ(pro48.expert_cache_bytes, 0u);
    const AutoContextPlan pro96 = card(94000, false);
    EXPECT_EQ(pro96.max_seq_len, 1048576);
    // Both hold one 1048576-token sequence with its gather: 21982 / 69982 MiB of room for 7808.
    EXPECT_GT(pro48.kv_room_bytes, 7808 * kMiB);
    EXPECT_GT(pro96.kv_room_bytes, 7808 * kMiB);
    // 32 GB with the experts on the host and less room: the cache yields down to the 262144 floor, not below.
    const AutoContextPlan tight = card(25000, true);
    EXPECT_FALSE(tight.expert_cache_full);
    EXPECT_EQ(tight.max_seq_len, kExpertCacheContextFloor);
    EXPECT_LT(tight.expert_cache_bytes, kExperts);
}

// Families capped at <= kExpertCacheContextFloor resolve exactly as under the 55 % expert share (sweep over
// room, model window and full-coverage cache bytes; a cache under its share differs and is not swept).
// Expert-cache regrow, Qwen4-35B-A3B + MTP head (768 slots/layer x 40 x 0.5625 MiB = 17280 MiB): 754 slots
// (14 short = 315 MiB) reach full coverage from the 640 MiB tail margin above the 896 MiB library reserve.
TEST(RuntimeConfigTest, ExpertRegrowTakesTheTailMarginForFullCoverage) {
    constexpr size_t kMiB = 1ULL << 20;
    constexpr size_t kFull = 17280 * kMiB, kSlot40 = 45 * kMiB / 2, kReserve = 896 * kMiB;
    const size_t at754 = 754 * kSlot40;
    EXPECT_EQ(expert_regrow_target(at754 - (100 * kMiB), 100 * kMiB, kFull, true, kReserve), kFull);
    // The margin edge: 640 MiB short is taken, one MiB more is not.
    EXPECT_EQ(expert_regrow_target(kFull - (640 * kMiB), 0, kFull, true, kReserve), kFull);
    EXPECT_EQ(expert_regrow_target(kFull - (641 * kMiB), 0, kFull, true, kReserve), kFull - (641 * kMiB));
    // No measured slack (freed weights only): never past budget + grow.
    EXPECT_EQ(expert_regrow_target(at754, 0, kFull, false, kReserve), at754);
    // A library reserve at the tail leaves no margin; grow past full is capped.
    EXPECT_EQ(expert_regrow_target(at754, 0, kFull, true, kExpertRegrowTail), at754);
    EXPECT_EQ(expert_regrow_target(kFull, 4096 * kMiB, kFull, true, kReserve), kFull);
}

// Kimi-Linear, 168 KiB of KV per token: the context floor is an eighth of the room, not 262144 tokens.
TEST(RuntimeConfigTest, DearKvLowersTheExpertCacheContextFloor) {
    constexpr size_t kGiB = 1ULL << 30;
    EXPECT_EQ(expert_context_floor(24 * kGiB, 5760), kExpertCacheContextFloor);
    EXPECT_EQ(expert_context_floor(24 * kGiB, 172032), 18724);
    EXPECT_EQ(expert_context_floor(8 * kGiB, 172032), 16384);
}

TEST(RuntimeConfigTest, AutoContextCappedFamiliesUnchanged) {
    constexpr size_t kMiB = 1ULL << 20, kKvTok = 5760;
    for (const int cap : {0, kLongContextAutoCap})
        for (const int model : {40960, 262144, 1048576})
            for (const size_t full_mib : {size_t{0}, size_t{9000}, size_t{17280}, size_t{56000}})
                for (size_t room_mib = 0; room_mib <= 90000; room_mib += 250) {
                    const size_t room = room_mib * kMiB;
                    const size_t old_room = full_mib > 0 ? room / 100 * 45 : room;
                    const int old = resolve_auto_max_seq_len(
                        model, static_cast<int>(static_cast<double>(old_room) * 0.75 / kKvTok), cap);
                    const AutoContextPlan p = plan_auto_context({.free_for_kv = room,
                                                                 .expert_full_bytes = full_mib * kMiB,
                                                                 .expert_share_pct = 55,
                                                                 .kv_bytes_per_token = kKvTok,
                                                                 .kv_use = 0.75,
                                                                 .model_ctx = model,
                                                                 .arch_cap = cap});
                    ASSERT_EQ(p.max_seq_len, old) << "cap " << cap << " model " << model << " full "
                                                  << full_mib << " MiB room " << room_mib << " MiB";
                }
}

// Cost of an EXPLICIT dtype pin vs the auto default: IMP_KV_FP8=1 was correct when auto meant
// FP16, but since the NVFP4 default it doubles bytes/token on QWEN35 (max_model_len 90528 vs
// 126432) while logging nothing, because --kv-fp8 sets the enum directly and skips the
// resolver branch that would have said so.
TEST(RuntimeConfigTest, KvPinContextCostFactor) {
    // On the NVFP4-default family, a wider pin is a context forfeit.
    EXPECT_EQ(2, kv_pin_context_cost_factor(ModelArch::QWEN35, QType::FP8_E4M3));
    EXPECT_EQ(2, kv_pin_context_cost_factor(ModelArch::QWEN35, QType::INT8));
    EXPECT_EQ(4, kv_pin_context_cost_factor(ModelArch::QWEN35, QType::F16));
    // Same width or narrower costs nothing - pinning the default is not a warning.
    EXPECT_EQ(0, kv_pin_context_cost_factor(ModelArch::QWEN35, QType::NVFP4));
    EXPECT_EQ(0, kv_pin_context_cost_factor(ModelArch::QWEN35, QType::MXFP4_KV));
    EXPECT_EQ(0, kv_pin_context_cost_factor(ModelArch::QWEN35, QType::INT4));
    // Everywhere else `auto` already lands on FP8 or FP16, so the same pin is
    // not a downgrade and must stay silent. This is the half that keeps the
    // warning from firing on every deployment that ever passed --kv-fp8.
    EXPECT_EQ(0, kv_pin_context_cost_factor(ModelArch::QWEN3, QType::FP8_E4M3));
    EXPECT_EQ(0, kv_pin_context_cost_factor(ModelArch::QWEN35_MOE, QType::FP8_E4M3));
    EXPECT_EQ(0, kv_pin_context_cost_factor(ModelArch::LLAMA, QType::F16));
    EXPECT_EQ(0, kv_pin_context_cost_factor(ModelArch::GENERIC, QType::F16));
    // Tied to the allowlist rather than to a second copy of it: whatever
    // kv_nvfp4_default_safe says is what can lose context.
    for (auto arch : {ModelArch::QWEN35, ModelArch::QWEN3, ModelArch::LLAMA, ModelArch::GEMMA4,
                      ModelArch::GPT_OSS, ModelArch::NEMOTRON_H_MOE}) {
        EXPECT_EQ(kv_nvfp4_default_safe(arch), kv_pin_context_cost_factor(arch, QType::FP8_E4M3) > 0)
            << "arch " << model_arch_name(arch);
    }
}

// The other half of the pin warning: did the operator choose this dtype at all.
// Split out of the resolver so both halves of the decision are decidable without
// a GPU - what is left at the call site is the log line.
TEST(RuntimeConfigTest, KvDtypeIsExplicitPin) {
    // CLI surface: --kv-fp8 and friends set the enum before the resolver runs,
    // which is exactly why they log nothing on their own.
    EXPECT_TRUE(kv_dtype_is_explicit_pin(QType::FP8_E4M3, "auto"));
    EXPECT_TRUE(kv_dtype_is_explicit_pin(QType::NVFP4, "auto"));
    // Config surface: every value the resolver accepts as a choice.
    EXPECT_TRUE(kv_dtype_is_explicit_pin(QType::F16, "fp8"));
    EXPECT_TRUE(kv_dtype_is_explicit_pin(QType::F16, "int8"));
    EXPECT_TRUE(kv_dtype_is_explicit_pin(QType::F16, "fp16"));
    EXPECT_TRUE(kv_dtype_is_explicit_pin(QType::F16, "nvfp4"));
    // Not a choice: the default, and a typo (which the resolver already warns
    // about separately - one bad value must not also claim to be a pin).
    EXPECT_FALSE(kv_dtype_is_explicit_pin(QType::F16, "auto"));
    EXPECT_FALSE(kv_dtype_is_explicit_pin(QType::F16, ""));
    EXPECT_FALSE(kv_dtype_is_explicit_pin(QType::F16, "mxfp4_kv"));
    EXPECT_FALSE(kv_dtype_is_explicit_pin(QType::F16, "FP8"));
}

// runtime.max_seq_len must yield to a --max-seq-len / C-API EngineConfig value (config.h:
// "a CLI value wins over the file"). The resolver let the config key overwrite the CLI flag
// until AUDIT_ARCH_2026 G-5, logging a line that read like normal resolution.
TEST(RuntimeConfigTest, MaxSeqLenBindsAndYieldsToTheCliValue) {
    RuntimeConfig cfg;
    EXPECT_EQ(cfg.runtime.max_seq_len, 0);
    set_(cfg, {"runtime.max_seq_len=4096"});
    EXPECT_EQ(cfg.runtime.max_seq_len, 4096);

    // --max-seq-len 8192 with runtime.max_seq_len = 4096 resolves to 8192.
    EXPECT_EQ(max_seq_len_operator_value(8192, cfg.runtime.max_seq_len), 8192);
    // Nothing on the CLI: the key fills it.
    EXPECT_EQ(max_seq_len_operator_value(0, cfg.runtime.max_seq_len), 4096);
    EXPECT_EQ(max_seq_len_operator_value(-1, 4096), 4096);
    // Neither surface set: 0 stays the auto-resolver's signal.
    EXPECT_EQ(max_seq_len_operator_value(0, 0), 0);
    EXPECT_EQ(max_seq_len_operator_value(0, -5), 0);
}

// NO-HINT FP8-KV gate (kv_cache.dtype=auto, checkpoints without a kv_cache_quant_algo hint -
// every GGUF): stricter bar than the hint list, must gate ~PPL-neutral at 16k context. See
// model.cpp for the measured exclusions: QWEN36_MOE +1.47% real on the NVFP4 variant; LLAMA
// gate-corpus baseline broken.
TEST(RuntimeConfigTest, KvFp8NoHintDefaultSafeAllowlist) {
    EXPECT_FALSE(kv_fp8_no_hint_default_safe(ModelArch::QWEN3));  // #2208: greedy drift on Qwen3-8B-Q8_0
    EXPECT_TRUE(kv_fp8_no_hint_default_safe(ModelArch::QWEN3_MOE));
    EXPECT_FALSE(kv_fp8_no_hint_default_safe(ModelArch::LLAMA));
    EXPECT_FALSE(kv_fp8_no_hint_default_safe(ModelArch::QWEN36_MOE));
    EXPECT_FALSE(kv_fp8_no_hint_default_safe(ModelArch::QWEN4_EXP));  // unmeasured
    EXPECT_FALSE(kv_fp8_no_hint_default_safe(ModelArch::NEMOTRON_H_MOE));
    EXPECT_FALSE(kv_fp8_no_hint_default_safe(ModelArch::GEMMA4));
    EXPECT_FALSE(kv_fp8_no_hint_default_safe(ModelArch::GENERIC));
}

TEST(RuntimeConfigTest, ParsesBasicSections) {
    TempFile f(R"(
[runtime]
deterministic_gemm = true
cuda_graphs = "never"

[kv_cache]
dtype = "fp8"

[moe]
reserve_mib = 30
)");

    RuntimeConfig cfg;
    ASSERT_TRUE(cfg.load_from_file(f.path));
    EXPECT_TRUE(cfg.runtime.deterministic_gemm);
    EXPECT_EQ(cfg.runtime.cuda_graphs, "never");
    EXPECT_EQ(cfg.kv_cache->dtype, "fp8");
    EXPECT_EQ(cfg.moe->reserve_mib, 30);
}

TEST(RuntimeConfigTest, ParsesRopeAndVramSections) {
    // Defaults: override off, planner at one measured margin (B-29f: no kv_fraction cap, no policy floor).
    RuntimeConfig defaults;
    EXPECT_TRUE(defaults.rope.scaling.empty());
    EXPECT_FLOAT_EQ(defaults.rope.factor, 1.0f);
    EXPECT_EQ(defaults.rope.orig_ctx, 0);
    EXPECT_FLOAT_EQ(defaults.rope.attn_factor, 1.0f);
    EXPECT_FLOAT_EQ(defaults.vram.kv_fraction, 1.0f);
    EXPECT_EQ(defaults.vram.reserve_floor_pct, 0);

    TempFile f(R"(
[rope]
scaling = "yarn"
factor = 4.0
orig_ctx = 32768
attn_factor = 1.5
beta_fast = 24
beta_slow = 2

[vram]
kv_fraction = 0.5
reserve_floor_pct = 5
)");

    RuntimeConfig cfg;
    ASSERT_TRUE(cfg.load_from_file(f.path));
    EXPECT_EQ(cfg.rope.scaling, "yarn");
    EXPECT_FLOAT_EQ(cfg.rope.factor, 4.0f);
    EXPECT_EQ(cfg.rope.orig_ctx, 32768);
    EXPECT_FLOAT_EQ(cfg.rope.attn_factor, 1.5f);
    EXPECT_FLOAT_EQ(cfg.rope.beta_fast, 24.0f);
    EXPECT_FLOAT_EQ(cfg.rope.beta_slow, 2.0f);
    EXPECT_FLOAT_EQ(cfg.vram.kv_fraction, 0.5f);
    EXPECT_EQ(cfg.vram.reserve_floor_pct, 5);


    set_(cfg, {"rope.scaling=linear", "rope.factor=2", "vram.kv_fraction=0.9"});
    EXPECT_EQ(cfg.rope.scaling, "linear");
    EXPECT_FLOAT_EQ(cfg.rope.factor, 2.0f);
    EXPECT_FLOAT_EQ(cfg.vram.kv_fraction, 0.9f);
}

TEST(RuntimeConfigTest, IgnoresCommentsAndBlankLines) {
    TempFile f(R"(
# top comment
[runtime]
# inline comment

deterministic_gemm = true   # trailing comment
warmup              = false
)");

    RuntimeConfig cfg;
    ASSERT_TRUE(cfg.load_from_file(f.path));
    EXPECT_TRUE(cfg.runtime.deterministic_gemm);
    EXPECT_FALSE(cfg.runtime.warmup);
}

TEST(RuntimeConfigTest, ApplyOverrides) {
    RuntimeConfig cfg;
    set_(cfg, {
                  "kv_cache.dtype=fp8",
                  "runtime.cuda_graphs=never",
                  "moe.reserve_mib=30",
                  "gdn.ref_kernel=true",
              });
    EXPECT_EQ(cfg.kv_cache->dtype, "fp8");
    EXPECT_EQ(cfg.runtime.cuda_graphs, "never");
    EXPECT_EQ(cfg.moe->reserve_mib, 30);
    EXPECT_TRUE(cfg.gdn->ref_kernel);
}

TEST(RuntimeConfigTest, OverrideWinsOverFile) {
    TempFile f(R"(
[kv_cache]
dtype = "fp16"
)");

    RuntimeConfig cfg;
    EXPECT_TRUE(cfg.load_from_file(f.path));
    EXPECT_EQ(cfg.kv_cache->dtype, "fp16");
    set_(cfg, {"kv_cache.dtype=fp8"});
    EXPECT_EQ(cfg.kv_cache->dtype, "fp8");
}

TEST(RuntimeConfigTest, BoolParsingIsLenient) {
    RuntimeConfig cfg;
    set_(cfg, {"runtime.warmup=false"});
    EXPECT_FALSE(cfg.runtime.warmup);
    set_(cfg, {"runtime.warmup=on"});
    EXPECT_TRUE(cfg.runtime.warmup);
    set_(cfg, {"runtime.warmup=0"});
    EXPECT_FALSE(cfg.runtime.warmup);
    set_(cfg, {"runtime.warmup=1"});
    EXPECT_TRUE(cfg.runtime.warmup);
}

TEST(RuntimeConfigTest, UnknownOverrideIsReportedNotSwallowed) {
    // An override that binds to nothing comes back named, so --set can refuse instead of running
    // a measurement the flag never configured: `--set gemm.deterministic=true` (real key
    // runtime.deterministic_gemm) sat in the AWQ reproduction harness and did nothing.
    RuntimeConfig cfg;
    const std::vector<std::string> rejected =
        cfg.apply_overrides({"runtime.does_not_exist=42", "runtime.warmup=false", "gemm.deterministic=true"});
    ASSERT_EQ(rejected.size(), 2u);
    EXPECT_NE(rejected[0].find("runtime.does_not_exist=42"), std::string::npos);
    EXPECT_NE(rejected[1].find("gemm.deterministic=true"), std::string::npos);
    // The good key in the same batch still applied, and no field moved for the
    // bad ones.
    EXPECT_FALSE(cfg.runtime.warmup);
    EXPECT_FALSE(cfg.runtime.deterministic_gemm);
}

// Below 256 patches a small picture is scaled up past the budget and its request failed on the
// worker after admission; now the key is refused at load (audit V-8).
TEST(RuntimeConfigTest, VisionMaxPatchesBelowTheMinPixelsFloorIsRejected) {
    RuntimeConfig cfg;
    set_(cfg, {"runtime.vision_max_patches=256"});
    EXPECT_EQ(cfg.runtime.vision_max_patches, 256);
    for (const char* bad : {"runtime.vision_max_patches=255", "runtime.vision_max_patches=128",
                            "runtime.vision_max_patches=0", "runtime.vision_max_patches=-1"}) {
        const std::vector<std::string> rejected = cfg.apply_overrides({bad});
        ASSERT_EQ(rejected.size(), 1u) << bad;
        EXPECT_NE(rejected[0].find("must be >= 256"), std::string::npos) << rejected[0];
        EXPECT_EQ(cfg.runtime.vision_max_patches, 256) << bad << ": the previous value stays";
    }
    TempFile f("[runtime]\nvision_max_patches = 128\n");
    RuntimeConfig from_file;
    ASSERT_TRUE(from_file.load_from_file(f.path));
    EXPECT_EQ(from_file.runtime.vision_max_patches, 4096) << "imp.conf: the default stays";
    EXPECT_FALSE(from_file.was_set("runtime.vision_max_patches"));
}

TEST(RuntimeConfigTest, MalformedOverrideIsReported) {
    RuntimeConfig cfg;
    const std::vector<std::string> rejected = cfg.apply_overrides({"runtime.warmup"});
    ASSERT_EQ(rejected.size(), 1u);
    EXPECT_NE(rejected[0].find("expected key=value"), std::string::npos);
}

TEST(RuntimeConfigTest, UnknownKeyInAFileStaysAWarning) {
    // The other half of the contract: a config file may outlive the build that
    // understood every key in it, so the file path must not become fatal.
    TempFile tf("[runtime]\ndoes_not_exist = 42\nwarmup = false\n");
    RuntimeConfig cfg;
    ASSERT_TRUE(cfg.load_from_file(tf.path));
    EXPECT_FALSE(cfg.runtime.warmup);
}

TEST(RuntimeConfigTest, MissingFileFallsBackToDefaults) {
    RuntimeConfig cfg;
    EXPECT_FALSE(cfg.load_from_file("/nonexistent/path/imp.conf"));
    // Defaults still in place.
    EXPECT_EQ(cfg.kv_cache->dtype, "auto");
}

}  // namespace
}  // namespace imp

// #1627: an unreadable VALUE is rejected, not silently dropped. --set refused an unknown KEY
// but accepted any value: the three parsers returned the current value for unparseable input
// with no warning, so `--set server.prefix_cache=disabled` silently kept the default. 157 of
// 185 bound keys go through those three parsers.

TEST(ConfigBadValue, BoolKeyRejectsANonBoolean) {
    imp::RuntimeConfig cfg;
    const bool before = cfg.speculative->capture;
    auto rejected = cfg.apply_overrides({"speculative.capture=disabled"});
    ASSERT_EQ(rejected.size(), 1u) << "an unreadable value must be reported";
    EXPECT_NE(rejected[0].find("value not readable"), std::string::npos) << rejected[0];
    EXPECT_EQ(cfg.speculative->capture, before) << "and the default must be kept";
}

TEST(ConfigBadValue, IntKeyRejectsWordsAndTrailingGarbage) {
    imp::RuntimeConfig cfg;
    EXPECT_EQ(cfg.apply_overrides({"speculative.mtp_history_slots=one"}).size(), 1u);
    // stoi stops at the first non-digit, so this parsed as 16 and reported
    // nothing. The whole string has to be consumed.
    EXPECT_EQ(cfg.apply_overrides({"speculative.mtp_history_slots=16k"}).size(), 1u);
    EXPECT_EQ(cfg.apply_overrides({"speculative.mtp_history_slots=1,2"}).size(), 1u);
}

TEST(ConfigBadValue, FloatKeyRejectsANonNumber) {
    imp::RuntimeConfig cfg;
    EXPECT_EQ(cfg.apply_overrides({"speculative.mtp_econ_min_emit=high"}).size(), 1u);
}

TEST(ConfigBadValue, EveryAcceptedBooleanSpellingStillWorks) {
    // Negative control. imp.conf.reference uses table values on all 63 boolean
    // lines, so a stricter parser must not start rejecting them.
    for (const char* v : {"true", "True", "1", "yes", "on"}) {
        imp::RuntimeConfig cfg;
        EXPECT_TRUE(cfg.apply_overrides({std::string("speculative.capture=") + v}).empty()) << v;
        EXPECT_TRUE(cfg.speculative->capture) << v;
    }
    for (const char* v : {"false", "False", "0", "no", "off"}) {
        imp::RuntimeConfig cfg;
        EXPECT_TRUE(cfg.apply_overrides({std::string("speculative.capture=") + v}).empty()) << v;
        EXPECT_FALSE(cfg.speculative->capture) << v;
    }
}

TEST(ConfigBadValue, TriStateKeyKeepsItsThreeSpellings) {
    for (const char* v : {"auto", "on", "off"}) {
        imp::RuntimeConfig cfg;
        EXPECT_TRUE(cfg.apply_overrides({std::string("gemm.cublas_fp16_acc=") + v}).empty()) << v;
        EXPECT_EQ(cfg.gemm->cublas_fp16_acc, v) << v;
    }
    imp::RuntimeConfig cfg;
    EXPECT_EQ(cfg.apply_overrides({"gemm.cublas_fp16_acc=sometimes"}).size(), 1u);
}

TEST(ConfigBadValue, Fp8SsmProjDefaultsOnAndTurnsOff) {
    imp::RuntimeConfig cfg;
    EXPECT_TRUE(cfg.gemm->fp8_ssm_proj);
    EXPECT_TRUE(cfg.apply_overrides({"gemm.fp8_ssm_proj=false"}).empty());
    EXPECT_FALSE(cfg.gemm->fp8_ssm_proj);
}

// B-141: gemm.fp8_ffn_proj defaults to "auto" (Gemma-4 NVFP4 on) and keeps --set =off as the opt-out;
// the bool spellings of the former bool key map to on / off.
TEST(ConfigBadValue, Fp8FfnProjIsTriStateWithAutoDefault) {
    EXPECT_EQ(imp::RuntimeConfig{}.gemm->fp8_ffn_proj, "auto");
    for (const auto& [in, out] : {std::pair{"auto", "auto"}, std::pair{"on", "on"}, std::pair{"off", "off"},
                                  std::pair{"true", "on"}, std::pair{"false", "off"}}) {
        imp::RuntimeConfig cfg;
        EXPECT_TRUE(cfg.apply_overrides({std::string("gemm.fp8_ffn_proj=") + in}).empty()) << in;
        EXPECT_EQ(cfg.gemm->fp8_ffn_proj, out) << in;
    }
    imp::RuntimeConfig cfg;
    EXPECT_EQ(cfg.apply_overrides({"gemm.fp8_ffn_proj=sometimes"}).size(), 1u);
}

// #1645: the knob that sets the prefill TTFT/ITL trade had no imp.conf key,
// while the knob that merely caps it did.
TEST(ConfigBinding, PrefillChunkSizeIsBound) {
    imp::RuntimeConfig cfg;
    EXPECT_EQ(cfg.runtime.prefill_chunk_size, -1) << "default is the per-arch resolver";
    EXPECT_TRUE(cfg.apply_overrides({"runtime.prefill_chunk_size=512"}).empty());
    EXPECT_EQ(cfg.runtime.prefill_chunk_size, 512);
    EXPECT_TRUE(cfg.apply_overrides({"runtime.prefill_chunk_size=0"}).empty());
    EXPECT_EQ(cfg.runtime.prefill_chunk_size, 0);
    // And it is still a number, not anything (#1627).
    EXPECT_EQ(cfg.apply_overrides({"runtime.prefill_chunk_size=large"}).size(), 1u);
}

// X-4: the executor and quant pipeline accessors share one out-of-line fallback; a bare
// executor (no set_dispatch_policy) reads one default-constructed policy.
TEST(DispatchPolicyFwd, NullReadsOneDefaultAndAWiredPolicyIsItself) {
    const imp::DispatchPolicy& a = imp::dispatch_policy_or_default(nullptr);
    EXPECT_EQ(&a, &imp::dispatch_policy_or_default(nullptr));
    EXPECT_EQ(a.attention.fmha_prefill_threshold, imp::DispatchPolicy{}.attention.fmha_prefill_threshold);
    imp::DispatchPolicy wired;
    EXPECT_EQ(&imp::dispatch_policy_or_default(&wired), &wired);
}

// Nemotron-3-Nano-30B-A3B NVFP4 on 32 GB: 15.42 GiB of loaded experts fit 26.90 GiB free, the 2 B per
// element formula over all 52 layers read 66 GB and left every MoE layer on the host path (batch 8).
TEST(ResolverEstimates, LoadedExpertBytesDecideHostResidency) {
    imp::ModelConfig c;
    c.n_layers = 52;
    c.d_model = 2688;
    c.n_experts = 128;
    c.expert_d_ff = 1856;
    const size_t free = 26900ull << 20, experts = 15790ull << 20;
    EXPECT_EQ(imp::estimated_host_expert_layers(c, 0, free, 0), 52);
    EXPECT_EQ(imp::estimated_host_expert_layers(c, 0, free, experts), 0);
    EXPECT_EQ(imp::estimated_host_expert_layers(c, 0, free, 66000ull << 20), 52);  // Flash-Next class
    EXPECT_EQ(imp::estimated_host_expert_layers(c, 4, free, experts), 4);          // moe.force_host_experts
    // Kimi-Linear on 32 GB: 1.6 + 21.9 GiB fit 30 GiB free, with scales, overhead and reserve they do not.
    imp::ModelConfig k;
    k.n_layers = 27;
    k.d_model = 2304;
    k.n_experts = 256;
    k.expert_d_ff = 1024;
    EXPECT_EQ(imp::estimated_host_expert_layers(k, 0, 30000ull << 20, 22464ull << 20), 0);
    k.is_nvfp4_prequant = true;
    EXPECT_EQ(imp::estimated_host_expert_layers(k, 0, 30000ull << 20, 22464ull << 20), 27);
    EXPECT_EQ(imp::estimated_host_expert_layers(k, 0, 46000ull << 20, 22464ull << 20), 0);  // 48 GB card
    EXPECT_LT(imp::approx_weight_footprint_bytes(c, 0, experts), free);
    EXPECT_EQ(imp::approx_weight_footprint_bytes(c, 52, experts),
              imp::approx_weight_footprint_bytes(c, 52, 0));
}

// Gemma-4-26B-A4B: 25 windowed layers 8 x 256, 5 global layers 2 x 512. FP16 K+V: 225280 B/token, the
// widest shape on every layer 491520 (auto context 17208 on 32 GB); SWA sizing leaves the globals, 20480.
TEST(ResolverEstimates, PerLayerKvGeometry) {
    imp::ModelConfig c;
    c.n_layers = 30;
    c.n_kv_heads = 8;
    c.sliding_window = 1024;
    for (int l = 0; l < 30; l++) {
        const bool global = l % 6 == 5;
        c.n_kv_heads_per_layer.push_back(global ? 2 : 8);
        c.head_dim_per_layer.push_back(global ? 512 : 256);
        c.swa_layers.push_back(global ? 0 : 1);
    }
    imp::ModelProfile p;
    p.attn_variant = imp::ModelProfile::AttnVariant::GEMMA4_SWA;
    EXPECT_EQ(imp::kv_elems_per_token_per_layer(c, p, 512, false) * 2, 225280u);
    EXPECT_EQ(imp::kv_elems_per_token_per_layer(c, p, 512, true) * 2, 20480u);
    c.head_dim_per_layer.clear();
    EXPECT_EQ(imp::kv_elems_per_token_per_layer(c, p, 512, false),
              0u);  // uniform model: caller keeps its formula
}

// B-137: gemm.i8_attn_proj is the same tri-state with an "auto" default.
TEST(ConfigBadValue, I8AttnProjIsTriStateWithAutoDefault) {
    EXPECT_EQ(imp::RuntimeConfig{}.gemm->i8_attn_proj, "auto");
    for (const auto& [in, out] :
         {std::pair{"auto", "auto"}, std::pair{"on", "on"}, std::pair{"off", "off"}}) {
        imp::RuntimeConfig cfg;
        EXPECT_TRUE(cfg.apply_overrides({std::string("gemm.i8_attn_proj=") + in}).empty()) << in;
        EXPECT_EQ(cfg.gemm->i8_attn_proj, out) << in;
    }
    imp::RuntimeConfig cfg;
    EXPECT_EQ(cfg.apply_overrides({"gemm.i8_attn_proj=qo"}).size(), 1u);
}

// B-228: these were free strings; "true" matched no reader and switched the feature off.
TEST(ConfigBadValue, OnMeansOnInEverySpellingAndATypoKeepsTheValue) {
    auto set = [](const std::string& kv, bool readable = true) {
        imp::RuntimeConfig cfg;
        EXPECT_EQ(cfg.apply_overrides({kv}).empty(), readable) << kv;
        return cfg;
    };
    for (const char* v : {"on", "true", "1", "auto"})
        EXPECT_EQ(set(std::string("attention.fmha_fa2=") + v).attention->fmha_fa2, "on") << v;
    for (const char* v : {"off", "false", "0", "never"})
        EXPECT_EQ(set(std::string("attention.fmha_fa2=") + v).attention->fmha_fa2, "off") << v;
    EXPECT_EQ(set("gemm.fp8_attn_proj=true").gemm->fp8_attn_proj, "on");
    EXPECT_EQ(set("gemm.fp8_attn_proj=qo").gemm->fp8_attn_proj, "qo");
    EXPECT_EQ(set("kv_cache.swa_sizing=true").kv_cache->swa_sizing, "on");
    EXPECT_EQ(set("attention.fp8_prefill=never").attention->fp8_prefill, "never");

    EXPECT_EQ(set("attention.fmha_fa2=onn", false).attention->fmha_fa2, "on");
    EXPECT_EQ(set("kv_cache.swa_sizing=enabled", false).kv_cache->swa_sizing, "auto");
    EXPECT_EQ(set("gemm.fp8_ffn_proj=qo", false).gemm->fp8_ffn_proj, "auto");
}
