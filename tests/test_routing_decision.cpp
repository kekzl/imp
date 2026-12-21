// Host-side routing decisions from attention-prefill (attention_dispatch.cpp) and MoE-prefill
// GEMM dispatch (executor_forward_moe_grouped.cpp), R2/P1.4: the #493 routing regression and
// the #574 grouped-GEMM-vs-fallback path were both E2E-only. These pin the tables as a cheap
// CPU diff.

#include "compute/attention_dispatch_decision.h"
#include "core/dispatch_policy.h"
#include "exec/hc_write_defer_decision.h"
#include "exec/hc_write_ledger.h"
#include "exec/moe/moe_defer_topk_decision.h"
#include "exec/moe/moe_prefill_decision.h"
#include "exec/moe/moe_imbalance.h"

#include <gtest/gtest.h>

#include <iterator>
#include <utility>

using namespace imp;

// --------------------------------------------------------------------------
// Attention prefill dispatch table
// --------------------------------------------------------------------------

namespace {

// Default config: fmha_fa2="on".
DispatchPolicy default_cfg() { return DispatchPolicy{}; }

// Typical hd=128 F16 prefill: every specialized kernel would accept.
AttnKernelSupport all_accept() {
    AttnKernelSupport s;
    s.fa2_accepts = true;
    s.fmha_sm120_accepts = true;
    s.blackwell_accepts = true;
    return s;
}

}  // namespace

TEST(AttnDispatchTable, DefaultConfigPicksFA2) {
    // fmha_fa2="on" (default) and FA2 accepts hd=128 → FA2 wins.
    EXPECT_EQ(select_attn_prefill_path(default_cfg(), all_accept()), AttnPrefillPath::FA2);
}

TEST(AttnDispatchTable, FA2NeverFallsToFMHA) {
    auto cfg = default_cfg();
    cfg.attention.fmha_fa2 = "never";
    EXPECT_EQ(select_attn_prefill_path(cfg, all_accept()), AttnPrefillPath::FMHA_SM120);
}

TEST(AttnDispatchTable, FA2OnButDeclinesFallsToFMHA) {
    // FA2 declines (head_dim, smem) even with fmha_fa2="on" → FP16 WMMA serves.
    auto cfg = default_cfg();
    auto sup = all_accept();
    sup.fa2_accepts = false;
    EXPECT_EQ(select_attn_prefill_path(cfg, sup), AttnPrefillPath::FMHA_SM120);
}

TEST(AttnDispatchTable, FMHADeclinesFallsToBlackwell) {
    auto cfg = default_cfg();
    cfg.attention.fmha_fa2 = "never";
    auto sup = all_accept();
    sup.fmha_sm120_accepts = false;
    EXPECT_EQ(select_attn_prefill_path(cfg, sup), AttnPrefillPath::BLACKWELL);
}

TEST(AttnDispatchTable, AllDeclineIsNoneAndThrows) {
    // Unsupported config for every kernel incl. the final blackwell tier → NONE; the dispatcher
    // throws instead of silently corrupting O (#654).
    auto cfg = default_cfg();
    AttnKernelSupport sup;  // all false
    EXPECT_EQ(select_attn_prefill_path(cfg, sup), AttnPrefillPath::NONE);
}

TEST(AttnDispatchTable, BlackwellDeclineWithFMHADecliningIsNone) {
    // The #654 shape: FA2 and the WMMA FMHA decline, blackwell declines (smem).
    auto cfg = default_cfg();
    auto sup = all_accept();
    sup.fa2_accepts = false;
    sup.fmha_sm120_accepts = false;
    sup.blackwell_accepts = false;
    EXPECT_EQ(select_attn_prefill_path(cfg, sup), AttnPrefillPath::NONE);
}

// --------------------------------------------------------------------------
// MoE prefill GEMM dispatch table
// --------------------------------------------------------------------------

namespace {

// ModelProfile::moe_expert_bias_glu: true for gpt-oss, false for e.g. Qwen3-MoE.
constexpr bool kExpertBiasGlu = true;
constexpr bool kPlainMoe = false;

// Workspace with every tier's preconditions satisfied — the path is then
// decided purely by the arch gates.
MoePrefillWorkspace all_ready() {
    MoePrefillWorkspace ws;
    ws.device_args_ready = true;
    ws.grouped_available = true;
    ws.grouped_ready = true;
    return ws;
}

}  // namespace

TEST(MoePrefillTable, DefaultPicksDeviceArgs) {
    // Non-gpt-oss, workspace ready.
    EXPECT_EQ(select_moe_prefill_path(kPlainMoe, all_ready()), MoePrefillPath::DEVICE_ARGS);
}

TEST(MoePrefillTable, GptOssUnstagedTakesDeviceArgs) {
    // #2116: unstaged gpt-oss runs device-args (bias + GPT_OSS_GLU + plain quantize). The
    // model said GROUPED/LEGACY and the dispatch logged "routing model disagrees" once per run.
    EXPECT_EQ(select_moe_prefill_path(kExpertBiasGlu, all_ready()), MoePrefillPath::DEVICE_ARGS);
}

TEST(MoePrefillTable, GptOssStagedSkipsDeviceArgsTakesGrouped) {
    // Staged gpt-oss stays off device-args.
    auto ws = all_ready();
    ws.staged_blocks = true;
    EXPECT_EQ(select_moe_prefill_path(kExpertBiasGlu, ws), MoePrefillPath::GROUPED);
}

TEST(MoePrefillTable, DeviceArgsWorkspaceNotReadyFallsToGrouped) {
    auto ws = all_ready();
    ws.device_args_ready = false;
    EXPECT_EQ(select_moe_prefill_path(kPlainMoe, ws), MoePrefillPath::GROUPED);
}

TEST(MoePrefillTable, GroupedUnavailableFallsToLegacy) {
    auto ws = all_ready();
    ws.device_args_ready = false;
    ws.grouped_available = false;
    EXPECT_EQ(select_moe_prefill_path(kPlainMoe, ws), MoePrefillPath::LEGACY);
}

TEST(MoePrefillTable, GroupedNotReadyFallsToLegacy) {
    auto ws = all_ready();
    ws.device_args_ready = false;
    ws.grouped_ready = false;
    EXPECT_EQ(select_moe_prefill_path(kPlainMoe, ws), MoePrefillPath::LEGACY);
}

TEST(MoePrefillTable, GptOssGroupedUnavailableFallsToLegacy) {
    // Even gpt-oss drops to legacy when the grouped kernel is unavailable.
    auto ws = all_ready();
    ws.grouped_available = false;
    EXPECT_EQ(select_moe_prefill_path(kExpertBiasGlu, ws), MoePrefillPath::LEGACY);
}

// ---- #992: learned-sink pre-gate ------------------------------------------

TEST(AttnDispatchTable, SinksRouteToFA2WhenItAccepts) {
    // gpt-oss learned sinks: FA2 and the FP16 WMMA FMHA fold them into their online
    // softmax; Blackwell must not serve sink configs.
    EXPECT_EQ(select_attn_prefill_path(default_cfg(), all_accept(), /*has_sinks=*/true),
              AttnPrefillPath::FA2);
    auto sup = all_accept();
    sup.fa2_accepts = false;  // e.g. a head_dim FA2 has no instance for
    EXPECT_EQ(select_attn_prefill_path(default_cfg(), sup, /*has_sinks=*/true), AttnPrefillPath::FMHA_SM120);
    auto cfg = default_cfg();
    cfg.attention.fmha_fa2 = "never";
    EXPECT_EQ(select_attn_prefill_path(cfg, all_accept(), /*has_sinks=*/true), AttnPrefillPath::FMHA_SM120);
}

TEST(AttnDispatchTable, SinksWithFMHADeclineIsNoneNotBlackwell) {
    // A sink-blind fallback would produce silently wrong output — the
    // dispatcher throws (NONE), it must NOT fall through to Blackwell.
    auto sup = all_accept();
    sup.fa2_accepts = false;
    sup.fmha_sm120_accepts = false;
    EXPECT_EQ(select_attn_prefill_path(default_cfg(), sup, /*has_sinks=*/true), AttnPrefillPath::NONE);
}

TEST(AttnDispatchTable, SinksWithFA2OffAndFMHADeclineIsNone) {
    auto cfg = default_cfg();
    cfg.attention.fmha_fa2 = "off";
    auto sup = all_accept();
    sup.fmha_sm120_accepts = false;
    EXPECT_EQ(select_attn_prefill_path(cfg, sup, /*has_sinks=*/true), AttnPrefillPath::NONE);
}

// Audit F-3: until #1210 select_attn_prefill_path() was TEST-ONLY (mentioned in a comment,
// never called), so a dispatch reorder left every test green while the model described a
// routing order that no longer existed. Dispatch now replays the model against observed
// booleans and logs divergence; these pin that for each tier, its actual observation pattern
// makes the model name that same tier - or the production check cries wolf and gets muted.
namespace {

// What attention_dispatch.cpp has filled in by the time `winner` commits: every
// tier it walked past declined (false), the winner accepted, and tiers below
// the winner were never evaluated so they stay false.
AttnKernelSupport observed_when(AttnPrefillPath winner) {
    AttnKernelSupport s;  // all false — the dispatch's starting state
    switch (winner) {
        case AttnPrefillPath::FA2:
            s.fa2_accepts = true;
            break;
        case AttnPrefillPath::FMHA_SM120:
            s.fmha_sm120_accepts = true;
            break;
        case AttnPrefillPath::BLACKWELL:
            s.blackwell_accepts = true;
            break;
        case AttnPrefillPath::NONE:
            break;
    }
    return s;
}

}  // namespace

TEST(AttnRoutingModelCoupling, EveryTierReplaysToItself) {
    auto cfg = default_cfg();

    const AttnPrefillPath tiers[] = {AttnPrefillPath::FA2, AttnPrefillPath::FMHA_SM120,
                                     AttnPrefillPath::BLACKWELL};
    for (AttnPrefillPath t : tiers) {
        EXPECT_EQ(select_attn_prefill_path(cfg, observed_when(t)), t)
            << "the dispatch would run " << attn_prefill_path_name(t) << " but the model replays to "
            << attn_prefill_path_name(select_attn_prefill_path(cfg, observed_when(t)))
            << " — verify_against_routing_model() would fire on a correct dispatch";
    }
}

// The sinks pre-gate (#992) is a separate entry point in the dispatch: it runs FA2, then the
// FP16 WMMA tier, or throws. All three arms must replay.
TEST(AttnRoutingModelCoupling, SinksReplayToFmhaOrNone) {
    EXPECT_EQ(select_attn_prefill_path(default_cfg(), observed_when(AttnPrefillPath::FA2),
                                       /*has_sinks=*/true),
              AttnPrefillPath::FA2);
    auto sup = observed_when(AttnPrefillPath::FMHA_SM120);
    EXPECT_EQ(select_attn_prefill_path(default_cfg(), sup, /*has_sinks=*/true), AttnPrefillPath::FMHA_SM120);

    AttnKernelSupport declined;  // sink-capable tier said no -> dispatch throws
    EXPECT_EQ(select_attn_prefill_path(default_cfg(), declined, /*has_sinks=*/true), AttnPrefillPath::NONE);
}

// The chain-exhausted case: nothing accepted, so the dispatch throws (#654) and
// the model must agree rather than naming a tier that never ran.
TEST(AttnRoutingModelCoupling, NothingAcceptsReplaysToNone) {
    EXPECT_EQ(select_attn_prefill_path(default_cfg(), AttnKernelSupport{}), AttnPrefillPath::NONE);
}

// Replay tests can't catch a reorder: each support pattern has exactly one accepting tier,
// so swapping two tiers changes nothing (verified by mutation). These pin actual chain order:
// both tiers accept, the earlier wins.

TEST(AttnTierPrecedence, FA2BeatsFmhaSm120WhenBothAccept) {
    auto sup = all_accept();
    ASSERT_TRUE(sup.fa2_accepts && sup.fmha_sm120_accepts);
    EXPECT_EQ(select_attn_prefill_path(default_cfg(), sup), AttnPrefillPath::FA2);
}

TEST(AttnTierPrecedence, FmhaSm120BeatsBlackwellWhenBothAccept) {
    auto cfg = default_cfg();
    cfg.attention.fmha_fa2 = "never";
    auto sup = all_accept();
    ASSERT_TRUE(sup.fmha_sm120_accepts && sup.blackwell_accepts);
    EXPECT_EQ(select_attn_prefill_path(cfg, sup), AttnPrefillPath::FMHA_SM120);
}

// executor_forward_moe_grouped.cpp replays select_moe_prefill_path() against what the chain
// observed (verify_against_moe_routing_model), logging on divergence; these pin the replay so
// it can't fire on a correct dispatch. Observations mirror what a tier DID, not what its
// preconditions promised: device-args can pass its gate then fail inside and fall
// through, so the flag is set only after the tier actually completed.

namespace {

MoePrefillWorkspace moe_observed_when(MoePrefillPath winner) {
    MoePrefillWorkspace ws;  // all false — the dispatch's starting state
    switch (winner) {
        case MoePrefillPath::DEVICE_ARGS:
            ws.grouped_available = true;
            ws.device_args_ready = true;
            break;
        case MoePrefillPath::GROUPED:
            ws.grouped_available = true;
            ws.grouped_ready = true;
            break;
        case MoePrefillPath::LEGACY:
            break;  // the six entry gates refused → grouped_available stays false
    }
    return ws;
}

}  // namespace

TEST(MoeRoutingModelCoupling, EveryTierReplaysToItself) {
    const MoePrefillPath tiers[] = {MoePrefillPath::DEVICE_ARGS, MoePrefillPath::GROUPED,
                                    MoePrefillPath::LEGACY};
    for (MoePrefillPath t : tiers) {
        EXPECT_EQ(select_moe_prefill_path(kPlainMoe, moe_observed_when(t)), t)
            << "the dispatch would run " << moe_prefill_path_name(t) << " but the model replays to "
            << moe_prefill_path_name(select_moe_prefill_path(kPlainMoe, moe_observed_when(t)))
            << " — verify_against_moe_routing_model() would fire on a correct dispatch";
    }
}

// gpt-oss enters the same chain; its host-args answer is GROUPED. The dispatch records exactly that.
TEST(MoeRoutingModelCoupling, GptOssReplaysToGrouped) {
    EXPECT_EQ(select_moe_prefill_path(kExpertBiasGlu, moe_observed_when(MoePrefillPath::GROUPED)),
              MoePrefillPath::GROUPED);
}

// Same reasoning as AttnTierPrecedence: replay tests can't catch a reorder since each
// observation pattern has exactly one eligible tier. These make two tiers eligible at once
// and assert the earlier one wins.

TEST(MoeTierPrecedence, DeviceArgsBeatsGrouped) {
    auto ws = all_ready();
    ASSERT_TRUE(ws.device_args_ready && ws.grouped_ready);
    EXPECT_EQ(select_moe_prefill_path(kPlainMoe, ws), MoePrefillPath::DEVICE_ARGS);
}

TEST(MoeTierPrecedence, GroupedBeatsLegacyWhenReady) {
    auto ws = all_ready();
    ws.device_args_ready = false;  // device-args out of the way
    ASSERT_TRUE(ws.grouped_available && ws.grouped_ready);
    EXPECT_EQ(select_moe_prefill_path(kPlainMoe, ws), MoePrefillPath::GROUPED);
}

// The entry gate short-circuits every grouped tier, however ready they look.
TEST(MoeTierPrecedence, EntryGateBeatsEveryReadyTier) {
    auto ws = all_ready();
    ws.grouped_available = false;  // the six early returns in the .cu
    EXPECT_EQ(select_moe_prefill_path(kPlainMoe, ws), MoePrefillPath::LEGACY);
}

// #1548: max(M_e) per launch decides the grouped GEMM's M tile; imp
// computed it on the host at three sites and dropped it. Arithmetic lives here so it can be
// wrong in a place a CPU test reaches.

TEST(MoeLaunchRows, OneHotExpertTakesEveryRow) {
    // The case the recorded max must not average away: expert 2 has all of it.
    const int32_t offsets[] = {0, 0, 0, 96, 96, 96};
    const auto r = moe_launch_rows(offsets, 5);
    EXPECT_EQ(r.max_rows, 96);
    EXPECT_EQ(r.total_rows, 96);
    // Recording the mean in the max slot is the mutation this guards: the mean
    // over 5 experts is 19.2, which is nothing like the tile it would pick.
    EXPECT_NE(r.max_rows, static_cast<int32_t>(r.total_rows / 5));
}

TEST(MoeLaunchRows, EvenRoutingHasMaxEqualToTheMean) {
    const int32_t offsets[] = {0, 8, 16, 24, 32};
    const auto r = moe_launch_rows(offsets, 4);
    EXPECT_EQ(r.max_rows, 8);
    EXPECT_EQ(r.total_rows, 32);
    EXPECT_EQ(r.max_rows, static_cast<int32_t>(r.total_rows / 4));
}

TEST(MoeLaunchRows, SkewIsTheRatioNotTheDifference) {
    // 128 rows over 8 experts: mean 16, max 100. The grouped GEMM pads all
    // eight to the tile that fits 100, so 6.25x the mean is the padding story.
    const int32_t offsets[] = {0, 100, 104, 108, 112, 116, 120, 124, 128};
    const auto r = moe_launch_rows(offsets, 8);
    EXPECT_EQ(r.max_rows, 100);
    EXPECT_EQ(r.total_rows, 128);
    EXPECT_DOUBLE_EQ(static_cast<double>(r.max_rows) / (r.total_rows / 8.0), 6.25);
}

TEST(MoeLaunchRows, EmptyAndDegenerateInputsAreZero) {
    const int32_t offsets[] = {0, 0, 0};
    const auto r = moe_launch_rows(offsets, 2);
    EXPECT_EQ(r.max_rows, 0);
    EXPECT_EQ(r.total_rows, 0);
    EXPECT_EQ(moe_launch_rows(nullptr, 4).max_rows, 0);
    EXPECT_EQ(moe_launch_rows(offsets, 0).total_rows, 0);
}

// B-182 H-4: the deferred top-k writes the routing late, so each reader of it and each path the
// resolve kernel does not serve must veto. Every single term flipped from the deferring baseline
// (Qwen4 decode: softmax, one row, cache warm) must turn the decision off.
TEST(MoeDeferTopk, EveryTermVetoes) {
    using imp::DeferTopkInputs;
    DeferTopkInputs ok;
    ok.one_row = ok.decode_fast = ok.routing_pool = ok.cache_layer_ready = ok.host_decode_ready = true;
    ok.n_scores = 256;
    ok.top_k = 8;
    ok.max_scores = 4096;
    ok.max_top_k = 32;
    ASSERT_TRUE(imp::can_defer_topk(ok));
    const std::pair<const char*, void (*)(DeferTopkInputs&)> flips[] = {
        {"two rows", [](DeferTopkInputs& i) { i.one_row = false; }},
        {"not decode_fast", [](DeferTopkInputs& i) { i.decode_fast = false; }},
        {"softmax with bias", [](DeferTopkInputs& i) { i.score_bias = true; }},
        {"group limit", [](DeferTopkInputs& i) { i.group_limited = true; }},
        {"too many scores", [](DeferTopkInputs& i) { i.n_scores = 4097; }},
        {"top_k too large", [](DeferTopkInputs& i) { i.top_k = 33; }},
        {"no routing pool", [](DeferTopkInputs& i) { i.routing_pool = false; }},
        {"cache layer cold", [](DeferTopkInputs& i) { i.cache_layer_ready = false; }},
        {"fused gate|up", [](DeferTopkInputs& i) { i.fused_up = true; }},
        {"expert GLU bias", [](DeferTopkInputs& i) { i.expert_bias_glu = true; }},
        {"expert out scale", [](DeferTopkInputs& i) { i.expert_out_scale = true; }},
        {"host decode not ready", [](DeferTopkInputs& i) { i.host_decode_ready = false; }},
        {"expert histogram", [](DeferTopkInputs& i) { i.expert_hist = true; }},
        {"expert trace", [](DeferTopkInputs& i) { i.expert_trace = true; }},
        {"debug forward", [](DeferTopkInputs& i) { i.debug_forward = true; }},
    };
    for (const auto& [name, flip] : flips) {
        DeferTopkInputs in = ok;
        flip(in);
        EXPECT_FALSE(imp::can_defer_topk(in)) << name;
    }
    DeferTopkInputs sig = ok;
    sig.sigmoid = sig.score_bias = true;
    sig.n_scores = 512;
    EXPECT_TRUE(imp::can_defer_topk(sig)) << "sigmoid with a selection bias (Kimi) defers";
    sig.n_scores = 4096;
    EXPECT_TRUE(imp::can_defer_topk(sig)) << "the limit is inclusive";
    DeferTopkInputs rows = ok;
    rows.one_row = rows.decode_fast = false;
    rows.verify_rows = true;
    EXPECT_TRUE(imp::can_defer_topk(rows)) << "verify rows one resolve serves";
    rows.expert_hist = true;
    EXPECT_FALSE(imp::can_defer_topk(rows)) << "a routing reader before the resolve";
}

// B-182 H-2: block i's gated-residual hc_write moves into block i+1's hc_read only when nothing reads
// or rewrites the block output in between. Every single term flipped from an inner Qwen4 decode block
// must turn the deferral off.
TEST(HcWriteDefer, EveryTermVetoes) {
    using imp::HcWriteDeferInputs;
    const HcWriteDeferInputs ok;
    ASSERT_TRUE(imp::can_defer_hc_write(ok));
    bool HcWriteDeferInputs::* const terms[] = {
        &HcWriteDeferInputs::last_block,
        &HcWriteDeferInputs::looped,
        &HcWriteDeferInputs::debug_forward,
        &HcWriteDeferInputs::layer_out_scale,
        &HcWriteDeferInputs::pli_gate,
        &HcWriteDeferInputs::next_ple_key,
        &HcWriteDeferInputs::cvec,
        &HcWriteDeferInputs::sae,
        &HcWriteDeferInputs::prefill_deepstack,
    };
    for (size_t t = 0; t < std::size(terms); ++t) {
        HcWriteDeferInputs in = ok;
        in.*terms[t] = true;
        EXPECT_FALSE(imp::can_defer_hc_write(in)) << "term " << t;
    }
    EXPECT_EQ(std::size(terms), sizeof(HcWriteDeferInputs)) << "a new term needs a row here";
}

// B-182 H-1: the forward's four ways to pay a block's hc_write, in the order executor_forward.cu runs
// them, each pay exactly what the read before it left owed.
TEST(HcWriteLedger, ForwardPaysEachBlockOnce) {
    imp::HcWriteLedger l;
    l.clear();
    EXPECT_FALSE(l.holds_input());
    EXPECT_TRUE(l.read(false)) << "layer 0 attention read: nothing owed yet";
    EXPECT_TRUE(l.holds_input()) << "the attention block skips its r = h save";
    EXPECT_TRUE(l.read(true)) << "MLP read, n > 1: the norm kernel pays the attention block";
    EXPECT_TRUE(l.write()) << "FFN end: hc_write_";
    EXPECT_FALSE(l.holds_input());
    EXPECT_TRUE(l.read(false)) << "layer 1 attention read";
    EXPECT_TRUE(l.write()) << "MLP read, n = 1: hc_write_ first ...";
    EXPECT_TRUE(l.read(false)) << "... then the read with write_first cleared";
    // FFN end deferred (can_defer_hc_write): nothing paid here.
    EXPECT_TRUE(l.read(true)) << "layer 2 attention read pays the deferred write";
    EXPECT_TRUE(l.read(true)) << "MLP read";
    EXPECT_TRUE(l.write()) << "the MoE tail folds hc_write in";
    EXPECT_FALSE(l.holds_input()) << "so the forward skips hc_write_";
    EXPECT_TRUE(l.read(false)) << "final mixer read: the last block cannot defer";
    l.clear();
    EXPECT_FALSE(l.holds_input()) << "the LM head and MTP save their own residual";
}

TEST(HcWriteLedger, DoubleAndLostWritesFail) {
    imp::HcWriteLedger l;
    ASSERT_TRUE(l.read(false));
    ASSERT_TRUE(l.write());
    EXPECT_FALSE(l.write()) << "hc_write_ after the MoE tail paid: block output added twice";

    imp::HcWriteLedger lost;
    ASSERT_TRUE(lost.read(false));
    EXPECT_FALSE(lost.read(false)) << "deferred, then a read without write_first: block output dropped";

    imp::HcWriteLedger none;
    EXPECT_FALSE(none.read(true)) << "write_first on layer 0: pays a write nobody owed";
}
