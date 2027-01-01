// max_safe_prefill_chunk must agree with prefill dispatch on which attention family serves a
// head_dim; unclamped, the cuBLAS fallback overran its S-matrix on DeepSeek-V2-Lite (MLA,
// hd=192), aborting the process.

#include "exec/attention_dispatch_rules.h"
#include "compute/attention_paged.h"  // paged_attention_serves_head_dim
#include "compute/fa2_kv_window_plan.h"

#include <gtest/gtest.h>

using namespace imp;

TEST(AttentionDispatchRules, FmhaCoversTheFusedHeadDims) {
    for (int hd : {64, 96, 128, 256, 512})
        EXPECT_TRUE(fmha_serves_head_dim(hd)) << "hd=" << hd;
}

TEST(AttentionDispatchRules, FmhaDoesNotCoverMla) {
    // DeepSeek-V2 MLA: qk_nope 128 + qk_rope 64. Neither family serves it, so
    // the chunk MUST stay bounded by the S-matrix.
    EXPECT_FALSE(fmha_serves_head_dim(192));
    EXPECT_FALSE(fa2_serves_head_dim(192));
    EXPECT_FALSE(o_n_attention_serves_head_dim(192));
}

TEST(AttentionDispatchRules, Fa2IsHd64And128And256) {
    EXPECT_TRUE(fa2_serves_head_dim(64));
    EXPECT_TRUE(fa2_serves_head_dim(128));
    EXPECT_TRUE(fa2_serves_head_dim(256));
    EXPECT_FALSE(fa2_serves_head_dim(512));  // hd=512 is FMHA/cuBLAS only
}

TEST(AttentionDispatchRules, OnlyUnservedHeadDimsNeedTheSmatrix) {
    // The union is what decides whether a chunk is unconstrained. Anything
    // outside it is served by materialising [n, ctx_len] and must be clamped.
    for (int hd : {128, 256, 512, 64, 96})
        EXPECT_TRUE(o_n_attention_serves_head_dim(hd)) << "hd=" << hd;
    for (int hd : {192, 80, 160, 320})
        EXPECT_FALSE(o_n_attention_serves_head_dim(hd)) << "hd=" << hd;
}

// A dtype outside paged_attention_serves_head_dim's switch defeated the #1674 guard:
// kv_cache.dtype=mxfp4 at head_dim=96 passed init and threw at first decode (AUDIT_ARCH_2026
// A1-5). MXFP4_KV shares NVFP4's template set (64/128/256/512), no 96.
TEST(AttentionDispatchRules, PagedDecodeRefusesMxfp4KvAtHeadDim96) {
    EXPECT_FALSE(paged_attention_serves_head_dim(QType::MXFP4_KV, 96));
    for (int hd : {64, 128, 256, 512})
        EXPECT_TRUE(paged_attention_serves_head_dim(QType::MXFP4_KV, hd)) << "hd=" << hd;
    EXPECT_TRUE(paged_attention_serves_head_dim(QType::F16, 96));
    EXPECT_TRUE(paged_attention_serves_head_dim(QType::F16, 192));  // MLA (#2374)
    EXPECT_FALSE(paged_attention_serves_head_dim(QType::FP8_E4M3, 192));
}

// Heads per CTA by GQA ratio: 16 (Muse-Glimmer-1.5-30B, 32/2 heads) and 12 (Qwen3.8-Flash-Next) are served.
TEST(AttentionDispatchRules, F16MultitokServesGqaRatio16) {
    EXPECT_EQ(paged_attention_f16_multitok_heads_per_cta(128, 16, 0), 4);
    // Verify rows over one K/V walk: 2 x 32/2 heads = 32 queries per KV head, 1 row stays per row.
    EXPECT_TRUE(paged_attention_shared_rows_served(2, 128, 32, 2, 16));
    EXPECT_FALSE(paged_attention_shared_rows_served(1, 128, 32, 2, 16));
    EXPECT_FALSE(paged_attention_shared_rows_served(9, 256, 32, 2, 16));
    for (const int rows : {2, 3, 9, 17, 33, 65}) {
        const SharedRowsPlan p = paged_shared_rows_plan(rows, 32, 2, 90000, 0, 170, 1000);
        EXPECT_LE(p.threads, 512) << rows;
        EXPECT_GE(p.groups * (p.threads / 32 / p.pair), rows);  // a warp for every row's 16 heads
        EXPECT_LE(p.splits * 2 * p.groups, p.tile_steps == 2 ? 340 : 170) << rows;   // one wave
        EXPECT_EQ(paged_shared_rows_plan(rows, 32, 2, 90000, 0, 170, 3).splits, 3);  // scratch cap
    }
    EXPECT_EQ(paged_attention_f16_multitok_heads_per_cta(256, 12, 0), 2);
    EXPECT_EQ(paged_attention_f16_multitok_heads_per_cta(128, 17, 0), 0);
    EXPECT_EQ(paged_attention_f16_multitok_heads_per_cta(96, 16, 0), 0);
}

// F16 multitok split rule on the RTX 5090 (170 SMs, 2 CTAs/SM at HD=128 x 4 heads): one wave,
// unsplit at a budget <= 2, fewest splits with the fewest per-warp block rounds otherwise.
TEST(AttentionDispatchRules, F16MultitokSplitCountIsOneWave) {
    // Qwen3-8B 32/8 heads: 8 CTAs per row; 1131 tokens = 71 blocks of 16.
    EXPECT_EQ(paged_attention_f16_multitok_split_count(16 * 8, 2, 170, 71), 1);   // budget 2
    EXPECT_EQ(paged_attention_f16_multitok_split_count(32 * 8, 2, 170, 71), 1);   // budget 1
    EXPECT_EQ(paged_attention_f16_multitok_split_count(8 * 8, 2, 170, 71), 5);    // 15 blocks, 2 rounds
    EXPECT_EQ(paged_attention_f16_multitok_split_count(1 * 8, 2, 170, 71), 9);    // 8 blocks, 1 round
    EXPECT_EQ(paged_attention_f16_multitok_split_count(1 * 8, 2, 170, 512), 32);  // 16 blocks, 2 rounds
    EXPECT_EQ(paged_attention_f16_multitok_split_count(1 * 8, 2, 170, 11), 2);    // >= 4 blocks per split
    EXPECT_EQ(paged_attention_f16_multitok_split_count(1 * 8, 2, 170, 3), 1);
    // Gemma-4 global HD=512 x 2 heads runs 1 CTA/SM: 16 rows x 8 CTAs never split.
    EXPECT_EQ(paged_attention_f16_multitok_split_count(16 * 8, 1, 170, 71), 1);
    for (int rows : {1, 2, 4, 8, 16, 32})
        for (int blocks : {4, 71, 256, 512, 2048}) {
            const int s = paged_attention_f16_multitok_split_count(rows * 8, 2, 170, blocks);
            EXPECT_TRUE(s == 1 || rows * 8 * s <= 340) << rows << " rows " << blocks << " blocks: " << s;
            EXPECT_LE(s, 64);
        }
}

// Windowed chunked-prefill K/V (fa2_kv_window_plan.h): 56 MiB of FP16 per plane, rows on lcm(64, block).
TEST(KvWindowPlan, RowsPerWindow) {
    EXPECT_EQ(kv_window_rows(2, 256, 16), 57344);  // Qwen4-35B-A3B
    EXPECT_EQ(kv_window_rows(4, 256, 16), 28672);  // Qwen3.8-27B
    EXPECT_EQ(kv_window_rows(8, 128, 48) % 192, 0);
    EXPECT_EQ(kv_window_rows(64, 512, 16, 1024), 64);  // below one step: one step
    EXPECT_EQ(kv_window_rows(0, 256, 16), 0);
}

// Windows tile [0, att_off + n) contiguously, every base on a 64-row KV tile, the last one holding the past
// tail and the chunk; the scratch is the longest window.
TEST(KvWindowPlan, WindowsCoverTheContextOnTileBounds) {
    constexpr int kW = 4096;
    for (int att_off : {0, 1, 63, 4095, 4096, 4097, 3 * kW, (3 * kW) + 100, 50000})
        for (int n : {1, 16, 64, 2048, 8192}) {
            const std::vector<KvWindow> w = plan_kv_windows(att_off, n, kW);
            ASSERT_FALSE(w.empty());
            int expect_base = 0, longest = 0;
            for (size_t i = 0; i < w.size(); ++i) {
                EXPECT_EQ(w[i].base, expect_base);
                EXPECT_EQ(w[i].base % kFa2KvTileRows, 0);
                EXPECT_GT(w[i].end, w[i].base);
                if (i + 1 < w.size()) {
                    EXPECT_EQ(w[i].end - w[i].base, kW);
                }
                longest = std::max(longest, w[i].end - w[i].base);
                expect_base = w[i].end;
            }
            EXPECT_EQ(w.back().end, att_off + n);
            EXPECT_LE(w.back().base, att_off);  // the chunk's rows all sit in the last window
            EXPECT_EQ(w.size(), static_cast<size_t>(att_off / kW) + 1);
            EXPECT_EQ(kv_window_scratch_rows(att_off, n, kW), longest) << att_off << " + " << n;
            EXPECT_LT(longest, kW + n);
        }
    const std::vector<KvWindow> one = plan_kv_windows(70000, 512, 0);  // window <= 0: one window
    ASSERT_EQ(one.size(), 1u);
    EXPECT_EQ(one[0].end, 70512);
}
