// select_dense_path (exec/gemm/dense_gemm_decision.h) against the dense GEMM ladder of
// GemmRouter::gemm_via_handle_: every ladder exit from its facts, the launch-refusal chains,
// and a sweep that the model never answers UNSET or a refused path (B-109).

#include "exec/gemm/dense_gemm_decision.h"

#include <gtest/gtest.h>

#include <set>

using namespace imp;

namespace {

// Prompt rows on an F16 weight with an FP16 cache entry: FP16_CACHE.
DenseGemmFacts fp16_prompt(int M = 128) {
    DenseGemmFacts f;
    f.M = M;
    f.in_f16 = f.out_f16 = true;
    f.primary = f.decode = f.prefill = StorageTier::FP16;
    f.source_qtype = QType::F16;
    f.has_source = true;
    f.has_fp16 = true;
    return f;
}

// A native NVFP4 SafeTensors weight (SfAtom primary, linear source scales).
DenseGemmFacts native_nvfp4(int M) {
    DenseGemmFacts f;
    f.M = M;
    f.in_f16 = f.out_f16 = true;
    f.primary = f.decode = f.prefill = StorageTier::NVFP4_SFATOM;
    f.source_qtype = QType::NVFP4;
    f.has_source = f.has_source_scales = true;
    f.has_sfatom_sf = true;
    f.smallm_weight = M <= 32;
    f.smallm_k = 4096;
    return f;
}

// A GGUF Q4_K source with an NVFP4 decode overlay and an FP16 prefill tier.
DenseGemmFacts gguf_q4k(int M) {
    DenseGemmFacts f;
    f.M = M;
    f.in_f16 = f.out_f16 = true;
    f.primary = StorageTier::NVFP4_LINEAR;
    f.decode = StorageTier::NVFP4_LINEAR;
    f.prefill = StorageTier::FP16;
    f.source_qtype = QType::Q4_K;
    f.has_source = true;
    f.source_dequantable = true;
    f.has_nvfp4 = true;
    f.source_gemv_ok = true;
    return f;
}

DenseGemmFacts declined(DenseGemmFacts f, std::initializer_list<DensePath> ps) {
    for (const DensePath p : ps)
        f.decline(p);
    return f;
}

}  // namespace

// --- the copies, the I8B32 decode copy, released and undefined tiers ---

TEST(DenseGemmDecision, GdnPrefillCopiesMxfp8First) {
    DenseGemmFacts f = fp16_prompt(64);
    f.has_mxfp8_prefill = f.mxfp8_copy_ok = true;
    f.has_nvfp4_prefill = f.nvfp4_copy_ok = true;
    EXPECT_EQ(select_dense_path(f), DensePath::MXFP8_PREFILL_COPY);
    EXPECT_EQ(select_dense_path(declined(f, {DensePath::MXFP8_PREFILL_COPY})), DensePath::NVFP4_PREFILL_COPY);
    EXPECT_EQ(select_dense_path(declined(f, {DensePath::MXFP8_PREFILL_COPY, DensePath::NVFP4_PREFILL_COPY})),
              DensePath::FP16_CACHE);
}

TEST(DenseGemmDecision, GdnPrefillCopiesNeedMoreThan32Rows) {
    DenseGemmFacts f = fp16_prompt(32);
    f.has_mxfp8_prefill = f.mxfp8_copy_ok = true;
    f.has_nvfp4_prefill = f.nvfp4_copy_ok = true;
    // 2..32 rows on the FP16 tier try the in-place source kernels first; a 16-bit source refuses at launch.
    EXPECT_EQ(select_dense_path(f), DensePath::GGUF_IN_PLACE);
    EXPECT_EQ(select_dense_path(declined(f, {DensePath::GGUF_IN_PLACE})), DensePath::FP16_CACHE);
}

TEST(DenseGemmDecision, I8b32DecodeRows) {
    DenseGemmFacts f = fp16_prompt(1);
    f.has_i8b32 = true;
    EXPECT_EQ(select_dense_path(f), DensePath::GEMV_I8B32);
    f.M = 16;
    EXPECT_NE(select_dense_path(f), DensePath::GEMV_I8B32) << "16 prompt rows keep the 16-bit source";
    f.decode_rows = true;
    EXPECT_EQ(select_dense_path(f), DensePath::GEMV_I8B32);
    f.M = 17;
    EXPECT_NE(select_dense_path(f), DensePath::GEMV_I8B32);
    EXPECT_EQ(select_dense_path(declined(f, {DensePath::GEMV_I8B32})), DensePath::GGUF_IN_PLACE);
    f.M = 16;
    EXPECT_EQ(select_dense_path(declined(f, {DensePath::GEMV_I8B32, DensePath::GGUF_IN_PLACE})),
              DensePath::FP16_CACHE);
    f.M = 1;
    f.beta = 1.0f;
    EXPECT_NE(select_dense_path(f), DensePath::GEMV_I8B32) << "the I8B32 GEMV writes, never accumulates";
}

TEST(DenseGemmDecision, ReleasedSourceAfterTheCopies) {
    DenseGemmFacts f = native_nvfp4(128);
    f.source_released = true;
    EXPECT_EQ(select_dense_path(f), DensePath::RELEASED_SOURCE);
    f.M = 1;
    f.has_i8b32 = true;
    EXPECT_EQ(select_dense_path(f), DensePath::GEMV_I8B32);
}

TEST(DenseGemmDecision, UndefinedTier) {
    DenseGemmFacts f = gguf_q4k(1);
    f.primary = f.decode = f.prefill = StorageTier::Undefined;
    EXPECT_EQ(select_dense_path(f), DensePath::SOURCE_GEMV);
    EXPECT_EQ(select_dense_path(declined(f, {DensePath::SOURCE_GEMV})), DensePath::UNCACHED_FALLBACK);
    f.M = 8;
    EXPECT_EQ(select_dense_path(f), DensePath::UNCACHED_FALLBACK);
    f.M = 1;
    f.source_qtype = QType::Q6_K;
    EXPECT_EQ(select_dense_path(f), DensePath::UNCACHED_FALLBACK) << "only Q4_K has the in-place token GEMV";
}

// --- M = 1, beta = 0 on the decode tier ---

TEST(DenseGemmDecision, DecodeGemvPerTier) {
    EXPECT_EQ(select_dense_path(gguf_q4k(1)), DensePath::GEMV_NVFP4);
    EXPECT_EQ(select_dense_path(native_nvfp4(1)), DensePath::GEMV_NVFP4_SOURCE);

    DenseGemmFacts fp8 = fp16_prompt(1);
    fp8.decode = StorageTier::FP8;
    fp8.has_fp8 = true;
    EXPECT_EQ(select_dense_path(fp8), DensePath::GEMV_FP8);
    fp8.fp8_row_scales = true;
    EXPECT_EQ(select_dense_path(fp8), DensePath::GEMV_FP8_ROWSCALE);
    fp8.out_f16 = false;
    fp8.out_f32 = true;
    EXPECT_EQ(select_dense_path(fp8), DensePath::FP16_CACHE)
        << "fp32 rows leave the FP8 GEMV for the prefill tier";

    DenseGemmFacts mx;
    mx.M = 1;
    mx.in_f16 = mx.out_f16 = true;
    mx.primary = mx.decode = mx.prefill = StorageTier::MXFP4;
    mx.source_qtype = QType::MXFP4;
    mx.has_source = true;
    EXPECT_EQ(select_dense_path(mx), DensePath::GEMV_DISPATCH);
    mx.out_f16 = false;
    mx.out_f32 = true;
    EXPECT_EQ(select_dense_path(mx), DensePath::MXFP4_PREFILL);

    DenseGemmFacts q8 = gguf_q4k(1);
    q8.source_qtype = QType::Q8_0;
    q8.decode = StorageTier::FP16;
    EXPECT_EQ(select_dense_path(q8), DensePath::SOURCE_GEMV);
    EXPECT_EQ(select_dense_path(declined(q8, {DensePath::SOURCE_GEMV})), DensePath::GEMV_DISPATCH);

    DenseGemmFacts f32 = fp16_prompt(1);
    f32.decode = StorageTier::FP32;
    EXPECT_EQ(select_dense_path(f32), DensePath::GEMV_DISPATCH);
}

TEST(DenseGemmDecision, DecodeTierWithoutEntryFallsToPrefillLadder) {
    DenseGemmFacts f = gguf_q4k(1);
    f.has_nvfp4 = false;
    EXPECT_EQ(select_dense_path(f), DensePath::GGUF_IN_PLACE) << "Q4_K at one row reads its blocks in place";
    DenseGemmFacts n = native_nvfp4(1);
    n.has_source_scales = false;
    n.smallm_weight = false;
    EXPECT_EQ(select_dense_path(n), DensePath::GENERIC_DISPATCH) << "M = 1 never takes a prompt-row route";
}

// --- spec verify, small M, GGUF small M, FP16 / FP8 tiers ---

TEST(DenseGemmDecision, VerifyChunks) {
    DenseGemmFacts g = gguf_q4k(9);
    g.spec_verify_small_m = true;
    EXPECT_EQ(select_dense_path(g), DensePath::VERIFY_NVFP4_OVERLAY);
    g.M = 34;
    EXPECT_NE(select_dense_path(g), DensePath::VERIFY_NVFP4_OVERLAY);

    DenseGemmFacts n = native_nvfp4(4);
    n.spec_verify_small_m = true;
    n.verify_a16_rows = true;
    EXPECT_EQ(select_dense_path(n), DensePath::VERIFY_NVFP4_SOURCE);
    n.verify_a16_rows = false;
    n.M = 5;
    EXPECT_EQ(select_dense_path(n), DensePath::NVFP4_TILE) << "eager verify above 4 rows stays on the tile";
    n.verify_smallm = true;
    EXPECT_EQ(select_dense_path(n), DensePath::SMALLM_A4) << "captured verify rows take the small-M block";
}

// 2-4 verify rows on an FP8 row-scaled decode tier take the M = 1 step's GEMV per row (GEMV_FP8_ROWS).
TEST(DenseGemmDecision, VerifyRowsOnFp8RowScales) {
    DenseGemmFacts f = fp16_prompt(3);
    f.decode = StorageTier::FP8;
    f.has_fp8 = true;
    f.fp8_row_scales = true;
    f.spec_verify = true;
    f.verify_a16_rows = true;
    EXPECT_EQ(select_dense_path(f), DensePath::GEMV_FP8_ROWS);
    EXPECT_NE(select_dense_path(declined(f, {DensePath::GEMV_FP8_ROWS})), DensePath::GEMV_FP8_ROWS);
    f.beta = 1.0f;
    EXPECT_NE(select_dense_path(f), DensePath::GEMV_FP8_ROWS) << "a residual add keeps the GEMM";
    f.beta = 0.0f;
    f.fp8_row_scales = false;
    EXPECT_NE(select_dense_path(f), DensePath::GEMV_FP8_ROWS) << "per-tensor FP8 has no rows kernel";
    f.fp8_row_scales = true;
    f.spec_verify = false;
    EXPECT_NE(select_dense_path(f), DensePath::GEMV_FP8_ROWS) << "prompt rows keep the prefill ladder";
    f.verify_a16_rows = false;
    f.decode_rows = true;
    f.M = 32;
    EXPECT_EQ(select_dense_path(f), DensePath::GEMV_FP8_ROWS) << "batch decode rows: one FP8 weight pass";
    EXPECT_NE(select_dense_path(declined(f, {DensePath::GEMV_FP8_ROWS})), DensePath::GEMV_FP8_ROWS);
    f.M = 33;
    EXPECT_NE(select_dense_path(f), DensePath::GEMV_FP8_ROWS) << "above 32 rows the GEMM";
    f.M = 8;
    f.spec_verify = true;
    EXPECT_NE(select_dense_path(f), DensePath::GEMV_FP8_ROWS) << "verify rows need the M = 1 bits";
}

TEST(DenseGemmDecision, SmallMChain) {
    DenseGemmFacts n = native_nvfp4(8);
    EXPECT_EQ(select_dense_path(n), DensePath::SMALLM_A4);
    n.smallm_a4 = false;
    EXPECT_EQ(select_dense_path(n), DensePath::SMALLM_A16);
    EXPECT_EQ(select_dense_path(declined(n, {DensePath::SMALLM_A16})), DensePath::SMALLM_A4);
    EXPECT_EQ(select_dense_path(declined(n, {DensePath::SMALLM_A16, DensePath::SMALLM_A4})),
              DensePath::NVFP4_TILE);
    n.smallm_k = 4096 + 64;
    EXPECT_EQ(select_dense_path(n), DensePath::SMALLM_A4) << "A16 needs K % 128";
    n.beta = 0.5f;
    EXPECT_EQ(select_dense_path(n), DensePath::NVFP4_TILE);
}

TEST(DenseGemmDecision, GgufSmallMAndDp4a) {
    DenseGemmFacts g = gguf_q4k(8);
    EXPECT_EQ(select_dense_path(g), DensePath::GGUF_IN_PLACE);
    g.dp4a_fits = true;
    EXPECT_EQ(select_dense_path(declined(g, {DensePath::GGUF_IN_PLACE})), DensePath::DP4A_Q4K);
    g.source_qtype = QType::Q5_K;
    EXPECT_EQ(select_dense_path(declined(g, {DensePath::GGUF_IN_PLACE})), DensePath::DP4A_Q5K);
    g.M = 48;
    EXPECT_EQ(select_dense_path(g), DensePath::DP4A_Q5K);
    g.M = 65;
    g.has_fp16 = true;
    EXPECT_EQ(select_dense_path(g), DensePath::FP16_CACHE);
    g.q8_planes_only = true;
    g.source_qtype = QType::Q8_0;
    g.M = 8;
    EXPECT_EQ(select_dense_path(g), DensePath::FP16_CACHE) << "a dropped Q8_0 source has no blocks to read";
}

TEST(DenseGemmDecision, CacheTiers) {
    DenseGemmFacts f = fp16_prompt();
    EXPECT_EQ(select_dense_path(f), DensePath::FP16_CACHE);
    f.has_fp16 = false;
    EXPECT_EQ(select_dense_path(f), DensePath::UNCACHED_FALLBACK);
    f.has_source = false;
    EXPECT_EQ(select_dense_path(f), DensePath::GENERIC_DISPATCH);

    DenseGemmFacts fp8 = native_nvfp4(128);
    fp8.prefill = StorageTier::FP8;
    fp8.has_fp8 = true;
    EXPECT_EQ(select_dense_path(fp8), DensePath::FP8_PREFILL);
}

// --- prompt rows on quantized primaries and the last routes ---

TEST(DenseGemmDecision, GgufOverlayPrefill) {
    DenseGemmFacts g = gguf_q4k(128);
    g.prefill = StorageTier::NVFP4_LINEAR;
    EXPECT_EQ(select_dense_path(g), DensePath::IMMA_SOURCE);
    EXPECT_EQ(select_dense_path(declined(g, {DensePath::IMMA_SOURCE})), DensePath::GGUF_SOURCE_DEQUANT);
}

TEST(DenseGemmDecision, NativeNvfp4PromptChain) {
    DenseGemmFacts n = native_nvfp4(128);
    n.prompt_a16_ok = true;
    EXPECT_EQ(select_dense_path(n), DensePath::NVFP4_PROMPT_A16);
    EXPECT_EQ(select_dense_path(declined(n, {DensePath::NVFP4_PROMPT_A16})), DensePath::NVFP4_TILE);
    const DenseGemmFacts no_tile = declined(n, {DensePath::NVFP4_PROMPT_A16, DensePath::NVFP4_TILE});
    EXPECT_EQ(select_dense_path(no_tile), DensePath::NVFP4_DEQUANT);
    DenseGemmFacts with_fp8 = no_tile;
    with_fp8.has_fp8 = true;
    EXPECT_EQ(select_dense_path(with_fp8), DensePath::NVFP4_TIER_FP8);
}

TEST(DenseGemmDecision, LastRoutes) {
    DenseGemmFacts mx;
    mx.M = 64;
    mx.in_f16 = mx.out_f16 = true;
    mx.primary = mx.decode = mx.prefill = StorageTier::MXFP4;
    EXPECT_EQ(select_dense_path(mx), DensePath::MXFP4_PREFILL);

    DenseGemmFacts g = gguf_q4k(1);
    g.primary = g.decode = g.prefill = StorageTier::NVFP4_SFATOM;
    g.beta = 1.0f;  // M = 1 with a residual add: no decode GEMV, no prompt-row route
    EXPECT_EQ(select_dense_path(g), DensePath::GGUF_SOURCE_NO_SFATOM);
    g.has_sfatom_sf = true;
    EXPECT_EQ(select_dense_path(g), DensePath::GENERIC_DISPATCH);
}

// --- properties over the whole input space ---

TEST(DenseGemmDecision, OnlyDeclinablePathsCanBeRefused) {
    int declinable = 0;
    for (int i = 0; i < static_cast<int>(DensePath::COUNT); ++i)
        declinable += dense_path_can_decline(static_cast<DensePath>(i)) ? 1 : 0;
    EXPECT_EQ(declinable, 11);
}

// Sweep of tiers x row counts x entry / gate bits x refusals: never UNSET, never a refused path,
// never a fused / sibling exit, and every one of the 30 ladder exits is reachable.
TEST(DenseGemmDecision, SweepNeverUnsetNorRefused) {
    const StorageTier tiers[] = {StorageTier::Undefined,    StorageTier::FP16,         StorageTier::FP8,
                                 StorageTier::NVFP4_LINEAR, StorageTier::NVFP4_SFATOM, StorageTier::MXFP4};
    const QType qtypes[] = {QType::F16, QType::Q4_K, QType::Q5_K, QType::Q8_0, QType::NVFP4};
    const int rows[] = {1, 4, 8, 33, 128};
    std::set<DensePath> seen;
    uint32_t lcg = 12345;
    auto bit = [&] {
        lcg = (lcg * 1103515245u) + 12345u;
        return ((lcg >> 16) & 1u) != 0;
    };
    for (const StorageTier pt : tiers)
        for (const StorageTier dt : tiers)
            for (const StorageTier ft : tiers)
                for (const QType q : qtypes)
                    for (const int M : rows)
                        for (int rep = 0; rep < 12; ++rep) {
                            DenseGemmFacts f;
                            f.M = M;
                            f.primary = pt;
                            f.decode = dt == StorageTier::Undefined ? pt : dt;
                            f.prefill = ft == StorageTier::Undefined ? pt : ft;
                            f.source_qtype = q;
                            f.source_dequantable = q == QType::Q4_K || q == QType::Q5_K || q == QType::Q8_0;
                            f.beta = bit() ? 0.0f : 1.0f;
                            f.in_f16 = true;
                            f.out_f16 = bit() || bit();
                            f.out_f32 = !f.out_f16;
                            f.decode_rows = bit();
                            f.spec_verify_small_m = bit() && bit();
                            f.verify_smallm = f.spec_verify_small_m && bit();
                            f.verify_a16_rows = M <= 4;
                            f.has_source = bit() || bit();
                            f.has_source_scales = bit();
                            f.source_released = bit() && bit() && bit();
                            f.has_sfatom_sf = bit();
                            f.has_mxfp8_prefill = f.mxfp8_copy_ok = bit() && bit();
                            f.has_nvfp4_prefill = f.nvfp4_copy_ok = bit() && bit();
                            f.has_i8b32 = bit() && bit();
                            f.has_nvfp4 = bit();
                            f.has_fp8 = bit();
                            f.fp8_row_scales = f.has_fp8 && bit();
                            f.has_fp16 = bit();
                            f.q8_planes_only = bit() && bit();
                            f.source_gemv_ok = bit();
                            f.smallm_weight = bit();
                            f.smallm_k = bit() ? 4096 : 4160;
                            f.smallm_a4 = bit();
                            f.dp4a_fits = bit();
                            f.prompt_a16_ok = M > 32 && bit();
                            for (int guard = 0; guard < 16; ++guard) {
                                const DensePath p = select_dense_path(f);
                                ASSERT_NE(p, DensePath::UNSET);
                                ASSERT_TRUE(p < DensePath::QKV_GEMV_MXFP4 || p == DensePath::GEMV_I8B32 ||
                                            p == DensePath::GEMV_FP8_ROWS)
                                    << static_cast<int>(p);
                                ASSERT_FALSE(f.refused(p)) << static_cast<int>(p);
                                seen.insert(p);
                                if (!dense_path_can_decline(p) || !bit())
                                    break;
                                f.decline(p);
                            }
                        }
    EXPECT_EQ(seen.size(), 30U);
}
