// Prefill pacing (kPrefillCapFairness): runtime/prefill_pacing.h is CUDA/Config/Engine
// -free, so the cap-by-ratio table runs in the unit lane. Key row: many decoders, one ingest,
// the #1643 schedule must stay unchanged at every shipped weight.
#include "runtime/prefill_pacing.h"
#include "exec/forward_rows.h"

#include <gtest/gtest.h>

using namespace imp;

TEST(PrefillPacing, NobodyDecodingIsUncapped) {
    EXPECT_EQ(paced_prefill_cap(1024, 2048, 32, 0, 4), 0);
    EXPECT_EQ(paced_prefill_cap(1024, 2048, 32, 0, 0), 0);
}

TEST(PrefillPacing, CapOffStaysOff) {
    EXPECT_EQ(paced_prefill_cap(0, 2048, 32, 1, 4), 0);
    EXPECT_EQ(paced_prefill_cap(-1, 2048, 32, 1, 4), 0);
}

TEST(PrefillPacing, WeightZeroKeepsTheCap) {
    EXPECT_EQ(paced_prefill_cap(1024, 2048, 31, 1, 0), 1024);
    EXPECT_EQ(paced_prefill_cap(1024, 2048, 1, 31, 0), 1024);
    EXPECT_EQ(paced_prefill_cap(1024, 2048, 31, 1, -3), 1024);
}

TEST(PrefillPacing, SymmetricWeightOne) {
    EXPECT_EQ(paced_prefill_cap(1024, 2048, 31, 1, 1), 2048);
    EXPECT_EQ(paced_prefill_cap(1024, 2048, 20, 12, 1), 1706);
    EXPECT_EQ(paced_prefill_cap(1024, 2048, 16, 16, 1), 1024);
    EXPECT_EQ(paced_prefill_cap(1024, 2048, 1, 31, 1), 1024);
}

TEST(PrefillPacing, DefaultWeightFour) {
    EXPECT_EQ(paced_prefill_cap(1024, 2048, 31, 1, 4), 2048);
    EXPECT_EQ(paced_prefill_cap(1024, 2048, 8, 16, 4), 2048);  // 32 / 16 = 2x
    EXPECT_EQ(paced_prefill_cap(1024, 2048, 5, 16, 4), 1280);  // 20 / 16
    EXPECT_EQ(paced_prefill_cap(1024, 2048, 4, 16, 4), 1024);  // 16 is not above 16
    EXPECT_EQ(paced_prefill_cap(1024, 2048, 8, 31, 4), 1057);  // 32 / 31, the caller block-rounds
    EXPECT_EQ(paced_prefill_cap(1024, 4096, 31, 1, 4), 4096);
}

TEST(PrefillPacing, ProtectionScenarioIsUnchangedAtEveryWeightBelowTheDecoderCount) {
    // 31 decoders, one ingest (#1643).
    for (int w = 0; w <= 30; w++)
        EXPECT_EQ(paced_prefill_cap(1024, 2048, 1, 31, w), 1024) << "weight " << w;
    EXPECT_EQ(paced_prefill_cap(1024, 2048, 1, 31, 32), 1057);
}

TEST(PrefillPacing, FullChunkBelowTheCapReturnsTheCap) {
    // A hybrid's executor max (2048) under a 4096 cap: the cap never bites,
    // the caller compares against the chunk.
    EXPECT_EQ(paced_prefill_cap(4096, 2048, 31, 1, 4), 4096);
}

// Forward rows (exec/forward_rows.h): the 2048 default keeps 4096 rows and hybrids at 2048; the
// host-expert chunk (8192) lifts both, bounded by kMaxForwardRows.
TEST(ForwardRows, DefaultChunkKeepsTheOldCaps) {
    EXPECT_EQ(forward_rows(131072, 2048), 2048);
    EXPECT_EQ(forward_rows(131072, 0), 4096);
    EXPECT_EQ(forward_rows(1000, 2048), 1000);
    EXPECT_EQ(hybrid_forward_rows_cap(2048), 2048);
    EXPECT_EQ(hybrid_forward_rows_cap(0), 2048);
    EXPECT_EQ(hybrid_forward_rows_cap(512), 2048);
}

TEST(ForwardRows, HostExpertChunkLiftsTheRowsUpToTheMax) {
    EXPECT_EQ(forward_rows(262144, kHostExpertPrefillChunk), 8192);
    EXPECT_EQ(hybrid_forward_rows_cap(kHostExpertPrefillChunk), 8192);
    EXPECT_EQ(forward_rows(262144, 4096), 4096);
    EXPECT_EQ(forward_rows(262144, 65536), kMaxForwardRows);
    EXPECT_EQ(forward_rows(6000, kHostExpertPrefillChunk), 6000);
}
