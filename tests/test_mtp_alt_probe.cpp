// diagnostics.mtp_alt_probe scoring (runtime/spec/mtp_alt_probe.h): roadmap row 128 headroom.
#include <gtest/gtest.h>

#include "runtime/spec/mtp_alt_probe.h"

#include <vector>

namespace imp {
namespace {

TEST(MtpAltProbe, AltTokenIsTheBestNonDraftOfAValidRecord) {
    EXPECT_EQ(mtp_alt_token(7, 9, 7), 9) << "rank 1 is the draft: rank 2 is the alternative";
    EXPECT_EQ(mtp_alt_token(9, 7, 7), 9) << "argmax tie broken the other way";
    EXPECT_EQ(mtp_alt_token(-1, -1, 7), -1) << "cleared scratch: no record";
    EXPECT_EQ(mtp_alt_token(3, 4, 7), -1) << "stale record: the draft is in neither rank";
}

TEST(MtpAltProbe, HitAtTheFirstRejectedPositionCountsOneToken) {
    MtpAltProbe p;
    const std::vector<int32_t> draft{10, 11, 12, 13};
    const std::vector<int32_t> target{10, 11, 50, 51, 52};  // rejects position 3 (index 2)
    const std::vector<int32_t> alt{20, 21, 50, 23};
    EXPECT_TRUE(mtp_alt_probe_score(p, draft, target.data(), alt, 2));
    EXPECT_EQ(p.verifies, 1);
    EXPECT_EQ(p.emitted, 3);
    EXPECT_EQ(p.drafted, 4);
    EXPECT_EQ(p.hits, 1);
    EXPECT_EQ(p.miss_at[2], 1);
    EXPECT_EQ(p.hit_at[2], 1);
    EXPECT_EQ(p.full, 0);
}

TEST(MtpAltProbe, MissWithoutHitAndFullAccept) {
    MtpAltProbe p;
    const std::vector<int32_t> draft{10, 11};
    const std::vector<int32_t> miss_target{40, 41, 42};
    const std::vector<int32_t> alt{30, 31};
    EXPECT_TRUE(mtp_alt_probe_score(p, draft, miss_target.data(), alt, 0));
    EXPECT_EQ(p.miss_at[0], 1);
    EXPECT_EQ(p.hits, 0);
    const std::vector<int32_t> full_target{10, 11, 99};
    EXPECT_TRUE(mtp_alt_probe_score(p, draft, full_target.data(), alt, 2));
    EXPECT_EQ(p.full, 1);
    EXPECT_EQ(p.verifies, 2);
    EXPECT_EQ(p.emitted, 1 + 3);
    EXPECT_EQ(p.hits, 0) << "a full accept has no rejected position to branch at";
}

TEST(MtpAltProbe, UnscoredWithoutARecordOrWhenTheAcceptLoopStoppedEarly) {
    MtpAltProbe p;
    const std::vector<int32_t> draft{10, 11};
    const std::vector<int32_t> target{10, 60, 61};
    const std::vector<int32_t> unknown{30, -1};
    EXPECT_FALSE(mtp_alt_probe_score(p, draft, target.data(), unknown, 1)) << "every level needs a record";
    const std::vector<int32_t> short_alt{60};
    EXPECT_FALSE(mtp_alt_probe_score(p, draft, target.data(), short_alt, 1));
    const std::vector<int32_t> alt{30, 60};
    EXPECT_FALSE(mtp_alt_probe_score(p, draft, target.data(), alt, 0)) << "a stop token cut the loop at 0";
    EXPECT_EQ(p.unscored, 3);
    EXPECT_EQ(p.verifies, 0);
    EXPECT_TRUE(mtp_alt_probe_score(p, draft, target.data(), alt, 1));
    EXPECT_EQ(p.hit_at[1], 1);
}

TEST(MtpAltProbe, TopTwoRowsAreBoundedByTheScratch) {
    int32_t buf[2 * 4] = {};
    EXPECT_EQ(alt_top2_row(nullptr, 0), nullptr);
    EXPECT_EQ(alt_top2_row(buf, 3), buf + 6);
    EXPECT_EQ(alt_top2_row(buf, kAltTop2Rows), nullptr);
    EXPECT_EQ(alt_top2_row(buf, -1), nullptr);
}

TEST(MtpAltProbe, SummaryLineCarriesTotalsAndPositions) {
    MtpAltProbe p;
    p.verifies = 4;
    p.emitted = 10;
    p.drafted = 16;
    p.full = 1;
    p.hits = 2;
    p.miss_at[0] = 2;
    p.hit_at[0] = 1;
    p.miss_at[3] = 1;
    p.hit_at[3] = 1;
    const std::string line = mtp_alt_probe_line(p);
    EXPECT_NE(line.find("verifies=4 drafted=16 emitted=10 full=1 hits=2 unscored=0"), std::string::npos)
        << line;
    EXPECT_NE(line.find("emitted/verify=2.500 extra/verify=0.500"), std::string::npos) << line;
    EXPECT_NE(line.find(" 1:2/1 4:1/1"), std::string::npos) << line;
}

}  // namespace
}  // namespace imp
