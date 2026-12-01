// Decode-quality gate math (runtime/decode_logits_diag.h): KL(ref || x) of two logit rows, argmax,
// the p99, and a dump -> ref round trip through the file format. CPU only.

#include <gtest/gtest.h>

#include "runtime/decode_logits_diag.h"

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using namespace imp;

TEST(DecodeLogitsDiag, KlZeroForIdenticalAndShiftedRows) {
    const std::vector<float> a = {1.0f, 2.0f, -3.0f, 0.5f};
    std::vector<float> b = a;
    for (float& v : b)
        v += 7.0f;  // softmax is shift-invariant
    EXPECT_NEAR(logits_kl(a.data(), a.data(), 4), 0.0, 1e-12);
    EXPECT_NEAR(logits_kl(a.data(), b.data(), 4), 0.0, 1e-12);
}

TEST(DecodeLogitsDiag, KlMatchesClosedFormForTwoTokens) {
    // p = softmax(0, 0) = (0.5, 0.5), q = softmax(0, ln 3) = (0.25, 0.75):
    // KL = 0.5 ln(0.5 / 0.25) + 0.5 ln(0.5 / 0.75) = 0.5 ln(4 / 3).
    const std::vector<float> p = {0.0f, 0.0f};
    const std::vector<float> q = {0.0f, static_cast<float>(std::log(3.0))};
    EXPECT_NEAR(logits_kl(p.data(), q.data(), 2), 0.5 * std::log(4.0 / 3.0), 1e-7);
    EXPECT_GT(logits_kl(q.data(), p.data(), 2), 0.0);  // asymmetric, both positive
}

TEST(DecodeLogitsDiag, KlIgnoresMinusInfinityInRef) {
    const std::vector<float> p = {-INFINITY, 0.0f, 0.0f};
    const std::vector<float> q = {5.0f, 0.0f, 0.0f};
    const double kl = logits_kl(p.data(), q.data(), 3);
    EXPECT_TRUE(std::isfinite(kl));
    EXPECT_GT(kl, 0.0);
}

TEST(DecodeLogitsDiag, ArgmaxTakesLowestIndexOnTie) {
    const std::vector<float> x = {1.0f, 3.0f, 3.0f, 2.0f};
    EXPECT_EQ(logits_argmax(x.data(), 4), 1);
}

TEST(DecodeLogitsDiag, PercentileIsNearestRank) {
    std::vector<double> v;
    for (int i = 100; i >= 1; --i)
        v.push_back(i);
    EXPECT_DOUBLE_EQ(kl_percentile(v, 99.0), 99.0);
    EXPECT_DOUBLE_EQ(kl_percentile(v, 100.0), 100.0);
    EXPECT_DOUBLE_EQ(kl_percentile({}, 99.0), 0.0);
}

TEST(DecodeLogitsDiag, DumpThenRefRoundTrip) {
    const std::string path = ::testing::TempDir() + "decode_logits_diag_rt.bin";
    const std::vector<float> r0 = {0.0f, 2.0f, 1.0f};
    const std::vector<float> r1 = {3.0f, 0.0f, 1.0f};
    {
        DecodeLogitsDiag ref(path, "");
        ref.row(r0.data(), 3, 1, false);
        ref.row(r1.data(), 3, 2, true);  // forced token is not the argmax
        const DecodeGateSummary s = ref.summary();
        EXPECT_EQ(s.rows, 2);
        EXPECT_EQ(s.top1_forced, 1);
        EXPECT_EQ(s.ref_rows, 0);
    }
    {
        DecodeLogitsDiag same("", path);
        same.row(r0.data(), 3, 1, false);
        same.row(r1.data(), 3, 2, true);
        const DecodeGateSummary s = same.summary();
        EXPECT_EQ(s.ref_rows, 2);
        EXPECT_EQ(s.top1_ref, 2);
        EXPECT_DOUBLE_EQ(s.kl_max, 0.0);
    }
    {
        DecodeLogitsDiag moved("", path);
        const std::vector<float> m0 = {2.0f, 0.0f, 1.0f};  // argmax moved from 1 to 0
        moved.row(m0.data(), 3, 1, false);
        moved.row(r1.data(), 3, 2, true);
        const DecodeGateSummary s = moved.summary();
        EXPECT_EQ(s.ref_rows, 2);
        EXPECT_EQ(s.top1_ref, 1);
        EXPECT_GT(s.kl_max, 0.1);
        EXPECT_NEAR(s.kl_mean, s.kl_max / 2.0, 1e-12);
    }
    {
        DecodeLogitsDiag other_token("", path);  // a row forced on a different token stops the comparison
        other_token.row(r0.data(), 3, 0, true);
        EXPECT_EQ(other_token.summary().ref_rows, 0);
    }
    std::remove(path.c_str());
}
