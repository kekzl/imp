// L2PrefetchRanges::add: whole 128-byte lines only, null and sub-line ranges dropped, capacity kMax.

#include "compute/l2_prefetch.h"

#include <gtest/gtest.h>

namespace imp {
namespace {

TEST(L2PrefetchRanges, KeepsWholeLinesInOrder) {
    alignas(128) char buf[1024];
    L2PrefetchRanges r;
    r.add(buf, 256);
    r.add(buf + 512, 383);  // 2 lines, the partial third is not touched
    ASSERT_EQ(r.n, 2);
    EXPECT_EQ(r.p[0], buf);
    EXPECT_EQ(r.lines[0], 2u);
    EXPECT_EQ(r.p[1], buf + 512);
    EXPECT_EQ(r.lines[1], 2u);
}

TEST(L2PrefetchRanges, DropsEmptyAndNull) {
    char buf[128];
    L2PrefetchRanges r;
    r.add(nullptr, 4096);
    r.add(buf, 127);
    r.add(buf, 0);
    EXPECT_EQ(r.n, 0);
}

TEST(L2PrefetchRanges, StopsAtCapacity) {
    char buf[128];
    L2PrefetchRanges r;
    for (int i = 0; i < L2PrefetchRanges::kMax + 3; i++)
        r.add(buf, 128);
    EXPECT_EQ(r.n, L2PrefetchRanges::kMax);
}

}  // namespace
}  // namespace imp
