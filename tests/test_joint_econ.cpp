// JointEcon (src/runtime/spec/joint_econ.h): joint verify against plain batched decode by measured speed.
#include "runtime/spec/joint_econ.h"

#include <gtest/gtest.h>

namespace {

using imp::JointEcon;

// A server whose joint step emits `joint_tok` tokens per request in `joint_ms`, the plain step 1 in
// `plain_ms`.
struct Sim {
    JointEcon econ;
    JointEcon::Step s{.batch = 7, .n = 2, .tokens = 0, .ctx = 1000, .now_ms = 0.0};
    int joint_tok, joint_steps = 0, plain_steps = 0;
    double joint_ms, plain_ms;

    Sim(int tok, double jms, double pms) : joint_tok(tok), joint_ms(jms), plain_ms(pms) {}
    bool step() {
        const bool joint = econ.joint_now(s);
        s.tokens += static_cast<long long>(joint ? joint_tok : 1) * s.n;
        s.now_ms += joint ? joint_ms : plain_ms;
        ++(joint ? joint_steps : plain_steps);
        return joint;
    }
    void run(int n) {
        for (int i = 0; i < n; ++i)
            step();
    }
};

TEST(JointEcon, FasterJointPaysOneProbe) {
    Sim sim(5, 25.0, 12.0);  // 0.4 vs 0.17 tokens per ms
    sim.run(500);
    EXPECT_EQ(sim.plain_steps, JointEcon::kPlainProbe);
}

TEST(JointEcon, SlowerJointRunsPlainMostOfTheTime) {
    Sim sim(2, 30.0, 12.0);  // 0.13 vs 0.17
    sim.run(2000);
    EXPECT_GT(sim.plain_steps, 4 * sim.joint_steps);
    EXPECT_GT(sim.joint_steps, JointEcon::kJointWindow / 2);  // it is tried again
}

TEST(JointEcon, CaptureTimeIsNotJudged) {
    Sim sim(5, 25.0, 12.0);
    sim.run(200);
    ASSERT_EQ(sim.plain_steps, JointEcon::kPlainProbe);
    sim.step();
    sim.s.now_ms += 5000.0;  // a graph capture
    sim.econ.disturb();
    sim.run(200);
    EXPECT_EQ(sim.plain_steps, JointEcon::kPlainProbe);
}

TEST(JointEcon, AnotherBatchStartsJointWithTheKnownPrice) {
    Sim sim(2, 30.0, 12.0);
    // into the plain run after the lost window
    for (int i = 0; i < 1000 && sim.plain_steps < JointEcon::kPlainProbe + 5; ++i)
        sim.step();
    ASSERT_EQ(sim.plain_steps, JointEcon::kPlainProbe + 5);
    sim.s.batch = 8;
    EXPECT_TRUE(sim.step());
    const int plain = sim.plain_steps;
    sim.run(JointEcon::kJointWindow);  // the lost window, no new probe of kPlainProbe
    EXPECT_GT(sim.plain_steps - plain, JointEcon::kPlainProbe);
}

TEST(JointEcon, PriceOfAShortContextExpires) {
    Sim sim(5, 25.0, 12.0);
    sim.run(200);
    ASSERT_EQ(sim.plain_steps, JointEcon::kPlainProbe);
    sim.s.ctx = 100000;
    sim.run(200);
    EXPECT_EQ(sim.plain_steps, 2 * JointEcon::kPlainProbe);
}

TEST(JointEcon, RefusesBatchesItHasNoSlotFor) {
    JointEcon econ;
    EXPECT_FALSE(econ.joint_now({.batch = 1, .n = JointEcon::kMaxRequests + 1}));
    EXPECT_FALSE(econ.joint_now({.batch = 1, .n = 0}));
}

}  // namespace
