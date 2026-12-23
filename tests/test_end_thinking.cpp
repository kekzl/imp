// POST /v1/requests/{id}/end_thinking (#2420): BatchingEngine id registry and status decision,
// on a BatchingEngine that never starts (no engine, no GPU). The forced closer itself:
// EndThinking.* in test_think_stop_logic.cpp.

#include "batching_engine.h"

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

namespace {
using ET = BatchingEngine::EndThinking;

std::shared_ptr<ServerRequest> make_sr(std::vector<std::string> ids) {
    auto sr = std::make_shared<ServerRequest>();
    sr->request = std::make_shared<imp::Request>();
    sr->public_ids = std::move(ids);
    return sr;
}
}  // namespace

TEST(EndThinkingRegistry, UnknownIdIsNotFound) {
    BatchingEngine be;
    EXPECT_EQ(be.end_thinking("chatcmpl-none"), ET::NotFound);
    EXPECT_EQ(be.end_thinking(""), ET::NotFound);
}

TEST(EndThinkingRegistry, PendingRequestIsFlaggedOnceAndIdempotent) {
    BatchingEngine be;
    auto sr = make_sr({"chatcmpl-1", "client-trace-7"});
    be.submit(sr);
    bool first = false;
    EXPECT_EQ(be.end_thinking("chatcmpl-1", &first), ET::Ending);
    EXPECT_TRUE(first);
    EXPECT_TRUE(sr->end_thinking.load());
    EXPECT_EQ(be.end_thinking("chatcmpl-1", &first), ET::Ending);
    EXPECT_FALSE(first);
    EXPECT_EQ(be.end_thinking("client-trace-7", &first), ET::Ending);
    EXPECT_FALSE(first);
}

TEST(EndThinkingRegistry, PhaseDecidesStatus) {
    BatchingEngine be;
    auto sr = make_sr({"msg_imp_1"});
    be.submit(sr);
    sr->think_phase.store(ServerRequest::kThinkOff);
    EXPECT_EQ(be.end_thinking("msg_imp_1"), ET::AlreadyClosed);
    EXPECT_FALSE(sr->end_thinking.load());
    sr->think_phase.store(ServerRequest::kThinkNoCloser);
    EXPECT_EQ(be.end_thinking("msg_imp_1"), ET::NoCloser);
    EXPECT_FALSE(sr->end_thinking.load());
    sr->think_phase.store(ServerRequest::kThinkOn);
    EXPECT_EQ(be.end_thinking("msg_imp_1"), ET::Ending);
    EXPECT_TRUE(sr->end_thinking.load());
}

TEST(EndThinkingRegistry, FinishedRequestIsNotFound) {
    BatchingEngine be;
    auto sr = make_sr({"resp_imp1"});
    be.submit(sr);
    sr->push_finish("stop");
    EXPECT_EQ(be.end_thinking("resp_imp1"), ET::NotFound);
    EXPECT_FALSE(sr->end_thinking.load());
}

TEST(EndThinkingRegistry, RequestWithoutIdsIsNotRegistered) {
    BatchingEngine be;
    auto sr = make_sr({});
    be.submit(sr);
    EXPECT_EQ(be.end_thinking(""), ET::NotFound);
}

// S-10: a second request sending a live request's X-Request-Id does not take over its mapping
// (before: "a reused client id names the newest request", so a client could aim at another's id).
TEST(EndThinkingRegistry, ALiveIdIsNotTakenOverByASecondRequest) {
    BatchingEngine be;
    auto owner = make_sr({"imp-1-aaaa", "shared-trace"});
    auto intruder = make_sr({"imp-2-bbbb", "shared-trace"});
    be.submit(owner);
    be.submit(intruder);
    EXPECT_EQ(be.end_thinking("shared-trace"), ET::Ending);
    EXPECT_TRUE(owner->end_thinking.load());
    EXPECT_FALSE(intruder->end_thinking.load());
    // A finished owner frees the id for the next request that sends it.
    owner->push_finish("stop");
    auto next = make_sr({"shared-trace"});
    be.submit(next);
    EXPECT_EQ(be.end_thinking("shared-trace"), ET::Ending);
    EXPECT_TRUE(next->end_thinking.load());
}

// n > 1 with a matched `stop`: completion 0 is answered but still live when completion 1 takes the same ids.
TEST(EndThinkingRegistry, AnAnsweredOrCancelledOwnerIsReplaced) {
    for (const bool cancelled : {false, true}) {
        BatchingEngine be;
        auto first = make_sr({"chatcmpl-1"}), second = make_sr({"chatcmpl-1"});
        be.submit(first);
        cancelled ? first->cancel() : first->end_answered();
        be.submit(second);
        EXPECT_EQ(be.end_thinking("chatcmpl-1"), ET::Ending);
        EXPECT_TRUE(second->end_thinking.load());
        EXPECT_FALSE(first->end_thinking.load());
    }
}
