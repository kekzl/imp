// The wait shared by /v1/embeddings, /v1/rerank and /v1/decide: a client that left and a failed sibling
// must not leave prefill requests running for nobody.
#include "prefill_wait.h"

#include <gtest/gtest.h>

using namespace std::chrono_literals;

namespace {

std::shared_ptr<ServerRequest> request() {
    auto sr = std::make_shared<ServerRequest>();
    sr->request = std::make_shared<imp::Request>();
    return sr;
}

TEST(PrefillWait, ReturnsOnTheLastEventOnly) {
    auto sr = request();
    sr->push_token(7, false, nullptr);
    EXPECT_EQ(await_last_event(*sr, {}, 50ms), PrefillWait::TimedOut);
    sr->push_token(7, false, nullptr);
    sr->push_finish("stop");
    EXPECT_EQ(await_last_event(*sr, {}, 5s), PrefillWait::Done);
}

TEST(PrefillWait, AClientThatLeftEndsTheWait) {
    auto sr = request();
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT_EQ(await_last_event(*sr, [] { return true; }, 60s), PrefillWait::ClientGone);
    EXPECT_LT(std::chrono::steady_clock::now() - t0, 10s);
}

TEST(PrefillWait, HandlerExitCancelsWhatWasNotCollected) {
    auto done = request(), open = request();
    {
        SubmittedRequests s;
        s.reqs = {done, open};
        done->push_finish("stop");
        ASSERT_EQ(await_last_event(*done, {}, 5s), PrefillWait::Done);
    }
    EXPECT_FALSE(done->is_cancelled());
    EXPECT_TRUE(open->is_cancelled());
}

}  // namespace
