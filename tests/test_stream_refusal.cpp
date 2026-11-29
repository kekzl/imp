// A KV-capacity refusal on a streaming request answers like non-streaming: the handler holds the 200
// until admission (ServerRequest::await_admission), a refusal inside the hold is 503 + the non-stream
// envelope, a drop after the 200 streams `data: {"error": ...}` + [DONE] (vLLM), never finish "length".

#include "handlers.h"
#include "handlers_internal.h"
#include "stream_driver.h"

#include <gtest/gtest.h>
#include <httplib.h>

#include <chrono>
#include <memory>
#include <string>
#include <thread>

namespace {

using Clock = std::chrono::steady_clock;

long long ms_since(Clock::time_point t0) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - t0).count();
}

std::shared_ptr<ServerRequest> make_sr() {
    auto sr = std::make_shared<ServerRequest>();
    sr->request = std::make_shared<imp::Request>();
    return sr;
}

}  // namespace

TEST(StreamAdmissionHold, RefusalBeforeAdmissionIsReturnedAndStaysQueued) {
    auto sr = make_sr();
    sr->push_finish("capacity");
    EXPECT_STREQ(sr->await_admission(5000), "capacity");
    TokenEvent e{};
    ASSERT_TRUE(sr->pop_token(e, 0));  // the stream loop still sees the finish
    EXPECT_LT(e.token_id, 0);
    EXPECT_STREQ(e.finish_reason, "capacity");
}

TEST(StreamAdmissionHold, AdmissionEndsTheHoldWithoutAFinish) {
    auto sr = make_sr();
    const auto t0 = Clock::now();
    std::thread worker([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        sr->mark_admitted();
    });
    EXPECT_EQ(sr->await_admission(5000), nullptr);
    worker.join();
    EXPECT_LT(ms_since(t0), 200);  // woken by the notify at 50 ms, not the 250 ms poll slice
}

TEST(StreamAdmissionHold, FirstTokenEndsTheHoldWithoutAFinish) {
    auto sr = make_sr();
    sr->push_token(42, /*is_last=*/false, nullptr);
    EXPECT_EQ(sr->await_admission(5000), nullptr);
}

TEST(StreamAdmissionHold, TimeoutCommitsTheStream) {
    auto sr = make_sr();
    const auto t0 = Clock::now();
    EXPECT_EQ(sr->await_admission(300), nullptr);
    EXPECT_GE(ms_since(t0), 300);
}

TEST(StreamAdmissionHold, ClientGoneEndsTheHold) {
    auto sr = make_sr();
    const auto t0 = Clock::now();
    EXPECT_EQ(sr->await_admission(5000, [] { return true; }), nullptr);
    EXPECT_LT(ms_since(t0), 1000);  // one 250 ms slice
}

TEST(EngineFinishError, CapacityIs503WithTheNonStreamEnvelope) {
    ServerState st;
    imp::Request r;
    const EngineFinishError err = engine_finish_error_(st, &r, "capacity");
    EXPECT_EQ(err.status, 503);
    EXPECT_EQ(err.envelope["error"]["type"], "capacity_error");
    EXPECT_EQ(err.envelope["error"]["code"], "context_length_exceeded");
    httplib::Response res;
    send_capacity_error_(res, st, /*recurrent=*/false);
    EXPECT_EQ(res.status, 503);
    EXPECT_EQ(json::parse(res.body), err.envelope);
}

TEST(EngineFinishError, RecurrentCapacityNamesTheSlot) {
    ServerState st;
    imp::Request r;
    r.cancel_reason = imp::CancelReason::RecurrentCapacity;
    EXPECT_EQ(engine_finish_error_(st, &r, "capacity").envelope["error"]["code"],
              "recurrent_state_unavailable");
}

TEST(EngineFinishError, InternalErrorIs500) {
    ServerState st;
    const EngineFinishError err = engine_finish_error_(st, nullptr, "internal_error");
    EXPECT_EQ(err.status, 500);
    EXPECT_EQ(err.envelope["error"]["code"], "engine_step_failed");
}

TEST(EngineFinishError, ModelFinishesAreNoError) {
    ServerState st;
    for (const char* f : {"stop", "length", "cancelled", "tool_calls"})
        EXPECT_EQ(engine_finish_error_(st, nullptr, f).status, 0) << f;
    EXPECT_EQ(engine_finish_error_(st, nullptr, nullptr).status, 0);
}

TEST(AnswerRefusalBeforeStream, CapacityAnswers503InsteadOfAStream) {
    ServerState st;
    auto sr = make_sr();
    sr->push_finish("capacity");
    httplib::Response res;
    ASSERT_TRUE(answer_refusal_before_stream_(res, st, *sr, {}, 1000));
    EXPECT_EQ(res.status, 503);
    const json body = json::parse(res.body);
    EXPECT_EQ(body["error"]["type"], "capacity_error");
    EXPECT_EQ(body["error"]["code"], "context_length_exceeded");
}

TEST(AnswerRefusalBeforeStream, AdmittedRequestStreams) {
    ServerState st;
    auto sr = make_sr();
    sr->mark_admitted();
    httplib::Response res;
    EXPECT_FALSE(answer_refusal_before_stream_(res, st, *sr, {}, 1000));
    EXPECT_EQ(res.status, -1);  // untouched: the handler sets 200 + the chunked provider
    EXPECT_TRUE(res.body.empty());
}

TEST(AnswerRefusalBeforeStream, ClientCancelBeforeAdmissionStillStreams) {
    ServerState st;
    auto sr = make_sr();
    sr->push_finish("cancelled");
    httplib::Response res;
    EXPECT_FALSE(answer_refusal_before_stream_(res, st, *sr, {}, 1000));
}

TEST(OpenAIStreamError, ErrorFrameThenDoneAndNoFinishReason) {
    ServerState st;
    const EngineFinishError err = engine_finish_error_(st, nullptr, "capacity");
    std::string wire;
    bool done = false;
    httplib::DataSink sink;
    sink.write = [&wire](const char* d, size_t n) {
        wire.append(d, n);
        return true;
    };
    sink.done = [&done] { done = true; };
    write_openai_stream_error_(sink, err);
    EXPECT_TRUE(done);
    const std::string tail = "\n\ndata: [DONE]\n\n";
    ASSERT_GT(wire.size(), tail.size() + 6);
    ASSERT_EQ(wire.rfind("data: ", 0), 0u) << wire;
    ASSERT_EQ(wire.substr(wire.size() - tail.size()), tail) << wire;
    const json frame = json::parse(wire.substr(6, wire.size() - 6 - tail.size()));
    EXPECT_EQ(frame, err.envelope);
    EXPECT_EQ(wire.find("finish_reason"), std::string::npos);
}
