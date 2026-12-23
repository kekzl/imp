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
#include <tuple>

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

TEST(EngineFinishError, WorkerRefusalsAreErrorsNotAnEmptyAnswer) {
    ServerState st;
    for (const auto& [finish, status, code] :
         {std::tuple{"lora_unavailable", 404, "lora_not_found"},
          std::tuple{"control_vector_unavailable", 404, "control_vector_not_loaded"},
          std::tuple{"image_encode_failed", 500, "image_encode_failed"},
          std::tuple{"audio_encode_failed", 500, "audio_encode_failed"}}) {
        const EngineFinishError err = engine_finish_error_(st, nullptr, finish);
        ASSERT_EQ(err.status, status) << finish;
        EXPECT_EQ(err.envelope["error"]["code"], code);
    }
}

// A handler that leaves before the engine's last token tells the worker, on every exit.
TEST(ServerRequestLeaves, UnreadTailIsCancelled) {
    auto sr = make_sr();
    sr->push_token(1, /*is_last=*/false, nullptr);
    {
        const ServerRequestLeave leave(*sr);
        TokenEvent e{};
        ASSERT_TRUE(sr->pop_token(e, 0));
    }
    EXPECT_TRUE(sr->is_cancelled());
}

TEST(ServerRequestLeaves, ReadToTheEndOrAnsweredIsNotCancelled) {
    auto done = make_sr();
    done->push_finish("stop");
    auto stopped = make_sr();
    {
        const ServerRequestLeave a(*done), b(*stopped);
        TokenEvent e{};
        ASSERT_TRUE(done->pop_token(e, 0));
        stopped->end_answered();
    }
    EXPECT_FALSE(done->is_cancelled());
    EXPECT_FALSE(stopped->is_cancelled());
    EXPECT_TRUE(stopped->answered.load());
}

// Called once per worker step until the row ends: the budget must not move with the output.
TEST(ServerRequestLeaves, AnsweredRowEndsAtItsNextToken) {
    imp::Request r;
    r.max_tokens = 4096;
    r.output_tokens = {1, 2, 3};
    finish_answered(r);
    EXPECT_EQ(r.max_tokens, 4);
    r.output_tokens.push_back(4);
    finish_answered(r);
    EXPECT_EQ(r.max_tokens, 4);
    EXPECT_TRUE(r.recurrent_slab_ahead);  // the state holds tokens the client never got
}

TEST(BatchingEngineFault, QueuedRequestsAreAnsweredAtOnce) {
    BatchingEngine be;
    auto waiting = make_sr();
    auto late = make_sr();
    be.submit(waiting);
    be.fault_and_refuse_pending();
    be.submit(late);
    for (const auto& sr : {waiting, late}) {
        TokenEvent e{};
        ASSERT_TRUE(sr->pop_token(e, 0));
        EXPECT_STREQ(e.finish_reason, "internal_error");
    }
    EXPECT_TRUE(be.faulted());
    EXPECT_EQ(be.queue_depth(), 0);
}

// The non-stream body is built from the worker's copies: Request's own vectors grow under the handler.
TEST(DeliveredExtras, HoldTheDeliveredPositionsOnly) {
    auto sr = make_sr();
    for (size_t i = 0; i < 3; ++i) {
        auto ex = std::make_shared<TokenExtras>();
        ex->lp.logprob = -static_cast<float>(i);
        sr->push_token(static_cast<int32_t>(i), false, nullptr, i, ex);
    }
    sr->request->output_logprobs.assign(9, {});
    const DeliveredExtras got = sr->delivered_extras({0, 1});
    ASSERT_EQ(got.lps.size(), 2u);
    EXPECT_EQ(got.lps[1].logprob, -1.0f);
    EXPECT_EQ(sr->delivered_extras({0, 1, 2, 3, 8}).lps.size(), 3u);
}
