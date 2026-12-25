// What one HTTP request may cost (#1614-#1618): every case is a place the server counted a
// request as one unit while the request decided the actual work, or a limit keyed on
// client-controlled input. Reachable-without-a-server pieces here; the rest in the API battery.

#include "anthropic.h"
#include "handlers.h"
#include "handlers_internal.h"
#include "model/tokenizer.h"
#include "rate_limit.h"
#include "utils.h"

#include <gtest/gtest.h>
#include <httplib.h>

#include <sys/stat.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// #1614 - the rate-limit key
// ---------------------------------------------------------------------------

TEST(RateLimitKey, IgnoresForwardedForFromAnUntrustedPeer) {
    RateLimiter state;
    // No --trusted-proxy: the header is a string the client writes, and
    // believing it means one client is unlimited buckets.
    EXPECT_EQ(state.key("203.0.113.7", "1.2.3.4"), "203.0.113.7");
    EXPECT_EQ(state.key("203.0.113.7", ""), "203.0.113.7");
}

TEST(RateLimitKey, BelievesForwardedForFromANamedProxy) {
    RateLimiter state;
    state.trusted_proxies.insert("10.0.0.5");
    EXPECT_EQ(state.key("10.0.0.5", "1.2.3.4"), "1.2.3.4");
    // A proxy appends, so the first element is the original client.
    EXPECT_EQ(state.key("10.0.0.5", "1.2.3.4, 10.0.0.5"), "1.2.3.4");
    EXPECT_EQ(state.key("10.0.0.5", "  1.2.3.4 , 10.0.0.5"), "1.2.3.4");
    // Still the peer for anyone else.
    EXPECT_EQ(state.key("198.51.100.9", "1.2.3.4"), "198.51.100.9");
}

TEST(RateLimitKey, TakesTheRightMostUntrustedHopNotTheClientWrittenFirst) {
    RateLimiter state;
    state.trusted_proxies.insert("10.0.0.5");
    // S-6: an appending proxy turns client "1.2.3.4" into "1.2.3.4, <peer it saw>".
    EXPECT_EQ(state.key("10.0.0.5", "1.2.3.4, 9.9.9.9"), "9.9.9.9");
    // A varied first element no longer moves the bucket.
    EXPECT_EQ(state.key("10.0.0.5", "5.5.5.5, 9.9.9.9"), "9.9.9.9");
    // Two trusted hops are skipped from the right.
    state.trusted_proxies.insert("10.0.0.6");
    EXPECT_EQ(state.key("10.0.0.5", "1.2.3.4, 9.9.9.9, 10.0.0.6"), "9.9.9.9");
    // Every hop trusted: the left-most; empty hops are skipped.
    EXPECT_EQ(state.key("10.0.0.5", "10.0.0.6, , 10.0.0.5"), "10.0.0.6");
    EXPECT_EQ(state.key("10.0.0.5", "9.9.9.9 ,"), "9.9.9.9");
}

TEST(RateLimitKey, BoundsTheKeyLength) {
    RateLimiter state;
    state.trusted_proxies.insert("10.0.0.5");
    const std::string huge(4096, 'a');
    EXPECT_LE(state.key("10.0.0.5", huge).size(), 64u);
    // An all-whitespace header is not an identity.
    EXPECT_EQ(state.key("10.0.0.5", "   "), "10.0.0.5");
}

// ---------------------------------------------------------------------------
// #1614 - the tracker is bounded
// ---------------------------------------------------------------------------

TEST(RateLimiter, EvictsBucketsThatHaveGoneQuiet) {
    RateLimiter state;
    state.limit = 1000;  // high enough that nothing is refused here
    const auto t0 = std::chrono::steady_clock::now();

    // 4000 distinct keys, which is what a client gets for free when the key is
    // a header it writes. All still inside the window.
    for (int i = 0; i < 4000; i++)
        state.allow("client-" + std::to_string(i), t0);
    EXPECT_EQ(state.tracked(), 4000u);

    // Two minutes later every one of those buckets is stale. The sweep runs
    // once per 256 admissions, so drive it past that with one live key.
    const auto t1 = t0 + std::chrono::seconds(120);
    for (int i = 0; i < 300; i++)
        state.allow("still-here", t1);

    // Before the sweep existed this stayed at 4001 for the life of the
    // process: only the bucket being asked about was ever pruned.
    EXPECT_EQ(state.tracked(), 1u);
}

TEST(RateLimiter, TheWindowSlides) {
    RateLimiter state;
    state.limit = 2;
    const auto t0 = std::chrono::steady_clock::now();
    EXPECT_TRUE(state.allow("a", t0));
    EXPECT_TRUE(state.allow("a", t0));
    EXPECT_FALSE(state.allow("a", t0));
    // 59 s later the first two are still inside the 60 s window.
    EXPECT_FALSE(state.allow("a", t0 + std::chrono::seconds(59)));
    // 61 s later they are not.
    EXPECT_TRUE(state.allow("a", t0 + std::chrono::seconds(61)));
}

TEST(RateLimiter, RefusesPastTheLimitAndAdmitsBelowIt) {
    RateLimiter state;
    state.limit = 3;
    EXPECT_TRUE(state.allow("a"));
    EXPECT_TRUE(state.allow("a"));
    EXPECT_TRUE(state.allow("a"));
    EXPECT_FALSE(state.allow("a"));
    // A different key is a different bucket.
    EXPECT_TRUE(state.allow("b"));
}

// ---------------------------------------------------------------------------
// #1618 - what goes back into an error body
// ---------------------------------------------------------------------------

TEST(SanitizeForEcho, ReplacesEverythingOutsidePrintableAscii) {
    EXPECT_EQ(sanitize_for_echo("/v1/chat/completions", 128), "/v1/chat/completions");
    // The byte that made json::dump() throw.
    EXPECT_EQ(sanitize_for_echo("/v1/\x80\xff", 128), "/v1/..");
    EXPECT_EQ(sanitize_for_echo("/a\nb\tc", 128), "/a.b.c");
}

TEST(SanitizeForEcho, TruncatesWithAMarker) {
    const std::string huge(4096, 'x');
    const std::string out = sanitize_for_echo(huge, 128);
    EXPECT_EQ(out.size(), 131u);  // 128 + "..."
    EXPECT_EQ(out.substr(128), "...");
}

// Sanitised string must survive serialisation: before the fix the 404 handler called .dump()
// on the raw path, throwing json::type_error.316 on ill-formed UTF-8, turning a 404 into a
// 500 with an empty body - the shape the envelope exists to prevent.
TEST(SanitizeForEcho, TheResultSerialisesWhereTheRawPathThrows) {
    const std::string bad_path = "/v1/\x80\xff";

    nlohmann::ordered_json raw = {{"error", {{"message", "Unknown endpoint: GET " + bad_path}}}};
    EXPECT_THROW((void)raw.dump(), nlohmann::ordered_json::type_error);

    nlohmann::ordered_json clean = {
        {"error", {{"message", "Unknown endpoint: GET " + sanitize_for_echo(bad_path, 128)}}}};
    EXPECT_NO_THROW((void)clean.dump());
    EXPECT_NO_THROW((void)dump_safe(raw));  // the other half of the fix
}

// ---------------------------------------------------------------------------
// #1590 / #1595 / #1602 - what the response says about itself
// ---------------------------------------------------------------------------

// The engine has two finish reasons OpenAI does not. Shipping them verbatim on
// a 200 sends a client through its default branch, where a failed generation
// looks like a normal one.
TEST(FinishReason, EngineOnlyValuesMapIntoTheOpenAiEnum) {
    EXPECT_STREQ(openai_finish_reason("cancelled"), "length");
    EXPECT_STREQ(openai_finish_reason("capacity"), "length");
}

TEST(FinishReason, TheEnumMembersPassThroughUnchanged) {
    for (const char* v : {"stop", "length", "tool_calls", "content_filter", "function_call"})
        EXPECT_STREQ(openai_finish_reason(v), v);
    // nullptr is "the generation ended without a recorded reason", which is a
    // normal stop, not a crash.
    EXPECT_STREQ(openai_finish_reason(nullptr), "stop");
}

TEST(ErrorEnvelope, ParamAndCodeAppearOnlyWhenSupplied) {
    httplib::Response res;
    send_json_error(res, 400, "invalid_request_error", "plain");
    json j = json::parse(res.body);
    EXPECT_EQ(j["error"]["type"], "invalid_request_error");
    // A client that checks `"code" in err` must not see a key saying nothing.
    EXPECT_FALSE(j["error"].contains("param"));
    EXPECT_FALSE(j["error"].contains("code"));

    httplib::Response res2;
    send_json_error(res2, 400, "invalid_request_error", "too long", "messages", "context_length_exceeded");
    json j2 = json::parse(res2.body);
    EXPECT_EQ(j2["error"]["param"], "messages");
    EXPECT_EQ(j2["error"]["code"], "context_length_exceeded");
    EXPECT_EQ(res2.status, 400);
}

// The fingerprint exists so a client can tell "same backend" from "different
// backend" in one comparison. Both halves matter: stable, and not constant.
TEST(SystemFingerprint, IsStablePerModelAndDiffersAcrossModels) {
    const std::string a = system_fingerprint("Qwen3-8B-Q8_0.gguf");
    EXPECT_EQ(a, system_fingerprint("Qwen3-8B-Q8_0.gguf"));
    EXPECT_NE(a, system_fingerprint("Qwen3-4B-Q8_0.gguf"));
    EXPECT_EQ(a.rfind("fp_", 0), 0u);
    EXPECT_EQ(a.size(), 19u);  // "fp_" + 16 hex
}

TEST(SystemFingerprint, AnEmptyModelNameStillProducesOne) {
    const std::string f = system_fingerprint("");
    EXPECT_EQ(f.rfind("fp_", 0), 0u);
    EXPECT_NE(f, system_fingerprint("x"));
}

// ---------------------------------------------------------------------------
// The Anthropic error envelope (#1551, #1556, #1561)
// ---------------------------------------------------------------------------

TEST(AnthropicEnvelope, PathDecidesTheShape) {
    EXPECT_TRUE(is_anthropic_path("/v1/messages"));
    EXPECT_TRUE(is_anthropic_path("/v1/messages/count_tokens"));
    EXPECT_FALSE(is_anthropic_path("/v1/chat/completions"));
    EXPECT_FALSE(is_anthropic_path("/v1/completions"));
}

// A 429 came back in the OpenAI shape on /v1/messages, so an Anthropic SDK
// could not classify it: no top-level "type":"error" (#1551).
TEST(AnthropicEnvelope, DialectErrorPicksTheRightWrapper) {
    httplib::Response anth;
    send_dialect_error(anth, "/v1/messages", 429, "rate_limit_error", "overloaded_error", "busy");
    json a = json::parse(anth.body);
    EXPECT_EQ(a["type"], "error");
    EXPECT_EQ(a["error"]["type"], "overloaded_error");
    EXPECT_EQ(anth.status, 429);

    httplib::Response oai;
    send_dialect_error(oai, "/v1/chat/completions", 429, "rate_limit_error", "overloaded_error", "busy");
    json o = json::parse(oai.body);
    EXPECT_FALSE(o.contains("type"));
    EXPECT_EQ(o["error"]["type"], "rate_limit_error");
}

TEST(AnthropicEnvelope, RequestIdRidesBodyAndHeader) {
    httplib::Response res;
    send_anthropic_error(res, 500, "api_error", "boom", "req_imp_0000000000000001");
    json j = json::parse(res.body);
    EXPECT_EQ(j["request_id"], "req_imp_0000000000000001");
    EXPECT_EQ(res.get_header_value("request-id"), "req_imp_0000000000000001");
}

TEST(AnthropicEnvelope, NoRequestIdMeansNoKeyAndNoHeader) {
    httplib::Response res;
    send_anthropic_error(res, 400, "invalid_request_error", "bad");
    json j = json::parse(res.body);
    EXPECT_FALSE(j.contains("request_id"));
    EXPECT_FALSE(res.has_header("request-id"));
}

// server_error and capacity_error are this server's inventions; neither is an
// Anthropic error type, and both reached SDK clients verbatim (#1556).
TEST(AnthropicEnvelope, TypeTranslationCoversTheInventedOnes) {
    EXPECT_STREQ(anthropic_error_type_for("server_error", 500), "api_error");
    EXPECT_STREQ(anthropic_error_type_for("capacity_error", 503), "overloaded_error");
    // The name decides, not the status: at 500 the fallback would answer
    // api_error anyway, so only a 4xx proves the mapping is doing the work.
    EXPECT_STREQ(anthropic_error_type_for("server_error", 400), "api_error");
    EXPECT_STREQ(anthropic_error_type_for("capacity_error", 429), "overloaded_error");
    // Already-valid types pass through.
    EXPECT_STREQ(anthropic_error_type_for("invalid_request_error", 400), "invalid_request_error");
    EXPECT_STREQ(anthropic_error_type_for("rate_limit_error", 429), "rate_limit_error");
    EXPECT_STREQ(anthropic_error_type_for("not_found_error", 404), "not_found_error");
    // Unknown: the status decides, so nothing outside the set can escape.
    EXPECT_STREQ(anthropic_error_type_for("something_new", 500), "api_error");
    EXPECT_STREQ(anthropic_error_type_for("something_new", 422), "invalid_request_error");
    EXPECT_STREQ(anthropic_error_type_for("", 500), "api_error");
}

// ---------------------------------------------------------------------------
// What /v1/models may advertise (#1542)
// ---------------------------------------------------------------------------

TEST(ServableContext, ThePoolWinsWhenItIsSmaller) {
    // The reported case: resolver planned 97204, the pool was clamped to 52256.
    EXPECT_EQ(servable_context_tokens(97204, 52256), 52256);
}

TEST(ServableContext, ThePlanStandsWhenThePoolIsLarger) {
    EXPECT_EQ(servable_context_tokens(131072, 209408), 131072);
    EXPECT_EQ(servable_context_tokens(4096, 4096), 4096);
}

// A pool whose size could not be read must not silently advertise zero.
TEST(ServableContext, UnknownCapacityLeavesThePlanAlone) {
    EXPECT_EQ(servable_context_tokens(8192, -1), 8192);
    EXPECT_EQ(servable_context_tokens(8192, 0), 8192);
}

// A growable pool advertises its ceiling, not the 25 % it committed at start:
// Qwen3.8-27B-NVFP4 on v0.40.0 came up at 875 of 13264 blocks and /v1/models
// said 14000 tokens while a 16860-token prompt was served after one growth.
TEST(ServableContext, GrowablePoolAdvertisesItsCeiling) {
    EXPECT_EQ(kv_capacity_ceiling_tokens(875, 13264, 16), 13264LL * 16);
    EXPECT_EQ(servable_context_tokens(131072, kv_capacity_ceiling_tokens(875, 13264, 16)), 131072);
}

// A fixed pool has ceiling == total; a rescue-floor pool that cannot grow keeps
// reporting the floor (#1542 still holds there).
TEST(ServableContext, FixedPoolAdvertisesWhatItHolds) {
    EXPECT_EQ(kv_capacity_ceiling_tokens(3266, 3266, 16), 3266LL * 16);
    EXPECT_EQ(kv_capacity_ceiling_tokens(16, 16, 32), 512);
    EXPECT_EQ(servable_context_tokens(131072, kv_capacity_ceiling_tokens(16, 16, 32)), 512);
    // ceiling below total never happens; the larger of the two is what it holds.
    EXPECT_EQ(kv_capacity_ceiling_tokens(100, 0, 16), 1600);
}

// ---------------------------------------------------------------------------
// Latency histogram ladders (#1577)
// ---------------------------------------------------------------------------

// Defect: inter-token latency was observed on the request-duration ladder whose first bucket
// is 5 ms; imp decodes at 300-450 tok/s (2.2-3.3 ms/token), so every observation fell in
// bucket 0 and histogram_quantile returned a function of the bounds, not the data.
TEST(LatencyLadder, TheSecondsLadderCannotResolveInterTokenLatency) {
    LatencyHistogram seconds;  // the shared ladder, as ITL used to use it
    for (double tok_per_s : {300.0, 350.0, 400.0, 450.0})
        seconds.observe(1.0 / tok_per_s);
    // All four in the first bucket: indistinguishable.
    EXPECT_EQ(seconds.buckets[0].load(), 4);
}

TEST(LatencyLadder, TheItlLadderSeparatesThoseSameValues) {
    LatencyHistogram itl{LatencyHistogram::kItlBounds};
    for (double tok_per_s : {300.0, 350.0, 400.0, 450.0})
        itl.observe(1.0 / tok_per_s);
    // 2.22 / 2.50 / 2.86 / 3.33 ms against bounds 2 ms and 3 ms: the values
    // land in different buckets, which is what makes a quantile mean anything.
    EXPECT_EQ(itl.buckets[2].load(), 0);  // le = 2 ms
    EXPECT_EQ(itl.buckets[3].load(), 3);  // le = 3 ms
    EXPECT_EQ(itl.buckets[4].load(), 4);  // le = 5 ms
    EXPECT_EQ(itl.count.load(), 4);
}

TEST(LatencyLadder, DefaultConstructionKeepsTheSecondsLadder) {
    LatencyHistogram h;
    EXPECT_EQ(h.bounds, LatencyHistogram::kSecondsBounds);
    LatencyHistogram i{LatencyHistogram::kItlBounds};
    EXPECT_EQ(i.bounds, LatencyHistogram::kItlBounds);
}

// Cumulative, so a bucket count is "at most this", and the sum is in seconds.
TEST(LatencyLadder, BucketsAreCumulativeAndTheSumIsSeconds) {
    LatencyHistogram h;
    h.observe(0.02);
    h.observe(2.0);
    EXPECT_EQ(h.buckets[0].load(), 0);  // le = 0.005
    EXPECT_EQ(h.buckets[2].load(), 1);  // le = 0.025
    EXPECT_EQ(h.buckets[8].load(), 2);  // le = 2.5
    EXPECT_EQ(h.count.load(), 2);
    EXPECT_NEAR(h.sum_us.load() / 1e6, 2.02, 1e-6);
}

// A negative reading is a clock going backwards, not a fast request.
TEST(LatencyLadder, NegativeObservationsClampToZero) {
    LatencyHistogram h;
    h.observe(-1.0);
    EXPECT_EQ(h.buckets[0].load(), 1);
    EXPECT_EQ(h.sum_us.load(), 0);
}

// AUDIT_ARCH_2026 E-2: --max-concurrent admitted on a queue-depth read with
// nothing between the read and the submit. The gate is one atomic.
TEST(InflightGate, RefusesTheLimitPlusOneAndAdmitsAgainAfterLeave) {
    InflightGate g;
    EXPECT_TRUE(g.try_enter(2));
    EXPECT_TRUE(g.try_enter(2));
    EXPECT_FALSE(g.try_enter(2)) << "the third must be refused";
    EXPECT_EQ(g.inflight(), 2) << "a refused entry must not be counted";
    g.leave();
    EXPECT_TRUE(g.try_enter(2));
    EXPECT_TRUE(g.try_enter(0)) << "0 means unlimited";
    EXPECT_TRUE(g.try_enter(-1)) << "negative means unlimited";
}

TEST(InflightGate, ConcurrentEntriesNeverExceedTheLimit) {
    // 64 threads race for 8 slots: exactly 8 get in, and the count reads 8
    // while they hold, 0 once they leave. The depth-read version of this
    // check admitted every racer.
    InflightGate g;
    constexpr int kLimit = 8, kThreads = 64;
    std::atomic<int> admitted{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> ts;
    for (int i = 0; i < kThreads; i++) {
        ts.emplace_back([&] {
            while (!go.load())
                std::this_thread::yield();
            if (g.try_enter(kLimit))
                admitted.fetch_add(1);
        });
    }
    go.store(true);
    for (auto& t : ts)
        t.join();
    EXPECT_EQ(admitted.load(), kLimit);
    EXPECT_EQ(g.inflight(), kLimit);
    for (int i = 0; i < kLimit; i++)
        g.leave();
    EXPECT_EQ(g.inflight(), 0);
}

// ---------------------------------------------------------------------------
// #2408 - --max-queued-tokens: admission by queued prompt tokens
// ---------------------------------------------------------------------------

TEST(QueuedTokenGate, AdmitsUnderAndAtTheCapRefusesOver) {
    QueuedTokenGate g;
    EXPECT_TRUE(g.try_reserve(600, 1000));
    EXPECT_TRUE(g.try_reserve(400, 1000)) << "600 + 400 == cap is admitted";
    EXPECT_FALSE(g.try_reserve(1, 1000)) << "1000 + 1 > cap";
    EXPECT_EQ(g.queued(), 1000) << "a refused reservation must not be counted";
    g.release(400);
    EXPECT_TRUE(g.try_reserve(400, 1000));
    EXPECT_EQ(g.queued(), 1000);
}

TEST(QueuedTokenGate, MixedSizesOneHugePromptBlocksSmallOnesBehindIt) {
    QueuedTokenGate g;
    EXPECT_TRUE(g.try_reserve(30000, 32768));
    EXPECT_TRUE(g.try_reserve(2000, 32768));
    EXPECT_FALSE(g.try_reserve(1000, 32768)) << "32000 + 1000 > 32768";
    EXPECT_TRUE(g.try_reserve(768, 32768)) << "32000 + 768 == cap";
    EXPECT_FALSE(g.try_reserve(1, 32768));
    g.release(30000);
    EXPECT_TRUE(g.try_reserve(20000, 32768)) << "2768 + 20000 fits once the big prompt left";
    EXPECT_EQ(g.queued(), 22768);
}

TEST(QueuedTokenGate, EmptyQueueAdmitsAPromptOverTheCap) {
    // A lone prompt over the cap would 429 forever; its size is --max-input-tokens' job.
    QueuedTokenGate g;
    EXPECT_TRUE(g.try_reserve(5000, 1000));
    EXPECT_FALSE(g.try_reserve(1, 1000));
}

TEST(QueuedTokenGate, CapZeroIsOffButStillCounts) {
    QueuedTokenGate g;
    EXPECT_TRUE(g.try_reserve(1000000, 0));
    EXPECT_TRUE(g.try_reserve(1000000, 0));
    EXPECT_TRUE(g.try_reserve(5, -1)) << "negative means off";
    EXPECT_EQ(g.queued(), 2000005) << "the /metrics gauge reads it with the cap off";
}

TEST(QueuedTokenGate, LeaseReleasesOnceAndOnDestruction) {
    QueuedTokenGate g;
    {
        auto lease = reserve_queued_tokens(g, 700, 1000);
        ASSERT_NE(lease, nullptr);
        EXPECT_EQ(g.queued(), 700);
        EXPECT_EQ(reserve_queued_tokens(g, 301, 1000), nullptr);
        EXPECT_EQ(g.queued(), 700) << "a refused lease counts nothing";
        lease->release();  // worker: first output token
        EXPECT_EQ(g.queued(), 0);
        lease->release();  // a second release must not go negative
        EXPECT_EQ(g.queued(), 0);
        auto second = reserve_queued_tokens(g, 900, 1000);
        ASSERT_NE(second, nullptr);
    }  // `second` destroyed without release(): handler exit before the first token
    EXPECT_EQ(g.queued(), 0);
}

TEST(QueuedTokenGate, ConcurrentReservationsNeverExceedTheCap) {
    // 64 threads x 100 tokens for a 1000-token cap: exactly 10 fit.
    QueuedTokenGate g;
    g.try_reserve(100, 1000);  // non-empty queue, so the empty-queue rule is out of play
    std::atomic<int> admitted{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> ts;
    ts.reserve(64);
    for (int i = 0; i < 64; i++) {
        ts.emplace_back([&] {
            while (!go.load())
                std::this_thread::yield();
            if (g.try_reserve(100, 1000))
                admitted.fetch_add(1);
        });
    }
    go.store(true);
    for (auto& t : ts)
        t.join();
    EXPECT_EQ(admitted.load(), 9);
    EXPECT_EQ(g.queued(), 1000);
}

TEST(QueuedTokenGate, RefusalIs429OverloadedWithRetryAfterInEachDialect) {
    QueuedTokenGate g;
    auto big = reserve_queued_tokens(g, 900, 1000);
    auto keep = reserve_queued_tokens(g, 50, 1000);
    for (const char* path : {"/v1/chat/completions", "/v1/completions", "/infill", "/v1/responses"}) {
        httplib::Response res;
        EXPECT_EQ(admit_queued_tokens(path, res, g, 100, 1000), nullptr) << path;
        EXPECT_EQ(res.status, 429) << path;
        EXPECT_EQ(res.get_header_value("Retry-After"), "1") << path;
        const auto j = nlohmann::ordered_json::parse(res.body);
        EXPECT_EQ(j["error"]["type"], "rate_limit_error") << path;
        EXPECT_FALSE(j.contains("type")) << path << ": OpenAI envelope has no top-level type";
    }
    httplib::Response res;
    EXPECT_EQ(admit_queued_tokens("/v1/messages", res, g, 100, 1000), nullptr);
    EXPECT_EQ(res.status, 429);
    EXPECT_EQ(res.get_header_value("Retry-After"), "1");
    const auto j = nlohmann::ordered_json::parse(res.body);
    EXPECT_EQ(j["type"], "error");
    EXPECT_EQ(j["error"]["type"], "overloaded_error");
    EXPECT_EQ(g.queued(), 950) << "refusals count nothing";
    big.reset();  // the 900-token prompt reached its first token

    httplib::Response ok;
    auto lease = admit_queued_tokens("/v1/chat/completions", ok, g, 950, 1000);
    ASSERT_NE(lease, nullptr) << "50 + 950 == cap";
    EXPECT_FALSE(ok.has_header("Retry-After"));
}

// ---------------------------------------------------------------------------
// Audit S-1: JSON nested inside a request string, depth bound 100
// ---------------------------------------------------------------------------

std::string nested_array(int depth) { return std::string(depth, '[') + std::string(depth, ']'); }

TEST(ParseBounded, AcceptsTheBoundAndDiscardsOneLevelPast) {
    EXPECT_TRUE(parse_bounded(R"({"path":"a","n":[1,2]})").is_object());
    EXPECT_TRUE(parse_bounded(nested_array(kMaxBodyNesting)).is_array());
    EXPECT_TRUE(parse_bounded(nested_array(kMaxBodyNesting + 1)).is_discarded());
    EXPECT_TRUE(parse_bounded(nested_array(200000)).is_discarded());
    EXPECT_TRUE(parse_bounded("{not json").is_discarded()) << "malformed stays discarded";
    // Brackets inside a string are text, same rule as the body guard.
    EXPECT_TRUE(parse_bounded("\"" + std::string(200000, '[') + "\"").is_string());
}

struct ParsedChat {
    bool ok = false;
    int status = 0;
    std::string body;
    std::vector<imp::ChatMessage> msgs;
    std::string image_error;
    size_t videos = 0;
};

ParsedChat parse_chat(ServerState& state, const nlohmann::ordered_json& body) {
    httplib::Request req;
    req.body = body.dump();
    httplib::Response res;
    ChatRequestContext ctx;
    ParsedChat out;
    out.ok = parse_chat_request_params(req, res, state, ctx);
    out.status = res.status;
    out.body = res.body;
    out.msgs = ctx.params.chat_msgs;
    out.image_error = ctx.params.image_error;
    out.videos = ctx.params.videos.size();
    return out;
}

TEST(AssistantHistory, ReasoningSurvivesContentParts) {
    auto state = std::make_unique<ServerState>();
    const ParsedChat p = parse_chat(
        *state, {{"model", "m"},
                 {"messages",
                  {{{"role", "user"}, {"content", "hi"}},
                   {{"role", "assistant"},
                    {"reasoning_content", "because"},
                    {"content", nlohmann::ordered_json::array({{{"type", "text"}, {"text", "yes"}}})}},
                   {{"role", "user"}, {"content", "why"}}}}});
    ASSERT_TRUE(p.ok) << p.body;
    ASSERT_EQ(p.msgs.size(), 3u);
    EXPECT_EQ(p.msgs[1].content, "yes");
    EXPECT_EQ(p.msgs[1].reasoning_content, "because");
}

// The audit body: an assistant turn whose tool_calls arguments string holds 200000 balanced levels.
// json::parse accepted it and dump() recursed once per level (stack overflow, process gone).
nlohmann::ordered_json deep_arguments_body() {
    const nlohmann::ordered_json call = {{"id", "c"},
                                         {"type", "function"},
                                         {"function", {{"name", "f"}, {"arguments", nested_array(200000)}}}};
    return {{"model", "m"},
            {"messages",
             {{{"role", "user"}, {"content", "hi"}},
              {{"role", "assistant"}, {"tool_calls", nlohmann::ordered_json::array({call})}},
              {{"role", "tool"}, {"tool_call_id", "c"}, {"content", "ok"}}}}};
}

TEST(DeepToolCallArguments, FamilyReplayKeepsTheStringLikeMalformedArguments) {
    auto state = std::make_unique<ServerState>();  // no template: ChatML replay
    const ParsedChat p = parse_chat(*state, deep_arguments_body());
    ASSERT_TRUE(p.ok) << p.body;
    ASSERT_GE(p.msgs.size(), 2u);
    EXPECT_EQ(p.msgs[1].role, "assistant");
    EXPECT_NE(p.msgs[1].content.find(R"("arguments":")" + std::string(64, '[')), std::string::npos)
        << "the arguments must replay as the client's string";
}

TEST(DeepToolCallArguments, RawTemplateKeepsTheStringInToolCalls) {
    auto state = std::make_unique<ServerState>();
    ASSERT_TRUE(state->chat_tpl.init(imp::ChatTemplateFamily::RAW, imp::Tokenizer{}));
    state->have_template = true;
    const ParsedChat p = parse_chat(*state, deep_arguments_body());
    ASSERT_TRUE(p.ok) << p.body;
    ASSERT_GE(p.msgs.size(), 2u);
    const auto calls = nlohmann::ordered_json::parse(p.msgs[1].tool_calls_json);
    ASSERT_TRUE(calls.is_array());
    EXPECT_TRUE(calls[0]["function"]["arguments"].is_string());
    // A shallow arguments string still becomes an object (vLLM behaviour for RAW templates).
    auto shallow = deep_arguments_body();
    shallow["messages"][1]["tool_calls"][0]["function"]["arguments"] = R"({"a":[1]})";
    const ParsedChat q = parse_chat(*state, shallow);
    ASSERT_TRUE(q.ok) << q.body;
    EXPECT_TRUE(
        nlohmann::ordered_json::parse(q.msgs[1].tool_calls_json)[0]["function"]["arguments"].is_object());
}

// ---------------------------------------------------------------------------
// Audit S-5: video parts and frames counted before any frame is read
// ---------------------------------------------------------------------------

nlohmann::ordered_json video_body(int parts, int frames_per_part) {
    const nlohmann::ordered_json part = {{"type", "video"},
                                         {"video",
                                          std::vector<std::string>(static_cast<size_t>(frames_per_part),
                                                                   "data:image/png;base64,AAAA")},
                                         {"fps", 2}};
    return {{"model", "m"},
            {"messages",
             {{{"role", "user"},
               {"content", std::vector<nlohmann::ordered_json>(static_cast<size_t>(parts), part)}}}}};
}

TEST(VideoBudget, PartsOverTheImageCapAre400) {
    auto state = std::make_unique<ServerState>();  // max_images 8
    const ParsedChat p = parse_chat(*state, video_body(9, 2));
    EXPECT_FALSE(p.ok);
    EXPECT_EQ(p.status, 400);
    EXPECT_NE(p.body.find("more than 8 video parts"), std::string::npos) << p.body;
    EXPECT_TRUE(parse_chat(*state, video_body(8, 2)).ok) << "8 parts is the cap, not over it";
}

TEST(VideoBudget, FramesOverTheRequestBudgetAre400) {
    auto state = std::make_unique<ServerState>();  // max_video_frames 768
    // Two parts of 400 frames: each legal alone (2..768), 800 together.
    const ParsedChat p = parse_chat(*state, video_body(2, 400));
    EXPECT_FALSE(p.ok);
    EXPECT_EQ(p.status, 400);
    EXPECT_NE(p.body.find("800 video frames"), std::string::npos) << p.body;
    EXPECT_TRUE(parse_chat(*state, video_body(1, 768)).ok) << "one full video fits the default";
    state->max_video_frames = 0;
    EXPECT_TRUE(parse_chat(*state, video_body(2, 400)).ok) << "0 = no frame cap";
}

TEST(VideoBudget, RefusedBeforeAnyFrameIsRead) {
    auto state = std::make_unique<ServerState>();
    state->max_video_frames = 4;
    // Remote frames without --allow-remote-images: a read sets image_error, so an empty one after the
    // refusal proves no frame was read (a check after the read loop leaves it set).
    auto body = video_body(1, 5);
    for (auto& f : body["messages"][0]["content"][0]["video"])
        f = "http://198.51.100.1/frame.png";
    const ParsedChat p = parse_chat(*state, body);
    EXPECT_FALSE(p.ok);
    EXPECT_NE(p.body.find("--max-video-frames-per-request"), std::string::npos) << p.body;
    EXPECT_EQ(p.image_error, "") << "a frame was read before the budget refusal";
    EXPECT_EQ(p.videos, 0u);
    // Control: within the budget the same frames are read and fail.
    state->max_video_frames = 5;
    const ParsedChat q = parse_chat(*state, body);
    EXPECT_NE(q.image_error, "");
}

}  // namespace

namespace {

ParsedChat parse_chat_raw(ServerState& state, const std::string& raw) {
    httplib::Request req;
    req.body = raw;
    httplib::Response res;
    ChatRequestContext ctx;
    ParsedChat out;
    out.ok = parse_chat_request_params(req, res, state, ctx);
    out.status = res.status;
    out.body = res.body;
    return out;
}

constexpr const char* kMsgs = R"("messages":[{"role":"user","content":"hi"}])";

// ---------------------------------------------------------------------------
// Audit S-7: every handler logs the rate-limit identity, never the raw X-Forwarded-For
// ---------------------------------------------------------------------------

TEST(ClientKey, IgnoresForwardedForFromAnUntrustedPeer) {
    auto state = std::make_unique<ServerState>();
    httplib::Request req;
    req.remote_addr = "203.0.113.7";
    req.set_header("X-Forwarded-For", "198.51.100.1");
    EXPECT_EQ(state->client_key(req), "203.0.113.7");
    state->rate_limiter.trusted_proxies.insert("203.0.113.7");
    EXPECT_EQ(state->client_key(req), "198.51.100.1");
}

// ---------------------------------------------------------------------------
// Audit S-13: the --log-requests file holds full prompts: created 0600, not 0666 & ~umask
// ---------------------------------------------------------------------------

TEST(RequestLog, NewFileIsOwnerOnly) {
    const std::string path = testing::TempDir() + "imp_request_log_mode.jsonl";
    std::remove(path.c_str());
    const mode_t old_mask = ::umask(022);
    {
        RequestLogger log;
        ASSERT_TRUE(log.open(path));
        log.log(json{{"k", 1}});
    }
    ::umask(old_mask);
    struct stat st{};
    ASSERT_EQ(::stat(path.c_str(), &st), 0);
    EXPECT_EQ(st.st_mode & 0777, 0600u);
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------
// Audit S-10: server ids address POST /v1/requests/{id}/end_thinking: not guessable
// ---------------------------------------------------------------------------

TEST(RequestIds, CarryRandomBitsBesideTheCounter) {
    auto state = std::make_unique<ServerState>();
    state->next_id.store(41);
    const std::string a = make_completion_id(*state);
    state->next_id.store(41);
    const std::string b = make_completion_id(*state);
    EXPECT_TRUE(a.starts_with("imp-41-")) << a;
    EXPECT_EQ(a.size(), std::string("imp-41-").size() + 16) << a;
    EXPECT_NE(a, b) << "same counter, same id: guessable";
    EXPECT_NE(imp_server::anthropic::make_message_id(7), imp_server::anthropic::make_message_id(7));
}

// ---------------------------------------------------------------------------
// Audit S-15: integer fields are range-checked before any float-to-int cast
// ---------------------------------------------------------------------------

TEST(IntegerFields, OutOfIntRangeFractionalAndWrappingValuesAre400) {
    auto state = std::make_unique<ServerState>();
    struct Case {
        const char* field;
        const char* value;
        const char* message;
    };
    const Case cases[] = {
        {"n", "1e10", "\"n\" must be between 1 and 4."},
        {"n", "4294967297", "\"n\" must be between 1 and 4."},  // get<int>() wrapped it to 1
        {"n", "2.7", "\"n\" must be an integer"},               // get<int>() truncated it to 2
        {"max_tokens", "1e10", "\"max_tokens\" must be at most 2147483647"},
        {"max_tokens", "4294967297", "\"max_tokens\" must be at most 2147483647"},
        {"max_tokens", "-1e300", "\"max_tokens\" must be at least 1"},
        {"max_tokens", "0", "\"max_tokens\" must be at least 1"},
        {"max_completion_tokens", "1e308", "\"max_completion_tokens\" must be at most 2147483647"},
        {"max_completion_tokens", "16.5", "\"max_completion_tokens\" must be an integer"},
    };
    for (const auto& c : cases) {
        const ParsedChat p = parse_chat_raw(*state, std::string("{\"model\":\"m\",") + kMsgs + ",\"" +
                                                        c.field + "\":" + c.value + "}");
        EXPECT_FALSE(p.ok) << c.field << "=" << c.value;
        EXPECT_EQ(p.status, 400) << c.field << "=" << c.value;
        EXPECT_NE(p.body.find(nlohmann::ordered_json(c.message).dump().substr(1)), std::string::npos)
            << c.field << "=" << c.value << ": " << p.body;
    }
    // An integral float is still an integer (pydantic lax mode, vLLM).
    EXPECT_TRUE(
        parse_chat_raw(*state, std::string("{\"model\":\"m\",") + kMsgs + R"(,"max_tokens":16.0})").ok);
    EXPECT_TRUE(parse_chat_raw(*state, std::string("{\"model\":\"m\",") + kMsgs + R"(,"n":2})").ok);
}

// ---------------------------------------------------------------------------
// Audit S-17: extreme floats on repetition_penalty and video fps / timestamps (1e400 never parses: 406)
// ---------------------------------------------------------------------------

TEST(ExtremeFloats, RepetitionPenaltyPastTheCapIs400) {
    auto state = std::make_unique<ServerState>();
    for (const char* v : {"1e308", "1e300", "10001"}) {
        const ParsedChat p = parse_chat_raw(*state, std::string("{\"model\":\"m\",") + kMsgs +
                                                        ",\"repetition_penalty\":" + v + "}");
        EXPECT_FALSE(p.ok) << v;
        EXPECT_EQ(p.status, 400) << v;
        EXPECT_NE(p.body.find("repetition_penalty"), std::string::npos) << p.body;
    }
    EXPECT_TRUE(
        parse_chat_raw(*state, std::string("{\"model\":\"m\",") + kMsgs + R"(,"repetition_penalty":10000})")
            .ok);
}

TEST(ExtremeFloats, VideoFrameTimesMustBeFinite) {
    auto state = std::make_unique<ServerState>();
    const std::string frames = R"(["data:image/png;base64,AAAA","data:image/png;base64,AAAA"])";
    const auto video = [&](const std::string& timing) {
        return std::string(R"({"model":"m","messages":[{"role":"user","content":[{"type":"video","video":)") +
               frames + "," + timing + "}]}]}";
    };
    for (const char* timing : {R"("fps":1e-300)", R"("timestamps":[0,1e308])", R"("timestamps":[0,2e6])"}) {
        const ParsedChat p = parse_chat_raw(*state, video(timing));
        EXPECT_FALSE(p.ok) << timing;
        EXPECT_EQ(p.status, 400) << timing;
        EXPECT_NE(p.body.find("video frame times"), std::string::npos) << timing << ": " << p.body;
    }
    EXPECT_TRUE(parse_chat_raw(*state, video(R"("fps":0.5)")).ok);
    EXPECT_TRUE(parse_chat_raw(*state, video(R"("timestamps":[0,1.5])")).ok);
}

}  // namespace

// ---------------------------------------------------------------------------
// B-191: one rule per field across the endpoints
// ---------------------------------------------------------------------------

TEST(OneRulePerField, MaxNIsTheOnlyCapOnN) {
    auto state = std::make_unique<ServerState>();
    auto parse_n = [&](int cap, int n) {
        state->max_n = cap;
        return parse_chat_raw(*state,
                              std::string("{\"model\":\"m\",") + kMsgs + ",\"n\":" + std::to_string(n) + "}");
    };
    EXPECT_TRUE(parse_n(2, 2).ok);
    EXPECT_NE(parse_n(2, 3).body.find("must be between 1 and 2."), std::string::npos);
    EXPECT_TRUE(parse_n(8, 8).ok) << "--max-n above 4 had no effect";
    EXPECT_TRUE(parse_n(0, 100).ok) << "0 = unlimited";
    EXPECT_EQ(parse_n(0, 0).status, 400);
}

TEST(OneRulePerField, PredictionReadsStringsAndTextParts) {
    using J = nlohmann::ordered_json;
    auto text = [](const char* prediction) {
        return parse_prediction_text(J::parse(std::string("{\"prediction\":") + prediction + "}"));
    };
    EXPECT_EQ(text(R"({"type":"content","content":"ab"})"), "ab");
    EXPECT_EQ(text(R"({"content":[{"type":"text","text":"a"},{"type":"image"},{"type":"text","text":"b"}]})"),
              "ab");
    EXPECT_EQ(text(R"({"type":"other","content":"ab"})"), "");
    EXPECT_EQ(text(R"("ab")"), "");
}

TEST(OneRulePerField, AnthropicEnvelopeTranslatesTypeAndRepeatsTheRequestId) {
    httplib::Response res;
    send_json_error(res, 503, "server_error", "suspended", "model", "engine_suspended");
    res.set_header("Retry-After", "5");
    forward_as_anthropic_error(res, res, "req_imp_1");  // the streaming route rewrites its own answer
    const auto body = nlohmann::ordered_json::parse(res.body);
    EXPECT_EQ(res.status, 503);
    EXPECT_EQ(body["type"], "error");
    EXPECT_EQ(body["error"]["type"], "api_error");
    EXPECT_EQ(body["error"]["message"], "suspended");
    EXPECT_EQ(body["error"]["code"], "engine_suspended");
    EXPECT_EQ(body["request_id"], "req_imp_1");
    EXPECT_EQ(res.get_header_value_count("Retry-After"), 1u);
}

TEST(OneRulePerField, CountTokensErrorsCarryTheRequestIdOnce) {
    auto state = std::make_unique<ServerState>();
    httplib::Request req;
    req.path = "/v1/messages/count_tokens";
    req.body = "[1]";
    httplib::Response res;
    handle_count_tokens(req, res, *state);
    const auto body = nlohmann::ordered_json::parse(res.body);
    EXPECT_EQ(res.status, 400);
    EXPECT_EQ(res.get_header_value_count("request-id"), 1u);
    EXPECT_EQ(body["request_id"], res.get_header_value("request-id"));
}

TEST(OneRulePerField, MessagesForwardsMaxCompletionTokensUnlessMaxTokensIsSet) {
    using J = nlohmann::ordered_json;
    J body = {{"model", "m"}, {"messages", J::array()}, {"max_completion_tokens", 7}};
    EXPECT_EQ(parse_max_tokens_field(imp_server::anthropic::anthropic_to_openai_body(body), -1), 7);
    body["max_tokens"] = 5;
    EXPECT_EQ(parse_max_tokens_field(imp_server::anthropic::anthropic_to_openai_body(body), -1), 5);
}

// B-227: /v1/rerank scored prompts above --max-input-tokens; every scoring and embedding route shares this
// check.
TEST(TokensWithinLimits, OperatorLimitThenContextThenPass) {
    auto status = [](int n, int max_input, int max_seq) {
        httplib::Response res;
        const bool ok = tokens_within_limits(res, n, max_input, max_seq, "documents");
        EXPECT_EQ(ok, res.body.empty());
        if (!ok) {
            const auto err = nlohmann::json::parse(res.body)["error"];
            EXPECT_EQ(err["code"], "context_length_exceeded");
            EXPECT_EQ(err["param"], "documents");
        }
        return ok ? 200 : res.status;
    };
    EXPECT_EQ(status(5000, 1000, 8192), 400);
    EXPECT_EQ(status(9000, 0, 8192), 400);
    EXPECT_EQ(status(1000, 1000, 8192), 200);
    EXPECT_EQ(status(9000, 0, 0), 200);  // 0 = no such limit
}
