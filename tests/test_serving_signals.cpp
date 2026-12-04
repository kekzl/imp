// AUDIT_ARCH_2026 dispatch #7 (C-1,C-5,C-6), through the server's real BatchingEngine: a
// decode that runs the KV pool dry must finish "capacity", never "cancelled" (client-gone);
// queue_ms/waiting-running split are visible during max_batch_size/KV admission wait;
// per-request speculation counters reach the request object. Requires IMP_TEST_MODEL.
#include <gtest/gtest.h>
#include "imp/imp.h"
#include "api/imp_internal.h"
#include "batching_engine.h"
#include "memory/kv_cache.h"
#include "model/model.h"
#include "model/tokenizer.h"
#include "runtime/config.h"
#include "core/config/kv_cache.h"
#include "runtime/engine.h"
#include "exec/executor.h"
#include "test_models.h"
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <algorithm>
#include <set>
#include <thread>
#include <vector>

namespace {

const char* model_path() {
    return imp_test::env_cstr_or(imp_test::kEnvModel, "/models/Qwen3-8B-NVFP4-cortecs");
}

bool model_exists() {
    FILE* f = std::fopen(model_path(), "r");
    if (!f)
        return false;
    std::fclose(f);
    return true;
}

struct Served {
    std::shared_ptr<ServerRequest> sr;
    std::string finish{};
    int tokens = 0;
};

std::shared_ptr<ServerRequest> make_request(ImpContext ctx, const std::string& prompt, int max_tokens,
                                            float temperature) {
    auto sr = std::make_shared<ServerRequest>();
    sr->request = std::make_shared<imp::Request>();
    sr->request->input_tokens = ctx->engine->model()->tokenizer()->encode(prompt);
    sr->request->max_tokens = max_tokens;
    sr->request->temperature = temperature;
    sr->request->ignore_eos = true;
    return sr;
}

// The request's last event can arrive before the step that sent it publishes its counters; a publish
// after this call started (the step's end, or the 10 ms idle tick) carries that step. Without a
// stepping thread nothing publishes and the snapshot is already current: 200 ms, then the latest.
imp::EngineMetricsSnapshot settled(const imp::Engine* engine) {
    const uint64_t p0 = engine->metrics_snapshot().publishes;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
    while (engine->metrics_snapshot().publishes == p0 && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return engine->metrics_snapshot();
}

// Pops every event of one request; false when the deadline passes first.
bool drain(Served& r, int timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    TokenEvent ev{};
    for (;;) {
        if (r.sr->pop_token(ev, 500)) {
            if (ev.token_id >= 0)
                r.tokens++;
            if (ev.is_last) {
                r.finish = ev.finish_reason ? ev.finish_reason : "";
                return true;
            }
        }
        if (std::chrono::steady_clock::now() > deadline)
            return false;
    }
}

struct Loaded {
    ImpModel model = nullptr;
    ImpContext ctx = nullptr;
    ~Loaded() {
        if (ctx)
            imp_context_free(ctx);
        if (model)
            imp_model_free(model);
    }
    bool open(int max_batch_size, size_t kv_blocks, bool streaming_kv_auto = false,
              const char* kv_dtype = "fp16", int streaming_window = 0) {
        if (imp_model_load(model_path(), imp_test::model_format(model_path()), &model) != IMP_SUCCESS)
            return false;
        if (streaming_kv_auto) {
            // The resolver picks FP8 KV for Qwen3 on its own ("auto"). The F16
            // valve test pins F16 the way an operator would; the quantised valve
            // test keeps the resolver's choice.
            imp::RuntimeConfig rc;
            rc.kv_cache->dtype = kv_dtype;
            imp::set_pending_runtime_config(rc);
        }
        ImpConfig config = imp_config_default();
        config.max_seq_len = 1024;
        config.max_batch_size = max_batch_size;
        config.kv_cache_max_blocks = kv_blocks;
        // The eviction valve would answer pressure by dropping context
        // instead of cancelling; the typed cancel is what this file tests.
        // The two tests of the valve itself opt in.
        config.streaming_kv_auto = streaming_kv_auto ? 1 : 0;
        config.streaming_kv_enabled = 0;
        config.streaming_kv_window = streaming_window;
        return imp_context_create(model, &config, &ctx) == IMP_SUCCESS;
    }
};

std::string long_prompt() {
    std::string p;
    for (int i = 0; i < 4; i++)
        p += "The three primary colors are red, blue, and yellow. Mixing two primary colors "
             "produces a secondary color: red and blue make purple, blue and yellow make green, "
             "and red and yellow make orange. ";
    return p;
}

TEST(ServingSignalsTest, MidDecodeKvExhaustionFinishesAsCapacity) {
    if (!model_exists())
        GTEST_SKIP() << "Model not found: " << model_path();
    Loaded m;
    ASSERT_TRUE(m.open(/*max_batch_size=*/1, /*kv_blocks=*/24));  // 24 x 16 = 384 tokens
    BatchingEngine be;
    be.start(m.ctx);
    // ~120 prompt tokens fit; 600 generated tokens cannot, so the pool runs
    // dry mid-decode and the append fails on the decode path.
    Served r{make_request(m.ctx, long_prompt(), 600, 1.0f)};
    be.submit(r.sr);
    ASSERT_TRUE(drain(r, 180000)) << "the request never finished";
    EXPECT_GT(r.tokens, 0) << "the pool did not even hold the prompt; the cancel must come mid-decode";
    EXPECT_EQ(r.finish, "capacity");
    EXPECT_EQ(r.sr->request->cancel_reason, imp::CancelReason::KvCapacity);
    be.stop();
}

// A request whose prompt + max_tokens fit the pool runs it past 90 % inside the blocks it was
// promised at admission: the valve must stay shut. It used to arm here and evict the request's
// own context (a 112k prompt on a 123k pool lost 108400 tokens and answered wrong).
TEST(ServingSignalsTest, ARequestInsideItsPromiseNeverArmsTheValve) {
    if (!model_exists())
        GTEST_SKIP() << "Model not found: " << model_path();
    Loaded m;
    ASSERT_TRUE(m.open(/*max_batch_size=*/1, /*kv_blocks=*/35, /*streaming_kv_auto=*/true));
    BatchingEngine be;
    be.start(m.ctx);
    auto* engine = m.ctx->engine.get();
    ASSERT_EQ(settled(engine).graph_demotion, imp::GraphDemotionReason::None)
        << "the model must be graph-eligible for this test to say anything";

    Served a{make_request(m.ctx, long_prompt(), 400, 1.0f)};
    be.submit(a.sr);
    ASSERT_TRUE(drain(a, 180000)) << "the request never finished";
    EXPECT_EQ(a.finish, "length")
        << "33 of 35 blocks must fit; a capacity cancel means the pool sizing moved";
    EXPECT_EQ(a.tokens, 400);
    EXPECT_EQ(settled(engine).streaming_kv_auto_enables, 0u) << "the valve fired on a promise the pool keeps";
    EXPECT_EQ(settled(engine).streaming_kv_evicted_blocks, 0u);
    EXPECT_EQ(a.sr->request->evicted_kv_tokens, 0);
    EXPECT_EQ(settled(engine).graph_demotion, imp::GraphDemotionReason::None);
    be.stop();
}

// Roadmap open 3: the >90 % valve armed on F16 pools only, so a quantised pool under pressure
// cancelled the request instead. FP8 is pinned: Qwen3 dense "auto" resolves to FP16 since #2208.
// A 24-block pool (384 tokens) with a 128-token streaming window: the valve arms on the FP8 pool,
// eviction keeps the sequence inside the pool, and 600 generated tokens finish "length".
TEST(ServingSignalsTest, QuantizedKvPressureArmsTheValveAndTheRequestFinishes) {
    if (!model_exists())
        GTEST_SKIP() << "Model not found: " << model_path();
    Loaded m;
    ASSERT_TRUE(m.open(/*max_batch_size=*/1, /*kv_blocks=*/24, /*streaming_kv_auto=*/true, "fp8",
                       /*streaming_window=*/128));
    auto* engine = m.ctx->engine.get();
    ASSERT_NE(engine->kv_cache()->qtype(), imp::QType::F16)
        << "the resolver must pick a quantised pool here, or this is the F16 test again";
    BatchingEngine be;
    be.start(m.ctx);
    Served r{make_request(m.ctx, long_prompt(), 600, 1.0f)};
    be.submit(r.sr);
    ASSERT_TRUE(drain(r, 180000)) << "the request never finished";
    EXPECT_EQ(r.finish, "length") << "the valve did not hold the pool";
    EXPECT_EQ(r.tokens, 600);
    EXPECT_EQ(settled(engine).streaming_kv_auto_enables, 1u)
        << "the valve did not fire on the quantised pool";
    EXPECT_GT(settled(engine).streaming_kv_evicted_blocks, 0u) << "armed, but nothing was evicted";
    EXPECT_GT(r.sr->request->evicted_kv_tokens, 0);

    // AUDIT_ARCH_2026 C-3: the evicting sequence is gone, so the next request must find the
    // valve lifted and keep its whole context. A process-lifetime eviction count used to pin
    // StreamingLLM for every later request (a 40k prompt then lost 36784 tokens).
    // ~120 + 150 tokens: past the 164-token eviction threshold, inside the 24-block pool.
    Served b{make_request(m.ctx, long_prompt(), 150, 1.0f)};
    be.submit(b.sr);
    ASSERT_TRUE(drain(b, 60000)) << "the second request never finished";
    EXPECT_EQ(b.finish, "length");
    EXPECT_EQ(b.sr->request->evicted_kv_tokens, 0) << "StreamingLLM outlived the sequence it evicted";
    EXPECT_EQ(engine->executor()->attention().streaming_window(), 0) << "StreamingLLM stayed armed";
    EXPECT_EQ(settled(engine).graph_repromotions, 1u) << "the graph demotion outlived the evicting sequence";
    be.stop();
}

// A prompt of exactly 24 x 16 = 384 tokens fills the 24-block pool to its last row, so the first
// decode step needs block 25 before the >90 % valve ever ran (a speculative verify can land there
// too: int17 cancelled at ctx 385). The valve must arm on the dry append and evict, not cancel.
TEST(ServingSignalsTest, APromptFillingThePoolToItsLastRowArmsTheValveNotACancel) {
    if (!model_exists())
        GTEST_SKIP() << "Model not found: " << model_path();
    Loaded m;
    ASSERT_TRUE(m.open(/*max_batch_size=*/1, /*kv_blocks=*/24, /*streaming_kv_auto=*/true, "fp8",
                       /*streaming_window=*/128));
    auto* engine = m.ctx->engine.get();
    ASSERT_EQ(engine->kv_cache()->ceiling_blocks() * engine->kv_cache()->block_size(), 384)
        << "the pool must be the 24 x 16 this test fills";
    std::vector<int32_t> prompt;
    const std::vector<int32_t> piece = engine->model()->tokenizer()->encode(long_prompt());
    ASSERT_FALSE(piece.empty());
    while (prompt.size() < 384)
        prompt.insert(prompt.end(), piece.begin(), piece.end());
    prompt.resize(384);
    BatchingEngine be;
    be.start(m.ctx);
    Served r{make_request(m.ctx, "", 100, 1.0f)};
    r.sr->request->input_tokens = prompt;
    be.submit(r.sr);
    ASSERT_TRUE(drain(r, 120000)) << "the request never finished";
    EXPECT_EQ(r.finish, "length") << "the dry append cancelled instead of arming the valve";
    EXPECT_EQ(r.tokens, 100);
    EXPECT_EQ(settled(engine).streaming_kv_auto_enables, 1u);
    EXPECT_GT(settled(engine).streaming_kv_evicted_blocks, 0u);
    EXPECT_GT(r.sr->request->evicted_kv_tokens, 0);
    be.stop();
}

TEST(ServingSignalsTest, QueueTimeIsTheSchedulerWaitAndTheSplitIsVisible) {
    if (!model_exists())
        GTEST_SKIP() << "Model not found: " << model_path();
    Loaded m;
    ASSERT_TRUE(m.open(/*max_batch_size=*/1, /*kv_blocks=*/0));
    BatchingEngine be;
    be.start(m.ctx);
    // The repeated prompt lets n-gram drafting accept 240 of 265 drafts: q2 read 89-94 ms in 3 of 12 runs
    // (2026-12-03), so the bound is 20 ms. A stamp at worker pickup reads 0.006-0.018 ms.
    Served r1{make_request(m.ctx, long_prompt(), 256, 1.0f)};
    Served r2{make_request(m.ctx, long_prompt(), 4, 1.0f)};
    be.submit(r1.sr);
    be.submit(r2.sr);
    // While r1 generates, r2 sits behind max_batch_size: one running, one
    // waiting. The worker refreshes the split every loop.
    bool saw_split = false;
    for (int i = 0; i < 300 && !saw_split; i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        saw_split = be.queue_running.load() == 1 && be.queue_waiting.load() == 1;
    }
    EXPECT_TRUE(saw_split) << "running/waiting never read 1/1 while r1 was in flight";
    ASSERT_TRUE(drain(r1, 180000));
    ASSERT_TRUE(drain(r2, 60000));
    const double q1 = r1.sr->queue_ms.load();
    const double q2 = r2.sr->queue_ms.load();
    EXPECT_GE(q1, 0.0);
    EXPECT_GT(q2, 20.0) << "r2 waited for r1's 256 tokens; a stamp at worker pickup reads ~0 here"
                        << " (r1 drafted " << r1.sr->request->spec_drafted << ", accepted "
                        << r1.sr->request->spec_accepted << ")";
    EXPECT_GT(q2, q1);
    be.stop();
}

TEST(ServingSignalsTest, SpeculationCountersReachTheRequest) {
    if (!model_exists())
        GTEST_SKIP() << "Model not found: " << model_path();
    Loaded m;
    ASSERT_TRUE(m.open(/*max_batch_size=*/1, /*kv_blocks=*/0));
    BatchingEngine be;
    be.start(m.ctx);
    // Greedy over a counting cycle that stops mid-cycle: the continuation IS the cycle, so the
    // n-gram drafter finds proposals from the first generated token and verify steps run.
    // A continuation not present in the context makes the drafter give up (0 verify steps).
    std::string prompt;
    for (int i = 0; i < 8; i++)
        prompt += "1 2 3 4 5 6 7 8 9 10 11 12 ";
    prompt += "1 2 3 4 5 6";
    Served r{make_request(m.ctx, prompt, 64, 0.0f)};
    be.submit(r.sr);
    ASSERT_TRUE(drain(r, 180000));
    const auto& req = *r.sr->request;
    EXPECT_GT(req.spec_verifies, 0) << "no verify step ran: is the n-gram drafter on for this model?";
    EXPECT_GT(req.spec_drafted, 0);
    EXPECT_GE(req.spec_accepted, 0);
    EXPECT_LE(req.spec_accepted, req.spec_drafted);
    be.stop();
}

// #2486: admission reserves an expected length (fixed 32 tokens here), so two requests share
// a pool that cannot hold both generations. The one that runs it dry swaps its KV to host and
// comes back: both finish "length" with every token, none is cancelled.
TEST(ServingSignalsTest, KvOverrunSwapsToHostInsteadOfCancelling) {
    if (!model_exists())
        GTEST_SKIP() << "Model not found: " << model_path();
    Loaded m;
    imp::RuntimeConfig rc;
    rc.kv_cache->dtype = "fp16";
    rc.runtime.admission_decode_tokens = 32;
    imp::set_pending_runtime_config(rc);
    // ~120-token prompts = 8 blocks each; 300 generated = 19 more; 2 x 27 > 40.
    ASSERT_TRUE(m.open(/*max_batch_size=*/2, /*kv_blocks=*/40));
    BatchingEngine be;
    be.start(m.ctx);
    Served a{make_request(m.ctx, long_prompt(), 300, 0.0f)};
    Served b{make_request(m.ctx, long_prompt() + " Now name a tertiary color.", 300, 0.0f)};
    be.submit(a.sr);
    be.submit(b.sr);
    ASSERT_TRUE(drain(a, 300000));
    ASSERT_TRUE(drain(b, 300000));
    EXPECT_GE(settled(m.ctx->engine.get()).kv_swaps_out, 1u)
        << "the pool never ran dry: the test exercised nothing";
    for (const Served* r : {&a, &b}) {
        EXPECT_EQ(r->finish, "length");
        EXPECT_EQ(r->tokens, 300);
        EXPECT_EQ(r->sr->request->cancel_reason, imp::CancelReason::None);
        // Garbage KV after a bad round trip loops on a token or two.
        const auto& out = r->sr->request->output_tokens;
        ASSERT_GE(out.size(), 100u);
        std::set<int32_t> tail(out.end() - 100, out.end());
        EXPECT_GE(tail.size(), 10u) << "degenerate tail after swap";
    }
    be.stop();
}

// runtime.prefill_graph_prewarm: short prompts of lengths never seen before replay a graph captured
// at startup from the first request on, so their TTFT matches the warm (repeated-length) TTFT. Before
// the prewarm a fresh length ran eager (Gemma-4: 13-30 ms vs 7.4 ms replayed).
TEST(ServingSignalsTest, FirstShortPromptsReplayPrewarmedPrefillGraphs) {
    if (!model_exists())
        GTEST_SKIP() << "Model not found: " << model_path();
    imp::RuntimeConfig rc;
    rc.runtime.prefill_graph_prewarm = 64;
    imp::set_pending_runtime_config(rc);
    Loaded m;
    ASSERT_TRUE(m.open(/*max_batch_size=*/1, /*kv_blocks=*/0));
    auto* eng = m.ctx->engine.get();
    ASSERT_GE(settled(eng).prefill_graph_captures, 64) << "the prewarm captured nothing";
    BatchingEngine be;
    be.start(m.ctx);
    imp::Tokenizer* tok = eng->model()->tokenizer();
    const int vocab = tok->vocab_size();
    auto ttft_of = [&](int n, int salt) {
        auto sr = std::make_shared<ServerRequest>();
        sr->request = std::make_shared<imp::Request>();
        for (int i = 0; i < n; i++)
            sr->request->input_tokens.push_back(1000 + ((salt * 131 + i * 7919) % (vocab / 2)));
        sr->request->max_tokens = 1;
        sr->request->temperature = 0.0f;
        sr->request->ignore_eos = true;
        const auto t0 = std::chrono::steady_clock::now();
        be.submit(sr);
        TokenEvent ev{};
        while (!sr->pop_token(ev, 500)) {}
        const double ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        // max_tokens = 1: the first event is already the last; draining after it waited the full
        // 10 s for an event that never comes (15 requests, 150 s of the case).
        if (!ev.is_last) {
            Served s{sr};
            (void)drain(s, 10000);
        }
        return ms;
    };
    const int captures0 = settled(eng).prefill_graph_captures;
    const int replays0 = settled(eng).prefill_graph_replays;
    std::vector<double> first;
    for (int k = 0; k < 5; k++)
        first.push_back(ttft_of(20 + k, k));  // five lengths no request had before
    EXPECT_EQ(settled(eng).prefill_graph_captures, captures0) << "a first request captured: not prewarmed";
    EXPECT_GE(settled(eng).prefill_graph_replays - replays0, 5) << "a first request ran eager";
    std::vector<double> warm;
    for (int k = 0; k < 10; k++)
        warm.push_back(ttft_of(24, 100 + k));
    be.stop();
    std::ranges::sort(first);
    std::ranges::sort(warm);
    const double first_med = first[2], warm_med = warm[5];
    EXPECT_LE(first_med, (1.5 * warm_med) + 2.0)
        << "first-request TTFT median " << first_med << " ms vs warm " << warm_med << " ms";
}

// Grow-ahead: a growable pool that has to grow for every new prompt (prefix cache keeps
// the old ones) commits the next step while the GPU runs, so a request's queue time stays at the
// scheduler pickup. Synchronous growth put the driver mapping there (Qwen3-8B: 35-65 ms per step).
TEST(ServingSignalsTest, AdmissionDoesNotWaitForKvGrowth) {
    if (!model_exists())
        GTEST_SKIP() << "Model not found: " << model_path();
    imp::RuntimeConfig rc;
    rc.kv_cache->growable_initial_pct = 1;  // max(16, 1 %) blocks: every prompt below grows the pool
    imp::set_pending_runtime_config(rc);
    Loaded m;
    if (imp_model_load(model_path(), imp_test::model_format(model_path()), &m.model) != IMP_SUCCESS)
        GTEST_FAIL() << "model load failed";
    ImpConfig config = imp_config_default();
    config.max_seq_len = 4096;
    config.max_batch_size = 4;
    ASSERT_EQ(imp_context_create(m.model, &config, &m.ctx), IMP_SUCCESS);
    BatchingEngine be;
    be.start(m.ctx);
    const uint64_t growths0 = settled(m.ctx->engine.get()).kv_pool_growths;
    std::vector<double> queue;
    for (int r = 0; r < 12; r++) {
        std::string p = "List " + std::to_string(r) + ":";
        for (int i = 0; i < 600; i++)
            p += " item " + std::to_string((r * 1000) + i);
        Served s{make_request(m.ctx, p, 1, 0.0f)};
        be.submit(s.sr);
        ASSERT_TRUE(drain(s, 60000));
        queue.push_back(s.sr->queue_ms.load());
    }
    be.stop();
    EXPECT_GE(settled(m.ctx->engine.get()).kv_pool_growths - growths0, 2u)
        << "the pool never grew: nothing exercised";
    EXPECT_GE(m.ctx->engine->kv_cache()->growth().growths_ahead(), 2u) << "growth ran on the admission path";
    for (size_t r = 1; r < queue.size(); r++)
        EXPECT_LT(queue[r], 15.0) << "request " << r << " waited in the queue for the KV pool to grow";
}

}  // namespace
