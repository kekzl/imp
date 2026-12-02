// M-RoPE continuation delta under batched decode graphs (Qwen3-VL). An image request decodes at
// position + mrope_pos_delta; a pool graph captured while no delta pointer was bound (prewarm, an
// all-text step) replayed it at plain positions: Qwen3-VL-4B answered "ThisThisThis...".
// Text requests carry an artificial delta here, so no image pipeline is needed.

#include <gtest/gtest.h>

#include "api/imp_internal.h"
#include "imp/imp.h"
#include "runtime/config.h"
#include "runtime/engine.h"
#include "runtime/request.h"
#include "test_models.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace imp {
namespace {

constexpr const char* kEnvQwen3vl = "IMP_TEST_MODEL_QWEN3VL";
constexpr const char* kPrompt =
    "Write a short story about a lighthouse keeper who counts the waves at night.";
constexpr int kTokens = 32;
constexpr int kDelta = -40;  // an image prompt's grid saves rows: delta is negative

class MropeDecodeGraphTest : public ::testing::Test {
protected:
    void SetUp() override {
        const std::string path = imp_test::env_path(kEnvQwen3vl);
        if (path.empty())
            GTEST_SKIP() << "Set " << kEnvQwen3vl << " to run the M-RoPE decode graph test";
        ASSERT_NO_FATAL_FAILURE(imp_test::require_readable(path.c_str(), kEnvQwen3vl));
        ASSERT_EQ(imp_model_load(path.c_str(), imp_test::model_format(path), &model_), IMP_SUCCESS);
    }
    void TearDown() override {
        release();
        if (model_)
            imp_model_free(model_);
    }
    void release() {
        if (ctx_) {
            imp_context_free(ctx_);
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            ctx_ = nullptr;
        }
    }
    Engine* create(bool graphs) {
        release();
        RuntimeConfig rc;
        rc.server.prefix_cache = false;
        const auto bad = rc.apply_overrides(
            {"speculative.ngram=false", "speculative.suffix=false", "speculative.mtp_k=0"});
        EXPECT_TRUE(bad.empty()) << bad[0];
        set_pending_runtime_config(rc);
        ImpConfig cfg = imp_config_default();
        cfg.max_seq_len = 2048;
        cfg.max_batch_size = 2;
        cfg.enable_cuda_graphs = graphs ? 1 : 0;
        cfg.use_prefix_caching = 0;
        EXPECT_EQ(imp_context_create(model_, &cfg, &ctx_), IMP_SUCCESS);
        return ctx_ ? ctx_->engine.get() : nullptr;
    }
    std::shared_ptr<Request> make_req(int delta) {
        auto req = std::make_shared<Request>();
        std::vector<int32_t> toks(4096);
        int n = 0;
        EXPECT_EQ(imp_tokenize(model_, kPrompt, toks.data(), &n, static_cast<int>(toks.size())), IMP_SUCCESS);
        toks.resize(n > 0 ? n : 0);
        req->input_tokens = toks;
        req->max_tokens = kTokens;
        req->temperature = 0.0f;
        req->top_p = 1.0f;
        req->top_k = 0;
        req->ignore_eos = true;
        req->mrope_pos_delta = delta;
        req->status = RequestStatus::PENDING;
        return req;
    }
    // Two requests decode as one batch of 2 (the pool graph path, not the lone-request burst).
    std::vector<std::vector<int32_t>> run_pair(Engine* engine, int delta_a, int delta_b) {
        auto a = make_req(delta_a);
        auto b = make_req(delta_b);
        engine->add_request(a);
        engine->add_request(b);
        for (int i = 0;
             i < 512 && (a->status != RequestStatus::FINISHED || b->status != RequestStatus::FINISHED); ++i)
            (void)engine->step();
        EXPECT_EQ(a->status, RequestStatus::FINISHED);
        EXPECT_EQ(b->status, RequestStatus::FINISHED);
        return {a->output_tokens, b->output_tokens};
    }
    ImpModel model_ = nullptr;
    ImpContext ctx_ = nullptr;
};

}  // namespace

// Mutant: bind_mrope_decode_ returning early on an all-text batch (the pre-fix code) makes the
// graph arm's delta row equal the no-delta row (prewarm captured a null delta pointer).
TEST_F(MropeDecodeGraphTest, GraphReplayHonoursTheDeltaLikeEagerDecode) {
    Engine* eager = create(/*graphs=*/false);
    ASSERT_NE(eager, nullptr);
    ASSERT_TRUE(eager->model()->config().has_mrope()) << "not an M-RoPE checkpoint";
    const auto plain = run_pair(eager, 0, 0);
    const auto ref = run_pair(eager, kDelta, 0);
    const auto text_after = run_pair(eager, 0, 0);
    ASSERT_NE(ref[0], plain[0]) << "the delta moves no token: this prompt cannot see the defect";
    ASSERT_EQ(ref[1], plain[1]) << "the delta of row 0 leaked into row 1 in eager decode";

    Engine* graphs = create(/*graphs=*/true);
    ASSERT_NE(graphs, nullptr);
    const auto got = run_pair(graphs, kDelta, 0);
    EXPECT_EQ(got[0], ref[0]) << "graph replay decoded the delta row at plain positions";
    EXPECT_EQ(got[1], ref[1]) << "graph replay moved the zero-delta row";
    // An all-text pair after a delta pair: stale device deltas must not survive.
    const auto after = run_pair(graphs, 0, 0);
    EXPECT_EQ(after[0], text_after[0]);
    EXPECT_EQ(after[1], text_after[1]);
}

}  // namespace imp
