// Qwen4-35B-A3B decode pipeline vs per-step on the real checkpoint (IMP_TEST_MODEL_QWEN4): the same rows
// admitted before the first step, greedy. Plain rows chain (DecodeGraphRunner::batch_eligible), logprobs
// rows step synced (row_eligible). The two sample differently at near-ties (4 rows: "question" vs "request"),
// so the per-step arm scores the pipelined tokens teacher-forced instead of matching them.
// #3601 let one row chain on host-staged n-gram rows: a greedy tool call came out as "<function_calls>".

#include <gtest/gtest.h>

#include "api/imp_internal.h"
#include "imp/imp.h"
#include "runtime/config.h"
#include "runtime/engine.h"
#include "runtime/request.h"
#include "test_models.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace imp {
namespace {

constexpr const char* kEnvQwen4 = "IMP_TEST_MODEL_QWEN4";
constexpr int kGreedy = 96;
// Widest gap (nats) between a pipelined token and the per-step argmax on its prefix, and the row mean.
// 1 row, both arms on one kernel set: rounding 0.017 / 0.0002, #3601 5.08 / 0.139. 4 rows the arms batch
// differently and route near-tie experts apart (4-row per-step tokens scored alone: up to 2.48):
// rounding up to 2.84 / 0.193, a stale token feed 17.5-25.5 / 0.94-2.34; only gross errors show there.
struct GapLimit {
    float widest;
    double mean;
};
constexpr GapLimit kOneRow{1.0f, 0.02};
constexpr GapLimit kFourRows{8.0f, 0.5};
constexpr double kRowMeanNats = 0.2;
constexpr const char* kPrompts[] = {
    "<|im_start|>user\nWhat is 17 * 23? Answer with the number and one sentence.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n",
    "<|im_start|>user\nName three German cities on the Elbe and one fact about each.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\nHere are three cities on the Elbe:\n\n1.",
    "<|im_start|>user\nExplain how a paged KV cache shares blocks between sequences.<|im_end|>\n"
    "<|im_start|>assistant\n<think>\n",
    "<|im_start|>user\nWrite a haiku about a "
    "lighthouse.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nHere is a haiku:\n\n",
};

class Qwen4PipelineParity : public ::testing::Test {
protected:
    // One load for the suite (start to warm 29-56 s). No prefix cache; run() ends with every request done.
    static void SetUpTestSuite() {
        const std::string path = imp_test::env_path(kEnvQwen4);
        if (path.empty())
            return;  // SetUp skips
        ASSERT_NO_FATAL_FAILURE(imp_test::require_readable(path.c_str(), kEnvQwen4));
        ASSERT_EQ(imp_model_load(path.c_str(), IMP_FORMAT_SAFETENSORS, &model_), IMP_SUCCESS);
        ImpConfig cfg = imp_config_default();
        cfg.max_seq_len = 4096;
        cfg.max_batch_size = 4;
        cfg.enable_cuda_graphs = 1;
        cfg.use_prefix_caching = 0;
        ASSERT_EQ(imp_context_create(model_, &cfg, &ctx_), IMP_SUCCESS);
        engine_ = ctx_->engine.get();
        ASSERT_NE(engine_, nullptr);
        // The device n-gram gather (the only PLE source a chained step has) goes live after its copy.
        const auto t0 = std::chrono::steady_clock::now();
        while (engine_->warming() && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(180)) {
            engine_->poll_background(/*idle=*/true);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    static void TearDownTestSuite() {
        if (ctx_)
            imp_context_free(ctx_);
        if (model_)
            imp_model_free(model_);
        ctx_ = nullptr;
        model_ = nullptr;
        engine_ = nullptr;
    }
    void SetUp() override {
        if (imp_test::env_path(kEnvQwen4).empty())
            GTEST_SKIP() << "Set " << kEnvQwen4 << " to the Qwen4-35B-A3B checkpoint directory";
        ASSERT_NE(engine_, nullptr) << "SetUpTestSuite did not load the model";
        ASSERT_FALSE(engine_->warming()) << "PLE device copy not live after 180 s";
    }

    // rows requests admitted before the first step. forced: teacher-force each row on these tokens and
    // score them per step (logprobs rows never chain). Row i runs prompt first + i.
    std::vector<std::shared_ptr<Request>> run(int rows, const std::vector<std::vector<int32_t>>* forced,
                                              int first = 0) {
        std::vector<std::shared_ptr<Request>> reqs;
        for (int i = 0; i < rows; ++i) {
            auto req = std::make_shared<Request>();
            std::vector<int32_t> toks(4096);
            int n = 0;
            EXPECT_EQ(imp_tokenize(model_, kPrompts[first + i], toks.data(), &n,
                                   static_cast<int>(toks.size())),
                      IMP_SUCCESS);
            toks.resize(n > 0 ? n : 0);
            req->input_tokens = std::move(toks);
            req->max_tokens = kGreedy;
            req->temperature = 0.0f;
            req->ignore_eos = true;
            if (forced) {
                req->logprobs = true;
                req->top_logprobs = 1;
                // Decode steps take forced tokens; the prefill's own sample stays token 0.
                const auto& f = (*forced)[static_cast<size_t>(first) + static_cast<size_t>(i)];
                if (!f.empty())
                    req->forced_decode.assign(f.begin() + 1, f.end());
            }
            reqs.push_back(req);
        }
        for (auto& r : reqs)
            engine_->add_request(r);
        for (int s = 0; s < 4 * kGreedy; ++s) {
            bool busy = false;
            for (auto& r : reqs)
                busy = busy ||
                       (r->status != RequestStatus::FINISHED && r->status != RequestStatus::CANCELLED);
            if (!busy)
                break;
            (void)engine_->step();
        }
        for (auto& r : reqs)
            EXPECT_EQ(r->status, RequestStatus::FINISHED);
        return reqs;
    }

    // Greedy pipelined tokens, scored per step on the same prefix: each must be the per-step argmax or
    // trail it by a rounding-size gap. Wrong decode inputs draw tokens far down the list (#3601: the
    // per-step argmax at logprob 0.0, the drawn token not in its top 4).
    void expect_pipelined_tokens_are_argmax(int rows, GapLimit limit) {
        (void)run(rows, nullptr);  // capture the shapes
        std::vector<std::vector<int32_t>> piped;
        for (const auto& r : run(rows, nullptr))
            piped.push_back(r->output_tokens);
        const auto scored = run(rows, &piped);
        for (int i = 0; i < rows; ++i) {
            const Request& r = *scored[static_cast<size_t>(i)];
            ASSERT_FALSE(r.output_tokens.empty());
            ASSERT_EQ(r.output_tokens[0], piped[static_cast<size_t>(i)][0])
                << "row " << i << ": the prefill sample differs between the arms, the scoring would read "
                << "another prefix (a near-tie at token 0: pin the answer start in the prompt)";
            ASSERT_EQ(r.output_tokens, piped[static_cast<size_t>(i)])
                << "row " << i << ": forcing did not hold";
            const size_t off = r.output_tokens.size() - r.output_logprobs.size();
            float worst = 0.0f;
            size_t at = 0;
            int over = 0;
            double sum = 0.0;
            for (size_t k = 0; k < r.output_logprobs.size(); ++k) {
                const TokenLogprobInfo& lp = r.output_logprobs[k];
                const float gap = lp.top.empty() ? 0.0f : lp.top[0].logprob - lp.logprob;
                over += gap > 0.5f ? 1 : 0;
                sum += gap;
                if (gap > worst) {
                    worst = gap;
                    at = k + off;
                }
            }
            const double mean = r.output_logprobs.empty()
                                    ? 0.0
                                    : sum / static_cast<double>(r.output_logprobs.size());
            std::printf(
                "[qwen4-pipeline] %d rows, row %d: %zu tokens scored, widest gap to the argmax %.3f nats "
                "at token %zu, %d tokens over 0.5, mean %.4f\n",
                rows, i, r.output_logprobs.size(), worst, at, over, mean);
            EXPECT_LT(worst, limit.widest) << rows << " rows, row " << i << ": pipelined token " << at
                                           << " trails the per-step argmax by " << worst << " nats";
            EXPECT_LT(mean, limit.mean) << rows << " rows, row " << i << ": mean gap " << mean << " nats";
        }
    }

    inline static ImpModel model_ = nullptr;
    inline static ImpContext ctx_ = nullptr;
    inline static Engine* engine_ = nullptr;
};

}  // namespace

TEST_F(Qwen4PipelineParity, OneRowTokensAreThePerStepArgmax) {
    expect_pipelined_tokens_are_argmax(1, kOneRow);
}

TEST_F(Qwen4PipelineParity, FourRowTokensAreThePerStepArgmax) {
    expect_pipelined_tokens_are_argmax(4, kFourRows);
}

// The same forced tokens in a batch of 2 to 4 and alone: log-probability of every token, batched vs alone.
TEST_F(Qwen4PipelineParity, FewRowLogprobsMatchTheOneRowStep) {
    constexpr int kRows = 4;
    std::vector<std::vector<int32_t>> text;
    std::vector<std::shared_ptr<Request>> alone;
    for (int i = 0; i < kRows; ++i)
        text.push_back(run(1, nullptr, i).front()->output_tokens);
    for (int i = 0; i < kRows; ++i)
        alone.push_back(run(1, &text, i).front());
    for (int rows = 1; rows <= kRows; ++rows) {
        const auto batch = run(rows, &text);
        for (int i = 0; i < rows; ++i) {
            const auto r = static_cast<size_t>(i);
            ASSERT_EQ(batch[r]->output_logprobs.size(), alone[r]->output_logprobs.size());
            double sum = 0.0;
            float worst = 0.0f;
            int equal = 0, n = 0;
            for (size_t k = 1; k < alone[r]->output_logprobs.size(); ++k, ++n) {
                ASSERT_EQ(batch[r]->output_logprobs[k].text, alone[r]->output_logprobs[k].text);
                const float d = std::fabs(batch[r]->output_logprobs[k].logprob -
                                          alone[r]->output_logprobs[k].logprob);
                sum += d;
                worst = std::max(worst, d);
                equal += d == 0.0f ? 1 : 0;
            }
            std::printf(
                "[qwen4-rows] %d rows, row %d: %d tokens, %d bit-equal, mean %.4f, widest %.3f nats\n", rows,
                i, n, equal, sum / n, worst);
            EXPECT_LT(sum / n, kRowMeanNats) << rows << " rows, row " << i;
        }
    }
}

}  // namespace imp
