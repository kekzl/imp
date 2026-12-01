// E2E greedy regression locks (TEST_AUDIT(retired) risk #3): a fixed prompt run greedy
// through the FULL stack (CUDA graphs ON, production path) must reproduce a frozen token
// sequence exactly. Would have caught Nemotron NoPE, Phi-4 RoPE-NeoX (#503), the FA2
// short-prefill regression (#512), and the gemma mode-2 NaN collapse (#514/#516) - all
// shipped while per-kernel parity suites were green.
// Lifecycle (tests/refs/e2e_greedy_locks.h): generate with IMP_LOCK_PRINT=1, verify
// externally (GGUF vs llama.cpp semantic agreement; SafeTensors/NVFP4 by human review +
// degen_suite, marked "internal"), then commit - any drift after that fails loudly.
// A lock failure means forward pass/tokenizer/sampler behavior changed; regenerate and say
// so in the PR if intentional. Also asserts determinism (two fresh-context runs must match),
// so a flaky lock is itself a finding.

#include <gtest/gtest.h>
#include "imp/imp.h"
#include "runtime/config.h"
#include "core/config/kv_cache.h"
#include "core/config/speculative.h"
#include "refs/e2e_greedy_locks.h"
#include "test_models.h"
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <string>
#include <vector>

namespace {

const char* model_path() { return std::getenv(imp_test::kEnvModel); }

std::string basename_of(const std::string& p) {
    size_t s = p.find_last_of('/');
    std::string b = (s == std::string::npos) ? p : p.substr(s + 1);
    if (!b.empty() && b.back() == '/')
        b.pop_back();
    return b;
}

bool is_safetensors_dir(const std::string& p) {
    // crude but sufficient: GGUF models are files ending in .gguf
    return p.size() < 5 || p.substr(p.size() - 5) != ".gguf";
}

class GreedyLockTest : public ::testing::Test {
protected:
    void SetUp() override {
        const char* path = model_path();
        if (!path)
            GTEST_SKIP() << "Set IMP_TEST_MODEL to run greedy locks";
        ASSERT_NO_FATAL_FAILURE(imp_test::require_readable(path, imp_test::kEnvModel));
        path_ = path;

        // Every drafter must be pinned OFF before a lock's load: speculation is the one thing that
        // makes the sequence depend on what the PROCESS served before (n-gram corpus and MTP head's
        // KV cache both carry across requests, docs/LIMITATIONS.md). Without this a lock recorded
        // under one drafter config re-runs under whatever the defaults happen to be.
        imp::RuntimeConfig rc;
        rc.speculative->ngram = false;
        rc.speculative->suffix = false;
        rc.speculative->token_recycling = false;
        rc.speculative->mtp_k = 0;
        // FP16 KV: the locks catch code changes, not the KV-dtype policy; an "auto" that resolves
        // to FP8 moved Qwen3-8B greedy output at a 0.29-nat fork (#2208).
        rc.kv_cache->dtype = "fp16";
        imp::set_pending_runtime_config(rc);

        ImpModelFormat fmt = is_safetensors_dir(path_) ? IMP_FORMAT_SAFETENSORS : IMP_FORMAT_GGUF;
        ASSERT_EQ(imp_model_load(path, fmt, &model_), IMP_SUCCESS);

        ImpConfig cfg = imp_config_default();
        cfg.max_seq_len = 512;
        cfg.max_batch_size = 1;
        cfg.enable_cuda_graphs = 1;  // locks freeze the PRODUCTION path
        ASSERT_EQ(imp_context_create(model_, &cfg, &ctx_), IMP_SUCCESS);
    }

    void TearDown() override {
        if (ctx_)
            imp_context_free(ctx_);
        if (model_)
            imp_model_free(model_);
    }

    // Greedy generation via the token-level API (prefill + decode loop).
    std::vector<int32_t> generate_greedy(const char* prompt, int n_gen) {
        ImpGenerateParams params = imp_generate_params_default();
        params.temperature = 0.0f;
        params.top_k = 1;
        params.top_p = 1.0f;
        params.seed = 42;  // greedy ignores it; pinned for determinism anyway
        params.max_tokens = n_gen;

        std::vector<int32_t> prompt_tokens(512);
        int n_prompt = 0;
        EXPECT_EQ(imp_tokenize(model_, prompt, prompt_tokens.data(), &n_prompt, 512), IMP_SUCCESS);
        prompt_tokens.resize(n_prompt);

        EXPECT_EQ(imp_context_reset(ctx_), IMP_SUCCESS);
        EXPECT_EQ(imp_prefill_with_params(ctx_, prompt_tokens.data(), n_prompt, &params), IMP_SUCCESS);

        // The prefill-sampled token is the direct answer (" Paris"); locks start with it (#2251).
        std::vector<int32_t> out;
        int32_t first = -1;
        EXPECT_EQ(imp_prefill_token(ctx_, &first), IMP_SUCCESS);
        if (first >= 0)
            out.push_back(first);
        for (int i = static_cast<int>(out.size()); i < n_gen; i++) {
            int32_t tok = -1;
            if (imp_decode_step(ctx_, &params, &tok) != IMP_SUCCESS || tok < 0)
                break;
            out.push_back(tok);
        }
        return out;
    }

    std::string detok(const std::vector<int32_t>& toks) {
        std::string buf(4096, '\0');
        if (imp_detokenize(model_, toks.data(), (int)toks.size(), buf.data(), buf.size()) != IMP_SUCCESS)
            return "<detokenize failed>";
        buf.resize(strlen(buf.c_str()));
        return buf;
    }

    std::string path_;
    ImpModel model_ = nullptr;
    ImpContext ctx_ = nullptr;
};

// Candidate prompts for IMP_LOCK_PRINT=1: raw completion, no chat template (template churn
// must not invalidate locks). One factual cloze, one arithmetic (the prompt-blindness
// detector that caught Nemotron NoPE and the FA2 regression), one multi-sentence.
constexpr const char* kCandidatePrompts[] = {
    "The capital of France is",
    "Q: What is 17 + 25?\nA:",
    "The three primary colors are red, blue, and",
};
constexpr int kLockLen = 32;

TEST_F(GreedyLockTest, FrozenSequences) {
    const std::string base = basename_of(path_);
    const bool print_mode = std::getenv("IMP_LOCK_PRINT") != nullptr;

    if (print_mode) {
        for (const char* prompt : kCandidatePrompts) {
            std::vector<int32_t> run1 = generate_greedy(prompt, kLockLen);
            std::vector<int32_t> run2 = generate_greedy(prompt, kLockLen);
            ASSERT_EQ(run1, run2) << "NON-DETERMINISTIC at lock-generation time — do not lock";
            std::string esc;  // escape \n for the C literal
            for (char c : std::string(prompt))
                esc += (c == '\n') ? std::string("\\n") : std::string(1, c);
            printf("    // verified: <FILL: llama.cpp <image> <date> / internal <date>>\n");
            printf("    {\"%s\",\n     \"%s\",\n     %d,\n     {", base.c_str(), esc.c_str(),
                   (int)run1.size());
            for (size_t i = 0; i < run1.size(); i++)
                printf("%s%d", i ? ", " : "", run1[i]);
            printf("}},\n    // text: %s\n", detok(run1).c_str());
        }
        GTEST_SKIP() << "IMP_LOCK_PRINT mode: candidates printed, nothing asserted";
    }

    int n_locks = 0;
    for (const auto& lock : imp_refs::kGreedyLocks) {
        if (base != lock.model_basename)
            continue;
        n_locks++;
        SCOPED_TRACE(std::string(lock.model_basename) + " :: " + lock.prompt);

        // Always request kLockLen, same as lock generation: the engine yields requested-1 tokens
        // (prefill samples token 1, the graph loop plans max_tokens-1 decode steps), so requesting
        // lock.n_tokens would generate one token short.
        std::vector<int32_t> run1 = generate_greedy(lock.prompt, kLockLen);

        // Determinism probe: a dense model MUST reproduce itself exactly on a
        // fresh context. A flaky lock is a forward-pass-atomics finding, not
        // test noise.
        std::vector<int32_t> run2 = generate_greedy(lock.prompt, kLockLen);
        ASSERT_EQ(run1, run2) << "NON-DETERMINISTIC greedy output (fresh contexts, temp=0):\n"
                              << "  run1: " << detok(run1) << "\n  run2: " << detok(run2);

        std::vector<int32_t> want(lock.tokens, lock.tokens + lock.n_tokens);
        // The model may stop early (EOS) — the lock stores exactly what the
        // engine produced at lock time, so lengths must match too.
        EXPECT_EQ(run1, want) << "GREEDY LOCK BROKEN for " << base << "\n  prompt: " << lock.prompt
                              << "\n  locked: " << detok(want) << "\n  now:    " << detok(run1)
                              << "\nIf this change is intentional (quality-neutral kernel rework), "
                                 "regenerate with IMP_LOCK_PRINT=1, re-verify externally "
                                 "(tests/refs/e2e_greedy_locks.h header comment), and say so in the PR.";
    }

    if (n_locks == 0)
        GTEST_SKIP() << "no greedy locks recorded for model '" << base
                     << "' — generate with IMP_LOCK_PRINT=1 and add to tests/refs/e2e_greedy_locks.h";
}

// imp_set_forced_decode: the decode emits the forced tokens AND consumes them as inputs. The
// unforced step after " Paris. The capital of Germany is" must answer " Berlin", which only
// holds if the forced text reached the KV cache.
TEST_F(GreedyLockTest, TeacherForcedDecodeFeedsForcedTokens) {
    const char* prompt = "The capital of France is";
    const char* full = "The capital of France is Paris. The capital of Germany is";
    const char* answer = "The capital of France is Paris. The capital of Germany is Berlin";
    auto tok = [&](const char* s) {
        std::vector<int32_t> v(256);
        int n = 0;
        EXPECT_EQ(imp_tokenize(model_, s, v.data(), &n, 256), IMP_SUCCESS);
        v.resize(n);
        return v;
    };
    const auto p = tok(prompt), f = tok(full), a = tok(answer);
    ASSERT_GT(f.size(), p.size() + 1);
    ASSERT_GT(a.size(), f.size());
    ASSERT_TRUE(std::equal(p.begin(), p.end(), f.begin())) << "prompt is not a token prefix";
    const std::vector<int32_t> forced(f.begin() + static_cast<std::ptrdiff_t>(p.size()), f.end());
    const int32_t berlin = a[f.size()];

    ImpGenerateParams params = imp_generate_params_default();
    params.temperature = 0.0f;
    params.top_k = 1;
    params.max_tokens = static_cast<int>(forced.size()) + 8;
    ASSERT_EQ(imp_context_reset(ctx_), IMP_SUCCESS);
    ASSERT_EQ(imp_prefill_with_params(ctx_, p.data(), static_cast<int>(p.size()), &params), IMP_SUCCESS);
    ASSERT_EQ(imp_set_forced_decode(ctx_, forced.data(), static_cast<int>(forced.size())), IMP_SUCCESS);
    int32_t first = -1;
    ASSERT_EQ(imp_prefill_token(ctx_, &first), IMP_SUCCESS);
    EXPECT_EQ(first, forced[0]);

    std::vector<int32_t> got{first};
    for (size_t i = 1; i < forced.size(); i++) {
        int32_t t = -1;
        ASSERT_EQ(imp_decode_step(ctx_, &params, &t), IMP_SUCCESS);
        got.push_back(t);
    }
    EXPECT_EQ(got, forced);
    EXPECT_EQ(imp_forced_decode_count(ctx_), static_cast<int>(forced.size()));

    int32_t next = -1;
    ASSERT_EQ(imp_decode_step(ctx_, &params, &next), IMP_SUCCESS);
    EXPECT_EQ(next, berlin) << "got " << detok({next});
    EXPECT_EQ(imp_set_forced_decode(ctx_, forced.data(), static_cast<int>(forced.size())),
              IMP_ERROR_INVALID_ARG);  // only right after prefill
}

// imp_forced_decode_nll: with logprobs on every forced step scores the token it emits, not the
// sampled one. " Paris" after "The capital of France is" scores below 2 nats, " Tokyo" above it.
TEST_F(GreedyLockTest, TeacherForcedDecodeScoresTheForcedToken) {
    auto tok = [&](const char* s) {
        std::vector<int32_t> v(256);
        int n = 0;
        EXPECT_EQ(imp_tokenize(model_, s, v.data(), &n, 256), IMP_SUCCESS);
        v.resize(n);
        return v;
    };
    // The prompt ends one token early: " is" is forced[0], the scored step predicts the city.
    const auto p = tok("The capital of France");
    auto nll_of = [&](const char* full, int* n_scored) {
        const auto f = tok(full);
        EXPECT_EQ(f.size(), p.size() + 2) << full;
        const std::vector<int32_t> forced(f.begin() + static_cast<std::ptrdiff_t>(p.size()), f.end());
        ImpGenerateParams params = imp_generate_params_default();
        params.temperature = 0.0f;
        params.logprobs = 1;
        params.max_tokens = static_cast<int>(forced.size()) + 8;
        EXPECT_EQ(imp_context_reset(ctx_), IMP_SUCCESS);
        EXPECT_EQ(imp_prefill_with_params(ctx_, p.data(), static_cast<int>(p.size()), &params), IMP_SUCCESS);
        EXPECT_EQ(imp_set_forced_decode(ctx_, forced.data(), static_cast<int>(forced.size())), IMP_SUCCESS);
        int32_t t = -1;
        EXPECT_EQ(imp_decode_step(ctx_, &params, &t), IMP_SUCCESS);
        EXPECT_EQ(t, forced[1]);
        double sum = -1.0;
        EXPECT_EQ(imp_forced_decode_nll(ctx_, &sum, n_scored), IMP_SUCCESS);
        return sum;
    };
    int n_paris = 0, n_tokyo = 0;
    const double paris = nll_of("The capital of France is Paris", &n_paris);
    const double tokyo = nll_of("The capital of France is Tokyo", &n_tokyo);
    EXPECT_EQ(n_paris, 1);
    EXPECT_EQ(n_tokyo, 1);
    EXPECT_GE(paris, 0.0);
    EXPECT_LT(paris, 2.0);
    EXPECT_GT(tokyo, paris + 2.0);
}

}  // namespace
