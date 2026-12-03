// Row 125 on the device: ConstraintManager::last_mask_allows is the kernel's verdict on the host (a
// sampled verify stops masking at the first draft its row's mask drops), and snapshot / restore brings
// back the exact mask row. One case per constrainer, a 12-token vocabulary, GPU lane.

#include <gtest/gtest.h>
#include <cuda_runtime.h>

#include "exec/executor_sampling_internal.h"
#include "exec/inference_state.h"
#include "model/tokenizer.h"
#include "runtime/constraint_manager.h"

#include <cfloat>
#include <string>
#include <vector>

#include "test_cuda_skip.h"

namespace imp {
namespace {

//                                    0        1      2       3    4    5      6    7    8        9       10
//                                    11
const std::vector<std::string> kToks = {"<unk>", "<s>", "</s>",  "{",    "}",  "\"k\"",
                                        ":",     "1",   "Paris", "Lyon", "\"", "x"};
constexpr int kModelVocab = 16;  // lm_head padding past the tokenizer, as on SafeTensors checkpoints

enum class Kind { kJson, kSchema, kRegex, kGrammar };

struct VerdictCase {
    const char* name;
    Kind kind;
    const char* spec;
    std::vector<int32_t> path;  // a legal output, one id per step
};

std::vector<float> masked_row(const ConstraintManager& cm) {
    InferenceState st;
    st.json_constrainer = cm.json_constrainer();
    st.schema_constrainer = cm.schema_constrainer();
    st.regex_constrainer = cm.regex_constrainer();
    st.grammar_constrainer = cm.grammar_constrainer();
    std::vector<float> h(kModelVocab, 1.0f);
    float* d = nullptr;
    EXPECT_EQ(cudaMalloc(&d, kModelVocab * sizeof(float)), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(d, h.data(), kModelVocab * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    apply_constraint_mask(st, d, kModelVocab, nullptr);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_EQ(cudaMemcpy(h.data(), d, kModelVocab * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    cudaFree(d);
    return h;
}

class ConstraintMaskVerdict : public ::testing::TestWithParam<VerdictCase> {};

TEST_P(ConstraintMaskVerdict, HostVerdictMatchesTheKernelAndRestoreMatchesTheRow) {
    SKIP_IF_NO_CUDA();
    const VerdictCase& c = GetParam();
    std::vector<std::string> toks = kToks;
    std::vector<float> scores(toks.size(), 0.0f);
    Tokenizer tok;
    ASSERT_TRUE(tok.load_vocab(toks, scores, /*bos_id=*/1, /*eos_id=*/2));
    ConstraintManager cm;
    switch (c.kind) {
        case Kind::kJson:
            cm.prepare(/*json_mode=*/true, "", &tok);
            break;
        case Kind::kSchema:
            cm.prepare(/*json_mode=*/false, c.spec, &tok);
            break;
        case Kind::kRegex:
            ASSERT_TRUE(cm.prepare_regex(c.spec, &tok));
            break;
        case Kind::kGrammar:
            ASSERT_TRUE(cm.prepare_grammar(c.spec, &tok));
            break;
    }
    ASSERT_TRUE(cm.is_active());

    std::vector<std::vector<float>> rows;
    for (size_t step = 0; step <= c.path.size(); ++step) {
        const std::vector<float> row = masked_row(cm);
        int allowed = 0;
        for (int t = 0; t < kModelVocab; ++t) {
            const bool kept = row[static_cast<size_t>(t)] != -FLT_MAX;
            allowed += kept ? 1 : 0;
            EXPECT_EQ(cm.last_mask_allows(t), kept) << c.name << " step " << step << " token " << t;
        }
        EXPECT_GT(allowed, 0) << c.name << " step " << step;
        rows.push_back(row);
        if (step < c.path.size()) {
            EXPECT_TRUE(cm.last_mask_allows(c.path[step])) << c.name << " path token " << c.path[step];
            cm.update(c.path[step]);
        }
    }

    // Snapshot after the first token, advance to the end, restore: the same mask row as before.
    cm.reset();
    switch (c.kind) {
        case Kind::kJson:
            cm.prepare(true, "", &tok);
            break;
        case Kind::kSchema:
            cm.prepare(false, c.spec, &tok);
            break;
        case Kind::kRegex:
            ASSERT_TRUE(cm.prepare_regex(c.spec, &tok));
            break;
        case Kind::kGrammar:
            ASSERT_TRUE(cm.prepare_grammar(c.spec, &tok));
            break;
    }
    cm.update(c.path[0]);
    const ConstraintManager::Snapshot snap = cm.snapshot();
    for (size_t i = 1; i < c.path.size(); ++i)
        cm.update(c.path[i]);
    EXPECT_NE(masked_row(cm), rows[1])
        << c.name << ": the end state must differ for the check to mean anything";
    cm.restore(snap);
    EXPECT_EQ(masked_row(cm), rows[1]) << c.name;
}

INSTANTIATE_TEST_SUITE_P(
    Kinds, ConstraintMaskVerdict,
    ::testing::Values(
        VerdictCase{"Json", Kind::kJson, "", {3, 5, 6, 7, 4}},
        VerdictCase{"Schema",
                    Kind::kSchema,
                    R"({"type":"object","properties":{"k":{"type":"integer"}},"required":["k"]})",
                    {3, 5, 6, 7, 4}},
        VerdictCase{"Regex", Kind::kRegex, "(Paris|Lyon)x", {8, 11}},
        VerdictCase{"Grammar", Kind::kGrammar, "root ::= (\"Paris\" | \"Lyon\") \"x\"", {9, 11}}),
    [](const ::testing::TestParamInfo<VerdictCase>& pinfo) { return std::string(pinfo.param.name); });

}  // namespace
}  // namespace imp
