// B-230: a strict tool beside a response format is "tool calls or the JSON answer", as vLLM's Or format.
#include <gtest/gtest.h>

#include "compute/call_or_answer.h"

#include <algorithm>

namespace imp {
namespace {

using Stage = CallOrAnswer::Stage;
const std::vector<std::string> kTexts = {"</s>", "{", "\n", "Hi", "<tool_call>", "<", "tool_call>", "<x"};

bool has(const MaskAlternatives& a, int32_t id) {
    return std::find(a.ids.begin(), a.ids.end(), id) != a.ids.end();
}

TEST(CallOrAnswer, TheAnswerClosesTheChoice) {
    CallOrAnswer c;
    c.start(kTexts, "<tool_call>", {0});
    const MaskAlternatives first = c.alternatives();
    EXPECT_FALSE(first.only) << "the answer's own grammar stays allowed";
    EXPECT_EQ(first.ids, (std::vector<int32_t>{4, 5}));
    EXPECT_FALSE(c.consume(2));
    EXPECT_EQ(c.state().stage, Stage::kChoice) << "the blank line after </think> decides nothing";
    EXPECT_FALSE(c.consume(1));
    EXPECT_EQ(c.state().stage, Stage::kAnswer);
    EXPECT_TRUE(c.alternatives().ids.empty());
}

TEST(CallOrAnswer, AnOpenerOfSeveralTokensHasToBeFinished) {
    CallOrAnswer c;
    c.start(kTexts, "<tool_call>", {0});
    EXPECT_TRUE(c.consume(5));
    const MaskAlternatives rest = c.alternatives();
    EXPECT_TRUE(rest.only);
    EXPECT_EQ(rest.ids, std::vector<int32_t>{6});
}

TEST(CallOrAnswer, AfterACallOnlyAnotherCallOrTheEnd) {
    CallOrAnswer c;
    c.start(kTexts, "<tool_call>", {0});
    c.call_opened();
    MaskAlternatives a = c.alternatives();
    EXPECT_TRUE(a.only);
    for (int32_t id : {0, 2, 4, 5})
        EXPECT_TRUE(has(a, id)) << id;
    EXPECT_FALSE(has(a, 1)) << "no JSON after a call";
    EXPECT_FALSE(has(a, 3)) << "no free text after a call";
    EXPECT_TRUE(c.consume(2));
    EXPECT_FALSE(has(c.alternatives(), 2)) << "one separator, no blank-line loop";
}

}  // namespace
}  // namespace imp
