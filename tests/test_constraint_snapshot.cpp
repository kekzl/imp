// Snapshot / restore of the constrainers' FSM state (row 125: a sampled verify masks each chunk row in
// the state after the drafts before it, then restores). Each case advances N tokens, snapshots,
// advances M, restores: the mask and state equal the snapshot point, and replaying the M tokens reaches
// the straight path's state. CPU only: test vocabularies, no tokenizer, no device buffers.

#include <gtest/gtest.h>

#include "compute/gbnf_grammar.h"
#include "compute/grammar_constrain.h"
#include "compute/json_constrain.h"
#include "compute/json_schema.h"
#include "compute/preamble_gate.h"
#include "compute/regex_constrain.h"
#include "compute/schema_constrain.h"

#include <cstdint>
#include <string>
#include <vector>

namespace imp {
namespace {

void feed(JsonConstrainer& c, const std::vector<int32_t>& ids) {
    for (int32_t t : ids)
        c.update(t);
}

void feed(SchemaConstrainer& c, const std::vector<int32_t>& ids) {
    for (int32_t t : ids)
        c.update(t);
}

// The preamble gate is part of the state: the think block below ("hmm", then '[') is absorbed by a
// gate restored as ACTIVE; a gate left OFF hands both to the grammar.
TEST(ConstraintSnapshot, JsonRoundTripsGrammarAndPreamble) {
    //                                   0          1          2      3    4      5    6    7    8    9    10
    //                                   11
    const std::vector<std::string> v = {"<think>", "</think>", "hmm", "{", "\"k\"", ":",
                                        "1",       "2",        "}",   "[", "]",     ","};
    JsonConstrainer c;
    (void)c.mask_for_test(v);  // installs the vocabulary
    c.set_preamble(/*close_token=*/1, /*max_tokens=*/64, /*thinking_open=*/true);
    const std::vector<int32_t> think = {2, 9};            // hmm [
    const std::vector<int32_t> answer = {1, 3, 4, 5, 6};  // </think> { "k" : 1

    const JsonConstrainer::Snapshot snap = c.snapshot();
    const std::vector<uint8_t> mask0 = c.mask_for_test(v);
    const uint16_t cats0 = c.allowed_categories_for_test();
    feed(c, think);
    feed(c, answer);
    const std::vector<uint8_t> straight = c.mask_for_test(v);
    ASSERT_NE(straight, mask0);

    c.restore(snap);
    EXPECT_EQ(c.mask_for_test(v), mask0);
    EXPECT_EQ(c.allowed_categories_for_test(), cats0);
    feed(c, think);
    EXPECT_EQ(c.mask_for_test(v), mask0) << "think tokens absorbed: the gate came back ACTIVE";
    feed(c, answer);
    EXPECT_EQ(c.mask_for_test(v), straight) << "replay after restore must reach the straight path's state";
}

// Mid-number snapshot: the RFC 8259 number sub-state (#1104) round-trips with the grammar.
TEST(ConstraintSnapshot, JsonRoundTripsTheNumberSubState) {
    const std::vector<std::string> v = {"{", "\"k\"", ":", "1", ".", "5", "}", ","};
    JsonConstrainer c;
    (void)c.mask_for_test(v);
    feed(c, {0, 1, 2, 3});  // {"k":1
    const JsonConstrainer::Snapshot snap = c.snapshot();
    const std::vector<uint8_t> mask0 = c.mask_for_test(v);
    feed(c, {4, 5, 6});  // .5}
    const std::vector<uint8_t> straight = c.mask_for_test(v);
    ASSERT_NE(straight, mask0);
    c.restore(snap);
    EXPECT_EQ(c.mask_for_test(v), mask0);
    EXPECT_TRUE(c.sim_token_valid(".5}"));
    EXPECT_FALSE(c.sim_token_valid("..")) << "a second '.' stays illegal: num_seen_frac restored";
    feed(c, {4, 5, 6});
    EXPECT_EQ(c.mask_for_test(v), straight);
}

TEST(ConstraintSnapshot, SchemaRoundTripsTheFrameStack) {
    auto schema = parse_json_schema(
        R"({"type":"object","properties":{"color":{"type":"string","enum":["red","green","blue"]},)"
        R"("n":{"type":"integer"}},"required":["color","n"]})");
    ASSERT_NE(schema, nullptr);
    SchemaConstrainer c;
    ASSERT_TRUE(c.init_grammar_for_test(std::move(schema)));
    //                                   0    1            2    3     4      5     6    7        8    9    10
    const std::vector<std::string> v = {"{", "\"color\"", ":", "\"", "gre", "en",
                                        ",", "\"n\"",     "4", "2",  "}"};
    (void)c.mask_for_test(v);
    feed(c, {0, 1, 2, 3, 4});  // {"color":"gre
    const SchemaConstrainer::Snapshot snap = c.snapshot();
    const std::vector<uint8_t> mask0 = c.mask_for_test(v);
    const std::vector<int32_t> tail = {5, 3, 6, 7, 2, 8};  // en","n":4
    feed(c, tail);
    const std::vector<uint8_t> straight = c.mask_for_test(v);
    ASSERT_NE(straight, mask0);

    c.restore(snap);
    EXPECT_EQ(c.mask_for_test(v), mask0);
    EXPECT_TRUE(c.completes_for_test("en\",\"n\":42}"));
    EXPECT_FALSE(c.completes_for_test("ay\",\"n\":42}")) << "enum prefix 'gre' restored";
    feed(c, tail);
    EXPECT_EQ(c.mask_for_test(v), straight);
    EXPECT_TRUE(c.completes_for_test("2}"));
}

TEST(ConstraintSnapshot, RegexRoundTripsStatesAndPreamble) {
    RegexConstrainer c;
    ASSERT_TRUE(c.init_pattern_only("(red|green|blue)-[0-9][0-9]"));
    c.set_preamble(/*close_token=*/5, /*max_tokens=*/64, /*thinking_open=*/true);
    ASSERT_TRUE(c.preamble().active());
    ASSERT_TRUE(c.update_text("gr"));

    const RegexConstrainer::Snapshot snap = c.snapshot();
    (void)c.preamble().absorb(5, "</think>");
    ASSERT_FALSE(c.preamble().active());
    ASSERT_TRUE(c.update_text("een-4"));
    ASSERT_TRUE(c.would_accept("2"));

    c.restore(snap);
    EXPECT_TRUE(c.preamble().active()) << "gate restored";
    EXPECT_FALSE(c.would_accept("2"));
    EXPECT_TRUE(c.would_accept("een"));
    EXPECT_FALSE(c.would_accept("ed")) << "'gr' restored, not the start set";
    EXPECT_FALSE(c.is_done());
    ASSERT_TRUE(c.update_text("een-4"));
    ASSERT_TRUE(c.update_text("2"));
    EXPECT_TRUE(c.is_done());
}

TEST(ConstraintSnapshot, GrammarRoundTripsStacksAndPreamble) {
    GrammarConstrainer c;
    ASSERT_TRUE(c.init_grammar_only("root ::= \"[\" item (\",\" item)* \"]\"\nitem ::= [0-9]+\n"));
    c.set_preamble(/*close_token=*/5, /*max_tokens=*/64, /*thinking_open=*/true);
    ASSERT_TRUE(c.update_text("[1,"));

    const GrammarConstrainer::Snapshot snap = c.snapshot();
    (void)c.preamble().absorb(5, "</think>");
    ASSERT_TRUE(c.update_text("23]"));
    ASSERT_TRUE(c.is_done());

    c.restore(snap);
    EXPECT_TRUE(c.preamble().active());
    EXPECT_FALSE(c.is_done());
    EXPECT_FALSE(c.would_accept("]")) << "after ',' an item is owed";
    EXPECT_TRUE(c.would_accept("4"));
    ASSERT_TRUE(c.update_text("23]"));
    EXPECT_TRUE(c.is_done());
}

// A token can end mid-codepoint: the half-decoded character is state too.
TEST(ConstraintSnapshot, GrammarRoundTripsAPartialCodepoint) {
    GbnfMatcher m;
    ASSERT_TRUE(m.compile("root ::= \"\xC3\xA9\" \"x\"\n"));
    m.reset();
    ASSERT_TRUE(m.update_text("\xC3"));
    const GbnfMatcher::State snap = m.snapshot();
    ASSERT_TRUE(m.update_text("\xA9"));
    ASSERT_TRUE(m.would_accept("x"));
    m.restore(snap);
    EXPECT_FALSE(m.would_accept("x")) << "the lead byte waits for its continuation";
    EXPECT_TRUE(m.would_accept("\xA9x"));
    ASSERT_TRUE(m.update_text("\xA9x"));
    EXPECT_TRUE(m.is_done());
}

TEST(ConstraintSnapshot, PreambleGateIsAValue) {
    PreambleGate g;
    g.configure(/*close_token=*/7, /*max_tokens=*/4);
    ASSERT_TRUE(g.active());
    const PreambleGate snap = g;
    (void)g.absorb(7, "</think>");
    ASSERT_FALSE(g.active());
    g = snap;
    EXPECT_TRUE(g.active());
    EXPECT_FALSE(g.absorb(1, "{")) << "restored gate exits on the JSON start again";
}

}  // namespace
}  // namespace imp
