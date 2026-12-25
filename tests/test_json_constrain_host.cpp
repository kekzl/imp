// Host-only cases of tests/test_json_constrain.cu, in test-core (CPU lane): no CUDA call.
#include <gtest/gtest.h>
#include "compute/json_constrain.h"
#include "compute/preamble_gate.h"

#include <cstdint>

namespace imp {
namespace {

// #1067: a container close must restore the continuation pushed at its matching opener. The
// old code popped it and peeked the GRANDPARENT's continuation instead, so after
// `[...,{"k":[..]` the `]` left the FSM in array context and it accepted `,"bare-string"` + `]]`.
TEST(JsonConstrainFsmTest, Issue1067NestedArrayCloseKeepsObjectContext) {
    JsonConstrainer c;
    // Exact shape from the degen_suite repro: object inside array, whose last
    // value is an array — then a dangling key and ']]' closing the '{'.
    EXPECT_FALSE(
        c.sim_token_valid("[\"_classifications\",{\"sentiment\":\"positive\","
                          "\"topics\":[\"phone\",\"camera\"],\"score\"  ]]"));
}

TEST(JsonConstrainFsmTest, ValidNestedDocumentsAccepted) {
    JsonConstrainer c;
    EXPECT_TRUE(c.sim_token_valid("[\"a\",{\"k\":\"v\",\"t\":[\"x\",\"y\"],\"n\":1}]"));
    EXPECT_TRUE(c.sim_token_valid("{\"a\":{\"b\":1},\"c\":2}"));
    EXPECT_TRUE(c.sim_token_valid("{\"a\":[true,false,null],\"b\":{\"c\":[1,2.5e3]}}"));
    EXPECT_TRUE(c.sim_token_valid("[[1,2],[3,4]]"));
    EXPECT_TRUE(c.sim_token_valid("[{\"a\":1},{\"b\":2}]"));
}

TEST(JsonConstrainFsmTest, MismatchedClosersRejected) {
    JsonConstrainer c;
    EXPECT_FALSE(c.sim_token_valid("{\"a\":1]"));
    EXPECT_FALSE(c.sim_token_valid("[1}"));
    EXPECT_FALSE(c.sim_token_valid("[[1,2]]]"));
    EXPECT_FALSE(c.sim_token_valid("{\"a\":{\"b\":1}}}"));
}

TEST(JsonConstrainFsmTest, TrailingContentAfterRootRejected) {
    JsonConstrainer c;
    EXPECT_FALSE(c.sim_token_valid("{\"a\":1}{"));
    EXPECT_FALSE(c.sim_token_valid("[1] 2"));
}

TEST(JsonConstrainFsmTest, MidDocumentStateAfterNestedArrayClose) {
    JsonConstrainer c;
    c.advance_text("{\"t\":[1,2]");
    // Back in the object after the nested array closed: ']' is illegal, a
    // comma must be followed by a key (not a bare value).
    EXPECT_FALSE(c.sim_token_valid("]"));
    EXPECT_TRUE(c.sim_token_valid(",\"k\":3}"));
    EXPECT_FALSE(c.sim_token_valid(",5"));
}

// PreambleGate tests: token IDs are fictitious - the gate only matches the configured
// close_token id and inspects token text for a JSON start char.

constexpr int32_t TOK_THINK_OPEN = 100;
constexpr int32_t TOK_THINK_CLOSE = 101;
constexpr int32_t TOK_TEXT = 200;
constexpr int32_t TOK_OPEN_BRACE = 300;

TEST(PreambleGateTest, DisabledByDefault) {
    PreambleGate g;
    EXPECT_FALSE(g.active());
    EXPECT_FALSE(g.absorb(TOK_TEXT, "hi"));  // gate inactive → don't absorb
}

TEST(PreambleGateTest, ConfigureNoCloseTokenAndNoBudgetStaysDisabled) {
    PreambleGate g;
    g.configure(-1, 0);
    EXPECT_FALSE(g.active());
    EXPECT_FALSE(g.absorb(TOK_TEXT, "hi"));
}

TEST(PreambleGateTest, BudgetOnlyModeActivates) {
    // Non-reasoning model: no </think> token, but we still want a small
    // slack window for markdown fences (```json) or short verbal preambles.
    PreambleGate g;
    g.configure(-1, 8);
    EXPECT_TRUE(g.active());
}

TEST(PreambleGateTest, BudgetOnlyModeAbsorbsMarkdownFenceTokens) {
    PreambleGate g;
    g.configure(-1, 8);

    // Tokens like "```", "json", "\n" all absorbed.
    EXPECT_TRUE(g.absorb(TOK_TEXT, "```"));
    EXPECT_TRUE(g.absorb(TOK_TEXT, "json"));
    EXPECT_TRUE(g.absorb(TOK_TEXT, "\n"));
    EXPECT_TRUE(g.active());

    // Then `{` triggers transition (forwarded to FSM).
    EXPECT_FALSE(g.absorb(TOK_OPEN_BRACE, "{"));
    EXPECT_FALSE(g.active());
}

TEST(PreambleGateTest, BudgetOnlyModeBudgetExhaustionForcesTransition) {
    PreambleGate g;
    g.configure(-1, 3);
    for (int i = 0; i < 2; i++) {
        EXPECT_TRUE(g.absorb(TOK_TEXT, "blah"));
        EXPECT_TRUE(g.active());
    }
    EXPECT_TRUE(g.absorb(TOK_TEXT, "blah"));
    EXPECT_FALSE(g.active());
}

TEST(PreambleGateTest, BudgetOnlyModeIgnoresNegativeTokenIds) {
    // close_token_=-1 should not match any real token. Use TOK_THINK_CLOSE
    // as a stand-in for "any non-{ token" and verify it's absorbed (not
    // treated as a close-match).
    PreambleGate g;
    g.configure(-1, 8);
    EXPECT_TRUE(g.absorb(TOK_THINK_CLOSE, "</think>"));
    EXPECT_TRUE(g.active());
}

TEST(PreambleGateTest, ActivatesAfterConfigure) {
    PreambleGate g;
    g.configure(TOK_THINK_CLOSE, 8192);
    EXPECT_TRUE(g.active());
}

TEST(PreambleGateTest, AbsorbsThinkingTokensThenTransitionsOnClose) {
    PreambleGate g;
    g.configure(TOK_THINK_CLOSE, 8192);

    // Free-form thinking tokens are all absorbed.
    EXPECT_TRUE(g.absorb(TOK_THINK_OPEN, "<think>"));
    EXPECT_TRUE(g.absorb(TOK_TEXT, "let me reason"));
    EXPECT_TRUE(g.absorb(TOK_TEXT, " about this"));
    EXPECT_TRUE(g.active());

    // </think> is consumed by the gate (NOT forwarded to JSON FSM).
    EXPECT_TRUE(g.absorb(TOK_THINK_CLOSE, "</think>"));
    EXPECT_FALSE(g.active());

    // After transition, tokens are no longer absorbed.
    EXPECT_FALSE(g.absorb(TOK_OPEN_BRACE, "{"));
}

TEST(PreambleGateTest, JsonStartCharForcesEarlyTransition) {
    // Model that doesn't think — emits `{` directly. Gate must transition
    // and forward the token so the FSM sees the open brace.
    PreambleGate g;
    g.configure(TOK_THINK_CLOSE, 8192);
    EXPECT_TRUE(g.active());

    EXPECT_FALSE(g.absorb(TOK_OPEN_BRACE, "{"));  // forwarded
    EXPECT_FALSE(g.active());
}

TEST(PreambleGateTest, BracketAlsoTriggersTransition) {
    PreambleGate g;
    g.configure(TOK_THINK_CLOSE, 8192);
    EXPECT_FALSE(g.absorb(TOK_OPEN_BRACE, "["));
    EXPECT_FALSE(g.active());
}

TEST(PreambleGateTest, BudgetExhaustionInsideThinkKeepsGateOpen) {
    PreambleGate g;
    g.configure(TOK_THINK_CLOSE, 3);  // tiny budget, think block open
    for (int i = 0; i < 3; i++) {
        EXPECT_TRUE(g.absorb(TOK_TEXT, "blah"));
        EXPECT_TRUE(g.active());
    }
    // Was: the third token hit the budget and masked the open reasoning (#103 safety cap, before the
    // server think limit existed). Now only </think> ends the preamble.
    EXPECT_TRUE(g.absorb(TOK_THINK_CLOSE, "</think>"));
    EXPECT_FALSE(g.active());
}

TEST(PreambleGateTest, ResetReactivatesGate) {
    PreambleGate g;
    g.configure(TOK_THINK_CLOSE, 8192);
    (void)g.absorb(TOK_THINK_CLOSE, "</think>");  // drives the gate; its state is asserted below
    EXPECT_FALSE(g.active());

    g.reset();
    EXPECT_TRUE(g.active());
    EXPECT_TRUE(g.absorb(TOK_TEXT, "thinking again"));
}

TEST(PreambleGateTest, ResetWhenDisabledStaysDisabled) {
    PreambleGate g;
    EXPECT_FALSE(g.active());
    g.reset();
    EXPECT_FALSE(g.active());
}

TEST(PreambleGateTest, MidStringJsonCharStillTriggers) {
    // Some tokenizers merge punctuation: a token like "Sure!{" should
    // also trigger the transition because { appears in the text.
    PreambleGate g;
    g.configure(TOK_THINK_CLOSE, 8192);
    EXPECT_FALSE(g.absorb(TOK_TEXT, "Sure!{"));
    EXPECT_FALSE(g.active());
}

// ===========================================================================
// Tool-call mode
// ===========================================================================

constexpr int32_t TOK_TOOL_OPEN = 400;   // synthetic <tool_call>

// Strict optional tool call: text before an opener is a free answer. `{`, `[` and a spent budget
// (think tokens included) keep the mask off; only the opener engages the body FSM. Before the fix
// `:root{` and `input#speed[type` ended Qwen4 replies, a think budget of 8192 ended them after </think>.
TEST(PreambleGateTest, StrictToolFreeTextIgnoresBracesAndBudget) {
    PreambleGate g;
    g.configure_tool_calls({TOK_TOOL_OPEN}, "");
    for (int i = 0; i < 4; ++i)
        EXPECT_TRUE(g.absorb(TOK_TEXT, "thinking"));
    EXPECT_TRUE(g.absorb(TOK_THINK_CLOSE, "</think>"));
    EXPECT_TRUE(g.active()) << "</think> alone must not engage the mask";
    EXPECT_TRUE(g.absorb(TOK_OPEN_BRACE, ":root{"));
    EXPECT_TRUE(g.active()) << "`{` in free text";
    EXPECT_TRUE(g.absorb(TOK_TEXT, "input#speed[type"));
    EXPECT_TRUE(g.active()) << "`[` in free text";
    for (int i = 0; i < 4; ++i)
        EXPECT_TRUE(g.absorb(TOK_TEXT, "more answer"));
    EXPECT_TRUE(g.active()) << "a long answer past the budget";
    EXPECT_FALSE(g.in_tool_args());
    EXPECT_TRUE(g.absorb(TOK_TOOL_OPEN, "<tool_call>"));
    EXPECT_TRUE(g.in_tool_args()) << "the opener still engages the body FSM";
    EXPECT_FALSE(g.active());
}

// The budget does not end an open think block: json_schema + enable_thinking on Qwen4 had its
// reasoning masked into the schema at 8192 tokens (server think limit 24576). After </think> the
// structural mask applies as before.
TEST(PreambleGateTest, BudgetDoesNotEndOpenThinkBlock) {
    PreambleGate g;
    g.configure(TOK_THINK_CLOSE, /*max_tokens=*/3);
    for (int i = 0; i < 6; ++i)
        EXPECT_TRUE(g.absorb(TOK_TEXT, "reasoning past the budget"));
    EXPECT_TRUE(g.active()) << "think block still open";
    EXPECT_TRUE(g.absorb(TOK_THINK_CLOSE, "</think>"));
    EXPECT_FALSE(g.active()) << "the schema mask applies after the close";

    PreambleGate n;  // a request that is not reasoning keeps the budget
    n.configure(TOK_THINK_CLOSE, /*max_tokens=*/3, /*thinking_open=*/false);
    EXPECT_FALSE(n.active()) << "reasoning already closed starts OFF";
}

TEST(PreambleGateTest, ToolCallPrefixSplitAcrossTokensThenRearmAndReset) {
    // Llama3: <function= is several tokens, no opener id.
    PreambleGate g;
    g.configure_tool_calls({}, "<function=");
    EXPECT_TRUE(g.absorb(TOK_TEXT, "<"));
    EXPECT_TRUE(g.absorb(TOK_TEXT, "function"));
    EXPECT_TRUE(g.active());
    EXPECT_TRUE(g.absorb(TOK_TEXT, "="));
    EXPECT_TRUE(g.in_tool_args());
    EXPECT_FALSE(g.active());
    EXPECT_FALSE(g.absorb(TOK_OPEN_BRACE, "{")) << "the body goes to the FSM";

    g.rearm_after_call();
    EXPECT_TRUE(g.active()) << "free text again, a second call may follow";
    EXPECT_TRUE(g.absorb(TOK_TEXT, "<function="));
    EXPECT_TRUE(g.in_tool_args());

    g.reset();
    EXPECT_TRUE(g.active());
    EXPECT_FALSE(g.in_tool_args());
}

TEST(PreambleGateTest, LegacyConfigureKeepsBinaryBehavior) {
    // The two-arg configure() must not enable tool detection — protects
    // existing JsonConstrainer/SchemaConstrainer callers that don't know
    // about tools.
    PreambleGate g;
    g.configure(TOK_THINK_CLOSE, 8192);
    EXPECT_TRUE(g.active());

    // A token id that *would* be a tool-opener if registered must be
    // treated as ordinary text here.
    EXPECT_TRUE(g.absorb(TOK_TOOL_OPEN, "<tool_call>"));
    EXPECT_TRUE(g.active());  // still in ACTIVE (preamble), not TOOL_ARGS

    // After that text a `{` is a draft inside the open block; the close token exits (legacy: OFF).
    EXPECT_TRUE(g.absorb(TOK_OPEN_BRACE, "{"));
    EXPECT_TRUE(g.absorb(TOK_THINK_CLOSE, "</think>"));
    EXPECT_FALSE(g.active());
}

TEST(PreambleGateTest, ThinkingAlreadyClosedStartsEnforcing) {
    // Reasoning model, but the prompt already closed <think> (e.g. /no_think):
    // there is no </think> to wait for, so the gate must enforce immediately.
    PreambleGate g;
    g.configure(TOK_THINK_CLOSE, 8192, /*thinking_open=*/false);
    EXPECT_FALSE(g.active()) << "thinking already closed -> mask enforced from token 0";
    EXPECT_FALSE(g.absorb(TOK_TEXT, "Okay")) << "must not absorb a free-form preamble";
}

TEST(PreambleGateTest, ThinkingOpenStillAbsorbsUntilClose) {
    // Normal reasoning request (thinking open) is unchanged: absorb until </think>.
    PreambleGate g;
    g.configure(TOK_THINK_CLOSE, 8192, /*thinking_open=*/true);
    EXPECT_TRUE(g.active());
    EXPECT_TRUE(g.absorb(TOK_TEXT, "reasoning..."));
    EXPECT_TRUE(g.active());
    EXPECT_TRUE(g.absorb(TOK_THINK_CLOSE, "</think>"));
    EXPECT_FALSE(g.active());
}

TEST(PreambleGateTest, JsonDraftInsideReasoningDoesNotEngageMask) {
    // Qwen3.8-27B drafts the answer object while thinking ("Wahrscheinlich: {..."): engaging the
    // mask there completed the JSON inside the block, then EOS, content "" (16 of 18 calls).
    PreambleGate g;
    g.configure(TOK_THINK_CLOSE, 8192, /*thinking_open=*/true);
    EXPECT_TRUE(g.absorb(TOK_TEXT, "Welche Struktur? Wahrscheinlich:"));
    EXPECT_TRUE(g.absorb(TOK_OPEN_BRACE, " {")) << "a draft brace inside reasoning stays in the preamble";
    EXPECT_TRUE(g.absorb(TOK_OPEN_BRACE, "["));
    EXPECT_TRUE(g.active());
    EXPECT_TRUE(g.absorb(TOK_THINK_CLOSE, "</think>"));
    EXPECT_FALSE(g.active());
    EXPECT_FALSE(g.absorb(TOK_OPEN_BRACE, "{")) << "after </think> the brace goes to the FSM";
}

TEST(PreambleGateTest, BudgetOnlyModeUnaffectedByThinkingFlag) {
    // Non-reasoning model (close_token < 0) keeps the small budget window even
    // when thinking_open=false (the flag only matters in close-token mode).
    PreambleGate g;
    g.configure(/*close_token=*/-1, /*max_tokens=*/8, /*thinking_open=*/false);
    EXPECT_TRUE(g.active());
}

}  // namespace
}  // namespace imp
