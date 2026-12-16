// The rendered chat-prompt tail is ground truth for whether generation begins inside an open
// <think> block. Regression for #934: Qwen3.5-4B's template mentions enable_thinking but
// defaults to a CLOSED empty block, so the ON heuristic default must flip to OFF.

#include <gtest/gtest.h>

#include "reasoning_split.h"
#include "handlers_internal.h"  // think_opener_kept_
#include "utils.h"              // extract_reasoning, strip_think_block

using imp::server::reconcile_thinking_with_prompt_tail;

// current, explicit_set, tail_has_think, tail_has_close
namespace {
constexpr bool kNotExplicit = false;
constexpr bool kExplicit = true;
}  // namespace

TEST(ThinkingReconcile, ClosedBlockDefaultsOff) {
    // #934: heuristic defaulted ON, template rendered a pre-closed block.
    EXPECT_FALSE(reconcile_thinking_with_prompt_tail(/*current=*/true, kNotExplicit,
                                                     /*think=*/true, /*close=*/true));
}

TEST(ThinkingReconcile, OpenPrefixTurnsOn) {
    // Qwen3.6-style open <think>\n prefix: model is mid-reasoning.
    EXPECT_TRUE(reconcile_thinking_with_prompt_tail(/*current=*/false, kNotExplicit,
                                                    /*think=*/true, /*close=*/false));
}

TEST(ThinkingReconcile, OpenPrefixWinsEvenWhenExplicit) {
    // An open block is unambiguous ground truth regardless of the request flag.
    EXPECT_TRUE(reconcile_thinking_with_prompt_tail(/*current=*/false, kExplicit,
                                                    /*think=*/true, /*close=*/false));
}

TEST(ThinkingReconcile, NoThinkKeepsCurrent) {
    // Templateless / force-append path: no <think> in the tail — leave the
    // upstream decision (heuristic or explicit) untouched, both directions.
    EXPECT_TRUE(reconcile_thinking_with_prompt_tail(/*current=*/true, kNotExplicit,
                                                    /*think=*/false, /*close=*/false));
    EXPECT_FALSE(reconcile_thinking_with_prompt_tail(/*current=*/false, kNotExplicit,
                                                     /*think=*/false, /*close=*/false));
}

TEST(ThinkingReconcile, ExplicitRequestNotDowngradedOnClosedBlock) {
    // A caller that explicitly asked for thinking keeps their choice; a
    // closed-block template cannot honor it, but we do not silently flip it.
    EXPECT_TRUE(reconcile_thinking_with_prompt_tail(/*current=*/true, kExplicit,
                                                    /*think=*/true, /*close=*/true));
}

TEST(ThinkingReconcile, StrayCloseWithoutOpenKeepsCurrent) {
    // </think> with no <think> in-window is not a closed block — keep current.
    EXPECT_TRUE(reconcile_thinking_with_prompt_tail(/*current=*/true, kNotExplicit,
                                                    /*think=*/false, /*close=*/true));
}

// strip_think_block from the shared split_last_think helper (#557): the happy path keeps the
// answer; an unclosed trailing/leading <think> is discarded
// since the model never finished the block.
TEST(StripThinkBlock, RemovesBlockAndKeepsAnswer) {
    std::string t = "<think>\nreasoning here\n</think>\n\nThe answer is 4.";
    strip_think_block(t);
    EXPECT_EQ(t.find("<think>"), std::string::npos);
    EXPECT_EQ(t.find("</think>"), std::string::npos);
    EXPECT_NE(t.find("The answer is 4."), std::string::npos);
}

TEST(StripThinkBlock, DiscardsUnclosedTrailingThink) {
    std::string text = "<think>reasoning</think><think>unclosed";
    strip_think_block(text);
    EXPECT_EQ(text, "");
}

TEST(StripThinkBlock, EmptyContentAfterCloseClears) {
    std::string text = "<think>a</think>";
    strip_think_block(text);
    EXPECT_EQ(text, "");
}

TEST(StripThinkBlock, UnclosedLeadingThinkClears) {
    std::string text = "<think>never finished thinking";
    strip_think_block(text);
    EXPECT_EQ(text, "");
}

// ---------------------------------------------------------------------------
// Structured output vs thinking (#1431)
// ---------------------------------------------------------------------------

using imp::server::should_stamp_thinking_off;
using imp::server::structured_output_excludes_thinking;

// json_schema was missing from this list, returning empty content whenever a model's
// </think> is a multi-token BPE sequence: the gate held the mask open for a reasoning block
// that never closed in the text the splitter reads. Each flag pinned separately.
TEST(StructuredOutputThinking, EveryWholeReplyConstraintExcludesThinking) {
    EXPECT_TRUE(structured_output_excludes_thinking(true, false, false, false, false));   // json_mode
    EXPECT_TRUE(structured_output_excludes_thinking(false, true, false, false, false));   // forced call
    EXPECT_TRUE(structured_output_excludes_thinking(false, false, true, false, false));   // json_schema
    EXPECT_TRUE(structured_output_excludes_thinking(false, false, false, true, false));   // regex
    EXPECT_TRUE(structured_output_excludes_thinking(false, false, false, false, true));   // grammar
}

TEST(StructuredOutputThinking, AnUnconstrainedRequestMayStillThink) {
    EXPECT_FALSE(structured_output_excludes_thinking(false, false, false, false, false));
}

// tool_choice auto keeps the thinking default, as vLLM does: only a call the FSM forces from the first
// token (required / named, not strict optional) excludes it. Before, any `tools` turned thinking off.
TEST(StructuredOutputThinking, OnlyAForcedToolCallExcludesThinking) {
    using imp::server::tools_force_call;
    EXPECT_FALSE(tools_force_call(/*has_tools=*/true, /*has_tool_constraint=*/false, false));  // auto
    EXPECT_TRUE(tools_force_call(true, true, /*constraint_optional=*/false));                  // required
    EXPECT_FALSE(tools_force_call(true, true, /*constraint_optional=*/true));                  // strict auto
    EXPECT_FALSE(tools_force_call(/*has_tools=*/false, false, false));
    EXPECT_FALSE(structured_output_excludes_thinking(false, tools_force_call(true, false, false), false,
                                                     false, false));
}

// Not stamping != stamping false: unstamped, a template uses its own default (Qwen3.8's is
// an open <think>), so a request that doesn't want thinking must stamp it off even with a
// non-zero budget (#1431 second half).
TEST(StructuredOutputThinking, StampsOffWhenThinkingIsUnwantedNotOnlyOnZeroBudget) {
    EXPECT_TRUE(should_stamp_thinking_off(/*is_think_model=*/true, /*enable_thinking=*/false,
                                          /*budget_disabled=*/false, /*want_thinking=*/false));
    // The pre-existing reason still stamps.
    EXPECT_TRUE(should_stamp_thinking_off(true, false, /*budget_disabled=*/true, /*want=*/true));
}

TEST(StructuredOutputThinking, NeverStampsWhenThinkingIsActuallyOn) {
    // enable_thinking true means the prompt carries an open block on purpose;
    // stamping it off here would contradict the render.
    EXPECT_FALSE(should_stamp_thinking_off(true, /*enable_thinking=*/true, false, true));
    EXPECT_FALSE(should_stamp_thinking_off(true, /*enable_thinking=*/true, true, false));
    // Not a reasoning model at all: nothing to say either way.
    EXPECT_FALSE(should_stamp_thinking_off(/*is_think_model=*/false, false, true, false));
}

// B-178: Gemma-4 has no <think> token but its template reads enable_thinking; the explicit switch
// reached it neither way (tools: thinking on for enable_thinking:false, 377 tokens both arms).
TEST(StructuredOutputThinking, TemplateSwitchReachesNonThinkTokenTemplates) {
    using imp::server::template_thinking_switch;
    EXPECT_EQ(template_thinking_switch(false, /*mentions=*/true, false, /*set=*/true, /*on=*/false), -1);
    EXPECT_EQ(template_thinking_switch(false, true, false, true, /*on=*/true), 1);
    // Unset: the template default (Gemma-4 tools path stamps on itself).
    EXPECT_EQ(template_thinking_switch(false, true, false, /*set=*/false, false), 0);
    // <think> models keep should_stamp_thinking_off; Harmony its channel rule; no switch, no stamp.
    EXPECT_EQ(template_thinking_switch(/*is_think_model=*/true, true, false, true, false), 0);
    EXPECT_EQ(template_thinking_switch(false, true, /*harmony=*/true, true, false), 0);
    EXPECT_EQ(template_thinking_switch(false, /*mentions=*/false, false, true, false), 0);
}

// gpt-oss reasons in the analysis channel regardless of enable_thinking: a whole-reply constraint
// with no channel header landed nowhere and content came back empty (degen_suite constrained 4/4).
TEST(StructuredOutputThinking, HarmonyConstraintSkipsTheAnalysisChannel) {
    using imp::server::harmony_skip_analysis;
    EXPECT_TRUE(harmony_skip_analysis(true, /*json_mode=*/true, false, false, false, false));
    EXPECT_TRUE(harmony_skip_analysis(true, false, false, /*schema=*/true, false, false));
    EXPECT_TRUE(harmony_skip_analysis(true, false, false, false, /*regex=*/true, false));
    EXPECT_TRUE(harmony_skip_analysis(true, false, false, false, false, /*grammar=*/true));
    // Tool calls ride the commentary channel; an unconstrained reply keeps its reasoning.
    EXPECT_FALSE(harmony_skip_analysis(true, true, /*has_tools=*/true, false, false, false));
    EXPECT_FALSE(harmony_skip_analysis(true, false, false, false, false, false));
    // Not Harmony: the <think> families go through should_stamp_thinking_off.
    EXPECT_FALSE(harmony_skip_analysis(false, true, false, false, false, false));
}

// Thinking off keeps <think> as a provisional stop id; Flint opens with it anyway. The non-stream reply
// keeps the opener as the stream driver does, so a reply cut before </think> is reasoning, not content.
TEST(ThinkingReconcile, NonStreamKeepsTheThinkOpenerOfAModelThatReasonsAnyway) {
    static ServerState& state = *new ServerState();
    state.default_args.reasoning_format = "deepseek";
    ChatRequestContext ctx;
    ctx.snap.think_start_id = 150006;
    ctx.snap.is_think_model = true;
    ctx.snap.enable_thinking = false;
    EXPECT_TRUE(think_opener_kept_(state, ctx, 150006));
    EXPECT_FALSE(think_opener_kept_(state, ctx, 150007));
    const auto [reasoning, content] = extract_reasoning("<think>The user wants me to create");
    EXPECT_EQ(reasoning, "The user wants me to create");
    EXPECT_EQ(content, "");
    // reasoning_format none: no extraction, the opener stays a dropped stop id (stream does the same).
    state.default_args.reasoning_format = "none";
    EXPECT_FALSE(think_opener_kept_(state, ctx, 150006));
    ctx.snap.enable_thinking = true;
    EXPECT_TRUE(think_opener_kept_(state, ctx, 150006));
}
