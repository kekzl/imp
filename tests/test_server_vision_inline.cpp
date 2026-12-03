// Pictures keep their place in the prompt: the parser's mark k becomes block k where the part sat.

#include "vision_inline.h"

#include <gtest/gtest.h>

#include <string>
#include <vector>

using imp::ChatMessage;
using imp::server::count_vision_marks;
using imp::server::gemma4v_image_block;
using imp::server::kVisionPartMark;
using imp::server::mmproj_unsupported;
using imp::server::place_trimmed_vision_blocks;
using imp::server::place_vision_blocks;
using imp::server::strip_vision_marks;
using imp::server::vision_prompt_route;
using imp::server::VisionPromptRoute;

namespace {

std::string mark() { return std::string(kVisionPartMark); }

}  // namespace

TEST(ServerVisionInline, BlocksLandWhereThePartsSat) {
    std::vector<ChatMessage> msgs = {
        {"system", "sys"},
        {"user", "look: " + mark() + " and " + mark()},
        {"assistant", "ok"},
        {"user", mark()},
    };
    const std::vector<std::string> blocks = {"<A>", "<B>", "<C>"};
    ASSERT_EQ(count_vision_marks(msgs), 3u);
    ASSERT_TRUE(place_vision_blocks(msgs, blocks));
    EXPECT_EQ(msgs[1].content, "look: <A> and <B>");
    EXPECT_EQ(msgs[3].content, "<C>");
    EXPECT_EQ(count_vision_marks(msgs), 0u);
}

// A later screenshot leaves every earlier turn's text as it was: the prefix cache keys on it.
TEST(ServerVisionInline, AppendedPictureKeepsEarlierTurns) {
    std::vector<ChatMessage> one = {{"user", "first"}, {"user", mark()}};
    std::vector<ChatMessage> two = {{"user", "first"},
                                    {"user", mark()},
                                    {"assistant", "call"},
                                    {"user", mark()}};
    ASSERT_TRUE(place_vision_blocks(one, std::vector<std::string>{"<P>"}));
    ASSERT_TRUE(place_vision_blocks(two, std::vector<std::string>{"<P>", "<P>"}));
    EXPECT_EQ(one[0].content, two[0].content);
    EXPECT_EQ(one[1].content, two[1].content);
}

TEST(ServerVisionInline, CountMismatchStripsAndReportsFalse) {
    std::vector<ChatMessage> msgs = {{"user", "a" + mark() + "b" + mark() + "c"}};
    EXPECT_FALSE(place_vision_blocks(msgs, std::vector<std::string>{"<A>"}));
    EXPECT_EQ(msgs[0].content, "abc");
    std::vector<ChatMessage> none = {{"user", "plain"}};
    EXPECT_FALSE(place_vision_blocks(none, std::vector<std::string>{}));
    EXPECT_EQ(none[0].content, "plain");
}

TEST(ServerVisionInline, StripRemovesEveryMark) {
    std::vector<ChatMessage> msgs = {{"user", mark() + mark() + "x" + mark()}, {"tool", "t"}};
    strip_vision_marks(msgs);
    EXPECT_EQ(msgs[0].content, "x");
    EXPECT_EQ(msgs[1].content, "t");
}

// A block that itself contains the mark bytes cannot loop the replace.
TEST(ServerVisionInline, BlockContainingTheMarkTerminates) {
    std::vector<ChatMessage> msgs = {{"user", mark()}};
    ASSERT_TRUE(place_vision_blocks(msgs, std::vector<std::string>{"[" + mark() + "]"}));
    EXPECT_EQ(msgs[0].content, "[" + mark() + "]");
}

// mmproj (Gemma GGUF) renders pictures into the first user turn with a hard-coded layout: tools,
// a thinking switch and a picture in a later turn were dropped silently, now a 400 (audit V-4).
TEST(ServerVisionInline, MmprojRefusesWhatItsImageTurnCannotRender) {
    const std::vector<ChatMessage> first = {{"system", "s"}, {"user", mark() + "what is this"}};
    EXPECT_EQ(mmproj_unsupported(first, false, false, ""), "");
    EXPECT_NE(mmproj_unsupported(first, true, false, ""), "");
    EXPECT_NE(mmproj_unsupported(first, false, true, ""), "");
    EXPECT_NE(mmproj_unsupported(first, false, false, "high"), "");
    const std::vector<ChatMessage> later = {{"user", "hello"},
                                            {"assistant", "hi"},
                                            {"user", mark() + "and this"}};
    EXPECT_NE(mmproj_unsupported(later, false, false, ""), "");
    const std::vector<ChatMessage> tool_turn = {{"user", "q"}, {"tool", mark()}};
    EXPECT_NE(mmproj_unsupported(tool_turn, false, false, ""), "");
}

// B-177: the Gemma-4 SafeTensors tower under its Jinja template skips the mmproj refusals above; a GGUF
// mmproj, or that tower under a hard-coded --chat-template, keeps them.
TEST(ServerVisionInline, Gemma4SafeTensorsTakesTheTemplateRoute) {
    EXPECT_EQ(vision_prompt_route(true, true, false, true, true), VisionPromptRoute::kTemplate);
    EXPECT_EQ(vision_prompt_route(true, true, false, true, false), VisionPromptRoute::kMmproj);
    EXPECT_EQ(vision_prompt_route(true, true, false, false, true), VisionPromptRoute::kMmproj);
    EXPECT_EQ(vision_prompt_route(true, true, true, true, false), VisionPromptRoute::kQwen);
    EXPECT_EQ(vision_prompt_route(true, false, false, true, true), VisionPromptRoute::kNone);
    EXPECT_EQ(vision_prompt_route(false, true, false, true, true), VisionPromptRoute::kNone);
}

TEST(ServerVisionInline, Gemma4ImageBlockIsBoiSoftsEoi) {
    EXPECT_EQ(gemma4v_image_block("<|image>", "<|image|>", "<image|>", 3),
              "<|image><|image|><|image|><|image|><image|>");
    EXPECT_EQ(gemma4v_image_block("[", "x", "]", 0), "[]");
}

// HF trims every text part, so whitespace beside a picture goes; whitespace elsewhere stays.
TEST(ServerVisionInline, TrimmedBlocksDropOnlyTheWhitespaceBesideAMark) {
    std::vector<ChatMessage> msgs = {{"system", "keep  this "},
                                     {"user", "  Compare  " + mark() + " and\n" + mark() + "which?\n"},
                                     {"assistant", "a b"},
                                     {"user", "\t" + mark()}};
    ASSERT_TRUE(place_trimmed_vision_blocks(msgs, std::vector<std::string>{"<A>", "<B>", "<C>"}));
    EXPECT_EQ(msgs[0].content, "keep  this ");
    EXPECT_EQ(msgs[1].content, "  Compare<A>and<B>which?\n");
    EXPECT_EQ(msgs[2].content, "a b");
    EXPECT_EQ(msgs[3].content, "<C>");
}

TEST(ServerVisionInline, TrimmedBlocksCountMismatchLeavesTheMessages) {
    const std::vector<ChatMessage> before = {{"user", "a " + mark() + " b"}};
    std::vector<ChatMessage> msgs = before;
    EXPECT_FALSE(place_trimmed_vision_blocks(msgs, std::vector<std::string>{"<A>", "<B>"}));
    EXPECT_EQ(msgs[0].content, before[0].content);
}
