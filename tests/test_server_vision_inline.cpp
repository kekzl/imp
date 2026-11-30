// Pictures keep their place in the prompt: the parser's mark k becomes block k where the part sat.

#include "vision_inline.h"
#include "vision_parts.h"

#include "model/chat_template.h"
#include "model/tokenizer.h"
#include "vision/mmproj_prompt.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

using imp::ChatMessage;
using imp::server::count_vision_marks;
using imp::server::kVisionPartMark;
using imp::server::place_vision_blocks;
using imp::server::strip_vision_marks;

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

// ---- mmproj (Gemma GGUF) prompt, audit V-4 ----

namespace {

enum : int32_t { kSot = 259, kEot, kBoi, kEoi, kSoft };

imp::Tokenizer gemma_tokenizer() {
    std::vector<std::string> v = {"<unk>", "<s>", "</s>"};
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        v.emplace_back(buf);
    }
    for (const char* s :
         {"<start_of_turn>", "<end_of_turn>", "<start_of_image>", "<end_of_image>", "<image_soft_token>"})
        v.emplace_back(s);
    imp::Tokenizer tok;
    EXPECT_TRUE(tok.load_vocab(v, std::vector<float>(v.size(), 0.0f), 1, 2));
    std::vector<int32_t> types(v.size(), 1);
    for (int b = 3; b < kSot; ++b)
        types[b] = 6;  // BYTE
    for (int id = kSot; id <= kSoft; ++id)
        types[id] = 3;  // CONTROL: pre-split in encode, as a Gemma GGUF marks them
    tok.load_token_types(types);
    tok.set_type("spm");
    tok.set_add_bos(true);
    tok.set_add_space_prefix(false);
    return tok;
}

// Gemma-shaped Jinja: a tools block, then one turn per message.
constexpr const char* kGemmaJinja =
    "{% if tools %}<start_of_turn>system\n{% for t in tools %}TOOL {{ t.function.name }}\n{% endfor %}"
    "<end_of_turn>\n{% endif %}{% for m in messages %}<start_of_turn>"
    "{% if m.role == 'assistant' %}model{% else %}{{ m.role }}{% endif %}\n{{ m.content }}<end_of_turn>\n"
    "{% endfor %}<start_of_turn>model\n";

constexpr imp::MmprojImageTokens kGemmaIds{kSoft, kBoi, kEoi, 4};

}  // namespace

// The picture of turn 3 stays in turn 3 and the tool definitions render beside it: the old
// hard-coded image turn put every picture into turn 1 and rendered 0 tool definitions.
TEST(ServerVisionInline, MmprojPictureKeepsItsTurnAndToolsRender) {
    const imp::Tokenizer tok = gemma_tokenizer();
    imp::ChatTemplate tpl;
    ASSERT_TRUE(tpl.init(imp::ChatTemplateFamily::GEMMA, tok, kGemmaJinja));
    std::vector<ChatMessage> msgs = {{"user", "hello"}, {"assistant", "hi"}, {"user", "what is " + mark()}};
    ASSERT_EQ(place_mmproj_vision_blocks(tok, kGemmaIds, 1, msgs), "");
    const std::vector<imp::ToolFunction> tools = {{"get_weather", "d", R"({"type":"object"})"}};
    std::vector<int32_t> ids = tpl.apply_with_tools(tok, msgs, tools);
    ASSERT_TRUE(imp::expand_mmproj_image_placeholders(ids, kGemmaIds, 1));

    EXPECT_EQ(std::count(ids.begin(), ids.end(), kSoft), 4);
    EXPECT_EQ(std::count(ids.begin(), ids.end(), kBoi), 1);
    EXPECT_NE(tok.decode(ids).find("TOOL get_weather"), std::string::npos) << tok.decode(ids);
    // Turns opened before the picture: tools, user, model, user = 4.
    const auto boi = std::find(ids.begin(), ids.end(), kBoi);
    ASSERT_NE(boi, ids.end());
    EXPECT_EQ(std::count(ids.begin(), boi, kSot), 4);
    EXPECT_EQ(*(boi + 5), kEoi);
}

TEST(ServerVisionInline, MmprojUnpairedMarksLeadTheFirstUserTurn) {
    const imp::Tokenizer tok = gemma_tokenizer();
    std::vector<ChatMessage> msgs = {{"system", "s"}, {"user", "two pictures"}};
    ASSERT_EQ(place_mmproj_vision_blocks(tok, kGemmaIds, 2, msgs), "");
    EXPECT_EQ(msgs[1].content, "<image_soft_token><image_soft_token>two pictures");
    std::vector<ChatMessage> no_user = {{"system", "s"}};
    EXPECT_NE(place_mmproj_vision_blocks(tok, kGemmaIds, 1, no_user), "");
}

TEST(ServerVisionInline, MmprojSoftTokenWithoutTextIsRefused) {
    const imp::Tokenizer tok = gemma_tokenizer();
    std::vector<ChatMessage> msgs = {{"user", mark()}};
    EXPECT_NE(place_mmproj_vision_blocks(tok, {99999, kBoi, kEoi, 4}, 1, msgs), "");
}
