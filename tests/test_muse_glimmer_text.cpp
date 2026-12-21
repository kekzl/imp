// Muse Glimmer 1.5: tokenizer ids and production prompts equal to HF, turn markers, effort levels.
// Expected values: tests/refs/gen_muse_glimmer_fixture.py (HF tokenizers + apply_chat_template).

#include "model/chat_template.h"
#include "model/jinja.h"
#include "muse_fixture.h"
#include "refs/chat_template_goldens.h"

#include <algorithm>
#include <string>
#include <vector>

namespace {

using imp::ChatMessage;
using imp::ChatTemplate;
using imp::ChatTemplateFamily;
using Ids = std::vector<int32_t>;
namespace mf = muse_fixture;

ChatTemplate muse_template() {
    const std::string& src = chat_goldens::k_muse_template;
    ChatTemplate tpl;
    EXPECT_TRUE(tpl.init(ChatTemplate::detect_family(src), mf::tokenizer(), src));
    tpl.set_template_kwargs(R"({"current_date": "2026-01-01"})");
    return tpl;
}

std::vector<ChatMessage> to_messages(const nlohmann::ordered_json& msgs) {
    std::vector<ChatMessage> out;
    for (const auto& m : msgs) {
        ChatMessage c{m["role"], m["content"]};
        c.reasoning_content = m.value("reasoning_content", "");
        if (m.contains("tool_calls"))
            c.tool_calls_json = m["tool_calls"].dump();
        c.tool_call_id = m.value("tool_call_id", "");
        c.name = m.value("name", "");
        out.push_back(std::move(c));
    }
    return out;
}

bool ends_with(const Ids& ids, const Ids& tail) {
    return ids.size() >= tail.size() && std::equal(tail.begin(), tail.end(), ids.end() - tail.size());
}

const Ids kGenerationPrompt{mf::kStart, 140680};
const Ids kUserOpener{mf::kStart, 140680, 328, 76976, mf::kMessage};

}  // namespace

TEST(MuseGlimmerTokenizer, EncodeAndDecodeMatchHuggingFace) {
    const auto& strings = mf::cases()["strings"];
    ASSERT_GE(strings.size(), 32U);
    for (const auto& c : strings) {
        const std::string text = c["text"];
        Ids ids = mf::tokenizer().encode(text, /*no_prefix=*/true);
        if (!ids.empty() && ids[0] == mf::kBos && !text.starts_with("<|begin_of_text|>"))
            ids.erase(ids.begin());
        EXPECT_EQ(ids, c["ids"].get<Ids>()) << c["text"];
        EXPECT_EQ(mf::tokenizer().decode(ids), c["decoded"].get<std::string>()) << c["text"];
    }
}

TEST(MuseGlimmerChat, PromptsMatchHuggingFace) {
    const auto& prompts = mf::cases()["prompts"];
    ASSERT_EQ(prompts.size(), 11U);
    for (const auto& c : prompts) {
        ChatTemplate tpl = muse_template();
        const auto msgs = to_messages(c["messages"]);
        const std::string effort = c["reasoning_effort"].is_null() ? "" : c["reasoning_effort"];
        if (!c["schema"].is_null())
            tpl.set_response_schema(c["schema"].dump());
        std::vector<imp::ToolFunction> tools;
        for (const auto& t : c["tools"].is_null() ? nlohmann::ordered_json::array() : c["tools"])
            tools.push_back(
                {t["function"]["name"], t["function"]["description"], t["function"]["parameters"].dump()});
        const auto& tok = mf::tokenizer();
        const std::string text = tools.empty() ? tpl.render_jinja(tok, msgs, true, false, false, effort)
                                               : tpl.render_jinja_with_tools(tok, msgs, tools, "auto", true,
                                                                             false, false, effort);
        EXPECT_EQ(text, c["text"].get<std::string>()) << c["name"];
        const Ids ids = tools.empty() ? tpl.apply(tok, msgs, false, false, effort)
                                      : tpl.apply_with_tools(tok, msgs, tools, "auto", false, false, effort);
        EXPECT_EQ(ids, c["ids"].get<Ids>()) << c["name"];
        EXPECT_EQ(std::count(ids.begin(), ids.end(), mf::kBos), 1) << c["name"];
    }
}

TEST(MuseGlimmerChat, OnlyEndOfTurnStops) {
    const ChatTemplate tpl = muse_template();
    EXPECT_EQ(tpl.family(), ChatTemplateFamily::MUSE);
    EXPECT_EQ(ChatTemplate::parse_family("muse"), ChatTemplateFamily::MUSE);
    EXPECT_STREQ(imp::chat_template_family_name(ChatTemplateFamily::MUSE), "muse");
    EXPECT_EQ(tpl.stop_token_ids(), Ids{mf::kEot});
}

TEST(MuseGlimmerChat, FallsBackToRawWithoutTheMarkers) {
    imp::Tokenizer tok;
    ASSERT_TRUE(tok.load_vocab({"<unk>", "a", "<|start|>"}, {0.0F, 0.0F, 0.0F}, -1, 0));
    ChatTemplate tpl;
    EXPECT_FALSE(tpl.init(ChatTemplateFamily::MUSE, tok, chat_goldens::k_muse_template));
    EXPECT_EQ(tpl.family(), ChatTemplateFamily::RAW);
}

TEST(MuseGlimmerChat, SuppressedThinkingOpensTheUserMessage) {
    const ChatTemplate tpl = muse_template();
    const std::vector<ChatMessage> msgs{{"system", "Be terse."}, {"user", "hi"}};
    const std::vector<imp::ToolFunction> tools{{"save", "", "{}"}};
    const auto& tok = mf::tokenizer();
    EXPECT_TRUE(ends_with(tpl.apply(tok, msgs), kGenerationPrompt));
    EXPECT_TRUE(ends_with(tpl.apply(tok, msgs, true), kUserOpener));
    EXPECT_TRUE(ends_with(tpl.apply_with_tools(tok, msgs, tools, "auto", true), kUserOpener));
    // No Qwen3 "/no_think" suffix on the system turn.
    EXPECT_EQ(tpl.render_jinja(tok, msgs, true, true), tpl.render_jinja(tok, msgs, true, false));
}

TEST(MuseGlimmerChat, ContinueFinalStaysInsideTheUserMessage) {
    ChatTemplate tpl = muse_template();
    tpl.set_continue_final(true);
    const auto& tok = mf::tokenizer();
    // The template writes "<|" as "< |": the cut has to find the text as it was rendered.
    for (const std::string text : {"Hello world", "a <|eom|> b"}) {
        const Ids ids = tpl.apply(tok, {{"user", "hi"}, {"assistant", text}}, true);
        const Ids tail = tok.encode(text == "Hello world" ? text : "a < |eom|> b", true);
        Ids want = kUserOpener;
        want.insert(want.end(), tail.begin(), tail.end());
        EXPECT_TRUE(ends_with(ids, want)) << text;
        EXPECT_EQ(std::count(ids.begin(), ids.end(), mf::kEom), 0) << text;
    }
}

TEST(MuseGlimmerChat, EffortLevelsAreNamesOnly) {
    const ChatTemplate tpl = muse_template();
    EXPECT_EQ(tpl.reasoning_effort_values(), (std::vector<std::string>{"low", "medium", "high", "xhigh"}));
    EXPECT_EQ(tpl.reasoning_effort_default(), "xhigh");
    for (const char* ok : {"", "low", "medium", "high", "xhigh"}) {
        EXPECT_EQ(tpl.reasoning_effort_error(ok), "") << ok;
        EXPECT_EQ(tpl.effective_reasoning_effort(ok), ok);
    }
    for (const char* off : {"none", "minimal", "off"})
        EXPECT_EQ(tpl.effective_reasoning_effort(off), "low") << off;
    for (const char* bad : {"max", "32", "0.5", "LOW"}) {  // the template raises on each
        EXPECT_NE(tpl.reasoning_effort_error(bad).find("low, medium, high, xhigh"), std::string::npos) << bad;
        EXPECT_EQ(tpl.effective_reasoning_effort(bad), bad);
    }
}

TEST(JinjaFromJson, EscapesDecodeAsJson) {
    const imp::jinja::Value v = imp::jinja::value_from_json(
        R"({"s": "\u001b[0m\b\f \u00e9\u20ac \ud83d\ude00", "lone": "\ud83dx", "bad": "\uZZ"})");
    ASSERT_TRUE(v.is_object());
    EXPECT_EQ(v.get(std::string("s")).to_string(), "\x1b[0m\b\f \xc3\xa9\xe2\x82\xac \xf0\x9f\x98\x80");
    EXPECT_EQ(v.get(std::string("lone")).to_string(), "\xef\xbf\xbdx");
    EXPECT_EQ(v.get(std::string("bad")).to_string(), "uZZ");
}
