// B-177: a Gemma-4 SafeTensors picture renders byte-equal to HF Gemma4Processor through the server's
// path (mark -> processor text, then the model's own template), in a later user turn, with tools and
// thinking. Oracle: tests/fixtures/gemma4v_prompt.json (transformers 5.22.1, gemma-4-E4B-it). CPU, no
// model: a toy vocabulary carries the template's special tokens; the real ids are checked in test-e2e
// (test_gemma4v_prompt_tokens.cpp).

#include "gemma4v_prompt_fixture.h"

#include <gtest/gtest.h>

#include <cstdio>
#include <string>
#include <vector>

namespace {

using imp::ChatTemplate;
using imp::Tokenizer;

// <0xNN> byte fallback plus every `<...>` literal of the template without whitespace or quote, the
// picture tokens, bos and eos: all init() and the render read from a vocabulary.
Tokenizer toy_tokenizer(const std::string& tpl, const nlohmann::json& sp) {
    std::vector<std::string> tokens = {"<unk>"};
    for (int b = 0; b < 256; ++b) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        tokens.emplace_back(buf);
    }
    for (size_t i = tpl.find('<'); i != std::string::npos; i = tpl.find('<', i + 1)) {
        const size_t end = tpl.find('>', i + 1);
        if (end != std::string::npos && end - i <= 64) {
            const std::string cand = tpl.substr(i, end - i + 1);
            if (cand.find_first_of(" \t\n\r\"\'<", 1) == std::string::npos)
                tokens.push_back(cand);
        }
    }
    for (const char* k : {"boi", "image", "eoi"})
        tokens.push_back(sp[k].get<std::string>());
    const int bos = static_cast<int>(tokens.size());
    tokens.push_back(sp["bos"].get<std::string>());
    tokens.push_back(sp["eos"].get<std::string>());
    Tokenizer tok;
    EXPECT_TRUE(tok.load_vocab(tokens, std::vector<float>(tokens.size(), 0.0f), bos, bos + 1));
    return tok;
}

}  // namespace

TEST(Gemma4vTemplatePrompt, MatchesHfProcessorText) {
    const nlohmann::json fx = gemma4v_fx::load();
    ASSERT_TRUE(fx.is_object()) << "tests/fixtures/gemma4v_prompt.json missing";
    const std::string tpl_src = fx["template"].get<std::string>();
    const nlohmann::json& sp = fx["special"];
    Tokenizer tok = toy_tokenizer(tpl_src, sp);
    ChatTemplate tpl;
    ASSERT_EQ(ChatTemplate::detect_family(tpl_src), imp::ChatTemplateFamily::GEMMA);
    ASSERT_TRUE(tpl.init(imp::ChatTemplateFamily::GEMMA, tok, tpl_src));
    ASSERT_TRUE(tpl.has_jinja());
    ASSERT_EQ(fx["cases"].size(), 4u);
    for (const auto& c : fx["cases"]) {
        std::vector<imp::ChatMessage> msgs = gemma4v_fx::to_msgs(c["messages"]);
        ASSERT_TRUE(
            gemma4v_fx::place_images(sp["boi"], sp["image"], sp["eoi"], c["per_image"].get<int>(), msgs));
        const auto tools = gemma4v_fx::to_tools(c["tools"]);
        // The server's Gemma-4 values for an explicit enable_thinking (B-178): no <think> token, the
        // template reads the switch.
        const auto [off, on] = gemma4v_fx::explicit_switch(c["enable_thinking"].get<bool>());
        const std::string got = tools.empty() ? tpl.render_jinja(tok, msgs, true, off, on, "")
                                              : tpl.render_jinja_with_tools(tok, msgs, tools, "auto", true,
                                                                            off, on, "");
        EXPECT_EQ(got, c["text"].get<std::string>()) << c["name"];
    }
}

// B-178: the switch reaches the template both ways. Before, both tools cases rendered thinking on.
TEST(Gemma4vTemplatePrompt, ThinkingSwitchChangesThePrompt) {
    const nlohmann::json fx = gemma4v_fx::load();
    ASSERT_TRUE(fx.is_object());
    const auto& cs = fx["cases"];
    ASSERT_EQ(cs[2]["messages"], cs[0]["messages"]);
    EXPECT_NE(cs[2]["text"], cs[0]["text"]);
    EXPECT_EQ(cs[2]["text"].get<std::string>().find("/no_think"), std::string::npos);
    EXPECT_NE(cs[3]["text"].get<std::string>().find("<|think|>"), std::string::npos);
}

// B-176: audio clips render at their part, as HF Gemma4Processor puts <|audio|> there (the fixture text
// holds one <|audio|> per clip, the server's form before expand_media_parts). Fixture
// tests/fixtures/gemma4_mixed_prompt.json: [text, image, audio, text], [audio, image], audio between text
// in the 2nd user turn, [audio, text].
TEST(Gemma4MixedTemplatePrompt, MatchesHfProcessorText) {
    const nlohmann::json fx = gemma4v_fx::load("gemma4_mixed_prompt.json");
    ASSERT_TRUE(fx.is_object()) << "tests/fixtures/gemma4_mixed_prompt.json missing";
    const std::string tpl_src = fx["template"].get<std::string>();
    const nlohmann::json& sp = fx["special"];
    Tokenizer tok = toy_tokenizer(tpl_src, sp);
    ChatTemplate tpl;
    ASSERT_TRUE(tpl.init(imp::ChatTemplateFamily::GEMMA, tok, tpl_src));
    ASSERT_EQ(fx["cases"].size(), 4u);
    const std::string pad = sp["audio"].get<std::string>();
    for (const auto& c : fx["cases"]) {
        std::vector<imp::ChatMessage> msgs = gemma4v_fx::to_msgs(c["messages"]);
        ASSERT_TRUE(gemma4v_fx::place_media(sp, pad, c["per_image"].get<int>(), msgs)) << c["name"];
        EXPECT_EQ(tpl.render_jinja(tok, msgs, true, false, false, ""), c["text"].get<std::string>())
            << c["name"];
        if (c["name"] == "audio_second_turn") {
            // The layout before: the clip ahead of the first user turn. The fixture must tell them apart.
            std::vector<imp::ChatMessage> ahead = gemma4v_fx::to_msgs(c["messages"]);
            ASSERT_EQ(imp::server::place_audio_pads(ahead, pad, 1, false), "");
            EXPECT_NE(tpl.render_jinja(tok, ahead, true, false, false, ""), c["text"].get<std::string>());
        }
    }
}
