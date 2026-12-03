// B-177 / B-176: the server's Gemma-4 picture and audio prompts tokenize to HF Gemma4Processor's ids on the
// real gemma-4-E4B-it tokenizer and template (tests/fixtures/gemma4v_prompt.json,
// tests/fixtures/gemma4_mixed_prompt.json). No weights, no GPU.
// IMP_TEST_GEMMA4_E4B_TOKENIZER = the gemma-4-E4B-it dir (tokenizer.json, tokenizer_config.json,
// chat_template.jinja); unset = skip.

#include "gemma4v_prompt_fixture.h"
#include "model/hf_config_loader.h"
#include "model/image_placeholders.h"
#include "vision/mmproj_prompt.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

// The real tokenizer + template, set up as safetensors_post_load.cpp does. "" or what failed.
std::string load_e4b(imp::Tokenizer& tok, imp::ChatTemplate& tpl, std::string& src) {
    const std::filesystem::path d(std::getenv("IMP_TEST_GEMMA4_E4B_TOKENIZER"));
    if (!tok.load((d / "tokenizer.json").string()))
        return "tokenizer.json in " + d.string();
    // apply_tokenizer_flags: add_bos_token and the bos string.
    imp::HFConfigLoader::TokenizerFlags flags;
    if (imp::HFConfigLoader::load_tokenizer_flags(d.string(), flags)) {
        if (flags.add_bos_token >= 0)
            tok.set_add_bos(flags.add_bos_token != 0);
        if (const int32_t bos = flags.bos_token.empty() ? -1 : tok.find_token(flags.bos_token); bos >= 0)
            tok.set_bos_id(bos);
    }
    std::ifstream f(d / "chat_template.jinja");
    if (!f.good())
        return "chat_template.jinja in " + d.string();
    std::stringstream s;
    s << f.rdbuf();
    src = s.str();
    return tpl.init(imp::ChatTemplate::detect_family(src), tok, src) ? "" : "template init";
}

}  // namespace

TEST(Gemma4vPromptTokens, MatchHfProcessorIds) {
    if (!std::getenv("IMP_TEST_GEMMA4_E4B_TOKENIZER"))
        GTEST_SKIP() << "Set IMP_TEST_GEMMA4_E4B_TOKENIZER to the gemma-4-E4B-it dir";
    imp::Tokenizer tok;
    imp::ChatTemplate tpl;
    std::string src;
    ASSERT_EQ(load_e4b(tok, tpl, src), "");

    const nlohmann::json fx = gemma4v_fx::load();
    ASSERT_TRUE(fx.is_object());
    ASSERT_EQ(fx["template"].get<std::string>(), src) << "the fixture was made from another template";
    const nlohmann::json& sp = fx["special"];
    const int32_t boi = sp["boi_id"], soft = sp["image_id"], eoi = sp["eoi_id"];
    // place_gemma4v_images reads the texts off the tokenizer and refuses ids that do not round-trip.
    EXPECT_EQ(tok.token_text(boi), sp["boi"].get<std::string>());
    EXPECT_EQ(tok.token_text(soft), sp["image"].get<std::string>());
    EXPECT_EQ(tok.token_text(eoi), sp["eoi"].get<std::string>());
    EXPECT_EQ(tok.find_token(tok.token_text(soft)), soft);
    for (const auto& c : fx["cases"]) {
        std::vector<imp::ChatMessage> msgs = gemma4v_fx::to_msgs(c["messages"]);
        const int per_image = c["per_image"];
        ASSERT_TRUE(gemma4v_fx::place_images(tok.token_text(boi), tok.token_text(soft), tok.token_text(eoi),
                                             per_image, msgs));
        const auto tools = gemma4v_fx::to_tools(c["tools"]);
        // handlers_chat_core.cpp: apply_with_tools with tools, else apply; the request's explicit switch.
        const auto [off, on] = gemma4v_fx::explicit_switch(c["enable_thinking"].get<bool>());
        const std::vector<int32_t> ids = tools.empty()
                                             ? tpl.apply(tok, msgs, off, on, "")
                                             : tpl.apply_with_tools(tok, msgs, tools, "auto", off, on, "");
        EXPECT_EQ(ids, c["ids"].get<std::vector<int32_t>>()) << c["name"];
        // expand_media_parts: what the server checks after tokenizing.
        const int64_t n_images = static_cast<int64_t>(
            imp::server::count_vision_marks(gemma4v_fx::to_msgs(c["messages"])));
        EXPECT_EQ(imp::mmproj_placeholder_error(ids, soft, n_images * per_image), "") << c["name"];
    }
}

// B-176: clips at their part (prepare_audio_parts), pictures at theirs (route_vision_prompt), the template
// render, then expand_media_parts' <boa> + n x <|audio|> + <eoa> with HF's per-clip counts.
TEST(Gemma4MixedPromptTokens, MatchHfProcessorIds) {
    if (!std::getenv("IMP_TEST_GEMMA4_E4B_TOKENIZER"))
        GTEST_SKIP() << "Set IMP_TEST_GEMMA4_E4B_TOKENIZER to the gemma-4-E4B-it dir";
    imp::Tokenizer tok;
    imp::ChatTemplate tpl;
    std::string src;
    ASSERT_EQ(load_e4b(tok, tpl, src), "");

    const nlohmann::json fx = gemma4v_fx::load("gemma4_mixed_prompt.json");
    ASSERT_TRUE(fx.is_object());
    ASSERT_EQ(fx["template"].get<std::string>(), src) << "the fixture was made from another template";
    const nlohmann::json& sp = fx["special"];
    const int32_t soft = sp["image_id"], boa = sp["boa_id"], audio = sp["audio_id"], eoa = sp["eoa_id"];
    // add_audio_placeholders reads the pad text off the tokenizer and refuses one that does not round-trip.
    const std::string pad = tok.token_text(audio);
    ASSERT_EQ(pad, sp["audio"].get<std::string>());
    EXPECT_EQ(tok.find_token(pad), audio);
    EXPECT_EQ(tok.token_text(boa), sp["boa"].get<std::string>());
    EXPECT_EQ(tok.token_text(eoa), sp["eoa"].get<std::string>());
    ASSERT_EQ(fx["cases"].size(), 4u);
    for (const auto& c : fx["cases"]) {
        std::vector<imp::ChatMessage> msgs = gemma4v_fx::to_msgs(c["messages"]);
        const int per_image = c["per_image"];
        ASSERT_TRUE(gemma4v_fx::place_media(sp, pad, per_image, msgs)) << c["name"];
        std::vector<int32_t> ids = tpl.apply(tok, msgs, false, false, "");
        const auto counts = c["audio_tokens"].get<std::vector<int>>();
        ASSERT_TRUE(imp::expand_audio_placeholders(ids, audio, boa, eoa, counts).has_value()) << c["name"];
        EXPECT_EQ(ids, c["ids"].get<std::vector<int32_t>>()) << c["name"];
        const int64_t n_images = static_cast<int64_t>(
            imp::server::count_vision_marks(gemma4v_fx::to_msgs(c["messages"])));
        EXPECT_EQ(imp::mmproj_placeholder_error(ids, soft, n_images * per_image), "") << c["name"];
    }
}
