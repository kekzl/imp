// B-177: the server's Gemma-4 picture prompt tokenizes to HF Gemma4Processor's ids on the real
// gemma-4-E4B-it tokenizer and template (tests/fixtures/gemma4v_prompt.json). No weights, no GPU.
// IMP_TEST_GEMMA4_E4B_TOKENIZER = the gemma-4-E4B-it dir (tokenizer.json, tokenizer_config.json,
// chat_template.jinja); unset = skip.

#include "gemma4v_prompt_fixture.h"
#include "model/hf_config_loader.h"
#include "vision/mmproj_prompt.h"

#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

TEST(Gemma4vPromptTokens, MatchHfProcessorIds) {
    const char* dir = std::getenv("IMP_TEST_GEMMA4_E4B_TOKENIZER");
    if (!dir)
        GTEST_SKIP() << "Set IMP_TEST_GEMMA4_E4B_TOKENIZER to the gemma-4-E4B-it dir";
    const std::filesystem::path d(dir);
    imp::Tokenizer tok;
    ASSERT_TRUE(tok.load((d / "tokenizer.json").string())) << d;
    // safetensors_post_load.cpp apply_tokenizer_flags: add_bos_token and the bos string.
    imp::HFConfigLoader::TokenizerFlags flags;
    if (imp::HFConfigLoader::load_tokenizer_flags(d.string(), flags)) {
        if (flags.add_bos_token >= 0)
            tok.set_add_bos(flags.add_bos_token != 0);
        if (const int32_t bos = flags.bos_token.empty() ? -1 : tok.find_token(flags.bos_token); bos >= 0)
            tok.set_bos_id(bos);
    }
    std::ifstream f(d / "chat_template.jinja");
    ASSERT_TRUE(f.good());
    std::stringstream src;
    src << f.rdbuf();
    imp::ChatTemplate tpl;
    ASSERT_TRUE(tpl.init(imp::ChatTemplate::detect_family(src.str()), tok, src.str()));

    const nlohmann::json fx = gemma4v_fx::load();
    ASSERT_TRUE(fx.is_object());
    ASSERT_EQ(fx["template"].get<std::string>(), src.str()) << "the fixture was made from another template";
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
        // handlers_chat_core.cpp: apply_with_tools with tools, else apply; Gemma-4 sets neither flag.
        const std::vector<int32_t> ids = tools.empty() ? tpl.apply(tok, msgs, false, false, "")
                                                       : tpl.apply_with_tools(tok, msgs, tools, "auto", false,
                                                                              false, "");
        EXPECT_EQ(ids, c["ids"].get<std::vector<int32_t>>()) << c["name"];
        // expand_media_parts: what the server checks after tokenizing.
        const int64_t n_images = static_cast<int64_t>(
            imp::server::count_vision_marks(gemma4v_fx::to_msgs(c["messages"])));
        EXPECT_EQ(imp::mmproj_placeholder_error(ids, soft, n_images * per_image), "") << c["name"];
    }
}
