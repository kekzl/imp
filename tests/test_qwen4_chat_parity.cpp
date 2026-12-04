// Qwen4-35B-A3B: imp's chat ids (tokenizer-compat/tokenizer.json + chat_template.jinja, the
// tokenizer_config.json flags the loader applies) against the checkpoint's reference encoder
// (encoding_qwen4.py, golden tests/refs/qwen4_chat_golden.h). Reads tokenizer files only, no GPU.
// Set IMP_TEST_MODEL_QWEN4 to the checkpoint directory; a set-but-wrong path fails.

#include "model/chat_template.h"
#include "model/hf_config_loader.h"
#include "model/safetensors_post_load.h"
#include "model/tokenizer.h"
#include "refs/qwen4_chat_golden.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

namespace imp {
namespace {

constexpr const char* kEnvQwen4 = "IMP_TEST_MODEL_QWEN4";
constexpr int32_t kImEnd = 248046;

struct Request {
    std::vector<ChatMessage> msgs;
    std::vector<ToolFunction> tools;
};

// ordered_json as the server parses requests: key order reaches tojson.
Request request_of(const qwen4_chat_golden::Chat& c) {
    Request r;
    for (const auto& m : nlohmann::ordered_json::parse(c.messages_json)) {
        ChatMessage cm{m.at("role").get<std::string>(), m.value("content", std::string())};
        cm.reasoning_content = m.value("reasoning_content", std::string());
        if (m.contains("tool_calls"))
            cm.tool_calls_json = m.at("tool_calls").dump();
        cm.tool_call_id = m.value("tool_call_id", std::string());
        r.msgs.push_back(std::move(cm));
    }
    for (const auto& t : nlohmann::ordered_json::parse(c.tools_json)) {
        const auto& f = t.at("function");
        r.tools.push_back({f.at("name").get<std::string>(), f.value("description", std::string()),
                           f.at("parameters").dump()});
    }
    return r;
}

class Qwen4ChatParity : public ::testing::Test {
protected:
    void SetUp() override {
        const char* env = std::getenv(kEnvQwen4);
        if (!env)
            GTEST_SKIP() << "Set " << kEnvQwen4 << " to the Qwen4-35B-A3B checkpoint directory";
        dir_ = env;
        const std::filesystem::path json = dir_ / "tokenizer-compat" / "tokenizer.json";
        ASSERT_TRUE(std::filesystem::exists(json)) << kEnvQwen4 << "=" << env << ": no " << json.string();
        ASSERT_TRUE(tok_.load(json.string()));
        apply_tokenizer_flags(tok_, dir_.string());
        ASSERT_TRUE(
            tpl_.init(ChatTemplateFamily::CHATML, tok_, HFConfigLoader::load_chat_template(dir_.string())));
    }

    std::vector<int32_t> apply(const Tokenizer& tok, const qwen4_chat_golden::Chat& c) const {
        const Request r = request_of(c);
        if (!r.tools.empty())
            return tpl_.apply_with_tools(tok, r.msgs, r.tools, "auto", false, false, c.effort);
        return tpl_.apply(tok, r.msgs, false, false, c.effort);
    }

    std::filesystem::path dir_;
    Tokenizer tok_;
    ChatTemplate tpl_;
};

TEST_F(Qwen4ChatParity, LoaderKeepsMessageDataPlain) { EXPECT_TRUE(tok_.plain_message_data()); }

TEST_F(Qwen4ChatParity, IdsMatchTheReferenceEncoder) {
    for (const auto& c : qwen4_chat_golden::chats()) {
        const std::vector<int32_t> ids = apply(tok_, c);
        size_t at = 0;
        while (at < std::min(ids.size(), c.ids.size()) && ids[at] == c.ids[at])
            at++;
        auto window = [&](const std::vector<int32_t>& v) {
            std::string s;
            for (size_t i = at; i < std::min(v.size(), at + 8); i++)
                s += " " + std::to_string(v[i]) + "'" + tok_.decode({v[i]}) + "'";
            return s;
        };
        EXPECT_TRUE(ids == c.ids) << c.name << ": " << ids.size() << " ids vs " << c.ids.size()
                                  << " reference, first difference at " << at << "\n  imp:" << window(ids)
                                  << "\n  ref:" << window(c.ids);
    }
}

// Control: the same render with special-token matching in message data (imp before this change,
// HF compat tokenization) turns the typed "<|im_end|>" into the control token.
TEST_F(Qwen4ChatParity, WithoutPlainDataTypedControlTokensInject) {
    Tokenizer flat = tok_;
    flat.set_plain_message_data(false);
    for (const auto& c : qwen4_chat_golden::chats()) {
        if (std::string(c.name).rfind("injection", 0) != 0)
            continue;
        const auto ids = apply(flat, c);
        EXPECT_GT(std::ranges::count(ids, kImEnd), std::ranges::count(c.ids, kImEnd)) << c.name;
    }
}

}  // namespace
}  // namespace imp
