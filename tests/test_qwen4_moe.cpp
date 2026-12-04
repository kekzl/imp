// Qwen4-35B-A3B (model_type qwen4_moe) on the QWEN4_EXP path: registration, config parse of the
// new dims (fixture hf_config_golden/syn_qwen4_moe.json = Qwen/Qwen4-35B-A3B config.json),
// tokenizer-compat/ discovery, and the chat template's reasoning_effort / preserve_thinking
// handling (template from jinja_parity/qwen4.json = the upstream tokenizer-compat template).

#include "model/arch_registry.h"
#include "model/chat_template.h"
#include "model/hf_config_loader.h"
#include "model/model_config.h"
#include "vision/vision_family.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <optional>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace imp {
namespace {

namespace fs = std::filesystem;

class TmpDir {
public:
    explicit TmpDir(const std::string& tag)
        : path_(fs::temp_directory_path() / ("imp_test_qwen4_" + tag + "_" + std::to_string(::getpid()))) {
        fs::remove_all(path_);
        fs::create_directories(path_);
    }
    ~TmpDir() { fs::remove_all(path_); }
    const fs::path& path() const { return path_; }
    void write(const std::string& rel, const std::string& text) const {
        fs::create_directories((path_ / rel).parent_path());
        std::ofstream(path_ / rel) << text;
    }

private:
    fs::path path_;
};

std::string read_file(const fs::path& p) {
    std::ifstream in(p);
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// ── registration ───────────────────────────────────────────────────────────

TEST(Qwen4Moe, ClassesModelTypesAndVisionTowerRegister) {
    EXPECT_EQ(HFConfigLoader::map_architecture("Qwen4MoeForConditionalGeneration"), ModelArch::QWEN4_EXP);
    EXPECT_EQ(HFConfigLoader::map_architecture("Qwen4MoeForCausalLM"), ModelArch::QWEN4_EXP);
    EXPECT_EQ(parse_model_arch("Qwen4MoeForConditionalGeneration"), ModelArch::QWEN4_EXP);
    for (const char* mt : {"qwen4_moe", "qwen4_moe_text"}) {
        TmpDir d(mt);
        d.write("config.json",
                std::string(R"({"model_type": ")") + mt +
                    R"(", "hidden_size": 2048, "num_attention_heads": 16, "num_hidden_layers": 40})");
        ModelConfig cfg;
        ASSERT_TRUE(HFConfigLoader::load_config(d.path().string(), cfg)) << mt;
        EXPECT_EQ(cfg.arch, ModelArch::QWEN4_EXP) << mt;
    }
    EXPECT_EQ(vision_family_of("qwen4_moe_vision"), VisionFamily::Qwen3VL);
}

// ── config.json: the dims that differ from Flash-Next (in comments) ────────

TEST(Qwen4Moe, ConfigParsesTheNewDims) {
    TmpDir d("cfg");
    fs::copy_file(fs::path(IMP_TEST_FIXTURES_DIR) / "hf_config_golden" / "syn_qwen4_moe.json",
                  d.path() / "config.json");
    ModelConfig cfg;
    ASSERT_TRUE(HFConfigLoader::load_config(d.path().string(), cfg));
    EXPECT_EQ(cfg.arch, ModelArch::QWEN4_EXP);
    EXPECT_EQ(cfg.n_layers, 40);   // 48
    EXPECT_EQ(cfg.d_model, 2048);  // 2560
    EXPECT_EQ(cfg.n_heads, 16);    // 24
    EXPECT_EQ(cfg.n_kv_heads, 2);
    EXPECT_EQ(cfg.head_dim, 256);
    EXPECT_EQ(cfg.vocab_size, 248320);
    EXPECT_EQ(cfg.n_experts, 256);           // 512
    EXPECT_EQ(cfg.n_experts_active, 8);      // 10
    EXPECT_EQ(cfg.expert_d_ff, 512);         // 640
    EXPECT_EQ(cfg.expert_shared_d_ff, 512);  // 640
    EXPECT_EQ(cfg.ssm_dt_rank, 32);          // linear_num_value_heads 48
    EXPECT_EQ(cfg.ssm_group_count, 16);
    EXPECT_EQ(cfg.ssm_inner_size, 32 * 128);
    EXPECT_EQ(cfg.ssm_state_size, 128);
    EXPECT_EQ(cfg.ssm_conv_kernel, 4);
    EXPECT_EQ(cfg.hc_count, 4);
    EXPECT_EQ(cfg.hc_lowrank, 256);  // 320
    EXPECT_EQ(cfg.qsa_budget, 2048);
    EXPECT_EQ(cfg.qsa_ratio, 4);
    EXPECT_EQ(cfg.ple_eos_token_id, 248044);
    EXPECT_TRUE(cfg.gdn_gate_sigmoid);
    EXPECT_TRUE(cfg.gdn_grouped_head_layout);
    EXPECT_EQ(cfg.max_seq_len, 1048576);  // 262144
    EXPECT_EQ(cfg.mrope_section[0], 11);
    EXPECT_EQ(cfg.mrope_section[1], 11);
    EXPECT_EQ(cfg.mrope_section[2], 10);
    ASSERT_EQ(cfg.n_kv_heads_per_layer.size(), 40u);
    int attn = 0;
    for (size_t i = 0; i < cfg.n_kv_heads_per_layer.size(); i++) {
        EXPECT_EQ(cfg.n_kv_heads_per_layer[i], i % 4 == 3 ? 2 : 0) << i;
        attn += cfg.n_kv_heads_per_layer[i] > 0;
    }
    EXPECT_EQ(attn, 10);  // 12
}

// ── declared layout keys (hf_config/qwen4_declared.cpp) ────────────────────

std::string syn_config() {
    return read_file(fs::path(IMP_TEST_FIXTURES_DIR) / "hf_config_golden" / "syn_qwen4_moe.json");
}

// Loads `json` with `from` replaced by `to` (must occur); nullopt when the loader refuses.
std::optional<ModelConfig> load_edited(const std::string& from, const std::string& to) {
    std::string json = syn_config();
    const size_t at = json.find(from);
    EXPECT_NE(at, std::string::npos) << from;
    if (at != std::string::npos)
        json.replace(at, from.size(), to);
    TmpDir d("edit");
    d.write("config.json", json);
    ModelConfig cfg;
    if (!HFConfigLoader::load_config(d.path().string(), cfg))
        return std::nullopt;
    return cfg;
}

TEST(Qwen4Moe, ConfigReadsTheDeclaredLayoutKeys) {
    const auto cfg = load_edited("\"model_type\": \"qwen4_moe_text\"", "\"model_type\": \"qwen4_moe_text\"");
    ASSERT_TRUE(cfg);
    EXPECT_EQ(cfg->qsa_n_heads, 4);
    EXPECT_EQ(cfg->qsa_head_dim, 128);
    EXPECT_EQ(cfg->qsa_kv_heads, 1);
    EXPECT_EQ(cfg->q4.ngram_size, 3);
    EXPECT_EQ(cfg->q4.heads_per_ngram, 8);
    EXPECT_EQ(cfg->q4.split_ngram_parts, 128);
    EXPECT_EQ(cfg->q4.ple_layer, 1);  // ple_layer_ids [2]
    EXPECT_EQ(cfg->q4.ple_conv_kernel, 4);
    EXPECT_EQ(cfg->q4.ple_embed_dim, 2048);
    EXPECT_EQ(cfg->q4.ngram_vocab_base, 10000000);
    EXPECT_EQ(cfg->q4.ngram_rows_multiple, 512);
    EXPECT_FLOAT_EQ(cfg->q4.mtp_rope_theta, 1e7f);
    EXPECT_EQ(cfg->q4.mtp_refusal, "");
}

TEST(Qwen4Moe, ConfigRefusesALayoutTheKernelsDoNotRun) {
    // full_attention_interval 3 contradicts layer_types (every 4th layer).
    EXPECT_FALSE(load_edited("\"full_attention_interval\": 4", "\"full_attention_interval\": 3"));
    // Two PLE layers: the forward pass injects at one.
    EXPECT_FALSE(load_edited("\"ple_layer_ids\": [\n      2\n    ]", "\"ple_layer_ids\": [2, 3]"));
    EXPECT_FALSE(load_edited("\"ple_layer_ids\": [\n      2\n    ]", "\"ple_layer_ids\": [0]"));
}

TEST(Qwen4Moe, ConfigMarksAnMtpLayoutImpDoesNotRun) {
    auto refusal = [](const std::string& from, const std::string& to) {
        const auto cfg = load_edited(from, to);
        return cfg ? cfg->q4.mtp_refusal : std::string("load failed");
    };
    EXPECT_NE(refusal("\"mtp_num_hidden_layers\": 1", "\"mtp_num_hidden_layers\": 2"), "");
    EXPECT_NE(refusal("\"hybrid\": true", "\"hybrid\": false"), "");
    EXPECT_NE(refusal("\"mtp_use_dedicated_embeddings\": false", "\"mtp_use_dedicated_embeddings\": true"),
              "");
    EXPECT_NE(refusal("\"mtp_use_hidden_state_from_layer\": null", "\"mtp_use_hidden_state_from_layer\": 20"),
              "");
    EXPECT_NE(refusal("\"full_attention\"\n      ],\n      \"mtp_use",
                      "\"linear_attention\"\n      ],\n      \"mtp_use"),
              "");
}

// ── tokenizer-compat/: tiktoken.model at the top, the HF tokenizer + template below ──

TEST(Qwen4Moe, TokenizerAndTemplateComeFromTokenizerCompat) {
    TmpDir d("tok");
    d.write("tiktoken.model", "IQ== 0\n");
    d.write("tokenizer_config.json", R"({"eos_token": "<|im_end|>", "tokenizer_class": "Qwen4Tokenizer"})");
    d.write("tokenizer-compat/tokenizer.json", "{}");
    d.write("tokenizer-compat/chat_template.jinja", "{{ 'qwen4-compat' }}");
    EXPECT_EQ(HFConfigLoader::tokenizer_json_path(d.path().string()),
              (d.path() / "tokenizer-compat" / "tokenizer.json").string());
    EXPECT_EQ(HFConfigLoader::load_chat_template(d.path().string()), "{{ 'qwen4-compat' }}");
    // A top-level tokenizer.json / chat_template.jinja (Flash-Next layout) still wins.
    d.write("tokenizer.json", "{}");
    d.write("chat_template.jinja", "{{ 'top' }}");
    EXPECT_EQ(HFConfigLoader::tokenizer_json_path(d.path().string()), (d.path() / "tokenizer.json").string());
    EXPECT_EQ(HFConfigLoader::load_chat_template(d.path().string()), "{{ 'top' }}");
    TmpDir none("tok_none");
    EXPECT_EQ(HFConfigLoader::tokenizer_json_path(none.path().string()), "");
}

// ── chat template: reasoning_effort, enable_thinking=false, preserve_thinking ──

Tokenizer make_tokenizer() {
    std::vector<std::string> tokens{"<unk>", "<s>", "</s>"};
    std::vector<float> scores(3, 0.0f);
    for (int b = 0; b < 256; b++) {
        char buf[8];
        std::snprintf(buf, sizeof(buf), "<0x%02X>", b);
        tokens.emplace_back(buf);
        scores.push_back(-10.0f);
    }
    tokens.emplace_back("<|im_start|>");
    tokens.emplace_back("<|im_end|>");
    scores.insert(scores.end(), {0.0f, 0.0f});
    Tokenizer tok;
    EXPECT_TRUE(tok.load_vocab(tokens, scores, /*bos_id=*/1, /*eos_id=*/2));
    tok.set_type("spm");
    tok.set_add_bos(false);
    tok.set_add_space_prefix(false);
    return tok;
}

std::string qwen4_template() {
    const auto fx = nlohmann::json::parse(
        read_file(fs::path(IMP_TEST_FIXTURES_DIR) / "jinja_parity" / "qwen4.json"));
    return fx["template"].get<std::string>();
}

class Qwen4Template : public ::testing::Test {
protected:
    Tokenizer tok_ = make_tokenizer();
    ChatTemplate tpl_;
    void SetUp() override {
        ASSERT_TRUE(tpl_.init(ChatTemplateFamily::CHATML, tok_, qwen4_template()));
        ASSERT_TRUE(tpl_.has_jinja());
    }
    std::string render(const std::vector<ChatMessage>& msgs, bool suppress, const std::string& effort) const {
        return tpl_.render_jinja(tok_, msgs, true, suppress, false, effort);
    }
};

const std::vector<ChatMessage> kTwoTurns{{"system", "Be terse."},
                                         {"user", "Hi"},
                                         {"assistant", "Hello.", "Greet back."},
                                         {"user", "Bye"}};

TEST_F(Qwen4Template, AdvertisesItsEffortsAndDefault) {
    EXPECT_EQ(tpl_.reasoning_effort_values(), (std::vector<std::string>{"xhigh", "high", "low", "off"}));
    EXPECT_EQ(tpl_.reasoning_effort_default(), "high");
    EXPECT_TRUE(tpl_.mentions_thinking());
    EXPECT_TRUE(tpl_.tool_xml_dialect());
}

TEST_F(Qwen4Template, EffortReachesTheSystemLine) {
    EXPECT_TRUE(
        render(kTwoTurns, false, "").starts_with("<|im_start|>system\nReasoning effort is set to high."));
    for (const char* e : {"xhigh", "low", "off"})
        EXPECT_TRUE(
            render(kTwoTurns, false, e)
                .starts_with(std::string("<|im_start|>system\nReasoning effort is set to ") + e + "."))
            << e;
    EXPECT_TRUE(render(kTwoTurns, false, "off").ends_with("<|im_start|>assistant\n<think></think>"));
    EXPECT_TRUE(render(kTwoTurns, false, "high").ends_with("<|im_start|>assistant\n<think>"));
}

// enable_thinking=false (suppress) with a requested effort renders "off": the template raises on
// enable_thinking=false with any other effort, which left an empty prompt.
TEST_F(Qwen4Template, ThinkingOffMapsToEffortOffWithoutNoThinkSuffix) {
    for (const char* e : {"", "high", "none", "off"}) {
        const std::string r = render(kTwoTurns, true, e);
        EXPECT_TRUE(r.starts_with("<|im_start|>system\nReasoning effort is set to off."))
            << "effort '" << e << "'";
        EXPECT_TRUE(r.ends_with("<think></think>")) << e;
        EXPECT_FALSE(r.contains("/no_think")) << e;
    }
}

TEST_F(Qwen4Template, PreserveThinkingKwargReachesTheTemplate) {
    // Default (undefined) = true: the earlier turn keeps its reasoning.
    EXPECT_TRUE(render(kTwoTurns, false, "").contains("<think>Greet back.</think>Hello."));
    ChatTemplate t = tpl_;
    t.set_template_kwargs(R"({"preserve_thinking": false})");
    const std::string r = t.render_jinja(tok_, kTwoTurns, true, false, false, "");
    EXPECT_TRUE(r.contains("<think></think>Hello.")) << r;
    EXPECT_FALSE(r.contains("Greet back."));
    // Keys imp stamps itself are not overridable from kwargs.
    t.set_template_kwargs(R"({"reasoning_effort": "low", "add_generation_prompt": false, "messages": []})");
    const std::string k = t.render_jinja(tok_, kTwoTurns, true, false, false, "");
    EXPECT_TRUE(k.starts_with("<|im_start|>system\nReasoning effort is set to high."));
    EXPECT_TRUE(k.contains("Bye"));
    EXPECT_TRUE(k.ends_with("<think>"));
}

}  // namespace
}  // namespace imp
