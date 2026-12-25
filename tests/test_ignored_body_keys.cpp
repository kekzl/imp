// ignored_body_keys.h: which top-level request fields a route never reads (logged once per route
// and field). Drift guard: a single-key case of tests/fixtures/sampling_golden.json that changed the
// parse or was refused as unserved on a dialect proves the key is read there.
#include <gtest/gtest.h>

#include "ignored_body_keys.h"

#include <fstream>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

namespace {

std::vector<std::string> ignored(const json& body, BodyDialect d) { return ignored_body_keys(body, d); }

TEST(IgnoredBodyKeys, UnknownKeyIsReportedOnEveryRoute) {
    const json body = {{"model", "m"}, {"zz_unknown_top", 7}};
    for (BodyDialect d : {BodyDialect::Chat, BodyDialect::Completions, BodyDialect::Infill,
                          BodyDialect::Messages, BodyDialect::Responses})
        EXPECT_EQ(ignored(body, d), std::vector<std::string>{"zz_unknown_top"});
}

TEST(IgnoredBodyKeys, EverySamplingRowIsReadOnChat) {
    json body = json::object();
    for (const auto& s : kSamplingKeys)
        body[s.key] = 1;
    EXPECT_TRUE(ignored(body, BodyDialect::Chat).empty());
}

TEST(IgnoredBodyKeys, CompletionsDropsTheChatOnlyPassThroughRows) {
    const json body = {{"temperature", 0.5}, {"speculative", true}, {"logit_bias", json::object()},
                       {"lora", "a"},        {"banned_strings", 1}, {"cfg_scale", 2}};
    EXPECT_EQ(ignored(body, BodyDialect::Completions),
              (std::vector<std::string>{"lora", "banned_strings", "cfg_scale"}));
}

TEST(IgnoredBodyKeys, InfillFieldsOnlyOnInfill) {
    const json body = {{"input_prefix", "a"}, {"n_predict", 4}};
    EXPECT_TRUE(ignored(body, BodyDialect::Infill).empty());
    EXPECT_EQ(ignored(body, BodyDialect::Completions),
              (std::vector<std::string>{"input_prefix", "n_predict"}));
}

TEST(IgnoredBodyKeys, ChatOnlyKeysAreRefusedNotIgnoredOnShims) {
    const json body = {{"logprobs", true}, {"n", 2}, {"prediction", json::object()}};
    EXPECT_TRUE(ignored(body, BodyDialect::Messages).empty());
    EXPECT_TRUE(ignored(body, BodyDialect::Responses).empty());
}

TEST(IgnoredBodyKeys, DialectSpecificFields) {
    // Anthropic top-level cache_control and OpenAI user / store have no reader on these routes.
    EXPECT_EQ(ignored({{"system", "s"}, {"cache_control", json::object()}}, BodyDialect::Messages),
              std::vector<std::string>{"cache_control"});
    EXPECT_EQ(ignored({{"user", "u"}, {"stop_sequences", json::array()}}, BodyDialect::Chat),
              (std::vector<std::string>{"user", "stop_sequences"}));
    EXPECT_TRUE(ignored({{"store", false}, {"instructions", "i"}}, BodyDialect::Responses).empty());
    EXPECT_EQ(ignored({{"instructions", "i"}}, BodyDialect::Chat), std::vector<std::string>{"instructions"});
}

TEST(IgnoredBodyKeys, NonObjectBodyReportsNothing) {
    EXPECT_TRUE(ignored(json::array({1}), BodyDialect::Chat).empty());
}

TEST(IgnoredBodyKeys, NoKeyTheGoldenParseReadsIsReportedIgnored) {
    std::ifstream f(IMP_TEST_FIXTURES_DIR "/sampling_golden.json");
    ASSERT_TRUE(f.good());
    const json golden = json::parse(f);
    const std::pair<const char*, BodyDialect> sections[] = {{"chat", BodyDialect::Chat},
                                                            {"completions", BodyDialect::Completions},
                                                            {"messages", BodyDialect::Messages},
                                                            {"responses", BodyDialect::Responses}};
    size_t checked = 0;
    for (const auto& [name, dialect] : sections) {
        ASSERT_TRUE(golden.contains(name)) << name;
        for (const auto& [case_name, result] : golden[name].items()) {
            std::string key;
            if (case_name.front() == '{') {
                const json delta = json::parse(case_name);
                if (delta.size() != 1)
                    continue;
                key = delta.begin().key();
            } else if (const size_t eq = case_name.find('='); eq != std::string::npos) {
                key = case_name.substr(0, eq);
            } else {
                continue;
            }
            // A range/type 400 alone proves nothing: /v1/completions validates max_completion_tokens,
            // then drops a valid value (params {}).
            const bool effect = (result.contains("params") && result["params"].is_object() &&
                                 !result["params"].empty()) ||
                                result.value("error", std::string()).find("is not served on") !=
                                    std::string::npos;
            if (!effect)
                continue;
            ++checked;
            EXPECT_TRUE(ignored(json{{key, 0}}, dialect).empty()) << name << ": " << case_name;
        }
    }
    EXPECT_GT(checked, 100u) << checked;
}

TEST(IgnoredBodyKeys, ARouteWithoutSamplingFieldsNamesItsKeys) {
    const json body = {{"input", "a"}, {"model", "m"}, {"input_type", "query"}, {"temperature", 0}};
    EXPECT_EQ(ignored_body_keys(body, {"input", "model"}),
              (std::vector<std::string>{"input_type", "temperature"}));
    EXPECT_TRUE(ignored_body_keys(json::array({1}), {"input"}).empty());
}

}  // namespace
