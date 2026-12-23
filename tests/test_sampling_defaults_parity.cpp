// #2462: imp-cli and imp-server resolve the same sampling defaults per arch.

#include <gtest/gtest.h>

#include "model/hf_config_loader.h"
#include "runtime/presets.h"
#include "sampling_fields.h"

#include <nlohmann/json.hpp>

namespace {

using imp::HFConfigLoader;
using imp::ModelArch;

// Server path: parse an empty body, then apply the loaded model's defaults (handlers_chat_core.cpp,
// handlers_completions.cpp).
SamplingFields server_defaults(ModelArch arch, const HFConfigLoader::GenerationConfig& gen,
                               const nlohmann::ordered_json& body = nlohmann::ordered_json::object()) {
    SamplingFields f;
    parse_sampling_fields(body, 0.5f, f);
    f.apply_model_defaults(imp::resolve_sampling_defaults(arch, gen));
    return f;
}

TEST(SamplingDefaultsParity, EveryArchCliEqualsServer) {
    HFConfigLoader::GenerationConfig none;
    HFConfigLoader::GenerationConfig shipped;
    shipped.temperature = 0.3f;
    shipped.top_p = 0.8f;
    shipped.top_k = 7;
    for (int a = 0; a <= static_cast<int>(ModelArch::GENERIC); ++a) {
        const auto arch = static_cast<ModelArch>(a);
        for (const auto* gen : {&none, &shipped}) {
            const imp::SamplingDefaults cli = imp::resolve_sampling_defaults(arch, *gen);
            const SamplingFields srv = server_defaults(arch, *gen);
            EXPECT_EQ(srv.temperature, cli.temperature) << imp::model_arch_name(arch);
            EXPECT_EQ(srv.top_p, cli.top_p) << imp::model_arch_name(arch);
            EXPECT_EQ(srv.top_k, cli.top_k) << imp::model_arch_name(arch);
            EXPECT_EQ(srv.repetition_penalty, cli.repetition_penalty) << imp::model_arch_name(arch);
        }
        const imp::SamplingDefaults preset = imp::get_sampling_defaults(arch);
        EXPECT_EQ(imp::resolve_sampling_defaults(arch, none).temperature, preset.temperature);
        EXPECT_EQ(imp::resolve_sampling_defaults(arch, shipped).top_k, 7);
    }
}

TEST(SamplingDefaultsParity, QwenPresetReplacesServerConstants) {
    const SamplingFields f = server_defaults(ModelArch::QWEN3, {});
    EXPECT_FLOAT_EQ(f.temperature, 0.6f);
    EXPECT_FLOAT_EQ(f.top_p, 0.95f);
    EXPECT_EQ(f.top_k, 20);
}

// Repetition penalty: the model's generation_config value, else 1.0 (HF, vLLM); 1.05 typo'd German.
TEST(SamplingDefaultsParity, RepetitionPenaltyFollowsGenerationConfig) {
    EXPECT_FLOAT_EQ(server_defaults(ModelArch::QWEN3, {}).repetition_penalty, 1.0f);
    HFConfigLoader::GenerationConfig gen;
    gen.repetition_penalty = 1.1f;
    EXPECT_FLOAT_EQ(server_defaults(ModelArch::QWEN3, gen).repetition_penalty, 1.1f);
    const nlohmann::ordered_json body = {{"repetition_penalty", 1.2}};
    EXPECT_FLOAT_EQ(server_defaults(ModelArch::QWEN3, gen, body).repetition_penalty, 1.2f);
}

TEST(SamplingDefaultsParity, MinPFollowsGenerationConfig) {
    EXPECT_FLOAT_EQ(server_defaults(ModelArch::QWEN3, {}).min_p, 0.0f);
    HFConfigLoader::GenerationConfig gen;
    gen.min_p = 0.15f;
    EXPECT_FLOAT_EQ(server_defaults(ModelArch::QWEN3, gen).min_p, 0.15f);
    const nlohmann::ordered_json off = {{"min_p", 0.0}};
    EXPECT_FLOAT_EQ(server_defaults(ModelArch::QWEN3, gen, off).min_p, 0.0f);
}

TEST(SamplingDefaultsParity, ExplicitRequestFieldsWin) {
    const nlohmann::ordered_json body = {{"temperature", 0.0}, {"top_p", 1.0}, {"top_k", 3}};
    const SamplingFields f = server_defaults(ModelArch::QWEN3, {}, body);
    EXPECT_FLOAT_EQ(f.temperature, 0.0f);
    EXPECT_FLOAT_EQ(f.top_p, 1.0f);
    EXPECT_EQ(f.top_k, 3);
}

}  // namespace

imp::Request request_of(const nlohmann::ordered_json& body) {
    SamplingFields f;
    parse_sampling_fields(body, 0.0f, f);
    imp::Request r;
    f.apply_to(r);
    r.seed = completion_seed(f.seed, 0);
    return r;
}

TEST(SamplingFields, EveryNonNegativeSeedIsASeed) {
    const auto seed = [](const char* text) { return request_of(nlohmann::ordered_json::parse(text)).seed; };
    EXPECT_EQ(seed(R"({"seed":0})"), 0);
    EXPECT_EQ(seed(R"({"seed":2147483647})"), 2147483647);
    EXPECT_EQ(seed(R"({"seed":-1})"), -1);
    EXPECT_EQ(seed(R"({"seed":-7})"), -1);
    EXPECT_EQ(seed(R"({})"), -1);
    for (const char* big : {R"({"seed":2147483648})", R"({"seed":3000000000})", R"({"seed":4294967297})",
                            R"({"seed":18446744073709551615})", R"({"seed":1e300})"}) {
        EXPECT_GE(seed(big), 0) << big;
        EXPECT_EQ(seed(big), seed(big));
    }
    EXPECT_NE(seed(R"({"seed":4294967297})"), 1);
    EXPECT_THROW(seed(R"({"seed":"x"})"), nlohmann::json::type_error);
    EXPECT_EQ(completion_seed(5, 2), 7);
    EXPECT_EQ(completion_seed(2147483647, 1), 0);
    EXPECT_EQ(completion_seed(-1, 3), -1);
}

TEST(SamplingFields, MirostatStartsAtTwiceTau) {
    EXPECT_EQ(request_of({{"mirostat", 2}, {"mirostat_tau", 4.0}}).mirostat_mu, 8.0f);
    EXPECT_EQ(request_of({{"mirostat", 0}}).mirostat_mu, 0.0f);
}

TEST(SamplingFields, AnEmptyNucleusIsTheTopToken) {
    EXPECT_EQ(request_of({{"top_p", 0}, {"top_k", 50}}).top_k, 1);
    EXPECT_EQ(request_of({{"top_p", 0.1}, {"top_k", 50}}).top_k, 50);
}
