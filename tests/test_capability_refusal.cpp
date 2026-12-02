// C-6: a request for a feature the loaded forward does not implement gets 400, not 200 without it.
// extension_error is the one check every chat dialect passes (snapshot_state_and_tokenize_);
// /v1/messages and /v1/responses carry the generation-changing extension fields to it.

#include <gtest/gtest.h>

#include "anthropic.h"
#include "handlers_internal.h"
#include "responses.h"
#include "utils.h"

#include "runtime/engine_capabilities.h"

#include <nlohmann/json.hpp>
#include <httplib.h>

#include <string>
#include <utility>

using json = nlohmann::ordered_json;

namespace {

const imp::EngineCapabilities kGeneric = imp::derive_capabilities({.model_loaded = true});
const imp::EngineCapabilities kInkling = imp::derive_capabilities({.model_loaded = true,
                                                                   .layer_loop_replaced = true,
                                                                   .own_forward_lora = true,
                                                                   .own_forward_rewind = true});
// An own forward that cannot step its state back: no ban.
const imp::EngineCapabilities kNoSeek = imp::derive_capabilities(
    {.model_loaded = true, .layer_loop_replaced = true});

ChatRequestContext ctx_for(const imp::EngineCapabilities& caps) {
    ChatRequestContext ctx;
    ctx.snap.caps = caps;
    ctx.snap.model_name = "Inkling-2-Mini";
    ctx.snap.sae_width = 16;  // an SAE is loaded: only the capability can refuse
    ctx.params.chat_msgs.push_back({"system", "be terse"});
    return ctx;
}

// One request per gated feature, as the chat parser leaves it.
struct Ask {
    const char* field;
    void (*set)(ChatRequestParams&);
};
const Ask kAsks[] = {
    {"logit_lens", [](ChatRequestParams& p) { p.logit_lens = 3; }},
    {"sae_features", [](ChatRequestParams& p) { p.sae_features = 4; }},
    {"sae_clamp", [](ChatRequestParams& p) { p.sae_clamp.emplace_back(1, 2.0f); }},
    {"lora", [](ChatRequestParams& p) { p.lora_name = "style"; }},
    {"control_vector", [](ChatRequestParams& p) { p.cvec_name = "happy"; }},
    {"banned_strings", [](ChatRequestParams& p) { p.banned_strings = {"delve"}; }},
    {"cfg_scale", [](ChatRequestParams& p) { p.cfg_scale = 2.0f; }},
};

}  // namespace

TEST(CapabilityRefusal, InklingRefusesEveryLoopFeatureButGuidanceLoraAndBans) {
    for (const Ask& a : kAsks) {
        ChatRequestContext ctx = ctx_for(kInkling);
        a.set(ctx.params);
        const ExtensionError e = extension_error(ctx);
        // Guidance pairs run on two slots; LoRA deltas run in its own forward (B-111 S5), a ban seeks it
        // (S6).
        if (std::string(a.field) == "cfg_scale" || std::string(a.field) == "lora" ||
            std::string(a.field) == "banned_strings") {
            EXPECT_TRUE(e.message.empty()) << e.message;
            continue;
        }
        ASSERT_FALSE(e.message.empty()) << a.field;
        EXPECT_STREQ(e.param, a.field);
        EXPECT_STREQ(e.code, "unsupported_feature");
        EXPECT_NE(e.message.find("Inkling-2-Mini"), std::string::npos) << e.message;
        EXPECT_NE(e.message.find(a.field), std::string::npos) << e.message;
    }
}

TEST(CapabilityRefusal, GenericLoadAcceptsEveryFeature) {
    for (const Ask& a : kAsks) {
        ChatRequestContext ctx = ctx_for(kGeneric);
        a.set(ctx.params);
        EXPECT_EQ(unsupported_feature_field(ctx.params, kGeneric), nullptr) << a.field;
        EXPECT_TRUE(extension_error(ctx).message.empty()) << a.field << ": " << extension_error(ctx).message;
    }
}

TEST(CapabilityRefusal, PlainRequestIsUntouchedOnInkling) {
    const ChatRequestContext ctx = ctx_for(kInkling);
    EXPECT_EQ(unsupported_feature_field(ctx.params, kInkling), nullptr);
    EXPECT_TRUE(extension_error(ctx).message.empty());
}

TEST(CapabilityRefusal, BannedRegexNamesItsOwnField) {
    ChatRequestParams p;
    p.banned_regex.push_back(nullptr);  // the check reads presence, not the pattern
    EXPECT_STREQ(unsupported_feature_field(p, kNoSeek), "banned_regex");
    EXPECT_EQ(unsupported_feature_field(p, kInkling), nullptr);
}

TEST(CapabilityRefusal, OpenAIEnvelopeCarriesParamAndCode) {
    ChatRequestContext ctx = ctx_for(kInkling);
    ctx.params.logit_lens = 2;
    const ExtensionError e = extension_error(ctx);
    httplib::Response res;
    send_json_error(res, 400, "invalid_request_error", e.message, e.param, e.code);
    EXPECT_EQ(res.status, 400);
    const json body = json::parse(res.body);
    EXPECT_EQ(body["error"]["type"], "invalid_request_error");
    EXPECT_EQ(body["error"]["param"], "logit_lens");
    EXPECT_EQ(body["error"]["code"], "unsupported_feature");
}

TEST(CapabilityRefusal, MessagesAndResponsesCarryTheGatedFields) {
    const json ext = {{"lora", "style"},
                      {"control_vector", "happy"},
                      {"banned_strings", json::array({"delve"})},
                      {"banned_regex", json::array({"de+lve"})},
                      {"cfg_scale", 2.0},
                      {"cfg_negative_prompt", "be verbose"},
                      {"sae_clamp", {{"1", 2.0}}}};
    const json user = {{"role", "user"}, {"content", "hi"}};
    json anth = {{"model", "m"}, {"max_tokens", 8}, {"messages", json::array({user})}};
    json rsp = {{"model", "m"}, {"input", "hi"}};
    for (const auto& [k, v] : ext.items()) {
        anth[k] = v;
        rsp[k] = v;
    }
    const json from_messages = imp_server::anthropic::anthropic_to_openai_body(anth);
    const json from_responses = imp_server::responses::responses_to_openai_body(rsp);
    for (const auto& [k, v] : ext.items()) {
        EXPECT_EQ(from_messages.value(k, json()), v) << "/v1/messages drops " << k;
        EXPECT_EQ(from_responses.value(k, json()), v) << "/v1/responses drops " << k;
    }
}

// B-171: logit_lens, sae_features, logprobs, top_logprobs, n > 1 and prediction have no output slot on
// /v1/messages and /v1/responses; there they are a 400 unsupported_feature naming the route, not 200
// without them.
TEST(CapabilityRefusal, MessagesAndResponsesRefuseChatOnlyFields) {
    const json user = {{"role", "user"}, {"content", "hi"}};
    const json anth_base = {{"model", "m"}, {"max_tokens", 8}, {"messages", json::array({user})}};
    const json rsp_base = {{"model", "m"}, {"input", "hi"}};
    const std::pair<const char*, json> asks[] = {
        {"logit_lens", 2},
        {"logit_lens", true},
        {"sae_features", 4},
        {"logprobs", true},
        {"top_logprobs", 3},
        {"n", 2},
        {"prediction", {{"type", "content"}, {"content", "abc"}}},
    };
    for (const auto& [field, ask] : asks) {
        json anth = anth_base;
        json rsp = rsp_base;
        anth[field] = ask;
        rsp[field] = ask;
        try {
            (void)imp_server::anthropic::anthropic_to_openai_body(anth);
            ADD_FAILURE() << "/v1/messages accepted " << field;
        } catch (const RouteUnsupported& e) {
            EXPECT_STREQ(e.field, field);
            EXPECT_NE(std::string(e.what()).find("/v1/messages"), std::string::npos) << e.what();
            httplib::Response res;
            send_anthropic_error(res, 400, "invalid_request_error", e.what(), "req_1", e.field,
                                 "unsupported_feature");
            const json body = json::parse(res.body);
            EXPECT_EQ(body["type"], "error");
            EXPECT_EQ(body["error"]["param"], field);
            EXPECT_EQ(body["error"]["code"], "unsupported_feature");
        }
        try {
            (void)imp_server::responses::responses_to_openai_body(rsp);
            ADD_FAILURE() << "/v1/responses accepted " << field;
        } catch (const RouteUnsupported& e) {
            EXPECT_STREQ(e.field, field);
            EXPECT_NE(std::string(e.what()).find("/v1/responses"), std::string::npos) << e.what();
        }
    }
    // Off values ask for nothing: accepted. n: 1 is the one completion these routes return.
    for (const json& off : {json(false), json(0), json(nullptr)}) {
        json anth = anth_base;
        json rsp = rsp_base;
        for (const auto& k : kChatOnlyKeys) {
            anth[k.key] = off;
            rsp[k.key] = off;
        }
        anth["n"] = rsp["n"] = 1;
        EXPECT_NO_THROW((void)imp_server::anthropic::anthropic_to_openai_body(anth)) << off.dump();
        EXPECT_NO_THROW((void)imp_server::responses::responses_to_openai_body(rsp)) << off.dump();
    }
}
