// tool_call.cpp (parse_tool_calls_{chatml,llama3,gemma}, validate_tool_call) had ZERO unit
// tests; only the excluded real-server test_tools.py covered it, and that never validates
// arguments against schema. A wrong parse or validation bypass is an agent-correctness/
// security surface. CPU-only, runs in CI where handlers.cpp does not. Oracle: hand-built
// wire-format inputs, no imp-vs-imp.

#include <gtest/gtest.h>

#include "tool_call.h"
#include "tool_call_dialect.h"
#include "model/chat_template.h"

#include <atomic>
#include <string>

using imp::ChatTemplateFamily;

namespace {

// OpenAI-shaped tools array with one function + a JSON-schema for its params.
json weather_tools() {
    return json::array(
        {{{"type", "function"},
          {"function",
           {{"name", "get_weather"},
            {"description", "Get weather"},
            {"parameters",
             {{"type", "object"},
              {"properties", {{"city", {{"type", "string"}}}, {"days", {{"type", "integer"}}}}},
              {"required", json::array({"city"})}}}}}}});
}

}  // namespace

// Harmony (gpt-oss): a tool call is a channel with a recipient, not a tag (#1716). Bytes
// captured from a live gpt-oss-20b-mxfp4 run used to fall through to the ChatML scanner
// (found no <tool_call>), returning EMPTY content with finish_reason "stop" while the
// model's own reasoning said it meant to call.

TEST(ToolCallHarmony, RecipientChannelBecomesACall) {
    std::atomic<int> id{0};
    const std::string raw =
        "<|channel|>analysis<|message|>We need to use the get_weather function. "
        "Provide city \"Berlin\".<|end|>"
        "<|start|>assistant<|channel|>commentary to=functions.get_weather "
        "<|constrain|>json<|message|>{\"city\":\"Berlin\"}<|call|>";
    auto [content, calls] = parse_tool_calls(ChatTemplateFamily::HARMONY, raw, id, {});
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "get_weather");
    EXPECT_EQ(calls[0].arguments, "{\"city\":\"Berlin\"}");
    EXPECT_TRUE(content.empty()) << "the analysis channel is reasoning, not content";
}

TEST(ToolCallHarmony, TruncatedCallWithNoTerminatorStillParses) {
    // What the live run produced: max_tokens ended the generation before
    // <|call|>. Requiring the terminator would drop the call the model made.
    std::atomic<int> id{0};
    const std::string raw =
        "<|channel|>analysis<|message|>reasoning<|end|>"
        "<|start|>assistant<|channel|>commentary to=functions.get_weather "
        "<|constrain|>json<|message|>{\"city\":\"Berlin\"}";
    auto [content, calls] = parse_tool_calls(ChatTemplateFamily::HARMONY, raw, id, {});
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].arguments, "{\"city\":\"Berlin\"}");
}

TEST(ToolCallHarmony, FinalChannelIsContentAndNotACall) {
    std::atomic<int> id{0};
    const std::string raw =
        "<|channel|>analysis<|message|>thinking<|end|>"
        "<|start|>assistant<|channel|>final<|message|>It is 17 degrees.<|return|>";
    auto [content, calls] = parse_tool_calls(ChatTemplateFamily::HARMONY, raw, id, {});
    EXPECT_TRUE(calls.empty());
    EXPECT_EQ(content, "It is 17 degrees.");
}

TEST(ToolCallHarmony, TwoCallsGetSequentialIds) {
    std::atomic<int> id{0};
    const std::string raw =
        "<|start|>assistant<|channel|>commentary to=functions.a <|message|>{\"x\":1}<|call|>"
        "<|start|>assistant<|channel|>commentary to=functions.b <|message|>{\"y\":2}<|call|>";
    auto [content, calls] = parse_tool_calls(ChatTemplateFamily::HARMONY, raw, id, {});
    ASSERT_EQ(calls.size(), 2u);
    EXPECT_EQ(calls[0].name, "a");
    EXPECT_EQ(calls[1].name, "b");
    EXPECT_NE(calls[0].id, calls[1].id);
}

TEST(ToolCallHarmony, PlainCommentaryWithNoRecipientIsNotACall) {
    // commentary without `to=` is chain-of-thought, and turning it into a call
    // would invent one out of the model's own notes.
    std::atomic<int> id{0};
    const std::string raw =
        "<|channel|>commentary<|message|>I could call get_weather here.<|end|>"
        "<|start|>assistant<|channel|>final<|message|>Berlin is cold.<|return|>";
    auto [content, calls] = parse_tool_calls(ChatTemplateFamily::HARMONY, raw, id, {});
    EXPECT_TRUE(calls.empty());
    EXPECT_EQ(content, "Berlin is cold.");
}

TEST(ToolCallHarmony, StreamScannerFindsTheChannelHeader) {
    // Streaming shares the family dispatch, so it was equally blind.
    const std::string buf =
        "prefix<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>";
    auto scan = scan_tool_tag(buf, ChatTemplateFamily::HARMONY);
    ASSERT_EQ(scan.kind, ToolTagScan::Kind::OPEN);
    EXPECT_EQ(scan.fn_name, "get_weather");
    EXPECT_EQ(std::string(scan.close_tag), "<|call|>");
    EXPECT_EQ(buf.substr(0, scan.content_len), "prefix") << "the channel markup must not reach the stream";
    EXPECT_EQ(scan.body_start, buf.size());
}

TEST(ToolCallHarmony, StreamScannerWaitsForTheRestOfTheHeader) {
    auto partial = scan_tool_tag("<|channel|>commentary to=functions.get_wea", ChatTemplateFamily::HARMONY);
    EXPECT_EQ(partial.kind, ToolTagScan::Kind::PARTIAL) << "header not finished";

    auto none = scan_tool_tag("just some prose", ChatTemplateFamily::HARMONY);
    EXPECT_EQ(none.kind, ToolTagScan::Kind::NONE);
}

TEST(ToolCallHarmony, StreamBodyParsesAsBareArguments) {
    // The name lives in the header, so the body is the bare args object - the
    // same shape the Llama3 path produces.
    ParsedToolCall tc;
    ASSERT_TRUE(parse_stream_tool_body("{\"city\":\"Berlin\"}", /*gemma_body=*/false, "get_weather", tc));
    EXPECT_EQ(tc.name, "get_weather");
    EXPECT_EQ(tc.arguments, "{\"city\":\"Berlin\"}");
}

// #1592: tool_choice "required"/named-function is enforced by the decode FSM only where a
// template family's tool envelope has a grammar; elsewhere the constraint degrades to a
// prompt sentence and the request is still accepted. This matrix makes that boundary
// reviewable per family.

namespace {

// Every family the server can load, so a new enum entry shows up as a missing
// row rather than as silently untested behaviour.
constexpr ChatTemplateFamily kAllFamilies[] = {
    ChatTemplateFamily::RAW,        ChatTemplateFamily::CHATML,      ChatTemplateFamily::LLAMA2,
    ChatTemplateFamily::MISTRAL_V3, ChatTemplateFamily::LLAMA3,      ChatTemplateFamily::NEMOTRON,
    ChatTemplateFamily::GEMMA,      ChatTemplateFamily::DEEPSEEK_R1, ChatTemplateFamily::PHI,
    ChatTemplateFamily::HARMONY,    ChatTemplateFamily::MUSE,
};

json named_choice(const char* name) { return {{"type", "function"}, {"function", {{"name", name}}}}; }

}  // namespace

// #2279: a forced named function on gpt-oss (Harmony) and Gemma-4 was a 400. Both envelopes carry
// the name in the header, so the body is the bare arguments object (as Llama3).
TEST(ToolChoiceEnforcement, NamedFunctionIsEnforceableOnHarmony) {
    EXPECT_TRUE(tool_choice_is_enforceable(ChatTemplateFamily::HARMONY, named_choice("get_weather")));
    EXPECT_FALSE(tool_choice_is_enforceable(ChatTemplateFamily::HARMONY, json("required")));
}

// Gemma forces nothing (B-143): no FSM envelope, with or without the native <|tool_call> token.
TEST(ToolChoiceEnforcement, GemmaForcesNoEnvelope) {
    EXPECT_FALSE(tool_choice_is_enforceable(ChatTemplateFamily::GEMMA, named_choice("get_weather")));
    EXPECT_FALSE(tool_choice_is_enforceable(ChatTemplateFamily::GEMMA, json("required")));
    EXPECT_TRUE(
        collect_forced_bare_args_tool(ChatTemplateFamily::GEMMA, weather_tools(), named_choice("get_weather"))
            .name.empty());
}

// vLLM gemma4 parser: supports_required_and_named = False, "required" and a named function are
// parsed as "auto" (B-143). Only Gemma-4 (native token); every other family keeps #1592 / #2279.
TEST(ToolChoiceEnforcement, RequiredAndNamedRunAsAutoOnlyOnGemma4) {
    for (ChatTemplateFamily f : kAllFamilies) {
        for (const bool native : {false, true}) {
            const bool gemma4 = f == ChatTemplateFamily::GEMMA && native;
            EXPECT_EQ(tool_choice_runs_as_auto(f, json("required"), native), gemma4)
                << imp::chat_template_family_name(f) << " native " << native;
            EXPECT_EQ(tool_choice_runs_as_auto(f, named_choice("get_weather"), native), gemma4)
                << imp::chat_template_family_name(f) << " native " << native;
            EXPECT_FALSE(tool_choice_runs_as_auto(f, json("auto"), native));
            EXPECT_FALSE(tool_choice_runs_as_auto(f, json{{"type", "function"}, {"function", json::object()}},
                                                  native));
        }
    }
}

// Envelope literals as each model's own output format spells a call.
TEST(ForcedToolEnvelope, LiteralsPerFamily) {
    const json choice = named_choice("get_weather");
    const auto l3 = collect_forced_bare_args_tool(ChatTemplateFamily::LLAMA3, weather_tools(), choice);
    EXPECT_EQ(l3.open, "<function=get_weather>");
    EXPECT_EQ(l3.close, "</function>");
    const auto hm = collect_forced_bare_args_tool(ChatTemplateFamily::HARMONY, weather_tools(), choice);
    EXPECT_EQ(hm.open, "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>");
    EXPECT_EQ(hm.close, "<|call|>");
    for (const auto* e : {&l3, &hm}) {
        EXPECT_EQ(e->name, "get_weather");
        EXPECT_EQ(json::parse(e->params), weather_tools()[0]["function"]["parameters"]);
    }
}

// The forced envelope text plus a JSON args object must come back out of the family's own parser
// as one call, or the constrained reply is a 200 with no tool_call.
TEST(ForcedToolEnvelope, HarmonyEnvelopeParsesAsACall) {
    std::atomic<int> id{0};
    const std::string args = R"({"title":"call the dentist","minutes_from_now":30})";
    const std::string open = "<|channel|>commentary to=functions.set_reminder <|constrain|>json<|message|>";
    for (const std::string& raw : {open + args + "<|call|>", open + args}) {  // <|call|> is a stop token
        auto [content, calls] = parse_tool_calls(ChatTemplateFamily::HARMONY, raw, id, {});
        ASSERT_EQ(calls.size(), 1u) << raw;
        EXPECT_EQ(calls[0].name, "set_reminder");
        EXPECT_EQ(json::parse(calls[0].arguments), json::parse(args));
        EXPECT_EQ(content, "");
    }
}

TEST(ForcedToolEnvelope, Gemma4JsonBodyParsesAsACall) {
    std::atomic<int> id{0};
    const std::string args = R"({"title":"call the dentist, now","minutes_from_now":30})";
    auto [content, calls] = parse_tool_calls(ChatTemplateFamily::GEMMA,
                                             "<|tool_call>call:set_reminder" + args + "<tool_call|>", id, {});
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "set_reminder");
    EXPECT_EQ(json::parse(calls[0].arguments), json::parse(args));
    ParsedToolCall streamed;
    ASSERT_TRUE(parse_stream_tool_body("call:set_reminder" + args, /*gemma_body=*/true, "", streamed));
    EXPECT_EQ(streamed.name, "set_reminder");
    EXPECT_EQ(json::parse(streamed.arguments), json::parse(args));
}

TEST(ToolChoiceEnforcement, RequiredIsEnforcedOnChatMLOnly) {
    for (ChatTemplateFamily f : kAllFamilies) {
        const auto out = collect_tool_constraint(f, weather_tools(), json("required"));
        const bool enforced = !out.empty();
        EXPECT_EQ(enforced, f == ChatTemplateFamily::CHATML)
            << "family " << imp::chat_template_family_name(f);
    }
}

TEST(ToolChoiceEnforcement, NamedFunctionIsEnforcedOnChatMLLlama3AndHarmony) {
    for (ChatTemplateFamily f : kAllFamilies) {
        const bool chatml = !collect_tool_constraint(f, weather_tools(), named_choice("get_weather")).empty();
        const bool bare =
            !collect_forced_bare_args_tool(f, weather_tools(), named_choice("get_weather")).name.empty();
        const bool enforced = chatml || bare;
        const bool expected = f == ChatTemplateFamily::CHATML || f == ChatTemplateFamily::LLAMA3 ||
                              f == ChatTemplateFamily::HARMONY;
        EXPECT_EQ(enforced, expected) << "family " << imp::chat_template_family_name(f);
    }
}

TEST(ToolChoiceEnforcement, BareArgsFamiliesEnforceTheNamedCaseButNotRequired) {
    // The envelope carries the function name, so a forced single function maps onto the plain
    // parameter schema, while "required" would need a name enum in the header that does not exist.
    for (ChatTemplateFamily f : {ChatTemplateFamily::LLAMA3, ChatTemplateFamily::HARMONY}) {
        EXPECT_FALSE(
            collect_forced_bare_args_tool(f, weather_tools(), named_choice("get_weather")).name.empty())
            << imp::chat_template_family_name(f);
        EXPECT_TRUE(collect_forced_bare_args_tool(f, weather_tools(), json("required")).name.empty())
            << imp::chat_template_family_name(f);
        EXPECT_TRUE(collect_tool_constraint(f, weather_tools(), json("required")).empty())
            << imp::chat_template_family_name(f);
    }
}

TEST(ToolChoiceEnforcement, AZeroArgToolStaysEnforced) {
    // ChatML: a tool without properties takes the `{}` body, so "required" and a
    // named zero-arg tool stay enforced. Before, one such tool dropped the whole request to the prompt
    // hint and Qwen4 answered "required" in prose (0/3 calls).
    json tools = json::array(
        {{{"type", "function"}, {"function", {{"name", "ping"}, {"parameters", {{"type", "object"}}}}}},
         {{"type", "function"}, {"function", {{"name", "list_files"}}}},
         {{"type", "function"},
          {"function",
           {{"name", "get_weather"},
            {"parameters", {{"type", "object"}, {"properties", {{"city", {{"type", "string"}}}}}}}}}}});
    const auto req = collect_tool_constraint(ChatTemplateFamily::CHATML, tools, json("required"));
    ASSERT_EQ(req.size(), 3u) << "every tool enters the name enum";
    EXPECT_EQ(json::parse(req[0].second).value("additionalProperties", true), false) << "exactly {}";
    EXPECT_EQ(json::parse(req[1].second).value("additionalProperties", true), false);
    EXPECT_TRUE(json::parse(req[2].second).contains("properties"))
        << "a tool with properties keeps its schema";
    EXPECT_EQ(collect_tool_constraint(ChatTemplateFamily::CHATML, tools, named_choice("ping")).size(), 1u);
    // Llama3 / Harmony name the function in the envelope: a named zero-arg tool gets the bare `{}`
    // body (was declined: a prompt hint with 200).
    for (ChatTemplateFamily f : {ChatTemplateFamily::LLAMA3, ChatTemplateFamily::HARMONY}) {
        for (const char* name : {"ping", "list_files"}) {
            const auto env = collect_forced_bare_args_tool(f, tools, named_choice(name));
            EXPECT_EQ(env.name, name) << imp::chat_template_family_name(f);
            EXPECT_EQ(json::parse(env.params).value("additionalProperties", true), false) << name;
            // The forced text comes back out of the family's parser as one call with `{}`.
            std::atomic<int> id{0};
            auto [content, calls] = parse_tool_calls(f, env.open + "{}" + env.close, id, {});
            ASSERT_EQ(calls.size(), 1u) << env.open;
            EXPECT_EQ(calls[0].name, name);
            EXPECT_EQ(json::parse(calls[0].arguments), json::object());
        }
    }
}

// Only a schema that declares no key is a zero-arg tool. Free keys with typed values or an anyOf root
// keep their own schema (the engine gate decides); #3611 / #3614 first forced `{}` on them.
TEST(ToolChoiceEnforcement, OnlyAKeylessSchemaBecomesTheEmptyBody) {
    const json keyless = json::parse(R"({"type":"object","properties":{},"required":[],"description":"d"})");
    const json free_keys = json::parse(R"({"type":"object","additionalProperties":{"type":"string"}})");
    const json any_of = json::parse(R"({"anyOf":[{"type":"object","properties":{"a":{"type":"string"}}}]})");
    const json open_object = json::parse(R"({"type":"object","additionalProperties":true})");
    for (const auto& [p, zero_arg] : std::vector<std::pair<json, bool>>{
             {keyless, true}, {free_keys, false}, {any_of, false}, {open_object, false}}) {
        const json tools = json::array(
            {{{"type", "function"}, {"function", {{"name", "t"}, {"parameters", p}}}}});
        const auto chatml = collect_tool_constraint(ChatTemplateFamily::CHATML, tools, json("required"));
        ASSERT_EQ(chatml.size(), 1u) << p.dump();
        EXPECT_EQ(json::parse(chatml[0].second) == p, !zero_arg) << p.dump();
        const auto l3 = collect_forced_bare_args_tool(ChatTemplateFamily::LLAMA3, tools, named_choice("t"));
        EXPECT_EQ(json::parse(l3.params) == p, !zero_arg) << p.dump();
        if (zero_arg) {
            EXPECT_EQ(json::parse(l3.params).value("additionalProperties", true), false);
        }
    }
}

// B-179: the server runs the engine's builder before admitting a forced / required call. Each case below
// built to null in ConstraintManager::prepare_tool_call and ran as a prompt hint with 200.
TEST(ToolChoiceEnforcement, UnbuildableConstraintNamesTheTool) {
    const std::string ok = R"({"type":"object","properties":{"city":{"type":"string"}}})";
    const std::string bad_ref = R"({"type":"object","properties":{"a":{"$ref":"#/$defs/Missing"}}})";
    EXPECT_EQ(unbuildable_tool_constraint({{"get_weather", ok}}, false, false), "");
    EXPECT_EQ(unbuildable_tool_constraint({{"get_weather", ok}, {"broken", bad_ref}}, false, false),
              "broken");
    // XML dialect (Qwen4): a key with a newline cannot be written as <parameter=KEY>.
    const std::string nl_key = R"({"type":"object","properties":{"a\nb":{"type":"string"}}})";
    EXPECT_EQ(unbuildable_tool_constraint({{"t", nl_key}}, true, false), "t");
    EXPECT_EQ(unbuildable_tool_constraint({{"t", ok}}, true, false), "");
    // Bare args (Llama3 / Harmony): a free-form object has no bare root; the zero-arg body binds.
    EXPECT_EQ(unbuildable_tool_constraint({{"t", R"({"type":"object","additionalProperties":true})"}}, false,
                                          true),
              "t");
    EXPECT_EQ(unbuildable_tool_constraint(
                  {{"t", R"({"type":"object","properties":{},"additionalProperties":false})"}}, false, true),
              "");
}

// A strict zero-arg tool takes `{}`, which the XML dialect binds; a free-form body declined the whole
// strict set there (B-179 T-3 d).
TEST(ToolChoiceEnforcement, StrictZeroArgToolTakesTheEmptyBody) {
    const json tools = json::array(
        {{{"type", "function"},
          {"function",
           {{"name", "now"},
            {"strict", true},
            {"parameters", {{"type", "object"}, {"additionalProperties", false}}}}}}});
    const auto out = collect_strict_tool_constraint(ChatTemplateFamily::CHATML, tools, json("auto"));
    ASSERT_EQ(out.size(), 1u);
    EXPECT_EQ(json::parse(out[0].second).value("additionalProperties", true), false);
    EXPECT_EQ(unbuildable_tool_constraint(out, true, false), "");
}

TEST(ToolChoiceEnforcement, NamedFunctionNotInTheToolsArrayFallsBack) {
    EXPECT_TRUE(
        collect_tool_constraint(ChatTemplateFamily::CHATML, weather_tools(), named_choice("nope")).empty());
    EXPECT_TRUE(
        collect_forced_bare_args_tool(ChatTemplateFamily::LLAMA3, weather_tools(), named_choice("nope"))
            .name.empty());
    EXPECT_TRUE(
        collect_forced_bare_args_tool(ChatTemplateFamily::HARMONY, weather_tools(), named_choice("nope"))
            .name.empty());
}

TEST(ToolChoiceEnforcement, HelperAgreesWithTheCollectors) {
    // The refusal predicate and the FSM-building collectors are two statements of one boundary;
    // if they drift, the server refuses a request it could enforce or accepts one it can't, each
    // looking correct from its own side. Asserted equal on the same inputs.
    const json enforceable_schema = weather_tools();
    for (ChatTemplateFamily f : kAllFamilies) {
        for (const json& choice : {json("required"), named_choice("get_weather")}) {
            const bool predicate = tool_choice_is_enforceable(f, choice);
            const bool collected =
                !collect_tool_constraint(f, enforceable_schema, choice).empty() ||
                !collect_forced_bare_args_tool(f, enforceable_schema, choice).name.empty() ||
                (tool_call_dialect(f).forced_pattern != nullptr &&
                 !tool_call_dialect(f).forced_pattern(enforceable_schema, choice).empty());
            EXPECT_EQ(predicate, collected)
                << "family " << imp::chat_template_family_name(f) << " choice " << choice.dump();
        }
    }
}

TEST(ToolChoiceEnforcement, AutoAndNoneAreAlwaysEnforceableBecauseTheyForceNothing) {
    for (ChatTemplateFamily f : kAllFamilies) {
        EXPECT_TRUE(tool_choice_is_enforceable(f, json("auto")));
        EXPECT_TRUE(tool_choice_is_enforceable(f, json("none")));
        EXPECT_TRUE(tool_choice_is_enforceable(f, json(nullptr)));
        // An object without a name forces nothing either.
        EXPECT_TRUE(tool_choice_is_enforceable(f, json{{"type", "function"}, {"function", json::object()}}));
    }
}

TEST(ToolChoiceEnforcement, AutoAndNoneNeverForce) {
    for (ChatTemplateFamily f : kAllFamilies) {
        EXPECT_TRUE(collect_tool_constraint(f, weather_tools(), json("auto")).empty())
            << imp::chat_template_family_name(f);
        EXPECT_TRUE(collect_tool_constraint(f, weather_tools(), json("none")).empty())
            << imp::chat_template_family_name(f);
    }
}

// ---------------------------------------------------------------------------
// ChatML (Qwen3, Hermes) — <tool_call>{json}</tool_call>
// ---------------------------------------------------------------------------
TEST(ToolCallChatML, SingleCallNameAndArgs) {
    std::atomic<int> id(0);
    std::string text =
        "Sure, let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": "
        "\"Paris\"}}\n</tool_call>";
    auto [content, calls] = parse_tool_calls_chatml(text, id);
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "get_weather");
    EXPECT_EQ(calls[0].id, "call_imp_0");
    // arguments is the serialized arguments object.
    json args = json::parse(calls[0].arguments);
    EXPECT_EQ(args["city"], "Paris");
    // Content is the prose before the first tag, trailing whitespace trimmed.
    EXPECT_EQ(content, "Sure, let me check.");
}

TEST(ToolCallChatML, MultipleCallsGetSequentialIds) {
    std::atomic<int> id(0);
    std::string text =
        "<tool_call>{\"name\": \"a\", \"arguments\": {}}</tool_call>"
        "<tool_call>{\"name\": \"b\", \"arguments\": {\"x\": 1}}</tool_call>";
    auto [content, calls] = parse_tool_calls_chatml(text, id);
    ASSERT_EQ(calls.size(), 2u);
    EXPECT_EQ(calls[0].name, "a");
    EXPECT_EQ(calls[0].id, "call_imp_0");
    EXPECT_EQ(calls[1].name, "b");
    EXPECT_EQ(calls[1].id, "call_imp_1");
}

TEST(ToolCallChatML, NoToolCallReturnsFullContent) {
    std::atomic<int> id(0);
    std::string text = "Just a normal answer, no tools.";
    auto [content, calls] = parse_tool_calls_chatml(text, id);
    EXPECT_EQ(calls.size(), 0u);
    EXPECT_EQ(content, text);
}

TEST(ToolCallChatML, ArgumentsKeyAbsentUsesRestOfObject) {
    // No "arguments" key → everything except "name" becomes the arguments.
    std::atomic<int> id(0);
    std::string text = "<tool_call>{\"name\": \"get_weather\", \"city\": \"Rome\"}</tool_call>";
    auto [content, calls] = parse_tool_calls_chatml(text, id);
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "get_weather");
    json args = json::parse(calls[0].arguments);
    EXPECT_EQ(args["city"], "Rome");
    EXPECT_FALSE(args.contains("name"));
}

TEST(ToolCallChatML, MalformedJsonBodyProducesNoCall) {
    // A body that is neither valid JSON nor the <function=...> fallback yields
    // no parsed call (and must not throw).
    std::atomic<int> id(0);
    std::string text = "<tool_call>{not valid json,,,}</tool_call>";
    auto [content, calls] = parse_tool_calls_chatml(text, id);
    EXPECT_EQ(calls.size(), 0u);
}

TEST(ToolCallChatML, DriftMissingCloseTagStillParses) {
    // Models sometimes emit a second opening <tool_call> instead of the close;
    // the parser treats either as the delimiter.
    std::atomic<int> id(0);
    std::string text =
        "<tool_call>{\"name\": \"a\", \"arguments\": {}}<tool_call>{\"name\": \"b\", "
        "\"arguments\": {}}</tool_call>";
    auto [content, calls] = parse_tool_calls_chatml(text, id);
    ASSERT_EQ(calls.size(), 2u);
    EXPECT_EQ(calls[0].name, "a");
    EXPECT_EQ(calls[1].name, "b");
}

// ---------------------------------------------------------------------------
// Llama3 — <function=NAME>{json}</function>
// ---------------------------------------------------------------------------
TEST(ToolCallLlama3, SingleCall) {
    std::atomic<int> id(0);
    std::string text = "<function=get_weather>{\"city\": \"Berlin\", \"days\": 3}</function>";
    auto [content, calls] = parse_tool_calls_llama3(text, id);
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "get_weather");
    json args = json::parse(calls[0].arguments);
    EXPECT_EQ(args["city"], "Berlin");
    EXPECT_EQ(args["days"], 3);
}

TEST(ToolCallLlama3, NoCallReturnsContent) {
    std::atomic<int> id(0);
    std::string text = "plain text";
    auto [content, calls] = parse_tool_calls_llama3(text, id);
    EXPECT_EQ(calls.size(), 0u);
    EXPECT_EQ(content, "plain text");
}

// Llama 3.2 drops the <function=> envelope and emits a bare JSON object. Found
// by the cross-engine agentic comparison: the model and the grammar were
// correct, but the call came back as `content`, so an agent saw no tool call.
TEST(ToolCallLlama3, BareJsonObjectIsACall) {
    std::atomic<int> id(0);
    std::string text = "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Berlin\"}}";
    auto [content, calls] = parse_tool_calls_llama3(text, id, {"get_weather"});
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "get_weather");
    EXPECT_EQ(json::parse(calls[0].arguments)["city"], "Berlin");
    EXPECT_TRUE(content.empty());
    EXPECT_FALSE(calls[0].id.empty());
}

TEST(ToolCallLlama3, BareJsonAcceptsArgumentsKeyToo) {
    std::atomic<int> id(0);
    std::string text = "  {\"name\": \"f\", \"arguments\": {\"a\": 1}}  ";
    auto [content, calls] = parse_tool_calls_llama3(text, id, {"f"});
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "f");
    EXPECT_EQ(json::parse(calls[0].arguments)["a"], 1);
}

// The strictness matters: a plain JSON answer must NOT become a tool call.
TEST(ToolCallLlama3, PlainJsonAnswerIsNotACall) {
    std::atomic<int> id(0);
    for (const char* text : {
             "{\"name\": \"Alice\", \"age\": 30}",                  // name, but no params object
             "{\"parameters\": {\"city\": \"Berlin\"}}",            // params, but no name
             "{\"name\": \"\", \"parameters\": {}}",                // empty name
             "{\"name\": \"f\", \"parameters\": \"str\"}",          // parameters not an object
             "[{\"name\": \"f\", \"parameters\": {}}]",             // not an object
             "here you go: {\"name\": \"f\", \"parameters\": {}}",  // not bare
         }) {
        auto [content, calls] = parse_tool_calls_llama3(text, id, {"f", "get_weather"});
        EXPECT_EQ(calls.size(), 0u) << "should not be a tool call: " << text;
        EXPECT_EQ(content, text) << "content must pass through: " << text;
    }
}

// ---------------------------------------------------------------------------
// Gemma — <|tool_call>call:NAME{key:value}<tool_call|>
// ---------------------------------------------------------------------------
TEST(ToolCallGemma, SingleCall) {
    // Gemma string values are wrapped in kGemmaQuote (<|"|>...<|"|>), not ASCII quotes; using
    // an integer value here sidesteps that while still exercising name+args parsing (string
    // quoting covered elsewhere via build/parse round-trips).
    std::atomic<int> id(0);
    std::string text = "<|tool_call>call:get_weather{days:3}<tool_call|>";
    auto [content, calls] = parse_tool_calls_gemma(text, id);
    ASSERT_EQ(calls.size(), 1u);
    EXPECT_EQ(calls[0].name, "get_weather");
    json args = json::parse(calls[0].arguments);
    EXPECT_EQ(args["days"], 3);
}

TEST(ToolCallGemma, NoCallReturnsContent) {
    std::atomic<int> id(0);
    std::string text = "no tool here";
    auto [content, calls] = parse_tool_calls_gemma(text, id);
    EXPECT_EQ(calls.size(), 0u);
    EXPECT_EQ(content, "no tool here");
}

// ---------------------------------------------------------------------------
// validate_tool_call — the schema-conformance gate.
// ---------------------------------------------------------------------------
TEST(ToolCallValidate, ValidArgsStayValid) {
    ParsedToolCall tc;
    tc.name = "get_weather";
    tc.arguments = "{\"city\": \"Paris\", \"days\": 2}";
    validate_tool_call(tc, weather_tools());
    EXPECT_TRUE(tc.valid) << tc.error;
}

TEST(ToolCallValidate, MissingRequiredIsRejected) {
    ParsedToolCall tc;
    tc.name = "get_weather";
    tc.arguments = "{\"days\": 2}";  // missing required "city"
    validate_tool_call(tc, weather_tools());
    EXPECT_FALSE(tc.valid);
    EXPECT_NE(tc.error.find("city"), std::string::npos) << tc.error;
}

TEST(ToolCallValidate, WrongTypeIsRejected) {
    ParsedToolCall tc;
    tc.name = "get_weather";
    tc.arguments = "{\"city\": 123}";  // city should be string
    validate_tool_call(tc, weather_tools());
    EXPECT_FALSE(tc.valid);
    EXPECT_NE(tc.error.find("city"), std::string::npos) << tc.error;
}

TEST(ToolCallValidate, NonObjectArgumentsRejected) {
    ParsedToolCall tc;
    tc.name = "get_weather";
    tc.arguments = "[1,2,3]";  // not an object
    validate_tool_call(tc, weather_tools());
    EXPECT_FALSE(tc.valid);
}

TEST(ToolCallValidate, UnknownToolIsNoOp) {
    // No schema located → validation is a no-op, call stays valid.
    ParsedToolCall tc;
    tc.name = "nonexistent_tool";
    tc.arguments = "{\"anything\": true}";
    validate_tool_call(tc, weather_tools());
    EXPECT_TRUE(tc.valid);
}

TEST(ToolCallValidate, AdditionalPropertiesAllowed) {
    // A property not in the schema is not rejected (only declared types checked).
    ParsedToolCall tc;
    tc.name = "get_weather";
    tc.arguments = "{\"city\": \"Oslo\", \"extra\": 9}";
    validate_tool_call(tc, weather_tools());
    EXPECT_TRUE(tc.valid) << tc.error;
}

TEST(ToolCallGemma, UnquotedDigitLeadingTokenIsNotCutToANumber) {
    ParsedToolCall tc;
    ASSERT_TRUE(parse_gemma_tool_call_body("call:f{id:600acab9,n:12}", tc));
    json args = json::parse(tc.arguments);
    EXPECT_EQ(args["id"], "600acab9");
    EXPECT_EQ(args["n"], 12);
}

// ---------------------------------------------------------------------------
// format_tool_response — render a role=tool message into the family wire format
// ---------------------------------------------------------------------------
TEST(ToolResponseFormat, Llama3AndChatMLPassContentThrough) {
    json msg = {{"content", "sunny"}};
    EXPECT_EQ(format_tool_response(ChatTemplateFamily::LLAMA3, msg), "sunny");
    EXPECT_EQ(format_tool_response(ChatTemplateFamily::CHATML, msg), "sunny");
}

TEST(ToolResponseFormat, NonStringContentSerialized) {
    // A structured payload must be serialized, not dropped to "".
    json msg = {{"content", json{{"temp", 20}}}};
    std::string out = format_tool_response(ChatTemplateFamily::LLAMA3, msg);
    EXPECT_EQ(json::parse(out), (json{{"temp", 20}}));
}

TEST(ToolResponseFormat, TextPartsAreJoinedNotSerialized) {
    // OpenAI allows tool content as an array of text parts; the model saw the serialized array.
    json msg = {{"content", json::array({{{"type", "text"}, {"text", "a"}}, {{"type", "text"}, {"text", "b"}}})}};
    EXPECT_EQ(format_tool_response(ChatTemplateFamily::CHATML, msg), "a\nb");
    json mixed = {{"content", json::array({{{"type", "text"}, {"text", "a"}}, {{"type", "image_url"}}})}};
    EXPECT_EQ(json::parse(format_tool_response(ChatTemplateFamily::CHATML, mixed)), mixed["content"])
        << "a non-text part keeps the serialized fallback";
}

TEST(ToolResponseFormat, NullOrAbsentContentIsEmpty) {
    EXPECT_EQ(format_tool_response(ChatTemplateFamily::CHATML, json{{"content", nullptr}}), "");
    EXPECT_EQ(format_tool_response(ChatTemplateFamily::CHATML, json::object()), "");
}

TEST(ToolResponseFormat, GemmaWrapsWithNameAndQuotes) {
    json msg = {{"content", "sunny"}, {"name", "get_weather"}};
    EXPECT_EQ(format_tool_response(ChatTemplateFamily::GEMMA, msg),
              "<|tool_response>response:get_weather{value:<|\"|>sunny<|\"|>}<tool_response|>");
}

TEST(ToolResponseFormat, GemmaDefaultsNameToTool) {
    std::string s = format_tool_response(ChatTemplateFamily::GEMMA, json{{"content", "x"}});
    EXPECT_NE(s.find("response:tool{"), std::string::npos);
}

// ---------------------------------------------------------------------------
// reconstruct_tool_call_output — rebuild the assistant tool-call wire text
// ---------------------------------------------------------------------------
TEST(ToolCallReconstruct, LeadingContentPreserved) {
    json calls = json::array();
    EXPECT_EQ(reconstruct_tool_call_output(ChatTemplateFamily::CHATML, calls, "hello"), "hello");
    // "null" content is treated as empty.
    EXPECT_EQ(reconstruct_tool_call_output(ChatTemplateFamily::CHATML, calls, "null"), "");
}

TEST(ToolCallReconstruct, ChatMLWrapsParsedCall) {
    json calls = json::array({{{"function", {{"name", "foo"}, {"arguments", "{\"a\":1}"}}}}});
    std::string out = reconstruct_tool_call_output(ChatTemplateFamily::CHATML, calls, "");
    // Extract and re-parse the inner JSON to avoid key-order/spacing fragility.
    auto open = out.find("<tool_call>\n");
    auto close = out.find("\n</tool_call>");
    ASSERT_NE(open, std::string::npos);
    ASSERT_NE(close, std::string::npos);
    std::string inner = out.substr(open + 12, close - (open + 12));
    json parsed = json::parse(inner);
    EXPECT_EQ(parsed["name"], "foo");
    EXPECT_EQ(parsed["arguments"], (json{{"a", 1}}));
}

TEST(ToolCallReconstruct, ObjectArgumentsAreAcceptedLikeTheirString) {
    // Ollama-style clients send arguments as the object; value(..., "{}") threw type_error.302.
    json as_obj = json::array({{{"function", {{"name", "foo"}, {"arguments", {{"a", 1}}}}}}});
    json as_str = json::array({{{"function", {{"name", "foo"}, {"arguments", "{\"a\":1}"}}}}});
    EXPECT_EQ(reconstruct_tool_call_output(ChatTemplateFamily::CHATML, as_obj, ""),
              reconstruct_tool_call_output(ChatTemplateFamily::CHATML, as_str, ""));
    json bad_name = json::array({{{"function", {{"name", 5}, {"arguments", "{}"}}}}});
    EXPECT_NO_THROW(reconstruct_tool_call_output(ChatTemplateFamily::CHATML, bad_name, ""));
}

TEST(ToolCallReconstruct, Llama3WrapsCall) {
    json calls = json::array({{{"function", {{"name", "foo"}, {"arguments", "{\"a\":1}"}}}}});
    std::string out = reconstruct_tool_call_output(ChatTemplateFamily::LLAMA3, calls, "");
    EXPECT_NE(out.find("<function=foo>"), std::string::npos);
    EXPECT_NE(out.find("</function>"), std::string::npos);
}

TEST(ToolCallReconstruct, GemmaWrapsCall) {
    json calls = json::array({{{"function", {{"name", "foo"}, {"arguments", "{\"a\":1}"}}}}});
    std::string out = reconstruct_tool_call_output(ChatTemplateFamily::GEMMA, calls, "");
    EXPECT_NE(out.find("<|tool_call>call:foo{"), std::string::npos);
    EXPECT_NE(out.find("}<tool_call|>"), std::string::npos);
}

TEST(ToolCallReconstruct, SkipsEntryWithoutFunction) {
    json calls = json::array({{{"id", "x"}}});  // no "function" key
    EXPECT_EQ(reconstruct_tool_call_output(ChatTemplateFamily::CHATML, calls, "keep"), "keep");
}

// Qwen-Coder XML dialect (xml=true): prior tool calls must replay in the template's own
// tool_calls-branch shape (raw multi-line string values, non-strings stringified), never as
// ChatML JSON - a JSON replay would teach the model the wrong dialect for its next call.
TEST(ToolCallReconstruct, XmlDialectWrapsCall) {
    json calls = json::array(
        {{{"function",
           {{"name", "write_file"},
            {"arguments", "{\"path\":\"/tmp/x.py\",\"content\":\"line1\\nline2\",\"limit\":3}"}}}}});
    std::string out = reconstruct_tool_call_output(ChatTemplateFamily::CHATML, calls, "", /*xml=*/true);
    EXPECT_NE(out.find("<tool_call>\n<function=write_file>\n"), std::string::npos);
    EXPECT_NE(out.find("<parameter=path>\n/tmp/x.py\n</parameter>\n"), std::string::npos);
    // Raw value — the newline stays a newline, not an escape.
    EXPECT_NE(out.find("<parameter=content>\nline1\nline2\n</parameter>\n"), std::string::npos);
    EXPECT_NE(out.find("<parameter=limit>\n3\n</parameter>\n"), std::string::npos);
    EXPECT_NE(out.find("</function>\n</tool_call>"), std::string::npos);
    EXPECT_EQ(out.find("{\"name\""), std::string::npos) << "no JSON body on the XML dialect";
}

// A hallucinated function name must never become a call. Llama-3.2-3B answers a
// plain chat turn with {"name":"print",...} when tools are in context; without
// this gate that fabricates a tool call the caller never offered.
TEST(ToolCallLlama3, UnknownFunctionNameIsNotACall) {
    std::atomic<int> id(0);
    std::string text = "{\"name\": \"print\", \"parameters\": {\"text\": \"hello\"}}";
    auto [content, calls] = parse_tool_calls_llama3(text, id, {"get_weather"});
    EXPECT_EQ(calls.size(), 0u);
    EXPECT_EQ(content, text);
    // And with no names known at all, the bare-JSON form stays off entirely.
    auto [c2, calls2] = parse_tool_calls_llama3(text, id);
    EXPECT_EQ(calls2.size(), 0u);
    EXPECT_EQ(c2, text);
}

TEST(ToolNamesFromRequest, ExtractsOpenAIAndBareShapes) {
    EXPECT_EQ(tool_names_from_request(weather_tools()), (std::vector<std::string>{"get_weather"}));
    EXPECT_TRUE(tool_names_from_request(json::array()).empty());
    EXPECT_TRUE(tool_names_from_request(json("not an array")).empty());
}

// A small model asked for one call can emit several, "; "-separated. Parsing the
// whole string fails; the first balanced object is the call. Brace counting is
// string-aware so a '}' inside a value does not terminate it early.
TEST(ToolCallLlama3, TakesFirstOfSeveralConcatenatedObjects) {
    std::atomic<int> id(0);
    std::string text =
        "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Berlin\", \"unit\": \"c\"}}; "
        "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Berlin\", \"unit\": \"f\"}}";
    auto [content, calls] = parse_tool_calls_llama3(text, id, {"get_weather"});
    ASSERT_EQ(calls.size(), 1u);
    json args = json::parse(calls[0].arguments);
    EXPECT_EQ(args["city"], "Berlin");
    EXPECT_EQ(args["unit"], "c");
}

TEST(ToolCallLlama3, BraceInsideStringDoesNotEndTheObject) {
    std::atomic<int> id(0);
    std::string text = "{\"name\": \"f\", \"parameters\": {\"q\": \"a } b\", \"n\": 1}}";
    auto [content, calls] = parse_tool_calls_llama3(text, id, {"f"});
    ASSERT_EQ(calls.size(), 1u);
    json args = json::parse(calls[0].arguments);
    EXPECT_EQ(args["q"], "a } b");
    EXPECT_EQ(args["n"], 1);
}

// #1597: strict is per-function in OpenAI's API; imp enforced it only when EVERY tool in the
// request declared it with enforceable parameters, so one loose tool disabled constrained
// decoding for the whole set. Pins the per-function contract.
namespace {

// Two tools, as a realistic agent set does it: one schema-bound, one free text.
json mixed_tools(bool write_strict, bool bash_strict) {
    json write_fn = {{"name", "write_file"},
                     {"parameters",
                      {{"type", "object"},
                       {"properties", {{"path", {{"type", "string"}}}}},
                       {"required", json::array({"path"})}}}};
    json bash_fn = {{"name", "bash"}, {"parameters", {{"type", "object"}}}};
    if (write_strict)
        write_fn["strict"] = true;
    if (bash_strict)
        bash_fn["strict"] = true;
    return json::array({{{"type", "function"}, {"function", write_fn}},
                        {{"type", "function"}, {"function", bash_fn}}});
}

}  // namespace

TEST(StrictToolConstraint, LooseToolNoLongerDisablesTheStrictOne) {
    auto out = collect_strict_tool_constraint(ChatTemplateFamily::CHATML,
                                              mixed_tools(/*write*/ true, /*bash*/ false), "auto");
    ASSERT_EQ(out.size(), 2u) << "both tools must stay callable";
    EXPECT_EQ(out[0].first, "write_file");
    EXPECT_EQ(out[1].first, "bash");
    // The tool that asked for enforcement keeps its own schema.
    json write_params = json::parse(out[0].second);
    EXPECT_TRUE(write_params.contains("properties"));
    EXPECT_TRUE(write_params["properties"].contains("path"));
    // The one that did not gets a free-form object, so its arguments are
    // unconstrained rather than forced into the other tool's shape.
    json bash_params = json::parse(out[1].second);
    EXPECT_EQ(bash_params.value("type", ""), "object");
    EXPECT_TRUE(bash_params.value("additionalProperties", false));
    EXPECT_FALSE(bash_params.contains("properties"));
}

TEST(StrictToolConstraint, StrictToolWithFreeFormParamsIsStillCallable) {
    // strict:true on a tool whose parameters declare no properties: the
    // free-form object is the correct constraint, not a reason to bail.
    auto out = collect_strict_tool_constraint(ChatTemplateFamily::CHATML,
                                              mixed_tools(/*write*/ true, /*bash*/ true), "auto");
    ASSERT_EQ(out.size(), 2u);
    EXPECT_EQ(out[1].first, "bash");
    EXPECT_TRUE(json::parse(out[1].second).value("additionalProperties", false));
}

// B-223: a strict tool whose own schema cannot be bound ran unconstrained with 200; the server refuses it
// now.
TEST(StrictToolConstraint, UnbindableStrictSchemaIsNamed) {
    auto named = [](const char* params, json strict, bool xml) {
        json tools = mixed_tools(/*write*/ true, /*bash*/ false);
        json fn = {{"name", "t"}, {"parameters", json::parse(params)}, {"strict", std::move(strict)}};
        tools.push_back({{"type", "function"}, {"function", std::move(fn)}});
        return unenforceable_strict_tool(collect_strict_tool_constraint(ChatTemplateFamily::CHATML, tools,
                                                                        "auto"),
                                         xml);
    };
    const char* bad_ref = R"({"type":"object","properties":{"a":{"$ref":"#/$defs/Missing"}}})";
    const char* any_of = R"({"anyOf":[{"type":"object","properties":{"a":{"type":"string"}}}]})";
    const char* nl_key = R"({"type":"object","properties":{"a\nb":{"type":"string"}}})";
    for (const char* p : {bad_ref, any_of}) {
        EXPECT_EQ(named(p, true, false), "t") << p;
        EXPECT_EQ(named(p, true, true), "t") << p;
        EXPECT_EQ(named(p, false, false), "") << p;  // not strict: never refused
        EXPECT_EQ(named(p, nullptr, false), "") << p;
    }
    EXPECT_EQ(named(nl_key, true, false), "");
    EXPECT_EQ(named(nl_key, true, true), "t");
    // Nothing to guarantee: any JSON object. A loose neighbour (bash) is no reason either, on XML included.
    for (const char* p : {"null", R"({"type":"object"})", R"({"type":"object","additionalProperties":true})"})
        for (bool xml : {false, true})
            EXPECT_EQ(named(p, true, xml), "") << p;
}

// B-224: on the XML dialect one loose tool left the strict ones unconstrained too (the set did not build).
TEST(StrictToolConstraint, LooseToolKeepsTheStrictOneBoundOnXml) {
    auto set_with = [](const char* loose_params) {
        json tools = mixed_tools(/*write*/ true, /*bash*/ false);
        tools.erase(1);
        json fn = {{"name", "loose"}};
        if (loose_params)
            fn["parameters"] = json::parse(loose_params);
        tools.push_back({{"type", "function"}, {"function", std::move(fn)}});
        auto set = collect_strict_tool_constraint(ChatTemplateFamily::CHATML, tools, "auto");
        const std::string strict_schema = set.at(0).second;
        bind_loose_tools_xml(set, tools);
        EXPECT_EQ(set.at(0).second, strict_schema);
        return set;
    };
    const auto keyed = set_with(
        R"({"type":"object","properties":{"cmd":{"type":"string","enum":["a"]},"n":{"type":"integer"}},"required":["cmd"]})");
    EXPECT_EQ(unbuildable_tool_constraint(keyed, true, false), "");
    const json p = json::parse(keyed.at(1).second);
    EXPECT_EQ(p["properties"].size(), 2u);
    EXPECT_FALSE(p.contains("required"));  // loose: keys only, no value and no presence rule
    EXPECT_FALSE(p["properties"]["cmd"].contains("enum"));
    for (const char* zero_arg :
         {static_cast<const char*>(nullptr), "null", R"({"type":"object","properties":{}})"})
        EXPECT_EQ(unbuildable_tool_constraint(set_with(zero_arg), true, false), "");
    // Undeclared keys have no tag to bind: the set stays a hint, no 400.
    for (const char* open :
         {R"({"type":"object"})", R"({"type":"object","properties":{},"additionalProperties":true})"}) {
        const auto set = set_with(open);
        EXPECT_EQ(unbuildable_tool_constraint(set, true, false), "loose") << open;
        EXPECT_EQ(unenforceable_strict_tool(set, true), "") << open;
    }
}

TEST(StrictToolConstraint, NoToolAsksForStrictSoNothingIsEnforced) {
    // Negative control: without a single strict:true the caller never asked
    // for constrained decoding, and the prompt hint stays the mechanism.
    auto out = collect_strict_tool_constraint(ChatTemplateFamily::CHATML,
                                              mixed_tools(/*write*/ false, /*bash*/ false), "auto");
    EXPECT_TRUE(out.empty());
}

TEST(StrictToolConstraint, NonChatMLFamilyStillOptsOut) {
    // Negative control: the strict route is the ChatML `<tool_call>` envelope.
    auto out = collect_strict_tool_constraint(ChatTemplateFamily::LLAMA3,
                                              mixed_tools(/*write*/ true, /*bash*/ true), "auto");
    EXPECT_TRUE(out.empty());
}

TEST(StrictToolConstraint, StrictUnderAutoIsSeenOnEveryFamily) {
    const json strict = mixed_tools(/*write*/ true, /*bash*/ false);
    EXPECT_TRUE(strict_tool_under_auto(strict, "auto"));
    EXPECT_TRUE(strict_tool_under_auto(strict, json()));
    EXPECT_FALSE(strict_tool_under_auto(strict, "required"));  // forced calls have their own check
    EXPECT_FALSE(strict_tool_under_auto(mixed_tools(false, false), "auto"));
}

TEST(StrictToolConstraint, UnnamedToolRefusesTheWholeSet) {
    // Negative control: a tool with no name cannot enter the name enum, and a
    // partial enum would forbid a tool the caller offered.
    json tools = json::array({{{"type", "function"},
                               {"function", {{"name", ""}, {"strict", true}}}}});
    EXPECT_TRUE(collect_strict_tool_constraint(ChatTemplateFamily::CHATML, tools, "auto").empty());
}

// Cohere2 action body: a JSON array of {tool_call_id, tool_name, parameters}; every element is a call.
TEST(ToolCallCohere, ActionArrayParsesThroughTheChatmlParser) {
    std::atomic<int> next_id{0};
    const std::string text =
        "<tool_call>[\n    {\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", \"parameters\": "
        "{\"city\": \"Paris\", \"days\": 3}},\n    {\"tool_call_id\": \"1\", \"tool_name\": \"ls\", "
        "\"parameters\": {}}\n]</tool_call>";
    auto [content, calls] = parse_tool_calls_chatml(text, next_id);
    EXPECT_EQ(content, "");
    ASSERT_EQ(calls.size(), 2u);
    EXPECT_EQ(calls[0].name, "get_weather");
    EXPECT_EQ(json::parse(calls[0].arguments)["days"], 3);
    EXPECT_EQ(calls[1].name, "ls");
    EXPECT_EQ(calls[1].arguments, "{}");
    EXPECT_NE(calls[0].id, calls[1].id);

    std::vector<ParsedToolCall> out;
    EXPECT_FALSE(parse_cohere_action_calls("[]", out));
    EXPECT_FALSE(parse_cohere_action_calls("[{\"name\": \"f\"}]", out));  // ChatML shape, not Cohere
    EXPECT_TRUE(out.empty());
}

// B-179 T-5: the one tool_choice parser. Every collector, predicate and the template string read it.
TEST(ToolChoiceParse, EveryShapeHasOneKind) {
    using K = ToolChoice::Kind;
    struct Case {
        json in;
        K kind;
        const char* name;
        const char* tpl;
    };
    const Case cases[] = {
        {json(nullptr), K::kAuto, "", "auto"},
        {json("auto"), K::kAuto, "", "auto"},
        {json("none"), K::kNone, "", "none"},
        {json("required"), K::kRequired, "", "required"},
        {json("bogus"), K::kAuto, "", "auto"},
        {named_choice("get_weather"), K::kNamed, "get_weather", "auto"},
        {json{{"type", "function"}, {"function", json::object()}}, K::kAuto, "", "auto"},
        {json{{"type", "function"}, {"function", {{"name", ""}}}}, K::kAuto, "", "auto"},
        {json{{"type", "function"}, {"function", {{"name", 7}}}}, K::kAuto, "", "auto"},
        {json{{"type", "function"}, {"function", "get_weather"}}, K::kAuto, "", "auto"},
    };
    for (const Case& c : cases) {
        const ToolChoice tc = parse_tool_choice(c.in);
        EXPECT_EQ(tc.kind, c.kind) << c.in.dump();
        EXPECT_EQ(tc.name, c.name) << c.in.dump();
        EXPECT_STREQ(tc.template_value(), c.tpl) << c.in.dump();
        EXPECT_EQ(tc.forces(), c.kind == K::kRequired || c.kind == K::kNamed) << c.in.dump();
    }
}
