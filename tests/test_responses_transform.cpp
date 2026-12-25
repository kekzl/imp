// /v1/responses <-> chat-completions transforms (tools/imp-server/responses.{h,cpp}).
// Oracle: hand-written request/response pairs per the published OpenAI Responses API shapes
// (Agents SDK, Codex CLI), no imp-vs-imp.

#include <gtest/gtest.h>
#include "responses.h"
#include "spec_usage_keys.h"
#include <string>

#include <stdexcept>

using imp_server::responses::json;
using imp_server::responses::openai_to_responses_response;
using imp_server::responses::responses_to_openai_body;
using imp_server::responses::tool_call_item;
using imp_server::responses::tool_kinds;

// ---------------------------------------------------------------------------
// Request transform
// ---------------------------------------------------------------------------

TEST(ResponsesTransform, StringInputBecomesUserMessage) {
    json body = {{"model", "m"}, {"input", "hello"}, {"instructions", "be brief"}};
    json oai = responses_to_openai_body(body);
    ASSERT_EQ(oai["messages"].size(), 2u);
    EXPECT_EQ(oai["messages"][0]["role"], "system");
    EXPECT_EQ(oai["messages"][0]["content"], "be brief");
    EXPECT_EQ(oai["messages"][1]["role"], "user");
    EXPECT_EQ(oai["messages"][1]["content"], "hello");
    EXPECT_EQ(oai["model"], "m");
}

TEST(ResponsesTransform, ItemArrayWithToolRoundTrip) {
    // The Agents SDK transcript shape: message items (content parts),
    // a replayed function_call + its function_call_output, a reasoning item.
    json body = {
        {"model", "m"},
        {"input",
         json::array(
             {{{"role", "user"},
               {"content", json::array({{{"type", "input_text"}, {"text", "weather?"}}})}},
              {{"type", "reasoning"}, {"id", "rs_1"}, {"summary", json::array()}},
              {{"type", "function_call"},
               {"call_id", "call_1"},
               {"name", "get_weather"},
               {"arguments", "{\"city\":\"Paris\"}"}},
              {{"type", "function_call_output"}, {"call_id", "call_1"}, {"output", "sunny"}}})}};
    json oai = responses_to_openai_body(body);
    ASSERT_EQ(oai["messages"].size(), 3u);  // reasoning skipped
    EXPECT_EQ(oai["messages"][0]["role"], "user");
    EXPECT_EQ(oai["messages"][0]["content"], "weather?");
    EXPECT_EQ(oai["messages"][1]["role"], "assistant");
    ASSERT_TRUE(oai["messages"][1].contains("tool_calls"));
    EXPECT_EQ(oai["messages"][1]["tool_calls"][0]["id"], "call_1");
    EXPECT_EQ(oai["messages"][1]["tool_calls"][0]["function"]["name"], "get_weather");
    EXPECT_EQ(oai["messages"][2]["role"], "tool");
    EXPECT_EQ(oai["messages"][2]["tool_call_id"], "call_1");
    EXPECT_EQ(oai["messages"][2]["content"], "sunny");
}

// A tool output of content parts is its text, not the JSON of the list; pictures follow as a user turn.
TEST(ResponsesTransform, ToolOutputPartsBecomeTextAndImages) {
    const auto messages = [](json output) {
        return responses_to_openai_body(
            {{"model", "m"},
             {"input",
              json::array({{{"type", "function_call"}, {"call_id", "c"}, {"name", "f"}, {"arguments", "{}"}},
                           {{"type", "function_call_output"},
                            {"call_id", "c"},
                            {"output", std::move(output)}}})}})["messages"];
    };
    const json text = messages(json::array({{{"type", "input_text"}, {"text", "sunny"}}}));
    ASSERT_EQ(text.size(), 2u);
    EXPECT_EQ(text[1]["content"], "sunny");

    const json shot = messages(
        json::array({{{"type", "input_text"}, {"text", "shot"}},
                     {{"type", "input_image"}, {"image_url", "data:image/png;base64,QQ"}}}));
    ASSERT_EQ(shot.size(), 3u) << shot.dump();
    EXPECT_EQ(shot[1]["content"], "shot\n[1 image(s) from this tool result follow in the next user message]");
    EXPECT_EQ(shot[2]["role"], "user");
    EXPECT_EQ(shot[2]["content"][0]["image_url"]["url"], "data:image/png;base64,QQ");

    // A list of the client's own is still passed on as it is.
    EXPECT_EQ(messages(json::array({1, 2}))[1]["content"], "[1,2]");
}

TEST(ResponsesTransform, FlatToolsBecomeNested) {
    json body = {{"model", "m"},
                 {"input", "x"},
                 {"tools", json::array({{{"type", "function"},
                                         {"name", "f"},
                                         {"description", "d"},
                                         {"parameters", {{"type", "object"}}},
                                         {"strict", true}}})},
                 {"tool_choice", json{{"type", "function"}, {"name", "f"}}}};
    json oai = responses_to_openai_body(body);
    ASSERT_EQ(oai["tools"].size(), 1u);
    EXPECT_EQ(oai["tools"][0]["type"], "function");
    EXPECT_EQ(oai["tools"][0]["function"]["name"], "f");
    EXPECT_EQ(oai["tools"][0]["function"]["description"], "d");
    EXPECT_EQ(oai["tools"][0]["function"]["strict"], true);
    EXPECT_EQ(oai["tool_choice"]["function"]["name"], "f");
}

TEST(ResponsesTransform, TextFormatAndKnobs) {
    json body = {
        {"model", "m"},
        {"input", "x"},
        {"max_output_tokens", 321},
        {"temperature", 0.3},
        {"reasoning", {{"effort", "low"}}},
        {"priority", 3},
        {"speculative", false},
        {"text",
         {{"format",
           {{"type", "json_schema"}, {"name", "out"}, {"schema", {{"type", "object"}}}, {"strict", true}}}}}};
    json oai = responses_to_openai_body(body);
    EXPECT_EQ(oai["max_tokens"], 321);
    EXPECT_DOUBLE_EQ(oai["temperature"].get<double>(), 0.3);
    EXPECT_DOUBLE_EQ(oai["think_budget"].get<double>(), 0.25);
    // Both imp extensions reach the chat body (C-9: `speculative` used to be
    // dropped while `priority` was bridged).
    EXPECT_EQ(oai["priority"], 3);
    EXPECT_EQ(oai["speculative"], false);
    EXPECT_EQ(oai["response_format"]["type"], "json_schema");
    EXPECT_EQ(oai["response_format"]["json_schema"]["name"], "out");
    EXPECT_EQ(oai["response_format"]["json_schema"]["strict"], true);
}

// regex/grammar are imp's own response_format extensions, working on /v1/chat/completions
// but dropped by this transform, so the same request was constrained on one endpoint and free
// text on the other at 200. Measured: {"type":"nonsense_value"} was 400 on chat, 503 on
// responses - the chat parser's own check never saw the dropped field.
TEST(ResponsesTransform, RegexAndGrammarFormatsReachTheChatBody) {
    json rx = responses_to_openai_body(
        json{{"model", "m"}, {"input", "x"}, {"text", {{"format", {{"type", "regex"}, {"regex", "a+"}}}}}});
    ASSERT_TRUE(rx.contains("response_format")) << "regex was dropped, so nothing constrained the reply";
    EXPECT_EQ(rx["response_format"]["type"], "regex");
    EXPECT_EQ(rx["response_format"]["regex"], "a+");

    json gr = responses_to_openai_body(
        json{{"model", "m"},
             {"input", "x"},
             {"text", {{"format", {{"type", "grammar"}, {"grammar", "root ::= \"a\""}}}}}});
    ASSERT_TRUE(gr.contains("response_format"));
    EXPECT_EQ(gr["response_format"]["type"], "grammar");
    EXPECT_EQ(gr["response_format"]["grammar"], "root ::= \"a\"");
}

// "text" and an absent format both mean unconstrained, which chat/completions
// expresses by having no response_format at all. Refusing here would break the
// SDKs that always send the field.
TEST(ResponsesTransform, PlainTextFormatWritesNoResponseFormat) {
    json oai = responses_to_openai_body(
        json{{"model", "m"}, {"input", "x"}, {"text", {{"format", {{"type", "text"}}}}}});
    EXPECT_FALSE(oai.contains("response_format"));
    json bare = responses_to_openai_body(json{{"model", "m"}, {"input", "x"}});
    EXPECT_FALSE(bare.contains("response_format"));
}

TEST(ResponsesTransform, UnknownTextFormatIsRefused) {
    EXPECT_THROW(responses_to_openai_body(json{{"model", "m"},
                                               {"input", "x"},
                                               {"text", {{"format", {{"type", "nonsense_value"}}}}}}),
                 std::invalid_argument);
}

// A tool_choice object the transform can't map wrote nothing, so the chat parser defaulted
// to "auto": a caller demanding a call ({"type":"allowed_tools","mode":"required"}, the
// Agents SDK shape) got a fluent 200 with no call; validate_tool_choice runs on the
// already-transformed body, so it never saw the field.
TEST(ResponsesTransform, UnmappableToolChoiceIsRefused) {
    auto with = [](const json& tc) {
        return json{{"model", "m"},
                    {"input", "x"},
                    {"tools", json::array({{{"type", "function"}, {"name", "f"}}})},
                    {"tool_choice", tc}};
    };
    for (const char* t : {"allowed_tools", "mcp", "custom", "file_search", "nonsense_value"})
        EXPECT_THROW(responses_to_openai_body(with(json{{"type", t}})), std::invalid_argument) << t;

    // The two shapes that do map must keep working.
    EXPECT_EQ(responses_to_openai_body(with(json("required")))["tool_choice"], "required");
    EXPECT_EQ(responses_to_openai_body(
                  with(json{{"type", "function"}, {"name", "f"}}))["tool_choice"]["function"]["name"],
              "f");
}

// #2206: the handler resolves both fields; an unresolved previous_response_id is a handler bug.
TEST(ResponsesTransform, StatefulFieldsAreTheHandlers) {
    EXPECT_THROW(
        responses_to_openai_body(json{{"input", "x"}, {"previous_response_id", "resp_1"}}),
        std::invalid_argument);
    EXPECT_NO_THROW(responses_to_openai_body(json{{"input", "x"}, {"store", true}}));
    EXPECT_NO_THROW(responses_to_openai_body(json{{"input", "x"}, {"store", false}}));
}

TEST(ResponsesTransform, UnsupportedInputPartsRejected) {
    auto with_part = [](json part) {
        return json{{"input", json::array({{{"role", "user"}, {"content", json::array({part})}}})}};
    };
    EXPECT_THROW(responses_to_openai_body(with_part({{"type", "input_file"}, {"file_id", "f"}})),
                 std::invalid_argument);
    EXPECT_THROW(responses_to_openai_body(with_part({{"type", "input_image"}, {"file_id", "f"}})),
                 std::invalid_argument)
        << "file_id needs a file store";
    EXPECT_THROW(responses_to_openai_body(with_part({{"type", "input_image"}, {"image_url", ""}})),
                 std::invalid_argument);
}

// Codex sends a pasted image as input_image with a data: URI next to the text (#2831).
TEST(ResponsesTransform, InputImageBecomesChatImageUrlPart) {
    json body = {
        {"input", json::array({{{"role", "user"},
                                {"content", json::array({{{"type", "input_text"}, {"text", "what is this?"}},
                                                         {{"type", "input_image"},
                                                          {"image_url", "data:image/png;base64,AAAA"},
                                                          {"detail", "high"}}})}}})}};
    json oai = responses_to_openai_body(body);
    ASSERT_EQ(oai["messages"].size(), 1u);
    const json want = json::array(
        {{{"type", "text"}, {"text", "what is this?"}},
         {{"type", "image_url"},
          {"image_url", {{"url", "data:image/png;base64,AAAA"}, {"detail", "high"}}}}});
    EXPECT_EQ(oai["messages"][0]["content"], want);
}

// Codex 0.163.0: two developer items (base instructions, sandbox permissions) before the user turns.
// Qwen templates drop every system message past index 0, so they become one leading system message.
TEST(ResponsesTransform, SystemAndDeveloperItemsBecomeOneLeadingSystemMessage) {
    json body = {{"instructions", "I"},
                 {"input",
                  json::array({{{"role", "developer"},
                                {"content", json::array({{{"type", "input_text"}, {"text", "base"}}})}},
                               {{"role", "developer"}, {"content", "perms"}},
                               {{"role", "user"}, {"content", "env"}},
                               {{"role", "system"}, {"content", "late"}},
                               {{"role", "user"}, {"content", "task"}}})}};
    json m = responses_to_openai_body(body)["messages"];
    ASSERT_EQ(m.size(), 3u);
    EXPECT_EQ(m[0], (json{{"role", "system"}, {"content", "I\n\nbase\n\nperms\n\nlate"}}));
    EXPECT_EQ(m[1]["content"], "env");
    EXPECT_EQ(m[2]["content"], "task");
}

TEST(ResponsesTransform, TextOnlyPartsStayOneString) {
    json body = {
        {"input", json::array({{{"role", "user"},
                                {"content", json::array({{{"type", "input_text"}, {"text", "a"}},
                                                         {{"type", "input_text"}, {"text", "b"}}})}}})}};
    EXPECT_EQ(responses_to_openai_body(body)["messages"][0]["content"], "ab");
}

// ---------------------------------------------------------------------------
// Response transform
// ---------------------------------------------------------------------------

static json make_oai(const char* content, json tool_calls = nullptr,
                     const char* reasoning = nullptr, const char* finish = "stop") {
    json msg = {{"role", "assistant"}};
    if (content)
        msg["content"] = content;
    if (!tool_calls.is_null())
        msg["tool_calls"] = tool_calls;
    if (reasoning)
        msg["reasoning_content"] = reasoning;
    return {{"id", "chatcmpl-1"},
            {"object", "chat.completion"},
            {"created", 123},
            {"model", "m"},
            {"choices", json::array({{{"index", 0}, {"message", msg}, {"finish_reason", finish}}})},
            {"usage",
             {{"prompt_tokens", 10},
              {"completion_tokens", 5},
              {"total_tokens", 15},
              {"prompt_tokens_details", {{"cached_tokens", 4}}}}}};
}

// C-6: the per-request speculation counters ride from the chat usage into
// output_tokens_details under the same vendor-prefixed keys.
TEST(ResponsesTransform, SpecCountersPassThrough) {
    json oai = make_oai("hi");
    oai["usage"]["completion_tokens_details"] = {
        {"reasoning_tokens", 2}, {"imp_spec_drafted", 40}, {"imp_spec_accepted", 31}, {"imp_spec_verify_steps", 5}};
    json out = openai_to_responses_response(oai, "m", "resp_s");
    const json& d = out["usage"]["output_tokens_details"];
    EXPECT_EQ(d["reasoning_tokens"], 2);
    EXPECT_EQ(d["imp_spec_drafted"], 40);
    EXPECT_EQ(d["imp_spec_accepted"], 31);
    EXPECT_EQ(d["imp_spec_verify_steps"], 5);
    // Absent upstream stays absent downstream.
    json plain = openai_to_responses_response(make_oai("hi"), "m", "resp_p");
    EXPECT_FALSE(plain["usage"]["output_tokens_details"].contains("imp_spec_drafted"));
}

// Every key, from the shared table: this shim carried the same hand-copied
// three-name list as the Anthropic one, and dropped imp_spec_emitted and the
// decline reason for as long as they existed.
TEST(ResponsesTransform, EverySpecUsageKeyPassesThrough) {
    json oai = make_oai("hi");
    oai["usage"]["completion_tokens_details"] = {{"reasoning_tokens", 2}};
    for (const char* k : imp_server::kSpecUsageKeys)
        oai["usage"]["completion_tokens_details"][k] = "sentinel";
    json out = openai_to_responses_response(oai, "m", "resp_all");
    const json& d = out["usage"]["output_tokens_details"];
    EXPECT_EQ(d["reasoning_tokens"], 2) << "the spec keys must not displace the block's own field";
    for (const char* k : imp_server::kSpecUsageKeys)
        EXPECT_EQ(d.value(k, std::string("MISSING")), "sentinel")
            << k << " was dropped by the Responses transform";
}

TEST(ResponsesTransform, DeclineReachesOutputTokensDetails) {
    json oai = make_oai("hi");
    oai["usage"]["completion_tokens_details"] = {
        {"imp_spec_drafted", 0}, {"imp_spec_emitted", 0}, {"imp_spec_declined", "no_mtp_head"}};
    json out = openai_to_responses_response(oai, "m", "resp_d");
    EXPECT_EQ(out["usage"]["output_tokens_details"].value("imp_spec_declined", std::string()),
              "no_mtp_head");
}

TEST(ResponsesTransform, TextResponse) {
    json out = openai_to_responses_response(make_oai("hi there"), "m", "resp_x");
    EXPECT_EQ(out["id"], "resp_x");
    EXPECT_EQ(out["object"], "response");
    EXPECT_EQ(out["status"], "completed");
    ASSERT_EQ(out["output"].size(), 1u);
    const json& item = out["output"][0];
    EXPECT_EQ(item["type"], "message");
    EXPECT_EQ(item["role"], "assistant");
    EXPECT_EQ(item["content"][0]["type"], "output_text");
    EXPECT_EQ(item["content"][0]["text"], "hi there");
    EXPECT_EQ(out["usage"]["input_tokens"], 10);
    EXPECT_EQ(out["usage"]["output_tokens"], 5);
    EXPECT_EQ(out["usage"]["input_tokens_details"]["cached_tokens"], 4);
}

TEST(ResponsesTransform, ToolCallAndReasoningItems) {
    json tcs = json::array({{{"id", "call_9"},
                             {"type", "function"},
                             {"function", {{"name", "f"}, {"arguments", "{\"a\":1}"}}}}});
    json out = openai_to_responses_response(make_oai(nullptr, tcs, "thinking...", "tool_calls"),
                                            "m", "resp_y");
    ASSERT_EQ(out["output"].size(), 2u);
    EXPECT_EQ(out["output"][0]["type"], "reasoning");
    EXPECT_EQ(out["output"][0]["summary"][0]["text"], "thinking...");
    const json& fc = out["output"][1];
    EXPECT_EQ(fc["type"], "function_call");
    EXPECT_EQ(fc["call_id"], "call_9");
    EXPECT_EQ(fc["name"], "f");
    EXPECT_EQ(fc["arguments"], "{\"a\":1}");
    EXPECT_EQ(out["status"], "completed");
}

TEST(ResponsesTransform, LengthFinishBecomesIncomplete) {
    json out = openai_to_responses_response(make_oai("partial", nullptr, nullptr, "length"), "m",
                                            "resp_z");
    EXPECT_EQ(out["status"], "incomplete");
    EXPECT_EQ(out["incomplete_details"]["reason"], "max_output_tokens");
}

// Context lost to StreamingLLM eviction must survive the transform: a /v1/responses caller
// is as entitled to know its context was truncated as a chat-completions caller. Field
// absence IS the signal (present only when eviction happened).
TEST(ResponsesTransform, EvictedTokensForwarded) {
    json oai = make_oai("hi");
    oai["usage"]["prompt_tokens_details"]["evicted_tokens"] = 384;
    json out = openai_to_responses_response(oai, "m", "resp_e");
    EXPECT_EQ(out["usage"]["input_tokens_details"]["evicted_tokens"], 384);
    EXPECT_EQ(out["usage"]["input_tokens_details"]["cached_tokens"], 4);
}

TEST(ResponsesTransform, NoEvictionMeansNoKey) {
    json out = openai_to_responses_response(make_oai("hi"), "m", "resp_n");
    EXPECT_FALSE(out["usage"]["input_tokens_details"].contains("evicted_tokens"));
    // A zero must not be forwarded as a key either — "0 evicted" and "never
    // evicted" would then be indistinguishable from "the field exists".
    json oai0 = make_oai("hi");
    oai0["usage"]["prompt_tokens_details"]["evicted_tokens"] = 0;
    json out0 = openai_to_responses_response(oai0, "m", "resp_z");
    EXPECT_FALSE(out0["usage"]["input_tokens_details"].contains("evicted_tokens"));
}

// ---------------------------------------------------------------------------
// Codex CLI tool shapes (#2807), captured from codex 0.163.0 requests
// ---------------------------------------------------------------------------

namespace {

json codex_tools() {
    return json::array(
        {{{"type", "function"},
          {"name", "exec_command"},
          {"description", "Runs a command"},
          {"strict", false},
          {"parameters", {{"type", "object"}, {"properties", {{"cmd", {{"type", "string"}}}}}}}},
         {{"type", "custom"},
          {"name", "apply_patch"},
          {"description", "Use the `apply_patch` tool to edit files."},
          {"format",
           {{"type", "grammar"}, {"syntax", "lark"}, {"definition", "start: begin_patch hunk+ end_patch"}}}},
         {{"type", "namespace"},
          {"name", "multi_agent_v1"},
          {"description", "Tools in the multi_agent_v1 namespace."},
          {"tools", json::array({{{"type", "function"},
                                  {"name", "spawn_agent"},
                                  {"description", "Spawns an agent"},
                                  {"strict", false},
                                  {"parameters", {{"type", "object"}}}}})}},
         {{"type", "tool_search"}, {"execution", "client"}, {"description", "Tool discovery"}},
         {{"type", "web_search"}, {"external_web_access", false}}});
}

}  // namespace

TEST(ResponsesTransform, CodexToolsBecomeChatFunctions) {
    json oai = responses_to_openai_body(json{{"model", "m"}, {"input", "x"}, {"tools", codex_tools()}});
    ASSERT_EQ(oai["tools"].size(), 4u) << oai["tools"].dump();
    EXPECT_EQ(oai["tools"][3]["function"]["name"], "tool_search");  // web_search dropped
    EXPECT_EQ(oai["tools"][0]["function"]["name"], "exec_command");
    EXPECT_EQ(oai["tools"][0]["function"]["strict"], false);
    const json& patch = oai["tools"][1]["function"];
    EXPECT_EQ(patch["name"], "apply_patch");
    EXPECT_EQ(patch["parameters"]["required"], json::array({"input"}));
    EXPECT_EQ(patch["parameters"]["properties"]["input"]["type"], "string");
    const std::string desc = patch["parameters"]["properties"]["input"]["description"];
    EXPECT_NE(desc.find("lark"), std::string::npos) << desc;
    EXPECT_NE(desc.find("start: begin_patch hunk+ end_patch"), std::string::npos) << desc;
    EXPECT_EQ(oai["tools"][2]["function"]["name"], "spawn_agent");  // namespace flattened
}

TEST(ResponsesTransform, OnlyHostedToolsLeaveNoToolsField) {
    json oai = responses_to_openai_body(
        json{{"model", "m"}, {"input", "x"}, {"tools", json::array({{{"type", "web_search"}}})}});
    EXPECT_FALSE(oai.contains("tools"));
}

// tools: [1] was a json type_error the handler turned into a 400 naming "tools[0]"; skipping it
// silently sent the request on to the model (503 on the model-less CI lane).
TEST(ResponsesTransform, NonObjectToolEntryIsRefused) {
    EXPECT_THROW(responses_to_openai_body(json{{"model", "m"}, {"input", "x"}, {"tools", json::array({1})}}),
                 std::invalid_argument);
}

TEST(ResponsesTransform, UnknownToolTypeIsStillRefused) {
    for (const char* t : {"computer", "nonsense_value"})
        EXPECT_THROW(responses_to_openai_body(json{{"model", "m"},
                                                   {"input", "x"},
                                                   {"tools", json::array({{{"type", t}, {"name", "f"}}})}}),
                     std::invalid_argument)
            << t;
}

// #3056. Item shapes captured from codex 0.166.0: it runs tool_search_call, answers with
// tool_search_output, keeps the found tools out of `tools`.
TEST(ResponsesTransform, LocalShellIsAShellFunctionAndComesBackAsItsItem) {
    const json body = {{"model", "m"}, {"input", "x"}, {"tools", json::array({{{"type", "local_shell"}}})}};
    const json oai = responses_to_openai_body(body);
    ASSERT_EQ(oai["tools"].size(), 1u);
    EXPECT_EQ(oai["tools"][0]["function"]["name"], "shell");
    EXPECT_EQ(oai["tools"][0]["function"]["parameters"]["required"], json::array({"command"}));

    const auto kinds = tool_kinds(body);
    const json item = tool_call_item(kinds, "fc_1", "call_1", "shell",
                                     R"({"command":["ls","-l"],"workdir":"/w","timeout_ms":500})",
                                     "completed");
    EXPECT_EQ(item["type"], "local_shell_call");
    EXPECT_FALSE(item.contains("name"));
    EXPECT_EQ(item["call_id"], "call_1");
    EXPECT_EQ(item["action"]["type"], "exec");
    EXPECT_EQ(item["action"]["command"], json::array({"ls", "-l"}));
    EXPECT_EQ(item["action"]["working_directory"], "/w");
    EXPECT_EQ(item["action"]["timeout_ms"], 500);
    const json bare = tool_call_item(kinds, "fc_2", "call_2", "shell", R"({"command":"ls | wc"})",
                                     "completed");
    EXPECT_EQ(bare["action"]["command"], json::array({"bash", "-lc", "ls | wc"}));
    // Measured on Qwen3.8-Flash-Next-NVFP4: the XML call layout sends the array as text.
    const json text = tool_call_item(kinds, "fc_4", "call_4", "shell", R"({"command":"[\"ls\", \"/etc\"]"})",
                                     "completed");
    EXPECT_EQ(text["action"]["command"], json::array({"ls", "/etc"}));
    // A plain function named shell stays one when the client did not offer local_shell.
    EXPECT_EQ(tool_call_item({}, "fc_3", "call_3", "shell", "{}", "completed")["type"], "function_call");
}

TEST(ResponsesTransform, LocalShellItemsReplayAsOneCallAndItsOutput) {
    const json input = json::array(
        {{{"role", "user"}, {"content", "go"}},
         {{"type", "local_shell_call"},
          {"call_id", "c1"},
          {"action",
           {{"type", "exec"},
            {"command", json::array({"ls"})},
            {"working_directory", "/w"},
            {"timeout_ms", 500}}}},
         {{"type", "local_shell_call_output"}, {"id", "c1"}, {"output", "a.txt"}}});
    const json m = responses_to_openai_body(json{{"model", "m"}, {"input", input}})["messages"];
    ASSERT_EQ(m.size(), 3u) << m.dump();
    const json& fn = m[1]["tool_calls"][0]["function"];
    EXPECT_EQ(fn["name"], "shell");
    EXPECT_EQ(json::parse(fn["arguments"].get<std::string>()),
              (json{{"command", json::array({"ls"})}, {"workdir", "/w"}, {"timeout_ms", 500}}));
    EXPECT_EQ(m[2]["role"], "tool");
    EXPECT_EQ(m[2]["tool_call_id"], "c1");
    EXPECT_EQ(m[2]["content"], "a.txt");
}

TEST(ResponsesTransform, ClientToolSearchReachesTheModelHostedOneDoesNot) {
    const json search = {{"type", "tool_search"},
                         {"execution", "client"},
                         {"description", "Tool discovery"},
                         {"parameters", {{"type", "object"}, {"required", json::array({"query"})}}}};
    const json client = {{"model", "m"}, {"input", "x"}, {"tools", json::array({search})}};
    const json oai = responses_to_openai_body(client);
    ASSERT_EQ(oai["tools"].size(), 1u);
    EXPECT_EQ(oai["tools"][0]["function"]["name"], "tool_search");
    EXPECT_EQ(oai["tools"][0]["function"]["description"], "Tool discovery");

    const json item = tool_call_item(tool_kinds(client), "fc_1", "call_1", "tool_search",
                                     R"({"query":"ls","limit":8})", "completed");
    EXPECT_EQ(item["type"], "tool_search_call");
    EXPECT_EQ(item["execution"], "client");
    EXPECT_EQ(item["arguments"], (json{{"query", "ls"}, {"limit", 8}}));

    EXPECT_FALSE(
        responses_to_openai_body(
            json{{"model", "m"}, {"input", "x"}, {"tools", json::array({{{"type", "tool_search"}}})}})
            .contains("tools"));
}

TEST(ResponsesTransform, SearchedToolsJoinTheToolListOnce) {
    const json found = json::array({{{"type", "namespace"},
                                     {"name", "mcp__agentscape_terminal"},
                                     {"tools", json::array({{{"type", "function"},
                                                             {"name", "execute_command"},
                                                             {"defer_loading", true},
                                                             {"parameters", {{"type", "object"}}}}})}}});
    const json call = {{"type", "tool_search_call"},
                       {"call_id", "s1"},
                       {"execution", "client"},
                       {"arguments", {{"query", "terminal"}}}};
    const json output = {{"type", "tool_search_output"}, {"call_id", "s1"}, {"tools", found}};
    const json body = {{"model", "m"},
                       {"input",
                        json::array({{{"role", "user"}, {"content", "go"}}, call, output, call, output})},
                       {"tools", json::array({{{"type", "tool_search"}, {"execution", "client"}}})}};
    const json oai = responses_to_openai_body(body);
    ASSERT_EQ(oai["tools"].size(), 2u) << oai["tools"].dump();
    EXPECT_EQ(oai["tools"][1]["function"]["name"], "execute_command");
    const json& m = oai["messages"];
    EXPECT_EQ(m[1]["tool_calls"][0]["function"]["name"], "tool_search");
    EXPECT_EQ(json::parse(m[1]["tool_calls"][0]["function"]["arguments"].get<std::string>()),
              (json{{"query", "terminal"}}));
    EXPECT_NE(m[2]["content"].get<std::string>().find("execute_command"), std::string::npos) << m[2].dump();
    // The call the model makes next routes back into its namespace.
    const json item = tool_call_item(tool_kinds(body), "fc_1", "c", "execute_command", "{}", "completed");
    EXPECT_EQ(item["namespace"], "mcp__agentscape_terminal");
}

TEST(ResponsesTransform, QualifiedToolNamesRouteToTheirNamespace) {
    const auto kinds = tool_kinds(
        json{{"tools",
              json::array({{{"type", "namespace"},
                            {"name", "mcp__agentscape_terminal"},
                            {"tools", json::array({{{"type", "function"}, {"name", "execute_command"}}})}},
                           {{"type", "namespace"},
                            {"name", "multi_agent_v1"},
                            {"tools", json::array({{{"type", "custom"}, {"name", "spawn_agent"}}})}}})}});
    for (const char* spelled : {"mcp__agentscape_terminal__execute_command",
                                "mcp__agentscape-terminal__execute_command", "execute_command"}) {
        const json item = tool_call_item(kinds, "fc", "c", spelled, "{}", "completed");
        EXPECT_EQ(item["type"], "function_call") << spelled;
        EXPECT_EQ(item["name"], "execute_command") << spelled;
        EXPECT_EQ(item["namespace"], "mcp__agentscape_terminal") << spelled;
    }
    const json agent = tool_call_item(kinds, "fc", "c", "multi_agent_v1_spawn_agent", R"({"input":"x"})",
                                      "completed");
    EXPECT_EQ(agent["type"], "custom_tool_call");
    EXPECT_EQ(agent["name"], "spawn_agent");
    EXPECT_EQ(agent["namespace"], "multi_agent_v1");
    // An invented name is the model's: left for the client to refuse.
    const json invented = tool_call_item(kinds, "fc", "c", "exec", "{}", "completed");
    EXPECT_EQ(invented["name"], "exec");
    EXPECT_FALSE(invented.contains("namespace"));
}

// #2807: Codex replays one response as separate items (preamble message, calls). Two assistant turns
// rendered "<preamble><|im_end|>", and Qwen3.8-Flash-Next ended 15 of 40 replies after a preamble.
TEST(ResponsesTransform, PreambleAndCallsOfOneResponseAreOneAssistantTurn) {
    json body = {
        {"model", "m"},
        {"input",
         json::array(
             {{{"role", "user"}, {"content", "add tests"}},
              {{"type", "message"},
               {"role", "assistant"},
               {"content", json::array({{{"type", "output_text"}, {"text", "I'll add the tests."}}})}},
              {{"type", "reasoning"}, {"id", "rs_1"}, {"summary", json::array()}},
              {{"type", "function_call"}, {"call_id", "c1"}, {"name", "sh"}, {"arguments", "{}"}},
              {{"type", "custom_tool_call"}, {"call_id", "c2"}, {"name", "apply_patch"}, {"input", "p"}},
              {{"type", "function_call_output"}, {"call_id", "c1"}, {"output", "ok"}},
              {{"type", "custom_tool_call_output"}, {"call_id", "c2"}, {"output", "done"}},
              {{"type", "function_call"}, {"call_id", "c3"}, {"name", "sh"}, {"arguments", "{}"}}})}};
    json oai = responses_to_openai_body(body);
    ASSERT_EQ(oai["messages"].size(), 5u) << oai["messages"].dump();
    const json& turn = oai["messages"][1];
    EXPECT_EQ(turn["role"], "assistant");
    EXPECT_EQ(turn["content"], "I'll add the tests.");
    ASSERT_EQ(turn["tool_calls"].size(), 2u);
    EXPECT_EQ(turn["tool_calls"][0]["id"], "c1");
    EXPECT_EQ(turn["tool_calls"][1]["id"], "c2");
    EXPECT_EQ(oai["messages"][2]["role"], "tool");
    EXPECT_EQ(oai["messages"][3]["role"], "tool");
    // A call after tool output starts the next turn.
    EXPECT_EQ(oai["messages"][4]["tool_calls"][0]["id"], "c3");
}

TEST(ResponsesTransform, CustomToolCallReplaysAsChatToolCall) {
    json body = {{"model", "m"},
                 {"input",
                  json::array(
                      {{{"type", "custom_tool_call"},
                        {"call_id", "call_1"},
                        {"name", "apply_patch"},
                        {"input", "*** Begin Patch\n*** End Patch"}},
                       {{"type", "custom_tool_call_output"}, {"call_id", "call_1"}, {"output", "Done"}}})}};
    json oai = responses_to_openai_body(body);
    ASSERT_EQ(oai["messages"].size(), 2u);
    const json& tc = oai["messages"][0]["tool_calls"][0];
    EXPECT_EQ(tc["id"], "call_1");
    EXPECT_EQ(tc["function"]["name"], "apply_patch");
    EXPECT_EQ(json::parse(tc["function"]["arguments"].get<std::string>())["input"],
              "*** Begin Patch\n*** End Patch");
    EXPECT_EQ(oai["messages"][1]["role"], "tool");
    EXPECT_EQ(oai["messages"][1]["tool_call_id"], "call_1");
    EXPECT_EQ(oai["messages"][1]["content"], "Done");
}

TEST(ResponsesTransform, CustomAndNamespacedCallsKeepTheirShape) {
    const auto kinds = imp_server::responses::tool_kinds(json{{"tools", codex_tools()}});
    json tcs = json::array(
        {{{"id", "call_p"},
          {"type", "function"},
          {"function", {{"name", "apply_patch"}, {"arguments", json{{"input", "*** Begin Patch"}}.dump()}}}},
         {{"id", "call_s"},
          {"type", "function"},
          {"function", {{"name", "spawn_agent"}, {"arguments", "{}"}}}},
         {{"id", "call_e"},
          {"type", "function"},
          {"function", {{"name", "exec_command"}, {"arguments", "{\"cmd\":\"ls\"}"}}}}});
    json oai = {
        {"choices",
         json::array({{{"index", 0},
                       {"finish_reason", "tool_calls"},
                       {"message", {{"role", "assistant"}, {"content", nullptr}, {"tool_calls", tcs}}}}})}};
    json out = openai_to_responses_response(oai, "m", "resp_c", kinds);
    ASSERT_EQ(out["output"].size(), 3u) << out["output"].dump();
    EXPECT_EQ(out["output"][0]["type"], "custom_tool_call");
    EXPECT_EQ(out["output"][0]["input"], "*** Begin Patch");
    EXPECT_FALSE(out["output"][0].contains("arguments"));
    EXPECT_EQ(out["output"][1]["type"], "function_call");
    EXPECT_EQ(out["output"][1]["namespace"], "multi_agent_v1");
    EXPECT_EQ(out["output"][2]["type"], "function_call");
    EXPECT_EQ(out["output"][2]["arguments"], "{\"cmd\":\"ls\"}");
    EXPECT_FALSE(out["output"][2].contains("namespace"));
}

TEST(ResponsesTransform, CustomInputWithoutWrapperPassesThrough) {
    EXPECT_EQ(imp_server::responses::custom_tool_input("*** Begin Patch"), "*** Begin Patch");
    EXPECT_EQ(imp_server::responses::custom_tool_input("{\"other\":1}"), "{\"other\":1}");
    EXPECT_EQ(imp_server::responses::custom_tool_input("{\"input\":\"a\\nb\"}"), "a\nb");
}

// reasoning.effort "xhigh" set nothing (server default 0.5 ran); an unknown value was dropped too.
TEST(ResponsesTransform, ReasoningEffortXhighAndUnknownValues) {
    auto with = [](const char* e) { return json{{"input", "hi"}, {"reasoning", {{"effort", e}}}}; };
    EXPECT_DOUBLE_EQ(responses_to_openai_body(with("xhigh"))["think_budget"].get<double>(), 0.9);
    EXPECT_DOUBLE_EQ(responses_to_openai_body(with("high"))["think_budget"].get<double>(), 0.8);
    EXPECT_THROW(responses_to_openai_body(with("ultra")), std::invalid_argument);
}

// B-180: reasoning.effort set only think_budget; the template's reasoning_effort (Harmony "Reasoning:",
// Qwen3.8 effort list) stayed at its default. vLLM passes it to the template.
TEST(ResponsesTransform, ReasoningEffortReachesTheTemplate) {
    auto with = [](const char* e) { return json{{"input", "hi"}, {"reasoning", {{"effort", e}}}}; };
    EXPECT_EQ(responses_to_openai_body(with("high"))["reasoning_effort"], "high");
    EXPECT_EQ(responses_to_openai_body(with("none"))["reasoning_effort"], "none");
    EXPECT_EQ(responses_to_openai_body(with("minimal"))["reasoning_effort"], "low");
    EXPECT_FALSE(responses_to_openai_body(json{{"input", "hi"}}).contains("reasoning_effort"));
}

// B-229: a non-string value lost the system prompt with 200.
TEST(ResponsesTransform, NonStringInstructionsAreRefused) {
    EXPECT_THROW(responses_to_openai_body(json{{"input", "hi"}, {"instructions", json::array({"be brief"})}}),
                 std::invalid_argument);
    EXPECT_EQ(responses_to_openai_body(json{{"input", "hi"}, {"instructions", nullptr}})["messages"].size(),
              1u);
}
