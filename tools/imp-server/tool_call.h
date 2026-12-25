#pragma once

#include "model/chat_template.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

using json = nlohmann::ordered_json;

inline constexpr std::string_view kCallIdPrefix = "call_imp_";
inline std::string next_call_id(std::atomic<int>& next_id) {
    return std::string(kCallIdPrefix) + std::to_string(next_id.fetch_add(1));
}

struct ParsedToolCall {
    std::string id;         // "call_imp_0", "call_imp_1", ...
    std::string name;       // Function name
    std::string arguments;  // JSON string
    bool valid = true;      // false if arguments failed schema validation
    std::string error;      // human-readable reason when !valid
    // XML layout only: each <parameter> value as emitted, so a string-typed param keeps "0600" (#2103).
    std::vector<std::pair<std::string, std::string>> raw_params;
    std::string raw_body;  // XML, GLM and JSON ChatML bodies: the whole call as emitted (tool_call_fault)
    // GLM arg_key layout: arguments hold every value as emitted; restore_raw_string_params types them
    // from the tool schema as vLLM 0.33 glm47 does (tool_arg_coerce.h).
    bool glm_args = false;
    // XML layout without <parameter=: the raw body became {"input": raw} (Codex apply_patch).
    bool freeform = false;
};

// validate_tool_call: checks parsed arguments are a JSON object, all `required` properties are
// present, and present properties roughly match their declared `type`. Sets tc.valid=false +
// tc.error on failure; a no-op when the tool or its schema can't be located.
// Runs restore_raw_string_params first.
void validate_tool_call(ParsedToolCall& tc, const json& tools);

// One log line for a call that failed validation or names a tool the request did not offer; empty
// when it did neither. with_raw appends raw_body, first 2000 bytes.
std::string tool_call_fault(const ParsedToolCall& tc, const json& tools, bool with_raw);

// A raw_params value coerced to a type its schema does not allow, where the schema allows
// "string", goes back to the emitted text: "0600" for {"type":"string"}, not 600 (#2103). A value
// left as text where the schema allows array or object, not "string", parses as JSON.
// A GLM arg_key call (glm_args) is typed from the emitted text by its property schema instead, as
// vLLM 0.33 glm47 does (tool_arg_coerce.h). A Qwen XML call with an id is remembered as emitted.
void restore_raw_string_params(ParsedToolCall& tc, const json& tools);

// tool_choice, parsed in one place (B-179 T-5: the name was read at 8 sites, "required" at 5). After
// validate_tool_choice no other shape reaches a handler; here an object without a function name and an
// unknown string force nothing (kAuto).
struct ToolChoice {
    enum class Kind : uint8_t { kAuto, kNone, kRequired, kNamed };
    Kind kind = Kind::kAuto;
    std::string name;  // kNamed only
    [[nodiscard]] bool forces() const { return kind == Kind::kRequired || kind == Kind::kNamed; }
    // What a Jinja template's tool_choice sees: a named function renders as "auto".
    [[nodiscard]] const char* template_value() const {
        return kind == Kind::kNone ? "none" : kind == Kind::kRequired ? "required" : "auto";
    }
};
[[nodiscard]] ToolChoice parse_tool_choice(const json& tool_choice);

std::string build_tool_prompt(imp::ChatTemplateFamily family, const json& tools, const json& tool_choice);

// tool_choice_is_enforceable (#1002): whether the loaded template family can enforce this
// tool_choice through the decode FSM rather than degrade to a prompt sentence (#1592).
// "required" -> CHATML, MUSE; {"function":{..}} -> CHATML, LLAMA3, HARMONY, MUSE; "auto"/"none"/absent ->
// always true. ToolChoiceEnforcement.HelperAgreesWithTheCollectors asserts this matches the collectors.
bool tool_choice_is_enforceable(imp::ChatTemplateFamily family, const json& tool_choice);

// "required" and a named function on Gemma-4 (native <|tool_call> token) are served unconstrained and
// parsed as "auto", as vLLM's gemma4 parser does (supports_required_and_named = False): a call to
// another function comes back as that call, no call as content (B-143). gemma-3 keeps the #1592 400.
bool tool_choice_runs_as_auto(imp::ChatTemplateFamily family, const json& tool_choice,
                              bool gemma_native_tool_call);

std::vector<std::pair<std::string, std::string>> collect_tool_constraint(imp::ChatTemplateFamily family,
                                                                         const json& tools,
                                                                         const json& tool_choice);

// collect_strict_tool_constraint (#1002): strict optional tool calling - collects (name, schema)
// for ALL callable tools when the model is free to choose and at least 1 tool declares strict:true; a loose
// tool enters with any JSON object. Non-empty only on ChatML; the envelope itself isn't forced.
std::vector<std::pair<std::string, std::string>> collect_strict_tool_constraint(
    imp::ChatTemplateFamily family, const json& tools, const json& tool_choice);

// A tool declares strict:true while the model is free to choose (tool_choice auto / absent).
bool strict_tool_under_auto(const json& tools, const json& tool_choice);

// First strict tool of that set whose own schema this server cannot bind, "" = none (B-223: such a tool ran
// unconstrained with 200). A loose tool is never named.
std::string unenforceable_strict_tool(const std::vector<std::pair<std::string, std::string>>& tools,
                                      bool xml);

// XML dialect (Qwen3.6, Qwen4): writes keys as tags, so "any JSON object" binds nothing there and one loose
// tool freed the strict ones (B-224). A tool of the set that declares its keys enters with those keys, raw
// values and none required; one that declares none (bare {"type":"object"}) stays, the set is a hint then.
void bind_loose_tools_xml(std::vector<std::pair<std::string, std::string>>& set, const json& tools);

// collect_forced_bare_args_tool (#1002, #2279): the envelope carries the name (Llama3
// <function=NAME>, Harmony to=functions.NAME, Gemma-4 <|tool_call>call:NAME), so a forced single
// function constrains the bare parameter schema between open/close. Empty name = not enforceable.
struct ForcedToolEnvelope {
    std::string name, params, open, close;
};
ForcedToolEnvelope collect_forced_bare_args_tool(imp::ChatTemplateFamily family, const json& tools,
                                                 const json& tool_choice);

// The engine's own schema builder over a collected forced / required constraint (the one
// ConstraintManager::prepare_tool_call runs). Returns the first tool it cannot bind, "" = buildable.
// A null build there ran the request as a prompt hint with 200 (unparseable schema, a name or key the
// XML dialect cannot carry). bare_args / xml as ChatRequestParams::tool_constraint_*.
std::string unbuildable_tool_constraint(const std::vector<std::pair<std::string, std::string>>& tools,
                                        bool xml, bool bare_args);

// Where the ChatML call body starting at `start` ends, for the stream and the whole-text parser alike.
// Models drift and write <tool_call> for </tool_call>, and an argument may quote <tool_call>: a second open
// tag ends the body when the body before it is a whole call, or when the body up to </tool_call> is none.
struct ChatmlBodyEnd {
    size_t pos = std::string::npos;   // npos: still open
    size_t next = std::string::npos;  // where the text goes on; an open tag belongs to the next call
    bool drift = false;               // ended by an open tag behind a whole (or blank) body
};
// scanned: open tags before it are known to be argument text (a stream keeps it between feeds).
ChatmlBodyEnd find_chatml_body_end(const std::string& text, size_t start, size_t& scanned);

std::pair<std::string, std::vector<ParsedToolCall>> parse_tool_calls_chatml(
    const std::string& text, std::atomic<int>& next_tool_call_id);

// known_tool_names: the names the request actually offered. Llama 3.2's bare-JSON-object form is
// only treated as a call when its name is one of these - otherwise a model can fabricate a tool
// call nobody asked for (observed on Llama-3.2-3B). Empty list = envelope-form only (pre-2026-07-26).
std::pair<std::string, std::vector<ParsedToolCall>> parse_tool_calls_llama3(
    const std::string& text, std::atomic<int>& next_tool_call_id,
    const std::vector<std::string>& known_tool_names = {});

// Gemma-4's quote-escape sequence. Shared by the dialect parser
// (tool_call_gemma.cpp) and the streaming / re-emission paths (tool_call.cpp).
inline constexpr const char* kGemmaQuote = "<|\"|>";
inline constexpr size_t kGemmaQuoteLen = 5;

std::pair<std::string, std::vector<ParsedToolCall>> parse_tool_calls_gemma(
    const std::string& text, std::atomic<int>& next_tool_call_id);

// Harmony (gpt-oss) tool calls are a channel, not a tag
// (<|channel|>commentary to=functions.NAME...<|message|>{args}<|call|>); split_harmony_channels
// does the channel walk, this only turns its recipients into ParsedToolCall.
std::pair<std::string, std::vector<ParsedToolCall>> parse_tool_calls_harmony(
    const std::string& text, std::atomic<int>& next_tool_call_id);

std::pair<std::string, std::vector<ParsedToolCall>> parse_tool_calls(
    imp::ChatTemplateFamily family, const std::string& text, std::atomic<int>& next_tool_call_id,
    const std::vector<std::string>& known_tool_names = {});

// Names of the functions a request offered, for the check above.
std::vector<std::string> tool_names_from_request(const json& tools);

// Parse Qwen3.6's XML-flavored tool-call body (<function=NAME><parameter=K>V
// </parameter>...); exported so the streaming paths can fall back to it when
// json::parse fails on a <tool_call> body. Fills tc.name/tc.arguments only.
bool parse_qwen36_xml_call(const std::string& body, ParsedToolCall& tc);
// True for the Qwen3.8 slip parse_qwen36_xml_call also takes: "<parameter=NAME>" opens the call and
// the next tag is its first real <parameter=.
bool qwen_xml_parameter_named_call(const std::string& body);
// GLM-4.x NAME<arg_key>K</arg_key><arg_value>V</arg_value> body (GLM-4.7-Flash template).
bool parse_glm_arg_key_call(const std::string& body, ParsedToolCall& tc);
// Cohere2 <|START_ACTION|> body (a JSON array of {tool_name, parameters}); appends every call.
bool parse_cohere_action_calls(const std::string& body, std::vector<ParsedToolCall>& out);

// Parse a single Gemma-4 tool-call body ("call:NAME{key:value,...}", the
// <|tool_call>/<tool_call|> markers already stripped). Fills tc.name and
// tc.arguments (re-emitted as JSON); tc.id is left for the caller.
bool parse_gemma_tool_call_body(const std::string& body, ParsedToolCall& tc);

// Streaming tool-call tag scanning shared by the OpenAI and Anthropic SSE paths; full state
// machine in tool_stream_filter.h.

// Result of scanning an accumulated buffer (starting at a '<') for a
// tool-call open marker of the given chat-template family.
struct ToolTagScan {
    enum class Kind {
        NONE,     // provably not a tool tag anywhere in the buffer — emit as content
        PARTIAL,  // could still become a tag — keep buffering
        OPEN,     // complete open marker found
    };
    Kind kind = Kind::NONE;
    size_t content_len = 0;      // OPEN: bytes before the open marker (plain content)
    size_t body_start = 0;       // OPEN: offset where the tool-call body begins
    const char* close_tag = "";  // OPEN: expected close marker
    bool gemma_body = false;     // OPEN: body is not JSON (buffered, no incremental arg streaming)
    std::string fn_name;         // OPEN: function name from the open marker (bare-args body)
    // OPEN: dialect body parser; nullptr = parse_stream_tool_body (JSON / Qwen3.6 XML / bare args).
    bool (*parse_body)(const std::string& body, const std::string& fn_name, ParsedToolCall& tc) = nullptr;
    // OPEN: parser of a body that can hold several calls (atem); a body cut by max_tokens parses too.
    bool (*parse_calls)(const std::string& body, std::vector<ParsedToolCall>& out) = nullptr;
};

// Open markers per dialect (tool_call_dialect.h registry): LLAMA3 "<function=NAME>", HARMONY
// "to=functions.NAME", GEMMA "<|tool_call>" or "<tool_call>", MUSE "<atem:function_calls>", every other
// family "<tool_call>".
ToolTagScan scan_tool_tag(const std::string& buf, imp::ChatTemplateFamily family);

// parse_stream_tool_body: body has its close marker already stripped. gemma_body selects Gemma
// syntax; non-empty fn_name means Llama3 (bare JSON args). ChatML tries JSON first, then the
// Qwen3.6 XML layout. Returns false when unparseable (caller restores the raw text to the stream).
bool parse_stream_tool_body(const std::string& body, bool gemma_body, const std::string& fn_name,
                            ParsedToolCall& tc);

// xml (ChatML family only): render prior calls in the Qwen-Coder XML shape
// (<function=NAME><parameter=KEY> raw-text values) the template teaches,
// instead of the ChatML JSON body.
std::string reconstruct_tool_call_output(imp::ChatTemplateFamily family, const json& tool_calls,
                                         const std::string& content, bool xml = false);

std::string format_tool_response(imp::ChatTemplateFamily family, const json& msg);
