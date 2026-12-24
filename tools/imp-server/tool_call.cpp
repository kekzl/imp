#include "tool_call.h"
#include "tool_arg_coerce.h"
#include "tool_call_dialect.h"
#include "compute/json_schema.h"
#include "utils.h"

#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <unordered_map>

namespace {

// Arguments body for a non-strict tool on the strict path: any JSON object (#1729, JSON dialect only).
constexpr const char* kFreeFormParams = R"({"type":"object","additionalProperties":true})";
// Arguments body for a tool without properties (get_time): exactly `{}`, enforceable in the JSON and
// the XML dialect (`<function=NAME>\n</function>`).
constexpr const char* kNoArgsParams = R"({"type":"object","properties":{},"additionalProperties":false})";

// A tool's `parameters`: kNone = absent, or an object schema that declares no key (`{"type":"object"}`,
// empty `properties`); kProps = non-empty `properties`; kOther = anything else (free keys with typed
// values, a $ref / anyOf root): never `{}`, the engine's schema gate decides.
enum class ToolParams { kNone, kProps, kOther };

ToolParams classify_tool_params(const json& fn) {
    if (!fn.contains("parameters") || fn["parameters"].is_null())
        return ToolParams::kNone;
    const json& p = fn["parameters"];
    if (!p.is_object())
        return ToolParams::kOther;
    if (p.contains("properties") && p["properties"].is_object() && !p["properties"].empty())
        return ToolParams::kProps;
    for (const auto& [key, value] : p.items()) {
        const bool inert = key == "type" || key == "description" || key == "title" || key == "$schema" ||
                           (key == "properties" && value.is_object() && value.empty()) ||
                           (key == "required" && value.is_array() && value.empty()) ||
                           (key == "additionalProperties" && value == false);
        if (!inert)
            return ToolParams::kOther;
    }
    const bool object = !p.contains("type") || (p["type"].is_string() && p["type"] == "object");
    return object ? ToolParams::kNone : ToolParams::kOther;
}

// Forced / required body schema: `{}` for a tool without keys (#3611, #3614), else its own schema.
std::string forced_params_schema(const json& fn) {
    return classify_tool_params(fn) == ToolParams::kNone ? std::string(kNoArgsParams)
                                                         : dump_safe(fn["parameters"]);
}

// Any JSON object binds: no `parameters`, or an object schema without keys that is not closed.
bool open_object_params(const json& fn) {
    if (classify_tool_params(fn) == ToolParams::kNone)
        return !fn.contains("parameters") || !fn["parameters"].is_object() ||
               fn["parameters"].value("additionalProperties", json(true)) != false;
    if (!fn["parameters"].is_object() || fn["parameters"].value("additionalProperties", json()) != true)
        return false;
    json open = fn;
    open["parameters"].erase("additionalProperties");
    return classify_tool_params(open) == ToolParams::kNone;
}

// "call_imp_7" and its Anthropic form "toolu_7" name the same emitted call.
std::string call_id_key(const std::string& id) {
    for (const std::string_view p : {kCallIdPrefix, std::string_view("toolu_")})
        if (id.starts_with(p))
            return id.substr(p.size());
    return id;
}

// Qwen XML calls as the model wrote them, by id. A replayed call whose arguments still parse equal
// renders that text again: a re-render orders parameters by key and broke the next turn's prefix
// match (path, offset, limit came back as limit, offset, path). Last 2048 calls.
class XmlCallMemory {
public:
    void remember(const ParsedToolCall& tc) {
        if (tc.id.empty() || tc.raw_params.empty() || !tc.raw_body.contains("<parameter="))
            return;
        json args = parse_bounded(tc.arguments);
        if (!args.is_object() || args.size() != tc.raw_params.size())
            return;
        std::string text = "\n<tool_call>\n<function=" + tc.name + ">\n";
        for (const auto& [key, raw] : tc.raw_params) {
            if (!args.contains(key))
                return;
            text += "<parameter=" + key + ">\n" + raw + "\n</parameter>\n";
        }
        text += "</function>\n</tool_call>";
        std::lock_guard<std::mutex> lock(mu_);
        const std::string key = call_id_key(tc.id);
        if (!calls_.contains(key))
            order_.push_back(key);
        calls_[key] = {tc.name, nlohmann::json(args), std::move(text)};
        while (order_.size() > kMaxCalls) {
            calls_.erase(order_.front());
            order_.pop_front();
        }
    }
    bool recall(const std::string& id, const std::string& name, const json& args, std::string& out) const {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = calls_.find(call_id_key(id));
        // Same arguments in any key order (a client may resend them sorted).
        if (it == calls_.end() || it->second.name != name || it->second.args != nlohmann::json(args))
            return false;
        out += it->second.text;
        return true;
    }

private:
    static constexpr size_t kMaxCalls = 2048;
    struct Call {
        std::string name;
        nlohmann::json args;  // unordered: compared as a set of keys
        std::string text;
    };
    mutable std::mutex mu_;
    std::unordered_map<std::string, Call> calls_;
    std::deque<std::string> order_;
};

XmlCallMemory& xml_call_memory() {
    static XmlCallMemory memory;
    return memory;
}

}  // namespace

ToolChoice parse_tool_choice(const json& tool_choice) {
    ToolChoice out;
    if (tool_choice.is_string()) {
        const auto& s = tool_choice.get_ref<const std::string&>();
        out.kind = s == "none"       ? ToolChoice::Kind::kNone
                   : s == "required" ? ToolChoice::Kind::kRequired
                                     : out.kind;
    } else if (tool_choice.is_object() && tool_choice.contains("function") &&
               tool_choice["function"].is_object()) {
        const json& fn = tool_choice["function"];
        if (fn.contains("name") && fn["name"].is_string() &&
            !fn["name"].get_ref<const std::string&>().empty()) {
            out.kind = ToolChoice::Kind::kNamed;
            out.name = fn["name"].get<std::string>();
        }
    }
    return out;
}

std::string build_tool_prompt(imp::ChatTemplateFamily family, const json& tools, const json& tool_choice) {
    if (tools.empty())
        return "";

    // tool_choice "none" means no tool injection
    const ToolChoice tc = parse_tool_choice(tool_choice);
    if (tc.kind == ToolChoice::Kind::kNone)
        return "";

    std::string prompt = tool_call_dialect(family).prompt(tools);

    // Add constraints based on tool_choice
    if (tc.kind == ToolChoice::Kind::kRequired)
        prompt += "\n\nYou MUST call at least one tool.";
    else if (tc.kind == ToolChoice::Kind::kNamed)
        prompt += "\n\nYou MUST call the " + tc.name + " tool.";

    return prompt;
}

bool tool_choice_is_enforceable(imp::ChatTemplateFamily family, const json& tool_choice) {
    const ToolCallDialect& d = tool_call_dialect(family);
    if (d.forced_pattern != nullptr)
        return true;
    switch (parse_tool_choice(tool_choice).kind) {
        case ToolChoice::Kind::kNamed:
            return d.json_envelope_open != nullptr || d.forced_envelope != nullptr;
        case ToolChoice::Kind::kRequired:
            return d.json_envelope_open != nullptr;
        case ToolChoice::Kind::kAuto:
        case ToolChoice::Kind::kNone:
            return true;  // forces nothing
    }
    return true;
}

bool tool_choice_runs_as_auto(imp::ChatTemplateFamily family, const json& tool_choice,
                              bool gemma_native_tool_call) {
    return family == imp::ChatTemplateFamily::GEMMA && gemma_native_tool_call &&
           parse_tool_choice(tool_choice).forces();
}

std::vector<std::pair<std::string, std::string>> collect_tool_constraint(imp::ChatTemplateFamily family,
                                                                         const json& tools,
                                                                         const json& tool_choice) {
    std::vector<std::pair<std::string, std::string>> out;
    if (tools.empty())
        return out;
    // Stage 1 (#1002): only a dialect with a JSON {"name","arguments"} envelope (ChatML
    // <tool_call>); the others keep the prompt-hint path.
    if (tool_call_dialect(family).json_envelope_open == nullptr)
        return out;

    const ToolChoice tc = parse_tool_choice(tool_choice);
    if (!tc.forces())
        return out;
    const std::string& forced_name = tc.name;  // empty for "required"

    for (const auto& tool : tools) {
        if (!tool.contains("function"))
            continue;
        const auto& fn = tool["function"];
        std::string name = fn.value("name", "");
        if (name.empty() || (!forced_name.empty() && name != forced_name))
            continue;
        // A tool without keys (get_time) takes the `{}` body; it used to drop the whole request to the
        // prompt hint: "required" with one zero-arg tool answered in prose on Qwen4 (0/3 calls).
        out.emplace_back(std::move(name), forced_params_schema(fn));
    }
    if (!forced_name.empty() && out.size() != 1)
        out.clear();  // forced function not found — fall back to the hint
    return out;
}

ForcedToolEnvelope collect_forced_bare_args_tool(imp::ChatTemplateFamily family, const json& tools,
                                                 const json& tool_choice) {
    // The envelope carries the name, so the body IS the arguments object and only a FORCED single
    // function maps onto the plain parameter schema. "required"/auto would need a name enum inside the
    // header (follow-up). Gemma-4 gets a JSON body: tool_call_gemma.cpp parses it next to its own syntax.
    const ToolCallDialect& d = tool_call_dialect(family);
    // No dialect has both a forced envelope and a native token (ToolCallDialectRegistry test).
    if (d.forced_envelope == nullptr || tools.empty())
        return {};
    const ToolChoice tc = parse_tool_choice(tool_choice);
    if (tc.kind != ToolChoice::Kind::kNamed)
        return {};
    const std::string& forced = tc.name;
    for (const auto& tool : tools) {
        if (!tool.contains("function"))
            continue;
        const auto& fn = tool["function"];
        if (fn.value("name", "") != forced)
            continue;
        // A tool without keys takes the `{}` body, as on ChatML (#3611): declining it ran a named
        // zero-arg call on Llama3 / Harmony as a prompt hint with 200 (#3614).
        ForcedToolEnvelope out{forced, forced_params_schema(fn), "", ""};
        d.forced_envelope(forced, out.open, out.close);
        return out;
    }
    return {};
}

std::string unbuildable_tool_constraint(const std::vector<std::pair<std::string, std::string>>& tools,
                                        bool xml, bool bare_args) {
    auto builds = [&](const std::vector<std::pair<std::string, std::string>>& set) {
        if (bare_args)
            return set.size() == 1 && imp::build_bare_args_schema(set[0].second) != nullptr;
        return (xml ? imp::build_xml_tool_call_schema(set) : imp::build_tool_call_schema(set)) != nullptr;
    };
    for (const auto& t : tools)
        if (!builds({t}))
            return t.first;
    return builds(tools) ? std::string() : tools.empty() ? std::string("(none)") : tools.front().first;
}

std::vector<std::pair<std::string, std::string>> collect_strict_tool_constraint(
    imp::ChatTemplateFamily family, const json& tools, const json& tool_choice) {
    std::vector<std::pair<std::string, std::string>> out;
    if (tools.empty())
        return out;
    // JSON envelope dialects only (as the forced path).
    if (tool_call_dialect(family).json_envelope_open == nullptr)
        return out;
    // Optional strict enforcement applies only when the model is FREE to choose (tool_choice
    // auto/absent); a forced function or "required" takes the forced-envelope path
    // (collect_tool_constraint) instead, and "none" suppresses tools.
    if (parse_tool_choice(tool_choice).kind != ToolChoice::Kind::kAuto)
        return out;

    // `strict` is per-function (OpenAI API): a tool without enforcement, or with no properties to
    // enforce, still enters the name enum with a free-form schema, leaving only ITS arguments
    // unconstrained. Bailing out entirely on one loose tool used to disable constrained decoding for
    // the whole set (#1597: a schema-bound write_file next to a free-text bash tool). Free-form
    // schemas became representable in #1729.
    bool any_strict = false;
    for (const auto& tool : tools) {
        if (!tool.contains("function"))
            continue;
        const auto& fn = tool["function"];
        std::string name = fn.value("name", "");
        if (name.empty())
            return {};  // an unnameable tool cannot enter the enum
        const bool strict = fn.value("strict", json()) == true;  // null = not strict (OpenAI)
        any_strict = any_strict || strict;
        // A strict tool closed to keys is `{}`, which binds on XML too; a bare {"type":"object"} stays any
        // JSON object (#1597: a free-text bash tool), JSON dialect only. Everything else keeps its schema.
        out.emplace_back(std::move(name), !strict || open_object_params(fn) ? std::string(kFreeFormParams)
                                                                            : forced_params_schema(fn));
    }
    // No tool asked for enforcement: the prompt hint is what the caller wanted.
    if (!any_strict)
        return {};
    return out;
}

bool strict_tool_under_auto(const json& tools, const json& tool_choice) {
    return parse_tool_choice(tool_choice).kind == ToolChoice::Kind::kAuto &&
           std::ranges::any_of(tools, [](const json& t) {
               return t.contains("function") && t["function"].value("strict", json()) == true;
           });
}

void bind_loose_tools_xml(std::vector<std::pair<std::string, std::string>>& set, const json& tools) {
    for (const auto& tool : tools) {
        if (!tool.contains("function"))
            continue;
        const json& fn = tool["function"];
        const auto it = std::ranges::find(set, fn.value("name", ""),
                                          &std::pair<std::string, std::string>::first);
        if (it == set.end() || it->second != kFreeFormParams)
            continue;
        if (!fn.contains("parameters") || fn["parameters"].is_null()) {
            it->second = kNoArgsParams;
            continue;
        }
        const json& p = fn["parameters"];
        if (!p.is_object() || !p.contains("properties") || !p["properties"].is_object() ||
            p.value("additionalProperties", json(false)) != false)
            continue;  // keys not declared: no XML form
        json open = json::parse(kNoArgsParams);
        for (const auto& [key, value] : p["properties"].items())
            open["properties"][key] = {{"type", "string"}};
        it->second = dump_safe(open);
    }
}

std::string unenforceable_strict_tool(const std::vector<std::pair<std::string, std::string>>& tools,
                                      bool xml) {
    for (const auto& t : tools)
        if (t.second != kFreeFormParams && !unbuildable_tool_constraint({t}, xml, false).empty())
            return t.first;
    return {};
}

std::vector<std::string> tool_names_from_request(const json& tools) {
    std::vector<std::string> names;
    if (!tools.is_array())
        return names;
    for (const auto& t : tools) {
        if (!t.is_object())
            continue;
        const json& fn = t.contains("function") ? t["function"] : t;
        if (fn.is_object() && fn.contains("name") && fn["name"].is_string())
            names.push_back(fn["name"].get<std::string>());
    }
    return names;
}

std::pair<std::string, std::vector<ParsedToolCall>> parse_tool_calls(
    imp::ChatTemplateFamily family, const std::string& text, std::atomic<int>& next_tool_call_id,
    const std::vector<std::string>& known_tool_names) {
    return tool_call_dialect(family).parse(text, next_tool_call_id, known_tool_names);
}

// ---------------------------------------------------------------------------
// Streaming tag scanner + body parser (used by StreamToolCallFilter).
// ---------------------------------------------------------------------------

ToolTagScan scan_tool_tag(const std::string& buf, imp::ChatTemplateFamily family) {
    return tool_call_dialect(family).scan(buf);
}

// ChatML JSON body {"name": ..., "arguments": {...}}: true on a non-empty name, false on any
// parse or type error (the caller then tries the Qwen3.6 XML layout).
static bool parse_chatml_json_call(const std::string& body, ParsedToolCall& tc) {
    try {
        json j = parse_bounded(body);
        if (j.is_discarded())
            return false;
        tc.name = j.value("name", "");
        if (j.contains("arguments")) {
            tc.arguments = dump_safe(j["arguments"]);
        } else {
            json args = j;
            args.erase("name");
            tc.arguments = dump_safe(args);
        }
        tc.raw_body = body;
        return !tc.name.empty();
    } catch (...) {
        return false;
    }
}

bool parse_stream_tool_body(const std::string& body, bool gemma_body, const std::string& fn_name,
                            ParsedToolCall& tc) {
    if (gemma_body)
        return parse_gemma_tool_call_body(body, tc);

    if (!fn_name.empty()) {
        // Llama3: name came from the open tag, the body is the bare JSON args.
        const json j = parse_bounded(body);
        if (j.is_discarded())
            return false;
        tc.name = fn_name;
        tc.arguments = dump_safe(j);
        return true;
    }

    // ChatML: classic JSON body first ...
    if (parse_chatml_json_call(body, tc))
        return true;
    // ... then Qwen3.6's <function=NAME><parameter=K>V</parameter> layout.
    if ((body.contains("<function=") || qwen_xml_parameter_named_call(body)) &&
        parse_qwen36_xml_call(body, tc))
        return true;
    // ... then GLM-4.x's NAME<arg_key>K</arg_key><arg_value>V</arg_value>.
    return body.contains("<arg_key>") && parse_glm_arg_key_call(body, tc);
}

std::string reconstruct_tool_call_output(imp::ChatTemplateFamily family, const json& tool_calls,
                                         const std::string& content, bool xml) {
    const ToolRenderCallFn render = tool_call_dialect(family).render_call;
    std::string result;
    if (!content.empty() && content != "null") {
        result = content;
        // Qwen XML templates write content|trim + "\n\n<tool_call>", as the model does: one "\n"
        // here plus the call's own leading "\n" (a single one broke the next turn's prefix match).
        if (xml && render == chatml_render_call && tool_calls.is_array() && !tool_calls.empty()) {
            result.erase(result.find_last_not_of("\n\r\t ") + 1);
            if (!result.empty())
                result += '\n';
        }
    }

    for (const auto& tc : tool_calls) {
        if (!tc.contains("function"))
            continue;
        const json& fn = tc["function"];
        std::string name = fn.contains("name") && fn["name"].is_string() ? fn["name"].get<std::string>() : "";
        // arguments is a JSON string per OpenAI; Ollama-style clients send the object itself, which
        // value(..., "{}") answered with a raw 400 type_error.302.
        std::string args = "{}";
        if (fn.contains("arguments") && fn["arguments"].is_string())
            args = fn["arguments"].get<std::string>();
        else if (fn.contains("arguments") && !fn["arguments"].is_null())
            args = dump_safe(fn["arguments"]);

        if (xml && render == chatml_render_call && tc.contains("id") && tc["id"].is_string() &&
            xml_call_memory().recall(tc["id"].get<std::string>(), name, parse_bounded(args), result))
            continue;
        render(result, name, args, xml);
    }

    return result;
}

// ---------------------------------------------------------------------------
// Tool-call argument validation (self-contained; no engine constraint code).
// ---------------------------------------------------------------------------

// json_type_matches: checks only top-level scalar/container "type" kinds - enough to catch
// common hallucinations (string where a number is required, missing object) without a full validator.
static bool json_type_matches(const json& v, const std::string& type) {
    if (type == "string")
        return v.is_string();
    if (type == "integer")
        return v.is_number_integer() || v.is_number_unsigned();
    if (type == "number")
        return v.is_number();
    if (type == "boolean")
        return v.is_boolean();
    if (type == "object")
        return v.is_object();
    if (type == "array")
        return v.is_array();
    if (type == "null")
        return v.is_null();
    return true;  // unknown/compound type ("any", union via array) — accept
}

// Locate the tool definition for `name` and return its `parameters` schema.
// Returns an empty object if not found.
static json find_tool_schema(const json& tools, const std::string& name) {
    if (!tools.is_array())
        return json::object();
    for (const auto& t : tools) {
        if (!t.is_object())
            continue;
        // OpenAI shape: {"type":"function","function":{"name","parameters"}}
        if (t.contains("function") && t["function"].is_object()) {
            const auto& fn = t["function"];
            if (fn.value("name", "") == name)
                return fn.value("parameters", json::object());
        }
        // Bare shape: {"name","parameters"}
        if (t.value("name", "") == name)
            return t.value("parameters", json::object());
    }
    return json::object();
}

static void restore_string_params(ParsedToolCall& tc, const json& tools) {
    if (tc.raw_params.empty())
        return;
    const json schema = find_tool_schema(tools, tc.name);
    if (!schema.is_object() || !schema.contains("properties") || !schema["properties"].is_object())
        return;
    json args = parse_bounded(tc.arguments);
    if (!args.is_object())
        return;
    bool changed = false;
    for (const auto& [key, raw] : tc.raw_params) {
        const json& p = schema["properties"].value(key, json::object());
        if (!p.is_object() || !args.contains(key))
            continue;
        const json types = p.contains("type") ? p["type"] : json();
        const auto allows = [&](const char* t) {
            return types == t ||
                   (types.is_array() && std::find(types.begin(), types.end(), t) != types.end());
        };
        if (args[key].is_string()) {
            if (allows("string"))
                continue;
            json parsed = parse_bounded(raw);
            if ((parsed.is_array() && allows("array")) || (parsed.is_object() && allows("object"))) {
                args[key] = std::move(parsed);
                changed = true;
            }
            continue;
        }
        if (!allows("string"))
            continue;
        bool other_ok = false;
        for (const char* t : {"integer", "number", "boolean", "null"})
            other_ok |= allows(t) && json_type_matches(args[key], t);
        if (!other_ok) {
            args[key] = raw;
            changed = true;
        }
    }
    if (changed)
        tc.arguments = dump_safe(args);
}

// GLM arg_key calls: the emitted text of each value, typed by its property schema as vLLM 0.33
// _fix_arg_types; no tools, tool or property schema leaves the text. Rebuilt from raw_params: idempotent.
static void coerce_glm_args(ParsedToolCall& tc, const json& tools) {
    json args = parse_bounded(tc.arguments);
    if (!args.is_object())
        return;
    const json schema = find_tool_schema(tools, tc.name);
    const json* props = schema.is_object() && schema.contains("properties") &&
                                schema["properties"].is_object()
                            ? &schema["properties"]
                            : nullptr;
    for (const auto& [key, raw] : tc.raw_params) {
        const bool typed = props != nullptr && props->contains(key) && (*props)[key].is_object();
        args[key] = typed ? imp::coerce_arg_text(raw, imp::schema_arg_types((*props)[key])) : json(raw);
    }
    tc.arguments = dump_safe(args);
}

void restore_raw_string_params(ParsedToolCall& tc, const json& tools) {
    if (tc.glm_args)
        coerce_glm_args(tc, tools);
    else
        restore_string_params(tc, tools);
    xml_call_memory().remember(tc);  // every emitted call passes here (validate_tool_call, stream driver)
}

void validate_tool_call(ParsedToolCall& tc, const json& tools) {
    restore_raw_string_params(tc, tools);
    json schema = find_tool_schema(tools, tc.name);
    if (!schema.is_object() || schema.empty())
        return;  // no schema to validate against — leave as-is

    json args = parse_bounded(tc.arguments);
    if (args.is_discarded() || !args.is_object()) {
        tc.valid = false;
        tc.error = "arguments are not a valid JSON object";
        return;
    }

    // Required properties must be present.
    if (schema.contains("required") && schema["required"].is_array()) {
        for (const auto& r : schema["required"]) {
            if (!r.is_string())
                continue;
            const std::string key = r.get<std::string>();
            if (!args.contains(key)) {
                tc.valid = false;
                tc.error = "missing required argument \"" + key + "\"";
                return;
            }
        }
    }

    // Top-level property types (best-effort).
    if (schema.contains("properties") && schema["properties"].is_object()) {
        const auto& props = schema["properties"];
        for (auto it = args.begin(); it != args.end(); ++it) {
            if (!props.contains(it.key()))
                continue;  // additional property — don't reject
            const auto& pschema = props[it.key()];
            if (pschema.is_object() && pschema.contains("type") && pschema["type"].is_string()) {
                if (!json_type_matches(it.value(), pschema["type"].get<std::string>())) {
                    tc.valid = false;
                    tc.error = "argument \"" + it.key() + "\" has wrong type (expected " +
                               pschema["type"].get<std::string>() + ")";
                    return;
                }
            }
        }
    }
}

std::string tool_call_fault(const ParsedToolCall& tc, const json& tools, bool with_raw) {
    constexpr size_t kMaxRawBytes = 2000;
    const std::vector<std::string> offered = tool_names_from_request(tools);
    std::string line;
    if (!tc.valid)
        line = tc.name + ": " + tc.error;
    else if (!offered.empty() && std::find(offered.begin(), offered.end(), tc.name) == offered.end()) {
        // The first names too: a client whose list differs only in case or prefix shows here.
        constexpr size_t kShown = 6;
        line = dump_safe(json(tc.name)) + ": tool not offered (" + std::to_string(offered.size()) +
               " offered:";
        for (size_t i = 0; i < std::min(offered.size(), kShown); ++i)
            line += (i ? ", " : " ") + offered[i].substr(0, 48);
        line += offered.size() > kShown ? ", ...)" : ")";
    }
    if (!line.empty() && with_raw && !tc.raw_body.empty())
        line += " raw=" + dump_safe(json(tc.raw_body.substr(0, kMaxRawBytes)));
    return line;
}

std::string format_tool_response(imp::ChatTemplateFamily family, const json& msg) {
    // Tool responses arrive as either a plain string (OpenAI canonical) or structured JSON;
    // msg.value("content","") silently drops the whole payload for the non-string case - serialize it
    // instead.
    std::string content;
    if (msg.contains("content") && !msg["content"].is_null()) {
        const auto& c = msg["content"];
        // An array of text parts is the OpenAI spec shape: the texts, not the serialized array.
        if (c.is_string())
            content = c.get<std::string>();
        else if (!join_text_parts(c, content))
            content = dump_safe(c);
    }

    // ChatML (Qwen3/Qwen3.6) templates wrap role=tool messages with <tool_response> themselves: a
    // pre-wrapped string nests the markers and the model misses the result (tool_response=nullptr).
    const ToolCallDialect& d = tool_call_dialect(family);
    return d.tool_response ? d.tool_response(msg, content) : content;
}
