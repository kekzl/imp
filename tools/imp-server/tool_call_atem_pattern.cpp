#include "tool_call_dialect.h"
#include "utils.h"

#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

// tool_choice "required" / named on Muse Glimmer: a regex over the whole reply, one call to one of the
// allowed tools, declared parameters in schema order (required ones present, scalars and enums typed,
// strings free, arrays and objects from their opening bracket on).

namespace {

std::string literal(std::string_view s) {
    std::string out;
    for (const char c : s) {
        if (c == '\n') {
            out += "\\n";
            continue;
        }
        if (std::string_view("\\^$.|?*+()[]{}-/").contains(c))
            out += '\\';
        out += c;
    }
    return out;
}

// Any text up to and including "</atem:parameter>", which no value can hold ("</atem:" ends it).
const std::string& free_value() {
    static const std::string kValue =
        "([^<]|<((\\/atem|\\/ate|\\/at|\\/a|\\/)?<)*"
        "([^\\/<]|\\/[^a<]|\\/a[^t<]|\\/at[^e<]|\\/ate[^m<]|\\/atem[^:<]))*"
        "<((\\/atem|\\/ate|\\/at|\\/a|\\/)?<)*\\/atem:parameter>";
    return kValue;
}

std::string typed(const std::string& scalar) { return "(" + scalar + ")<\\/atem:parameter>"; }

// One property's value with its close tag. A schema that names no single type is free text; its value
// is validated after the call, as every other one.
std::string value_pattern(const json& schema) {
    if (!schema.is_object())
        return free_value();
    json options = schema.value("enum", json::array());
    if (schema.contains("const"))
        options = json::array({schema["const"]});
    if (options.is_array() && !options.empty()) {
        std::string alt;
        for (const auto& v : options)
            alt += (alt.empty() ? "" : "|") + literal(v.is_string() ? v.get<std::string>() : dump_safe(v));
        return typed(alt);
    }
    const json type = schema.value("type", json());
    const std::string t = type.is_string() ? type.get<std::string>() : std::string();
    if (t == "integer")
        return typed("\\-?(0|[1-9][0-9]*)");
    if (t == "number")
        return typed("\\-?(0|[1-9][0-9]*)(\\.[0-9]+)?([eE][+\\-]?[0-9]+)?");
    if (t == "boolean")
        return typed("true|false");
    if (t == "null")
        return typed("null");
    return (t == "array" ? "\\[" : t == "object" ? "\\{" : "") + free_value();
}

std::string any_params() { return "(<atem:parameter name=\"[^\"<>\\n]+\">" + free_value() + "\\n)*"; }

std::string params_pattern(const json& fn) {
    const json schema = fn.value("parameters", json::object());
    const json props = schema.is_object() ? schema.value("properties", json::object()) : json::object();
    const json required = schema.is_object() ? schema.value("required", json::array()) : json::array();
    std::string out;
    if (props.is_object())
        for (const auto& [key, prop] : props.items()) {
            const std::string p = "<atem:parameter name=\"" + literal(atem_escape_attr(key)) + "\">" +
                                  value_pattern(prop) + "\\n";
            const bool must = required.is_array() &&
                              std::find(required.begin(), required.end(), key) != required.end();
            out += must ? p : "(" + p + ")?";
        }
    const bool closed = schema.is_object() && schema.value("additionalProperties", json()) == false;
    if (out.empty() && !closed)
        out = any_params();
    return out;
}

}  // namespace

// "" = no tool to force. The reply may also end right behind " to=": the engine refuses a pattern whose
// shortest match is over 64 bytes (RegexConstrainer::language_non_empty), and every call is.
std::string atem_forced_pattern(const json& tools, const json& tool_choice) {
    const ToolChoice choice = parse_tool_choice(tool_choice);
    static constexpr const char* kEnd = "<\\/atem:invoke>\\n<\\/atem:function_calls>";
    // Each masked step walks the vocabulary over every NFA state: 20 tools x 6 typed parameters cost 8.0 s
    // per cold call on 202048 tokens, 1 tool x 3 1.2 s. Past this size one untyped body serves all tools.
    static constexpr size_t kMaxTyped = 8192;
    std::string typed_calls;
    std::string heads;
    for (const auto& tool : tools) {
        if (!tool.contains("function") || !tool["function"].is_object())
            continue;
        const json& fn = tool["function"];
        const std::string name = fn.value("name", "");
        if (name.empty() || (choice.kind == ToolChoice::Kind::kNamed && name != choice.name))
            continue;
        const std::string head = (heads.empty() ? "" : "|") + literal(name) +
                                 "<\\|message\\|><atem:function_calls>\\n<atem:invoke name=\"" +
                                 literal(atem_escape_attr(name)) + "\">\\n";
        heads += head;
        typed_calls += head + params_pattern(fn) + kEnd;
    }
    if (heads.empty())
        return {};
    return typed_calls.size() <= kMaxTyped ? " to=(" + typed_calls + ")?"
                                           : " to=((" + heads + ")" + any_params() + kEnd + ")?";
}
