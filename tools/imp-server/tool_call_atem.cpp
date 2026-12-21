#include "tool_call_dialect.h"
#include "utils.h"

#include <algorithm>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Muse Glimmer: <atem:function_calls>\n<atem:invoke name="F">\n<atem:parameter name="P">V</atem:parameter>
// ...</atem:invoke>\n</atem:function_calls> in a message addressed to the tool. V is the text as is
// (spaces kept, no entities), typed by the tool's schema; attributes are HTML-escaped.

std::string atem_escape_attr(std::string_view s) {
    std::string out;
    for (const char c : s) {
        switch (c) {
            case '&':
                out += "&amp;";
                break;
            case '"':
                out += "&quot;";
                break;
            case '\'':
                out += "&#39;";
                break;
            case '<':
                out += "&lt;";
                break;
            case '>':
                out += "&gt;";
                break;
            default:
                out += c;
        }
    }
    return out;
}

namespace {

constexpr const char* kOpen = "<atem:function_calls>";
constexpr const char* kClose = "</atem:function_calls>";
constexpr std::string_view kInvoke = "<atem:invoke name=\"";
constexpr std::string_view kInvokeEnd = "</atem:invoke>";
constexpr std::string_view kParam = "<atem:parameter name=\"";
constexpr std::string_view kParamEnd = "</atem:parameter>";

std::string unescape_attr(std::string_view s) {
    static constexpr std::pair<std::string_view, char> kEntities[] = {
        {"&quot;", '"'}, {"&#39;", '\''}, {"&lt;", '<'}, {"&gt;", '>'}, {"&amp;", '&'}};
    std::string out;
    for (size_t i = 0; i < s.size();) {
        const auto* e = std::find_if(std::begin(kEntities), std::end(kEntities),
                                     [&](const auto& p) { return s.substr(i).starts_with(p.first); });
        out += e == std::end(kEntities) ? s[i] : e->second;
        i += e == std::end(kEntities) ? 1 : e->first.size();
    }
    return out;
}

// The attribute that starts at `at` and its tag's '>'; npos when the tag is not complete.
size_t read_attr(std::string_view s, size_t at, std::string& value) {
    const size_t q = s.find('"', at);
    if (q == std::string_view::npos)
        return q;
    value = unescape_attr(s.substr(at, q - at));
    const size_t gt = s.find('>', q);
    return gt == std::string_view::npos ? gt : gt + 1;
}

// Every <atem:invoke> of a block body; a parameter without its close tag is dropped (max_tokens cut).
bool parse_atem_calls(const std::string& body, std::vector<ParsedToolCall>& out) {
    const std::string_view s = body;
    const size_t before = out.size();
    size_t pos = s.find(kInvoke);
    while (pos != std::string_view::npos) {
        ParsedToolCall tc;
        size_t at = read_attr(s, pos + kInvoke.size(), tc.name);
        if (at == std::string_view::npos || tc.name.empty())
            break;
        const size_t body_start = at;
        json args = json::object();
        // Parameter by parameter: a value may contain the text of another tag.
        for (;;) {
            const size_t p = s.find(kParam, at);
            const size_t end = std::min(s.find(kInvokeEnd, at), s.find(kInvoke, at));
            if (p == std::string_view::npos || p > end)
                break;
            std::string key;
            const size_t v = read_attr(s, p + kParam.size(), key);
            const size_t close = v == std::string_view::npos ? v : s.find(kParamEnd, v);
            if (close == std::string_view::npos) {
                at = s.size();
                break;
            }
            std::string value(s.substr(v, close - v));
            args[key] = value;
            std::erase_if(tc.raw_params, [&](const auto& r) { return r.first == key; });
            tc.raw_params.emplace_back(std::move(key), std::move(value));
            at = close + kParamEnd.size();
        }
        pos = s.find(kInvoke, at);
        tc.glm_args = true;  // restore_raw_string_params types each value by its property schema
        tc.arguments = dump_safe(args);
        tc.raw_body = std::string(s.substr(body_start, std::min(at, s.size()) - body_start));
        out.push_back(std::move(tc));
    }
    return out.size() > before;
}

std::pair<std::string, std::vector<ParsedToolCall>> parse_atem(const std::string& text,
                                                               std::atomic<int>& next_id,
                                                               const std::vector<std::string>&) {
    std::vector<ParsedToolCall> calls;
    std::string content;
    const std::string_view open = kOpen;
    const std::string_view close = kClose;
    size_t pos = 0;
    for (size_t at; (at = text.find(open, pos)) != std::string::npos;) {
        const size_t end = text.find(close, at);
        const size_t body = at + open.size();
        const size_t next = end == std::string::npos ? text.size() : end + close.size();
        const bool ok = parse_atem_calls(text.substr(body, end == std::string::npos ? end : end - body),
                                         calls);
        content += text.substr(pos, (ok ? at : next) - pos);  // an unparseable block stays text
        pos = next;
    }
    content += text.substr(pos);
    if (calls.empty())
        return {text, {}};
    for (auto& c : calls)
        c.id = "call_imp_" + std::to_string(next_id.fetch_add(1));
    const size_t b = content.find_first_not_of("\n\r\t ");
    const size_t e = content.find_last_not_of("\n\r\t ");
    return {b == std::string::npos ? std::string() : content.substr(b, e - b + 1), std::move(calls)};
}

ToolTagScan scan_atem(const std::string& buf) {
    ToolTagScan r;
    const std::string_view open = kOpen;
    if (const size_t at = buf.find(open); at != std::string::npos) {
        r.kind = ToolTagScan::Kind::OPEN;
        r.content_len = at;
        r.body_start = at + open.size();
        r.close_tag = kClose;
        r.parse_calls = parse_atem_calls;
        return r;
    }
    r.kind = suffix_is_marker_prefix(buf, kOpen, open.size()) ? ToolTagScan::Kind::PARTIAL
                                                              : ToolTagScan::Kind::NONE;
    return r;
}

// Text form for a prompt that does not go through the template's own tool_calls branch.
void atem_render_call(std::string& out, const std::string& name, const std::string& args, bool) {
    out += (out.empty() ? "" : "\n") + std::string(kOpen) + "\n" + std::string(kInvoke) +
           atem_escape_attr(name) + "\">\n";
    const json parsed = parse_bounded(args);
    if (parsed.is_object())
        for (const auto& [key, value] : parsed.items())
            out += std::string(kParam) + atem_escape_attr(key) + "\">" +
                   (value.is_string() ? value.get<std::string>() : dump_safe(value)) +
                   std::string(kParamEnd) + "\n";
    out += std::string(kInvokeEnd) + "\n" + kClose;
}

}  // namespace

// The template teaches the format and renders prior calls; prompt = the JSON-schema list for the text
// fallback. No JSON envelope: a forced call is constrained by atem_forced_pattern.
extern const ToolCallDialect kAtemToolDialect = {
    .name = "atem",
    .prompt = chatml_tool_prompt,
    .parse = parse_atem,
    .scan = scan_atem,
    .render_call = atem_render_call,
    .tool_response = nullptr,
    .json_envelope_open = nullptr,
    .json_envelope_close = nullptr,
    .xml_body = false,
    .forced_envelope = nullptr,
    .native_token = nullptr,
    .tool_response_joins_assistant = false,
    .gate_open = kOpen,
    .gate_close = kClose,
    .gate_tokens = false,
    .forced_pattern = atem_forced_pattern,
};
