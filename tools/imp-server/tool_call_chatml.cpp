#include "tool_call_dialect.h"
#include "utils.h"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

// Parses Qwen3.6's XML-flavored tool-call body (<function=NAME><parameter=KEY>VALUE</parameter>...):
// strings round-trip as strings, bare numerics coerce to JSON numbers.
// Qwen3.8 opens a call with "<parameter=NAME>" in place of "<function=NAME>" (4 of 951 turns): a body
// without <function= whose first <parameter=X> holds only whitespace up to the next <parameter=.
bool qwen_xml_parameter_named_call(const std::string& body) {
    constexpr size_t kTag = 11;  // "<parameter="
    const size_t a = body.find_first_not_of("\n\r\t ");
    if (a == std::string::npos || body.compare(a, kTag, "<parameter=") != 0 || body.contains("<function="))
        return false;
    const size_t gt = body.find('>', a + kTag);
    if (gt == std::string::npos || gt == a + kTag)
        return false;
    const size_t next = body.find_first_not_of("\n\r\t ", gt + 1);
    return next != std::string::npos && body.compare(next, kTag, "<parameter=") == 0;
}

bool parse_qwen36_xml_call(const std::string& body, ParsedToolCall& tc) {
    size_t fn = body.find("<function=");
    if (fn == std::string::npos && qwen_xml_parameter_named_call(body))
        fn = body.find("<parameter=") + 1;  // "<parameter=" is one byte longer than "<function="
    if (fn == std::string::npos)
        return false;
    fn += 10;
    size_t fn_end = body.find('>', fn);
    if (fn_end == std::string::npos)
        return false;
    tc.raw_body = body;
    tc.name = body.substr(fn, fn_end - fn);
    auto trim = [](std::string& s) {
        auto a = s.find_first_not_of("\n\r\t ");
        auto b = s.find_last_not_of("\n\r\t ");
        if (a == std::string::npos) {
            s.clear();
            return;
        }
        s = s.substr(a, b - a + 1);
    };
    trim(tc.name);
    if (tc.name.empty())
        return false;

    json args = json::object();
    size_t pos = fn_end + 1;
    // Tries newline-anchored close tags first: the constrained-decode grammar
    // (schema_constrain.cu) only recognizes "\n</parameter>"/"\n</function>" as delimiters, so a raw
    // value may legally contain a bare close tag (e.g. code). Unanchored find is the fallback for
    // sloppy unconstrained output.
    size_t fn_close = body.find("\n</function>", pos);
    if (fn_close == std::string::npos)
        fn_close = body.find("</function>", pos);
    size_t scan_end = (fn_close == std::string::npos) ? body.size() : fn_close;
    while (pos < scan_end) {
        size_t pk = body.find("<parameter=", pos);
        if (pk == std::string::npos || pk >= scan_end)
            break;
        pk += 11;
        size_t pk_end = body.find('>', pk);
        if (pk_end == std::string::npos || pk_end >= scan_end)
            break;
        std::string key = body.substr(pk, pk_end - pk);
        trim(key);
        size_t val_start = pk_end + 1;
        size_t pv_end = body.find("\n</parameter>", val_start);
        size_t pv_adv = 13;
        // A bare close tag right before the next <parameter= ends this value: the anchored find
        // would swallow that parameter ("offset" eating "path" = missing required argument).
        const size_t bare = body.find("</parameter>", val_start);
        const size_t after_bare = bare == std::string::npos ? bare
                                                            : body.find_first_not_of("\n\r\t ", bare + 12);
        if (bare < pv_end && after_bare != std::string::npos &&
            body.compare(after_bare, 11, "<parameter=") == 0) {
            pv_end = bare;
            pv_adv = 12;
        }
        if (pv_end == std::string::npos || pv_end > scan_end) {
            pv_end = body.find("</parameter>", val_start);
            pv_adv = 12;
        }
        if (pv_end == std::string::npos || pv_end > scan_end)
            break;
        // The template writes "<parameter=K>\n" + value + "\n</parameter>": only those newlines go
        // (as vLLM's qwen3_coder parser). "def " and a first line's indentation are the value.
        std::string val = body.substr(val_start, pv_end - val_start);
        if (val.starts_with("\r\n"))
            val.erase(0, 2);
        else if (val.starts_with('\n'))
            val.erase(0, 1);
        if (pv_adv == 12 && val.ends_with('\n'))  // a bare close tag: its newline is still in `val`
            val.pop_back();
        if (val.ends_with('\r'))
            val.pop_back();
        // Only a whole JSON scalar literal coerces; "600acab9" stays a string (#2103).
        // validate_tool_call restores `val` for string-typed params.
        json jv = parse_bounded(val);
        if (jv.is_discarded() || !(jv.is_number() || jv.is_boolean() || jv.is_null()))
            jv = val;
        tc.raw_params.emplace_back(key, val);
        args[key] = std::move(jv);
        pos = pv_end + pv_adv;
    }
    if (args.empty()) {
        // No <parameter=...>: the raw body is the freeform input (a custom tool such as Codex's
        // apply_patch, which responses.cpp wraps as {input}). Trailing stray close-tag lines go.
        std::string raw = body.substr(fn_end + 1, scan_end - fn_end - 1);
        trim(raw);
        while (raw.ends_with('>')) {
            const size_t ls = raw.rfind('\n');
            const std::string last = raw.substr(ls == std::string::npos ? 0 : ls + 1);
            if (!last.starts_with("</"))
                break;
            raw.erase(ls == std::string::npos ? 0 : ls);
            trim(raw);
        }
        if (!raw.empty()) {
            tc.raw_params.emplace_back("input", raw);
            args["input"] = raw;
            tc.freeform = true;
        }
    }
    tc.arguments = dump_safe(args);
    return true;
}

// re.finditer(r"<arg_key>(.*?)</arg_key>\s*<arg_value>(.*?)</arg_value>", DOTALL) of vLLM 0.33 glm47, keys
// stripped: complete pairs only, an unclosed or malformed tail is ignored (Flint closed a call with another
// format's tags after a complete pair, and the whole call fell back to text).
static std::vector<std::pair<std::string, std::string>> glm_arg_pairs(const std::string& body, size_t from) {
    constexpr const char* kWs = " \t\n\r\f\v";
    std::vector<std::pair<std::string, std::string>> out;
    for (size_t s = body.find("<arg_key>", from); s != std::string::npos;) {
        const size_t k0 = s + 9;
        size_t next = body.find("<arg_key>", s + 1);  // no match at s: the regex retries further on
        for (size_t e = body.find("</arg_key>", k0); e != std::string::npos;
             e = body.find("</arg_key>", e + 1)) {
            const size_t v = body.find_first_not_of(kWs, e + 10);
            if (v == std::string::npos || body.compare(v, 11, "<arg_value>") != 0)
                continue;  // .*? extends the key to the next </arg_key>
            const size_t v1 = body.find("</arg_value>", v + 11);
            if (v1 == std::string::npos)
                return out;  // no value closes after here: no later pair can match either
            const size_t ka = body.find_first_not_of(kWs, k0);
            const size_t kb = body.find_last_not_of(kWs, e - 1);
            out.emplace_back(ka >= e || kb < ka ? std::string() : body.substr(ka, kb - ka + 1),
                             body.substr(v + 11, v1 - v - 11));
            next = body.find("<arg_key>", v1 + 12);
            break;
        }
        s = next;
    }
    return out;
}

// GLM-4.x body: NAME<arg_key>K</arg_key><arg_value>V</arg_value>... As vLLM 0.33 glm47: the key is stripped,
// every value stays the emitted text; restore_raw_string_params types it from the tool schema (glm_args).
bool parse_glm_arg_key_call(const std::string& body, ParsedToolCall& tc) {
    const size_t first = body.find("<arg_key>");
    const size_t name_end = first == std::string::npos ? body.size() : first;
    const size_t a = body.find_first_not_of("\n\r\t ");
    const size_t b = body.find_last_not_of("\n\r\t ", name_end == 0 ? 0 : name_end - 1);
    if (a == std::string::npos || b == std::string::npos || a > b || a >= name_end)
        return false;
    tc.name = body.substr(a, b - a + 1);
    json args = json::object();
    for (const auto& [key, val] : glm_arg_pairs(body, first)) {
        tc.raw_params.emplace_back(key, val);
        args[key] = val;
    }
    tc.glm_args = true;
    tc.raw_body = body;
    tc.arguments = dump_safe(args);
    return true;
}

// Cohere2 action body: [{"tool_call_id": "0", "tool_name": NAME, "parameters": {...}}, ...].
bool parse_cohere_action_calls(const std::string& body, std::vector<ParsedToolCall>& out) {
    const json j = parse_bounded(body);
    if (j.is_discarded() || !j.is_array() || j.empty())
        return false;
    std::vector<ParsedToolCall> calls;
    for (const auto& e : j) {
        if (!e.is_object() || !e.contains("tool_name") || !e["tool_name"].is_string())
            return false;
        ParsedToolCall tc;
        tc.name = e["tool_name"].get<std::string>();
        tc.arguments = dump_safe(e.contains("parameters") ? e["parameters"] : json::object());
        if (tc.name.empty())
            return false;
        calls.push_back(std::move(tc));
    }
    for (auto& tc : calls)
        out.push_back(std::move(tc));
    return true;
}

namespace {
constexpr const char* kOpenTag = "<tool_call>";
constexpr size_t kOpenTagLen = 11;
constexpr const char* kCloseTag = "</tool_call>";
constexpr size_t kCloseTagLen = 12;

// text[a, b) is a whole call or blank: valid JSON, an XML or GLM body behind its last close tag, a bare name.
bool chatml_body_whole(const std::string& text, size_t a, size_t b) {
    std::string body = text.substr(a, b - a);
    body.erase(body.find_last_not_of("\n\r\t ") + 1);
    body.erase(0, body.find_first_not_of("\n\r\t "));
    if (body.starts_with('{') || body.starts_with('['))
        return !parse_bounded(body).is_discarded();
    return !body.contains('<') || body.ends_with("</function>") || body.ends_with("</parameter>") ||
           body.ends_with("</arg_value>");
}
}  // namespace

ChatmlBodyEnd find_chatml_body_end(const std::string& text, size_t start, size_t& scanned) {
    const size_t close = text.find(kCloseTag, start);
    for (size_t open = text.find(kOpenTag, std::max(start, scanned)); open < close;
         open = text.find(kOpenTag, scanned)) {
        if (chatml_body_whole(text, start, open))
            return {open, open, true};
        scanned = open + kOpenTagLen;
    }
    if (close == std::string::npos)
        return {};
    const size_t first_open = text.find(kOpenTag, start);
    if (first_open < close && !chatml_body_whole(text, start, close))
        return {first_open, first_open, false};
    return {close, close + kCloseTagLen, false};
}

std::pair<std::string, std::vector<ParsedToolCall>> parse_tool_calls_chatml(
    const std::string& text, std::atomic<int>& next_tool_call_id) {
    std::vector<ParsedToolCall> calls;
    std::string content;

    size_t pos = 0;
    size_t first_tag = text.find("<tool_call>");
    if (first_tag == std::string::npos) {
        return {text, {}};
    }

    // Content is everything before the first <tool_call>
    content = text.substr(0, first_tag);
    // Trim trailing whitespace
    auto last = content.find_last_not_of("\n\r\t ");
    if (last != std::string::npos)
        content = content.substr(0, last + 1);
    else
        content.clear();

    pos = first_tag;
    while (pos < text.size()) {
        size_t start = text.find("<tool_call>", pos);
        if (start == std::string::npos)
            break;
        start += 11;  // skip "<tool_call>"

        size_t scanned = start;
        const ChatmlBodyEnd end = find_chatml_body_end(text, start, scanned);
        if (end.pos == std::string::npos)
            break;

        std::string body = text.substr(start, end.pos - start);
        // Trim whitespace
        auto bs = body.find_first_not_of("\n\r\t ");
        auto be = body.find_last_not_of("\n\r\t ");
        if (bs != std::string::npos && be != std::string::npos)
            body = body.substr(bs, be - bs + 1);

        // Decodes the body through the shared streaming body-parser (ChatML JSON, then Qwen3.6 XML
        // fallback) so the streaming and non-streaming tool-call paths cannot drift. id set only on success.
        ParsedToolCall tc;
        std::vector<ParsedToolCall> action;
        if (!body.empty() && body[0] == '[' && parse_cohere_action_calls(body, action)) {
            for (auto& a : action) {
                a.id = next_call_id(next_tool_call_id);
                calls.push_back(std::move(a));
            }
        } else if (parse_stream_tool_body(body, /*gemma_body=*/false, /*fn_name=*/"", tc)) {
            tc.id = next_call_id(next_tool_call_id);
            calls.push_back(std::move(tc));
        }

        pos = end.next;
    }

    return {content, calls};
}

std::string chatml_tool_prompt(const json& tools) {
    // ChatML (Qwen3, Hermes) and every family without its own dialect: <tool_call> format.
    return "\n\n# Tools\n\n"
           "You may call one or more functions to assist with the user query.\n\n"
           "<tools>\n" +
           dump_safe(tools) +
           "\n</tools>\n\n"
           "For each function call, return a JSON object within <tool_call></tool_call> XML tags:\n"
           "<tool_call>\n"
           "{\"name\": \"function_name\", \"arguments\": {\"param\": \"value\"}}\n"
           "</tool_call>\n\n"
           "If no function call is needed, respond normally without any tool_call tags.";
}

ToolTagScan scan_tool_call_tag(const std::string& buf, bool gemma_native) {
    ToolTagScan r;
    constexpr const char* kChatml = "<tool_call>";
    constexpr size_t kChatmlLen = 11;
    constexpr const char* kGemma = "<|tool_call>";
    constexpr size_t kGemmaLen = 12;

    size_t chatml_pos = buf.find(kChatml);
    size_t gemma_pos = gemma_native ? buf.find(kGemma) : std::string::npos;
    if (chatml_pos != std::string::npos || gemma_pos != std::string::npos) {
        r.kind = ToolTagScan::Kind::OPEN;
        if (gemma_pos != std::string::npos && (chatml_pos == std::string::npos || gemma_pos < chatml_pos)) {
            r.content_len = gemma_pos;
            r.body_start = gemma_pos + kGemmaLen;
            r.close_tag = "<tool_call|>";
            r.gemma_body = true;
        } else {
            r.content_len = chatml_pos;
            r.body_start = chatml_pos + kChatmlLen;
            r.close_tag = "</tool_call>";
        }
        return r;
    }

    if (suffix_is_marker_prefix(buf, kChatml, kChatmlLen) ||
        (gemma_native && suffix_is_marker_prefix(buf, kGemma, kGemmaLen))) {
        r.kind = ToolTagScan::Kind::PARTIAL;
        return r;
    }
    r.kind = ToolTagScan::Kind::NONE;
    return r;
}

void chatml_render_call(std::string& out, const std::string& name, const std::string& args, bool xml) {
    if (xml) {
        // Qwen-Coder XML dialect: mirror the template's tool_calls branch (raw-text values,
        // non-strings stringified).
        out += "\n<tool_call>\n<function=" + name + ">\n";
        json args_json = parse_bounded(args);
        if (!args_json.is_discarded() && args_json.is_object()) {
            for (auto it = args_json.begin(); it != args_json.end(); ++it) {
                std::string val = it.value().is_string() ? it.value().get<std::string>()
                                                         : dump_safe(it.value());
                out += "<parameter=" + it.key() + ">\n" + val + "\n</parameter>\n";
            }
        }
        out += "</function>\n</tool_call>";
        return;
    }
    json call_obj = {{"name", name}, {"arguments", parse_bounded(args)}};
    if (call_obj["arguments"].is_discarded())
        call_obj["arguments"] = args;
    out += "\n<tool_call>\n" + dump_safe(call_obj) + "\n</tool_call>";
}

namespace {

std::pair<std::string, std::vector<ParsedToolCall>> parse_chatml(const std::string& text,
                                                                 std::atomic<int>& next_id,
                                                                 const std::vector<std::string>&) {
    return parse_tool_calls_chatml(text, next_id);
}

ToolTagScan scan_chatml(const std::string& buf) { return scan_tool_call_tag(buf, /*gemma_native=*/false); }

}  // namespace

// ChatML <tool_call>{"name","arguments"}</tool_call>; the only dialect with the JSON constraint envelope.
extern const ToolCallDialect kChatmlToolDialect = {
    .name = "chatml",
    .prompt = chatml_tool_prompt,
    .parse = parse_chatml,
    .scan = scan_chatml,
    .render_call = chatml_render_call,
    .tool_response = nullptr,
    .json_envelope_open = "<tool_call>\n",
    .json_envelope_close = "\n</tool_call>",
    .xml_body = true,
    .forced_envelope = nullptr,
    .native_token = nullptr,
    .tool_response_joins_assistant = false,
    .gate_open = "<tool_call>",
    .gate_close = "</tool_call>",
    .gate_tokens = true,
};

// Families without a tool dialect of their own: ChatML wire format, prompt hint only (no enforcement).
extern const ToolCallDialect kChatmlHintToolDialect = {
    .name = "chatml-hint",
    .prompt = chatml_tool_prompt,
    .parse = parse_chatml,
    .scan = scan_chatml,
    .render_call = chatml_render_call,
    .tool_response = nullptr,
    .json_envelope_open = nullptr,
    .json_envelope_close = nullptr,
    .xml_body = false,
    .forced_envelope = nullptr,
    .native_token = nullptr,
    .tool_response_joins_assistant = false,
    .gate_open = "<tool_call>",
    .gate_close = "</tool_call>",
    .gate_tokens = true,
};
