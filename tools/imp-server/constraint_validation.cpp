// Admission-time validation of constrained-decoding requests. Split out of handlers.cpp (same
// reason as bearer_token_matches() in utils.cpp): the CPU test lane compiles this file but not
// handlers.cpp's engine/CUDA/httplib dependencies, so a rule only inside the real handler is a
// rule CI never checks.

#include "handlers_internal.h"
#include "utils.h"

#include "compute/regex_constrain.h"
#include "compute/gbnf_grammar.h"
#include "compute/json_schema.h"

#include <string>
#include <vector>

// A constraint imp can't compile used to be silently dropped and the request answered anyway
// (HTTP 200, free-form text, no signal it wasn't enforced, #1256). Constrained decoding is a
// guarantee, so an uncompilable pattern is a bad request, not a silent downgrade. Validated at
// admission rather than where the constrainer is built, since output().ensure_constraints() runs from
// prefill/decode where the only way to report this is aborting an already-accepted request. The
// same parsers the engine uses are called, so the two can't disagree about what's enforceable.
bool validate_constraints(const json& body, httplib::Response& res) {
    auto reject = [&res](const std::string& message) {
        res.status = 400;
        json err = {{"error", {{"message", message}, {"type", "invalid_request_error"}}}};
        res.set_content(dump_safe(err), "application/json");
        return false;
    };

    // Every spelling the parameter parser accepts, so validation cannot be
    // sidestepped by using the vLLM/llama.cpp aliases.
    std::string pattern, grammar, schema;
    bool json_format = false;
    if (body.contains("response_format") && body["response_format"].is_object()) {
        const auto& rf = body["response_format"];
        const std::string fmt = rf.value("type", "text");
        json_format = fmt == "json_object" || fmt == "json_schema";
        if (fmt == "json_schema" && rf.contains("json_schema") && rf["json_schema"].is_object()) {
            const auto& js = rf["json_schema"];
            if (js.contains("schema") && js["schema"].is_object())
                schema = dump_safe(js["schema"]);
        }
        if (fmt == "regex") {
            if (rf.contains("regex") && rf["regex"].is_string())
                pattern = rf["regex"].get<std::string>();
            else if (rf.contains("pattern") && rf["pattern"].is_string())
                pattern = rf["pattern"].get<std::string>();
        } else if (fmt == "grammar") {
            if (rf.contains("grammar") && rf["grammar"].is_string())
                grammar = rf["grammar"].get<std::string>();
            else if (rf.contains("gbnf") && rf["gbnf"].is_string())
                grammar = rf["gbnf"].get<std::string>();
        }
    }
    if (pattern.empty() && body.contains("guided_regex") && body["guided_regex"].is_string())
        pattern = body["guided_regex"].get<std::string>();
    if (grammar.empty() && body.contains("grammar") && body["grammar"].is_string())
        grammar = body["grammar"].get<std::string>();
    if (grammar.empty() && body.contains("guided_grammar") && body["guided_grammar"].is_string())
        grammar = body["guided_grammar"].get<std::string>();

    // One reply has one format; the engine would keep regex > grammar > JSON and drop the rest (B-225).
    if (int{json_format} + int{!pattern.empty()} + int{!grammar.empty()} > 1)
        return reject(
            "\"response_format\", \"guided_regex\" and \"grammar\" each constrain the whole reply: "
            "send one of them.");

    if (!pattern.empty()) {
        // Pattern-only init: no tokenizer needed, so this runs before a model
        // is touched and costs nothing on the happy path.
        imp::RegexConstrainer probe;
        if (!probe.init_pattern_only(pattern))
            return reject("\"" + pattern +
                          "\" cannot be enforced as a constraint: unsupported or malformed regex. "
                          "Lookaround, word boundaries, backreferences and interior anchors are not "
                          "supported; a pattern matching nothing is refused too.");
    }

    if (!grammar.empty()) {
        // compile, not parse_gbnf: the left-recursion check is the compiler's.
        imp::GbnfGrammar probe;
        std::string err;
        if (!probe.compile(grammar, &err))
            return reject("the GBNF grammar cannot be enforced as a constraint: " + err);
    }

    // A schema the parser can't build rejects for a narrow set of reasons (unresolvable/
    // unsupported $ref, non-JSON document). Previously logged and fell back to any-JSON, which
    // still looks like valid JSON while the requested structure was never enforced - harder to
    // notice than the regex case.
    // Deliberately NOT rejected: a schema the parser accepts but can't extract structure from
    // ({"type":"object"} with no properties, documented as meaning json_object) and an unknown
    // `type` (falls back to string) - those are tolerances, not failures.
    if (!schema.empty()) {
        std::string why;
        const auto root = imp::parse_json_schema(schema, &why);
        if (!root)
            return reject("the JSON schema cannot be enforced as a constraint: " + why +
                          ". Keywords this build cannot enforce are listed in docs/LIMITATIONS.md; "
                          "\"$ref\" resolves only local \"#/$defs/...\" and \"#/definitions/...\".");
        // A `pattern` the regex engine cannot compile left its string unconstrained and the
        // request answered 200: same contract as the top-level regex above.
        if (const std::string* bad = imp::first_unenforced_pattern(root.get()))
            return reject("the JSON schema cannot be enforced as a constraint: \"pattern\" \"" + *bad +
                          "\" is an unsupported or malformed regex, or matches nothing. Lookaround, named "
                          "groups, word boundaries and backreferences are not supported.");
    }

    return true;
}

// A content part this server cannot read (video_url, malformed image_url) must be rejected,
// not silently dropped: a 200 answering unread input looks identical to a real answer.
// Checked at admission; compiled in the CPU-only lane so the rule runs in CI.
bool validate_content_parts(const json& body, httplib::Response& res) {
    if (!body.contains("messages") || !body["messages"].is_array())
        return true;
    for (const auto& msg : body["messages"]) {
        if (!msg.is_object() || !msg.contains("content") || !msg["content"].is_array())
            continue;
        for (const auto& part : msg["content"]) {
            if (!part.is_object())
                continue;
            const std::string type = part.value("type", "");
            if (type == "text")
                continue;
            if (type == "image_url" && part.contains("image_url"))
                continue;
            // Client-sampled video frames (Qwen3-VL); count and frame rules live in the parser.
            if (type == "video" && part.contains("video") && part["video"].is_array())
                continue;
            // OpenAI audio input: {"input_audio": {"data": base64, "format": "wav"}}; format rules in the
            // parser.
            if (type == "input_audio" && part.contains("input_audio") && part["input_audio"].is_object())
                continue;
            res.status = 400;
            json err = {
                {"error",
                 {{"message", "unsupported content part \"" +
                                  (type.empty() ? std::string("(missing type)") : type) +
                                  "\": this endpoint reads \"text\", \"image_url\", \"input_audio\" and "
                                  "\"video\" (array of frame URLs) parts"},
                  {"type", "invalid_request_error"}}}};
            res.set_content(dump_safe(err), "application/json");
            return false;
        }
    }
    return true;
}

// Anthropic dialect equivalent of the OpenAI content-part check (id 441).
// Allowlist = what anthropic_to_openai_body converts: text, image, tool_use, thinking,
// tool_result; redacted_thinking passes through. Runs before conversion silently drops unknowns.
namespace {

// An `image` block converts only from a `base64` or a `url` source; every other
// source pushes nothing at all. Shared by both levels, because the converter
// uses the same routine for both.
bool anthropic_image_is_readable(const json& block, std::string& why) {
    const std::string src = block.contains("source") && block["source"].is_object()
                                ? block["source"].value("type", "")
                                : "";
    if (src == "base64" || src == "url")
        return true;
    why = "image block with source type \"" + (src.empty() ? std::string("(missing)") : src) +
          "\": this endpoint reads \"base64\" and \"url\" image sources";
    return false;
}

// tool_result.content array: only text/image blocks are read downstream (push_user_turn).
// An unguarded unreadable block leaves the tool body empty, so the model answers 200 on nothing.
bool anthropic_tool_result_unreadable(const json& block, std::string& why) {
    if (!block.contains("content"))
        return false;
    const auto& c = block["content"];
    if (!c.is_array())  // a plain string is the common shape and converts whole
        return false;
    for (const auto& p : c) {
        if (!p.is_object())
            continue;
        const std::string ptype = p.value("type", "");
        if (ptype == "text")
            continue;
        if (ptype == "image") {
            if (anthropic_image_is_readable(p, why))
                continue;
            why.insert(0, "inside a tool_result: ");
            return true;
        }
        why = "unsupported block \"" + (ptype.empty() ? std::string("(missing type)") : ptype) +
              "\" inside a tool_result: this endpoint reads \"text\" and \"image\" there";
        return true;
    }
    return false;
}

// system field allowlist matches flatten_system: string, or array of text blocks; other shapes
// silently become "" and the whole system prompt is lost.
bool anthropic_system_unreadable(const json& system_field, std::string& why) {
    if (system_field.is_null() || system_field.is_string())
        return false;
    if (!system_field.is_array()) {
        why = "\"system\" must be a string or an array of text blocks";
        return true;
    }
    for (const auto& block : system_field) {
        if (!block.is_object()) {
            why = "\"system\" array holds a non-object entry; it takes text blocks";
            return true;
        }
        const std::string type = block.value("type", "");
        if (type == "text")
            continue;
        why = "unsupported \"system\" block \"" + (type.empty() ? std::string("(missing type)") : type) +
              "\": this field takes \"text\" blocks only";
        return true;
    }
    return false;
}

}  // namespace

bool anthropic_unreadable_block(const json& body, std::string& why) {
    if (body.contains("system") && anthropic_system_unreadable(body["system"], why))
        return true;
    if (!body.contains("messages") || !body["messages"].is_array())
        return false;
    // Leading run of system-role messages folds into the system prompt via flatten_system and uses
    // its allowlist; a system message after the first turn is an ordinary message (keeps images).
    bool still_leading = true;
    for (const auto& msg : body["messages"]) {
        const bool is_leading_system = still_leading && msg.is_object() &&
                                       msg.value("role", "user") == "system";
        if (!is_leading_system)
            still_leading = false;
        if (!msg.is_object() || !msg.contains("content"))
            continue;
        if (is_leading_system) {
            if (anthropic_system_unreadable(msg["content"], why))
                return true;
            continue;
        }
        if (!msg["content"].is_array())
            continue;
        for (const auto& block : msg["content"]) {
            if (!block.is_object())
                continue;
            const std::string type = block.value("type", "");
            if (type == "text" || type == "tool_use" || type == "thinking" || type == "redacted_thinking")
                continue;
            if (type == "tool_result") {
                if (anthropic_tool_result_unreadable(block, why))
                    return true;
                continue;
            }
            if (type == "image") {
                if (anthropic_image_is_readable(block, why))
                    continue;
                return true;
            }
            why = "unsupported content block \"" + (type.empty() ? std::string("(missing type)") : type) +
                  "\": this endpoint reads \"text\", \"image\", \"tool_use\", \"tool_result\" and "
                  "\"thinking\" blocks";
            return true;
        }
    }
    return false;
}

// tool_choice naming a tool absent from `tools`, or requiring a call with no tools at all, is a
// contradictory request: 400, not a degrade-to-prompt-hint (OpenAI parity).
bool validate_tool_choice(const json& body, httplib::Response& res) {
    auto reject = [&res](const std::string& message) {
        res.status = 400;
        json err = {{"error", {{"message", message}, {"type", "invalid_request_error"}}}};
        res.set_content(dump_safe(err), "application/json");
        return false;
    };

    // tools[] of a type other than function (OpenAI "custom" freeform tools) were read by no consumer:
    // the model never saw them and answered as if no tool existed, at 200. /v1/responses maps custom
    // tools itself and hands only functions on, so this sees chat bodies.
    if (body.contains("tools") && body["tools"].is_array())
        for (const auto& t : body["tools"])
            if (t.is_object() && t.contains("type") && t["type"].is_string() && t["type"] != "function")
                return reject("unsupported \"tools\" entry of type \"" + t["type"].get<std::string>() +
                              "\" (only {\"type\":\"function\",\"function\":{...}} is served)");

    if (!body.contains("tool_choice"))
        return true;

    const json& tc = body["tool_choice"];
    const bool has_tools = body.contains("tools") && body["tools"].is_array() && !body["tools"].empty();

    // "none" is satisfiable without tools; "auto" is a no-op there.
    if (tc.is_string()) {
        const std::string s = tc.get<std::string>();
        if (s == "required" && !has_tools)
            return reject("\"tool_choice\": \"required\" needs a non-empty \"tools\" array");
        // Any other string ran as "auto" (B-179 T-5); OpenAI and vLLM accept these three only.
        if (s != "auto" && s != "none" && s != "required")
            return reject("unsupported \"tool_choice\" \"" + s +
                          "\" (auto, none, required, or a named function)");
        return true;
    }

    // A typed object this server cannot honour ({"type":"allowed_tools","allowed_tools":{"mode":
    // "required"}}, "custom") ran as "auto": a caller demanding a call got prose with 200 (Qwen4,
    // 0/3 calls). 400, as /v1/responses answers the same shape.
    if (tc.is_object() && tc.contains("type") && tc["type"].is_string() && tc["type"] != "function")
        return reject("unsupported \"tool_choice\" type \"" + tc["type"].get<std::string>() +
                      "\" (a string, or {\"type\":\"function\",\"function\":{\"name\":...}})");
    if (!tc.is_object())
        return reject("\"tool_choice\" must be a string or an object");
    // A function choice without a name forced nothing and ran as "auto" with 200.
    const json* fn = tc.contains("function") ? &tc["function"] : nullptr;
    if (!fn || !fn->is_object() || !fn->contains("name") || !(*fn)["name"].is_string() ||
        (*fn)["name"].get<std::string>().empty())
        return reject("\"tool_choice\" of type \"function\" needs \"function\": {\"name\": ...}");
    const std::string want = (*fn)["name"].get<std::string>();
    if (!has_tools)
        return reject("\"tool_choice\" names the function \"" + want +
                      "\" but the request carries no \"tools\"");
    int listed = 0;
    for (const auto& t : body["tools"]) {
        if (t.is_object() && t.contains("function") && t["function"].is_object() &&
            t["function"].value("name", "") == want)
            ++listed;
    }
    // Listed twice: the forced-envelope collector cannot pick one and fell back to a prompt hint (200).
    if (listed > 1)
        return reject("\"tool_choice\" names the function \"" + want + "\", which \"tools\" lists " +
                      std::to_string(listed) + " times");
    if (listed == 1)
        return true;
    return reject("\"tool_choice\" names the function \"" + want +
                  "\", which is not among the tools in this request");
}
