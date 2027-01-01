// Anthropic Messages API (/v1/messages) transforms.
// See anthropic.h for the public surface.

#include "tool_call.h"  // kCallIdPrefix
#include "anthropic.h"
#include "sampling_fields.h"
#include "spec_usage_keys.h"
#include "utils.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <random>
#include <string_view>

namespace imp_server::anthropic {

// ---------------------------------------------------------------------------
// Request: Anthropic Messages body -> OpenAI chat.completion body
// ---------------------------------------------------------------------------

namespace {

// Turn an Anthropic message `content` field (string | [content_block]) into
// the OpenAI content field (string | [OpenAI_part]).
json convert_message_content(const json& anth_content) {
    if (anth_content.is_string())
        return anth_content;
    if (!anth_content.is_array())
        return "";

    // Special case: a single text block collapses to a plain string, which
    // is what the OpenAI code path prefers.
    if (anth_content.size() == 1 && anth_content[0].is_object() &&
        anth_content[0].value("type", "") == "text") {
        return anth_content[0].value("text", "");
    }

    json oai_parts = json::array();
    for (const auto& block : anth_content) {
        std::string type = block.value("type", "");
        if (type == "text") {
            oai_parts.push_back({{"type", "text"}, {"text", block.value("text", "")}});
        } else if (type == "image" && block.contains("source")) {
            // Anthropic image blocks:
            //   {"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}
            //   {"type":"image","source":{"type":"url","url":"https://..."}}
            const auto& src = block["source"];
            std::string src_type = src.value("type", "");
            if (src_type == "base64") {
                std::string mime = src.value("media_type", "image/png");
                std::string data = src.value("data", "");
                std::string data_url = "data:";
                data_url += mime;
                data_url += ";base64,";
                data_url += data;
                oai_parts.push_back(
                    {{"type", "image_url"}, {"image_url", {{"url", data_url}}}});
            } else if (src_type == "url") {
                oai_parts.push_back({{"type", "image_url"}, {"image_url", {{"url", src.value("url", "")}}}});
            }
        } else if (type == "tool_use") {
            // Assistant message previously produced a tool_use block. The
            // OpenAI-equivalent is a tool_calls entry on the assistant turn,
            // handled one level up in the caller.
        } else if (type == "tool_result") {
            // See caller — tool_result blocks become an OpenAI `role: "tool"`
            // message, handled one level up.
        }
    }
    return oai_parts;
}

// Expand an Anthropic assistant turn that contains tool_use blocks into the
// OpenAI form (content string + tool_calls array) and push into `out`.
void push_assistant_turn(json& out, const json& anth_msg) {
    json oai_msg = {{"role", "assistant"}};
    std::string text_accum;
    json tool_calls = json::array();

    const auto& content = anth_msg["content"];
    if (content.is_string()) {
        oai_msg["content"] = content;
        out.push_back(oai_msg);
        return;
    }
    if (!content.is_array()) {
        oai_msg["content"] = "";
        out.push_back(oai_msg);
        return;
    }

    for (const auto& block : content) {
        std::string type = block.value("type", "");
        if (type == "text") {
            if (!text_accum.empty())
                text_accum += "\n";
            text_accum += block.value("text", "");
        } else if (type == "tool_use") {
            std::string id = block.value("id", "");
            std::string name = block.value("name", "");
            json input = block.value("input", json::object());
            tool_calls.push_back({
                {"id", id},
                {"type", "function"},
                {"function",
                 {
                     {"name", name},
                     {"arguments", dump_safe(input)},
                 }},
            });
        } else if (type == "thinking") {
            // Map Anthropic thinking blocks back onto OpenAI's
            // reasoning_content so a prior assistant turn's chain of
            // thought round-trips through the OpenAI code path.
            std::string th = block.value("thinking", "");
            // The signature is a digest of the text this server emitted with the block
            // (thinking_signature); never read on the way back in, so an edited/fabricated chain of
            // thought was replayed as the model's own (AUDIT_ARCH_2026 E-8). A block carrying one must
            // match it; a block without one is taken as-is.
            const std::string sig = block.value("signature", "");
            if (!sig.empty() && sig != thinking_signature(th))
                throw std::runtime_error(
                    "thinking block signature does not match its text (the block was edited after the "
                    "server produced it; resend it unchanged or drop the signature)");
            if (!th.empty()) {
                if (oai_msg.contains("reasoning_content"))
                    oai_msg["reasoning_content"] =
                        oai_msg["reasoning_content"].get<std::string>() + "\n" + th;
                else
                    oai_msg["reasoning_content"] = th;
            }
        }
    }
    oai_msg["content"] = text_accum.empty() ? json(nullptr) : json(text_accum);
    if (!tool_calls.empty())
        oai_msg["tool_calls"] = std::move(tool_calls);
    out.push_back(std::move(oai_msg));
}

// Expand an Anthropic user turn whose content has tool_result blocks into
// the OpenAI form (role: "tool" messages + optional regular user message).
void push_user_turn(json& out, const json& anth_msg) {
    const auto& content = anth_msg["content"];
    if (content.is_string()) {
        out.push_back({{"role", "user"}, {"content", content}});
        return;
    }
    if (!content.is_array()) {
        out.push_back({{"role", "user"}, {"content", ""}});
        return;
    }

    // Partition tool_result blocks from regular (text/image) blocks. Tool
    // results become OpenAI role="tool" messages; the rest stays on a user
    // turn.
    std::vector<json> tool_results;
    json other_parts = json::array();
    for (const auto& block : content) {
        std::string type = block.value("type", "");
        if (type == "tool_result") {
            // Anthropic tool_result.content can be string OR array of blocks (text and/or images).
            // Text collapses to a string for the OpenAI tool turn; IMAGE blocks can't ride a
            // role:"tool" message, so they're re-homed onto the trailing user turn with a marker tying them
            // back to this result (#1006, previously silently dropped).
            std::string body;
            int n_images = 0;
            if (block.contains("content")) {
                const auto& c = block["content"];
                if (c.is_string())
                    body = c.get<std::string>();
                else if (c.is_array()) {
                    for (const auto& p : c) {
                        if (!p.is_object())
                            continue;
                        const std::string ptype = p.value("type", "");
                        if (ptype == "text") {
                            if (!body.empty())
                                body += "\n";
                            body += p.value("text", "");
                        } else if (ptype == "image" && p.contains("source")) {
                            json tmp = json::array({p});
                            auto converted = convert_message_content(tmp);
                            // Counts what was actually re-homed, not what was offered:
                            // convert_message_content pushes
                            // nothing for a source that's neither base64 nor url, so counting the block would
                            // announce
                            // "1 image(s) follow" with no image following. Such a block is now refused at
                            // admission
                            // (anthropic_unreadable_block); this keeps the count honest if the allowlist
                            // widens.
                            if (converted.is_array())
                                for (const auto& img : converted) {
                                    other_parts.push_back(img);
                                    n_images++;
                                }
                        }
                    }
                }
            }
            if (n_images > 0) {
                if (!body.empty())
                    body += "\n";
                body += "[" + std::to_string(n_images) +
                        " image(s) from this tool result follow in the next user message]";
            }
            // is_error was read by nothing, so a failed tool call reached the model as an ordinary
            // successful result and the model proceeded as if it worked (#1557). OpenAI's role:"tool"
            // turn has no field for this - content IS the channel - so the failure is labelled in the text.
            if (block.value("is_error", false)) {
                body = body.empty() ? "[tool error]" : std::string("[tool error] ").append(body);
            }
            tool_results.push_back({
                {"role", "tool"},
                {"tool_call_id", block.value("tool_use_id", "")},
                {"content", body},
            });
        } else if (type == "text") {
            other_parts.push_back({{"type", "text"}, {"text", block.value("text", "")}});
        } else if (type == "image" && block.contains("source")) {
            // Reuse the message-content converter
            json tmp = json::array({block});
            auto converted = convert_message_content(tmp);
            if (converted.is_array()) {
                for (const auto& p : converted)
                    other_parts.push_back(p);
            }
        }
    }

    // Tool-result messages come first (they refer back to the preceding
    // assistant turn); then any leftover user content.
    for (auto& tr : tool_results)
        out.push_back(std::move(tr));
    if (!other_parts.empty()) {
        // Collapse a single text part to a bare string for readability
        if (other_parts.size() == 1 && other_parts[0].value("type", "") == "text") {
            out.push_back({{"role", "user"}, {"content", other_parts[0].value("text", "")}});
        } else {
            out.push_back({{"role", "user"}, {"content", other_parts}});
        }
    }
}

// Convert Anthropic tools[] entries (input_schema -> parameters) and wrap
// them into OpenAI tools[] entries.
json convert_tools(const json& anth_tools) {
    json out = json::array();
    if (!anth_tools.is_array())
        return out;
    for (const auto& t : anth_tools) {
        if (!t.is_object())
            continue;
        // Anthropic-defined (bash_20250124, text_editor_*) and server tools (web_search_*, code_execution_*)
        // carry no input_schema: they became a nameless-schema function the model could not use. 400.
        if (const std::string ty = t.contains("type") && t["type"].is_string() ? t["type"].get<std::string>()
                                                                               : "";
            !ty.empty() && ty != "custom") {
            const std::string why = "tool type \"" + ty +
                                    "\" is an Anthropic-defined or server tool; declare it as a custom tool "
                                    "with an input_schema";
            throw RouteUnsupported("tools", "/v1/messages", why.c_str());
        }
        json fn = {
            {"name", t.value("name", "")},
            {"description", t.value("description", "")},
            {"parameters", t.value("input_schema", json::object())},
        };
        // Anthropic strict tool use = OpenAI function.strict: with tool_choice auto the body FSM engages
        // once the model opens a call (collect_strict_tool_constraint).
        if (t.contains("strict") && t["strict"].is_boolean())
            fn["strict"] = t["strict"];
        out.push_back({{"type", "function"}, {"function", std::move(fn)}});
    }
    return out;
}

// Convert Anthropic tool_choice -> OpenAI tool_choice. Defaults to "auto".
json convert_tool_choice(const json& anth_choice) {
    if (anth_choice.is_null())
        return "auto";
    if (anth_choice.is_string())
        return anth_choice;  // user supplied OpenAI-style
    // An unknown shape or type ran as "auto" with 200 (2026-04-23 .. 2026-12-07): a caller demanding a
    // call got prose. 400, as chat (#3612) and /v1/responses (#3613) answer.
    if (!anth_choice.is_object() || (anth_choice.contains("type") && !anth_choice["type"].is_string()))
        throw RouteUnsupported("tool_choice", "/v1/messages",
                               "expected an object {\"type\": \"auto\" | \"any\" | \"tool\" | \"none\"}");

    std::string type = anth_choice.value("type", "auto");
    if (type == "auto")
        return "auto";
    if (type == "none")
        return "none";
    if (type == "any")
        return "required";  // "must call some tool"
    if (type == "tool") {
        if (!anth_choice.contains("name") || !anth_choice["name"].is_string() ||
            anth_choice["name"].get<std::string>().empty())
            throw RouteUnsupported("tool_choice", "/v1/messages", "type \"tool\" needs a non-empty \"name\"");
        return json{{"type", "function"}, {"function", {{"name", anth_choice["name"]}}}};
    }
    throw RouteUnsupported("tool_choice", "/v1/messages",
                           ("unknown type \"" + type + "\" (auto, any, tool, none)").c_str());
}

// Anthropic allows `system` as string OR [content_block]; collapse to text.
std::string flatten_system(const json& system_field) {
    if (system_field.is_null())
        return "";
    if (system_field.is_string())
        return system_field.get<std::string>();
    if (!system_field.is_array())
        return "";
    std::string out;
    for (const auto& block : system_field) {
        if (block.is_object() && block.value("type", "") == "text") {
            if (!out.empty())
                out += "\n";
            out += block.value("text", "");
        }
    }
    return out;
}

// Structured outputs: output_config.format (and the deprecated top-level output_format)
// {type: "json_schema", schema} -> OpenAI response_format json_schema. Read by nothing before, so the
// reply came back unconstrained with 200. Another format type is a 400; an explicit response_format wins.
void map_output_format_(const json& anth, json& oai) {
    const json* fmt = nullptr;
    if (anth.contains("output_config") && anth["output_config"].is_object() &&
        anth["output_config"].contains("format"))
        fmt = &anth["output_config"]["format"];
    else if (anth.contains("output_format"))
        fmt = &anth["output_format"];
    if (fmt == nullptr || fmt->is_null() || oai.contains("response_format"))
        return;
    if (!fmt->is_object() || fmt->value("type", "") != "json_schema" || !fmt->contains("schema") ||
        !(*fmt)["schema"].is_object())
        throw RouteUnsupported("output_config.format", "/v1/messages",
                               "only {\"type\":\"json_schema\",\"schema\":{...}} is served");
    oai["response_format"] = {{"type", "json_schema"},
                              {"json_schema",
                               {{"name", "output"}, {"schema", (*fmt)["schema"]}, {"strict", true}}}};
}

}  // namespace

// Any cache_control marker in this block array? Anthropic allows markers on system blocks,
// message content blocks, and tool definitions. `ttl` ("5m"/"1h") is accepted but not
// modeled: pins recycle via the FIFO pin budget, no local billing distinction.
static bool blocks_have_cache_marker(const json& blocks) {
    if (!blocks.is_array())
        return false;
    for (const auto& b : blocks)
        if (b.is_object() && b.contains("cache_control"))
            return true;
    return false;
}

// Any cache_control marker anywhere in the request? imp maps markers to prompt-KV pinning
// (block-granular prefix cache). The LAST marked system/message block additionally defines a
// per-breakpoint pin boundary (anthropic_to_openai_body, #1046).
static bool has_cache_control(const json& anth) {
    if (anth.contains("system") && blocks_have_cache_marker(anth["system"]))
        return true;
    if (anth.contains("tools") && blocks_have_cache_marker(anth["tools"]))
        return true;
    if (anth.contains("messages") && anth["messages"].is_array()) {
        for (const auto& m : anth["messages"])
            if (m.is_object() && m.contains("content") && blocks_have_cache_marker(m["content"]))
                return true;
    }
    return false;
}

std::string nearest_reasoning_effort(const std::string& want, const std::vector<std::string>& values) {
    static constexpr std::array<std::string_view, 5> kRank = {"low", "medium", "high", "xhigh", "max"};
    const auto* at = std::find(kRank.begin(), kRank.end(), want);
    if (at == kRank.end() || values.empty())
        return want;
    const auto listed = [&](std::string_view level) {
        return std::find(values.begin(), values.end(), level) != values.end();
    };
    for (const auto* up = at; up != kRank.end(); ++up)
        if (listed(*up))
            return std::string(*up);
    for (const auto* down = at; down != kRank.begin();)
        if (listed(*--down))
            return std::string(*down);
    return want;
}

json anthropic_to_openai_body(const json& anth) {
    refuse_chat_only_keys(anth, "/v1/messages");
    json oai = json::object();

    // Core fields ----------------------------------------------------------
    oai["model"] = anth.value("model", "");
    // Anthropic requires max_tokens; OpenAI's default is unbounded, but we
    // prefer to pass the user's intent through.
    if (anth.contains("max_tokens"))
        oai["max_tokens"] = anth["max_tokens"];
    else if (anth.contains("max_completion_tokens"))  // OpenAI spelling; max_tokens wins on this route
        oai["max_completion_tokens"] = anth["max_completion_tokens"];
    // Sampling fields (temperature ... cache_prompt), speculative, logit_bias, imp extensions (lora, ...):
    // kSamplingKeys rows with kViaMessages. thinking and cache_control below overwrite their fields.
    pass_sampling_keys(anth, kViaMessages, oai);
    if (anth.contains("stop_sequences"))
        oai["stop"] = anth["stop_sequences"];

    // Constrained decoding (guided_regex, guided_grammar, grammar, response_format, ...): imp/
    // vLLM/llama.cpp extensions with no Anthropic equivalent; the shim used to drop them, so the
    // same server honoured guided_regex on /v1/chat/completions and ignored it on /v1/messages, and
    // a malformed pattern went unrejected there too since admission never saw the field. Carried
    // through to fix both.
    for (const char* key : {"guided_regex", "guided_grammar", "grammar", "response_format"})
        if (anth.contains(key))
            oai[key] = anth[key];

    // output_config.effort: verbatim here, the handler maps it onto the loaded template's list.
    if (const std::string effort = requested_effort(anth); !effort.empty())
        oai["reasoning_effort"] = effort;
    map_output_format_(anth, oai);

    // Extended-thinking control as vLLM maps it (serving.py _handle_thinking): no `thinking` (or an
    // unknown type) sets nothing, the template default applies; disabled/between_tools sets
    // reasoning_effort "none" over output_config.effort, the handler swaps in the per-model
    // fallback; enabled/adaptive below. Until 2026-11 this dialect was opt-in (#1541) and dropped
    // what an opted-out model reasoned anyway: Inkling-2-Mini returned 6/30 empty replies.
    const bool thinking_requested = [&] {
        if (!anth.contains("thinking") || !anth["thinking"].is_object())
            return false;
        const std::string t = anth["thinking"].value("type", "");
        return t == "enabled" || t == "adaptive";
    }();
    if (thinking_disabled(anth)) {
        oai["reasoning_effort"] = "none";
    } else if (thinking_requested) {
        const auto& think = anth["thinking"];
        {
            // "adaptive" is what current SDKs send: the documented on-mode for 4.6+ models, which
            // reject budget_tokens outright. It used to fall through both branches and set nothing, so the
            // request silently ran at the server's default think_budget (#1560).
            oai["enable_thinking"] = true;
            if (think.contains("budget_tokens") && think["budget_tokens"].is_number()) {
                double budget = think["budget_tokens"].get<double>();
                // budget_tokens is an absolute token count upstream; imp's think_budget is a fraction of
                // max_tokens. With max_tokens absent (this server permits it) the fraction had no denominator
                // and the assignment was silently skipped. Falls back to the same default max the request
                // itself gets, keeping the two consistent.
                double max_tokens = anth.value("max_tokens", 0.0);
                if (max_tokens <= 0.0)
                    max_tokens = anth.value("max_completion_tokens", 0.0);
                // The fraction alone was floored at 3/4 of max_tokens (think_limit): 16384 of 32768 ran to
                // 24576.
                if (budget > 0.0)
                    oai["thinking_token_budget"] = budget < 2147483647.0 ? static_cast<int>(budget)
                                                                         : 2147483647;
                if (budget > 0.0 && max_tokens > 0.0) {
                    double frac = budget / max_tokens;
                    oai["think_budget"] = frac > 1.0 ? 1.0 : frac;
                } else if (budget <= 0.0) {
                    // budget_tokens 0 with type enabled is a contradiction the
                    // request states explicitly; honour the number.
                    oai["enable_thinking"] = false;
                    oai["think_budget"] = 0.0;
                }
            }
            // thinking.display is ignored, as in vLLM: reasoning always comes back as a thinking block.
        }
    }

    // Messages -------------------------------------------------------------
    json oai_messages = json::array();

    // cache_control breakpoint tracking: after converting a marked system/
    // message block, remember how many converted messages form the cacheable
    // prefix. The LAST marker wins (Anthropic caches everything before it).
    int cache_prefix_msgs = -1;

    // Prepend system as a role=system message. `system` is a top-level
    // field in Anthropic, not part of messages.
    std::string system_text = flatten_system(anth.value("system", json(nullptr)));

    // The Messages API has no "system" role and errors on one; imp accepted it and rendered it
    // as a USER turn (text reached the model, but with user semantics and no indication). Clients
    // ported from OpenAI (where the role is legal) write their system prompt exactly this way.
    // Fold only LEADING system messages into the system prompt; one appearing mid-conversation
    // keeps its existing handling.
    size_t leading_system = 0;
    if (anth.contains("messages") && anth["messages"].is_array()) {
        for (const auto& m : anth["messages"]) {
            if (!m.is_object() || m.value("role", "user") != "system")
                break;
            const std::string folded = flatten_system(m.value("content", json(nullptr)));
            if (!folded.empty()) {
                if (!system_text.empty())
                    system_text += "\n\n";
                system_text += folded;
            }
            leading_system++;
        }
    }

    if (!system_text.empty()) {
        oai_messages.push_back({{"role", "system"}, {"content", system_text}});
        if (anth.contains("system") && blocks_have_cache_marker(anth["system"]))
            cache_prefix_msgs = static_cast<int>(oai_messages.size());
    }

    if (anth.contains("messages") && anth["messages"].is_array()) {
        size_t idx = 0;
        for (const auto& m : anth["messages"]) {
            if (idx++ < leading_system)
                continue;  // already folded into the system prompt above
            std::string role = m.value("role", "user");
            if (role == "assistant") {
                push_assistant_turn(oai_messages, m);
            } else {
                // Anthropic uses "user" for both genuine user turns and
                // tool_result carriers; push_user_turn splits them.
                push_user_turn(oai_messages, m);
            }
            if (m.is_object() && m.contains("content") && blocks_have_cache_marker(m["content"]))
                cache_prefix_msgs = static_cast<int>(oai_messages.size());
        }
    }
    // Messages API: a trailing assistant turn is a prefill the reply continues.
    if (!oai_messages.empty()) {
        const json& last = oai_messages.back();
        if (last.value("role", "") == "assistant" && !last.contains("tool_calls") &&
            last.contains("content") && last["content"].is_string() &&
            last["content"].get<std::string>().find_first_not_of(" \t\n\r\f\v") != std::string::npos)
            oai["continue_final_message"] = true;
    }
    oai["messages"] = std::move(oai_messages);

    // Tools ----------------------------------------------------------------
    if (anth.contains("tools") && anth["tools"].is_array() && !anth["tools"].empty()) {
        oai["tools"] = convert_tools(anth["tools"]);
    }
    if (anth.contains("tool_choice")) {
        oai["tool_choice"] = convert_tool_choice(anth["tool_choice"]);
        // Anthropic expresses "one tool at a time" as tool_choice.disable_parallel_tool_use; maps
        // to the OpenAI parallel_tool_calls flag the (non-)streaming tool loops honor, so the
        // suppression actually reaches the /v1/messages path (#892).
        if (anth["tool_choice"].is_object() &&
            anth["tool_choice"].value("disable_parallel_tool_use", false)) {
            oai["parallel_tool_calls"] = false;
        }
    }

    // cache_control -> prompt-KV pinning (internal "cache_prompt", same field the OpenAI route
    // accepts directly). Per-breakpoint granularity (#1046): the last marked system/message block
    // bounds the pin via "cache_prefix_messages" (count of leading converted messages); a marker
    // on tools keeps the whole-prompt pin since tools render into the system preamble.
    if (has_cache_control(anth)) {
        oai["cache_prompt"] = true;
        bool tools_marked = anth.contains("tools") && blocks_have_cache_marker(anth["tools"]);
        if (!tools_marked && cache_prefix_msgs > 0)
            oai["cache_prefix_messages"] = cache_prefix_msgs;
    }

    return oai;
}

// ---------------------------------------------------------------------------
// Response: OpenAI chat.completion body -> Anthropic Messages body
// ---------------------------------------------------------------------------

std::string make_message_id(uint64_t counter) {
    // 64 random bits after the counter (S-10): the id addresses end_thinking, so it must not be guessable.
    std::random_device rd;
    const uint64_t rnd = (static_cast<uint64_t>(rd()) << 32) ^ rd();
    char buf[48];
    std::snprintf(buf, sizeof(buf), "msg_imp_%016llx%016llx", static_cast<unsigned long long>(counter),
                  static_cast<unsigned long long>(rnd));
    return std::string(buf);
}

std::string tool_call_id_to_anthropic(const std::string& openai_id) {
    // OpenAI-style id from imp: "call_imp_<counter>". Rewrite to Anthropic's
    // "toolu_..." prefix so well-behaved Anthropic clients accept it.
    if (openai_id.starts_with("toolu_"))
        return openai_id;  // already OK
    if (openai_id.starts_with(kCallIdPrefix)) {
        return std::string("toolu_") + openai_id.substr(kCallIdPrefix.size());
    }
    return std::string("toolu_") + openai_id;
}

std::string thinking_signature(const std::string& thinking) {
    // FNV-1a over the block text. Deterministic, so the same block signs the
    // same way on a retry, and cheap enough for the hot path.
    uint64_t h = 1469598103934665603ULL;
    for (unsigned char c : thinking) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    char buf[40];
    std::snprintf(buf, sizeof(buf), "imp_sig_%016llx", static_cast<unsigned long long>(h));
    return std::string(buf);
}

std::string requested_effort(const json& anth_body) {
    if (!anth_body.contains("output_config") || !anth_body["output_config"].is_object())
        return {};
    const json& oc = anth_body["output_config"];
    return oc.contains("effort") && oc["effort"].is_string() ? oc["effort"].get<std::string>()
                                                             : std::string{};
}

bool thinking_disabled(const json& anth_body) {
    if (!anth_body.contains("thinking") || !anth_body["thinking"].is_object())
        return false;
    const std::string t = anth_body["thinking"].value("type", "");
    return t == "disabled" || t == "between_tools";
}

std::string disabled_thinking_effort(bool harmony,
                                     const std::function<std::vector<int32_t>(const std::string&)>& render) {
    if (harmony)  // vLLM's Harmony renderer refuses "none" (online_renderer.py)
        return "low";
    const std::vector<int32_t> none_prompt = render("none");
    if (none_prompt.empty())
        return "low";
    for (const char* effort : {"low", "medium", "high", "xhigh", "max"})
        if (render(effort) == none_prompt)
            return "low";
    return "none";
}

const char* anthropic_stop_reason(const std::string& openai_finish, bool stop_sequence_matched) {
    if (openai_finish == "stop")
        return stop_sequence_matched ? "stop_sequence" : "end_turn";
    if (openai_finish == "length")
        return "max_tokens";
    if (openai_finish == "tool_calls")
        return "tool_use";
    // Anthropic's name for the same thing. "content_filter" is OpenAI's and is
    // not in Anthropic's stop_reason enum, so it used to pass through as an
    // unknown value.
    if (openai_finish == "content_filter")
        return "refusal";
    // "cancelled" is a client disconnect, "capacity" an admission refusal; neither is an
    // Anthropic stop_reason. "capacity" used to ship verbatim on the streaming path while
    // non-streaming answered 503 for the same condition (#1552). The stream can't change status
    // once message_start is out, so it ends the turn and reports the fault as an `error` event (#1553).
    return "end_turn";
}

json openai_to_anthropic_response(const json& oai, const std::string& anth_model,
                                  const std::string& stop_sequence) {
    // Pass through OpenAI error envelopes unchanged but flip the type.
    if (oai.contains("error")) {
        return {
            {"type", "error"},
            {"error", oai["error"]},
        };
    }

    // Dig into the first choice. The Anthropic Messages API has no `n`
    // parameter, so the engine only ever produces a single choice here.
    json choice = json::object();
    if (oai.contains("choices") && oai["choices"].is_array() && !oai["choices"].empty()) {
        choice = oai["choices"][0];
    }
    const json& msg = choice.contains("message") ? choice["message"] : json::object();

    // Build content[] blocks. Thinking first (Anthropic emits the thinking
    // block before the visible answer), then text, then tool_use entries.
    json content = json::array();
    if (msg.contains("reasoning_content") && msg["reasoning_content"].is_string()) {
        std::string thinking = msg["reasoning_content"].get<std::string>();
        if (!thinking.empty()) {
            // signature: Anthropic clients round-trip thinking blocks and expect the field. imp cannot
            // attest anything (not the model vendor), so this is a stable digest of the text (#1555):
            // proves the block came back unedited, nothing more.
            content.push_back(
                {{"type", "thinking"}, {"thinking", thinking}, {"signature", thinking_signature(thinking)}});
        }
    }
    if (msg.contains("content") && msg["content"].is_string()) {
        std::string text = msg["content"].get<std::string>();
        if (!text.empty()) {
            content.push_back({{"type", "text"}, {"text", text}});
        }
    }
    if (msg.contains("tool_calls") && msg["tool_calls"].is_array()) {
        for (const auto& tc : msg["tool_calls"]) {
            std::string id = tc.value("id", "");
            std::string name;
            json input = json::object();
            if (tc.contains("function") && tc["function"].is_object()) {
                name = tc["function"].value("name", "");
                if (tc["function"].contains("arguments")) {
                    const auto& args = tc["function"]["arguments"];
                    if (args.is_string()) {
                        input = parse_bounded(args.get<std::string>());
                        if (input.is_discarded())
                            input = json::object();
                    } else if (args.is_object()) {
                        input = args;
                    }
                }
            }
            content.push_back({
                {"type", "tool_use"},
                {"id", tool_call_id_to_anthropic(id)},
                {"name", name},
                {"input", input},
            });
        }
    }

    // Map finish_reason -> stop_reason.
    std::string finish = choice.value("finish_reason", "stop");
    std::string stop_reason = anthropic_stop_reason(finish, !stop_sequence.empty());

    json usage_out = {
        {"input_tokens", 0},
        {"output_tokens", 0},
    };
    if (oai.contains("usage") && oai["usage"].is_object()) {
        const auto& u = oai["usage"];
        int prompt_tokens = u.value("prompt_tokens", 0);
        usage_out["output_tokens"] = u.value("completion_tokens", 0);
        // OpenAI's cached_tokens and imp's cache_creation_tokens are subsets of prompt_tokens;
        // Anthropic reports the three parts side by side (split_prompt_usage).
        int cached = 0;
        int creation = 0;
        int evicted = 0;
        if (u.contains("prompt_tokens_details") && u["prompt_tokens_details"].is_object()) {
            cached = u["prompt_tokens_details"].value("cached_tokens", 0);
            creation = u["prompt_tokens_details"].value("cache_creation_tokens", 0);
            evicted = u["prompt_tokens_details"].value("evicted_tokens", 0);
        }
        const PromptUsage split = split_prompt_usage(prompt_tokens, cached, creation);
        usage_out["input_tokens"] = split.input;
        usage_out["cache_read_input_tokens"] = split.cache_read;
        usage_out["cache_creation_input_tokens"] = split.cache_creation;
        // imp extension (C-6): per-request speculation counters ride under the same vendor-prefixed
        // keys the OpenAI shape carries. Key list is shared (spec_usage_keys.h), not copied: a
        // hand-copied version once dropped imp_spec_emitted and the decline reason, reported only on
        // /v1/chat/completions.
        if (u.contains("completion_tokens_details") && u["completion_tokens_details"].is_object()) {
            imp_server::copy_spec_usage_keys(u["completion_tokens_details"], usage_out);
            // Anthropic's own name for the same number (their Responses-shaped
            // usage carries output_tokens_details.reasoning_tokens), so this
            // one is not imp-namespaced.
            if (u["completion_tokens_details"].contains("reasoning_tokens"))
                usage_out["output_tokens_details"] = {
                    {"reasoning_tokens", u["completion_tokens_details"]["reasoning_tokens"]}};
        }
        // Anthropic's usage shape has no slot for "we dropped context", so this
        // is an imp-namespaced extension rather than a guess at their schema.
        // Only present when eviction actually fired.
        if (evicted > 0)
            usage_out["imp_evicted_tokens"] = evicted;
    }

    // Use the OpenAI id if present; otherwise synthesize one.
    std::string id = oai.value("id", "");
    if (id.empty()) {
        id = make_message_id(static_cast<uint64_t>(oai.value("created", 0)));
    } else if (id.starts_with("chatcmpl")) {
        id = std::string("msg_") + id.substr(std::char_traits<char>::length("chatcmpl"));
    }

    json out = {
        {"id", id},
        {"type", "message"},
        {"role", "assistant"},
        {"content", std::move(content)},
        {"model", anth_model},
        {"stop_reason", std::move(stop_reason)},
        {"stop_sequence", stop_sequence.empty() ? json(nullptr) : json(stop_sequence)},
        {"usage", std::move(usage_out)},
    };
    // imp extension, same style as the imp_spec_* usage keys: the OpenAI choice
    // carries the exhaustion detail, and stop_reason has no member for it
    // either. Both transports and both dialects therefore say it the same way.
    if (choice.contains("imp_finish_detail") && choice["imp_finish_detail"].is_string())
        out["imp_finish_detail"] = choice["imp_finish_detail"];
    return out;
}

}  // namespace imp_server::anthropic
