#include "model/chat_template.h"
#include "core/logging.h"
#include "core/process_diag.h"
#include "model/chat_data_marks.h"

#include <algorithm>
#include <functional>
#include <string_view>
#include <utility>

namespace imp {

const char* chat_template_family_name(ChatTemplateFamily family) {
    switch (family) {
        case ChatTemplateFamily::RAW:
            return "raw";
        case ChatTemplateFamily::CHATML:
            return "chatml";
        case ChatTemplateFamily::LLAMA2:
            return "llama2";
        case ChatTemplateFamily::MISTRAL_V3:
            return "mistral_v3";
        case ChatTemplateFamily::LLAMA3:
            return "llama3";
        case ChatTemplateFamily::NEMOTRON:
            return "nemotron";
        case ChatTemplateFamily::GEMMA:
            return "gemma";
        case ChatTemplateFamily::DEEPSEEK_R1:
            return "deepseek_r1";
        case ChatTemplateFamily::PHI:
            return "phi";
        case ChatTemplateFamily::HARMONY:
            return "harmony";
        case ChatTemplateFamily::MUSE:
            return "muse";
    }
    return "unknown";
}

ChatTemplateFamily ChatTemplate::detect_family(const std::string& jinja2_str) {
    if (jinja2_str.empty())
        return ChatTemplateFamily::RAW;

    // Order matters: check more specific patterns first
    if (jinja2_str.contains("<|im_start|>"))
        return ChatTemplateFamily::CHATML;
    if (jinja2_str.contains("<|start_header_id|>"))
        return ChatTemplateFamily::LLAMA3;
    if (jinja2_str.contains("<start_of_turn>"))
        return ChatTemplateFamily::GEMMA;
    // Gemma-4 uses <|turn> instead of <start_of_turn>
    if (jinja2_str.contains("<|turn>"))
        return ChatTemplateFamily::GEMMA;
    // Mistral V3-Tekken adds [TOOL_CALLS]/[AVAILABLE_TOOLS]/[TOOL_RESULTS] on the V1/V2 [INST]
    // core. Check before the LLAMA2 [INST] fallback so newer Mistrals are not misclassified.
    if (jinja2_str.contains("[TOOL_CALLS]") || jinja2_str.contains("[AVAILABLE_TOOLS]"))
        return ChatTemplateFamily::MISTRAL_V3;
    if (jinja2_str.contains("[INST]"))
        return ChatTemplateFamily::LLAMA2;
    if (jinja2_str.contains("<extra_id_0>"))
        return ChatTemplateFamily::NEMOTRON;
    // DeepSeek R1: fullwidth vertical bars ｜ (U+FF5C = \xef\xbd\x9c)
    if (jinja2_str.contains("\xef\xbd\x9c"
                            "User"
                            "\xef\xbd\x9c"))
        return ChatTemplateFamily::DEEPSEEK_R1;
    // Muse Glimmer: atem calls between <|eom|> / <|eot|> messages.
    if (jinja2_str.contains("<atem:function_calls>") && jinja2_str.contains("<|eom|>"))
        return ChatTemplateFamily::MUSE;
    // Harmony (gpt-oss): <|channel|> is unique to the format. Must be checked
    // BEFORE Phi — the Harmony template also contains the literal <|end|>.
    if (jinja2_str.contains("<|channel|>"))
        return ChatTemplateFamily::HARMONY;
    // Phi: <|end|> is literal in the Jinja2 template (role tags are dynamic)
    if (jinja2_str.contains("<|end|>"))
        return ChatTemplateFamily::PHI;

    return ChatTemplateFamily::RAW;
}

// imp's Jinja2 engine has no {% generation %}/{% endgeneration %} tags (HF loss-masking ext).
// Phi-4-reasoning places them inside the assistant branch; the unknown tag derails nesting so
// add_generation_prompt is dropped and the model emits role markers as text. Strip first.
static std::string strip_generation_tags(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '{' && i + 1 < s.size() && s[i + 1] == '%') {
            size_t close = s.find("%}", i + 2);
            if (close != std::string::npos) {
                std::string inner = s.substr(i + 2, close - (i + 2));
                size_t a = inner.find_first_not_of(" \t\r\n-");
                size_t b = inner.find_last_not_of(" \t\r\n-");
                std::string kw = (a == std::string::npos) ? std::string() : inner.substr(a, b - a + 1);
                if (kw == "generation" || kw == "endgeneration") {
                    i = close + 2;  // drop the whole tag, render its inner body as-is
                    continue;
                }
            }
        }
        out.push_back(s[i++]);
    }
    return out;
}

// Templates that switch thinking in their own system turn, so no Qwen3 "/no_think" suffix: Bailing
// (Ling-3.0) by "detailed thinking on/off", Gemma-4 by <|think|> (HF adds no suffix, B-178), Muse by effort.
static bool own_think_switch(ChatTemplateFamily family, const std::string& jinja_str) {
    return family == ChatTemplateFamily::GEMMA || family == ChatTemplateFamily::MUSE ||
           (jinja_str.contains("<role>SYSTEM</role>") && jinja_str.contains("detailed thinking "));
}

bool ChatTemplate::init_harmony_(const Tokenizer& tokenizer) {
    hm_start_id_ = tokenizer.find_token("<|start|>");
    hm_end_id_ = tokenizer.find_token("<|end|>");
    hm_message_id_ = tokenizer.find_token("<|message|>");
    hm_channel_id_ = tokenizer.find_token("<|channel|>");
    hm_return_id_ = tokenizer.find_token("<|return|>");
    hm_call_id_ = tokenizer.find_token("<|call|>");
    if (hm_start_id_ < 0 || hm_end_id_ < 0 || hm_message_id_ < 0 || hm_channel_id_ < 0 || hm_return_id_ < 0) {
        IMP_LOG_WARN(
            "Harmony template: missing tokens "
            "(start=%d, end=%d, message=%d, channel=%d, return=%d), falling back to raw",
            hm_start_id_, hm_end_id_, hm_message_id_, hm_channel_id_, hm_return_id_);
        return false;
    }
    // Final-channel answer ends with <|return|>; tool calls end with <|call|>. <|end|> is NOT a
    // stop token: it separates the analysis message from the final message in one assistant turn.
    stop_token_ids_.push_back(hm_return_id_);
    if (hm_call_id_ >= 0)
        stop_token_ids_.push_back(hm_call_id_);
    return true;
}

bool ChatTemplate::init_muse_(const Tokenizer& tokenizer) {
    hm_message_id_ = tokenizer.find_token("<|message|>");
    const int32_t start = tokenizer.find_token("<|start|>");
    const int32_t eom = tokenizer.find_token("<|eom|>");
    const int32_t eot = tokenizer.find_token("<|eot|>");
    if (std::min({hm_message_id_, start, eom, eot}) < 0 || !use_jinja_) {
        IMP_LOG_WARN(
            "Muse template: missing tokens (start=%d, message=%d, eom=%d, eot=%d) or no Jinja "
            "template (%d), falling back to raw",
            start, hm_message_id_, eom, eot, use_jinja_ ? 1 : 0);
        return false;
    }
    // <|eom|> ends one message and the same assistant turn goes on: never a stop token.
    stop_token_ids_.push_back(eot);
    return true;
}

bool ChatTemplate::init(ChatTemplateFamily family, const Tokenizer& tokenizer, const std::string& jinja_str) {
    family_ = family;
    stop_token_ids_.clear();
    use_jinja_ = false;
    mentions_thinking_ = false;  // resolved below once the Jinja engine is up
    tool_xml_dialect_ = false;
    own_think_switch_ = own_think_switch(family, jinja_str);
    parse_effort_spec_("");
    renders_response_format_ = false;

    // Try Jinja2 rendering if template string provided
    if (!jinja_str.empty()) {
        std::string cleaned = strip_generation_tags(jinja_str);
        auto tpl = std::make_shared<jinja::Template>();
        if (tpl->parse(cleaned)) {
            jinja_tpl_ = std::move(tpl);
            use_jinja_ = true;
            build_control_token_map(tokenizer);
            IMP_LOG_INFO("Chat template: using Jinja2 engine");
            // Think evidence: template exposes enable_thinking (Qwen3 hybrid/3.6/Nemotron), or a fresh
            // render emits "<think>" (Phi-4, DeepSeek-R1). Raw substring match is not enough:
            // Qwen3-*-Instruct-2507 mentions <think> only when re-rendering past turns, never fresh ones.
            mentions_thinking_ = jinja_str.contains("enable_thinking");
            if (!mentions_thinking_ && jinja_str.contains("<think>"))
                mentions_thinking_ = probe_render_mentions_think(tokenizer);
            // Qwen-Coder/Qwen3.6 XML tool-call dialect: <function=NAME><parameter=KEY> raw-text bodies.
            // Constrained enforcement must use the XML grammar; the JSON body FSM mangles multi-line args.
            // Source substring is only a prefilter; probe_render_teaches_xml_tools confirms the render.
            tool_xml_dialect_ = jinja_str.contains("<parameter=") && jinja_str.contains("<function=") &&
                                probe_render_teaches_xml_tools(tokenizer);
            // Served as /v1/models meta.reasoning_effort (model/reasoning_effort_spec.h).
            parse_effort_spec_(jinja_str);
            renders_response_format_ = jinja_str.contains("response_format");
        } else {
            IMP_LOG_WARN("Jinja2 parse failed (%s), falling back to hardcoded template",
                         tpl->error().c_str());
        }
    }

    if (family_ == ChatTemplateFamily::RAW && !use_jinja_) {
        return true;
    }

    bos_id_ = static_cast<int32_t>(tokenizer.bos_id());

    switch (family_) {
        case ChatTemplateFamily::CHATML: {
            im_start_id_ = tokenizer.find_token("<|im_start|>");
            im_end_id_ = tokenizer.find_token("<|im_end|>");
            if (im_start_id_ < 0 || im_end_id_ < 0) {
                IMP_LOG_WARN(
                    "ChatML template: missing special tokens "
                    "(im_start=%d, im_end=%d), falling back to raw",
                    im_start_id_, im_end_id_);
                family_ = ChatTemplateFamily::RAW;
                return false;
            }
            stop_token_ids_.push_back(im_end_id_);
            break;
        }
        case ChatTemplateFamily::LLAMA3: {
            start_header_id_ = tokenizer.find_token("<|start_header_id|>");
            end_header_id_ = tokenizer.find_token("<|end_header_id|>");
            eot_id_ = tokenizer.find_token("<|eot_id|>");
            if (start_header_id_ < 0 || end_header_id_ < 0 || eot_id_ < 0) {
                IMP_LOG_WARN(
                    "Llama3 template: missing special tokens "
                    "(start_header=%d, end_header=%d, eot=%d), falling back to raw",
                    start_header_id_, end_header_id_, eot_id_);
                family_ = ChatTemplateFamily::RAW;
                return false;
            }
            stop_token_ids_.push_back(eot_id_);
            break;
        }
        case ChatTemplateFamily::LLAMA2:
        case ChatTemplateFamily::MISTRAL_V3: {
            // V1/V2/V3 share [INST]/[/INST]. V3's tool-call markers render via the Jinja2 path when
            // present in chat_template.jinja; the hardcoded apply method only handles the message frame.
            inst_start_id_ = tokenizer.find_token("[INST]");
            inst_end_id_ = tokenizer.find_token("[/INST]");
            if (inst_start_id_ < 0 || inst_end_id_ < 0) {
                IMP_LOG_WARN(
                    "Mistral/Llama2 template: missing special tokens "
                    "(inst_start=%d, inst_end=%d), falling back to raw",
                    inst_start_id_, inst_end_id_);
                family_ = ChatTemplateFamily::RAW;
                return false;
            }
            stop_token_ids_.push_back(static_cast<int32_t>(tokenizer.eos_id()));
            break;
        }
        case ChatTemplateFamily::NEMOTRON: {
            extra_id_0_ = tokenizer.find_token("<extra_id_0>");
            extra_id_1_ = tokenizer.find_token("<extra_id_1>");
            if (extra_id_0_ < 0 || extra_id_1_ < 0) {
                IMP_LOG_WARN(
                    "Nemotron template: missing special tokens "
                    "(extra_id_0=%d, extra_id_1=%d), falling back to raw",
                    extra_id_0_, extra_id_1_);
                family_ = ChatTemplateFamily::RAW;
                return false;
            }
            stop_token_ids_.push_back(extra_id_1_);
            break;
        }
        case ChatTemplateFamily::GEMMA: {
            start_of_turn_id_ = tokenizer.find_token("<start_of_turn>");
            end_of_turn_id_ = tokenizer.find_token("<end_of_turn>");
            // Gemma-4 uses different token names: <|turn> / <turn|>
            if (start_of_turn_id_ < 0)
                start_of_turn_id_ = tokenizer.find_token("<|turn>");
            if (end_of_turn_id_ < 0)
                end_of_turn_id_ = tokenizer.find_token("<turn|>");
            if (start_of_turn_id_ < 0 || end_of_turn_id_ < 0) {
                IMP_LOG_WARN(
                    "Gemma template: missing special tokens "
                    "(start_of_turn=%d, end_of_turn=%d), falling back to raw",
                    start_of_turn_id_, end_of_turn_id_);
                family_ = ChatTemplateFamily::RAW;
                return false;
            }
            stop_token_ids_.push_back(end_of_turn_id_);
            stop_token_ids_.push_back(static_cast<int32_t>(tokenizer.eos_id()));

            // Vision tokens (Gemma-3/Gemma-4 multimodal), resolved from vocabulary; -1 disables vision.
            // Gemma-3: <start_of_image>/<image_soft_token>/<end_of_image>. Gemma-4:
            // <|image>/<|image|>/<image|>.
            boi_id_ = tokenizer.find_token("<start_of_image>");
            if (boi_id_ < 0)
                boi_id_ = tokenizer.find_token("<|image>");
            eoi_id_ = tokenizer.find_token("<end_of_image>");
            if (eoi_id_ < 0)
                eoi_id_ = tokenizer.find_token("<image|>");
            img_soft_token_id_ = tokenizer.find_token("<image_soft_token>");
            if (img_soft_token_id_ < 0)
                img_soft_token_id_ = tokenizer.find_token("<|image|>");
            break;
        }
        case ChatTemplateFamily::DEEPSEEK_R1: {
            ds_user_id_ = tokenizer.find_token(
                "<\xef\xbd\x9c"
                "User\xef\xbd\x9c>");
            ds_assistant_id_ = tokenizer.find_token(
                "<\xef\xbd\x9c"
                "Assistant\xef\xbd\x9c>");
            ds_eos_id_ = tokenizer.find_token(
                "<\xef\xbd\x9c"
                "end\xe2\x96\x81"
                "of\xe2\x96\x81"
                "sentence\xef\xbd\x9c>");
            if (ds_user_id_ < 0 || ds_assistant_id_ < 0 || ds_eos_id_ < 0) {
                IMP_LOG_WARN(
                    "DeepSeek R1 template: missing tokens "
                    "(user=%d, asst=%d, eos=%d), falling back to raw",
                    ds_user_id_, ds_assistant_id_, ds_eos_id_);
                family_ = ChatTemplateFamily::RAW;
                return false;
            }
            stop_token_ids_.push_back(ds_eos_id_);
            break;
        }
        case ChatTemplateFamily::PHI: {
            phi_user_id_ = tokenizer.find_token("<|user|>");
            phi_assistant_id_ = tokenizer.find_token("<|assistant|>");
            phi_end_id_ = tokenizer.find_token("<|end|>");
            if (phi_user_id_ < 0 || phi_assistant_id_ < 0 || phi_end_id_ < 0) {
                IMP_LOG_WARN(
                    "Phi template: missing tokens "
                    "(user=%d, asst=%d, end=%d), falling back to raw",
                    phi_user_id_, phi_assistant_id_, phi_end_id_);
                family_ = ChatTemplateFamily::RAW;
                return false;
            }
            stop_token_ids_.push_back(phi_end_id_);
            break;
        }
        case ChatTemplateFamily::HARMONY:
            if (!init_harmony_(tokenizer)) {
                family_ = ChatTemplateFamily::RAW;
                return false;
            }
            break;
        case ChatTemplateFamily::MUSE:
            if (!init_muse_(tokenizer)) {
                family_ = ChatTemplateFamily::RAW;
                return false;
            }
            break;
        default:
            break;
    }

    // Extract default system message from Jinja template (if any).
    // Many models embed a default system prompt that's injected when the user
    // doesn't provide one (e.g. Nanbeige, Qwen).
    const std::string& jinja = tokenizer.chat_template_str();
    if (!jinja.empty()) {
        const std::string sys_prefix = "<|im_start|>system\n";
        size_t pos = 0;
        while ((pos = jinja.find(sys_prefix, pos)) != std::string::npos) {
            size_t content_start = pos + sys_prefix.size();
            size_t content_end = jinja.find("<|im_end|>", content_start);
            if (content_end == std::string::npos)
                break;

            std::string candidate = jinja.substr(content_start, content_end - content_start);
            // Skip entries that reference Jinja variables (user-provided messages)
            if (!candidate.contains("messages") && !candidate.contains("{{") &&
                !candidate.contains("content") && !candidate.empty()) {
                default_system_message_ = candidate;
                IMP_LOG_INFO("Default system message: %.40s%s", default_system_message_.c_str(),
                             default_system_message_.size() > 40 ? "..." : "");
                break;
            }
            pos = content_end;
        }
    }

    IMP_LOG_INFO("Chat template: %s", chat_template_family_name(family_));
    return true;
}

// Honor tokenizer_config.json use_default_system_prompt:false. When set and the caller gave
// no system message, prepend an empty one so the template's default-injection branch never
// fires (Mistral-Small-3.2 otherwise auto-injects ~600 tokens of boilerplate). A RAW-family template
// renders as HF does, and HF ignores the flag (Cohere2: the empty message became an extra system turn).
static std::vector<ChatMessage> maybe_suppress_default_system(const Tokenizer& tok,
                                                              const std::vector<ChatMessage>& messages,
                                                              ChatTemplateFamily family) {
    if (tok.use_default_system_prompt() || family == ChatTemplateFamily::RAW)
        return messages;
    if (!messages.empty() && messages.front().role == "system")
        return messages;
    std::vector<ChatMessage> out;
    out.reserve(messages.size() + 1);
    out.push_back({"system", ""});
    for (const auto& m : messages)
        out.push_back(m);
    return out;
}

std::vector<int32_t> ChatTemplate::apply(const Tokenizer& tok, const std::vector<ChatMessage>& messages,
                                         bool suppress_thinking, bool force_thinking,
                                         const std::string& reasoning_effort) const {
    auto eff_msgs = maybe_suppress_default_system(tok, messages, family_);
    const bool cont = continuing_(eff_msgs);
    // Prefer Jinja2 rendering when available (data-driven from GGUF).
    // Falls back to hardcoded families if Jinja rendering fails.
    if (use_jinja_ && jinja_tpl_) {
        auto tokens = apply_jinja(tok, eff_msgs, true, suppress_thinking, force_thinking,
                                  reasoning_effort);
        if (!tokens.empty()) {
            if (!cont)
                open_answer_(tok, tokens, suppress_thinking);
            return tokens;
        }
        IMP_LOG_WARN("Jinja2 render produced empty result, falling back to hardcoded template");
    }
    if (cont)
        return continue_after_history_(tok, eff_msgs,
                                       [&](const ChatTemplate& t, const std::vector<ChatMessage>& h) {
                                           return t.apply(tok, h, suppress_thinking, force_thinking,
                                                          reasoning_effort);
                                       });

    switch (family_) {
        case ChatTemplateFamily::CHATML:
            return apply_chatml(tok, eff_msgs, suppress_thinking);
        case ChatTemplateFamily::LLAMA3:
            return apply_llama3(tok, eff_msgs);
        case ChatTemplateFamily::LLAMA2:
        case ChatTemplateFamily::MISTRAL_V3:
            return apply_llama2(tok, eff_msgs);
        case ChatTemplateFamily::NEMOTRON:
            return apply_nemotron(tok, eff_msgs);
        case ChatTemplateFamily::GEMMA:
            return apply_gemma(tok, eff_msgs);
        case ChatTemplateFamily::DEEPSEEK_R1:
            return apply_deepseek_r1(tok, eff_msgs);
        case ChatTemplateFamily::PHI:
            return apply_phi(tok, eff_msgs);
        case ChatTemplateFamily::HARMONY: {
            auto tokens = apply_harmony(tok, eff_msgs);
            open_answer_(tok, tokens, suppress_thinking);
            return tokens;
        }
        default:
            break;
    }
    return {};
}

void ChatTemplate::open_answer_(const Tokenizer& tok, std::vector<int32_t>& tokens,
                                bool suppress_thinking) const {
    const bool muse = family_ == ChatTemplateFamily::MUSE;
    if ((!muse && family_ != ChatTemplateFamily::HARMONY) || !suppress_thinking || hm_message_id_ < 0 ||
        (!muse && hm_channel_id_ < 0) || (!tokens.empty() && tokens.back() == hm_message_id_))
        return;
    if (!muse)
        tokens.push_back(hm_channel_id_);
    const auto to = tok.encode(muse ? " to=user" : "final", /*no_prefix=*/muse);
    tokens.insert(tokens.end(), to.begin(), to.end());
    tokens.push_back(hm_message_id_);
}

// ---------------------------------------------------------------------------
// Build Jinja2 messages array from ChatMessages
// ---------------------------------------------------------------------------

// Message text as the Muse template renders it (its `esc` macro).
static std::string muse_escaped(std::string s) {
    static constexpr std::pair<std::string_view, std::string_view> kEsc[] = {{"<|", "< |"},
                                                                             {"<image>", "< image>"},
                                                                             {"<video>", "< video>"}};
    for (const auto& [from, to] : kEsc)
        for (size_t p = 0; (p = s.find(from, p)) != std::string::npos; p += to.size())
            s.replace(p, from.size(), to);
    return s;
}

// cut_after_final_content on the mark-free text; a marked render keeps its marks, open ones closed.
static std::string cut_final(const std::string& rendered, const std::string& final_content) {
    if (!DataMarkScope::active())
        return ChatTemplate::cut_after_final_content(rendered, final_content);
    const std::string cut = ChatTemplate::cut_after_final_content(strip_data_marks(rendered), final_content);
    return cut.empty() ? cut : cut_marked(rendered, cut.size());
}

// Content as the template gets it: a string, or OpenAI-style parts when it holds kTemplateImageMark.
static jinja::Value content_value(std::string_view content) {
    if (!content.contains(kTemplateImageMark))
        return jinja::Value(std::string(content));
    jinja::Value::Array parts;
    while (true) {
        const size_t at = content.find(kTemplateImageMark);
        if (at != 0 && !content.empty())
            parts.push_back(
                jinja::Value::object({{"type", jinja::Value(std::string("text"))},
                                      {"text", jinja::Value(std::string(content.substr(0, at)))}}));
        if (at == std::string_view::npos)
            return jinja::Value(std::move(parts));
        parts.push_back(jinja::Value::object({{"type", jinja::Value(std::string("image"))}}));
        content.remove_prefix(at + kTemplateImageMark.size());
    }
}

// Inside a DataMarkScope (apply_jinja on a plain-data tokenizer) message data carries data marks.
static jinja::Value::Array build_jinja_messages(const std::vector<ChatMessage>& msgs,
                                                bool suppress_thinking) {
    const bool mark = DataMarkScope::active();
    jinja::Value::Array msg_arr;
    for (const auto& m : msgs) {
        std::string content = mark ? mark_content(m.content) : m.content;
        if (suppress_thinking && m.role == "system") {
            content += " /no_think";
        }
        auto obj = jinja::Value::object({
            {"role", jinja::Value(m.role)},
            {"content", content_value(content)},
        });
        if (!m.reasoning_content.empty())
            obj.set("reasoning_content",
                    jinja::Value(mark ? mark_seg(m.reasoning_content) : m.reasoning_content));
        if (!m.tool_calls_json.empty()) {
            jinja::Value calls = jinja::value_from_json(m.tool_calls_json);
            if (mark)
                mark_tool_calls(calls);
            obj.set("tool_calls", std::move(calls));
        }
        if (!m.tool_call_id.empty())
            obj.set("tool_call_id", jinja::Value(m.tool_call_id));
        if (!m.name.empty())
            obj.set("name", jinja::Value(m.name));
        msg_arr.push_back(std::move(obj));
    }
    return msg_arr;
}

void ChatTemplate::apply_template_kwargs_(jinja::Context& ctx) const {
    if (renders_response_format_ && !response_schema_json_.empty())
        ctx["response_format"] = jinja::Value::object(
            {{"type", jinja::Value(std::string("json_schema"))},
             {"json_schema",
              jinja::Value::object({{"schema", jinja::value_from_json(response_schema_json_)}})}});
    if (template_kwargs_json_.empty())
        return;
    // imp derives these from the request itself; a kwarg must not override them.
    static constexpr std::string_view kReserved[] = {
        "messages",     "tools",           "tool_choice",      "add_generation_prompt",  "bos_token",
        "eos_token",    "enable_thinking", "reasoning_effort", "continue_final_message", "documents",
        "chat_template"};
    jinja::Value kw = jinja::value_from_json(template_kwargs_json_);
    if (!kw.is_object())
        return;
    for (const auto& [key, value] : *kw.as_object()) {
        if (std::ranges::contains(kReserved, std::string_view(key)))
            continue;
        ctx[key] = value;
    }
}

// ---------------------------------------------------------------------------
// Auto-detect stop tokens from Jinja2 rendering
// ---------------------------------------------------------------------------

void ChatTemplate::auto_detect_stop_tokens(const jinja::Context& ctx) const {
    if (!stop_token_ids_.empty() || control_tokens_.empty())
        return;

    jinja::Context ctx_no_gen = ctx;
    ctx_no_gen["add_generation_prompt"] = jinja::Value(false);
    std::string rendered_no_gen = jinja_tpl_->render(ctx_no_gen);

    for (const auto& [text, id] : control_tokens_) {
        size_t last = rendered_no_gen.rfind(text);
        if (last != std::string::npos && last > rendered_no_gen.size() / 2) {
            const_cast<ChatTemplate*>(this)->stop_token_ids_.push_back(id);
            IMP_LOG_INFO("Jinja2: auto-detected stop token '%s' (id=%d)", text.c_str(), id);
            break;
        }
    }
}

std::string ChatTemplate::render_jinja(const Tokenizer& tok, const std::vector<ChatMessage>& msgs,
                                       bool add_generation_prompt, bool suppress_thinking,
                                       bool force_thinking, const std::string& reasoning_effort) const {
    if (!jinja_tpl_)
        return {};
    const bool cont = continuing_(msgs);

    // Build Jinja2 context
    jinja::Context ctx;
    ctx["messages"] = jinja::Value(build_jinja_messages(msgs, suppress_thinking && !own_think_switch_));
    // HF apply_chat_template passes tools=None: `tools is defined` holds without tools (#2269).
    ctx["tools"] = jinja::Value();
    ctx["add_generation_prompt"] = jinja::Value(add_generation_prompt && !cont);
    // Stamp enable_thinking only when the caller has an opinion: Qwen3 defaults undefined to an
    // open <think>, Gemma-4 to a pre-closed thought block. force_thinking opens a template's
    // default-closed block (e.g. Qwen3.5-4B); suppress wins if both are set.
    if (suppress_thinking) {
        ctx["enable_thinking"] = jinja::Value(false);
    } else if (force_thinking) {
        ctx["enable_thinking"] = jinja::Value(true);
    }
    // Stamped only when the caller has an opinion, same reasoning as enable_thinking: template
    // authors pick their own default for the undefined case. Qwen3.8 defaults to 'xhigh' and
    // varies its system preamble by value.
    if (!reasoning_effort.empty())
        ctx["reasoning_effort"] = effort_value_(effort_for_(reasoning_effort, suppress_thinking));
    ctx["bos_token"] = (bos_id_ >= 0) ? jinja::Value(tok.token_text(bos_id_)) : jinja::Value(std::string(""));
    ctx["eos_token"] = jinja::Value(tok.token_text(tok.eos_id()));
    apply_template_kwargs_(ctx);

    // Render
    std::string rendered = jinja_tpl_->render(ctx);
    if (rendered.empty()) {
        IMP_LOG_WARN("Jinja2 render returned empty string (error: %s)", jinja_tpl_->error().c_str());
        return {};
    }
    if (cont) {
        rendered = cut_final(rendered, family_ == ChatTemplateFamily::MUSE ? muse_escaped(msgs.back().content)
                                                                           : msgs.back().content);
        if (rendered.empty()) {
            IMP_LOG_WARN(
                "Jinja2 render dropped the final assistant text; continuing after the generation prompt");
            return {};
        }
    }
    IMP_LOG_DEBUG("Jinja2 rendered (%zu chars)", rendered.size());
    if (imp::process_diag_debug_template()) {
        std::string escaped;
        for (char c : rendered) {
            if (c == '\n')
                escaped += "\\n";
            else
                escaped += c;
        }
        IMP_LOG_DEBUG("[DEBUG_TPL_JINJA] rendered: \"%s\"", escaped.c_str());
    }

    // Auto-detect stop tokens if needed. Kept here rather than in the caller:
    // it reads the context this function built, and a golden that renders
    // without tokenising should still exercise it.
    auto_detect_stop_tokens(ctx);

    return rendered;
}

// Render a minimal fresh conversation and report whether the generation
// prompt itself contains "<think>" — i.e. the template (not the model)
// enters reasoning mode on a new turn. See init() for why this exists.
bool ChatTemplate::probe_render_mentions_think(const Tokenizer& tok) const {
    if (!jinja_tpl_)
        return false;
    jinja::Context ctx;
    std::vector<ChatMessage> probe{{"user", "hi"}};
    ctx["messages"] = jinja::Value(build_jinja_messages(probe, /*suppress_thinking=*/false));
    ctx["add_generation_prompt"] = jinja::Value(true);
    ctx["bos_token"] = (bos_id_ >= 0) ? jinja::Value(tok.token_text(bos_id_)) : jinja::Value(std::string(""));
    ctx["eos_token"] = jinja::Value(tok.token_text(tok.eos_id()));
    std::string rendered = jinja_tpl_->render(ctx);
    return rendered.contains("<think>");
}

// Renders a dummy tools conversation and checks whether the RENDERED prompt teaches the
// Qwen-Coder XML convention inside <tool_call>. Source substring alone is not evidence: a
// template may mention markers unused, or pair an XML body with a non-<tool_call> envelope
// (Seed-OSS).
bool ChatTemplate::probe_render_teaches_xml_tools(const Tokenizer& tok) const {
    if (!jinja_tpl_)
        return false;
    jinja::Value::Array tools_arr;
    tools_arr.push_back(jinja::Value::object({
        {"type", jinja::Value(std::string("function"))},
        {"function", jinja::Value::object({
                         {"name", jinja::Value(std::string("probe_fn"))},
                         {"description", jinja::Value(std::string("probe"))},
                         {"parameters", jinja::value_from_json(
                                            R"({"type":"object","properties":{"p":{"type":"string"}}})")},
                     })},
    }));
    jinja::Context ctx;
    std::vector<ChatMessage> probe{{"user", "hi"}};
    ctx["messages"] = jinja::Value(build_jinja_messages(probe, /*suppress_thinking=*/false));
    ctx["tools"] = jinja::Value(std::move(tools_arr));
    ctx["tool_choice"] = jinja::Value(std::string("auto"));
    ctx["add_generation_prompt"] = jinja::Value(true);
    ctx["bos_token"] = (bos_id_ >= 0) ? jinja::Value(tok.token_text(bos_id_)) : jinja::Value(std::string(""));
    ctx["eos_token"] = jinja::Value(tok.token_text(tok.eos_id()));
    std::string rendered = jinja_tpl_->render(ctx);
    return rendered.contains("<function=") && rendered.contains("<parameter=") &&
           rendered.contains("<tool_call>");
}

// ---------------------------------------------------------------------------
// Jinja2 rendering with tool definitions in context
// ---------------------------------------------------------------------------

std::string ChatTemplate::render_jinja_with_tools(const Tokenizer& tok, const std::vector<ChatMessage>& msgs,
                                                  const std::vector<ToolFunction>& tools,
                                                  const std::string& tool_choice, bool add_generation_prompt,
                                                  bool suppress_thinking, bool force_thinking,
                                                  const std::string& reasoning_effort) const {
    if (!jinja_tpl_)
        return {};

    // Build tools array as Jinja2 values (OpenAI format: {type, function: {name, description, parameters}})
    jinja::Value::Array tools_arr;
    for (const auto& t : tools) {
        // Parse parameters JSON into a proper Jinja2 object so templates can
        // traverse properties, use tojson, etc.
        jinja::Value params = t.parameters_json.empty() ? jinja::Value::make_object()
                                                        : jinja::value_from_json(t.parameters_json);

        tools_arr.push_back(jinja::Value::object({
            {"type", jinja::Value(std::string("function"))},
            {"function", jinja::Value::object({
                             {"name", jinja::Value(t.name)},
                             {"description", jinja::Value(t.description)},
                             {"parameters", std::move(params)},
                         })},
        }));
    }

    // Build context
    jinja::Context ctx;
    ctx["messages"] = jinja::Value(build_jinja_messages(msgs, suppress_thinking && !own_think_switch_));
    ctx["tools"] = jinja::Value(std::move(tools_arr));
    ctx["tool_choice"] = jinja::Value(tool_choice);
    const bool cont = continuing_(msgs);
    ctx["add_generation_prompt"] = jinja::Value(add_generation_prompt && !cont);
    // Same defaults rationale as apply_jinja, tools-aware path. Default enable_thinking=true
    // when tools are present: Gemma-4 emits tool_calls via a thought-channel decision, and the
    // template auto-closes the channel with empty content when thinking is off.
    if (suppress_thinking) {
        ctx["enable_thinking"] = jinja::Value(false);
    } else if (force_thinking || family_ == ChatTemplateFamily::GEMMA) {
        ctx["enable_thinking"] = jinja::Value(true);
    }
    // Same rule as the messages-only path: stamp only when the caller asked.
    if (!reasoning_effort.empty())
        ctx["reasoning_effort"] = effort_value_(effort_for_(reasoning_effort, suppress_thinking));
    ctx["bos_token"] = (bos_id_ >= 0) ? jinja::Value(tok.token_text(bos_id_)) : jinja::Value(std::string(""));
    ctx["eos_token"] = jinja::Value(tok.token_text(tok.eos_id()));
    apply_template_kwargs_(ctx);

    // Render
    std::string rendered = jinja_tpl_->render(ctx);
    if (rendered.empty()) {
        IMP_LOG_WARN("Jinja2 tools render returned empty string (error: %s)", jinja_tpl_->error().c_str());
        return {};
    }
    if (cont) {
        rendered = cut_final(rendered, family_ == ChatTemplateFamily::MUSE ? muse_escaped(msgs.back().content)
                                                                           : msgs.back().content);
        if (rendered.empty())
            return {};  // caller falls back to the text tool prompt, whose apply() continues
    }
    IMP_LOG_DEBUG("Jinja2 tools rendered (%zu chars): %.200s", rendered.size(), rendered.c_str());

    // Auto-detect stop tokens if needed
    auto_detect_stop_tokens(ctx);

    return rendered;
}

// ---------------------------------------------------------------------------
// Public: apply_with_tools — try Jinja2 tools path, fallback to standard apply
// ---------------------------------------------------------------------------

std::vector<int32_t> ChatTemplate::apply_with_tools(const Tokenizer& tok,
                                                    const std::vector<ChatMessage>& messages,
                                                    const std::vector<ToolFunction>& tools,
                                                    const std::string& tool_choice,
                                                    bool suppress_thinking,
                                                    bool force_thinking,
                                                    const std::string& reasoning_effort) const {
    // Try Jinja2 tools-aware path. Returns empty if Jinja2 is unavailable or
    // rendering fails, signaling the caller to fall back to text-based tool injection.
    if (use_jinja_ && jinja_tpl_ && !tools.empty()) {
        auto eff_msgs = maybe_suppress_default_system(tok, messages, family_);
        auto tokens =
            apply_jinja_with_tools(tok, eff_msgs, tools, tool_choice, true, suppress_thinking,
                                   force_thinking, reasoning_effort);
        if (!tokens.empty()) {
            if (!continuing_(eff_msgs))
                open_answer_(tok, tokens, suppress_thinking);
            return tokens;
        }
        IMP_LOG_WARN("Jinja2 tools render failed, caller should inject text-based tool prompt");
    }

    return {};
}

bool ChatTemplate::supports_tools() const { return use_jinja_ && jinja_tpl_ != nullptr; }

}  // namespace imp
