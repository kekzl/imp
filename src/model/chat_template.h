#pragma once

#include "model/tokenizer.h"
#include "model/model_arch.h"
#include "model/jinja.h"
#include "model/special_match.h"
#include "model/transcript_ids.h"
#include <string>
#include <span>
#include <vector>
#include <cstdint>
#include <functional>
#include <memory>

namespace imp {

enum class ChatTemplateFamily {
    RAW,          // No template — pass raw text
    CHATML,       // <|im_start|>...<|im_end|> (Qwen3, etc.)
    LLAMA2,       // [INST]...[/INST] (Llama 2, older Mistral V1/V2)
    MISTRAL_V3,   // [INST]...[/INST] + [TOOL_CALLS]/[AVAILABLE_TOOLS] (Mistral V3-Tekken: 3.x family)
    LLAMA3,       // <|start_header_id|>...<|end_header_id|>...<|eot_id|>
    NEMOTRON,     // <extra_id_0>System\n...<extra_id_1>\n<extra_id_0>User\n...
    GEMMA,        // <start_of_turn>user\n...<end_of_turn>\n<start_of_turn>model\n
    DEEPSEEK_R1,  // <｜User｜>...<｜Assistant｜>...<｜end▁of▁sentence｜>
    PHI,          // <|user|>...<|end|>...<|assistant|>
    HARMONY,      // gpt-oss: <|start|>role<|message|>...<|end|>, channels, <|return|> stop
    MUSE,         // Muse Glimmer: <|start|>role to=recipient<|message|>...<|eom|> / <|eot|> (stop)
};

const char* chat_template_family_name(ChatTemplateFamily family);

// A picture's place in ChatMessage::content for a template that renders image PARTS and escapes control
// strings in text (Muse Glimmer): the Jinja message becomes [text, image, text, ...]. Control bytes, so no
// chat text carries it by accident.
inline constexpr std::string_view kTemplateImageMark = "\x1f\x1dimp-image-part\x1d\x1f";

struct ChatMessage {
    std::string role;  // "system", "user", "assistant"
    std::string content;
    // Prior assistant reasoning the client sent back (OpenAI reasoning_content, Anthropic
    // thinking blocks). Jinja templates decide whether to render it (Qwen3.8 keeps it by
    // default); the built-in families ignore it.
    std::string reasoning_content{};
    // OpenAI tool_calls (JSON array, arguments as objects) and tool_call_id, passed to Jinja as
    // message.tool_calls / message.tool_call_id; empty = absent.
    std::string tool_calls_json{};
    std::string tool_call_id{};
    std::string name{};  // OpenAI tool message `name`; empty = absent
};

struct ToolFunction {
    std::string name;
    std::string description;
    std::string parameters_json;  // JSON string of parameters schema
};

class ChatTemplate {
public:
    ChatTemplate() = default;

    // Detect family from GGUF Jinja2 template string via substring matching
    static ChatTemplateFamily detect_family(const std::string& jinja2_str);

    // Parse family name from CLI string (e.g. "chatml", "llama3", "none")
    static ChatTemplateFamily parse_family(const std::string& name);

    // Default template family for a given model architecture (fallback)
    static ChatTemplateFamily default_family_for_arch(ModelArch arch);

    // Initialize: resolve special token IDs via tokenizer.
    // jinja_str: raw Jinja2 template from GGUF (optional). When provided and
    // parseable, the engine renders via Jinja2 instead of hardcoded families.
    [[nodiscard]] bool init(ChatTemplateFamily family, const Tokenizer& tokenizer,
                            const std::string& jinja_str = "");

    // suppress_thinking: injects /no_think + enable_thinking=false (answer-directly branch).
    // force_thinking: stamps enable_thinking=true to open a template's default-closed block
    //   (Qwen3.5-4B); suppress wins if both set. Default: leave undefined, template's own applies.
    // reasoning_effort: stamped verbatim when non-empty; legal values are template-defined.
    std::vector<int32_t> apply(const Tokenizer& tok, const std::vector<ChatMessage>& messages,
                               bool suppress_thinking = false, bool force_thinking = false,
                               const std::string& reasoning_effort = "") const;

    // Build token ID vector with tool definitions passed to Jinja2 context.
    // Falls back to standard apply() if Jinja2 doesn't handle tools.
    std::vector<int32_t> apply_with_tools(const Tokenizer& tok, const std::vector<ChatMessage>& messages,
                                          const std::vector<ToolFunction>& tools,
                                          const std::string& tool_choice = "auto",
                                          bool suppress_thinking = false,
                                          bool force_thinking = false,
                                          const std::string& reasoning_effort = "") const;

    // Build token ID vector with image tokens inserted before the first user message.
    // Produces: <boi> <img_soft_token>*n_image_tokens <eoi> \n {text}, the block once per image
    // (n_images, content order, blocks separated by \n). image_counts non-empty: one block per entry
    // with that many soft tokens (Gemma-4 keeps each picture's aspect ratio), n_images and
    // n_image_tokens unused.
    std::vector<int32_t> apply_with_image(const Tokenizer& tok, const std::vector<ChatMessage>& messages,
                                          int n_image_tokens, bool suppress_thinking = false,
                                          bool force_thinking = false,
                                          const std::string& reasoning_effort = "", int n_images = 1,
                                          std::span<const int> image_counts = {}) const;

    const std::vector<int32_t>& stop_token_ids() const { return stop_token_ids_; }
    ChatTemplateFamily family() const { return family_; }
    // True when the raw Jinja template references reasoning (<think> or enable_thinking). Vocab
    // -level <think> tokens alone are not evidence: Qwen3-*-Instruct-2507 ships think specials
    // but its template never opens a think block.
    [[nodiscard]] bool mentions_thinking() const { return mentions_thinking_; }
    // True when a raw Jinja template is driving rendering (mentions_thinking
    // is only meaningful evidence in that case).
    bool has_jinja() const { return use_jinja_; }
    // reasoning_effort as the Jinja source spells it: the literal list it checks against and its
    // default(...). Empty when the template names no list (gpt-oss: default "medium" only).
    const std::vector<std::string>& reasoning_effort_values() const { return reasoning_effort_values_; }
    const std::string& reasoning_effort_default() const { return reasoning_effort_default_; }
    // "" when the template can render the value: a name -> number map (Inkling2) takes its names and
    // numbers in its range, every other template takes anything.
    [[nodiscard]] std::string reasoning_effort_error(const std::string& value) const;
    // The effort to render for a request value: a template that raises outside its named levels (Muse
    // Glimmer) gets its lowest one for "none" / "minimal" / "off"; everything else is unchanged.
    [[nodiscard]] std::string effective_reasoning_effort(const std::string& value) const;
    // The JSON schema of the request's response_format, for a template that renders it (Muse Glimmer).
    // Set on the per-request snapshot copy; every other template ignores it.
    void set_response_schema(std::string schema) { response_schema_json_ = std::move(schema); }
    // Request chat_template_kwargs (JSON object text) rendered into the Jinja context as vLLM
    // does (Qwen4 preserve_thinking). Keys imp stamps itself (messages, tools, enable_thinking,
    // reasoning_effort, ...) are skipped. Set on the per-request snapshot copy.
    void set_template_kwargs(std::string json_object) { template_kwargs_json_ = std::move(json_object); }
    // True when the Jinja template teaches the Qwen-Coder/Qwen3.6 XML tool-call body
    // (<function=NAME><parameter=KEY>, raw-text values) instead of the ChatML JSON body.
    [[nodiscard]] bool tool_xml_dialect() const { return tool_xml_dialect_; }
    // No rendering at all: no family and no Jinja template (a RAW family can still render its own Jinja).
    bool is_raw() const { return family_ == ChatTemplateFamily::RAW && !use_jinja_; }
    bool supports_tools() const;
    const std::string& default_system_message() const { return default_system_message_; }

    // Rendered prompt before tokenisation, fed to tokenize_rendered(). Public so a golden can
    // byte-compare against an HF reference with no vocabulary and no model (#1572).
    // Production path (apply_jinja calls it). Empty when no Jinja template drives (RAW families).
    std::string render_jinja(const Tokenizer& tok, const std::vector<ChatMessage>& msgs,
                             bool add_generation_prompt = true, bool suppress_thinking = false,
                             bool force_thinking = false,
                             const std::string& reasoning_effort = "") const;
    // Same, with tool definitions: the string apply_with_tools tokenizes (Gemma-4 image golden, B-177).
    std::string render_jinja_with_tools(const Tokenizer& tok, const std::vector<ChatMessage>& msgs,
                                        const std::vector<ToolFunction>& tools,
                                        const std::string& tool_choice = "auto",
                                        bool add_generation_prompt = true, bool suppress_thinking = false,
                                        bool force_thinking = false,
                                        const std::string& reasoning_effort = "") const;

    // Finished transcripts' ids: tokenize_rendered() keeps their split for a resent reply
    // and tokenizes only the tail, so the KV chain survives a non-canonical BPE split.
    // Copies of the template share the store (server snapshots per request).
    void set_transcript_store(std::shared_ptr<TranscriptIdStore> store) {
        transcript_store_ = std::move(store);
    }
    const std::shared_ptr<TranscriptIdStore>& transcript_store() const { return transcript_store_; }

    // HF continue_final_message: a trailing assistant message is a prefix the model continues.
    // Jinja renders without the generation prompt and cuts after its text; hardcoded families
    // render the history with the generation prompt and append the text. Per-request copies only.
    void set_continue_final(bool on) { continue_final_ = on; }
    // The render gets `msgs` with a tag behind the final text and is cut at that tag (HF transformers
    // rule): a search for the text itself found a prefix like "<" or "im" in the end marker behind it.
    // Trailing whitespace stays unless the template trims. Empty when the template dropped the text.
    static std::vector<ChatMessage> tag_final_content(std::vector<ChatMessage> msgs);
    static std::string cut_at_final_tag(const std::string& rendered);

    // Special token accessors (for banned token list)
    int32_t im_start_id() const { return im_start_id_; }
    int32_t start_header_id() const { return start_header_id_; }
    int32_t end_header_id() const { return end_header_id_; }

private:
    ChatTemplateFamily family_ = ChatTemplateFamily::RAW;
    std::vector<int32_t> stop_token_ids_;
    std::string default_system_message_;

    // Resolved special token IDs (set during init)
    int32_t bos_id_ = -1;

    // ChatML tokens
    int32_t im_start_id_ = -1;
    int32_t im_end_id_ = -1;

    // Llama3 tokens
    int32_t start_header_id_ = -1;
    int32_t end_header_id_ = -1;
    int32_t eot_id_ = -1;

    // Llama2 tokens
    int32_t inst_start_id_ = -1;  // [INST]
    int32_t inst_end_id_ = -1;    // [/INST]

    // Nemotron tokens
    int32_t extra_id_0_ = -1;
    int32_t extra_id_1_ = -1;

    // Gemma tokens
    int32_t start_of_turn_id_ = -1;
    int32_t end_of_turn_id_ = -1;

    // DeepSeek R1 tokens
    int32_t ds_user_id_ = -1;       // <｜User｜>
    int32_t ds_assistant_id_ = -1;  // <｜Assistant｜>
    int32_t ds_eos_id_ = -1;        // <｜end▁of▁sentence｜>

    // Phi tokens
    int32_t phi_user_id_ = -1;       // <|user|>
    int32_t phi_assistant_id_ = -1;  // <|assistant|>
    int32_t phi_end_id_ = -1;        // <|end|>

    // Harmony tokens (gpt-oss)
    int32_t hm_start_id_ = -1;    // <|start|>
    int32_t hm_end_id_ = -1;      // <|end|>     (message separator — NOT a stop token)
    int32_t hm_message_id_ = -1;  // <|message|> (Harmony and Muse)
    int32_t hm_channel_id_ = -1;  // <|channel|>
    int32_t hm_return_id_ = -1;   // <|return|>  (stop)
    int32_t hm_call_id_ = -1;     // <|call|>    (stop, tool call)
    // suppress_thinking on a channel protocol: the generation prompt ends on the answer's opener
    // (Harmony <|channel|>final<|message|>, Muse ` to=user<|message|>`), so a whole-reply constraint
    // lands in content. No-op for the other families and when the opener is already there.
    void open_answer_(const Tokenizer& tok, std::vector<int32_t>& tokens, bool suppress_thinking) const;
    // Marker and stop ids of a channel protocol; false = tokens missing (Muse Glimmer: or no Jinja template).
    [[nodiscard]] bool init_harmony_(const Tokenizer& tokenizer);
    [[nodiscard]] bool init_muse_(const Tokenizer& tokenizer);

    // Vision tokens (Gemma-3)
    int32_t boi_id_ = -1;             // <start_of_image>
    int32_t eoi_id_ = -1;             // <end_of_image>
    int32_t img_soft_token_id_ = -1;  // <image_soft_token>

    // Jinja2 engine (set during init if template string provided)
    std::shared_ptr<jinja::Template> jinja_tpl_;
    bool use_jinja_ = false;
    bool mentions_thinking_ = false;
    bool tool_xml_dialect_ = false;
    // Bailing template (Ling-3.0) switches thinking itself in the system turn ("detailed thinking off"):
    // suppress_thinking then sets enable_thinking only, no Qwen3 "/no_think" suffix. Gemma-4 too.
    bool own_think_switch_ = false;
    std::vector<std::string> reasoning_effort_values_;
    std::string reasoning_effort_default_;
    std::vector<double> reasoning_effort_levels_;  // numbers of a name -> number map, else empty
    bool reasoning_effort_names_only_ = false;     // the template raises on anything but its level names
    void parse_effort_spec_(const std::string& jinja_src);
    [[nodiscard]] jinja::Value effort_value_(const std::string& effort) const;
    // Effort stamped with thinking suppressed: the template's own "off" when it lists one
    // (Qwen4 raises on enable_thinking=false with any other effort), else `effort`.
    [[nodiscard]] std::string effort_for_(const std::string& effort, bool suppress_thinking) const;
    std::string template_kwargs_json_;
    std::string response_schema_json_;
    bool renders_response_format_ = false;  // the Jinja source reads response_format
    void apply_template_kwargs_(jinja::Context& ctx) const;

    // Jinja2-based apply: render template, split on control tokens, encode
    [[nodiscard]] bool probe_render_mentions_think(const Tokenizer& tok) const;
    [[nodiscard]] bool probe_render_teaches_xml_tools(const Tokenizer& tok) const;
    std::vector<int32_t> apply_jinja(const Tokenizer& tok, const std::vector<ChatMessage>& msgs,
                                     bool add_generation_prompt = true, bool suppress_thinking = false,
                                     bool force_thinking = false,
                                     const std::string& reasoning_effort = "") const;

    // Jinja2-based apply with tool definitions in context
    std::vector<int32_t> apply_jinja_with_tools(const Tokenizer& tok, const std::vector<ChatMessage>& msgs,
                                                const std::vector<ToolFunction>& tools,
                                                const std::string& tool_choice,
                                                bool add_generation_prompt = true,
                                                bool suppress_thinking = false,
                                                bool force_thinking = false,
                                                const std::string& reasoning_effort = "") const;

    // Shared helper: split rendered string on control tokens and encode
    std::vector<int32_t> tokenize_rendered(const Tokenizer& tok, const std::string& rendered) const;

    bool continue_final_ = false;
    // set_continue_final() is on and the last message is an assistant turn with text to continue.
    [[nodiscard]] bool continuing_(const std::vector<ChatMessage>& msgs) const;
    // Fallback continuation: `render` on a copy with continuation off over all but the last
    // message (generation prompt included), then the last message's text appended.
    std::vector<int32_t> continue_after_history_(
        const Tokenizer& tok, const std::vector<ChatMessage>& msgs,
        const std::function<std::vector<int32_t>(const ChatTemplate&, const std::vector<ChatMessage>&)>&
            render) const;

    // Auto-detect stop tokens from a rendered Jinja2 context
    void auto_detect_stop_tokens(const jinja::Context& ctx) const;

    // Build control token lookup table for splitting rendered output
    void build_control_token_map(const Tokenizer& tok);
    std::vector<std::pair<std::string, int32_t>> control_tokens_;  // sorted longest-first
    SpecialMatcher control_matcher_;                               // over control_tokens_
    std::shared_ptr<TranscriptIdStore> transcript_store_;

    // Template-specific apply methods
    std::vector<int32_t> apply_chatml(const Tokenizer& tok, const std::vector<ChatMessage>& msgs,
                                      bool suppress_thinking = false) const;
    std::vector<int32_t> apply_llama3(const Tokenizer& tok, const std::vector<ChatMessage>& msgs) const;
    std::vector<int32_t> apply_llama2(const Tokenizer& tok, const std::vector<ChatMessage>& msgs) const;
    std::vector<int32_t> apply_nemotron(const Tokenizer& tok, const std::vector<ChatMessage>& msgs) const;
    std::vector<int32_t> apply_gemma(const Tokenizer& tok, const std::vector<ChatMessage>& msgs) const;
    std::vector<int32_t> apply_deepseek_r1(const Tokenizer& tok, const std::vector<ChatMessage>& msgs) const;
    std::vector<int32_t> apply_phi(const Tokenizer& tok, const std::vector<ChatMessage>& msgs) const;
    std::vector<int32_t> apply_harmony(const Tokenizer& tok, const std::vector<ChatMessage>& msgs) const;
};

}  // namespace imp
