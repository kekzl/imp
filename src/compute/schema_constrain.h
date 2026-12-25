#pragma once

#include "compute/constrain_device_buffers.h"

#include "compute/json_schema.h"
#include "compute/json_constrain.h"  // JsonGrammar: the free-value sub-state (#1729)
#include "compute/preamble_gate.h"
#include "compute/call_or_answer.h"
#include "model/tokenizer.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <vector>
#include <set>
#include <string>
#include <cstdint>
#include <memory>

namespace imp {

// Schema-aware JSON generation constrainer: extends the basic JSON FSM with schema
// position tracking to match a specific JSON Schema.
// Design: category bitmask for structural tokens (reused from JsonConstrainer) + per-token
// allow mask for property names and enum values.

enum class SchemaPhase : uint8_t {
    VALUE_START,         // Expecting value matching current schema node
    OBJECT_OPEN,         // After {, expecting first key or }
    OBJECT_KEY,          // Inside a key string (constraining property names)
    OBJECT_AFTER_KEY,    // After closing " of key, expecting :
    OBJECT_COLON,        // After :, expecting value
    OBJECT_AFTER_VALUE,  // After value, expecting , or }
    ARRAY_OPEN,          // After [, expecting first item or ]
    ARRAY_AFTER_ITEM,    // After item, expecting , or ]
    STRING_VALUE,        // Inside a free string value
    STRING_PATTERN,      // Inside a string value constrained by a regex pattern
    STRING_ESCAPE,       // After \ inside string
    NUMBER_VALUE,        // Inside a number
    LITERAL_VALUE,       // Generating true/false/null
    ENUM_VALUE,          // Inside an enum string (constrained to exact matches)
    ENUM_LITERAL,        // Inside a non-string enum member (number/true/false/null, verbatim)
    ENVELOPE_OPEN,       // Forcing the tool-call open literal (e.g. "<tool_call>\n")
    ENVELOPE_CLOSE,      // Forcing the tool-call close literal (e.g. "\n</tool_call>")
    // Qwen-Coder XML tool-call body (SchemaType::XML_TOOL_CALL). One frame
    // carries the whole body; parameter values are raw text, not JSON.
    XML_FN_OPEN,    // Forcing the "<function=" literal (literal_target/pos)
    XML_FN_NAME,    // Unquoted tool-name enum in the tag, closed by '>'
    XML_PARAMS,     // Matching "\n<parameter=" vs "\n</function>" (key_buffer)
    XML_PARAM_KEY,  // Unquoted parameter-key enum in the tag, closed by '>'
    XML_RAW_VALUE,  // Raw value text until the "\n</parameter>" delimiter
    // A value the schema does not describe: the value of a key admitted by
    // `additionalProperties`, or a tool whose parameters are free-form.
    // Driven by an embedded JsonGrammar rather than this FSM (#1729).
    FREE_VALUE,
    // anyOf with more than one alternative still matching: each lives in its own sub-stack
    // (SchemaFrame::branches); one survivor is spliced back into the main stack.
    ANY_OF_BRANCHES,
    // Bottom of a branch sub-stack: accepts nothing, so a branch reduced to it has finished
    // its value (schema_constrain_steps.cpp).
    BRANCH_END,
    DONE
};

struct SchemaFrame {
    const SchemaNode* node = nullptr;
    SchemaPhase phase = SchemaPhase::VALUE_START;

    // Object tracking
    std::set<std::string> emitted_keys;
    std::string current_key;
    std::string key_buffer;  // accumulated key characters

    // Enum tracking
    std::string enum_buffer;  // accumulated enum value characters

    // String pattern / length tracking (for JSON-Schema "pattern"/min/maxLength).
    // Active NFA state set for the regex over chars emitted so far in the
    // current string value; refreshed as characters are consumed.
    std::vector<int> regex_states;
    int string_len = 0;           // code points in the current string, an escape counts one
    JsonEscape escape;            // STRING_ESCAPE
    bool pattern_escape = false;  // STRING_PATTERN: a '\\' was consumed

    // Literal tracking
    std::string literal_target;  // "true", "false", "null"
    int literal_pos = 0;

    // Array item count
    int item_count = 0;

    // FREE_VALUE frames: the JSON grammar parsing the undescribed value. A whole JsonGrammar
    // rather than a hand-kept depth counter, so nested objects/escaped strings/number
    // sub-states behave exactly as in json_mode (#1729).
    JsonGrammar free_grammar;

    // TOOL_CALL frames: tool name from the completed "name" enum; "arguments" resolves
    // against the root defs entry of this name.
    // XML_TOOL_CALL frames: name from the completed <function=NAME> tag; parameter
    // keys/required resolve against the same defs entry.
    std::string chosen_tool;

    // XML_TOOL_CALL frames only: xml_tool caches the chosen tool's resolved parameter schema
    // (bound once when the name tag closes, else the lookup is per-char); xml_delim_match
    // tracks the "\n</parameter>" match in a raw value; xml_value_open flags the forced
    // value-opening newline as consumed. Dedicated state instead of overloading
    // literal_pos/string_len.
    const SchemaNode* xml_tool = nullptr;
    int xml_delim_match = 0;
    bool xml_value_open = false;
    // Parameter whose schema is an enum: the raw value must be one member (enum_buffer), then
    // the delimiter. Null = free raw text.
    const SchemaNode* xml_enum = nullptr;

    // ENVELOPE_OPEN frames: whitespace chars consumed before the open literal (#2273).
    int lead_ws = 0;

    // True right after a ',' inside an object: a key is now mandatory, so the
    // object may not close (`}`) until another key/value is emitted — prevents
    // trailing commas (`{"a":1,}`).
    bool after_comma = false;

    // True while the current number's integer part is the single digit '0'
    // (JSON forbids leading zeros: `0` is fine, `09` is not). Cleared once a
    // '.'/'e' is seen. Guards integer/number degeneration like `0999...`.
    bool num_leading_zero = false;

    // RFC 8259 number sub-state: without it NUMBER_VALUE accepted '.', 'e', 'E', '+', '-'
    // unconditionally, so "3.5.5.5..." was legal and a degenerating model could not be forced
    // to close (#1104, same defect as JsonConstrainer's IN_NUMBER).
    bool num_frac = false;        // a '.' has been consumed
    bool num_exp = false;         // an 'e'/'E' has been consumed
    bool num_sign_ok = false;     // '+'/'-' legal only right after 'e'/'E'
    bool num_need_digit = false;  // a digit is required next
    std::string num_text;         // the number so far, read by minimum/maximum (json_number_bounds.h)

    // ANY_OF_BRANCHES: one sub-stack per live alternative, BRANCH_END frame at the bottom.
    std::vector<std::vector<SchemaFrame>> branches;
    // BRANCH_END: depth of the stack the branch grew from, so the nesting cap counts it.
    size_t depth_base = 0;
};

// Nesting cap of the frame stack: recursive $ref schemas allow unbounded nesting; refusing to
// open deeper only forces closure (any finite nesting still satisfies the schema).
inline constexpr size_t kMaxSchemaStackDepth = 192;
// Nesting depth of `stk`, branch sub-stacks counted from where they grew.
inline size_t schema_stack_depth(const std::vector<SchemaFrame>& stk) {
    return stk.size() + (stk.empty() ? 0 : stk.front().depth_base);
}
// Digits an `integer` may run to (#1540): int64 is 19 digits, past which no caller can read the
// value back. A `number` stops at 40 (#751): past any real int64 / double, it caps a degenerate
// digit loop that would otherwise run to max_tokens.
inline constexpr int kMaxIntegerDigits = 19;
inline constexpr int kMaxNumberDigits = 40;
// After a value frame pops, advance the parent frame's phase.
void sim_fixup_parent(std::vector<SchemaFrame>& stk);
// Object takes undeclared keys (additionalProperties true or a schema; never TOOL_CALL).
[[nodiscard]] bool object_allows_additional(const SchemaNode* n);
// Pushes a FREE_VALUE frame: a value the schema does not describe, parsed by JsonGrammar.
void push_free_value(std::vector<SchemaFrame>& stk);
// Pushes a VALUE_START frame for an already resolved (non-REF) node.
void push_schema_value(std::vector<SchemaFrame>& stk, const SchemaNode* resolved);

// Effective item ceiling for an array frame: explicit maxItems wins; an enum-items array
// without one caps at the enum's cardinality (repeating a member more than the enum has
// carries no information; unbounded is the observed degeneration loop of a budget-closed
// reasoning model, #1014). Same anti-runaway class as the digit cap (#751). INT_MAX =
// unbounded.
inline int effective_max_items(const SchemaNode* root, const SchemaNode* array_node) {
    if (!array_node)
        return INT_MAX;
    // "items": false after prefixItems is a hard ceiling, not a heuristic.
    const int prefix = static_cast<int>(array_node->prefix_items.size());
    if (array_node->items_false)
        return array_node->max_items >= 0 ? std::min(array_node->max_items, prefix) : prefix;
    if (array_node->max_items >= 0)
        return array_node->max_items;
    const SchemaNode* items = resolve_schema_ref(root, array_node->items.get());
    if (items && items->type == SchemaType::ENUM && items->has_enum())
        return prefix + static_cast<int>(items->enum_values.size() + items->enum_literals.size());
    return INT_MAX;
}

// TOOL_CALL keys are ORDERED: "name" must be emitted before "arguments" so the
// argument schema is bound before any argument content is generated (#1002).
[[nodiscard]] inline bool tool_call_key_available(const std::string& key,
                                                  const std::set<std::string>& emitted) {
    if (!emitted.contains("name"))
        return key == "name";
    return key == "arguments" && !emitted.contains("arguments");
}

class SchemaConstrainer {
public:
    SchemaConstrainer() = default;
    ~SchemaConstrainer();

    // Initialize with tokenizer (classifies all tokens) and schema.
    [[nodiscard]] bool init(const Tokenizer& tok, std::unique_ptr<SchemaNode> schema);

    // Grammar-only init for CPU FSM tests: installs the schema + frame stack, skipping
    // tokenizer classification and the device buffers apply_mask needs. Runs the generative
    // battery in the `unit` lane (no GPU runner in CI); the grammar bugs it surfaces have
    // shipped before (#761, #850, #1014). Not for engine use.
    [[nodiscard]] bool init_grammar_for_test(std::unique_ptr<SchemaNode> schema);
    // CPU tests: `texts` become the vocab (ids = indices, no device buffers); returns the
    // category AND allow mask apply_mask would upload for the current state.
    std::vector<uint8_t> mask_for_test(const std::vector<std::string>& texts);

    // Apply logit mask before sampling.
    void apply_mask(float* d_logits, int vocab_size, cudaStream_t stream);

    // Update state with sampled token.
    void update(int32_t token);

    // True iff emitting the whole token keeps the schema satisfiable: every char is a legal
    // transition and nothing trails past the root close. Catches multi-char tokens spanning
    // phase transitions (`{}`, `":"`, `0.98`) that the first-char category mask misses.
    [[nodiscard]] bool token_legal(const std::string& text) const;
    // Test hook: `text` is legal and completes the root value (the stack drains).
    [[nodiscard]] bool completes_for_test(const std::string& text) const;

    // Reset for a new generation with the same schema.
    void rewind();

    // Tool-call envelope (#1002): when set, generation is framed by forced
    // literals (open before the root value, close after it) — e.g.
    // "<tool_call>\n" ... "\n</tool_call>". Configure BEFORE rewind().
    void set_envelope(std::string open, std::string close) {
        envelope_open_ = std::move(open);
        envelope_close_ = std::move(close);
    }

    // Strict OPTIONAL tool call (#1002, OpenAI strict:true with a model-chosen call): envelope
    // emitted freely; preamble gate detects the opener and hands off to the TOOL_CALL body FSM
    // (enforces args, forces close literal + EOS). Unlike set_envelope's forced mode, no call
    // is forced. Requires set_envelope + a tool-aware preamble with strict_tool=true. Configure
    // before rewind().
    void set_strict_optional_envelope(bool v) { strict_optional_envelope_ = v; }

    // parallel_tool_calls (#1002, strict optional mode only): true = gate re-arms after each
    // tool-call body instead of forcing EOS, allowing several tool calls; false = EOS forced
    // after the first. Configure before rewind().
    void set_allow_parallel(bool v) { allow_parallel_ = v; }

    bool is_initialized() const { return initialized_; }

    // See JsonConstrainer::set_preamble for semantics — close-token mode for
    // reasoning models (</think>) or budget-only mode for markdown fences.
    void set_preamble(int32_t close_token, int max_tokens = kThinkPreambleBudget, bool thinking_open = true) {
        preamble_.configure(close_token, max_tokens, thinking_open);
    }

    // Tool-aware preamble: when configured, the gate stays no-mask through a tool-call body
    // (delimited by open_tokens/close_tokens or the open_prefix/close_suffix char fallback)
    // and never re-enables the mask after the tool closes. See PreambleGate::configure_with_tools.
    void set_preamble_with_tools(int32_t close_token, int max_tokens, std::vector<int32_t> open_tokens,
                                 std::vector<int32_t> close_tokens, std::string open_prefix,
                                 std::string close_suffix, bool thinking_open = true,
                                 bool strict_tool = false) {
        preamble_.configure_with_tools(close_token, max_tokens, std::move(open_tokens),
                                       std::move(close_tokens), std::move(open_prefix),
                                       std::move(close_suffix), thinking_open, strict_tool);
    }

    // FSM state as a value (frame stack + preamble gate), no device buffers or caches (sampled
    // verify, row 125). Frames point into schema_, which outlives every snapshot of one request.
    struct Snapshot {
        std::vector<SchemaFrame> stack;
        PreambleGate preamble;
    };
    // Tokens allowed besides (or instead of) the grammar's: a tool-call opener in place of the answer
    // (B-230).
    void set_alternatives(MaskAlternatives a) { alt_ = std::move(a); }
    // Starts `c` on this constrainer's vocabulary, which outlives it (both live in the ConstraintManager).
    void begin_choice(CallOrAnswer& c, const std::string& opener) const {
        c.start(token_texts_, opener, eos_tokens_);
    }
    [[nodiscard]] bool answer_started() const noexcept { return preamble_.answer_started(); }
    [[nodiscard]] bool in_tool_args() const noexcept { return preamble_.in_tool_args(); }
    Snapshot snapshot() const { return {stack_, preamble_}; }
    void restore(const Snapshot& s) {
        stack_ = s.stack;
        preamble_ = s.preamble;
    }
    // The last apply_mask's verdict on `tok`, the kernel's test on the host; true when it masked nothing.
    [[nodiscard]] bool last_mask_allows(int32_t tok) const {
        if (last_mask_n_ < 0)
            return true;
        return tok >= 0 && tok < last_mask_n_ && (token_categories_[tok] & last_cat_mask_) != 0 &&
               (!last_use_allow_ || token_allow_[tok] != 0);
    }

private:
    MaskAlternatives alt_;
    // The last apply_mask's kernel arguments: classified width (-1 = no mask), category mask, allow list on.
    int last_mask_n_ = -1;
    uint16_t last_cat_mask_ = 0;
    bool last_use_allow_ = false;

    bool initialized_ = false;
    int vocab_size_ = 0;

    // Schema tree (owned)
    std::unique_ptr<SchemaNode> schema_;

    // Per-token classification (shared pattern with JsonConstrainer)
    std::vector<uint16_t> token_categories_;
    std::vector<std::string> token_texts_;
    // 1 = no '"', '\\' or control byte: stays inside a free string. Built on first mask.
    std::vector<uint8_t> token_plain_;

    // Per-token allow mask for fine-grained control (key names, enum values)
    std::vector<uint8_t> token_allow_;
    // categories + allowed-mask + token-allow, one lifetime (F-18)
    ConstrainDeviceBuffers dev_;
    bool need_token_allow_ = false;

    // Schema FSM state
    std::vector<SchemaFrame> stack_;

    // EOS token ids — forced (everything else masked) once the root value is
    // complete, so generation stops cleanly instead of trailing free text.
    std::vector<int32_t> eos_tokens_;

    // Preamble pass-through (reasoning models emit <think>...</think> first)
    PreambleGate preamble_;

    // Tool-call envelope literals (empty = no envelope).
    std::string envelope_open_;
    std::string envelope_close_;

    // Strict OPTIONAL tool call: the open literal is NOT forced (the model emits
    // it freely); the preamble gate hands off to the body FSM on the opener.
    bool strict_optional_envelope_ = false;

    // parallel_tool_calls: re-arm the gate after each strict tool-call body so
    // the model may emit several calls (strict mode only).
    bool allow_parallel_ = false;

    // Helpers
    // C++23 deducing this: one overload serves const and non-const callers.
    template <typename Self>
    auto&& top(this Self& self) {
        return self.stack_.back();
    }

    void push_value_frame(const SchemaNode* node);

    // Strict optional tool call (#1002): preamble gate just saw the opener, so install the
    // TOOL_CALL body frame with the close literal armed (post-ENVELOPE_OPEN state) - FSM now
    // enforces the body, then the forced close literal, then EOS.
    void engage_tool_body();

    uint16_t compute_category_mask() const;
    // cat_mask: the current category mask — tokens failing it are masked by
    // the kernel anyway, so their (expensive) per-token simulation is skipped.
    void compute_token_allow_mask(uint16_t cat_mask);

    // Single-char transition over a frame stack; false if c is not legal for the current
    // phase. Drives both the real update path (stack_) and per-token mask simulation (cloned
    // stack) - one source of truth for the schema grammar.
    [[nodiscard]] bool sim_advance(std::vector<SchemaFrame>& stk, char c) const;
    // schema_constrain_sim.cpp: one step per phase sim_advance dispatches to; `space` = isspace(c).
    [[nodiscard]] bool sim_tool_phase(std::vector<SchemaFrame>& stk, char c, bool space) const;
    [[nodiscard]] bool sim_value_start(std::vector<SchemaFrame>& stk, char c, bool space) const;
    [[nodiscard]] bool sim_object_open(std::vector<SchemaFrame>& stk, char c, bool space) const;
    [[nodiscard]] bool sim_object_key(SchemaFrame& f, char c) const;
    [[nodiscard]] bool sim_object_after_key(std::vector<SchemaFrame>& stk, char c, bool space) const;
    [[nodiscard]] bool sim_free_value(std::vector<SchemaFrame>& stk, char c, bool space) const;
    [[nodiscard]] bool sim_object_next(std::vector<SchemaFrame>& stk, char c, bool space) const;
    [[nodiscard]] bool sim_array_open(std::vector<SchemaFrame>& stk, char c, bool space) const;
    [[nodiscard]] bool sim_array_after_item(std::vector<SchemaFrame>& stk, char c, bool space) const;
    [[nodiscard]] bool sim_string_pattern(std::vector<SchemaFrame>& stk, char c) const;
    [[nodiscard]] bool sim_enum_value(std::vector<SchemaFrame>& stk, char c) const;
    [[nodiscard]] bool sim_envelope_open(std::vector<SchemaFrame>& stk, char c, bool space) const;
    [[nodiscard]] bool sim_xml_fn_name(SchemaFrame& f, char c) const;
    [[nodiscard]] bool sim_xml_param_key(SchemaFrame& f, char c) const;
    [[nodiscard]] bool sim_xml_raw_value(SchemaFrame& f, char c) const;

    // Find property schema by key name
    const SchemaNode* find_property(const SchemaNode* obj, const std::string& key) const;

    // Check if a string is a valid prefix of any remaining property name
    bool is_valid_key_prefix(const SchemaNode* obj, const std::string& prefix,
                             const std::set<std::string>& emitted) const;

    // Check if prefix matches any enum value
    bool is_valid_enum_prefix(const std::vector<std::string>& values, const std::string& prefix) const;
    // XML enum parameter: one value char (member prefix, then "\n</parameter>"); false = illegal.
    [[nodiscard]] bool xml_enum_step(SchemaFrame& f, char c) const;
    // ENUM_LITERAL: one char; a complete member hands a non-extending char back to the parent.
    [[nodiscard]] bool enum_literal_step(std::vector<SchemaFrame>& stk, char c) const;

    // True if the current string can legally close: regex accepts and length
    // constraints satisfied.
    bool can_close_string(const SchemaFrame& f, const std::vector<int>& states, int len) const;

    // schema_constrain_steps.cpp: phase steps sim_advance delegates to.
    // anyOf at VALUE_START: one branch sub-stack per alternative, then the first char.
    [[nodiscard]] bool any_of_start(std::vector<SchemaFrame>& stk, char c) const;
    // ANY_OF_BRANCHES: feed every branch; drop the dead, splice a lone survivor, pop when done.
    [[nodiscard]] bool any_of_step(std::vector<SchemaFrame>& stk, char c) const;
    // NUMBER / INTEGER at VALUE_START and inside NUMBER_VALUE (digit caps, RFC 8259, bounds).
    [[nodiscard]] static bool number_start(SchemaFrame& f, char c);
    [[nodiscard]] bool number_step(std::vector<SchemaFrame>& stk, char c) const;
    // Resolved schema of array item `index` (prefixItems, items, any value); null when the schema
    // allows no item there.
    [[nodiscard]] const SchemaNode* item_schema(const SchemaNode* arr, int index) const;
    [[nodiscard]] bool push_array_item(std::vector<SchemaFrame>& stk, int index) const;
    // Pushes the value frame of the key just closed: `prop` when declared, else the
    // additionalProperties schema or any value.
    void push_property_value(std::vector<SchemaFrame>& stk, const SchemaNode* prop) const;
    // Category mask of a value of `node` at its first char.
    [[nodiscard]] static uint16_t value_start_categories(const SchemaNode* node);
    // Object frame may close ('}') / take another key (',').
    [[nodiscard]] static bool object_may_close(const SchemaFrame& f);
    [[nodiscard]] static bool object_may_add_key(const SchemaFrame& f);
};

}  // namespace imp
