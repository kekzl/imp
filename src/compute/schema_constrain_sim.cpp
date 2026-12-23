// SchemaConstrainer::sim_advance and its per-phase steps: the transition simulator, one switch
// over SchemaPhase dispatching to one step per phase (moved from schema_constrain.cu, bodies
// verbatim). Host code run per char per candidate token: no allocation beyond the original's.
#include "compute/schema_constrain.h"

#include "compute/schema_xml_delim.h"

#include <cctype>

namespace imp {

namespace {

// Whitespace chars allowed before a forced envelope open literal: "\n\n" after </think>.
// Unbounded, Phi-4 emitted tabs until max_tokens (#2273).
constexpr int kEnvelopeLeadWsMax = 2;

// Qwen-Coder XML tool-call body (XML_TOOL_CALL):
//   <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>
// Tags literal, name/keys unquoted enums, VALUES raw text (multi-line, unescaped) ending
// at "\n</parameter>".

const char* const kXmlFnOpen = "<function=";
const std::string kXmlParamOpen = "\n<parameter=";
const std::string kXmlFnClose = "\n</function>";

// Chosen tool's parameter schema for an XML body frame (root defs entry). REVERSE scan:
// hoisted "<tool>/<def>" entries precede tool entries, so a tool whose name collides with
// a hoisted key (e.g. tool "a/B" next to tool "a" hoisting $def "B") still binds its own
// entry, which always comes later.
const SchemaNode* xml_tool_params(const SchemaNode* root, const std::string& chosen) {
    if (!root)
        return nullptr;
    for (auto it = root->defs.rbegin(); it != root->defs.rend(); ++it) {
        if (it->first == chosen)
            return resolve_schema_ref(root, it->second.get());
    }
    return nullptr;
}

// '{' / '[' at VALUE_START: opens the container in `phase`. Depth cap: recursive $ref schemas
// allow unbounded nesting; refuse to open deeper than kMaxSchemaStackDepth (any finite nesting
// still satisfies the schema, so this only forces closure).
inline bool open_container(const std::vector<SchemaFrame>& stk, SchemaFrame& f, char c, char open,
                           SchemaPhase phase) {
    if (c == open) {
        if (schema_stack_depth(stk) >= kMaxSchemaStackDepth)
            return false;
        f.phase = phase;
        return true;
    }
    return false;
}

// First char of a forced literal (true/false/null, "<function="): `c` must be target[0].
inline bool literal_start(SchemaFrame& f, char c, const char* target, SchemaPhase phase) {
    if (c != target[0])
        return false;
    f.phase = phase;
    f.literal_target = target;
    f.literal_pos = 1;
    return true;
}

inline bool string_start(SchemaFrame& f, char c) {
    if (c == '"') {
        if ((f.node->pattern_nfa && f.node->pattern_nfa->compiled()) || f.node->min_length >= 0 ||
            f.node->max_length >= 0) {
            f.phase = SchemaPhase::STRING_PATTERN;
            f.string_len = 0;
            f.pattern_escape = false;
            if (f.node->pattern_nfa && f.node->pattern_nfa->compiled())
                f.regex_states = f.node->pattern_nfa->start_set();
            else
                f.regex_states.clear();
        } else {
            f.phase = SchemaPhase::STRING_VALUE;
        }
        return true;
    }
    return false;
}

// Exact member of the frame node's enum_values (ENUM_VALUE close, XML tool-name tag close).
inline bool enum_exact(const SchemaFrame& f) {
    if (f.node) {
        for (auto& v : f.node->enum_values)
            if (v == f.enum_buffer)
                return true;
    }
    return false;
}

inline bool string_value_step(std::vector<SchemaFrame>& stk, char c) {
    SchemaFrame& f = stk.back();
    if (c == '\\') {
        f.phase = SchemaPhase::STRING_ESCAPE;
        f.escape.begin();
        return true;
    }
    if (c == '"') {
        stk.pop_back();
        sim_fixup_parent(stk);
        return true;
    }
    // JSON forbids raw control chars (U+0000-U+001F) in strings; they must arrive escaped
    // (\n, \uXXXX). Multi-char tokens whose first char passes the category mask (e.g.
    // `"<newline>`) used to smuggle them through, producing unparseable output.
    if (static_cast<unsigned char>(c) < 0x20)
        return false;
    return true;  // any content char
}

inline bool string_escape_step(SchemaFrame& f, char c) {
    if (!f.escape.step(c))
        return false;
    if (f.escape.done())
        f.phase = SchemaPhase::STRING_VALUE;
    return true;
}

inline bool literal_value_step(std::vector<SchemaFrame>& stk, char c) {
    SchemaFrame& f = stk.back();
    if (f.literal_pos >= static_cast<int>(f.literal_target.size()))
        return false;
    if (c != f.literal_target[f.literal_pos])
        return false;  // wrong char for true/false/null
    f.literal_pos++;
    if (f.literal_pos >= static_cast<int>(f.literal_target.size())) {
        stk.pop_back();
        sim_fixup_parent(stk);
    }
    return true;
}

inline bool envelope_close_step(std::vector<SchemaFrame>& stk, char c) {
    SchemaFrame& f = stk.back();
    if (f.literal_pos < static_cast<int>(f.literal_target.size()) && c == f.literal_target[f.literal_pos]) {
        f.literal_pos++;
        if (f.literal_pos == static_cast<int>(f.literal_target.size())) {
            stk.pop_back();  // envelope done - stack drains, EOS is forced
            sim_fixup_parent(stk);
        }
        return true;
    }
    return false;
}

inline bool xml_fn_open_step(SchemaFrame& f, char c) {
    if (f.literal_pos < static_cast<int>(f.literal_target.size()) && c == f.literal_target[f.literal_pos]) {
        f.literal_pos++;
        if (f.literal_pos == static_cast<int>(f.literal_target.size())) {
            f.phase = SchemaPhase::XML_FN_NAME;
            f.enum_buffer.clear();
        }
        return true;
    }
    return false;
}

inline bool xml_params_step(std::vector<SchemaFrame>& stk, char c) {
    SchemaFrame& f = stk.back();
    // On a fresh line: "\n<parameter=" while unemitted params remain,
    // "\n</function>" once the required set is emitted.
    const SchemaNode* tool = f.xml_tool;
    if (!tool)
        return false;
    bool can_param = false;
    for (auto& [pname, _] : tool->properties) {
        if (!f.emitted_keys.contains(pname)) {
            can_param = true;
            break;
        }
    }
    bool can_close = true;
    for (auto& req : tool->required) {
        if (!f.emitted_keys.contains(req)) {
            can_close = false;
            break;
        }
    }
    const std::string next = f.key_buffer + c;
    const bool param_pfx = can_param && kXmlParamOpen.starts_with(next);
    const bool close_pfx = can_close && kXmlFnClose.starts_with(next);
    if (!param_pfx && !close_pfx)
        return false;
    f.key_buffer = next;
    if (param_pfx && next.size() == kXmlParamOpen.size()) {
        f.phase = SchemaPhase::XML_PARAM_KEY;
        f.key_buffer.clear();
    } else if (close_pfx && next.size() == kXmlFnClose.size()) {
        stk.pop_back();  // body complete - the envelope frame takes over
        sim_fixup_parent(stk);
    }
    return true;
}

}  // namespace

// Transition simulator: single source of truth for the schema grammar. Drives both the
// real update path (on stack_) and per-token mask legality (on a cloned stack). Returns
// false on any illegal transition, rejecting a multi-char token spanning phase
// transitions (`{}`, `":"`, `"Why`, `0.98`, trailing comma) as a whole.
bool SchemaConstrainer::sim_advance(std::vector<SchemaFrame>& stk, char c) const {
    if (stk.empty())
        return false;  // trailing content after the root value completed

    SchemaFrame& f = stk.back();
    const bool space = std::isspace(static_cast<unsigned char>(c)) != 0;

    switch (f.phase) {
        case SchemaPhase::VALUE_START:
            return sim_value_start(stk, c, space);
        case SchemaPhase::OBJECT_OPEN:
            return sim_object_open(stk, c, space);
        case SchemaPhase::OBJECT_KEY:
            return sim_object_key(f, c);
        case SchemaPhase::OBJECT_AFTER_KEY:
            return sim_object_after_key(stk, c, space);
        case SchemaPhase::FREE_VALUE:
            return sim_free_value(stk, c, space);
        // OBJECT_COLON: the value is normally handled by the pushed sub-frame; this branch
        // only fires for robustness if a comma/brace reaches the colon frame.
        case SchemaPhase::OBJECT_COLON:
        case SchemaPhase::OBJECT_AFTER_VALUE:
            return sim_object_next(stk, c, space);
        case SchemaPhase::ARRAY_OPEN:
            return sim_array_open(stk, c, space);
        case SchemaPhase::ARRAY_AFTER_ITEM:
            return sim_array_after_item(stk, c, space);
        case SchemaPhase::STRING_VALUE:
            return string_value_step(stk, c);
        case SchemaPhase::STRING_PATTERN:
            return sim_string_pattern(stk, c);
        case SchemaPhase::STRING_ESCAPE:
            return string_escape_step(f, c);
        case SchemaPhase::NUMBER_VALUE:
            return number_step(stk, c);
        case SchemaPhase::ANY_OF_BRANCHES:
            return any_of_step(stk, c);
        case SchemaPhase::LITERAL_VALUE:
            return literal_value_step(stk, c);
        case SchemaPhase::ENUM_VALUE:
            return sim_enum_value(stk, c);
        case SchemaPhase::ENUM_LITERAL:
            return enum_literal_step(stk, c);
        default:  // tool-call envelope and XML body phases, BRANCH_END, DONE
            return sim_tool_phase(stk, c, space);
    }
}

bool SchemaConstrainer::sim_tool_phase(std::vector<SchemaFrame>& stk, char c, bool space) const {
    SchemaFrame& f = stk.back();
    switch (f.phase) {
        case SchemaPhase::ENVELOPE_OPEN:
            return sim_envelope_open(stk, c, space);
        case SchemaPhase::ENVELOPE_CLOSE:
            return envelope_close_step(stk, c);
        case SchemaPhase::XML_FN_OPEN:
            return xml_fn_open_step(f, c);
        case SchemaPhase::XML_FN_NAME:
            return sim_xml_fn_name(f, c);
        case SchemaPhase::XML_PARAMS:
            return xml_params_step(stk, c);
        case SchemaPhase::XML_PARAM_KEY:
            return sim_xml_param_key(f, c);
        case SchemaPhase::XML_RAW_VALUE:
            return sim_xml_raw_value(f, c);
        case SchemaPhase::BRANCH_END:
            return false;  // a branch reduced to this has finished its value (any_of_step)
        default:           // DONE
            return false;
    }
}

bool SchemaConstrainer::sim_value_start(std::vector<SchemaFrame>& stk, char c, bool space) const {
    SchemaFrame& f = stk.back();
    if (space)
        return true;
    if (!f.node) {
        stk.pop_back();  // unconstrained value - accept opaquely
        return true;
    }
    switch (f.node->type) {
        case SchemaType::OBJECT:
            return open_container(stk, f, c, '{', SchemaPhase::OBJECT_OPEN);
        case SchemaType::ARRAY:
            return open_container(stk, f, c, '[', SchemaPhase::ARRAY_OPEN);
        case SchemaType::STRING:
            return string_start(f, c);
        case SchemaType::NUMBER:
        case SchemaType::INTEGER:
            return number_start(f, c);
        case SchemaType::BOOLEAN:
            return literal_start(f, c, "true", SchemaPhase::LITERAL_VALUE) ||
                   literal_start(f, c, "false", SchemaPhase::LITERAL_VALUE);
        case SchemaType::NULL_TYPE:
            return literal_start(f, c, "null", SchemaPhase::LITERAL_VALUE);
        case SchemaType::ENUM:
            if (c == '"' && !f.node->enum_values.empty()) {
                f.phase = SchemaPhase::ENUM_VALUE;
                f.enum_buffer.clear();
                return true;
            }
            f.phase = SchemaPhase::ENUM_LITERAL;
            f.enum_buffer.clear();
            return enum_literal_step(stk, c);
        case SchemaType::ANY_OF:
            // One branch per alternative until the first chars tell them apart.
            return any_of_start(stk, c);
        case SchemaType::ANY:
            // Undescribed value: the JSON grammar owns it (#1729).
            stk.pop_back();
            push_free_value(stk);
            return sim_advance(stk, c);
        case SchemaType::TOOL_CALL:
            // Tool-call body - an object with ordered keys (#1002).
            return open_container(stk, f, c, '{', SchemaPhase::OBJECT_OPEN);
        case SchemaType::XML_TOOL_CALL:
            // Qwen-Coder XML body - the <function= tag opens it (any
            // leading whitespace was consumed by `space` above).
            return literal_start(f, c, kXmlFnOpen, SchemaPhase::XML_FN_OPEN);
        default:
            return false;
    }
}

bool SchemaConstrainer::sim_object_open(std::vector<SchemaFrame>& stk, char c, bool space) const {
    SchemaFrame& f = stk.back();
    if (space)
        return true;
    if (c == '}') {
        // After a comma a key is mandatory - closing here is a trailing
        // comma. Otherwise close only once required keys are present.
        if (f.after_comma || !object_may_close(f))
            return false;
        stk.pop_back();
        sim_fixup_parent(stk);
        return true;
    }
    if (c == '"' && object_may_add_key(f)) {
        f.phase = SchemaPhase::OBJECT_KEY;
        f.key_buffer.clear();
        f.after_comma = false;
        return true;
    }
    return false;
}

namespace {
// Keys and enum values are matched in the spelling they have between the quotes (json_escaped).
bool spelled_starts_with(const std::string& value, const std::string& prefix) {
    return json_needs_escape(value) ? json_escaped(value).starts_with(prefix) : value.starts_with(prefix);
}
bool spelled_as(const std::string& value, const std::string& text) {
    return json_needs_escape(value) ? json_escaped(value) == text : value == text;
}
}  // namespace

bool SchemaConstrainer::sim_object_key(SchemaFrame& f, char c) const {
    // The quote after an open '\' is content: some declared key spells it.
    auto declared = [&](const std::string& text, bool whole) -> const std::string* {
        if (!f.node)
            return nullptr;
        for (auto& [name, _] : f.node->properties) {
            if (f.emitted_keys.contains(name) ||
                (f.node->type == SchemaType::TOOL_CALL && !tool_call_key_available(name, f.emitted_keys)))
                continue;
            if (whole ? spelled_as(name, text) : spelled_starts_with(name, text))
                return &name;
        }
        return nullptr;
    };
    if (c == '"' && !declared(f.key_buffer + c, false)) {
        // Close the key only if it is a complete, not-yet-emitted property.
        const std::string* name = declared(f.key_buffer, true);
        // An undeclared key: legal iff the object takes additional
        // properties, non-empty, and not already emitted (a duplicate
        // key is a desync whatever the schema says).
        if (!name && object_allows_additional(f.node) && !f.key_buffer.empty() &&
            !f.key_buffer.contains('\\') && !f.emitted_keys.contains(f.key_buffer))
            name = &f.key_buffer;
        if (!name)
            return false;
        f.current_key = *name;
        f.emitted_keys.insert(f.current_key);
        f.phase = SchemaPhase::OBJECT_AFTER_KEY;
        return true;
    }
    if (static_cast<unsigned char>(c) < 0x20)
        return false;
    // An escape only where a declared key spells it (#850: `{"\number_x":5}` passed as number_x), so an
    // undeclared key has none.
    const std::string next = f.key_buffer + c;
    if (!declared(next, false) && (!object_allows_additional(f.node) || next.contains('\\')))
        return false;
    f.key_buffer = next;
    return true;
}

bool SchemaConstrainer::sim_object_after_key(std::vector<SchemaFrame>& stk, char c, bool space) const {
    SchemaFrame& f = stk.back();
    if (space)
        return true;
    if (c == ':') {
        f.phase = SchemaPhase::OBJECT_COLON;
        const SchemaNode* prop = f.node ? find_property(f.node, f.current_key) : nullptr;
        // TOOL_CALL "arguments" resolves to the parameter schema of
        // the tool chosen by the completed "name" enum (#1002).
        if (f.node && f.node->type == SchemaType::TOOL_CALL && f.current_key == "arguments") {
            // Reverse scan: tool entries follow their hoisted "<tool>/<def>" entries, so a tool name
            // colliding with a hoisted key still binds its own entry (see xml_tool_params).
            prop = nullptr;
            for (auto it = schema_->defs.rbegin(); it != schema_->defs.rend(); ++it) {
                if (it->first == f.chosen_tool) {
                    prop = it->second.get();
                    break;
                }
            }
        }
        // No declared property: the key came in through additionalProperties, whose
        // schema (or, without one, the JSON grammar) takes the value.
        push_property_value(stk, prop);
        return true;
    }
    return false;
}

bool SchemaConstrainer::sim_free_value(std::vector<SchemaFrame>& stk, char c, bool space) const {
    SchemaFrame& f = stk.back();
    // A value the schema does not describe: the JSON grammar owns it, this frame only decides
    // where it ENDS (the char that ends a number belongs to the parent, not the value).
    // No insignificant whitespace, same reason as VALUE_START: a free value must not reopen
    // the newline escape hatch.
    if (space && f.free_grammar.current_state != JsonState::IN_STRING &&
        f.free_grammar.current_state != JsonState::IN_STRING_ESCAPE)
        return false;
    // Containers/strings/literals end ON their last char (handled below); a number has no
    // closing char - it ends at the first char that doesn't continue it, which belongs to the
    // parent's ',' or '}'. Decided on a COPY: asking the real grammar would consume the char
    // in the wrong context (its IN_NUMBER handler reprocesses it as the enclosing object's).
    // Only applies when the number is this frame's whole value (the single AFTER_VALUE stack
    // entry seeded on entry); a nested number is the grammar's own business.
    if (f.free_grammar.current_state == JsonState::IN_NUMBER && f.free_grammar.state_stack.size() == 1 &&
        f.free_grammar.state_stack.back() == JsonState::AFTER_VALUE) {
        JsonGrammar probe = f.free_grammar;
        const bool continues = probe.advance_char(c) && probe.current_state == JsonState::IN_NUMBER;
        if (!continues) {
            if (f.free_grammar.num_need_digit)
                return false;  // "1." / "1e" / "-" cannot end here
            stk.pop_back();
            sim_fixup_parent(stk);
            return sim_advance(stk, c);
        }
    }
    if (!f.free_grammar.advance_char(c))
        return false;
    // Back at the AFTER_VALUE continuation seeded on entry with nothing
    // else open: the value is complete.
    if (f.free_grammar.state_stack.empty() && f.free_grammar.current_state == JsonState::AFTER_VALUE) {
        stk.pop_back();
        sim_fixup_parent(stk);
    }
    return true;
}

// OBJECT_COLON and OBJECT_AFTER_VALUE: ',' takes another key, '}' closes the object.
bool SchemaConstrainer::sim_object_next(std::vector<SchemaFrame>& stk, char c, bool space) const {
    SchemaFrame& f = stk.back();
    if (space)
        return true;
    if (c == ',') {
        if (!object_may_add_key(f))
            return false;  // every property emitted - comma would dangle
        f.phase = SchemaPhase::OBJECT_OPEN;
        f.after_comma = true;
        return true;
    }
    if (c == '}') {
        if (!object_may_close(f))
            return false;
        stk.pop_back();
        sim_fixup_parent(stk);
        return true;
    }
    return false;
}

bool SchemaConstrainer::sim_array_open(std::vector<SchemaFrame>& stk, char c, bool space) const {
    SchemaFrame& f = stk.back();
    if (space)
        return true;
    if (c == ']') {
        if (f.node && f.node->min_items > 0)
            return false;  // empty array below minItems
        stk.pop_back();
        sim_fixup_parent(stk);
        return true;
    }
    // First item: prefixItems[0], items, or (no items schema) any value.
    if (!push_array_item(stk, 0))
        return false;
    return sim_advance(stk, c);  // process first-item char in new frame
}

bool SchemaConstrainer::sim_array_after_item(std::vector<SchemaFrame>& stk, char c, bool space) const {
    SchemaFrame& f = stk.back();
    if (space)
        return true;
    const int max_items = effective_max_items(schema_.get(), f.node);
    const bool can_close = !f.node || f.node->min_items < 0 || f.item_count >= f.node->min_items;
    if (c == ',') {
        // At the item ceiling the array must close (unless closing is
        // itself illegal via contradictory minItems - then allow the
        // comma rather than deadlock; the mask mirrors this).
        if (f.item_count >= max_items && can_close)
            return false;
        return push_array_item(stk, f.item_count);
    }
    if (c == ']') {
        if (!can_close && f.item_count < max_items)
            return false;  // below minItems and comma is still legal
        stk.pop_back();
        sim_fixup_parent(stk);
        return true;
    }
    return false;
}

bool SchemaConstrainer::sim_string_pattern(std::vector<SchemaFrame>& stk, char c) const {
    SchemaFrame& f = stk.back();
    const bool has_nfa = f.node && f.node->pattern_nfa && f.node->pattern_nfa->compiled();
    // One content byte: counts a code point at its first byte, walks the pattern.
    auto content = [&](char b, bool commit) {
        const bool starts = (b & 0xC0) != 0x80;
        if (starts && f.node && f.node->max_length >= 0 && f.string_len + 1 > f.node->max_length)
            return false;
        if (has_nfa) {
            std::vector<int> next = f.node->pattern_nfa->step(f.regex_states, static_cast<unsigned char>(b));
            if (next.empty())
                return false;  // pattern prefix died
            if (commit)
                f.regex_states = std::move(next);
        }
        if (commit)
            f.string_len += starts;
        return true;
    };
    if (f.pattern_escape) {
        // Short escapes only: \uXXXX could die on the pattern after its last digit.
        const int b = json_short_escape(c);
        if (b < 0 || !content(static_cast<char>(b), true))
            return false;
        f.pattern_escape = false;
        return true;
    }
    if (c == '\\') {
        for (const char* e = "\"\\/bfnrt"; *e; e++)
            f.pattern_escape |= content(static_cast<char>(json_short_escape(*e)), false);
        return f.pattern_escape;
    }
    if (c == '"') {
        if (!can_close_string(f, f.regex_states, f.string_len))
            return false;
        stk.pop_back();
        sim_fixup_parent(stk);
        return true;
    }
    if (static_cast<unsigned char>(c) < 0x20)
        return false;  // raw control char - see STRING_VALUE
    return content(c, true);
}

bool SchemaConstrainer::sim_enum_value(std::vector<SchemaFrame>& stk, char c) const {
    SchemaFrame& f = stk.back();
    if (!f.node)
        return false;
    const auto& vals = f.node->enum_values;
    const std::string next = f.enum_buffer + c;
    if (std::any_of(vals.begin(), vals.end(),
                    [&](const std::string& v) { return spelled_starts_with(v, next); })) {
        f.enum_buffer = next;  // a '"' after an open '\' lands here too
        return true;
    }
    if (c == '"') {
        const auto it = std::find_if(vals.begin(), vals.end(),
                                     [&](const std::string& v) { return spelled_as(v, f.enum_buffer); });
        if (it == vals.end())
            return false;  // close only on an exact enum value
        // TOOL_CALL name binding (#1002): the completed "name" enum
        // selects which parameter schema "arguments" resolves to.
        if (stk.size() >= 2) {
            SchemaFrame& parent = stk[stk.size() - 2];
            if (parent.node && parent.node->type == SchemaType::TOOL_CALL && parent.current_key == "name")
                parent.chosen_tool = *it;
        }
        stk.pop_back();
        sim_fixup_parent(stk);
        return true;
    }
    return false;
}

bool SchemaConstrainer::sim_envelope_open(std::vector<SchemaFrame>& stk, char c, bool space) const {
    SchemaFrame& f = stk.back();
    // Optional whitespace before the open literal (models emit "\n\n"
    // after </think>); inside the literal every char is forced.
    if (f.literal_pos == 0 && space)
        return f.lead_ws++ < kEnvelopeLeadWsMax;
    if (f.literal_pos < static_cast<int>(f.literal_target.size()) && c == f.literal_target[f.literal_pos]) {
        f.literal_pos++;
        if (f.literal_pos == static_cast<int>(f.literal_target.size())) {
            // Open literal complete: arm the close literal on this
            // frame and host the root value on top of it.
            f.phase = SchemaPhase::ENVELOPE_CLOSE;
            f.literal_target = envelope_close_;
            f.literal_pos = 0;
            push_schema_value(stk, resolve_schema_ref(schema_.get(), f.node));
        }
        return true;
    }
    return false;
}

bool SchemaConstrainer::sim_xml_fn_name(SchemaFrame& f, char c) const {
    if (c == '>') {
        if (!enum_exact(f))
            return false;  // the tag closes only on a complete tool name
        f.chosen_tool = f.enum_buffer;
        // Bind the parameter schema ONCE - the phases below run per
        // simulated char over the whole vocab, a per-char defs scan
        // there is hot-path cost for nothing.
        f.xml_tool = xml_tool_params(schema_.get(), f.chosen_tool);
        if (!f.xml_tool)
            return false;
        f.phase = SchemaPhase::XML_PARAMS;
        f.key_buffer.clear();
        return true;
    }
    if (!f.node || !is_valid_enum_prefix(f.node->enum_values, f.enum_buffer + c))
        return false;
    f.enum_buffer += c;
    return true;
}

bool SchemaConstrainer::sim_xml_param_key(SchemaFrame& f, char c) const {
    const SchemaNode* tool = f.xml_tool;
    if (!tool)
        return false;
    if (c == '>') {
        bool complete = false;
        for (auto& [pname, _] : tool->properties) {
            if (!f.emitted_keys.contains(pname) && pname == f.key_buffer) {
                complete = true;
                break;
            }
        }
        if (!complete)
            return false;
        f.xml_enum = nullptr;
        for (auto& [pname, pnode] : tool->properties) {
            const SchemaNode* pn = pname == f.key_buffer ? resolve_schema_ref(f.node, pnode.get()) : nullptr;
            if (pn && pn->type == SchemaType::ENUM && pn->has_enum())
                f.xml_enum = pn;
        }
        f.enum_buffer.clear();
        f.emitted_keys.insert(f.key_buffer);
        f.key_buffer.clear();
        f.phase = SchemaPhase::XML_RAW_VALUE;
        f.xml_value_open = false;  // forced opening newline not yet seen
        f.xml_delim_match = 0;
        return true;
    }
    if (!is_valid_key_prefix(tool, f.key_buffer + c, f.emitted_keys))
        return false;
    f.key_buffer += c;
    return true;
}

bool SchemaConstrainer::sim_xml_raw_value(SchemaFrame& f, char c) const {
    if (!f.xml_value_open) {
        // The value region opens with a forced newline: <parameter=KEY>\n
        if (c != '\n')
            return false;
        f.xml_value_open = true;
        // The opener doubles as the delimiter's first char: a model closing an empty value as
        // '>\n</parameter>' (one newline, not the canonical '>\n\n</parameter>') must not have its
        // close tag swallowed as value text, or the value never closes and EOS stays masked to
        // max_tokens.
        f.xml_delim_match = 1;
        return true;
    }
    if (f.xml_enum)
        return xml_enum_step(f, c);
    // Any char is legal value text; only the delimiter tracker moves.
    f.xml_delim_match = xml_delim_step(kXmlParamDelim, f.xml_delim_match, c);
    if (f.xml_delim_match == static_cast<int>(kXmlParamDelim.size())) {
        // "\n</parameter>" complete - back to the tag choice.
        f.phase = SchemaPhase::XML_PARAMS;
        f.key_buffer.clear();
        f.xml_delim_match = 0;
    }
    return true;
}

}  // namespace imp
