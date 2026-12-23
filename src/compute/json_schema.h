#pragma once

#include "compute/json_number_bounds.h"

#include <string>
#include <vector>
#include <memory>
#include <cstdint>

namespace imp {

// Regex -> NFA (host-side) for JSON-Schema "pattern" token-level constraining. NOT a full
// regex engine. Supported: literals; . (any char but newline); \d \D \w \W \s \S and
// negations; backslash-escaped metachars; [...] / [^...] classes with a-z ranges and \d/\w/\s
// shorthands; * + ? (greedy, but matching is set-based so greediness is irrelevant); {n} {n,}
// {n,m}; ( ); a|b alternation; ^ $ anchors (accepted as no-ops since JSON-Schema pattern is
// unanchored by spec; we always anchor the whole string; mid-pattern ^/$ unsupported).
// NOT supported: backreferences, lookaround, named groups, non-greedy ?, unicode property
// escapes, \b. compile() returns false for patterns it can't represent; callers then skip
// pattern enforcement.

// Construct in `p` that RegexNfa would compile into a different language (lookaround, named
// groups, \b, backreferences; anchors unless anchors_ok), nullptr when clean. Call before compile().
const char* regex_unsupported_construct(const std::string& p, bool anchors_ok);

// A single NFA transition: an edge that consumes one input char if `is_epsilon`
// is false (matching when char_class[ch]==true), or a free epsilon move.
struct NfaEdge {
    int to = -1;
    bool is_epsilon = true;
    // 256-entry membership table for the byte that this edge accepts.
    std::vector<uint8_t> char_class;  // size 256 when !is_epsilon
};

struct NfaState {
    std::vector<NfaEdge> edges;
    bool accepting = false;
};

class RegexNfa {
public:
    // Compile `pattern` into a Thompson NFA. Returns false on unsupported
    // syntax (caller should treat as "no pattern constraint").
    [[nodiscard]] bool compile(const std::string& pattern);

    [[nodiscard]] bool compiled() const { return compiled_; }

    // Epsilon-closure of the start state.
    std::vector<int> start_set() const;

    // Step the active state set with one input byte; returns the new set
    // (may be empty -> the prefix is now dead).
    std::vector<int> step(const std::vector<int>& states, unsigned char c) const;

    // True if any state in `states` is accepting.
    [[nodiscard]] bool accepts(const std::vector<int>& states) const;

    // True when no string matches (`[^\s\S]`): no accepting state is reachable over epsilon
    // edges and edges with a non-empty class. Exact, O(states + edges).
    [[nodiscard]] bool language_empty() const;

    // Bounds on what one pattern may cost: request-supplied text on an unauthenticated endpoint,
    // both limits below were unbounded (#1608, #1609). kMaxRepeat mirrors the GBNF parser's own
    // bound (gbnf_parser.cpp:18): {n,m} clones the atom n times, so n is an allocation count.
    // kMaxStates bounds the nested form, which multiplies rather than adds:
    // (((a{100}){100}){100}){100} is 28 bytes and asks for ~10^8 states, each with a 256-entry
    // char class.
    static constexpr long kMaxRepeat = 1024;
    static constexpr size_t kMaxStates = 100000;
    static constexpr int kMaxDepth = 64;

private:
    std::vector<NfaState> states_;
    int start_ = -1;
    int accept_ = -1;
    bool compiled_ = false;

    // Parser scratch
    const std::string* src_ = nullptr;
    size_t pos_ = 0;
    bool error_ = false;
    int depth_ = 0;

    int new_state();
    void add_epsilon(int from, int to);
    void add_edge(int from, int to, const std::vector<uint8_t>& cls);
    void epsilon_closure(std::vector<int>& set) const;

    // Recursive-descent Thompson construction. Each returns a (start, accept)
    // fragment pair via out params; returns false on error.
    struct Frag {
        int start;
        int accept;
    };
    [[nodiscard]] bool parse_alt(Frag& out);
    [[nodiscard]] bool parse_concat(Frag& out);
    [[nodiscard]] bool parse_repeat(Frag& out);
    [[nodiscard]] bool parse_atom(Frag& out);
    [[nodiscard]] bool parse_class(Frag& out);  // [...]
    [[nodiscard]] static bool make_shorthand(char esc, std::vector<uint8_t>& cls);  // \d \w \s ...
};

enum class SchemaType {
    STRING,
    NUMBER,
    INTEGER,
    BOOLEAN,
    NULL_TYPE,
    OBJECT,
    ARRAY,
    ENUM,
    ANY_OF,  // anyOf / oneOf / a type array / nullable: one branch must match
    ANY,     // no type and no type-implying keyword (`{}`, Pydantic Any): any JSON value
    REF,     // $ref to a $defs/definitions entry (or "#" = schema root)
    // Tool-call body {"name":"<tool>","arguments":{...}} (#1002): an OBJECT-like node with
    // ORDERED keys (name before arguments) whose "arguments" schema resolves dynamically to the
    // chosen tool's parameter schema. properties = [(name, ENUM over tool names), (arguments, free
    // placeholder)]; defs = [(tool name, parameter schema)]. Built via build_tool_call_schema(),
    // never parsed from JSON.
    TOOL_CALL,
    // Qwen-Coder XML tool-call body: <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...
    // </function>. Name lives in the tag (enum_values=tool names), parameter keys come from the
    // chosen tool's properties (defs=[(tool name, parameter schema)], same layout as TOOL_CALL);
    // values are raw text delimited by "\n</parameter>", never JSON. Built via
    // build_xml_tool_call_schema(), never parsed from JSON.
    XML_TOOL_CALL,
};

struct SchemaNode {
    SchemaType type = SchemaType::STRING;

    // OBJECT
    std::vector<std::pair<std::string, std::unique_ptr<SchemaNode>>> properties;
    std::vector<std::string> required;
    bool additional_properties = false;
    // additionalProperties as a schema (Pydantic Dict[str, T]): the value schema of undeclared
    // keys; null = undescribed. minProperties / maxProperties: -1 = unset.
    std::unique_ptr<SchemaNode> additional_schema;
    int min_properties = -1;
    int max_properties = -1;

    // ARRAY
    std::unique_ptr<SchemaNode> items;
    // prefixItems (Pydantic tuple): position i < size takes prefix_items[i], later ones `items`;
    // items_false ("items": false) forbids later positions.
    std::vector<std::unique_ptr<SchemaNode>> prefix_items;
    bool items_false = false;
    // ARRAY constraints (JSON Schema "minItems" / "maxItems"). -1 = unset.
    int min_items = -1;
    int max_items = -1;

    // NUMBER / INTEGER: minimum / maximum / exclusiveMinimum / exclusiveMaximum.
    NumberBounds bounds;

    // ENUM: string members (content without quotes) and non-string members as their raw JSON
    // text ("1", "-2.5", "true", "null"), emitted verbatim.
    std::vector<std::string> enum_values;
    std::vector<std::string> enum_literals;
    bool has_enum() const { return !enum_values.empty() || !enum_literals.empty(); }

    // ANY_OF
    std::vector<std::unique_ptr<SchemaNode>> any_of;

    // REF: name of the referenced definition ("#" = schema root). Resolved against the ROOT node's
    // `defs` table at constrain time, so recursive/mutually-recursive schemas are representable
    // without ownership cycles (frames hold non-owning resolved pointers).
    std::string ref_name;

    // Definitions table ($defs / definitions). Collected from anywhere in the
    // schema document and attached to the ROOT node by parse_json_schema().
    std::vector<std::pair<std::string, std::unique_ptr<SchemaNode>>> defs;

    // STRING constraints (JSON Schema "pattern" / "minLength" / "maxLength").
    std::string pattern;       // raw regex source; empty = no pattern
    int min_length = -1;       // -1 = unset
    int max_length = -1;       // -1 = unset
    // Compiled NFA for `pattern`, lazily built at schema-load time. Shared via
    // shared_ptr so clone() doesn't recompile. Null if no/unsupported pattern.
    std::shared_ptr<RegexNfa> pattern_nfa;

    // Deep copy
    std::unique_ptr<SchemaNode> clone() const;
    std::unique_ptr<SchemaNode> clone_leaf() const;  // without properties, items, anyOf, defs
};

// Calls fn on every child schema of `node` (properties, items, prefixItems, anyOf,
// additionalProperties, defs) until fn returns false; returns false then.
template <typename Node, typename Fn>
[[nodiscard]] bool for_each_schema_child(Node* node, const Fn& fn) {
    for (auto& [name, prop] : node->properties)
        if (!fn(prop.get()))
            return false;
    for (SchemaNode* single : {node->items.get(), node->additional_schema.get()})
        if (single && !fn(single))
            return false;
    for (auto* list : {&node->prefix_items, &node->any_of})
        for (auto& sub : *list)
            if (!fn(sub.get()))
                return false;
    for (auto& [name, def] : node->defs)
        if (!fn(def.get()))
            return false;
    return true;
}

// Bounds on what a request's schema may grow into (a 1 KB body reached 3^25 nodes): nodes copied by anyOf
// inheritance, and anyOf alternatives alive on a value's first character. Past them: 400.
inline constexpr size_t kMaxSchemaClonedNodes = 65536;
inline constexpr size_t kMaxSchemaAlternatives = 1024;

// Parses a JSON Schema string into a SchemaNode tree. Supports $defs/definitions +
// "$ref": "#/$defs/<name>" | "#/definitions/<name>" | "#", including recursive and
// mutually-recursive definitions (pydantic/zod emit $defs+$ref for nested models). Returns
// nullptr on parse failure or an unresolved $ref (callers then decline constrained decoding);
// `error` then names the keyword, member or $ref that fired.
std::unique_ptr<SchemaNode> parse_json_schema(const std::string& json, std::string* error = nullptr);

// First `pattern` in the tree the regex engine could not compile (the node stays unconstrained),
// nullptr when every pattern is enforced. Admission refuses on it; tool schemas stay tolerant.
const std::string* first_unenforced_pattern(const SchemaNode* root);

// Resolves a (possibly REF) node against the root's defs table. Returns the node itself when
// not a REF; nullptr on a missing target or a pure ref->ref cycle (parse_json_schema validates
// both, so runtime hits are defensive only).
const SchemaNode* resolve_schema_ref(const SchemaNode* root, const SchemaNode* node);

// Builds a TOOL_CALL root node (#1002) from (tool name, parameter-schema JSON) pairs. Every
// parameter schema must parse AND carry enforceable structure (an object with >=1 property, or
// an enum); a free-form/opaque schema dead-ends the key phase, so the builder returns nullptr
// and the caller falls back to prompt-hint-only tool choice.
std::unique_ptr<SchemaNode> build_tool_call_schema(
    const std::vector<std::pair<std::string, std::string>>& tools);

// Same contract for the Qwen-Coder XML dialect: an XML_TOOL_CALL root whose enum_values are
// the tool names and whose defs carry each tool's parameter schema (keys+required drive the
// FSM; values are raw text). Same enforceability gates as build_tool_call_schema.
std::unique_ptr<SchemaNode> build_xml_tool_call_schema(
    const std::vector<std::pair<std::string, std::string>>& tools);

// Llama3 / Harmony forced call: the envelope names the function, so the constraint root is the
// tool's own parameter schema. An object with properties, or a zero-arg tool (properties empty,
// additionalProperties false: body `{}`); anything else returns nullptr (prompt hint).
std::unique_ptr<SchemaNode> build_bare_args_schema(const std::string& params);

// Free-form object ({"type":"object"}, no properties / enum / value schema / property count, keys open):
// the any-JSON constrainer takes it, same language at lower cost. A closed one (additionalProperties
// false) is exactly `{}` and stays on the schema FSM; it was "any object" before B-180.
[[nodiscard]] inline bool schema_is_free_form_object(const SchemaNode* res) {
    return res && res->type == SchemaType::OBJECT && res->properties.empty() && !res->has_enum() &&
           res->additional_properties && !res->additional_schema && res->min_properties < 0 &&
           res->max_properties < 0;
}

}  // namespace imp
