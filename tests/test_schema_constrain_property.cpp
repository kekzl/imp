// Property tests for the json_schema FSM (companion to test_json_constrain_property.cpp's
// schema-less json_object grammar), attacking #761 (runaway digit run), #850 (backslash in
// keys), #1014 (minItems/maxItems), each originally found by symptom, not a test.
// No external oracle: the generator emits a schema and a CONFORMING document together, so
// conformance is known by construction. CPU-only: init_grammar_for_test() skips tokenizer
// classification/device buffers, running in the unit lane the GPU batteries never guard on a PR.

#include <gtest/gtest.h>

#include "compute/json_schema.h"
#include "compute/schema_constrain.h"

#include <memory>
#include <random>
#include <string>
#include <vector>

namespace imp {
namespace {

constexpr uint32_t kSeed = 0x5C4E3A01;

struct Generated {
    std::string schema;  // JSON Schema text
    std::string doc;     // a document that conforms to it, by construction
};

// Every generated object makes ALL properties required and emits them in
// schema order: the tightest, least ambiguous shape, so a rejection is a real
// finding rather than the FSM exercising a legitimate freedom.
Generated gen_node(std::mt19937& rng, int depth) {
    std::uniform_int_distribution<int> pick(0, depth < 2 ? 6 : 4);
    switch (pick(rng)) {
        case 0:
            return {R"({"type":"string"})", "\"abc\""};
        case 1:
            return {R"({"type":"integer"})", "42"};
        case 2:
            return {R"({"type":"number"})", "2.5"};
        case 3:
            return {R"({"type":"boolean"})", "true"};
        case 4:
            return {R"({"type":"string","enum":["red","green"]})", "\"green\""};
        case 5: {  // object
            std::uniform_int_distribution<int> n(1, 3);
            const int count = n(rng);
            std::string props, req, doc = "{";
            for (int i = 0; i < count; i++) {
                Generated child = gen_node(rng, depth + 1);
                const std::string key = "p" + std::to_string(i);
                if (i) {
                    props += ",";
                    req += ",";
                    doc += ",";
                }
                props += "\"" + key + "\":" + child.schema;
                req += "\"" + key + "\"";
                doc += "\"" + key + "\":" + child.doc;
            }
            return {R"({"type":"object","properties":{)" + props + R"(},"required":[)" + req + "]}",
                    doc + "}"};
        }
        default: {  // array with an explicit minItems the document satisfies
            Generated item = gen_node(rng, depth + 1);
            std::uniform_int_distribution<int> n(1, 3);
            const int count = n(rng);
            std::string doc = "[";
            for (int i = 0; i < count; i++) {
                if (i)
                    doc += ",";
                doc += item.doc;
            }
            return {R"({"type":"array","items":)" + item.schema + R"(,"minItems":)" + std::to_string(count) +
                        "}",
                    doc + "]"};
        }
    }
}

// Root must be an object or array.
Generated gen_document(std::mt19937& rng) {
    for (;;) {
        Generated g = gen_node(rng, 0);
        if (!g.doc.empty() && (g.doc.front() == '{' || g.doc.front() == '['))
            return g;
    }
}

// Build a constrainer over `schema_json`; returns nullptr if the schema fails
// to parse (a generator bug, which the caller asserts on).
std::unique_ptr<SchemaConstrainer> make_fsm(const std::string& schema_json) {
    auto schema = parse_json_schema(schema_json);
    if (!schema)
        return nullptr;
    auto sc = std::make_unique<SchemaConstrainer>();
    if (!sc->init_grammar_for_test(std::move(schema)))
        return nullptr;
    return sc;
}

// ===========================================================================
// P1 — Soundness: a document built to satisfy its schema must be accepted.
// ===========================================================================
TEST(SchemaConstrainPropertyTest, AcceptsConformingDocument) {
    std::mt19937 rng(kSeed);
    for (int i = 0; i < 500; i++) {
        Generated g = gen_document(rng);
        auto sc = make_fsm(g.schema);
        ASSERT_NE(sc, nullptr) << "schema failed to parse: " << g.schema;
        EXPECT_TRUE(sc->token_legal(g.doc))
            << "FSM rejected conforming document\n  schema: " << g.schema << "\n  doc:    " << g.doc;
    }
}

// P2: every prefix of a conforming document must stay legal - that is the state the model
// occupies mid-generation.
TEST(SchemaConstrainPropertyTest, AcceptsEveryPrefixOfConformingDocument) {
    std::mt19937 rng(kSeed + 1);
    for (int i = 0; i < 200; i++) {
        Generated g = gen_document(rng);
        auto sc = make_fsm(g.schema);
        ASSERT_NE(sc, nullptr);
        for (size_t cut = 1; cut < g.doc.size(); cut++) {
            EXPECT_TRUE(sc->token_legal(g.doc.substr(0, cut)))
                << "FSM rejected prefix [" << g.doc.substr(0, cut) << "]\n  schema: " << g.schema
                << "\n  doc:    " << g.doc;
        }
    }
}

// P3: closing an object before its required properties are emitted must be refused ({} against
// a schema with required keys is the minimal case).
TEST(SchemaConstrainPropertyTest, RejectsObjectMissingRequiredProperties) {
    std::mt19937 rng(kSeed + 2);
    int exercised = 0;
    for (int i = 0; i < 500; i++) {
        Generated g = gen_document(rng);
        if (g.doc.front() != '{')
            continue;
        auto sc = make_fsm(g.schema);
        ASSERT_NE(sc, nullptr);
        EXPECT_FALSE(sc->token_legal("{}"))
            << "FSM accepted empty object despite required properties\n  schema: " << g.schema;
        exercised++;
    }
    EXPECT_GT(exercised, 0) << "no object roots generated — test would be vacuous";
}

// P4 (#1014): closing an array before minItems are emitted must be refused.
TEST(SchemaConstrainPropertyTest, RejectsArrayBelowMinItems) {
    std::mt19937 rng(kSeed + 3);
    int exercised = 0;
    for (int i = 0; i < 500; i++) {
        Generated g = gen_document(rng);
        if (g.doc.front() != '[')
            continue;
        auto sc = make_fsm(g.schema);
        ASSERT_NE(sc, nullptr);
        // The generator always sets minItems >= 1, so the empty array violates.
        EXPECT_FALSE(sc->token_legal("[]"))
            << "FSM accepted empty array below minItems\n  schema: " << g.schema;
        exercised++;
    }
    EXPECT_GT(exercised, 0) << "no array roots generated — test would be vacuous";
}

// P5: from any prefix of a conforming document at least one ASCII continuation must remain
// legal (release-bar 7: the sampler must always have something valid to emit).
TEST(SchemaConstrainPropertyTest, NoDeadEndStates) {
    std::mt19937 rng(kSeed + 4);
    for (int i = 0; i < 150; i++) {
        Generated g = gen_document(rng);
        auto sc = make_fsm(g.schema);
        ASSERT_NE(sc, nullptr);
        for (size_t cut = 1; cut < g.doc.size(); cut++) {
            const std::string prefix = g.doc.substr(0, cut);
            bool any_legal = false;
            for (int ch = 0x20; ch < 0x7F && !any_legal; ch++) {
                if (sc->token_legal(prefix + static_cast<char>(ch)))
                    any_legal = true;
            }
            EXPECT_TRUE(any_legal) << "dead end after [" << prefix << "]\n  schema: " << g.schema
                                   << "\n  doc:    " << g.doc;
        }
    }
}

// P6: a string value outside the enum must be refused at the point it becomes unambiguous.
TEST(SchemaConstrainPropertyTest, RejectsValueOutsideEnum) {
    auto sc = make_fsm(
        R"({"type":"object","properties":{"c":{"type":"string","enum":["red","green"]}},"required":["c"]})");
    ASSERT_NE(sc, nullptr);
    EXPECT_TRUE(sc->token_legal(R"({"c":"red"})"));
    EXPECT_TRUE(sc->token_legal(R"({"c":"green"})"));
    EXPECT_FALSE(sc->token_legal(R"({"c":"blue"})"));
    EXPECT_FALSE(sc->token_legal(R"({"c":"redd"})"));  // valid prefix, invalid whole
}

// #1104: the schema FSM accepted '.', 'e', 'E', '+', '-' unconditionally in NUMBER_VALUE
// (same permissive grammar as JsonConstrainer), so "3.5.5.5..." was legal and a degenerating
// model could not be forced to close the number - live symptom: truncated, unparseable JSON.
TEST(SchemaConstrainPropertyTest, NumberGrammarMatchesRfc8259) {
    const std::string schema = R"({"type":"object","properties":{"v":{"type":"number"}},)"
                               R"("required":["v"],"additionalProperties":false})";
    struct Case {
        const char* num;
        bool valid;
    };
    const Case cases[] = {
        {"0", true},      {"-0", true},   {"3", true},       {"3.5", true},    {"1e5", true},
        {"1E5", true},    {"1e+5", true}, {"-2.5e-3", true}, {"3.5.5", false},  // second decimal point — the
                                                                                // observed shape
        {"1e5e5", false},                                // second exponent
        {"1e+-5", false},                                // double sign
        {"3.", false},    {"1e", false},  {"-", false},  // incomplete: still owe a digit
    };
    for (const auto& c : cases) {
        auto sc = make_fsm(schema);
        ASSERT_NE(sc, nullptr);
        const std::string doc = std::string("{\"v\":") + c.num + "}";
        EXPECT_EQ(sc->token_legal(doc), c.valid) << "number '" << c.num << "' judged "
                                                 << (c.valid ? "invalid" : "valid") << " — document: " << doc;
    }
}

// Parser-level cases: input the schema parser cannot handle used to return a non-null tree,
// so the FSM enforced something the caller never asked for at HTTP 200 - the outcome
// docs/API.md excludes (an uncompilable constraint must be a 400).

// #1564: parse_bool() returns false WITHOUT consuming when the value isn't true/false, so
// additionalProperties:{schema} left pos_ on '{' and every key after it was dropped; with
// properties gone the node becomes an empty-object schema, routed to the any-JSON
// constrainer - the reply is JSON with arbitrary keys and nothing says so.
TEST(SchemaParserDesync, AdditionalPropertiesAsObjectDoesNotTruncateTheSchema) {
    const std::string schema = R"({"type":"object","additionalProperties":{"type":"number"},)"
                               R"("properties":{"a":{"type":"string"}},"required":["a"]})";
    auto node = parse_json_schema(schema);
    ASSERT_NE(node, nullptr) << "the object form is legal JSON Schema and must parse";
    EXPECT_EQ(node->type, SchemaType::OBJECT);
    ASSERT_EQ(node->properties.size(), 1u)
        << "keys after additionalProperties were dropped, so the request silently "
           "downgrades to json_object";
    EXPECT_EQ(node->properties[0].first, "a");
    ASSERT_EQ(node->required.size(), 1u);
    EXPECT_EQ(node->required[0], "a");
}

TEST(SchemaParserDesync, AdditionalPropertiesFalseStillParses) {
    // Negative control: the boolean form is the common one and must be untouched.
    auto node = parse_json_schema(R"({"type":"object","properties":{"v":{"type":"string"}},"required":["v"],)"
                                  R"("additionalProperties":false})");
    ASSERT_NE(node, nullptr);
    EXPECT_FALSE(node->additional_properties);
    EXPECT_EQ(node->properties.size(), 1u);
}

// #1564: {"enum":[1,2,3]} once parsed to enum_values=={""}. Scalars are raw literals now;
// an object or array member has no FSM representation and is still refused.
TEST(SchemaParserDesync, NonStringEnumMembersAreLiterals) {
    auto node = parse_json_schema(R"({"type":"integer","enum":[1,-20,3.5e2]})");
    ASSERT_NE(node, nullptr);
    EXPECT_EQ(node->type, SchemaType::ENUM);
    EXPECT_TRUE(node->enum_values.empty());
    EXPECT_EQ(node->enum_literals, (std::vector<std::string>{"1", "-20", "3.5e2"}));
    auto mixed = parse_json_schema(R"({"enum":["a",true,null]})");
    ASSERT_NE(mixed, nullptr);
    EXPECT_EQ(mixed->enum_values, std::vector<std::string>{"a"});
    EXPECT_EQ(mixed->enum_literals, (std::vector<std::string>{"true", "null"}));
    auto c = parse_json_schema(R"({"const":false})");
    ASSERT_NE(c, nullptr);
    EXPECT_EQ(c->enum_literals, std::vector<std::string>{"false"});
    EXPECT_EQ(parse_json_schema(R"({"enum":[{"a":1}]})"), nullptr);
    EXPECT_EQ(parse_json_schema(R"({"enum":[[1]]})"), nullptr);
    EXPECT_EQ(parse_json_schema(R"({"enum":[01]})"), nullptr);
    EXPECT_EQ(parse_json_schema(R"({"const":[1]})"), nullptr);
}

// Non-string enum members are emitted verbatim; "1" vs "10" ends on the parent's terminator.
TEST(SchemaEnumLiteral, NumbersBooleansNullAndMixed) {
    auto sc = make_fsm(R"({"type":"object","properties":{"n":{"enum":[1,10,-2.5]},)"
                       R"("b":{"enum":[true,null]},"m":{"enum":["a",2]},"c":{"const":5}},)"
                       R"("required":["n","b","m","c"]})");
    ASSERT_NE(sc, nullptr);
    EXPECT_TRUE(sc->token_legal(R"({"n": 1, "b": true, "m": "a", "c": 5})"));
    EXPECT_TRUE(sc->token_legal(R"({"n": 10, "b": null, "m": 2, "c": 5})"));
    EXPECT_TRUE(sc->token_legal(R"({"n": -2.5,)"));
    EXPECT_FALSE(sc->token_legal(R"({"n": 2)"));
    EXPECT_FALSE(sc->token_legal(R"({"n": 100)"));
    EXPECT_FALSE(sc->token_legal(R"({"n": 1.0)"));
    EXPECT_FALSE(sc->token_legal(R"({"n": ")")) << "an opening quote would dead-end a literal-only enum";
    EXPECT_FALSE(sc->token_legal(R"({"n": 1, "b": false)"));
    EXPECT_FALSE(sc->token_legal(R"({"n": 1, "b": true, "m": "2)"));
    EXPECT_FALSE(sc->token_legal(R"({"n": 1, "b": true, "m": "a", "c": 6)"));
}

// A root-level literal enum admits nothing after its last member char.
TEST(SchemaEnumLiteral, RootLiteralRejectsTrailingChars) {
    auto sc = make_fsm(R"({"enum":[true]})");
    ASSERT_NE(sc, nullptr);
    EXPECT_TRUE(sc->token_legal("true"));
    EXPECT_FALSE(sc->token_legal("truex"));
}

TEST(SchemaParserDesync, StringEnumStillParses) {
    auto node = parse_json_schema(R"({"type":"string","enum":["red","green"]})");
    ASSERT_NE(node, nullptr);
    EXPECT_EQ(node->type, SchemaType::ENUM);
    ASSERT_EQ(node->enum_values.size(), 2u);
    EXPECT_EQ(node->enum_values[0], "red");
}

TEST(SchemaParserDesync, TrailingInputIsAnError) {
    EXPECT_EQ(parse_json_schema(R"({"type":"string"} {"type":"integer"})"), nullptr);
}

TEST(SchemaParserDesync, UnclosedObjectIsAnError) {
    EXPECT_EQ(parse_json_schema(R"({"type":"object","properties":{"a":{"type":"string"})"), nullptr);
}

// #1563: \uXXXX was skipped and replaced with a literal '?'. Not an edge case: json.dumps
// defaults to ensure_ascii=True, so any Python-client-round-tripped schema arrives with every
// non-ASCII char escaped, and parse_string() reads enum/property/required/pattern values, so
// the compiled grammar then forced the model to emit '?'.
TEST(SchemaUnicodeEscape, BmpEscapeBecomesUtf8) {
    // "Berlin, Straße" with the sharp s escaped, as json.dumps writes it.
    auto sc = make_fsm(R"({"type":"object","properties":{"city":{"type":"string",)"
                       R"("enum":["Stra\u00dfe"]}},"required":["city"]})");
    ASSERT_NE(sc, nullptr);
    // "\xc3\x9fe": C++ keeps consuming hex digits after \x, so the trailing 'e'
    // would join the escape and overflow. Split the literal.
    EXPECT_TRUE(
        sc->token_legal("{\"city\": \"Stra\xc3\x9f"
                        "e\"}"));
    EXPECT_FALSE(sc->token_legal(R"({"city": "Stra?e"})"));
}

TEST(SchemaUnicodeEscape, PropertyNamesDecodeToo) {
    auto sc = make_fsm(R"({"type":"object","properties":{"stra\u00dfe":{"type":"string"}},)"
                       R"("required":["stra\u00dfe"]})");
    ASSERT_NE(sc, nullptr);
    EXPECT_TRUE(
        sc->token_legal("{\"stra\xc3\x9f"
                        "e\": \"x\"}"));
}

// Above the BMP arrives as a surrogate pair and encodes to four bytes.
TEST(SchemaUnicodeEscape, SurrogatePairsBecomeOneCodepoint) {
    // U+1F600 GRINNING FACE
    auto sc = make_fsm(R"({"type":"object","properties":{"e":{"type":"string",)"
                       R"("enum":["\ud83d\ude00"]}},"required":["e"]})");
    ASSERT_NE(sc, nullptr);
    EXPECT_TRUE(sc->token_legal("{\"e\": \"\xf0\x9f\x98\x80\"}"));
}

// CJK, three bytes, the case a '?' substitution mangles most visibly.
TEST(SchemaUnicodeEscape, ThreeByteEscapes) {
    auto sc = make_fsm(R"({"type":"object","properties":{"c":{"type":"string",)"
                       R"("enum":["\u4e2d\u6587"]}},"required":["c"]})");
    ASSERT_NE(sc, nullptr);
    EXPECT_TRUE(sc->token_legal("{\"c\": \"\xe4\xb8\xad\xe6\x96\x87\"}"));
}

// #1540: an unconstrained integer had no digit bound. At the server's default temperature
// the sampler stayed in the digit state and emitted a 40-digit number for a population field
// - unreadable by any int64 consumer. Measured on Qwen3.8-27B-NVFP4 at temperature 0.6; at
// temperature 0 the same request answered 13528079.
TEST(SchemaIntegerBound, DigitsStopAtInt64Width) {
    auto sc = make_fsm(R"({"type":"object","properties":{"pop":{"type":"integer"}},)"
                       R"("required":["pop"]})");
    ASSERT_NE(sc, nullptr);

    // 19 digits is int64's width and stays legal.
    EXPECT_TRUE(sc->token_legal(R"({"pop": 9223372036854775807})"));
    // 20 does not: the FSM masks the digit, so the model has to close the value.
    EXPECT_FALSE(sc->token_legal(R"({"pop": 92233720368547758070})"));
    // The reported output, at 40 digits.
    EXPECT_FALSE(sc->token_legal(R"({"pop": 1020000000000000000000000000000000000000})"));
}

TEST(SchemaIntegerBound, ShortIntegersAreUnaffected) {
    auto sc = make_fsm(R"({"type":"object","properties":{"pop":{"type":"integer"}},)"
                       R"("required":["pop"]})");
    ASSERT_NE(sc, nullptr);
    for (const char* doc :
         {R"({"pop": 0})", R"({"pop": 42})", R"({"pop": -13528079})", R"({"pop": 3691000})"}) {
        EXPECT_TRUE(sc->token_legal(doc)) << doc;
    }
}

// The bound is on `integer`. A `number` keeps its JSON-legal mantissa, because
// there the digits carry precision rather than magnitude.
TEST(SchemaIntegerBound, NumberIsNotBounded) {
    auto sc = make_fsm(R"({"type":"object","properties":{"x":{"type":"number"}},)"
                       R"("required":["x"]})");
    ASSERT_NE(sc, nullptr);
    EXPECT_TRUE(sc->token_legal(R"({"x": 1.02000000000000000000000000000000000000001})"));
}

// #1567: thirteen standard assertion keywords were accepted and dropped by
// skip_value(). A caller that bounds its output was answered as if it had not.
// minimum/maximum/exclusive*, prefixItems, min/maxProperties and mergeable allOf are
// enforced since (test_schema_keywords.cpp).
TEST(SchemaUnenforceableKeywords, AssertionKeywordsAreRefused) {
    const char* refused[] = {
        R"({"type":"number","multipleOf":2})",
        R"({"allOf":[{"type":"string"}]})",
        R"({"not":{"type":"string"}})",
        R"({"type":"array","uniqueItems":true})",
        R"({"type":"object","patternProperties":{"^a":{"type":"string"}}})",
        R"({"type":"object","propertyNames":{"pattern":"^a"}})",
    };
    for (const char* s : refused) {
        EXPECT_EQ(parse_json_schema(s), nullptr) << "must be refused, not silently dropped: " << s;
    }
}

TEST(SchemaUnenforceableKeywords, AnnotationsAreStillIgnored) {
    // format is an annotation in Draft 2020-12 unless the format-assertion
    // vocabulary is in use, and these four change no legal value. Refusing them
    // would break working clients for nothing.
    auto node = parse_json_schema(R"({"$schema":"https://json-schema.org/draft/2020-12/schema",)"
                                  R"("title":"T","description":"D","examples":["x"],"default":"x",)"
                                  R"("type":"string","format":"date-time"})");
    ASSERT_NE(node, nullptr);
    EXPECT_EQ(node->type, SchemaType::STRING);
}

TEST(SchemaUnenforceableKeywords, ConstIsEnforcedAsASingleValueEnum) {
    auto node = parse_json_schema(R"({"const":"fixed"})");
    ASSERT_NE(node, nullptr);
    EXPECT_EQ(node->type, SchemaType::ENUM);
    ASSERT_EQ(node->enum_values.size(), 1u);
    EXPECT_EQ(node->enum_values[0], "fixed");
    // Same member types as enum: a scalar is a literal, an object is refused.
    auto num = parse_json_schema(R"({"const":42})");
    ASSERT_NE(num, nullptr);
    EXPECT_EQ(num->enum_literals, std::vector<std::string>{"42"});
    EXPECT_EQ(parse_json_schema(R"({"const":{"a":1}})"), nullptr);
}

// #1609: recursive descent over a request body. 10^5 nested "items" objects
// overflow the worker thread's stack; the cap turns that into a parse error,
// which the admission path already renders as a 400.
TEST(SchemaDepthCap, DeeplyNestedSchemaIsRefusedInsteadOfOverflowing) {
    std::string deep;
    const int kLevels = 5000;
    for (int i = 0; i < kLevels; i++)
        deep += R"({"type":"array","items":)";
    deep += R"({"type":"string"})";
    for (int i = 0; i < kLevels; i++)
        deep += "}";
    EXPECT_EQ(parse_json_schema(deep), nullptr);
}

// M56: a recursive $ref nests without end; the simulator refuses an object past
// kMaxSchemaStackDepth frames (192), so the frame stack stays bounded while generating.
TEST(SchemaDepthCap, RecursiveObjectNestingIsCappedWhileGenerating) {
    auto sc = make_fsm(R"({"$ref":"#/$defs/N","$defs":{"N":{"type":"object",)"
                       R"("properties":{"c":{"$ref":"#/$defs/N"}}}}})");
    ASSERT_NE(sc, nullptr);
    auto nested = [](size_t levels) {
        std::string s;
        for (size_t i = 0; i < levels; i++)
            s += R"({"c":)";
        return s;
    };
    EXPECT_TRUE(sc->token_legal(nested(8))) << "negative control: shallow recursion stays legal";
    EXPECT_FALSE(sc->token_legal(nested(kMaxSchemaStackDepth + 1)));
}

TEST(SchemaDepthCap, ModeratelyNestedSchemaStillParses) {
    // Negative control: 8 levels is deeper than anything a real generator
    // emits and must keep working.
    std::string s;
    const int kLevels = 8;
    for (int i = 0; i < kLevels; i++)
        s += R"({"type":"array","items":)";
    s += R"({"type":"string"})";
    for (int i = 0; i < kLevels; i++)
        s += "}";
    auto node = parse_json_schema(s);
    ASSERT_NE(node, nullptr);
    EXPECT_EQ(node->type, SchemaType::ARRAY);
}


// #1729: additionalProperties was parsed and never read, so the FSM treated every object as
// additionalProperties:false and a free-form object could only ever be {}. Each case names
// the document the old FSM rejected.

TEST(SchemaAdditionalProperties, ExplicitTrueAcceptsUndeclaredKey) {
    auto sc = make_fsm(R"({"type":"object","properties":{"a":{"type":"string"}},)"
                       R"("additionalProperties":true})");
    ASSERT_NE(sc, nullptr);
    EXPECT_TRUE(sc->token_legal(R"({"a":"x","b":"y"})"));
}

TEST(SchemaAdditionalProperties, FreeFormObjectAcceptsAnyKey) {
    // A property-less object says nothing about its keys, and JSON Schema's
    // default for the absent keyword is true. {} was the only document the
    // old FSM would emit for this schema.
    auto sc = make_fsm(R"({"type":"object"})");
    ASSERT_NE(sc, nullptr);
    EXPECT_TRUE(sc->token_legal(R"({"anything":1})"));
    EXPECT_TRUE(sc->token_legal(R"({})"));
}

TEST(SchemaAdditionalProperties, FreeValueCarriesNestedStructure) {
    // The value of an undeclared key is undescribed, not scalar-only: the
    // embedded JsonGrammar has to track nesting, strings and escapes.
    auto sc = make_fsm(R"({"type":"object"})");
    ASSERT_NE(sc, nullptr);
    EXPECT_TRUE(sc->token_legal(R"({"a":{"b":[1,2,{"c":null}]}})"));
    EXPECT_TRUE(sc->token_legal(R"({"a":"quote \" and backslash \\"})"));
    EXPECT_TRUE(sc->token_legal(R"({"a":true,"b":-1.5e3,"c":[]})"));
}

TEST(SchemaAdditionalProperties, FreeNumberEndsAtItsDelimiter) {
    // A number is the one value with no closing char: it ends at the ','
    // or '}' that belongs to the parent object. Getting that boundary wrong
    // is what makes {"x":123} fail after the first digit.
    auto sc = make_fsm(R"({"type":"object"})");
    ASSERT_NE(sc, nullptr);
    EXPECT_TRUE(sc->token_legal(R"({"x":123})"));
    EXPECT_TRUE(sc->token_legal(R"({"x":123,"y":4})"));
    // Still a number grammar: "1." owes a digit and may not be closed.
    EXPECT_FALSE(sc->token_legal(R"({"x":1.})"));
}

TEST(SchemaAdditionalProperties, FreeValueRejectsMalformedJson) {
    auto sc = make_fsm(R"({"type":"object"})");
    ASSERT_NE(sc, nullptr);
    EXPECT_FALSE(sc->token_legal(R"({"a":[1,})"));
    EXPECT_FALSE(sc->token_legal(R"({"a":tru})"));    // literal must complete
    EXPECT_FALSE(sc->token_legal(R"({"a":1,,"b":2})"));
}

TEST(SchemaAdditionalProperties, DuplicateKeyRejectedEvenWhenFree) {
    auto sc = make_fsm(R"({"type":"object"})");
    ASSERT_NE(sc, nullptr);
    EXPECT_FALSE(sc->token_legal(R"({"a":1,"a":2})"));
}

TEST(SchemaAdditionalProperties, RequiredKeysStillEnforcedAlongsideExtras) {
    auto sc = make_fsm(R"({"type":"object","properties":{"a":{"type":"string"}},)"
                       R"("required":["a"],"additionalProperties":true})");
    ASSERT_NE(sc, nullptr);
    EXPECT_TRUE(sc->token_legal(R"({"a":"x","b":2})"));
    EXPECT_FALSE(sc->token_legal(R"({"b":2})"));  // closing without "a"
}

TEST(SchemaAdditionalProperties, DeclaredPropertyKeepsItsOwnSchema) {
    // The extension must not leak into declared keys: "a" is still an integer.
    auto sc = make_fsm(R"({"type":"object","properties":{"a":{"type":"integer"}},)"
                       R"("additionalProperties":true})");
    ASSERT_NE(sc, nullptr);
    EXPECT_TRUE(sc->token_legal(R"({"a":7,"b":"anything"})"));
    EXPECT_FALSE(sc->token_legal(R"({"a":"seven"})"));
}

TEST(SchemaAdditionalProperties, FalseStillRejectsUndeclaredKey) {
    // Negative control: the boolean form was the only one that worked before,
    // and it must keep working.
    auto sc = make_fsm(R"({"type":"object","properties":{"a":{"type":"string"}},)"
                       R"("additionalProperties":false})");
    ASSERT_NE(sc, nullptr);
    EXPECT_TRUE(sc->token_legal(R"({"a":"x"})"));
    EXPECT_FALSE(sc->token_legal(R"({"a":"x","b":"y"})"));
}

TEST(SchemaAdditionalProperties, DeclaredPropertiesStayStrictWhenKeywordAbsent) {
    // The spec's default is true, but applying it to a schema that DOES
    // declare properties would loosen every tool schema in the tree. An
    // object with declared keys stays closed unless it says otherwise.
    auto node = parse_json_schema(R"({"type":"object","properties":{"a":{"type":"string"}}})");
    ASSERT_NE(node, nullptr);
    EXPECT_FALSE(node->additional_properties);
    auto sc = make_fsm(R"({"type":"object","properties":{"a":{"type":"string"}}})");
    ASSERT_NE(sc, nullptr);
    EXPECT_FALSE(sc->token_legal(R"({"a":"x","b":"y"})"));
}

// The mask's first/second-byte prefilter may only skip tokens token_legal rejects: at each
// step an allowed token is token_legal, and the walk token of a conforming document is allowed.
TEST(SchemaConstrainPropertyTest, PrefilteredMaskMatchesTokenLegal) {
    auto sc = make_fsm(R"({"type":"object","properties":{"mode":{"enum":["append","apply","nop"]}},
                           "required":["mode"]})");
    ASSERT_NE(sc, nullptr);
    const std::vector<std::string> texts = {"{", "\"", "mode", "mod",  "\":", "app", "apx",
                                            "a", "ap", "end",  "ly",   "no",  "np",  "\"}",
                                            "x", "}",  "\"m",  "\"mo", "\"x", "pend"};
    const std::vector<int> walk = {0, 1, 2, 4, 1, 5, 9, 13};  // {"mode":"append"}
    for (size_t s = 0; s < walk.size(); s++) {
        const auto mask = sc->mask_for_test(texts);
        for (size_t i = 0; i < texts.size(); i++) {
            if (mask[i]) {
                EXPECT_TRUE(sc->token_legal(texts[i])) << "step " << s << " allowed '" << texts[i] << "'";
            }
        }
        EXPECT_TRUE(mask[walk[s]]) << "step " << s << " masked the walk token '" << texts[walk[s]] << "'";
        sc->update(walk[s]);
    }
}

// A maxLength string without a pattern skips the per-token simulation for plain tokens (row 125):
// the length-budget verdict must equal token_legal at every step, including at the budget edge.
TEST(SchemaConstrainPropertyTest, LengthOnlyStringMaskMatchesTokenLegal) {
    auto sc = make_fsm(R"({"type":"object","properties":{"r":{"type":"string","minLength":2,"maxLength":5}},
                           "required":["r"]})");
    ASSERT_NE(sc, nullptr);
    const std::vector<std::string> texts = {"{\"r\":\"", "a",  "bc",  "def", "ghij", "klmno",
                                            "pqrstu",    "\"", "\"}", "x\"", "}"};
    const std::vector<int> walk = {0, 1, 2, 1, 1, 8};  // {"r":"abcaa"}
    // Plain tokens 1..6 by step: allowed iff their length fits 5 - string_len.
    const std::vector<std::vector<uint8_t>> want_plain = {{},
                                                          {1, 1, 1, 1, 1, 0},
                                                          {1, 1, 1, 1, 0, 0},
                                                          {1, 1, 0, 0, 0, 0},
                                                          {1, 0, 0, 0, 0, 0},
                                                          {0, 0, 0, 0, 0, 0}};
    for (size_t s = 0; s < walk.size(); s++) {
        const auto mask = sc->mask_for_test(texts);
        for (size_t i = 0; i < texts.size(); i++) {
            if (mask[i]) {
                EXPECT_TRUE(sc->token_legal(texts[i])) << "step " << s << " allowed '" << texts[i] << "'";
            }
        }
        for (size_t i = 0; i < want_plain[s].size(); i++) {
            EXPECT_EQ(mask[i + 1], want_plain[s][i]) << "step " << s << " token '" << texts[i + 1] << "'";
            EXPECT_EQ(mask[i + 1] != 0, sc->token_legal(texts[i + 1])) << "step " << s;
        }
        sc->update(walk[s]);
    }
}

// #2273: forced envelope, Phi-4 emitted 15 tabs per token until max_tokens. Leading whitespace
// before the open literal is capped at 2 chars, then '<' is the only legal char.
TEST(SchemaEnvelope, ForcedOpenBoundsLeadingWhitespace) {
    auto schema = build_tool_call_schema(
        {{"set_reminder",
          R"({"type":"object","properties":{"title":{"type":"string"},"minutes_from_now":{"type":"integer"}},)"
          R"("required":["title","minutes_from_now"]})"}});
    ASSERT_TRUE(schema != nullptr);
    SchemaConstrainer sc;
    sc.set_envelope("<tool_call>\n", "\n</tool_call>");
    ASSERT_TRUE(sc.init_grammar_for_test(std::move(schema)));

    EXPECT_TRUE(sc.token_legal("<tool_call>\n{"));
    EXPECT_TRUE(sc.token_legal("\n\n<tool_call>\n{"));
    EXPECT_FALSE(sc.token_legal("\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t"));
    EXPECT_FALSE(sc.token_legal("\n\n\n"));

    const std::vector<std::string> vocab = {"\t\t\t\t\t\t\t\t\t\t\t\t\t\t\t", "  \n", "\n", "<",
                                            "<tool_call>"};
    auto m = sc.mask_for_test(vocab);
    EXPECT_EQ(m, (std::vector<uint8_t>{0, 0, 1, 1, 1}));
    sc.update(2);  // "\n"
    sc.update(2);  // "\n": budget spent
    m = sc.mask_for_test(vocab);
    EXPECT_EQ(m, (std::vector<uint8_t>{0, 0, 0, 1, 1}));
}

// Llama3 / Harmony named zero-arg tool: the bare-args root is the `{}` schema the server sends
// (properties empty, additionalProperties false). It was declined: prompt hint with 200.
TEST(SchemaEnvelope, BareArgsZeroArgToolForcesEmptyObject) {
    const char* no_args = R"({"type":"object","properties":{},"additionalProperties":false})";
    EXPECT_TRUE(build_bare_args_schema(R"({"type":"object"})") == nullptr) << "free-form object";
    EXPECT_TRUE(build_bare_args_schema(R"({"type":"string"})") == nullptr);
    EXPECT_TRUE(build_bare_args_schema(R"({"type":"string","enum":["a"]})") == nullptr);
    EXPECT_TRUE(build_bare_args_schema(R"({"type":"object","properties":{"d":{"type":"number"}}})") !=
                nullptr);
    auto schema = build_bare_args_schema(no_args);
    ASSERT_TRUE(schema != nullptr);
    SchemaConstrainer sc;
    sc.set_envelope("<function=ping>", "</function>");
    ASSERT_TRUE(sc.init_grammar_for_test(std::move(schema)));
    EXPECT_TRUE(sc.token_legal("<function=ping>{}</function>"));
    EXPECT_FALSE(sc.token_legal("<function=ping>{\"")) << "no key is legal in a zero-arg body";
    EXPECT_FALSE(sc.token_legal("Sure")) << "prose before the envelope";
}

// B-180: only an object with open keys and no constraint is free-form (any-JSON constrainer). A closed
// `{}` ran as "any object" before; it stays on the schema FSM, which admits exactly `{}`.
TEST(SchemaFreeForm, OnlyAnOpenUnconstrainedObjectIsFreeForm) {
    auto free_form = [](const char* s) {
        auto n = parse_json_schema(s);
        return n && schema_is_free_form_object(resolve_schema_ref(n.get(), n.get()));
    };
    EXPECT_TRUE(free_form(R"({"type":"object"})"));
    EXPECT_TRUE(free_form(R"({"type":"object","additionalProperties":true})"));
    EXPECT_FALSE(free_form(R"({"type":"object","properties":{},"additionalProperties":false})"));
    EXPECT_FALSE(free_form(R"({"type":"object","additionalProperties":{"type":"integer"}})"));
    EXPECT_FALSE(free_form(R"({"type":"object","minProperties":1})"));
    EXPECT_FALSE(free_form(R"({"type":"object","properties":{"a":{"type":"string"}}})"));
    auto closed = make_fsm(R"({"type":"object","properties":{},"additionalProperties":false})");
    ASSERT_NE(closed, nullptr);
    EXPECT_TRUE(closed->token_legal("{}"));
    EXPECT_FALSE(closed->token_legal("{\""));
}

}  // namespace
}  // namespace imp
