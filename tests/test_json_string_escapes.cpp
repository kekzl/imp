// String escapes under the JSON and schema grammars. The reference is nlohmann::json: every document a
// grammar lets through must parse, and to the value the schema describes.
#include "compute/json_constrain.h"
#include "compute/json_schema.h"
#include "compute/schema_constrain.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <string>
#include <vector>

namespace imp {
namespace {

using json = nlohmann::json;

bool schema_accepts(const json& schema, const std::string& doc) {
    SchemaConstrainer sc;
    EXPECT_TRUE(sc.init_grammar_for_test(parse_json_schema(schema.dump())));
    return sc.token_legal(doc);
}

json object_of(const json& prop) {
    return {{"type", "object"}, {"properties", {{"v", prop}}}, {"required", {"v"}}};
}
std::string doc_of(const std::string& raw) { return "{\"v\":\"" + raw + "\"}"; }

// Index of `tok` in the mask after `prefix` was generated.
template <class C>
bool masked_in(C& c, const std::string& prefix, const std::string& tok) {
    std::vector<std::string> vocab = {prefix, tok};
    (void)c.mask_for_test(vocab);
    c.update(0);
    return c.mask_for_test(vocab)[1] != 0;
}

const std::vector<std::string> kLegal = {R"(a\nb)",         R"(\t\\\"\/\b\f\r)", R"(\u00e4)",
                                         R"(\uD83D\uDE00)", R"(\ud7ff)",         "C:\\\\dir"};
const std::vector<std::string> kIllegal = {R"(\q)",      R"(\u12G4)",       R"(\ud83d)", R"(\ude00)",
                                           R"(\ud83dx)", R"(\ud83d\u0041)", R"(\u12)",   "\\\n"};

TEST(JsonStringEscapes, BothGrammarsAgreeWithTheParser) {
    for (const auto& [set, legal] : {std::pair{kLegal, true}, std::pair{kIllegal, false}})
        for (const auto& raw : set) {
            const std::string doc = doc_of(raw);
            ASSERT_EQ(json::accept(doc), legal) << raw;
            JsonConstrainer fsm;
            EXPECT_EQ(fsm.sim_token_valid(doc), legal) << "json_object: " << raw;
            EXPECT_EQ(schema_accepts(object_of({{"type", "string"}}), doc), legal) << "schema: " << raw;
        }
}

TEST(JsonStringEscapes, TheMaskOffersEscapeTokens) {
    for (const char* tok : {"\\", "\\n", "\\\\", "\\n\\n", "a\\t"}) {
        SchemaConstrainer sc;
        ASSERT_TRUE(sc.init_grammar_for_test(parse_json_schema(object_of({{"type", "string"}}).dump())));
        EXPECT_TRUE(masked_in(sc, "{\"v\":\"x", tok)) << "schema " << tok;
    }
    // "hello" after an open '\' is no escape: the plain-token shortcut must not wave it through.
    SchemaConstrainer sc;
    ASSERT_TRUE(sc.init_grammar_for_test(parse_json_schema(object_of({{"type", "string"}}).dump())));
    EXPECT_FALSE(masked_in(sc, "{\"v\":\"x\\", "hello"));
    JsonConstrainer js;
    const std::vector<std::string> vocab = {"{\"v\":\"x", "\\n", "\\", "hello", "nice"};
    (void)js.mask_for_test(vocab);
    js.advance_text(vocab[0]);
    EXPECT_EQ(js.mask_for_test(vocab), (std::vector<uint8_t>{0, 1, 1, 1, 1}));
    js.advance_text("\\");
    EXPECT_EQ(js.mask_for_test(vocab), (std::vector<uint8_t>{0, 1, 1, 0, 1}));  // "\\\\" + "n" is legal
}

TEST(JsonStringEscapes, ASpentBudgetTakesNoEscapedQuote) {
    JsonConstrainer js;
    js.advance_text("{\"v\":\"x");
    const std::vector<std::string> vocab = {"\\\"", "\"", ".\"", "\"}"};
    EXPECT_EQ(js.mask_for_test(vocab), (std::vector<uint8_t>{1, 1, 1, 1}));
    js.set_remaining_budget(1);
    EXPECT_EQ(js.mask_for_test(vocab), (std::vector<uint8_t>{0, 1, 1, 1}));
}

TEST(JsonStringEscapes, LengthCountsCodePointsOfTheValue) {
    const json three = object_of({{"type", "string"}, {"minLength", 3}, {"maxLength", 3}});
    for (const char* ok : {"abc", "äöü", R"(a\"b)", R"(\\\\\n)", "日本語"})
        EXPECT_TRUE(schema_accepts(three, doc_of(ok))) << ok;
    for (const char* bad : {"ab", "äö", "abcd", R"(a\")", R"(a\"bc)", R"(abc\)"})
        EXPECT_FALSE(schema_accepts(three, doc_of(bad))) << bad;
}

TEST(JsonStringEscapes, APatternSeesTheDecodedValue) {
    const json quoted = object_of({{"type", "string"}, {"pattern", "^a\"b$"}});
    EXPECT_TRUE(schema_accepts(quoted, doc_of(R"(a\"b)")));
    EXPECT_FALSE(schema_accepts(quoted, doc_of(R"(a\\b)")));
    EXPECT_FALSE(schema_accepts(quoted, "{\"v\":\"a\"b\"}"));
    const json letters = object_of({{"type", "string"}, {"pattern", "^[a-z]+$"}});
    EXPECT_FALSE(schema_accepts(letters, doc_of(R"(a\n)")));
}

TEST(JsonStringEscapes, EnumValuesAndKeysAreWrittenEscaped) {
    const std::vector<std::string> values = {"say \"hi\"", "C:\\dir", "two\nlines", std::string("\x01"),
                                             "plain"};
    for (const auto& v : values) {
        const json e = object_of({{"type", "string"}, {"enum", values}});
        EXPECT_TRUE(schema_accepts(e, json{{"v", v}}.dump())) << v;
        for (const json extra : {json(false), json(true)}) {
            const json k = {{"type", "object"},
                            {"properties", {{v, {{"type", "integer"}}}}},
                            {"required", {v}},
                            {"additionalProperties", extra}};
            EXPECT_TRUE(schema_accepts(k, json{{v, 1}}.dump())) << v;
            // The key binds its own schema: a string is no integer.
            EXPECT_FALSE(schema_accepts(k, json{{v, "x"}}.dump())) << v;
        }
    }
    const json e = object_of({{"type", "string"}, {"enum", values}});
    for (const char* bad : {R"(say )", R"(C:\d)", R"(say \")", R"(plain\)"})
        EXPECT_FALSE(schema_accepts(e, doc_of(bad))) << bad;
}

}  // namespace
}  // namespace imp
