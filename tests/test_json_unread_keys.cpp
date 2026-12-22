// unread_key_lines: the keys a loader parsed but never looked up, one line per file and section.

#include "model/json_util.h"

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <vector>

using imp::JsonParser;
using imp::JValue;

namespace {

JValue parse(std::string_view text) {
    JsonParser p(text);
    JValue v = p.parse();
    EXPECT_TRUE(p.ok());
    return v;
}

TEST(JsonUnreadKeys, ReportsTheTwoKeysNotRead) {
    const JValue root = parse(R"({"a": 1, "b": 2, "c": 3, "d": 4})");
    int a = 0, c = 0;
    imp::jobj_opt_int(root, "a", a);
    imp::jobj_opt_int(root, "c", c);
    EXPECT_EQ(imp::unread_key_lines("f.json", "root", root),
              std::vector<std::string>{"f.json [root]: 2 keys not read: b, d"});
}

// A fully read object prints no line; a section under it with unread keys still does.
TEST(JsonUnreadKeys, AllReadPrintsNothing) {
    const JValue root = parse(R"({"a": 1})");
    (void)imp::jobj_find(root, "a");
    EXPECT_TRUE(imp::unread_key_lines("f.json", "root", root).empty());

    const JValue nested = parse(R"({"a": 1, "cfg": {"p": 1, "q": 2}})");
    (void)imp::jobj_find(nested, "a");
    const JValue* cfg = imp::jobj_find(nested, "cfg");
    ASSERT_NE(cfg, nullptr);
    (void)imp::jobj_find(*cfg, "p");
    EXPECT_EQ(imp::unread_key_lines("f.json", "root", nested),
              std::vector<std::string>{"f.json [cfg]: 1 keys not read: q"});
}

// A nested object the loader reads gets its own section; one it never opens is one key.
TEST(JsonUnreadKeys, NestedSectionAndUnopenedObject) {
    const JValue root = parse(R"({"x": 1, "cfg": {"p": 1, "q": 2, "deep": {"u": 1, "v": 2}},
                                  "blob": {"k": 1}, "map": {"t1": {"z": 1}}})");
    (void)imp::jobj_find(root, "x");
    const JValue* cfg = imp::jobj_find(root, "cfg");
    ASSERT_NE(cfg, nullptr);
    (void)imp::jobj_find(*cfg, "p");
    const JValue* deep = imp::jobj_find(*cfg, "deep");
    ASSERT_NE(deep, nullptr);
    (void)imp::jobj_find(*deep, "u");
    // "map" is walked by iteration (a tensor table): no key inside it was looked up, no section.
    (void)imp::jobj_find(root, "map");
    const std::vector<std::string> want = {
        "f.json [root]: 1 keys not read: blob",
        "f.json [cfg]: 1 keys not read: q",
        "f.json [cfg.deep]: 1 keys not read: v",
    };
    EXPECT_EQ(imp::unread_key_lines("f.json", "root", root), want);
    // A non-root section prefixes its children.
    EXPECT_EQ(imp::unread_key_lines("f.json", "text_config", *cfg),
              (std::vector<std::string>{"f.json [text_config]: 1 keys not read: q",
                                        "f.json [text_config.deep]: 1 keys not read: v"}));
}

TEST(JsonUnreadKeys, MarkReadCoversTheSubtree) {
    const JValue root = parse(R"({"a": 1, "owned": {"p": 1, "q": {"r": 1}}})");
    (void)imp::jobj_find(root, "a");
    const JValue* owned = imp::jobj_find(root, "owned");
    ASSERT_NE(owned, nullptr);
    (void)imp::jobj_find(*owned, "p");
    imp::jobj_mark_read(root, "owned");
    EXPECT_TRUE(imp::unread_key_lines("f.json", "root", root).empty());
}

TEST(JsonUnreadKeys, ContextAndRouterKeysMatter) {
    EXPECT_TRUE(imp::unread_line_matters("m/config.json [root]: 2 keys not read: dtype, model_max_length"));
    EXPECT_TRUE(imp::unread_line_matters("m/config.json [text_config]: 1 keys not read: norm_topk_prob"));
    EXPECT_FALSE(
        imp::unread_line_matters("m/config.json [root]: 2 keys not read: dtype, use_sliding_window"));
    EXPECT_FALSE(imp::unread_line_matters("m/config.json [vision_config]: 1 keys not read: rope_parameters"));
    EXPECT_FALSE(
        imp::unread_line_matters("m/tokenizer_config.json [root]: 1 keys not read: model_max_length"));
}

TEST(JsonUnreadKeys, NamesCappedAt64) {
    std::string text = "{";
    for (int i = 0; i < 70; ++i)
        text += (i ? ",\"k" : "\"k") + std::to_string(i) + "\": 0";
    text += "}";
    const JValue root = parse(text);
    const std::vector<std::string> lines = imp::unread_key_lines("f.json", "root", root);
    ASSERT_EQ(lines.size(), 1u);
    EXPECT_TRUE(lines[0].starts_with("f.json [root]: 70 keys not read: k0, k1,")) << lines[0];
    EXPECT_TRUE(lines[0].ends_with(", k63, +6 more")) << lines[0];
}

}  // namespace
