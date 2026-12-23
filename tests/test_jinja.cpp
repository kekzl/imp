// Minimal Jinja2 template engine (src/model/jinja.h/.cpp): validates rendering of
// real-world LLM chat templates from GGUF files.

#include <gtest/gtest.h>
#include "model/jinja.h"

using namespace imp::jinja;

// ---------------------------------------------------------------------------
// Value type tests
// ---------------------------------------------------------------------------

TEST(JinjaValueTest, None) {
    Value v;
    EXPECT_TRUE(v.is_none());
    EXPECT_FALSE(v.is_truthy());
    // None renders as empty string or "None" depending on implementation
    EXPECT_TRUE(v.to_string().empty() || v.to_string() == "None");
}

TEST(JinjaValueTest, Bool) {
    Value t(true), f(false);
    EXPECT_TRUE(t.is_bool());
    EXPECT_TRUE(t.is_truthy());
    EXPECT_FALSE(f.is_truthy());
}

TEST(JinjaValueTest, Int) {
    Value v(42);
    EXPECT_TRUE(v.is_number());
    EXPECT_EQ(v.as_int(), 42);
    EXPECT_TRUE(v.is_truthy());
    EXPECT_FALSE(Value(0).is_truthy());
}

TEST(JinjaValueTest, String) {
    Value v(std::string("hello"));
    EXPECT_TRUE(v.is_string());
    EXPECT_EQ(v.as_string(), "hello");
    EXPECT_TRUE(v.is_truthy());
    EXPECT_FALSE(Value(std::string("")).is_truthy());
}

TEST(JinjaValueTest, Array) {
    Value arr = Value::array({Value(1), Value(2), Value(3)});
    EXPECT_TRUE(arr.is_array());
    EXPECT_EQ(arr.size(), 3);
    EXPECT_TRUE(arr.is_truthy());
}

TEST(JinjaValueTest, Object) {
    Value obj = Value::object({{"name", Value(std::string("Alice"))}, {"age", Value(30)}});
    EXPECT_TRUE(obj.is_object());
    EXPECT_EQ(obj.get(std::string("name")).as_string(), "Alice");
    EXPECT_EQ(obj.get(std::string("age")).as_int(), 30);
}

// ---------------------------------------------------------------------------
// Basic rendering tests
// ---------------------------------------------------------------------------

TEST(JinjaTest, PlainText) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("Hello, world!"));
    EXPECT_EQ(tpl.render({}), "Hello, world!");
}

TEST(JinjaTest, VariableSubstitution) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("Hello, {{ name }}!"));
    EXPECT_EQ(tpl.render({{"name", Value(std::string("World"))}}), "Hello, World!");
}

// keep_trailing_newline=False (Jinja2/HF/vLLM default): a single trailing newline in the
// template source is stripped. Without this, Qwen3-Coder's template renders
// "<|im_start|>assistant\n\n" and the model emits an immediate EOS.
TEST(JinjaTest, StripsSingleTrailingNewline) {
    Template a;
    ASSERT_TRUE(a.parse("{{- 'assistant\\n' }}\n"));  // template file ends in a newline
    EXPECT_EQ(a.render({}), "assistant\n");            // trailing template newline stripped

    Template b;
    ASSERT_TRUE(b.parse("{{- 'assistant\\n' }}"));  // no trailing newline in source
    EXPECT_EQ(b.render({}), "assistant\n");

    Template crlf;
    ASSERT_TRUE(crlf.parse("X\r\n"));  // strips \r\n as one newline
    EXPECT_EQ(crlf.render({}), "X");

    Template two;
    ASSERT_TRUE(two.parse("X\n\n"));  // only ONE trailing newline stripped
    EXPECT_EQ(two.render({}), "X\n");
}

TEST(JinjaTest, ExpressionConcat) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ 'a' + 'b' + 'c' }}"));
    EXPECT_EQ(tpl.render({}), "abc");
}

TEST(JinjaTest, TildeConcat) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ 'hello' ~ ' ' ~ 'world' }}"));
    EXPECT_EQ(tpl.render({}), "hello world");
}

// Three ways a template took the process down: a stack overflow, a trap and an unbounded allocation.
TEST(JinjaTest, SelfReferenceIntMinDivisionAndHugeRepeatDoNotCrash) {
    for (const char* src : {"{% set ns = namespace() %}{% set ns.a = ns %}{{ ns }}",
                            "{% set a = namespace() %}{% set b = namespace() %}{% set a.b = [b] %}"
                            "{% set b.a = a %}{{ a }}",
                            "{{ 'aa' * 100000000000 }}"}) {
        Template tpl;
        ASSERT_TRUE(tpl.parse(src)) << src;
        EXPECT_EQ(tpl.render({}), "") << src;
        EXPECT_FALSE(tpl.error().empty()) << src;
    }
    Template tpl;
    ASSERT_TRUE(tpl.parse(
        "{% set m = -9223372036854775807 - 1 %}{{ m % -1 }} {{ 7 // -1 }} {{ 7 % -1 }}"
        "{% set q = m // -1 %}{% set ns = namespace(x=1) %}{% set ns.y = {'k': [1]} %} {{ ns.y.k[0] }}"));
    EXPECT_EQ(tpl.render({}), "0 -7 0 1");
}

TEST(JinjaTest, IntArithmetic) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ 2 + 3 }}"));
    EXPECT_EQ(tpl.render({}), "5");
}

// ---------------------------------------------------------------------------
// Control flow
// ---------------------------------------------------------------------------

TEST(JinjaTest, IfTrue) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% if show %}yes{% endif %}"));
    EXPECT_EQ(tpl.render({{"show", Value(true)}}), "yes");
    EXPECT_EQ(tpl.render({{"show", Value(false)}}), "");
}

TEST(JinjaTest, IfElse) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% if x %}A{% else %}B{% endif %}"));
    EXPECT_EQ(tpl.render({{"x", Value(true)}}), "A");
    EXPECT_EQ(tpl.render({{"x", Value(false)}}), "B");
}

// A parenthesised list is a tuple (Qwen3.8: `x not in ('xhigh', 'medium', 'low')`). Read as its
// first element, `in` became a substring test: 'low' raised the template error, 'high' passed.
TEST(JinjaTest, TupleLiteralMembership) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% if x not in ('xhigh', 'medium', 'low') %}bad{% else %}ok{% endif %}"));
    EXPECT_EQ(tpl.render({{"x", Value(std::string("low"))}}), "ok");
    EXPECT_EQ(tpl.render({{"x", Value(std::string("xhigh"))}}), "ok");
    EXPECT_EQ(tpl.render({{"x", Value(std::string("high"))}}), "bad");
}

TEST(JinjaTest, ParenthesisedExpressionStaysScalar) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ (1 + 2) * 3 }}"));
    EXPECT_EQ(tpl.render({}), "9");
}

TEST(JinjaTest, IfElif) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% if x == 1 %}A{% elif x == 2 %}B{% else %}C{% endif %}"));
    EXPECT_EQ(tpl.render({{"x", Value(1)}}), "A");
    EXPECT_EQ(tpl.render({{"x", Value(2)}}), "B");
    EXPECT_EQ(tpl.render({{"x", Value(3)}}), "C");
}

TEST(JinjaTest, ForLoop) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% for x in items %}{{ x }} {% endfor %}"));
    auto items = Value::array({Value(std::string("a")), Value(std::string("b")), Value(std::string("c"))});
    EXPECT_EQ(tpl.render({{"items", items}}), "a b c ");
}

TEST(JinjaTest, ForLoopVariables) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% for x in items %}{{ loop.index }}{% endfor %}"));
    auto items = Value::array({Value(1), Value(2), Value(3)});
    EXPECT_EQ(tpl.render({{"items", items}}), "123");
}

TEST(JinjaTest, ForLoopFirst) {
    Template tpl;
    ASSERT_TRUE(
        tpl.parse("{% for x in items %}{% if loop.first %}[{% endif %}{{ x }}{% if loop.last %}]{% endif "
                  "%}{% endfor %}"));
    auto items = Value::array({Value(std::string("a")), Value(std::string("b"))});
    EXPECT_EQ(tpl.render({{"items", items}}), "[ab]");
}

TEST(JinjaTest, ForLoopPrevAndNextItem) {
    Template tpl;
    ASSERT_TRUE(
        tpl.parse("{% for x in items %}{% if loop.previtem %}<{{ loop.previtem }}{% endif %}{{ x }}"
                  "{% if not loop.last %}>{{ loop.nextitem }}{% endif %};{% endfor %}"));
    auto items = Value::array({Value(std::string("a")), Value(std::string("b")), Value(std::string("c"))});
    EXPECT_EQ(tpl.render({{"items", items}}), "a>b;<ab>c;<bc;");
}

// ---------------------------------------------------------------------------
// Filters
// ---------------------------------------------------------------------------

TEST(JinjaTest, TrimFilter) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ text | trim }}"));
    EXPECT_EQ(tpl.render({{"text", Value(std::string("  hello  "))}}), "hello");
}

TEST(JinjaTest, LengthFilter) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ items | length }}"));
    auto items = Value::array({Value(1), Value(2)});
    EXPECT_EQ(tpl.render({{"items", items}}), "2");
}

TEST(JinjaTest, DefaultFilter) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ x | default('fallback') }}"));
    EXPECT_EQ(tpl.render({}), "fallback");
    EXPECT_EQ(tpl.render({{"x", Value(std::string("real"))}}), "real");
}

// ---------------------------------------------------------------------------
// Operators
// ---------------------------------------------------------------------------

TEST(JinjaTest, Comparisons) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% if x == 'hello' %}yes{% endif %}"));
    EXPECT_EQ(tpl.render({{"x", Value(std::string("hello"))}}), "yes");
    EXPECT_EQ(tpl.render({{"x", Value(std::string("world"))}}), "");
}

TEST(JinjaTest, NotOperator) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% if not x %}yes{% endif %}"));
    EXPECT_EQ(tpl.render({{"x", Value(false)}}), "yes");
    EXPECT_EQ(tpl.render({{"x", Value(true)}}), "");
}

TEST(JinjaTest, InOperator) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% if 'b' in items %}found{% endif %}"));
    auto items = Value::array({Value(std::string("a")), Value(std::string("b")), Value(std::string("c"))});
    EXPECT_EQ(tpl.render({{"items", items}}), "found");
}

TEST(JinjaTest, TernaryExpr) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ 'yes' if flag else 'no' }}"));
    EXPECT_EQ(tpl.render({{"flag", Value(true)}}), "yes");
    EXPECT_EQ(tpl.render({{"flag", Value(false)}}), "no");
}

// ---------------------------------------------------------------------------
// Attribute and subscript access
// ---------------------------------------------------------------------------

TEST(JinjaTest, DotAccess) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ msg.role }}"));
    auto msg = Value::object({{"role", Value(std::string("user"))}, {"content", Value(std::string("hi"))}});
    EXPECT_EQ(tpl.render({{"msg", msg}}), "user");
}

TEST(JinjaTest, BracketAccess) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ msg['content'] }}"));
    auto msg = Value::object({{"role", Value(std::string("user"))}, {"content", Value(std::string("hi"))}});
    EXPECT_EQ(tpl.render({{"msg", msg}}), "hi");
}

TEST(JinjaTest, NegativeIndex) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ items[-1] }}"));
    auto items = Value::array({Value(std::string("a")), Value(std::string("b")), Value(std::string("c"))});
    EXPECT_EQ(tpl.render({{"items", items}}), "c");
}

// ---------------------------------------------------------------------------
// Whitespace control
// ---------------------------------------------------------------------------

TEST(JinjaTest, WhitespaceStripLeft) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("  {%- if true %} yes {%- endif %}"));
    EXPECT_EQ(tpl.render({}), " yes");
}

// ---------------------------------------------------------------------------
// Set statement
// ---------------------------------------------------------------------------

TEST(JinjaTest, SetVariable) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% set x = 'hello' %}{{ x }}"));
    EXPECT_EQ(tpl.render({}), "hello");
}

// Jinja2: a set in a loop body ends with the iteration, only a namespace carries over.
TEST(JinjaTest, SetInALoopStaysInTheIteration) {
    auto run = [](const char* src) {
        Template t;
        EXPECT_TRUE(t.parse(src));
        return t.render({});
    };
    EXPECT_EQ(run("{% set x = 1 %}{% for i in [1, 2] %}{% set x = 5 %}{{ x }}{% endfor %}{{ x }}"), "551");
    EXPECT_EQ(run("{% for i in [1, 2] %}{{ seen is defined }}{% set seen = 1 %};{% endfor %}"),
              "False;False;");
    EXPECT_EQ(run("{% set x %}a{% endset %}{% for i in [1] %}{% set x %}b{% endset %}{% endfor %}{{ x }}"),
              "a");
    EXPECT_EQ(run("{% for i in [1, 2] %}{% if i == 1 %}{% set y = 7 %}{% endif %}{{ y }};{% endfor %}"),
              "7;;");
}

TEST(JinjaTest, NamespaceSet) {
    Template tpl;
    ASSERT_TRUE(
        tpl.parse("{% set ns = namespace(found=false) %}{% for x in items %}{% if x == 'b' %}{% set ns.found "
                  "= true %}{% endif %}{% endfor %}{{ ns.found }}"));
    auto items = Value::array({Value(std::string("a")), Value(std::string("b")), Value(std::string("c"))});
    auto result = tpl.render({{"items", items}});
    EXPECT_TRUE(result == "True" || result == "true");
}

// ---------------------------------------------------------------------------
// Real chat template tests
// ---------------------------------------------------------------------------

TEST(JinjaChatTest, ChatML) {
    // ChatML format (Qwen3)
    Template tpl;
    ASSERT_TRUE(
        tpl.parse("{%- for message in messages %}"
                  "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n' }}"
                  "{%- endfor %}"
                  "{%- if add_generation_prompt %}"
                  "{{ '<|im_start|>assistant\\n' }}"
                  "{%- endif %}"));

    auto msgs = Value::array({
        Value::object({{"role", Value(std::string("user"))}, {"content", Value(std::string("Hello"))}}),
    });

    auto result = tpl.render({
        {"messages", msgs},
        {"add_generation_prompt", Value(true)},
    });

    EXPECT_NE(result.find("<|im_start|>user"), std::string::npos);
    EXPECT_NE(result.find("Hello"), std::string::npos);
    EXPECT_NE(result.find("<|im_end|>"), std::string::npos);
    EXPECT_NE(result.find("<|im_start|>assistant"), std::string::npos);
}

TEST(JinjaChatTest, Gemma) {
    // Gemma format
    Template tpl;
    ASSERT_TRUE(tpl.parse(
        "{%- for message in messages %}"
        "{{ '<start_of_turn>' + message['role'] + '\\n' + message['content'] + '<end_of_turn>\\n' }}"
        "{%- endfor %}"
        "{%- if add_generation_prompt %}"
        "{{ '<start_of_turn>model\\n' }}"
        "{%- endif %}"));

    auto msgs = Value::array({
        Value::object({{"role", Value(std::string("user"))}, {"content", Value(std::string("Hi"))}}),
        Value::object({{"role", Value(std::string("model"))}, {"content", Value(std::string("Hello!"))}}),
        Value::object({{"role", Value(std::string("user"))}, {"content", Value(std::string("Bye"))}}),
    });

    auto result = tpl.render({
        {"messages", msgs},
        {"add_generation_prompt", Value(true)},
    });

    EXPECT_NE(result.find("<start_of_turn>user\nHi<end_of_turn>"), std::string::npos);
    EXPECT_NE(result.find("<start_of_turn>model\nHello!<end_of_turn>"), std::string::npos);
    EXPECT_NE(result.find("<start_of_turn>model\n"), std::string::npos);  // generation prompt
}

TEST(JinjaChatTest, MultiTurnWithTrim) {
    // Llama3-style with trim filter
    Template tpl;
    ASSERT_TRUE(
        tpl.parse("{{ bos_token }}"
                  "{%- for message in messages %}"
                  "{{ '<|start_header_id|>' + message['role'] + '<|end_header_id|>\\n\\n' + "
                  "message['content'] | trim + '<|eot_id|>' }}"
                  "{%- endfor %}"
                  "{%- if add_generation_prompt %}"
                  "{{ '<|start_header_id|>assistant<|end_header_id|>\\n\\n' }}"
                  "{%- endif %}"));

    auto msgs = Value::array({
        Value::object({{"role", Value(std::string("user"))}, {"content", Value(std::string("  Hello  "))}}),
    });

    auto result = tpl.render({
        {"messages", msgs},
        {"add_generation_prompt", Value(true)},
        {"bos_token", Value(std::string("<s>"))},
    });

    EXPECT_NE(result.find("<s>"), std::string::npos);
    EXPECT_NE(result.find("Hello"), std::string::npos);
    // Trim should have removed the spaces
    EXPECT_EQ(result.find("  Hello  "), std::string::npos);
}

// ---------------------------------------------------------------------------
// Slice notation
// ---------------------------------------------------------------------------

TEST(JinjaTest, SliceFromStart) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% for x in items[1:] %}{{ x }}{% endfor %}"));
    auto items = Value::array({Value(std::string("a")), Value(std::string("b")), Value(std::string("c"))});
    EXPECT_EQ(tpl.render({{"items", items}}), "bc");
}

TEST(JinjaTest, SliceToEnd) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% for x in items[:2] %}{{ x }}{% endfor %}"));
    auto items = Value::array({Value(std::string("a")), Value(std::string("b")), Value(std::string("c"))});
    EXPECT_EQ(tpl.render({{"items", items}}), "ab");
}

TEST(JinjaTest, SliceStartStop) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% for x in items[0:3] %}{{ x }}{% endfor %}"));
    auto items = Value::array(
        {Value(std::string("a")), Value(std::string("b")), Value(std::string("c")), Value(std::string("d"))});
    EXPECT_EQ(tpl.render({{"items", items}}), "abc");
}

TEST(JinjaTest, SliceNegativeIndex) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% for x in items[:-1] %}{{ x }}{% endfor %}"));
    auto items = Value::array({Value(std::string("a")), Value(std::string("b")), Value(std::string("c"))});
    EXPECT_EQ(tpl.render({{"items", items}}), "ab");
}

TEST(JinjaTest, SliceReverse) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% for x in items[::-1] %}{{ x }}{% endfor %}"));
    auto items = Value::array({Value(std::string("a")), Value(std::string("b")), Value(std::string("c"))});
    EXPECT_EQ(tpl.render({{"items", items}}), "cba");
}

TEST(JinjaTest, SliceString) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ text[1:4] }}"));
    EXPECT_EQ(tpl.render({{"text", Value(std::string("hello"))}}), "ell");
}

TEST(JinjaTest, SliceInExpr) {
    // Slice as an expression assigned via set
    Template tpl;
    ASSERT_TRUE(tpl.parse("{%- set sub = items[1:] -%}{% for x in sub %}{{ x }}{% endfor %}"));
    auto items = Value::array({Value(std::string("a")), Value(std::string("b")), Value(std::string("c"))});
    EXPECT_EQ(tpl.render({{"items", items}}), "bc");
}

// ---------------------------------------------------------------------------
// Type tests (is string, is iterable, is defined, is none, etc.)
// ---------------------------------------------------------------------------

TEST(JinjaTest, IsString) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% if x is string %}yes{% else %}no{% endif %}"));
    EXPECT_EQ(tpl.render({{"x", Value(std::string("hello"))}}), "yes");
    EXPECT_EQ(tpl.render({{"x", Value(42)}}), "no");
    EXPECT_EQ(tpl.render({{"x", Value::array({Value(1)})}}), "no");
}

TEST(JinjaTest, IsNotString) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% if x is not string %}yes{% else %}no{% endif %}"));
    EXPECT_EQ(tpl.render({{"x", Value(42)}}), "yes");
    EXPECT_EQ(tpl.render({{"x", Value(std::string("hello"))}}), "no");
}

TEST(JinjaTest, IsIterable) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% if x is iterable %}yes{% else %}no{% endif %}"));
    EXPECT_EQ(tpl.render({{"x", Value::array({Value(1)})}}), "yes");
    EXPECT_EQ(tpl.render({{"x", Value(std::string("abc"))}}), "yes");
    EXPECT_EQ(tpl.render({{"x", Value(42)}}), "no");
}

TEST(JinjaTest, IsMapping) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% if x is mapping %}yes{% else %}no{% endif %}"));
    EXPECT_EQ(tpl.render({{"x", Value::object({{"a", Value(1)}})}}), "yes");
    EXPECT_EQ(tpl.render({{"x", Value(std::string("abc"))}}), "no");
}

TEST(JinjaTest, IsNumber) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% if x is number %}yes{% else %}no{% endif %}"));
    EXPECT_EQ(tpl.render({{"x", Value(42)}}), "yes");
    EXPECT_EQ(tpl.render({{"x", Value(3.14)}}), "yes");
    EXPECT_EQ(tpl.render({{"x", Value(std::string("42"))}}), "no");
}

// ---------------------------------------------------------------------------
// String strip with character arguments
// ---------------------------------------------------------------------------

TEST(JinjaTest, StripWithChars) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ text.strip('xy') }}"));
    EXPECT_EQ(tpl.render({{"text", Value(std::string("xyhelloyx"))}}), "hello");
}

TEST(JinjaTest, LstripWithChars) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ text.lstrip('ab') }}"));
    EXPECT_EQ(tpl.render({{"text", Value(std::string("aabchello"))}}), "chello");
}

TEST(JinjaTest, RstripWithChars) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ text.rstrip('!.') }}"));
    EXPECT_EQ(tpl.render({{"text", Value(std::string("hello!!.."))}}), "hello");
}

// ---------------------------------------------------------------------------
// tojson filter
// ---------------------------------------------------------------------------

TEST(JinjaTest, TojsonString) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ text | tojson }}"));
    EXPECT_EQ(tpl.render({{"text", Value(std::string("hello"))}}), "\"hello\"");
}

TEST(JinjaTest, TojsonNumber) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ x | tojson }}"));
    EXPECT_EQ(tpl.render({{"x", Value(42)}}), "42");
}

TEST(JinjaTest, TojsonArray) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ items | tojson }}"));
    auto items = Value::array({Value(1), Value(std::string("two")), Value(true)});
    EXPECT_EQ(tpl.render({{"items", items}}), "[1, \"two\", true]");
}

TEST(JinjaTest, TojsonNone) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ x | tojson }}"));
    EXPECT_EQ(tpl.render({}), "null");
}

TEST(JinjaTest, TojsonBool) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{{ x | tojson }}"));
    EXPECT_EQ(tpl.render({{"x", Value(true)}}), "true");
    EXPECT_EQ(tpl.render({{"x", Value(false)}}), "false");
}

// ---------------------------------------------------------------------------
// Real Qwen3 chat template (with is string, system message, slice)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Macro parameters, block set, unknown tags (#1565, #1566)
// ---------------------------------------------------------------------------

// #1566: the parameter parser tested for OP "=", which the lexer never emits
// for a bare '='. The default expression and the '=' were consumed as two
// extra positional parameters, so the named parameter bound to none.
TEST(JinjaTest, MacroDefaultParameter) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% macro f(a, b=false) %}{{ a }}|{{ b }}{% endmacro %}{{ f('x') }}"));
    EXPECT_EQ(tpl.render({}), "x|False");
}

TEST(JinjaTest, MacroDefaultParameterOverridden) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% macro f(a, b=1) %}{{ a }}|{{ b }}{% endmacro %}{{ f('x', 9) }}"));
    EXPECT_EQ(tpl.render({}), "x|9");
}

TEST(JinjaTest, MacroDefaultParameterStringLiteral) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% macro f(a='hi') %}[{{ a }}]{% endmacro %}{{ f() }}"));
    EXPECT_EQ(tpl.render({}), "[hi]");
}

// #1565: {% set x %}...{% endset %} captures the block body into the variable.
// Gemma-4's shipped chat_template.jinja uses it (captured_content), and
// dropping `endset` printed the body inline and left the variable unset.
TEST(JinjaTest, BlockSetCapturesBody) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{%- set x -%}hello{%- endset -%}[{{ x }}]"));
    EXPECT_EQ(tpl.render({}), "[hello]");
}

TEST(JinjaTest, BlockSetBodyIsNotEmittedInline) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{%- set x -%}captured{%- endset -%}done"));
    EXPECT_EQ(tpl.render({}), "done");
}

TEST(JinjaTest, BlockSetEvaluatesBody) {
    Template tpl;
    ASSERT_TRUE(
        tpl.parse("{%- set x -%}{% for i in items %}{{ i }}{% endfor %}{%- endset -%}"
                  "{{ x | length }}:{{ x }}"));
    auto items = Value::array({Value(std::string("a")), Value(std::string("b"))});
    EXPECT_EQ(tpl.render({{"items", items}}), "2:ab");
}

TEST(JinjaTest, BlockSetFeedsFilters) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{%- set x -%}  {%- endset -%}{{ (x | trim | length) > 0 }}"));
    EXPECT_EQ(tpl.render({}), "False");
}

// #1565: an unsupported tag was skipped to %} with no log and no error, so
// parse() could not fail and ChatTemplate's fallback path was unreachable.
TEST(JinjaTest, UnknownTagFailsParse) {
    Template tpl;
    EXPECT_FALSE(tpl.parse("hello {% frobnicate x %} world"));
    EXPECT_NE(tpl.error().find("frobnicate"), std::string::npos) << tpl.error();
}

TEST(JinjaTest, UnsupportedJinjaTagFailsParse) {
    // Real Jinja tags the engine does not implement must refuse, not render
    // the wrong prompt: {% raw %} would otherwise emit its body with the
    // escaping stripped.
    for (const char* src : {"{% raw %}{{ x }}{% endraw %}", "{% include 'other.j2' %}",
                            "{% filter upper %}a{% endfilter %}", "{% block b %}a{% endblock %}"}) {
        Template tpl;
        EXPECT_FALSE(tpl.parse(src)) << src;
        EXPECT_FALSE(tpl.error().empty()) << src;
    }
}

TEST(JinjaTest, UnbalancedEndTagFailsParse) {
    Template tpl;
    EXPECT_FALSE(tpl.parse("{% endif %}"));
    EXPECT_NE(tpl.error().find("endif"), std::string::npos) << tpl.error();
}

// {% generation %} marks the assistant span for training masks. It has no
// effect on the rendered text, and HF's own renderer ignores it, so refusing
// the template would be wrong.
TEST(JinjaTest, GenerationTagIsANoOp) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("a{% generation %}b{% endgeneration %}c"));
    EXPECT_EQ(tpl.render({}), "abc");
}

TEST(JinjaChatTest, Qwen3RealTemplate) {
    Template tpl;
    ASSERT_TRUE(
        tpl.parse("{%- if messages[0].role == 'system' %}"
                  "{{- '<|im_start|>system\\n' + messages[0].content + '<|im_end|>\\n' }}"
                  "{%- endif %}"
                  "{%- for message in messages %}"
                  "{%- if message.content is string %}"
                  "{%- set content = message.content %}"
                  "{%- else %}"
                  "{%- set content = '' %}"
                  "{%- endif %}"
                  "{%- if (message.role == \"user\") or (message.role == \"system\" and not loop.first) %}"
                  "{{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>' + '\\n' }}"
                  "{%- elif message.role == \"assistant\" %}"
                  "{{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>\\n' }}"
                  "{%- endif %}"
                  "{%- endfor %}"
                  "{%- if add_generation_prompt %}"
                  "{{- '<|im_start|>assistant\\n' }}"
                  "{%- endif %}"));

    auto msgs = Value::array({
        Value::object(
            {{"role", Value(std::string("system"))}, {"content", Value(std::string("You are helpful."))}}),
        Value::object({{"role", Value(std::string("user"))}, {"content", Value(std::string("Hello"))}}),
    });

    auto result = tpl.render({
        {"messages", msgs},
        {"add_generation_prompt", Value(true)},
    });

    EXPECT_NE(result.find("<|im_start|>system\nYou are helpful.<|im_end|>"), std::string::npos);
    EXPECT_NE(result.find("<|im_start|>user\nHello<|im_end|>"), std::string::npos);
    EXPECT_NE(result.find("<|im_start|>assistant\n"), std::string::npos);
}

TEST(JinjaChatTest, Qwen3IsStringWithNonStringContent) {
    // Test that "is string" returns false for non-string content
    Template tpl;
    ASSERT_TRUE(
        tpl.parse("{%- for message in messages %}"
                  "{%- if message.content is string %}"
                  "{{- 'STR:' + message.content }}"
                  "{%- else %}"
                  "{{- 'OTHER' }}"
                  "{%- endif %}"
                  "{%- endfor %}"));

    auto msgs = Value::array({
        Value::object({{"role", Value(std::string("user"))}, {"content", Value(std::string("hello"))}}),
        Value::object({{"role", Value(std::string("user"))}, {"content", Value(42)}}),
    });

    auto result = tpl.render({{"messages", msgs}});
    EXPECT_EQ(result, "STR:helloOTHER");
}

// ---------------------------------------------------------------------------
// Real Gemma chat template (with slice, is string, trim filter)
// ---------------------------------------------------------------------------

TEST(JinjaChatTest, GemmaRealTemplate) {
    Template tpl;
    ASSERT_TRUE(
        tpl.parse("{%- if messages[0]['role'] == 'system' -%}"
                  "{%- set first_user_prefix = messages[0]['content'] + '\\n\\n' -%}"
                  "{%- set loop_messages = messages[1:] -%}"
                  "{%- else -%}"
                  "{%- set first_user_prefix = \"\" -%}"
                  "{%- set loop_messages = messages -%}"
                  "{%- endif -%}"
                  "{%- for message in loop_messages -%}"
                  "{%- if (message['role'] == 'assistant') -%}"
                  "{%- set role = \"model\" -%}"
                  "{%- else -%}"
                  "{%- set role = message['role'] -%}"
                  "{%- endif -%}"
                  "{{ '<start_of_turn>' + role + '\\n' + (first_user_prefix if loop.first else \"\") }}"
                  "{%- if message['content'] is string -%}"
                  "{{ message['content'] | trim }}"
                  "{%- endif -%}"
                  "{{ '<end_of_turn>\\n' }}"
                  "{%- endfor -%}"
                  "{%- if add_generation_prompt -%}"
                  "{{'<start_of_turn>model\\n'}}"
                  "{%- endif -%}"));

    // Test with system message (exercises messages[1:] slice)
    auto msgs_with_sys = Value::array({
        Value::object(
            {{"role", Value(std::string("system"))}, {"content", Value(std::string("Be concise"))}}),
        Value::object({{"role", Value(std::string("user"))}, {"content", Value(std::string("  Hello  "))}}),
        Value::object({{"role", Value(std::string("assistant"))}, {"content", Value(std::string("  Hi  "))}}),
        Value::object({{"role", Value(std::string("user"))}, {"content", Value(std::string("  Bye  "))}}),
    });

    auto result = tpl.render({
        {"messages", msgs_with_sys},
        {"add_generation_prompt", Value(true)},
    });

    // System message extracted as prefix for first user message
    EXPECT_NE(result.find("<start_of_turn>user\nBe concise\n\nHello<end_of_turn>"), std::string::npos);
    // Assistant mapped to model
    EXPECT_NE(result.find("<start_of_turn>model\nHi<end_of_turn>"), std::string::npos);
    // Second user message without system prefix
    EXPECT_NE(result.find("<start_of_turn>user\nBye<end_of_turn>"), std::string::npos);
    // Generation prompt
    EXPECT_NE(result.find("<start_of_turn>model\n"), std::string::npos);
    // trim filter should have removed spaces
    EXPECT_EQ(result.find("  Hello  "), std::string::npos);
}

TEST(JinjaChatTest, GemmaRealTemplateNoSystem) {
    Template tpl;
    ASSERT_TRUE(
        tpl.parse("{%- if messages[0]['role'] == 'system' -%}"
                  "{%- set first_user_prefix = messages[0]['content'] + '\\n\\n' -%}"
                  "{%- set loop_messages = messages[1:] -%}"
                  "{%- else -%}"
                  "{%- set first_user_prefix = \"\" -%}"
                  "{%- set loop_messages = messages -%}"
                  "{%- endif -%}"
                  "{%- for message in loop_messages -%}"
                  "{%- if (message['role'] == 'assistant') -%}"
                  "{%- set role = \"model\" -%}"
                  "{%- else -%}"
                  "{%- set role = message['role'] -%}"
                  "{%- endif -%}"
                  "{{ '<start_of_turn>' + role + '\\n' + (first_user_prefix if loop.first else \"\") }}"
                  "{%- if message['content'] is string -%}"
                  "{{ message['content'] | trim }}"
                  "{%- endif -%}"
                  "{{ '<end_of_turn>\\n' }}"
                  "{%- endfor -%}"
                  "{%- if add_generation_prompt -%}"
                  "{{'<start_of_turn>model\\n'}}"
                  "{%- endif -%}"));

    // Test without system message (loop_messages = messages, no slice needed)
    auto msgs = Value::array({
        Value::object({{"role", Value(std::string("user"))}, {"content", Value(std::string("Hello"))}}),
    });

    auto result = tpl.render({
        {"messages", msgs},
        {"add_generation_prompt", Value(true)},
    });

    EXPECT_NE(result.find("<start_of_turn>user\nHello<end_of_turn>"), std::string::npos);
    EXPECT_NE(result.find("<start_of_turn>model\n"), std::string::npos);
}

// trim_blocks / lstrip_blocks (#1572). transformers renders every chat template
// with both enabled, so a template written against HF and rendered without them
// leaks one newline per block tag and every line's indentation into the prompt.
TEST(JinjaTest, TrimBlocksEatsTheNewlineAfterABlockTag) {
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% if true %}\nA{% endif %}\n"));
    EXPECT_EQ(tpl.render({}), "A");
}

TEST(JinjaTest, LstripBlocksOnlyStripsALineIndent) {
    Template tpl;
    // The indent in front of the tag goes; the single space after `}}` stays,
    // because it is not the start of a line.
    ASSERT_TRUE(tpl.parse("X\n    {% if true %}\nY{% endif %}"));
    EXPECT_EQ(tpl.render({}), "X\nY");

    Template inline_tpl;
    ASSERT_TRUE(inline_tpl.parse("{% for x in items %}{{ x }} {% endfor %}"));
    auto items = Value::array({Value(std::string("a")), Value(std::string("b"))});
    EXPECT_EQ(inline_tpl.render({{"items", items}}), "a b ");
}

TEST(JinjaTest, IndentAfterAConsumedNewlineIsStillAnIndent) {
    // Nemotron-3-Nano's template shape: trim_blocks eats the newline after {% if %} first, so
    // the comment on the next line becomes bare indentation with no newline - deciding "is this a
    // line indent" from the token's own contents says no, and the spaces reach the prompt. This
    // is what made its render diverge by 20 spaces while the other eight families matched.
    Template tpl;
    ASSERT_TRUE(tpl.parse("{% if true %}\n        {# c #}\nX{% endif %}"));
    EXPECT_EQ(tpl.render({}), "X");
}

TEST(JinjaTest, LstripProbes) {
    Template a, b;
    ASSERT_TRUE(a.parse("A\n    {% if true %}B{% endif %}"));
    EXPECT_EQ(a.render({}), "A\nB") << "indent before a plain block tag";
    ASSERT_TRUE(b.parse("A\n    {# c #}\nB"));
    EXPECT_EQ(b.render({}), "A\nB") << "indent before a comment";
}

// selectattr/rejectattr/select/reject filter, not pass through (Olmo-3 default-system guard).
TEST(JinjaFilterTest, SelectattrFiltersByTest) {
    auto msgs = Value::array({
        Value::object({{"role", Value(std::string("user"))}, {"content", Value(std::string("a"))}}),
        Value::object({{"role", Value(std::string("assistant"))}, {"content", Value(std::string("b"))}}),
        Value::object({{"role", Value(std::string("user"))}}),
    });
    auto run = [&](const char* src) {
        Template t;
        EXPECT_TRUE(t.parse(src));
        return t.render({{"messages", msgs}});
    };
    EXPECT_EQ(run("{{ messages|selectattr('role', 'equalto', 'system')|list|length }}"), "0");
    EXPECT_EQ(run("{{ messages|selectattr('role', 'equalto', 'user')|list|length }}"), "2");
    EXPECT_EQ(run("{{ messages|rejectattr('role', 'equalto', 'user')|list|length }}"), "1");
    EXPECT_EQ(run("{{ messages|selectattr('content')|list|length }}"), "2");
    EXPECT_EQ(run("{{ messages|rejectattr('content', 'defined')|list|length }}"), "1");
    EXPECT_EQ(run("{{ [1, 0, 2]|select|list|length }}"), "2");
    EXPECT_EQ(run("{{ [1, 0, 2]|reject|list|length }}"), "1");
}

// {% break %} / {% continue %} (Cohere2 tool-result grouping): the rest of the iteration is skipped,
// break ends only the innermost loop.
TEST(JinjaTest, BreakAndContinueControlTheInnermostLoop) {
    auto run = [](const char* src) {
        Template t;
        EXPECT_TRUE(t.parse(src));
        return t.render({});
    };
    EXPECT_EQ(run("{% for x in [1, 2, 3, 4] %}{% if x == 3 %}{% break %}{% endif %}{{ x }}{% endfor %}"),
              "12");
    EXPECT_EQ(run("{% for x in [1, 2, 3] %}{% if x == 2 %}{% continue %}{% endif %}{{ x }}{% endfor %}"),
              "13");
    EXPECT_EQ(
        run("{% for a in [1, 2] %}{% for b in [7, 8, 9] %}{% if b == 8 %}{% break %}{% endif %}{{ a }}{{ b }}"
            "{% endfor %};{% endfor %}"),
        "17;27;");
    EXPECT_EQ(run("{% for x in [1, 2] %}{% if x == 1 %}{% break %}{% endif %}{% endfor %}after"), "after");
}

// Dict literals (Cohere2 tool results: {"content": tool_msg.content}|tojson); they evaluated to their
// first key before, so the model saw "0": "content" instead of the result.
TEST(JinjaTest, DictLiteralsEvaluateToObjects) {
    auto run = [](const char* src) {
        Template t;
        EXPECT_TRUE(t.parse(src));
        return t.render({{"x", Value(std::string("abc"))}});
    };
    EXPECT_EQ(run("{{ {\"content\": x}|tojson }}"), "{\"content\": \"abc\"}");
    EXPECT_EQ(run("{% set w = {\"a\": 1, \"b\": {\"c\": x},} %}{{ w.b.c }}"), "abc");
    EXPECT_EQ(run("{{ {}|tojson }}"), "{}");
}
