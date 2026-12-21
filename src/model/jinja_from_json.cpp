// JSON text -> jinja::Value: request tool schemas, prior tool calls, chat_template_kwargs, response_format.
#include "model/jinja.h"

#include <algorithm>
#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace imp::jinja {

namespace {

// Four hex digits at s[at], -1 when there are none.
int32_t hex4(const std::string& s, size_t at) {
    uint32_t v = 0;
    if (at + 4 > s.size())
        return -1;
    const auto r = std::from_chars(s.data() + at, s.data() + at + 4, v, 16);
    return r.ec == std::errc() && r.ptr == s.data() + at + 4 ? static_cast<int32_t>(v) : -1;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (cp & 0x3F));
    }
}

// \uXXXX with s[pos] == 'u', a surrogate pair as one code point, a lone surrogate as U+FFFD.
// Returns the position of the escape's last byte.
size_t append_u_escape(const std::string& s, size_t pos, std::string& out) {
    const int32_t hi = hex4(s, pos + 1);
    if (hi < 0) {
        out += 'u';
        return pos;
    }
    if (hi < 0xD800 || hi > 0xDFFF) {
        append_utf8(out, static_cast<uint32_t>(hi));
        return pos + 4;
    }
    const int32_t lo = hi < 0xDC00 && s.compare(pos + 5, 2, "\\u") == 0 ? hex4(s, pos + 7) : -1;
    if (lo < 0xDC00 || lo > 0xDFFF) {
        append_utf8(out, 0xFFFD);
        return pos + 4;
    }
    append_utf8(out, 0x10000U + ((static_cast<uint32_t>(hi) - 0xD800U) << 10) +
                         (static_cast<uint32_t>(lo) - 0xDC00U));
    return pos + 10;
}

// Lenient recursive descent: a malformed tail ends the value, nothing throws.
class JsonReader {
public:
    explicit JsonReader(const std::string& text) : s_(text) {}

    Value value() {
        // #1607: recurses once per nesting level over a request-body string. The HTTP boundary caps
        // the body at 100 levels; this cap guards a second caller that has no such boundary.
        constexpr int kMaxDepth = 128;
        if (depth_ >= kMaxDepth)
            return {};
        ++depth_;
        Value v = parse();
        --depth_;
        return v;
    }

private:
    [[nodiscard]] bool at(char c) const { return pos_ < s_.size() && s_[pos_] == c; }
    bool take(char c) {
        const bool hit = at(c);
        pos_ += hit ? 1 : 0;
        return hit;
    }
    bool word(std::string_view w) {
        const bool hit = s_.compare(pos_, w.size(), w) == 0;
        pos_ += hit ? w.size() : 0;
        return hit;
    }
    void skip_ws() { pos_ = std::min(s_.find_first_not_of(" \t\n\r", pos_), s_.size()); }
    void digits() { pos_ = std::min(s_.find_first_not_of("0123456789", pos_), s_.size()); }

    Value parse() {
        skip_ws();
        if (at('"'))
            return Value(string());
        if (take('{'))
            return object();
        if (take('['))
            return array();
        if (word("true"))
            return Value(true);
        if (word("false"))
            return Value(false);
        if (word("null"))
            return {};
        return number();
    }

    std::string string() {
        std::string out;
        if (!take('"'))
            return out;
        while (pos_ < s_.size() && s_[pos_] != '"') {
            if (s_[pos_] == '\\' && pos_ + 1 < s_.size()) {
                ++pos_;
                escape(out);
            } else {
                out += s_[pos_];
            }
            ++pos_;
        }
        take('"');
        return out;
    }

    // s_[pos_] = the character behind the backslash; `"`, `\` and `/` stand for themselves.
    void escape(std::string& out) {
        static constexpr std::string_view kFrom = "ntrbf";
        static constexpr std::string_view kTo = "\n\t\r\b\f";
        if (s_[pos_] == 'u')
            pos_ = append_u_escape(s_, pos_, out);
        else if (const size_t i = kFrom.find(s_[pos_]); i != std::string_view::npos)
            out += kTo[i];
        else
            out += s_[pos_];
    }

    Value object() {
        auto obj = Value::make_object();
        skip_ws();
        if (take('}'))
            return obj;
        do {
            skip_ws();
            const std::string key = string();
            skip_ws();
            take(':');
            obj.set(key, value());
            skip_ws();
        } while (take(','));
        take('}');
        return obj;
    }

    Value array() {
        Value::Array arr;
        skip_ws();
        if (take(']'))
            return Value(std::move(arr));
        do {
            arr.push_back(value());
            skip_ws();
        } while (take(','));
        take(']');
        return Value(std::move(arr));
    }

    Value number() {
        const size_t start = pos_;
        take('-');
        digits();
        bool is_float = take('.');
        digits();
        if (take('e') || take('E')) {
            is_float = true;
            if (!take('+'))
                take('-');
            digits();
        }
        const std::string num = s_.substr(start, pos_ - start);
        if (num.empty())
            return {};
        // An integer in (INT64_MAX, UINT64_MAX] throws out_of_range in std::stoll, which reached the
        // request path as a 500: such a number is the double it already is, else none.
        try {
            if (!is_float)
                return Value(static_cast<int64_t>(std::stoll(num)));
        } catch (const std::out_of_range&) {
            is_float = true;
        }
        try {
            return Value(std::stod(num));
        } catch (const std::out_of_range&) {
            return {};
        }
    }

    const std::string& s_;
    size_t pos_ = 0;
    int depth_ = 0;
};

}  // namespace

Value value_from_json(const std::string& json_str) { return JsonReader(json_str).value(); }

}  // namespace imp::jinja
