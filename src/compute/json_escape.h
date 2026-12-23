#pragma once

// JSON string escapes (RFC 8259 section 7) for the JSON and schema grammars.

#include <cstdint>
#include <cstdio>
#include <string>

namespace imp {

// The byte a one-letter escape stands for, -1 for 'u' and for no escape.
[[nodiscard]] inline int json_short_escape(char c) {
    switch (c) {
        case '"':
        case '\\':
        case '/':
            return c;
        case 'b':
            return '\b';
        case 'f':
            return '\f';
        case 'n':
            return '\n';
        case 'r':
            return '\r';
        case 't':
            return '\t';
        default:
            return -1;
    }
}

// The characters after a '\'. A high surrogate must be followed by a low one, a lone low one is refused:
// parsers reject both.
class JsonEscape {
public:
    void begin() { st_ = Kind; }
    // False = not a legal continuation.
    [[nodiscard]] bool step(char c) {
        if (st_ == Kind) {
            st_ = c == 'u' ? Hex1 : Done;
            return c == 'u' || json_short_escape(c) >= 0;
        }
        if (st_ == LowSlash || st_ == LowU) {
            const char want = st_ == LowSlash ? '\\' : 'u';
            st_ = st_ == LowSlash ? LowU : LowD;
            return c == want;
        }
        const Digit d = kDigit[st_];
        const int h = hex(c);
        if (st_ == Hex1 && h == 0xD)
            st_ = Hex2AfterD;
        else if (st_ == Hex2AfterD && h >= 8)
            st_ = High3;
        else
            st_ = d.next;
        return h >= d.min && h <= d.max;
    }
    [[nodiscard]] bool done() const { return st_ == Done; }
    // Most characters still owed: the length of the longest legal rest.
    [[nodiscard]] int max_left() const { return kDigit[st_].max_left; }

private:
    enum State : uint8_t {
        Done,
        Kind,
        Hex1,
        Hex2,
        Hex2AfterD,
        Hex3,
        Hex4,
        High3,
        High4,
        LowSlash,
        LowU,
        LowD,
        Low2
    };
    // Hex digits a state takes, the state after them, max_left(). Done takes none.
    struct Digit {
        int8_t min, max;
        State next;
        int8_t max_left;
    };
    static constexpr Digit kDigit[] = {
        {16, 0, Done, 0},      // Done
        {16, 0, Done, 11},     // Kind
        {0, 15, Hex2, 10},     // Hex1
        {0, 15, Hex3, 3},      // Hex2
        {0, 11, Hex3, 9},      // Hex2AfterD: c-f would be a lone low surrogate
        {0, 15, Hex4, 2},      // Hex3
        {0, 15, Done, 1},      // Hex4
        {0, 15, High4, 8},     // High3
        {0, 15, LowSlash, 7},  // High4
        {16, 0, LowU, 6},      // LowSlash
        {16, 0, LowD, 5},      // LowU
        {13, 13, Low2, 4},     // LowD
        {12, 15, Hex3, 3},     // Low2
    };
    static int hex(char c) {
        if (c >= '0' && c <= '9')
            return c - '0';
        const char l = static_cast<char>(c | 0x20);
        return l >= 'a' && l <= 'f' ? l - 'a' + 10 : -1;
    }
    State st_ = Done;
};

[[nodiscard]] inline bool json_needs_escape(const std::string& s) {
    for (const char c : s)
        if (c == '"' || c == '\\' || static_cast<unsigned char>(c) < 0x20)
            return true;
    return false;
}

// `s` as the one spelling a grammar accepts between the quotes: short escapes where JSON has them.
[[nodiscard]] inline std::string json_escaped(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (static_cast<unsigned char>(c) >= 0x20) {
            out += c;
        } else if (const char* short_form = c == '\b'   ? "\\b"
                                            : c == '\f' ? "\\f"
                                            : c == '\n' ? "\\n"
                                            : c == '\r' ? "\\r"
                                            : c == '\t' ? "\\t"
                                                        : nullptr) {
            out += short_form;
        } else {
            char buf[7];
            std::snprintf(buf, sizeof buf, "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
            out += buf;
        }
    }
    return out;
}

}  // namespace imp
