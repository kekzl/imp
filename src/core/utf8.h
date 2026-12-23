// UTF-8 encoding for the tokenizer, NFC, JSON and Jinja. Decoding: model/unicode_class.h.
#pragma once

#include <cstdint>
#include <string>

namespace imp::unicode {

// Encodes cp as is: a malformed 4-byte lead decoded above survives the round trip. JSON callers map lone
// surrogates themselves.
inline void append_utf8(std::string& out, uint32_t cp) {
    const auto tail = [&](int shift) { out += static_cast<char>(0x80 | ((cp >> shift) & 0x3F)); };
    if (cp < 0x80) {
        out += static_cast<char>(cp);
    } else if (cp < 0x800) {
        out += static_cast<char>(0xC0 | (cp >> 6));
        tail(0);
    } else if (cp < 0x10000) {
        out += static_cast<char>(0xE0 | (cp >> 12));
        tail(6);
        tail(0);
    } else {
        out += static_cast<char>(0xF0 | (cp >> 18));
        tail(12);
        tail(6);
        tail(0);
    }
}

}  // namespace imp::unicode
