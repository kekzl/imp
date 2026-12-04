// Added-token pre-split (shared by every encode path) and the plain-data encoder the chat
// template uses for message data (model/chat_data_marks.h).

#include "model/tokenizer_special.h"
#include "model/tokenizer.h"
#include "model/tokenizer_regex.h"
#include "model/unicode_class.h"

namespace imp {

namespace {
thread_local bool t_plain = false;

bool is_space_at(const std::string& s, size_t k, size_t* len) {
    return (unicode::cp_class(unicode::decode_utf8_at(s, k, len)) & unicode::kSpace) != 0;
}
}  // namespace

PlainTextScope::PlainTextScope() : prev_(t_plain) { t_plain = true; }
PlainTextScope::~PlainTextScope() { t_plain = prev_; }

std::vector<PieceChunk> split_on_special(const std::string& text, const SpecialMatcher& matcher,
                                         const std::vector<std::pair<std::string, int32_t>>& specials,
                                         const std::vector<uint8_t>& strip) {
    std::vector<PieceChunk> out;
    if (specials.empty() || t_plain) {
        if (!text.empty())
            out.push_back({text, -1});
        return out;
    }
    size_t i = 0, cur = 0;
    while (i < text.size()) {
        const int s = matcher.match(text, i);  // longest piece at i
        if (s < 0) {
            i++;
            continue;
        }
        const auto& [piece, id] = specials[s];
        const uint8_t st = id >= 0 && static_cast<size_t>(id) < strip.size() ? strip[id] : 0;
        size_t left = i, len;
        if (st & 1) {  // lstrip: drop the whitespace run before the token
            size_t k = cur;
            for (size_t p = cur; p < i; p += len)
                if (!is_space_at(text, p, &len))
                    k = p + len;
            left = k;
        }
        if (left > cur)
            out.push_back({text.substr(cur, left - cur), -1});
        out.push_back({"", id});
        i += piece.size();
        if (st & 2)  // rstrip: drop the whitespace run after it
            while (i < text.size() && is_space_at(text, i, &len))
                i += len;
        cur = i;
    }
    if (text.size() > cur)
        out.push_back({text.substr(cur), -1});
    return out;
}

std::vector<int32_t> Tokenizer::encode_mixed(const std::vector<TextPiece>& pieces) const {
    if (type_ != "gpt2") {
        std::string all;
        for (const auto& p : pieces)
            all += p.text;
        return encode(all, true);
    }
    std::vector<int32_t> out;
    std::string run;
    auto flush = [&] {
        if (run.empty())
            return;
        const PlainTextScope plain;
        const auto ids = encode_gpt2(nfc_ ? nfc_normalize(run) : run);
        out.insert(out.end(), ids.begin(), ids.end());
        run.clear();
    };
    for (const auto& p : pieces) {
        if (p.plain) {
            run += p.text;
            continue;
        }
        for (auto& c : split_on_special(p.text, special_matcher_, special_pieces_, strip_flags_)) {
            if (c.special_id < 0) {
                run += c.text;
                continue;
            }
            flush();
            out.push_back(c.special_id);
        }
    }
    flush();
    return out;
}

bool Tokenizer::pretokenizer_agrees(const std::string& regex, std::string* why) const {
    const auto ref = RegexPretokenizer::from_regexes({regex}, why);
    if (!ref)
        return false;
    // Contractions, letter runs with a leading symbol, marks, single digits, punctuation + newline
    // runs, whitespace before text, CJK, emoji.
    static const std::string kProbe =
        "I'm YOU'RE it's we'd  x\n\n  y\t\tz 12345 3.14 ...!\n?? }\n\n\r\n a\xCC\x81"
        "b \xC3\x84\xC3\x96 \xE6\xBC\xA2\xE5\xAD\x97 \xF0\x9F\x98\x80 <|im_end|> f_b(1, 2);\n   ";
    if (ref->split(kProbe) == pre_tokenize_(kProbe))
        return true;
    if (why)
        *why = "the two split a probe string differently";
    return false;
}

}  // namespace imp
