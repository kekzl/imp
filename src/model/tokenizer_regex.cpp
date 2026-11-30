// tokenizer.json pre-tokenizer on PCRE2 with HF tokenizers' split semantics (pattern.rs find_matches,
// normalizer.rs split). Regex text is Oniguruma (Ruby syntax); onig_to_pcre2 rewrites the escapes the
// two engines read differently.
#include "model/tokenizer_regex.h"

#include "core/logging.h"
#include "model/json_util.h"

#define PCRE2_CODE_UNIT_WIDTH 8
#include <pcre2.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <iterator>
#include <memory>
#include <utility>

namespace imp {

const char* const kGpt2PretokRegex =
    R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)";

struct RegexPretokenizer::Step {
    std::shared_ptr<pcre2_code> code;
    Behavior behavior = Behavior::kIsolated;
    bool invert = false;
};

namespace {

using Behavior = RegexPretokenizer::Behavior;
using Step = RegexPretokenizer::Step;

// Oniguruma \s: Unicode White_Space, which has U+0085; \w: L, M, N, Pc (onig unicode.c ONIGENC_CTYPE_WORD).
constexpr const char* kSpaceIn = R"(\s\x{85})";
constexpr const char* kWordIn = R"(\p{L}\p{M}\p{N}\p{Pc})";

std::string word_boundary(bool at) {
    const std::string w = std::string("[") + kWordIn + "]";
    return at ? "(?:(?<=" + w + ")(?!" + w + ")|(?<!" + w + ")(?=" + w + "))"
              : "(?:(?<=" + w + ")(?=" + w + ")|(?<!" + w + ")(?!" + w + "))";
}

// Rewrite of one escape letter outside ([) or inside a class. Returns false for a form that has no
// in-class equivalent (negated shorthand inside a class).
bool rewrite_escape(char e, bool in_class, std::string& out) {
    switch (e) {
        case 'h':
            out += in_class ? "0-9a-fA-F" : "[0-9a-fA-F]";
            return true;
        case 's':
            out += in_class ? std::string(kSpaceIn) : std::string("[") + kSpaceIn + "]";
            return true;
        case 'w':
            out += in_class ? std::string(kWordIn) : std::string("[") + kWordIn + "]";
            return true;
        case 'H':
        case 'S':
        case 'W':
            if (in_class)
                return false;
            out += std::string("[^") + (e == 'H' ? "0-9a-fA-F" : e == 'S' ? kSpaceIn : kWordIn) + "]";
            return true;
        case 'b':
        case 'B':
            if (in_class)
                return false;
            out += word_boundary(e == 'b');
            return true;
        default:
            out += '\\';
            out += e;
            return true;
    }
}

// Operand body of a Perl extended class: (?[...]) ignores space and tab inside its classes and a
// leading ']' would close the operand, so all three are escaped.
std::string eclass_operand(const std::string& body) {
    std::string o;
    for (size_t k = 0; k < body.size(); ++k) {
        const char c = body[k];
        if (c == '\\' && k + 1 < body.size()) {
            o += c;
            o += body[++k];
        } else if (c == ' ' || c == '\t' || (c == ']' && k == 0)) {
            o += c == ' ' ? "\\x20" : c == '\t' ? "\\x09" : "\\]";
        } else {
            o += c;
        }
    }
    return o;
}

// Class intersection `&&[^B]]` / `&&[B]]` closing the class opened at out[cls]: a Perl extended
// class [A&&[^B]] -> (?[[A]&[^B]]), one class item, so a repeat of it keeps no backtrack frame per
// code point (a lookahead group did: 2 MiB of capitals on Kimi held 640 MiB). i at the first '&';
// returns the index of the outer ']' or 0 for a form without that rewrite.
size_t rewrite_intersection(const std::string& rx, size_t i, size_t cls, std::string& out) {
    size_t j = i + 2;
    if (j >= rx.size() || rx[j] != '[')
        return 0;
    ++j;
    const bool neg = j < rx.size() && rx[j] == '^';
    j += neg ? 1 : 0;
    std::string inner;
    if (j < rx.size() && rx[j] == ']')
        inner += rx[j++];  // a leading ']' is literal
    for (; j < rx.size() && rx[j] != ']'; ++j) {
        if (rx[j] == '[' || (rx[j] == '&' && j + 1 < rx.size() && rx[j + 1] == '&'))
            return 0;
        if (rx[j] == '\\' && j + 1 < rx.size()) {
            if (!rewrite_escape(rx[++j], true, inner))
                return 0;
            continue;
        }
        inner += rx[j];
    }
    if (j + 1 >= rx.size() || rx[j + 1] != ']')
        return 0;
    const std::string outer = eclass_operand(out.substr(cls + 1));
    out.resize(cls);
    out += "(?[[" + outer + "]&[" + (neg ? "^" : "") + eclass_operand(inner) + "]])";
    return j + 1;
}

}  // namespace

std::string onig_to_pcre2(const std::string& rx) {
    std::string out;
    out.reserve(rx.size() + 32);
    int depth = 0;   // class nesting; Oniguruma nests, PCRE2 does not
    size_t cls = 0;  // out index of the open class's '['
    bool cls_neg = false;
    for (size_t i = 0; i < rx.size(); ++i) {
        const char c = rx[i];
        if (c == '\\' && i + 1 < rx.size()) {
            if (!rewrite_escape(rx[i + 1], depth > 0, out))
                return {};
            ++i;
            continue;
        }
        if (c == '[') {
            if (depth > 0)
                return {};  // nested class
            ++depth;
            cls = out.size();
            out += c;
            cls_neg = i + 1 < rx.size() && rx[i + 1] == '^';
            if (cls_neg)
                out += rx[++i];
            if (i + 1 < rx.size() && rx[i + 1] == ']')
                out += rx[++i];  // a leading ']' is literal
            continue;
        }
        if (c == ']' && depth > 0)
            --depth;
        else if (c == '&' && depth > 0 && i + 1 < rx.size() && rx[i + 1] == '&') {
            const size_t end = cls_neg ? 0 : rewrite_intersection(rx, i, cls, out);
            if (end == 0)
                return {};
            i = end;
            depth = 0;
            continue;
        }
        out += c;
    }
    return out;
}

namespace {

std::shared_ptr<pcre2_code> compile(const std::string& pattern, bool literal, std::string* why) {
    int err = 0;
    PCRE2_SIZE off = 0;
    // PCRE2_LITERAL refuses UCP; Ruby ^ and $ are line anchors (PCRE2_MULTILINE).
    const uint32_t opts = PCRE2_UTF | (literal ? PCRE2_LITERAL : PCRE2_UCP | PCRE2_MULTILINE);
    pcre2_code* code = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern.data()), pattern.size(), opts, &err,
                                     &off, nullptr);
    if (!code) {
        PCRE2_UCHAR msg[160];
        pcre2_get_error_message(err, msg, sizeof(msg));
        if (why)
            *why = "regex does not compile at " + std::to_string(off) + ": " + reinterpret_cast<char*>(msg);
        return nullptr;
    }
    return {code, pcre2_code_free};
}

bool regex_step(const std::string& onig, Behavior b, bool invert, std::vector<Step>& out, std::string* why) {
    const std::string rx = onig_to_pcre2(onig);
    if (rx.empty()) {
        if (why)
            *why = "regex form without a PCRE2 equivalent: " + onig;
        return false;
    }
    auto code = compile(rx, false, why);
    if (!code)
        return false;
    out.push_back({std::move(code), b, invert});
    return true;
}

bool parse_behavior(const JValue& pt, Behavior def, Behavior& b) {
    std::string s;
    if (!jobj_get_string(pt, "behavior", s)) {
        b = def;
        return true;
    }
    static const std::pair<const char*, Behavior> kNames[] = {
        {"Removed", Behavior::kRemoved},
        {"Isolated", Behavior::kIsolated},
        {"MergedWithPrevious", Behavior::kMergedWithPrevious},
        {"MergedWithNext", Behavior::kMergedWithNext},
        {"Contiguous", Behavior::kContiguous},
    };
    for (const auto& [name, v] : kNames)
        if (s == name) {
            b = v;
            return true;
        }
    return false;
}

bool json_true(const JValue* v, bool def) { return v && v->type == JType::NUMBER ? v->num_val != 0.0 : def; }

bool add_split(const JValue& pt, std::vector<Step>& out, std::string* why) {
    Behavior b;
    if (!parse_behavior(pt, Behavior::kIsolated, b)) {
        if (why)
            *why = "unknown Split behavior";
        return false;
    }
    const bool invert = json_true(jobj_find(pt, "invert"), false);
    const JValue* pat = jobj_find(pt, "pattern");
    std::string s;
    if (pat && pat->type == JType::OBJECT && jobj_get_string(*pat, "Regex", s))
        return regex_step(s, b, invert, out, why);
    if (pat && pat->type == JType::OBJECT && jobj_get_string(*pat, "String", s)) {
        auto code = compile(s, true, why);
        if (!code)
            return false;
        out.push_back({std::move(code), b, invert});
        return true;
    }
    if (why)
        *why = "Split without a Regex or String pattern";
    return false;
}

// HF char-predicate pre-tokenizers as single-codepoint regex steps (each match is one char).
bool add_char_step(const std::string& type, const JValue& pt, std::vector<Step>& out, std::string* why) {
    if (type == "Digits")
        return regex_step(R"(\p{N})",
                          json_true(jobj_find(pt, "individual_digits"), false) ? Behavior::kIsolated
                                                                               : Behavior::kContiguous,
                          false, out, why);
    if (type == "Punctuation") {
        Behavior b;
        if (!parse_behavior(pt, Behavior::kIsolated, b))
            return false;
        // char::is_ascii_punctuation || char::is_punctuation (Unicode P*)
        return regex_step(R"([\p{P}!-\/:-@\[-`{-~])", b, false, out, why);
    }
    if (type == "Whitespace")
        return regex_step(R"(\w+|[^\w\s]+)", Behavior::kRemoved, true, out, why);
    if (type == "WhitespaceSplit")
        return regex_step(R"(\s)", Behavior::kRemoved, false, out, why);
    std::string delim;
    if (type == "CharDelimiterSplit" && jobj_get_string(pt, "delimiter", delim)) {
        auto code = compile(delim, true, why);
        if (!code)
            return false;
        out.push_back({std::move(code), Behavior::kRemoved, false});
        return true;
    }
    if (why)
        *why = "pre-tokenizer type not covered: " + type;
    return false;
}

bool add_steps(const JValue& pt, std::vector<Step>& out, std::string* why, int depth) {
    std::string type;
    if (pt.type != JType::OBJECT || !jobj_get_string(pt, "type", type) || depth > 8) {
        if (why)
            *why = "malformed pre_tokenizer";
        return false;
    }
    if (type == "Sequence") {
        const JValue* list = jobj_find(pt, "pretokenizers");
        if (!list || list->type != JType::ARRAY)
            return false;
        for (const JValue& inner : list->arr)
            if (!add_steps(inner, out, why, depth + 1))
                return false;
        return true;
    }
    if (type == "Split")
        return add_split(pt, out, why);
    if (type == "ByteLevel")
        return !json_true(jobj_find(pt, "use_regex"), true) ||
               regex_step(kGpt2PretokRegex, Behavior::kIsolated, false, out, why);
    return add_char_step(type, pt, out, why);
}

struct Span {
    size_t begin, end;
    bool flag;  // find_matches: is a match; after the behavior: remove
};

size_t utf8_len_at(const std::string& s, size_t i) {
    const auto c = static_cast<unsigned char>(s[i]);
    const size_t n = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xE ? 3 : (c >> 3) == 0x1E ? 4 : 1;
    return i + n <= s.size() ? n : 1;
}

// Length of the well-formed UTF-8 char at i (Unicode Table 3-7), or minus the length of its
// ill-formed maximal subpart (>= 1 byte): the unit one U+FFFD replaces.
int utf8_char_at(const std::string& s, size_t i) {
    const auto c = static_cast<unsigned char>(s[i]);
    if (c < 0x80)
        return 1;
    int n = 0;
    unsigned lo = 0x80, hi = 0xBF;
    if (c >= 0xC2 && c <= 0xDF) {
        n = 2;
    } else if (c >= 0xE0 && c <= 0xEF) {
        n = 3;
        lo = c == 0xE0 ? 0xA0 : 0x80;
        hi = c == 0xED ? 0x9F : 0xBF;
    } else if (c >= 0xF0 && c <= 0xF4) {
        n = 4;
        lo = c == 0xF0 ? 0x90 : 0x80;
        hi = c == 0xF4 ? 0x8F : 0xBF;
    } else {
        return -1;
    }
    for (int k = 1; k < n; k++) {
        if (i + k >= s.size())
            return -k;
        const auto d = static_cast<unsigned char>(s[i + k]);
        if (d < (k == 1 ? lo : 0x80u) || d > (k == 1 ? hi : 0xBFu))
            return -k;
    }
    return n;
}

// T-4: PCRE2 refuses a subject with one ill-formed byte, which left the whole text one piece. The
// text splits into well-formed runs (regex-split as usual) and ill-formed maximal subparts, each
// its own piece: byte-level BPE still encodes the raw bytes, so decode round-trips them.
struct Utf8Run {
    size_t begin, end;
    bool well_formed;
};

std::vector<Utf8Run> utf8_runs(const std::string& s) {
    std::vector<Utf8Run> runs;
    size_t run_begin = 0, i = 0;
    while (i < s.size()) {
        if (static_cast<unsigned char>(s[i]) < 0x80) {
            i++;
            continue;
        }
        const int n = utf8_char_at(s, i);
        if (n > 0) {
            i += static_cast<size_t>(n);
            continue;
        }
        if (i > run_begin)
            runs.push_back({run_begin, i, true});
        runs.push_back({i, i + static_cast<size_t>(-n), false});
        i += static_cast<size_t>(-n);
        run_begin = i;
    }
    if (s.size() > run_begin)
        runs.push_back({run_begin, s.size(), true});
    return runs;
}

std::atomic<uint64_t> g_match_errors{0};

// Match limit grows with the piece: the fixed 10 M default cut a 10 MiB whitespace run on qwen2,
// o200k and Kimi. Backtrack heap capped at 32 MiB per match (default 20 GB).
constexpr uint64_t kMatchLimitBase = 10'000'000, kMatchStepsPerByte = 32;
constexpr uint32_t kHeapLimitKiB = 32 * 1024;

void set_limits(pcre2_match_context* mc, size_t len) {
    const uint64_t steps = std::min<uint64_t>(kMatchLimitBase + kMatchStepsPerByte * len, UINT32_MAX);
    pcre2_set_match_limit(mc, static_cast<uint32_t>(steps));
    pcre2_set_depth_limit(mc, static_cast<uint32_t>(steps));
    pcre2_set_heap_limit(mc, kHeapLimitKiB);
}

void report_match_error(int rc) {
    if (g_match_errors.fetch_add(1) > 0)
        return;
    PCRE2_UCHAR msg[160];
    pcre2_get_error_message(rc, msg, sizeof(msg));
    IMP_LOG_WARN(
        "pre-tokenizer: regex match error %d (%s): the rest of the piece is one piece, not split as HF", rc,
        reinterpret_cast<char*>(msg));
}

// pattern.rs find_matches over onig FindMatches: an empty match right after the previous match is
// skipped one char on. A matcher error (a limit) ends the scan: the rest stays one piece, counted in
// RegexPretokenizer::match_errors() and logged once per process. p is well-formed UTF-8 (split()).
void find_matches(const pcre2_code* code, pcre2_match_data* md, pcre2_match_context* mc, const std::string& p,
                  std::vector<Span>& out) {
    out.clear();
    const auto* subj = reinterpret_cast<PCRE2_SPTR>(p.data());
    size_t last_end = 0, prev = 0, last_match = 0;
    bool has_last = false;
    set_limits(mc, p.size());
    // split() validated every run (utf8_runs) and pieces end on char boundaries: no per-call UTF check
    // (per match made the 45 KB corpus quadratic, 2.3 -> 68 ms).
    const uint32_t opts = PCRE2_NO_UTF_CHECK;
    while (last_end <= p.size()) {
        const int rc = pcre2_match(code, subj, p.size(), last_end, opts, md, mc);
        if (rc < 0) {
            if (rc != PCRE2_ERROR_NOMATCH)
                report_match_error(rc);
            break;
        }
        const PCRE2_SIZE* ov = pcre2_get_ovector_pointer(md);
        const size_t s = ov[0], e = ov[1];
        if (s == e && has_last && s == last_match) {
            if (last_end >= p.size())
                break;
            last_end += utf8_len_at(p, last_end);
            continue;
        }
        last_end = e;
        last_match = e;
        has_last = true;
        if (prev != s)
            out.push_back({prev, s, false});
        out.push_back({s, e, true});
        prev = e;
    }
    if (prev != p.size())
        out.push_back({prev, p.size(), false});
}

// normalizer.rs split: the behavior turns (offsets, is_match) into (offsets, remove).
void apply_behavior(Behavior b, std::vector<Span>& m, std::vector<Span>& out) {
    out.clear();
    if (b == Behavior::kIsolated || b == Behavior::kRemoved) {
        for (Span s : m)
            out.push_back({s.begin, s.end, b == Behavior::kRemoved && s.flag});
        return;
    }
    if (b == Behavior::kMergedWithNext) {
        bool prev_match = false;
        for (size_t k = m.size(); k-- > 0;) {
            if (m[k].flag && !prev_match && !out.empty())
                out.back().begin = m[k].begin;
            else
                out.push_back({m[k].begin, m[k].end, false});
            prev_match = m[k].flag;
        }
        std::reverse(out.begin(), out.end());
        return;
    }
    bool prev_match = false;  // kMergedWithPrevious, kContiguous
    for (Span s : m) {
        const bool merge = b == Behavior::kContiguous ? s.flag == prev_match : s.flag && !prev_match;
        if (merge && !out.empty())
            out.back().end = s.end;
        else
            out.push_back({s.begin, s.end, false});
        prev_match = s.flag;
    }
}

}  // namespace

// tokenizer.json Split regex of the HF source each GGUF name stands for; any other name keeps the
// GPT-2 ByteLevel regex, the fallback before the table existed.
std::vector<std::string> gguf_pre_regexes(const std::string& name) {
    static const char* const kLlama3 =
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    static const char* const kQwen2 =
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    static const char* const kQwen35 =
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    static const char* const kO200k =
        R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    static const char* const kNemotron =
        R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    static const std::pair<const char*, const char*> kNames[] = {
        {"llama3", kLlama3}, {"llama-v3", kLlama3},        {"llama-bpe", kLlama3}, {"cl100k", kLlama3},
        {"qwen2", kQwen2},   {"deepseek-r1-qwen", kQwen2}, {"qwen35", kQwen35},    {"o200k", kO200k},
        {"gpt-4o", kO200k},  {"nemotron", kNemotron},      {"tekken", kNemotron},
    };
    for (const auto& [n, rx] : kNames)
        if (name == n)
            return {rx};
    return {kGpt2PretokRegex};
}

RegexPretokenizer::RegexPretokenizer() = default;
RegexPretokenizer::~RegexPretokenizer() = default;

size_t RegexPretokenizer::n_steps() const { return steps_.size(); }

uint64_t RegexPretokenizer::match_errors() { return g_match_errors.load(); }

std::shared_ptr<const RegexPretokenizer> RegexPretokenizer::from_json(const JValue& pre_tok,
                                                                      std::string* why) {
    auto pt = std::make_shared<RegexPretokenizer>();
    if (!add_steps(pre_tok, pt->steps_, why, 0))
        return nullptr;
    return pt;
}

std::shared_ptr<const RegexPretokenizer> RegexPretokenizer::from_regexes(
    const std::vector<std::string>& regexes, std::string* why) {
    auto pt = std::make_shared<RegexPretokenizer>();
    for (const auto& rx : regexes)
        if (!regex_step(rx, Behavior::kIsolated, false, pt->steps_, why))
            return nullptr;
    return regexes.empty() ? nullptr : pt;
}

std::vector<std::string> RegexPretokenizer::split(const std::string& text) const {
    std::vector<std::string> out, pieces, next;
    if (text.empty())
        return out;
    std::unique_ptr<pcre2_match_data, void (*)(pcre2_match_data*)> md(pcre2_match_data_create(1, nullptr),
                                                                      pcre2_match_data_free);
    std::unique_ptr<pcre2_match_context, void (*)(pcre2_match_context*)> mc(pcre2_match_context_create(
                                                                                nullptr),
                                                                            pcre2_match_context_free);
    std::vector<Span> matches, spans;
    for (const Utf8Run& run : utf8_runs(text)) {
        pieces.assign(1, text.substr(run.begin, run.end - run.begin));
        for (size_t k = 0; run.well_formed && k < steps_.size(); k++) {
            const Step& st = steps_[k];
            next.clear();
            for (const std::string& p : pieces) {
                find_matches(st.code.get(), md.get(), mc.get(), p, matches);
                if (st.invert)
                    for (Span& s : matches)
                        s.flag = !s.flag;
                apply_behavior(st.behavior, matches, spans);
                for (const Span& s : spans)
                    if (!s.flag && s.end > s.begin)
                        next.push_back(p.substr(s.begin, s.end - s.begin));
            }
            pieces.swap(next);
        }
        if (out.empty())
            out.swap(pieces);
        else
            out.insert(out.end(), std::make_move_iterator(pieces.begin()),
                       std::make_move_iterator(pieces.end()));
    }
    return out;
}

}  // namespace imp
