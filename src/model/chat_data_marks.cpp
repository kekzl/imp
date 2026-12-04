#include "model/chat_data_marks.h"

#include <array>
#include <memory>
#include <utility>

namespace imp {

namespace {

constexpr char kSegOpen = 'S', kSegClose = 's', kInlineOpen = 'I', kInlineClose = 'i';

thread_local bool t_marks_active = false;

std::string wrap(std::string_view s, char open, char close) {
    // Empty stays empty: templates test truthiness. A stray 0xFF (invalid UTF-8) is left unmarked.
    if (s.empty() || s.contains(kDataMark))
        return std::string(s);
    std::string out;
    out.reserve(s.size() + 4);
    out += kDataMark;
    out += open;
    out += s;
    out += kDataMark;
    out += close;
    return out;
}

jinja::Value marked_inline(const jinja::Value& v) {
    return v.is_string() ? jinja::Value(mark_inline(v.as_string())) : v;
}

void mark_call(jinja::Value& holder) {
    if (!holder.is_object())
        return;
    const jinja::Value name = holder.get(std::string("name"));
    if (name.is_string())
        holder.set("name", marked_inline(name));
    jinja::Value args = holder.get(std::string("arguments"));
    if (!args.is_object())
        return;  // a JSON-string arguments field stays as sent: templates test it for emptiness
    auto marked = std::make_shared<jinja::ObjectMap>();
    for (const auto& [k, v] : *args.as_object())
        marked->emplace(mark_inline(k), marked_inline(v));
    holder.set("arguments", jinja::Value(std::move(marked)));
}

}  // namespace

std::string mark_seg(std::string_view s) { return wrap(s, kSegOpen, kSegClose); }
std::string mark_inline(std::string_view s) { return wrap(s, kInlineOpen, kInlineClose); }

std::string mark_content(std::string_view s) {
    static constexpr std::array<std::string_view, 2> kMedia = {"<|vision_start|><|image_pad|><|vision_end|>",
                                                               "<|vision_start|><|video_pad|><|vision_end|>"};
    std::string out;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t next = s.size();
        std::string_view hit;
        for (std::string_view m : kMedia)
            if (const size_t at = s.find(m, pos); at < next) {
                next = at;
                hit = m;
            }
        out += mark_seg(s.substr(pos, next - pos));
        out += hit;
        pos = next + hit.size();
    }
    return out;
}

void mark_tool_calls(jinja::Value& tool_calls) {
    if (!tool_calls.is_array())
        return;
    jinja::Value::Array calls = tool_calls.as_array();
    for (jinja::Value& tc : calls) {
        if (!tc.is_object())
            continue;
        jinja::Value fn = tc.get(std::string("function"));
        if (fn.is_object())
            mark_call(fn);  // shares the ObjectMap with tc
        else
            mark_call(tc);
    }
    tool_calls = jinja::Value(std::move(calls));
}

std::string strip_data_marks(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == kDataMark && i + 1 < s.size())
            i++;
        else
            out += s[i];
    }
    return out;
}

std::string cut_marked(std::string_view s, size_t clean_len) {
    std::string out;
    size_t n = 0;
    char open = 0;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == kDataMark && i + 1 < s.size()) {
            const char m = s[i + 1];
            const bool opens = m == kSegOpen || m == kInlineOpen;
            if (n == clean_len && opens)
                break;
            out.append(s.substr(i, 2));
            open = opens ? m : 0;
            i++;
            continue;
        }
        if (n == clean_len)
            break;
        out += s[i];
        n++;
    }
    if (open != 0) {
        out += kDataMark;
        out += open == kSegOpen ? kSegClose : kInlineClose;
    }
    return out;
}

std::optional<std::vector<MarkedPiece>> parse_data_marks(std::string_view s) {
    std::vector<MarkedPiece> out;
    MarkedPiece::Kind kind = MarkedPiece::Kind::SCAFFOLD;
    size_t clean = 0, begin = 0;
    auto close_piece = [&] {
        if (clean > begin)
            out.push_back({kind, begin, clean});
        begin = clean;
    };
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] != kDataMark) {
            clean++;
            continue;
        }
        if (i + 1 >= s.size())
            return std::nullopt;
        const char m = s[++i];
        const bool scaffold = kind == MarkedPiece::Kind::SCAFFOLD;
        if ((m == kSegOpen || m == kInlineOpen) && scaffold) {
            close_piece();
            kind = m == kSegOpen ? MarkedPiece::Kind::SEG : MarkedPiece::Kind::INLINE;
        } else if ((m == kSegClose && kind == MarkedPiece::Kind::SEG) ||
                   (m == kInlineClose && kind == MarkedPiece::Kind::INLINE)) {
            close_piece();
            kind = MarkedPiece::Kind::SCAFFOLD;
        } else {
            return std::nullopt;
        }
    }
    if (kind != MarkedPiece::Kind::SCAFFOLD)
        return std::nullopt;
    close_piece();
    return out;
}

DataMarkScope::DataMarkScope(bool on) : prev_(t_marks_active) { t_marks_active = on; }
DataMarkScope::~DataMarkScope() { t_marks_active = prev_; }
bool DataMarkScope::active() { return t_marks_active; }

}  // namespace imp
