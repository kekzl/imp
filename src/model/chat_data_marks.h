#pragma once
// Message data inside a chat-template render. A tokenizer whose reference encoder tokenizes data
// with allow_special=false (Qwen4: encoding_qwen4.py) must never turn message text into a control
// token. The render brackets data with marks (0xFF + one byte: never valid UTF-8, request bodies are
// validated UTF-8); tokenize_rendered then encodes it without special-token matching.
//   SEG    message content, reasoning, tojson output: its own BPE run (a reference data segment)
//   INLINE tool-call name / argument values: no special tokens, BPE continues across the edges
//          (the reference tool-call body is one data segment around them)

#include "model/jinja.h"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace imp {

inline constexpr char kDataMark = '\xFF';

std::string mark_seg(std::string_view s);
std::string mark_inline(std::string_view s);
// Content with media placeholders ("<|vision_start|><|image_pad|><|vision_end|>", the server's
// inserted blocks) left outside the marks, as the reference renders media parts as scaffolding.
std::string mark_content(std::string_view s);
// tool_calls[].function.name and argument keys / string values marked INLINE, in place.
void mark_tool_calls(jinja::Value& tool_calls);

std::string strip_data_marks(std::string_view s);
// Prefix of a marked render holding its first clean_len mark-free bytes, an open mark closed.
std::string cut_marked(std::string_view s, size_t clean_len);

struct MarkedPiece {
    enum class Kind { SCAFFOLD, INLINE, SEG };
    Kind kind;
    size_t begin, end;  // byte range in the mark-free text
};
// Pieces over strip_data_marks(s); nullopt when marks nest or do not balance.
[[nodiscard]] std::optional<std::vector<MarkedPiece>> parse_data_marks(std::string_view s);

// While alive on this thread, the Jinja tojson filter marks its output SEG.
class DataMarkScope {
public:
    explicit DataMarkScope(bool on);
    ~DataMarkScope();
    DataMarkScope(const DataMarkScope&) = delete;
    DataMarkScope& operator=(const DataMarkScope&) = delete;
    [[nodiscard]] static bool active();

private:
    bool prev_;
};

}  // namespace imp
