#pragma once
// Tokenizer-internal: the added-token pre-split shared by the encode paths (tokenizer.cpp) and the
// plain-data encoders (tokenizer_special.cpp).

#include "model/special_match.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace imp {

// Either {.special_id=-1, .text=..} (BPE this) or {.special_id=N, .text=""} (emit N directly).
struct PieceChunk {
    std::string text;
    int32_t special_id = -1;
};

// Inside a PlainTextScope this thread's split returns the text whole: encode_mixed runs plain data
// through encode_gpt2 without special matching.
class PlainTextScope {
public:
    PlainTextScope();
    ~PlainTextScope();
    PlainTextScope(const PlainTextScope&) = delete;
    PlainTextScope& operator=(const PlainTextScope&) = delete;

private:
    bool prev_;
};

// Split text on cached special pieces (longest match), honouring lstrip/rstrip flags. Empty text
// chunks are dropped.
std::vector<PieceChunk> split_on_special(const std::string& text, const SpecialMatcher& matcher,
                                         const std::vector<std::pair<std::string, int32_t>>& specials,
                                         const std::vector<uint8_t>& strip);

}  // namespace imp
