#pragma once
// Longest added-token piece at a text position, over a byte trie built once per tokenizer:
// O(longest piece) per position for any piece count. The first-byte bucket it replaces memcmp'd
// every piece sharing the byte (Nemotron-3-Nano, 993 of 1000 start with '<').

#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace imp {

class SpecialMatcher {
public:
    SpecialMatcher() = default;
    // Pieces in priority order: of two equal strings the first wins. Empty pieces never match.
    explicit SpecialMatcher(const std::vector<std::pair<std::string, int32_t>>& pieces);

    // Index into the pieces of the longest one starting at text[pos], -1 for none.
    int match(std::string_view text, size_t pos) const {
        const uint32_t n = pos < text.size() ? root_[static_cast<uint8_t>(text[pos])] : 0;
        return n == 0 ? -1 : walk(n, text, pos + 1);
    }

private:
    int walk(uint32_t n, std::string_view text, size_t k) const;
    struct Node {
        std::vector<std::pair<uint8_t, uint32_t>> next;  // sorted by byte
        int32_t piece = -1;
    };
    std::array<uint32_t, 256> root_{};  // 0 = no piece starts with the byte
    std::vector<Node> nodes_;           // nodes_[0] unused
};

}  // namespace imp
