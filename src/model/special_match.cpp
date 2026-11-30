#include "model/special_match.h"

#include <algorithm>

namespace imp {

namespace {
bool byte_less(const std::pair<uint8_t, uint32_t>& e, uint8_t b) { return e.first < b; }
}  // namespace

SpecialMatcher::SpecialMatcher(const std::vector<std::pair<std::string, int32_t>>& pieces) {
    nodes_.resize(1);
    for (size_t s = 0; s < pieces.size(); ++s) {
        const std::string& p = pieces[s].first;
        if (p.empty())
            continue;
        uint32_t* slot = &root_[static_cast<uint8_t>(p[0])];
        for (size_t k = 0;; ++k) {
            uint32_t n = *slot;
            if (n == 0) {
                n = *slot = static_cast<uint32_t>(nodes_.size());
                nodes_.emplace_back();  // `slot` is not read again after this
            }
            if (k + 1 == p.size()) {
                if (nodes_[n].piece < 0)
                    nodes_[n].piece = static_cast<int32_t>(s);
                break;
            }
            const auto b = static_cast<uint8_t>(p[k + 1]);
            auto& next = nodes_[n].next;
            auto it = std::lower_bound(next.begin(), next.end(), b, byte_less);
            if (it == next.end() || it->first != b)
                it = next.insert(it, {b, 0});
            slot = &it->second;
        }
    }
}

int SpecialMatcher::walk(uint32_t n, std::string_view text, size_t k) const {
    int best = -1;
    for (; n != 0; ++k) {
        if (nodes_[n].piece >= 0)
            best = nodes_[n].piece;
        if (k >= text.size())
            break;
        const auto b = static_cast<uint8_t>(text[k]);
        const auto& next = nodes_[n].next;
        auto it = std::lower_bound(next.begin(), next.end(), b, byte_less);
        n = it != next.end() && it->first == b ? it->second : 0;
    }
    return best;
}

}  // namespace imp
