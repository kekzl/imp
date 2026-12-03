#include "model/vision_spans.h"

#include <algorithm>

namespace imp {

std::vector<TokenSpan> token_runs(std::span<const int32_t> tokens, int32_t id) {
    std::vector<TokenSpan> runs;
    const int n = static_cast<int>(tokens.size());
    for (int i = 0; i < n; ++i) {
        if (tokens[static_cast<size_t>(i)] != id)
            continue;
        if (!runs.empty() && runs.back().end == i)
            runs.back().end = i + 1;
        else
            runs.push_back({i, i + 1});
    }
    return runs;
}

bool vision_sliding_allows(int q, int kv, int window, std::span<const TokenSpan> spans) {
    if (kv <= q - window)
        return false;
    if (kv <= q)
        return true;
    return std::any_of(spans.begin(), spans.end(), [&](const TokenSpan& s) {
        return q >= s.begin && q < s.end && kv >= s.begin && kv < s.end;
    });
}

int span_safe_chunk_len(int offset, int chunk_len, std::span<const TokenSpan> spans) {
    const int end = offset + chunk_len;
    for (const TokenSpan& s : spans)
        if (s.begin < end && end < s.end)
            return (s.begin > offset ? s.begin : s.end) - offset;
    return chunk_len;
}

std::expected<std::vector<BidirRerun>, std::string> vision_bidir_reruns(std::span<const TokenSpan> spans,
                                                                        int pos, int n, int kv_base) {
    std::vector<BidirRerun> out;
    const int end = pos + n;
    for (const TokenSpan& s : spans) {
        if (s.end <= pos || s.begin >= end)
            continue;
        if (s.end > end)
            return std::unexpected("image tokens [" + std::to_string(s.begin) + ", " + std::to_string(s.end) +
                                   ") run past the prefill chunk ending at " + std::to_string(end));
        const int qb = std::max(s.begin, pos) - pos;
        out.push_back({qb, s.end - pos, kv_base + (s.end - pos), kv_base + qb});
    }
    return out;
}

}  // namespace imp
