// Prefill pacing under decode: how many prompt rows one engine step may
// prefill while other sequences decode.
//
// runtime.prefill_chunk_decode_cap bounds one chunk so a decoder's
// inter-token gap stays bounded during concurrent ingest (#1643). It counts
// only whether anyone decodes, not how many wait, so a waiting burst can
// starve behind its own first finishers.
// The fairness weight W scales the cap by W x waiting / decoding once that
// ratio exceeds 1, clamped to the full chunk. W = 1 is symmetric, W = 4
// (kPrefillCapFairness) relaxes once under a quarter of the wave still waits,
// W = 0 disables scaling.
//
// CUDA-free and RuntimeConfig-free so the CPU lane can pin the table.
#pragma once

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace imp {

// Sweep W 1/2/4 (#1951), Qwen3-14B-NVFP4 32 x 982-token burst: W=4 aggregate +1.9..+2.5 % over
// W=1, TTFT p90 1600 -> 1456 ms; the 31-stream protection scenario is identical on every arm.
inline constexpr int kPrefillCapFairness = 4;

// Row cap for this step's prefill, 0 = uncapped. `decode_cap` is the
// configured cap, `full_chunk` the resolved chunk size (executor max,
// block-rounded), `n_waiting` the requests in prefill this step, `n_decoding`
// the requests in the decode batch, `weight` the fairness weight W.
inline int paced_prefill_cap(int decode_cap, int full_chunk, int n_waiting, int n_decoding, int weight) {
    if (decode_cap <= 0 || n_decoding <= 0)
        return 0;
    const long long weighted = static_cast<long long>(std::max(weight, 0)) * n_waiting;
    if (weighted <= n_decoding)
        return decode_cap;
    const long long scaled = static_cast<long long>(decode_cap) * weighted / n_decoding;
    const long long ceiling = std::max(full_chunk, decode_cap);
    return static_cast<int>(std::min(scaled, ceiling));
}

// Service order of one prefill step, as indices into `ids` (the batch, admission-then-continuing, not by id):
// the prompt the last step left partly prefilled, then ids ascending from the first past the last served,
// wrapping. Walking the batch from the first id past the last served put a newly admitted prompt ahead of
// older waiters (Qwen4-35B-A3B, 8 x 4k prompts: two of a wave waited for five later arrivals, TTFT 1175 ms).
inline std::vector<size_t> prefill_service_order(const std::vector<int>& ids, int resume_id, int last_id) {
    std::vector<size_t> order(ids.size());
    for (size_t i = 0; i < order.size(); i++)
        order[i] = i;
    auto key = [&](size_t i) {
        const int id = ids[i];
        return std::pair<int, int>{id == resume_id ? 0 : (id > last_id ? 1 : 2), id};
    };
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return key(a) < key(b); });
    return order;
}

// A ragged forward that already finishes a prompt takes no further member once it holds this many rows:
// each packed row delays that first token. Qwen4-35B-A3B-NVFP4, 8 streams x 4k prompts: two prompts in one
// 8192-row forward (261 ms) gave both first tokens at once; one per 3818-4096-row forward takes 125-140 ms.
inline constexpr int kFirstTokenForwardRows = 2048;
[[nodiscard]] inline bool first_token_forward_full(int rows_taken, bool finishes_prompt) {
    return finishes_prompt && rows_taken >= kFirstTokenForwardRows;
}

}  // namespace imp
