#pragma once

// Image token runs of a prompt and HF Gemma-4 `use_bidirectional_attention: "vision"` on them
// (transformers 5.25.1 modeling_gemma4.py create_masks_for_vision_model): on sliding-window layers
// the tokens of one run attend to each other both ways; global layers and all other tokens stay
// causal. imp runs the causal kernels, then re-runs the image rows of each sliding layer without
// the causal bound (exec/attention/vision_bidir_rerun.h).

#include <cstdint>
#include <expected>
#include <span>
#include <string>
#include <vector>

namespace imp {

struct TokenSpan {
    int begin = 0;  // prompt positions [begin, end)
    int end = 0;
    friend bool operator==(const TokenSpan&, const TokenSpan&) = default;
};

// Maximal runs of `id` in prompt order: one HF block group per run (get_block_sequence_ids_for_mask,
// modeling_gemma4.py:2207). boi / eoi stay outside the run, as HF marks only the soft token.
std::vector<TokenSpan> token_runs(std::span<const int32_t> tokens, int32_t id);

// HF sliding-layer mask: kv > q - window AND (kv <= q OR q, kv in one span).
[[nodiscard]] bool vision_sliding_allows(int q, int kv, int window, std::span<const TokenSpan> spans);

// Length of the prefill chunk [offset, offset + chunk_len) moved so it does not end inside a span:
// a split span's first rows would miss the span's later keys. Back to the span start when that
// leaves rows in the chunk, else on to the span end (the caller checks its chunk capacity).
int span_safe_chunk_len(int offset, int chunk_len, std::span<const TokenSpan> spans);

// One non-causal attention re-run inside a prefill chunk: query rows [q_begin, q_end) of the chunk
// against K/V rows [0, kv_end), kernel q_offset = the K row of query row q_begin.
struct BidirRerun {
    int q_begin = 0;
    int q_end = 0;
    int kv_end = 0;
    int q_offset = 0;
    friend bool operator==(const BidirRerun&, const BidirRerun&) = default;
};

// Re-runs for the chunk of `n` rows at prompt position `pos` whose row 0 is K row `kv_base` (0 for a
// single-shot prefill, the gathered past length for a later chunk). A span that began in an earlier
// chunk or a restored prefix re-runs only its rows in this chunk. Refuses a span that ends past the
// chunk (span_safe_chunk_len was not applied).
[[nodiscard]] std::expected<std::vector<BidirRerun>, std::string> vision_bidir_reruns(
    std::span<const TokenSpan> spans, int pos, int n, int kv_base);

}  // namespace imp
