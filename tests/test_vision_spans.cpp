// Image token runs and the Gemma-4 bidirectional image mask (model/vision_spans.h). Oracle: HF
// transformers 5.25.1 create_masks_for_vision_model on the 14-token row below, sliding_window 4 and 3
// (eager masks printed by a CPU container run, B-175).

#include "model/vision_spans.h"

#include <gtest/gtest.h>

#include <array>
#include <string>
#include <vector>

namespace imp {
namespace {

constexpr int32_t kImg = 258880, kBoi = 255999, kEoi = 258882;
// <bos> x <boi> img img img <eoi> x <boi> img img <eoi> x x; HF block_sequence_ids
// [-1, -1, -1, 0, 0, 0, -1, -1, -1, 1, 1, -1, -1, -1].
const std::vector<int32_t> kRow = {2, 7, kBoi, kImg, kImg, kImg, kEoi, 9, kBoi, kImg, kImg, kEoi, 5, 6};
constexpr int kN = 14;

// HF sliding_attention mask rows (1 = attend), query row q, key column kv.
// clang-format off: one mask row per line
constexpr std::array<const char*, kN> kHfSlidingW4 = {
    "10000000000000",
    "11000000000000",
    "11100000000000",
    "11111100000000",
    "01111100000000",
    "00111100000000",
    "00011110000000",
    "00001111000000",
    "00000111100000",
    "00000011111000",
    "00000001111000",
    "00000000111100",
    "00000000011110",
    "00000000001111",
};
constexpr std::array<const char*, kN> kHfSlidingW3 = {
    "10000000000000",
    "11000000000000",
    "11100000000000",
    "01111100000000",
    "00111100000000",
    "00011100000000",
    "00001110000000",
    "00000111000000",
    "00000011100000",
    "00000001111000",
    "00000000111000",
    "00000000011100",
    "00000000001110",
    "00000000000111",
};
// clang-format on

const std::array<const char*, kN>& hf_sliding(int window) {
    return window == 4 ? kHfSlidingW4 : kHfSlidingW3;
}

TEST(VisionSpans, RunsAreHfBlockGroups) {
    const std::vector<TokenSpan> runs = token_runs(kRow, kImg);
    ASSERT_EQ(runs.size(), 2u);
    EXPECT_EQ(runs[0], (TokenSpan{3, 6}));
    EXPECT_EQ(runs[1], (TokenSpan{9, 11}));
    EXPECT_TRUE(token_runs(std::vector<int32_t>{1, 2, 3}, kImg).empty());
    // Adjacent pictures without boi / eoi between them are one HF group, so one run.
    EXPECT_EQ(token_runs(std::vector<int32_t>{kImg, kImg, 1, kImg}, kImg),
              (std::vector<TokenSpan>{{0, 2}, {3, 4}}));
}

TEST(VisionSpans, SlidingMaskMatchesHf) {
    const std::vector<TokenSpan> runs = token_runs(kRow, kImg);
    for (int w : {4, 3})
        for (int q = 0; q < kN; ++q)
            for (int kv = 0; kv < kN; ++kv)
                EXPECT_EQ(vision_sliding_allows(q, kv, w, runs), hf_sliding(w)[q][kv] == '1')
                    << "window " << w << " q " << q << " kv " << kv;
}

// What the GPU computes for prompt row q of a sliding layer, with K rows at their prompt positions
// (single-shot prefill, or a later chunk over the gathered past): the causal FA2 pass, then the
// re-run rows over the non-causal kernel (attention_fmha_sm120.cu: masked when col >= seq_kv or
// gq - col >= window).
bool kernel_allows(int q, int kv, int window, int chunk_end, const std::vector<BidirRerun>& reruns, int pos) {
    for (const BidirRerun& r : reruns)
        if (q - pos >= r.q_begin && q - pos < r.q_end) {
            const int gq = r.q_offset + (q - pos - r.q_begin);
            return kv < r.kv_end && gq - kv < window;
        }
    return kv <= q && kv < chunk_end && q - kv < window;
}

// Every two-chunk split of the row: span_safe_chunk_len moves the cut out of an image, the re-runs
// of each chunk then give HF's mask on every row of that chunk.
TEST(VisionSpans, ChunkedRerunsMatchHf) {
    const std::vector<TokenSpan> runs = token_runs(kRow, kImg);
    for (int w : {4, 3}) {
        for (int cut = 1; cut < kN; ++cut) {
            const int first = span_safe_chunk_len(0, cut, runs);
            ASSERT_GT(first, 0);
            for (int pos : {0, first}) {
                const int n = pos == 0 ? first : kN - first;
                if (n <= 0)
                    continue;
                const auto reruns = vision_bidir_reruns(runs, pos, n, /*kv_base=*/pos);
                ASSERT_TRUE(reruns) << reruns.error();
                for (int q = pos; q < pos + n; ++q)
                    for (int kv = 0; kv < kN; ++kv)
                        EXPECT_EQ(kernel_allows(q, kv, w, pos + n, *reruns, pos), hf_sliding(w)[q][kv] == '1')
                            << "window " << w << " cut " << cut << " -> " << first << " q " << q << " kv "
                            << kv;
            }
        }
    }
}

// A prefix-cache hit that ends inside a picture: the cached rows were computed with the whole
// picture, the chunk re-runs only its own rows of it, over the restored keys.
TEST(VisionSpans, RestoredPrefixInsideAPicture) {
    const std::vector<TokenSpan> runs = token_runs(kRow, kImg);
    for (int start : {4, 5, 10}) {
        const auto reruns = vision_bidir_reruns(runs, start, kN - start, /*kv_base=*/start);
        ASSERT_TRUE(reruns);
        for (int q = start; q < kN; ++q)
            for (int kv = 0; kv < kN; ++kv)
                EXPECT_EQ(kernel_allows(q, kv, 4, kN, *reruns, start), kHfSlidingW4[q][kv] == '1')
                    << "start " << start << " q " << q << " kv " << kv;
    }
    // Chunk at 4 over a 4-row gathered past: rows 4..5 of picture [3, 6) re-run, K rows [0, 6).
    EXPECT_EQ(*vision_bidir_reruns(runs, 4, 10, 4), (std::vector<BidirRerun>{{0, 2, 6, 4}, {5, 7, 11, 9}}));
}

TEST(VisionSpans, ChunkEndLeavesPictures) {
    const std::vector<TokenSpan> runs = {{10, 290}, {300, 580}};
    EXPECT_EQ(span_safe_chunk_len(0, 256, runs), 10);     // back to the picture start
    EXPECT_EQ(span_safe_chunk_len(10, 256, runs), 280);   // starts on it: on to its end
    EXPECT_EQ(span_safe_chunk_len(150, 100, runs), 140);  // restored prefix inside it: on to its end
    EXPECT_EQ(span_safe_chunk_len(0, 290, runs), 290);    // ends on the boundary: unchanged
    EXPECT_EQ(span_safe_chunk_len(0, 295, runs), 295);    // between pictures: unchanged
    EXPECT_EQ(span_safe_chunk_len(290, 100, runs), 10);   // next picture starts inside: back to it
    EXPECT_EQ(span_safe_chunk_len(0, 1000, {}), 1000);
}

// #2152: a chunk under kMinPromptChunkRows (33) takes decode kernels. The lp probe's 284-token
// prompt (picture [5, 271)) at chunk 280 (keep_prompt_tail: 251) prefilled [0, 5) + [5, 284): logprob of
// "5" -6.696 -> -13.786. With the cap raised to 352 the prompt stays one chunk.
TEST(VisionSpans, ChunkEndKeepsMinRowsBothSides) {
    const std::vector<TokenSpan> probe = {{5, 271}};
    const auto lim = [](int total, int cap) {
        return ChunkLimits{.total = total, .cap = cap, .min_rows = 33};
    };
    EXPECT_EQ(span_safe_chunk_len(0, 251, probe, lim(284, 352)), 284);  // 5 before, 13 after: whole prompt
    EXPECT_EQ(span_safe_chunk_len(0, 251, probe, lim(284, 280)), 5);    // cap too small: picture-safe only
    EXPECT_EQ(span_safe_chunk_len(0, 251, probe, lim(400, 352)), 271);  // tail 129: on to the picture end
    const std::vector<TokenSpan> late = {{150, 416}};
    EXPECT_EQ(span_safe_chunk_len(0, 352, late, lim(430, 352)), 150);    // 150 rows before: back to its start
    EXPECT_EQ(span_safe_chunk_len(150, 280, late, lim(430, 352)), 280);  // rest of the prompt: unchanged
    EXPECT_EQ(span_safe_chunk_len(200, 100, late, lim(430, 100)), -1);   // restored prefix inside, cap short
}

TEST(VisionSpans, RefusesAPictureSplitByTheChunkEnd) {
    const std::vector<TokenSpan> runs = {{10, 290}};
    EXPECT_FALSE(vision_bidir_reruns(runs, 0, 256, 0));
    EXPECT_TRUE(vision_bidir_reruns(runs, 0, 290, 0));
    EXPECT_TRUE(vision_bidir_reruns(runs, 290, 64, 290)->empty());  // picture entirely in the past
}

}  // namespace
}  // namespace imp
