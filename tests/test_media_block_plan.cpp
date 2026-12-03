// B-176: Gemma-4 pictures and audio clips in one request share one embedding buffer, row k = the
// k-th placeholder of either id in prompt order. The planner, the chunk offset over both ids and the
// PLE table id must agree on that order; a count mismatch fails the request instead of shifting rows.

#include "compute/gemma_pli.h"
#include "model/image_placeholders.h"
#include "model/media_block_plan.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

using imp::image_tokens_before;
using imp::MediaBlock;
using imp::plan_media_blocks;
using imp::pli_table_id;

namespace {

constexpr int32_t kImg = 258880;
constexpr int32_t kAud = 258881;
constexpr int32_t kBoi = 255999, kEoi = 258882, kBoa = 256000, kEoa = 258883;

// <bos> <turn> user \n, <boi> img x n_img <eoi> per picture, \n, <boa> aud x rows <eoa> per clip, text.
std::vector<int32_t> mmproj_render(int n_images, int per_image, const std::vector<int>& clips) {
    std::vector<int32_t> t{2, 105, 2364, 107};
    for (int i = 0; i < n_images; ++i) {
        if (i > 0)
            t.push_back(107);
        t.push_back(kBoi);
        t.insert(t.end(), static_cast<size_t>(per_image), kImg);
        t.push_back(kEoi);
    }
    t.push_back(107);
    for (const int r : clips) {
        t.push_back(kBoa);
        t.insert(t.end(), static_cast<size_t>(r), kAud);
        t.push_back(kEoa);
    }
    t.insert(t.end(), {3689, 563, 506, 106, 107});
    return t;
}

void expect_block(const MediaBlock& b, MediaBlock::Kind kind, int index, int row, int rows) {
    EXPECT_EQ(b.kind, kind);
    EXPECT_EQ(b.index, index);
    EXPECT_EQ(b.row, row);
    EXPECT_EQ(b.rows, rows);
}

// n pictures of `rows` placeholders each.
std::vector<int> pics(int n, int rows) { return std::vector<int>(static_cast<size_t>(n), rows); }

}  // namespace

TEST(MediaBlockPlan, PicturesThenClipsInPromptOrder) {
    const std::vector<int> clips{5, 3};
    const auto tokens = mmproj_render(2, 4, clips);
    const auto plan = plan_media_blocks(tokens, kImg, pics(2, 4), kAud, clips);
    ASSERT_TRUE(plan) << plan.error();
    ASSERT_EQ(plan->size(), 4u);
    expect_block((*plan)[0], MediaBlock::Kind::Image, 0, 0, 4);
    expect_block((*plan)[1], MediaBlock::Kind::Image, 1, 4, 4);
    expect_block((*plan)[2], MediaBlock::Kind::Audio, 0, 8, 5);
    expect_block((*plan)[3], MediaBlock::Kind::Audio, 1, 13, 3);
}

// A clip ahead of a picture: rows follow the prompt, not the kind.
TEST(MediaBlockPlan, InterleavedKindsKeepPromptOrder) {
    const std::vector<int32_t> tokens{1, kAud, kAud, 7, kImg, kImg, kImg, 8, kAud, 9, kImg, kImg, kImg};
    const std::vector<int> clips{2, 1};
    const auto plan = plan_media_blocks(tokens, kImg, pics(2, 3), kAud, clips);
    ASSERT_TRUE(plan) << plan.error();
    ASSERT_EQ(plan->size(), 4u);
    expect_block((*plan)[0], MediaBlock::Kind::Audio, 0, 0, 2);
    expect_block((*plan)[1], MediaBlock::Kind::Image, 0, 2, 3);
    expect_block((*plan)[2], MediaBlock::Kind::Audio, 1, 5, 1);
    expect_block((*plan)[3], MediaBlock::Kind::Image, 1, 6, 3);
}

// Back-to-back runs of one kind split by the per-part row count, not by run boundaries.
TEST(MediaBlockPlan, AdjacentPicturesSplitByRowCount) {
    const std::vector<int32_t> tokens{kImg, kImg, kImg, kImg, kAud, kAud, kAud};
    const std::vector<int> clips{1, 2};
    const auto plan = plan_media_blocks(tokens, kImg, pics(2, 2), kAud, clips);
    ASSERT_TRUE(plan) << plan.error();
    ASSERT_EQ(plan->size(), 4u);
    expect_block((*plan)[1], MediaBlock::Kind::Image, 1, 2, 2);
    expect_block((*plan)[2], MediaBlock::Kind::Audio, 0, 4, 1);
    expect_block((*plan)[3], MediaBlock::Kind::Audio, 1, 5, 2);
}

// B-175: a wide picture (3 rows) and a tall one (5 rows) next to a clip, each its own count; the
// fixed-count split would cut the second picture after 3 rows.
TEST(MediaBlockPlan, PicturesKeepTheirOwnRowCounts) {
    const std::vector<int32_t> tokens{1, kImg, kImg, kImg, 7, kAud, kAud, 8, kImg, kImg, kImg, kImg, kImg};
    const std::vector<int> clips{2};
    const std::vector<int> rows{3, 5};
    const auto plan = plan_media_blocks(tokens, kImg, rows, kAud, clips);
    ASSERT_TRUE(plan) << plan.error();
    ASSERT_EQ(plan->size(), 3u);
    expect_block((*plan)[0], MediaBlock::Kind::Image, 0, 0, 3);
    expect_block((*plan)[1], MediaBlock::Kind::Audio, 0, 3, 2);
    expect_block((*plan)[2], MediaBlock::Kind::Image, 1, 5, 5);
    EXPECT_FALSE(plan_media_blocks(tokens, kImg, std::vector<int>{5, 3}, kAud, clips))
        << "counts in the wrong order cut the first picture with the clip";
}

TEST(MediaBlockPlan, RefusesCountMismatches) {
    const std::vector<int> clips{5};
    auto tokens = mmproj_render(1, 4, clips);
    EXPECT_FALSE(plan_media_blocks(tokens, kImg, pics(2, 4), kAud, clips))
        << "one picture rendered, two sent";
    EXPECT_FALSE(plan_media_blocks(tokens, kImg, pics(1, 4), kAud, std::vector<int>{6}))
        << "clip rows differ";
    EXPECT_FALSE(plan_media_blocks(tokens, kImg, pics(1, 4), kAud, std::vector<int>{5, 1}))
        << "a clip has no run";
    tokens.push_back(kAud);  // a literal audio placeholder typed into the text
    const auto typed = plan_media_blocks(tokens, kImg, pics(1, 4), kAud, clips);
    ASSERT_FALSE(typed);
    EXPECT_NE(typed.error().find("audio"), std::string::npos) << typed.error();
}

TEST(MediaBlockPlan, RefusesAPictureCutByAClip) {
    const std::vector<int32_t> tokens{kImg, kImg, kAud, kImg, kImg};
    const auto plan = plan_media_blocks(tokens, kImg, pics(1, 4), kAud, std::vector<int>{1});
    ASSERT_FALSE(plan);
    EXPECT_NE(plan.error().find("cut"), std::string::npos) << plan.error();
}

TEST(MediaBlockPlan, RefusesBadIdsAndEmptyParts) {
    const std::vector<int32_t> tokens{kImg, kAud};
    EXPECT_FALSE(plan_media_blocks(tokens, -1, pics(1, 1), kAud, std::vector<int>{1}));
    EXPECT_FALSE(plan_media_blocks(tokens, kImg, pics(1, 1), -1, std::vector<int>{1}));
    EXPECT_FALSE(plan_media_blocks(tokens, kImg, pics(1, 1), kImg, std::vector<int>{1})) << "one id for both";
    EXPECT_FALSE(plan_media_blocks(tokens, kImg, pics(1, 0), kAud, std::vector<int>{1}));
    EXPECT_FALSE(plan_media_blocks(tokens, kImg, pics(1, 1), kAud, std::vector<int>{0}));
}

// The chunk offset counts both ids, the planner's row order: a chunk starting at p resumes at the
// row of the first placeholder at or after p.
TEST(MediaBlockPlan, ChunkOffsetCountsBothIds) {
    const std::vector<int> clips{5, 3};
    const auto tokens = mmproj_render(2, 4, clips);
    int row = 0;
    for (size_t p = 0; p < tokens.size(); ++p) {
        EXPECT_EQ(image_tokens_before(tokens, kImg, static_cast<int>(p), kAud), row) << "position " << p;
        row += tokens[p] == kImg || tokens[p] == kAud ? 1 : 0;
    }
    EXPECT_EQ(row, 16);
    // Without a second id the count is the old one: image placeholders only.
    EXPECT_EQ(image_tokens_before(tokens, kImg, static_cast<int>(tokens.size())), 8);
}

// HF Gemma4Model.forward: every placeholder kind reads the text pad row of the PLE table.
TEST(MediaBlockPlan, PleTableIdPadsBothPlaceholders) {
    constexpr int kVocab = 262144;
    constexpr int32_t kPad = 0;
    EXPECT_EQ(pli_table_id(kImg, kImg, kAud, kPad, kVocab), kPad);
    EXPECT_EQ(pli_table_id(kAud, kImg, kAud, kPad, kVocab), kPad);
    EXPECT_EQ(pli_table_id(3689, kImg, kAud, kPad, kVocab), 3689);
    // One id (every request but pictures + audio): the other placeholder keeps its own row, as before.
    EXPECT_EQ(pli_table_id(kAud, kImg, -1, kPad, kVocab), kAud);
    EXPECT_EQ(pli_table_id(-1, -1, -1, kPad, kVocab), kPad);
    EXPECT_EQ(pli_table_id(kVocab, -1, -1, kPad, kVocab), kPad);
}
