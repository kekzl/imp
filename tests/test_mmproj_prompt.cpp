// mmproj (Gemma GGUF) image prompt: placeholder expansion and the row-count check the splice
// relies on (audit V-5), and which tower the C API image entry points accept (audit V-10).

#include "api/image_entry.h"
#include "vision/mmproj_prompt.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace imp {
namespace {

constexpr int32_t kSoft = 50, kBoi = 51, kEoi = 52;
constexpr MmprojImageTokens kIds{kSoft, kBoi, kEoi, 3};

TEST(MmprojPrompt, EachPlaceholderGrowsWhereItSits) {
    std::vector<int32_t> tokens = {1, 7, kSoft, 8, 9, kSoft, 10};
    ASSERT_TRUE(expand_mmproj_image_placeholders(tokens, kIds, 2));
    const std::vector<int32_t> want = {1, 7,    kBoi,  kSoft, kSoft, kSoft, kEoi, 8,
                                       9, kBoi, kSoft, kSoft, kSoft, kEoi,  10};
    EXPECT_EQ(tokens, want);
}

// A soft token typed into the text took row 0 and moved every picture by one row.
TEST(MmprojPrompt, TypedSoftTokenIsRefusedAndTokensStayUntouched) {
    std::vector<int32_t> tokens = {1, kSoft, 7, kSoft, 8};
    const std::vector<int32_t> before = tokens;
    const auto r = expand_mmproj_image_placeholders(tokens, kIds, 1);
    ASSERT_FALSE(r);
    EXPECT_NE(r.error().find("prompt holds 2"), std::string::npos) << r.error();
    EXPECT_EQ(tokens, before);
    // And a picture with no placeholder (text-only render) is refused, not ignored.
    std::vector<int32_t> none = {1, 7, 8};
    EXPECT_FALSE(expand_mmproj_image_placeholders(none, kIds, 1));
}

TEST(MmprojPrompt, UnconfiguredMarkersAreRefused) {
    std::vector<int32_t> tokens = {kSoft};
    EXPECT_FALSE(expand_mmproj_image_placeholders(tokens, {kSoft, -1, kEoi, 3}, 1));
    EXPECT_FALSE(expand_mmproj_image_placeholders(tokens, {kSoft, kBoi, kEoi, 0}, 1));
    EXPECT_EQ(tokens, std::vector<int32_t>{kSoft});
}

// Engine side: the splice gives soft token k row k, so the prompt must hold exactly the rows.
TEST(MmprojPrompt, PlaceholderCountMustEqualEmbeddingRows) {
    std::vector<int32_t> two(6, kSoft);  // 2 pictures x 3 rows
    EXPECT_EQ(mmproj_placeholder_error(two, kSoft, 6), "");
    two.insert(two.begin(), kSoft);  // one typed by the user
    EXPECT_NE(mmproj_placeholder_error(two, kSoft, 6), "");
    const std::vector<int32_t> text = {1, 2, 3};
    EXPECT_NE(mmproj_placeholder_error(text, kSoft, 6), "");
    EXPECT_NE(mmproj_placeholder_error(two, -1, 7), "");
}

// Global (C API) image: a text turn after it holds no soft token and passes; a partial run does not.
TEST(MmprojPrompt, GlobalImageAllowsATextOnlyTurn) {
    const std::vector<int32_t> text = {1, 2, 3};
    EXPECT_EQ(mmproj_placeholder_error(text, kSoft, 3, /*allow_none=*/true), "");
    const std::vector<int32_t> partial = {1, kSoft, kSoft};
    EXPECT_NE(mmproj_placeholder_error(partial, kSoft, 3, /*allow_none=*/true), "");
}

// Inkling-2 took the mmproj route through imp_set_image and failed INTERNAL naming --mmproj.
TEST(ImageEntry, InklingIsUnsupportedNotInternal) {
    for (bool append : {false, true}) {
        const ImageEntryVerdict v = image_entry_verdict(ImageTower::Inkling, append);
        EXPECT_EQ(v.error, IMP_ERROR_UNSUPPORTED);
        EXPECT_NE(std::string(v.why).find("imp-server"), std::string::npos);
        EXPECT_EQ(std::string(v.why).find("mmproj"), std::string::npos);
    }
}

TEST(ImageEntry, EachTowerKeepsItsContract) {
    EXPECT_EQ(image_entry_verdict(ImageTower::Qwen, false).error, IMP_SUCCESS);
    EXPECT_EQ(image_entry_verdict(ImageTower::Qwen, true).error, IMP_SUCCESS);
    EXPECT_EQ(image_entry_verdict(ImageTower::Mmproj, false).error, IMP_SUCCESS);
    EXPECT_EQ(image_entry_verdict(ImageTower::Mmproj, true).error, IMP_ERROR_UNSUPPORTED);
    EXPECT_EQ(image_entry_verdict(ImageTower::None, false).error, IMP_ERROR_UNSUPPORTED);
}

}  // namespace
}  // namespace imp
