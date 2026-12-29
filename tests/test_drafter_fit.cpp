// Block drafter against target (runtime/drafter_fit.h): a foreign drafter is named, a broken path is not.
#include "runtime/drafter_fit.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>

namespace {

class DrafterFit : public ::testing::Test {
protected:
    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        dir_ = std::filesystem::temp_directory_path() / (std::string("imp_drafter_fit_") + info->name());
        std::filesystem::create_directories(dir_);
    }
    void TearDown() override { std::filesystem::remove_all(dir_); }
    std::string fit(const std::string& json, const imp::DrafterTarget& t) {
        std::ofstream(dir_ / "config.json") << json;
        return imp::drafter_target_mismatch(dir_.string(), t);
    }
    std::filesystem::path dir_;
};

constexpr const char* kDrafter = R"({"hidden_size": 2048, "vocab_size": 248320, "num_target_layers": 40})";

}  // namespace

TEST_F(DrafterFit, OwnTargetFits) {
    EXPECT_EQ(fit(kDrafter, {.d_model = 2048, .vocab_size = 248320, .n_layers = 40}), "");
}

TEST_F(DrafterFit, NamesTheFieldThatDiffers) {
    EXPECT_EQ(fit(kDrafter, {.d_model = 2816, .vocab_size = 262144, .n_layers = 30}),
              "hidden_size 2048, the model has 2816");
    EXPECT_EQ(fit(kDrafter, {.d_model = 2048, .vocab_size = 151936, .n_layers = 40}),
              "vocab_size 248320, the model has 151936");
    EXPECT_EQ(fit(kDrafter, {.d_model = 2048, .vocab_size = 248320, .n_layers = 48}),
              "num_target_layers 40, the model has 48");
}

// Qwen4-35B-A3B-Dflash2 ships no num_target_layers.
TEST_F(DrafterFit, AbsentFieldIsNoVerdict) {
    EXPECT_EQ(fit(R"({"hidden_size": 2048, "vocab_size": 248320})",
                  {.d_model = 2048, .vocab_size = 248320, .n_layers = 48}),
              "");
}

// The loader turns these into start errors: a typo in the path must not start without the drafter.
TEST_F(DrafterFit, UnreadableConfigIsLeftToTheLoader) {
    EXPECT_EQ(fit("{ not json", {.d_model = 1, .vocab_size = 1, .n_layers = 1}), "");
    EXPECT_EQ(imp::drafter_target_mismatch((dir_ / "absent").string(), {.d_model = 1}), "");
}
