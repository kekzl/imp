// config.json fields that contradict each other: an unused attention window, LongRoPE lists of the wrong
// length.
#include "model/hf_config_loader.h"
#include "model/model_config.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <utility>

namespace {

class HfConfigWindowAndLongRope : public ::testing::Test {
protected:
    std::filesystem::path tmp_dir_ = std::filesystem::temp_directory_path() /
                                     ("imp_test_window_rope_" + std::to_string(::getpid()));

    void SetUp() override { std::filesystem::create_directories(tmp_dir_); }
    void TearDown() override { std::filesystem::remove_all(tmp_dir_); }
    void write_config(const std::string& json) { std::ofstream(tmp_dir_ / "config.json") << json; }
};

// "use_sliding_window": false with a window value (Qwen2.5 layout) means full attention.
TEST_F(HfConfigWindowAndLongRope, UnusedSlidingWindowIsNotApplied) {
    for (const auto& [flag, want] :
         {std::pair{R"("use_sliding_window": false,)", 0}, std::pair{R"("use_sliding_window": true,)", 32768},
          std::pair{"", 32768}}) {
        write_config(std::string(R"({"architectures": ["Qwen2ForCausalLM"], "hidden_size": 64, )") + flag +
                     R"("num_attention_heads": 4, "num_hidden_layers": 2, "sliding_window": 32768})");
        imp::ModelConfig cfg;
        ASSERT_TRUE(imp::HFConfigLoader::load_config(tmp_dir_.string(), cfg));
        EXPECT_EQ(cfg.sliding_window, want) << flag;
    }
}

// The rotary tables read head_dim / 2 factors from each list.
TEST_F(HfConfigWindowAndLongRope, LongRopeListsOfTheWrongLengthAreRefused) {
    for (const auto& [list, ok] : {std::pair{"[1]", false}, std::pair{"[1,1,1,1,1,1,1]", false},
                                   std::pair{"[1,1,1,1,1,1,1,1]", true}}) {
        write_config(std::string(R"({"architectures": ["Phi3ForCausalLM"], "hidden_size": 64,
            "num_attention_heads": 4, "num_hidden_layers": 2, "max_position_embeddings": 4096,
            "rope_scaling": {"type": "longrope", "short_factor": )") +
                     list + R"(, "long_factor": )" + list + "}}");
        imp::ModelConfig cfg;
        EXPECT_EQ(imp::HFConfigLoader::load_config(tmp_dir_.string(), cfg), ok) << list;
    }
}

}  // namespace
