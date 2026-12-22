// rope_scaling fields that set a cos/sin factor or an original context (HF modeling_rope_utils.py).
#include "model/hf_config_loader.h"
#include "model/model_config.h"

#include <gtest/gtest.h>
#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

namespace imp {
namespace {

ModelConfig load(const std::string& extra) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("imp_test_rope_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    std::ofstream(dir / "config.json")
        << R"({"architectures": ["Phi3ForCausalLM"], "hidden_size": 256, "num_attention_heads": 32,
               "num_hidden_layers": 2, "vocab_size": 100, "intermediate_size": 512,
               "max_position_embeddings": 131072, )"
        << extra << "}";
    ModelConfig cfg;
    EXPECT_TRUE(HFConfigLoader::load_config(dir.string(), cfg));
    fs::remove_all(dir);
    return cfg;
}

const std::string kLists = R"("short_factor": [1.0, 1.1, 1.2, 1.3], "long_factor": [2.0, 2.1, 2.2, 2.3])";

// Phi-4-mini's layout: the original context sits at the root, no factor is given.
TEST(RopeScalingFactors, LongRopeReadsTheRootContextAndDerivesTheFactor) {
    for (const char* type : {"longrope", "su"}) {
        const ModelConfig cfg = load(
            R"("original_max_position_embeddings": 4096, "rope_scaling": {"type": ")" + std::string(type) +
            "\", " + kLists + "}");
        EXPECT_FALSE(cfg.rope_scaling_unhandled) << type;
        EXPECT_EQ(cfg.rope_scaling_orig_max_pos, 4096) << type;
        EXPECT_NEAR(cfg.yarn_attn_factor, std::sqrt(1.0 + (std::log(32.0) / std::log(4096.0))), 1e-5) << type;
    }
}

TEST(RopeScalingFactors, LongRopeExplicitFactorWins) {
    const ModelConfig cfg = load(R"("rope_scaling": {"type": "longrope", "attention_factor": 1.05,
        "original_max_position_embeddings": 8192, )" +
                                 kLists + "}");
    EXPECT_EQ(cfg.rope_scaling_orig_max_pos, 8192);
    EXPECT_FLOAT_EQ(cfg.yarn_attn_factor, 1.05f);
}

// The kernel multiplies by 1 + 0.1 ln f itself: the product is the declared factor.
TEST(RopeScalingFactors, YarnExplicitFactorIsTheProduct) {
    const ModelConfig cfg = load(R"("original_max_position_embeddings": 16384,
        "rope_scaling": {"rope_type": "yarn", "factor": 8.0, "attention_factor": 1.0})");
    EXPECT_EQ(cfg.rope_n_ctx_orig, 16384);
    EXPECT_NEAR(cfg.yarn_attn_factor * (1.0 + (0.1 * std::log(8.0))), 1.0, 1e-6);
}

}  // namespace
}  // namespace imp
