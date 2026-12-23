// imp-quantize command line and --out preparation (#3409 Q-3, Q-10, Q-12): each guard runs
// before the first write, so a wrong flag costs a message, not a source checkpoint.

#include "../tools/imp-quantize/awq_sites.h"
#include "../tools/imp-quantize/options.h"
#include "../tools/imp-quantize/usage.h"

#include "common/exit_codes.h"

#include "imp/error.h"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <unistd.h>
#include <vector>

namespace imp::quantize {
namespace {

namespace fs = std::filesystem;

std::optional<int> parse(std::vector<std::string> args, Options& opt) {
    args.insert(args.begin(), "imp-quantize");
    std::vector<char*> argv;
    for (auto& a : args)
        argv.push_back(a.data());
    return parse_args(static_cast<int>(argv.size()), argv.data(), opt);
}

fs::path scratch_dir(const char* stem) {
    const fs::path p = fs::temp_directory_path() /
                       (std::string("imp_qopt_") + stem + "_" + std::to_string(getpid()));
    fs::remove_all(p);
    fs::create_directories(p);
    return p;
}

void touch(const fs::path& p) { std::ofstream(p) << "x"; }

// `--calib "$CAL"` with CAL unset ran a full export without calibration, exit 0.
TEST(QuantizeOptions, AnEmptyFileOrPatternValueIsRefused) {
    const int invalid = imp::tools::exit_code_for(IMP_ERROR_INVALID_ARG);
    for (const char* flag : {"--calib", "--gptq", "--fp8-keep", "--fp8-score"}) {
        Options opt;
        EXPECT_EQ(parse({"--model", "m", "--out", "o", flag}, opt), std::optional<int>(invalid)) << flag;
        EXPECT_EQ(parse({"--model", "m", flag, "", "--out", "o"}, opt), std::optional<int>(invalid)) << flag;
    }
}

// Q-12: std::stof threw on "x" (terminate) and took -20 / nan, failing in Cholesky after the load.
TEST(QuantizeOptions, GptqDampRefusesNonNumbersAndNonPositive) {
    const int invalid = imp::tools::exit_code_for(IMP_ERROR_INVALID_ARG);
    for (const char* bad : {"x", "-20", "0", "nan", "inf", "1e999", ""}) {
        Options opt;
        EXPECT_EQ(parse({"--model", "m", "--out", "o", "--gptq-damp", bad}, opt), invalid) << bad;
    }
    Options opt;
    EXPECT_EQ(parse({"--model", "m", "--out", "o", "--gptq-damp", "0.5"}, opt), std::nullopt);
    EXPECT_FLOAT_EQ(opt.gptq_damp, 0.5f);
}

// Row 132: --fp8-budget takes a size (another checkpoint's FP8 bytes), --fp8-units the ranked classes.
TEST(QuantizeOptions, Fp8BudgetSizeAndUnitClasses) {
    const int invalid = imp::tools::exit_code_for(IMP_ERROR_INVALID_ARG);
    Options opt;
    EXPECT_EQ(opt.fp8_units, "dense,gdn");
    ASSERT_EQ(parse({"--model", "m", "--out", "o", "--fp8-budget", "1181.25MiB", "--fp8-units", "gdn"}, opt),
              std::nullopt);
    EXPECT_DOUBLE_EQ(opt.fp8_budget_mib, 1181.25);
    EXPECT_LT(opt.fp8_budget, 0.0);
    EXPECT_EQ(opt.fp8_units, "gdn");
    Options pct;
    ASSERT_EQ(parse({"--model", "m", "--out", "o", "--fp8-budget", "15"}, pct), std::nullopt);
    EXPECT_DOUBLE_EQ(pct.fp8_budget, 15.0);
    EXPECT_LT(pct.fp8_budget_mib, 0.0);
    for (const char* bad : {"-1", "12MB", ""}) {
        Options o;
        EXPECT_EQ(parse({"--model", "m", "--out", "o", "--fp8-budget", bad}, o), invalid) << bad;
    }
    Options o;
    EXPECT_EQ(parse({"--model", "m", "--out", "o", "--fp8-units", "dense,moe"}, o), invalid);
}

// Q-3: --out == --model overwrote the source shards in place, then failed copying config.json onto itself.
TEST(QuantizeOptions, RefusesOutEqualToModel) {
    const fs::path in = scratch_dir("same");
    touch(in / "model.safetensors");
    Options opt;
    opt.in_dir = in.string();
    opt.out_dir = (in / "." / "").string();  // a different spelling of the same directory
    opt.force = true;                        // --force must not unlock it
    EXPECT_NE(prepare_out_dir(opt).find("is the --model directory"), std::string::npos);
    EXPECT_TRUE(fs::exists(in / "model.safetensors")) << "source shard removed";
    fs::remove_all(in);
}

// Q-10: a non-empty --out kept the earlier export's hf_quant_config.json and shard index.
TEST(QuantizeOptions, NonEmptyOutNeedsForceWhichRemovesTheEarlierExport) {
    const fs::path root = scratch_dir("stale");
    const fs::path in = root / "in", out = root / "out";
    fs::create_directories(in);
    fs::create_directories(out);
    for (const char* f : {"hf_quant_config.json", "model.safetensors.index.json",
                          "model-00002-of-00002.safetensors", "notes.txt"})
        touch(out / f);
    Options opt;
    opt.in_dir = in.string();
    opt.out_dir = out.string();
    EXPECT_NE(prepare_out_dir(opt).find("not empty"), std::string::npos);
    EXPECT_TRUE(fs::exists(out / "hf_quant_config.json"));

    opt.force = true;
    EXPECT_EQ(prepare_out_dir(opt), "");
    EXPECT_FALSE(fs::exists(out / "hf_quant_config.json"));
    EXPECT_FALSE(fs::exists(out / "model.safetensors.index.json"));
    EXPECT_FALSE(fs::exists(out / "model-00002-of-00002.safetensors"));
    EXPECT_TRUE(fs::exists(out / "notes.txt")) << "only the tool's own artefacts are removed";

    opt.out_dir = (root / "fresh" / "nested").string();  // missing: created
    opt.force = false;
    EXPECT_EQ(prepare_out_dir(opt), "");
    EXPECT_TRUE(fs::is_directory(opt.out_dir));
    fs::remove_all(root);
}

// Q-13: the help text said n_rep >= 5 while default_groups switches at kAwqWideGqaRep = 4.
TEST(QuantizeUsage, WideGqaThresholdIsTheConstant) {
    testing::internal::CaptureStdout();
    usage();
    const std::string text = testing::internal::GetCapturedStdout();
    const std::string rep = std::to_string(awq::kAwqWideGqaRep);
    EXPECT_NE(text.find("ABCDEG when n_rep < " + rep + " "), std::string::npos) << text;
    EXPECT_NE(text.find("BDEG on dense models with n_rep >= " + rep + "."), std::string::npos);
}

}  // namespace
}  // namespace imp::quantize
