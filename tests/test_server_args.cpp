// imp-server CLI flag parsing (#896): --vram-budget's planner logic is covered elsewhere
// (test_vram_budget_reserve / test_weight_registry_preservation); this pins the literal CLI
// parse feeding it, on the CPU in CI (the real server main never runs there).

#include <gtest/gtest.h>
#include "args.h"
#include "common/args_common.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace {

// parse_server_args takes (argc, char** argv). Build a mutable argv from
// strings (argv[0] is the program name; parsing starts at index 1).
ServerArgs parse(std::vector<std::string> args) {
    std::vector<std::string> argv_storage;
    argv_storage.reserve(args.size() + 1);
    argv_storage.emplace_back("imp-server");
    for (auto& a : args)
        argv_storage.push_back(std::move(a));
    std::vector<char*> argv;
    argv.reserve(argv_storage.size());
    for (auto& s : argv_storage)
        argv.push_back(s.data());
    return parse_server_args(static_cast<int>(argv.size()), argv.data());
}

}  // namespace

TEST(ServerArgs, DefaultsWhenNoFlags) {
    ServerArgs a = parse({});
    EXPECT_EQ(a.vram_budget_mb, 0);   // 0 = uncapped
    EXPECT_EQ(a.max_concurrent, 64);  // guard active out of the box
    EXPECT_EQ(a.request_timeout, 1800);
    EXPECT_EQ(a.rate_limit, 0);        // 0 = unlimited
    EXPECT_EQ(a.max_input_tokens, 0);  // 0 = unlimited
    EXPECT_EQ(a.max_queued_tokens, 0);  // 0 = off (#2408)
    EXPECT_EQ(a.port, 8080);
}

// #2199: idle auto-unload is opt-in; 0 is off.
TEST(ServerArgs, IdleUnloadSecondsDefaultsOffAndParses) {
    EXPECT_EQ(parse({}).idle_unload_seconds, 0);
    EXPECT_EQ(parse({"--idle-unload-seconds", "30"}).idle_unload_seconds, 30);
    EXPECT_EQ(parse({"--idle-unload-seconds", "0"}).idle_unload_seconds, 0);
}

// #2206: responses store limits, defaults 3600 s / 1000 entries / 256 MiB; 0 disables.
TEST(ServerArgs, ResponsesStoreFlagsDefaultAndParse) {
    const ServerArgs d = parse({});
    EXPECT_EQ(d.responses_store_ttl, 3600);
    EXPECT_EQ(d.responses_store_max_entries, 1000);
    EXPECT_EQ(d.responses_store_max_mib, 256);
    const ServerArgs a = parse({"--responses-store-ttl", "5", "--responses-store-max-entries", "0",
                                "--responses-store-max-mib", "8"});
    EXPECT_EQ(a.responses_store_ttl, 5);
    EXPECT_EQ(a.responses_store_max_entries, 0);
    EXPECT_EQ(a.responses_store_max_mib, 8);
}

TEST(ServerArgsDeathTest, ResponsesStoreFlagsRejectGarbage) {
    EXPECT_EXIT(parse({"--responses-store-ttl", "-1"}), ::testing::ExitedWithCode(1), "integer >= 0");
    EXPECT_EXIT(parse({"--responses-store-max-mib", "1G"}), ::testing::ExitedWithCode(1), "integer >= 0");
}

TEST(ServerArgsDeathTest, IdleUnloadSecondsRejectsGarbage) {
    EXPECT_EXIT(parse({"--idle-unload-seconds", "-5"}), ::testing::ExitedWithCode(1), "integer >= 0");
    EXPECT_EXIT(parse({"--idle-unload-seconds", "30s"}), ::testing::ExitedWithCode(1), "integer >= 0");
}

TEST(ServerArgsDeathTest, MaxQueuedTokensRejectsGarbage) {
    EXPECT_EXIT(parse({"--max-queued-tokens", "-1"}), ::testing::ExitedWithCode(1), "integer >= 0");
    EXPECT_EXIT(parse({"--max-queued-tokens", "64k"}), ::testing::ExitedWithCode(1), "integer >= 0");
}

TEST(ServerArgs, VramBudgetParsed) {
    EXPECT_EQ(parse({"--vram-budget", "4096"}).vram_budget_mb, 4096);
    EXPECT_EQ(parse({"--vram-budget", "0"}).vram_budget_mb, 0);
}

TEST(ServerArgs, ServerLimitFlagsParsed) {
    ServerArgs a = parse({"--max-concurrent", "8", "--request-timeout", "120", "--rate-limit", "30",
                          "--max-input-tokens", "2000", "--max-queued-tokens", "65536"});
    EXPECT_EQ(a.max_concurrent, 8);
    EXPECT_EQ(a.request_timeout, 120);
    EXPECT_EQ(a.rate_limit, 30);
    EXPECT_EQ(a.max_input_tokens, 2000);
    EXPECT_EQ(a.max_queued_tokens, 65536);
}

TEST(ServerArgs, ZeroDisablesLimits) {
    // 0 is the documented "unlimited/uncapped" sentinel for every limit flag.
    ServerArgs a = parse({"--max-concurrent", "0", "--rate-limit", "0", "--request-timeout", "0"});
    EXPECT_EQ(a.max_concurrent, 0);
    EXPECT_EQ(a.rate_limit, 0);
    EXPECT_EQ(a.request_timeout, 0);
}

TEST(ServerArgs, UnrelatedFlagsLeaveLimitsAtDefault) {
    // A --vram-budget request must not perturb the other limits.
    ServerArgs a = parse({"--vram-budget", "8192", "--port", "9099"});
    EXPECT_EQ(a.vram_budget_mb, 8192);
    EXPECT_EQ(a.port, 9099);
    EXPECT_EQ(a.max_concurrent, 64);
    EXPECT_EQ(a.max_input_tokens, 0);
}

// [calibration] out_path was parsed, documented, and offered in imp.conf.example, but read
// by nothing: imp_calibration_write() takes the path as an argument and imp-cli passed
// --calibrate straight through, so setting it produced no file and no warning. Debt ledger item 7.

TEST(CalibrationOutPath, TheFlagWins) {
    EXPECT_EQ(resolve_calibration_out("/from/flag.json", "/from/conf.json"), "/from/flag.json");
}

TEST(CalibrationOutPath, TheConfigKeyIsUsedWhenTheFlagCarriesNoPath) {
    // This is the case that silently did nothing before.
    EXPECT_EQ(resolve_calibration_out("", "/from/conf.json"), "/from/conf.json");
}

TEST(CalibrationOutPath, NeitherMeansNoCalibrationRun) { EXPECT_EQ(resolve_calibration_out("", ""), ""); }

TEST(CalibrationOutPath, AnEmptyConfigKeyDoesNotClobberTheFlag) {
    // imp.conf.reference ships `out_path = ""`, so the default value of the key
    // is the empty string on every run that does not set it.
    EXPECT_EQ(resolve_calibration_out("/from/flag.json", ""), "/from/flag.json");
}

// H-013: CLI numbers parse whole or not at all; atoi read "abc" as 0 and "12x" as 12.
TEST(StrictCliNumbers, WholeValueOrRefused) {
    int i = 7;
    EXPECT_TRUE(parse_cli_int("-1", i));
    EXPECT_EQ(i, -1);
    EXPECT_TRUE(parse_cli_int("2147483647", i));
    EXPECT_EQ(i, 2147483647);
    for (const char* bad : {"", "abc", "12x", "4k", "1.5", "2147483648", "-2147483649", " "})
        EXPECT_FALSE(parse_cli_int(bad, i)) << "'" << bad << "'";
    double d = 0.0;
    EXPECT_TRUE(parse_cli_double("0.7", d));
    EXPECT_DOUBLE_EQ(d, 0.7);
    EXPECT_TRUE(parse_cli_double("-1e-3", d));
    for (const char* bad : {"", "abc", "0.7x", "nan", "inf", "1e999", "1,5"})
        EXPECT_FALSE(parse_cli_double(bad, d)) << "'" << bad << "'";
}

TEST(StrictCliNumbers, ValidValuesStillParse) {
    const ServerArgs a = parse({"--prefill-chunk-size", "4096", "--port", "9000", "--think-budget", "0.5"});
    EXPECT_EQ(a.prefill_chunk_size, 4096);
    EXPECT_EQ(a.port, 9000);
    EXPECT_FLOAT_EQ(a.think_budget, 0.5f);
}

TEST(StrictCliNumbersDeathTest, MalformedValueExitsNamingTheFlag) {
    EXPECT_EXIT(parse({"--prefill-chunk-size", "abc"}), ::testing::ExitedWithCode(1),
                "--prefill-chunk-size expects an integer, got 'abc'");
    EXPECT_EXIT(parse({"--port", "80x"}), ::testing::ExitedWithCode(1), "--port expects an integer");
    EXPECT_EXIT(parse({"--max-tokens", ""}), ::testing::ExitedWithCode(1), "--max-tokens expects an integer");
    EXPECT_EXIT(parse({"--think-budget", "high"}), ::testing::ExitedWithCode(1),
                "--think-budget expects a number");
}

// S-12: argv is world-readable; the key also comes from --api-key-file or IMP_API_KEY.
// Precedence: --api-key, then the file, then the environment.
TEST(ServerArgs, ApiKeyFromFileOrEnvironmentNotOnlyArgv) {
    const auto set_env = [](const char* v) {
        if (v)
            ::setenv("IMP_API_KEY", v, 1);  // NOLINT(concurrency-mt-unsafe): single-threaded test
        else
            ::unsetenv("IMP_API_KEY");  // NOLINT(concurrency-mt-unsafe): single-threaded test
    };
    const std::string path = testing::TempDir() + "imp_api_key_file";
    std::ofstream(path) << "file-key \n";
    set_env(nullptr);
    EXPECT_EQ(parse({}).api_key, "");
    EXPECT_EQ(parse({"--api-key-file", path}).api_key, "file-key") << "trailing whitespace dropped";
    set_env("env-key");
    EXPECT_EQ(parse({}).api_key, "env-key");
    EXPECT_EQ(parse({"--api-key-file", path}).api_key, "file-key");
    EXPECT_EQ(parse({"--api-key", "flag-key", "--api-key-file", path}).api_key, "flag-key");
    set_env(nullptr);
    std::remove(path.c_str());
}
