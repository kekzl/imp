#pragma once
// tests/fixtures/muse_glimmer (tests/refs/gen_muse_glimmer_fixture.py): the pruned Muse Glimmer tokenizer
// with its original ids, and HF's ids / prompts for the cases.

#include "model/tokenizer.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <string>

namespace muse_fixture {

inline constexpr int32_t kBos = 200000, kEom = 200007, kEot = 200008, kStart = 200022, kMessage = 200023;

inline std::filesystem::path dir() { return std::filesystem::path(IMP_TEST_FIXTURES_DIR) / "muse_glimmer"; }

inline const imp::Tokenizer& tokenizer() {
    static const imp::Tokenizer tok = [] {
        imp::Tokenizer t;
        EXPECT_TRUE(t.load((dir() / "tokenizer.json").string()));
        return t;
    }();
    return tok;
}

inline const nlohmann::ordered_json& cases() {
    static const nlohmann::ordered_json j = [] {
        std::ifstream f(dir() / "cases.json");
        EXPECT_TRUE(f.good());
        return nlohmann::ordered_json::parse(f);
    }();
    return j;
}

}  // namespace muse_fixture
