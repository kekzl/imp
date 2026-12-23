// tokenizer.json of type BPE over U+2581, the layout of Llama-2 and Mistral checkpoints.
#include "model/tokenizer.h"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace imp {
namespace {

// Llama-2 / Mistral layout: BPE merges over "\u2581". The vocab has no scores, so every merge tied and
// ran left to right ("ab" + "c"); the lower rank "b c" wins in HF.
TEST(TokenizerNormalizer, MetaspaceBpeMergesByRank) {
    const std::string model = R"JSON("model": {"type": "BPE", "vocab": {"<s>": 0, "\u2581": 1, "a": 2, "b": 3,
        "c": 4, "bc": 5, "ab": 6, "\u2581a": 7}, "merges": ["b c", "a b", "\u2581 a"]},
        "added_tokens": [{"id": 0, "content": "<s>", "special": true, "normalized": false}])JSON";
    const auto load = [&](const std::string& rest) {
        const std::string path = std::filesystem::temp_directory_path() /
                                 ("imp_tok_metaspace_" + std::to_string(::getpid()) + ".json");
        std::ofstream(path) << "{" + model + "," + rest + "}";
        Tokenizer tok;
        EXPECT_TRUE(tok.load(path));
        std::remove(path.c_str());
        return tok;
    };
    const Tokenizer prepend = load(R"JSON("normalizer": {"type": "Sequence", "normalizers": [
        {"type": "Prepend", "prepend": "\u2581"},
        {"type": "Replace", "pattern": {"String": " "}, "content": "\u2581"}]}, "pre_tokenizer": null)JSON");
    EXPECT_EQ(prepend.type(), "spm");
    EXPECT_EQ(prepend.encode("abc"), (std::vector<int32_t>{7, 5}));
    EXPECT_EQ(prepend.encode("<s>abc"), (std::vector<int32_t>{0, 7, 5}))
        << "a normalizer prefixes every piece";
    EXPECT_EQ(prepend.decode({7, 5}), " abc");

    const Tokenizer first = load(R"JSON("normalizer": null, "pre_tokenizer":
        {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "first", "split": false})JSON");
    EXPECT_EQ(first.encode("abc"), (std::vector<int32_t>{7, 5}));
    EXPECT_EQ(first.encode("<s>abc"), (std::vector<int32_t>{0, 2, 5}));
    const Tokenizer never = load(R"JSON("normalizer": null, "pre_tokenizer":
        {"type": "Metaspace", "replacement": "\u2581", "prepend_scheme": "never", "split": false})JSON");
    EXPECT_EQ(never.encode("abc"), (std::vector<int32_t>{2, 5}));
}

}  // namespace
}  // namespace imp
