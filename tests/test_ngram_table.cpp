// model/ngram_table.h: the Qwen4Exp n-gram hash against Qwen4ExpTextNGramEmbedding.forward.
// Cases: EOS-filled context at a sequence start, shifts blocked by an EOS inside the window,
// Python-style modulo on a negative wrapped product, bigram vs trigram head groups.
// NGramTable::open on synthetic checkpoints: shards in one file + BF16 scale (Flash-Next),
// shards across two files + F32 scale (Qwen4-35B-A3B: 128 shards in 6 files).

#include "model/ngram_table.h"
#include "model/model_config.h"
#include "model/qwen4_declared.h"

#include <gtest/gtest.h>

#include <unistd.h>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace imp {
namespace {

constexpr int kEos = 99;
constexpr int64_t kMult[3] = {7, 11, 13};
constexpr int64_t kVocab[4] = {100, 101, 1000, 1001};
constexpr int64_t kOff[4] = {0, 100, 201, 1201};

NGramHashParams params() { return NGramHashParams{kMult, kOff, kVocab, 3, 4, kEos}; }

int64_t py_mod(int64_t a, int64_t m) {
    const int64_t r = a % m;
    return r < 0 ? r + m : r;
}

// Reference: history = ctx ++ tokens, torch semantics spelled out per position.
std::vector<int64_t> reference(const std::vector<int32_t>& ctx, const std::vector<int32_t>& tok) {
    std::vector<int32_t> hist(ctx);
    hist.insert(hist.end(), tok.begin(), tok.end());
    std::vector<int64_t> out;
    for (size_t t = ctx.size(); t < hist.size(); t++) {
        int64_t sh[3];
        for (int s = 0; s < 3; s++) {
            bool eos_between = false;
            for (int k = 1; k <= s; k++)
                if (hist[t - k] == kEos)
                    eos_between = true;
            sh[s] = eos_between ? kEos : hist[t - s];
        }
        const uint64_t m2 = static_cast<uint64_t>(sh[0]) * 7u ^ static_cast<uint64_t>(sh[1]) * 11u;
        const uint64_t m3 = m2 ^ static_cast<uint64_t>(sh[2]) * 13u;
        for (int h = 0; h < 2; h++)
            out.push_back(py_mod(static_cast<int64_t>(m2), kVocab[h]) + kOff[h]);
        for (int h = 2; h < 4; h++)
            out.push_back(py_mod(static_cast<int64_t>(m3), kVocab[h]) + kOff[h]);
    }
    return out;
}

void check(const std::vector<int32_t>& ctx, const std::vector<int32_t>& tok) {
    std::vector<int64_t> got(tok.size() * 4);
    ngram_hash(params(), ctx.data(), tok.data(), static_cast<int>(tok.size()), got.data());
    EXPECT_EQ(got, reference(ctx, tok));
}

TEST(NGramHash, SequenceStartIsEosFilled) {
    check({kEos, kEos}, {5, 6, 7, 8});
    // First token: bigram of (5, EOS), trigram of (5, EOS, EOS).
    std::vector<int64_t> got(4);
    const int32_t ctx[2] = {kEos, kEos};
    const int32_t tok[1] = {5};
    ngram_hash(params(), ctx, tok, 1, got.data());
    const int64_t m2 = static_cast<int64_t>(5u * 7u ^ 99u * 11u);
    const int64_t m3 = static_cast<int64_t>(5u * 7u ^ 99u * 11u ^ 99u * 13u);
    EXPECT_EQ(got[0], py_mod(m2, 100));
    EXPECT_EQ(got[1], py_mod(m2, 101) + 100);
    EXPECT_EQ(got[2], py_mod(m3, 1000) + 201);
    EXPECT_EQ(got[3], py_mod(m3, 1001) + 1201);
}

TEST(NGramHash, EosInsideWindowBlocksTheShift) {
    // Token after an EOS sees EOS for both shifts; two after sees its predecessor but EOS at shift 2.
    check({1, 2}, {3, kEos, 4, 5, 6});
    const int32_t ctx[2] = {1, 2};
    const int32_t tok[3] = {kEos, 4, 5};
    std::vector<int64_t> got(12);
    ngram_hash(params(), ctx, tok, 3, got.data());
    // t=1 (token 4): shifted = {4, EOS, EOS}; t=2 (token 5): shifted = {5, 4, EOS}.
    const int64_t m2_t2 = static_cast<int64_t>(5u * 7u ^ 4u * 11u);
    const int64_t m3_t2 = static_cast<int64_t>(5u * 7u ^ 4u * 11u ^ 99u * 13u);
    EXPECT_EQ(got[8], py_mod(m2_t2, 100));
    EXPECT_EQ(got[10], py_mod(m3_t2, 1000) + 201);
}

TEST(NGramHash, CarriedContextMatchesOneShot) {
    // Hashing tokens in two chunks with the carried 2-token context equals one pass.
    const std::vector<int32_t> all = {10, 11, kEos, 12, 13, 14, 15};
    std::vector<int64_t> one(all.size() * 4);
    const int32_t eos_ctx[2] = {kEos, kEos};
    ngram_hash(params(), eos_ctx, all.data(), static_cast<int>(all.size()), one.data());
    std::vector<int64_t> a(3 * 4), b(4 * 4);
    ngram_hash(params(), eos_ctx, all.data(), 3, a.data());
    const int32_t ctx2[2] = {all[1], all[2]};
    ngram_hash(params(), ctx2, all.data() + 3, 4, b.data());
    a.insert(a.end(), b.begin(), b.end());
    EXPECT_EQ(a, one);
}

TEST(NGramHash, NegativeWrappedProductUsesPythonModulo) {
    const int64_t big_mult[3] = {INT64_C(0x7fffffffffffffff), 3, 5};
    NGramHashParams p{big_mult, kOff, kVocab, 3, 4, kEos};
    const int32_t ctx[2] = {kEos, kEos};
    const int32_t tok[1] = {2};
    std::vector<int64_t> got(4);
    ngram_hash(p, ctx, tok, 1, got.data());
    const uint64_t m2 = 2u * UINT64_C(0x7fffffffffffffff) ^ 99u * 3u;  // wraps negative
    ASSERT_LT(static_cast<int64_t>(m2), 0);
    EXPECT_EQ(got[0], py_mod(static_cast<int64_t>(m2), 100));
    EXPECT_GE(got[0], 0);
}

// ── NGramTable::open on a synthetic sharded checkpoint ─────────────────────

namespace fs = std::filesystem;

struct StTensor {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

template <typename T>
std::vector<uint8_t> raw(const std::vector<T>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

void write_safetensors(const fs::path& path, const std::vector<StTensor>& ts) {
    std::string hdr = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < ts.size(); i++) {
        std::string shape;
        for (size_t d = 0; d < ts[i].shape.size(); d++)
            shape += (d ? "," : "") + std::to_string(ts[i].shape[d]);
        hdr += (i ? "," : "") + std::string("\"") + ts[i].name + "\":{\"dtype\":\"" + ts[i].dtype +
               "\",\"shape\":[" + shape + "],\"data_offsets\":[" + std::to_string(off) + "," +
               std::to_string(off + ts[i].bytes.size()) + "]}";
        off += ts[i].bytes.size();
    }
    hdr += "}";
    while (hdr.size() % 8 != 0)
        hdr += ' ';
    std::ofstream f(path, std::ios::binary);
    const uint64_t n = hdr.size();
    f.write(reinterpret_cast<const char*>(&n), 8);
    f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
    for (const auto& t : ts)
        f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
}

constexpr const char* kPle = "model.language_model.layers.1.ple.ple_embedding.";

// Two heads (ngram 3: one bigram + one trigram head), head_dim 4, two shards of 3 rows each.
// Row r of the table holds the E4M3 byte 0x38 (1.0) in column 0 and 0x40 (2.0) elsewhere when r is
// odd, 0x30 (0.5) when even. split: shards (and the scale) spread over two files.
fs::path make_table(const std::string& tag, bool split, bool f32_scale) {
    const fs::path dir = fs::temp_directory_path() /
                         ("imp_test_ngram_" + tag + "_" + std::to_string(::getpid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    const std::string p = kPle;
    std::vector<StTensor> a{{p + "layer_multipliers", "I64", {3}, raw(std::vector<int64_t>{7, 11, 13})},
                            {p + "ngram_heads_offsets", "I64", {2}, raw(std::vector<int64_t>{0, 3})},
                            {p + "ngram_heads_vocab_sizes", "I64", {2}, raw(std::vector<int64_t>{3, 3})}};
    std::vector<StTensor> b;
    std::vector<StTensor>& tail = split ? b : a;
    for (int s = 0; s < 2; s++) {
        std::vector<uint8_t> rows;
        for (int r = s * 3; r < (s * 3) + 3; r++) {
            rows.push_back(0x38);
            for (int c = 1; c < 4; c++)
                rows.push_back(r % 2 ? 0x40 : 0x30);
        }
        (s == 0 ? a : tail)
            .push_back(
                {p + "ngram_embedding.shard_" + std::to_string(s) + ".weight", "F8_E4M3", {3, 4}, rows});
    }
    if (f32_scale)
        tail.push_back({p + "ngram_embedding.weight_scale", "F32", {1}, raw(std::vector<float>{0.5f})});
    else  // BF16 0.5 = 0x3F00
        tail.push_back({p + "ngram_embedding.weight_scale", "BF16", {1}, raw(std::vector<uint16_t>{0x3F00})});
    write_safetensors(dir / "model-00001-of-00002.safetensors", a);
    if (split)
        write_safetensors(dir / "model-00002-of-00002.safetensors", b);
    std::string map;
    auto add = [&](const std::vector<StTensor>& ts, const char* file) {
        for (const auto& t : ts)
            map += (map.empty() ? "" : ",") + std::string("\"") + t.name + "\":\"" + file + "\"";
    };
    add(a, "model-00001-of-00002.safetensors");
    add(b, "model-00002-of-00002.safetensors");
    std::ofstream(dir / "model.safetensors.index.json") << "{\"weight_map\":{" << map << "}}";
    return dir;
}

void expect_rows(const NGramTable& t) {
    EXPECT_EQ(t.n_heads(), 2);
    EXPECT_EQ(t.head_dim(), 4);
    EXPECT_EQ(t.ngram_size(), 3);
    EXPECT_EQ(t.total_rows(), 6);
    EXPECT_FLOAT_EQ(t.scale(), 0.5f);
    // Rows 1 (shard 0) and 4 (shard 1): 1.0 * 0.5 = 0x3800, 2.0 * 0.5 = 0x3C00, 0.5 * 0.5 = 0x3400.
    const int64_t ids[2] = {1, 4};
    std::vector<uint16_t> out(8);
    t.gather(ids, 1, out.data());
    EXPECT_EQ(out, (std::vector<uint16_t>{0x3800, 0x3C00, 0x3C00, 0x3C00, 0x3800, 0x3400, 0x3400, 0x3400}));

    // gather_raw + the 256-entry table == gather, on the threaded path (>= 8192 rows) with
    // out-of-range ids (-1, 6) zeroed in both.
    const int n = 4500;
    std::vector<int64_t> many(static_cast<size_t>(n) * t.n_heads());
    for (size_t i = 0; i < many.size(); i++)
        many[i] = static_cast<int64_t>(i % 8) - 1;
    std::vector<uint16_t> ref(many.size() * t.head_dim());
    t.gather(many.data(), n, ref.data());
    std::vector<uint8_t> raw(ref.size(), 0xAB);
    t.gather_raw(many.data(), n, raw.data());
    std::vector<uint16_t> got(ref.size());
    for (size_t i = 0; i < raw.size(); i++)
        got[i] = ngram_fp8_to_half(raw[i], t.scale());
    EXPECT_EQ(got, ref);
}

TEST(NGramTableOpen, OneFileBf16ScaleFlashNextLayout) {
    const fs::path dir = make_table("one", /*split=*/false, /*f32_scale=*/false);
    auto t = NGramTable::open(dir.string(), 1, kEos);
    ASSERT_NE(t, nullptr);
    expect_rows(*t);
    t.reset();
    fs::remove_all(dir);
}

TEST(NGramTableOpen, ShardsAcrossFilesF32ScaleQwen4Layout) {
    const fs::path dir = make_table("split", /*split=*/true, /*f32_scale=*/true);
    auto t = NGramTable::open(dir.string(), 1, kEos);
    ASSERT_NE(t, nullptr);
    expect_rows(*t);
    t.reset();
    fs::remove_all(dir);
}

// Background page populate: Qwen4-35B-A3B's 20.5 GB table on a host with 49 GiB free maps; Flash-Next's
// 51 GiB does not; unknown free RAM (0) never maps.
TEST(NGramTablePopulate, OnlyWhenTheTableFitsHalfTheFreeRam) {
    constexpr size_t kGiB = size_t{1} << 30;
    EXPECT_TRUE(NGramTable::populate_fits(20500000000ULL, 49 * kGiB));
    EXPECT_FALSE(NGramTable::populate_fits(51 * kGiB, 49 * kGiB));
    EXPECT_FALSE(NGramTable::populate_fits(1, 0));
    EXPECT_TRUE(NGramTable::populate_fits(4 * kGiB, 8 * kGiB));
    EXPECT_FALSE(NGramTable::populate_fits(4 * kGiB + 1, 8 * kGiB));
}

// config.json's declared PLE layout against the opened table: the synthetic one has ngram 3, two
// shards, 6 rows, head vocab 3, PLE tensors at layer 1 (ple_layer_ids [2]).
TEST(Qwen4Declared, PleDeclarationMatchesOrNamesTheKey) {
    const fs::path dir = make_table("decl", /*split=*/true, /*f32_scale=*/true);
    auto t = NGramTable::open(dir.string(), 1, kEos);
    ASSERT_NE(t, nullptr);
    ModelConfig cfg;
    cfg.q4.ple_layer = 1;
    cfg.q4.ngram_size = 3;
    cfg.q4.split_ngram_parts = 2;
    cfg.q4.ngram_rows_multiple = 3;
    cfg.q4.ngram_vocab_base = 3;
    EXPECT_TRUE(qwen4_ple_mismatches(cfg, 1, t.get(), 0).empty());
    // Undeclared keys (0 / -1) check nothing.
    EXPECT_TRUE(qwen4_ple_mismatches(ModelConfig{}, 7, t.get(), 9).empty());

    auto one_bad = [&](const ModelConfig& c, int ple_layer, const char* key) {
        const auto bad = qwen4_ple_mismatches(c, ple_layer, t.get(), 0);
        ASSERT_EQ(bad.size(), 1u) << key;
        EXPECT_EQ(bad[0].rfind(key, 0), 0u) << bad[0];
    };
    one_bad(cfg, 2, "ple_layer_ids");
    ModelConfig c = cfg;
    c.q4.ngram_size = 4;
    one_bad(c, 1, "ngram_size");
    c = cfg;
    c.q4.split_ngram_parts = 128;
    one_bad(c, 1, "split_ngram_parts");
    c = cfg;
    c.q4.ngram_rows_multiple = 4;
    one_bad(c, 1, "make_ngram_vocab_size_divisible_by");
    c = cfg;
    c.q4.ngram_vocab_base = 4;
    one_bad(c, 1, "ngram_vocab_size_base");
    t.reset();
    fs::remove_all(dir);
}

}  // namespace
}  // namespace imp
