// AUDIT_ARCH_2026 F1-6: an adapter's declared widths are held against the
// base model at load. The rule table is a pure function so it runs in the
// unit lane; the loader-level refusals live in test_lora.cpp (model-backed).
#include <gtest/gtest.h>
#include "lora/lora_adapter.h"

#include <unistd.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>

namespace imp {
namespace {

// Llama-3.2-3B: d_model 3072, 24 heads x 128, 8 KV heads x 128, d_ff 8192.
const LoraDims kLlama3B{3072, 3072, 1024, 8192};

TEST(LoraDimsTest, ProjectionWidthsFollowTheBaseModel) {
    struct Row {
        LoraProj p;
        int K, N;
    };
    const Row rows[] = {{LoraProj::Q, 3072, 3072},    {LoraProj::K, 3072, 1024}, {LoraProj::V, 3072, 1024},
                        {LoraProj::O, 3072, 3072},    {LoraProj::GATE, 3072, 8192},
                        {LoraProj::UP, 3072, 8192},   {LoraProj::DOWN, 8192, 3072}};
    for (const Row& r : rows) {
        int K = 0, N = 0;
        ASSERT_TRUE(lora_proj_expected(r.p, kLlama3B, &K, &N)) << static_cast<int>(r.p);
        EXPECT_EQ(K, r.K) << static_cast<int>(r.p);
        EXPECT_EQ(N, r.N) << static_cast<int>(r.p);
    }
}

TEST(LoraDimsTest, GqaKeepsKvNarrowerThanQ) {
    int K = 0, N = 0;
    ASSERT_TRUE(lora_proj_expected(LoraProj::V, kLlama3B, &K, &N));
    EXPECT_LT(N, kLlama3B.q_out);
    EXPECT_EQ(K, kLlama3B.d_model);
}

TEST(LoraDimsTest, FfnTargetsRefusedWithoutDenseFfn) {
    LoraDims moe = kLlama3B;
    moe.d_ff = 0;
    int K = 0, N = 0;
    EXPECT_FALSE(lora_proj_expected(LoraProj::GATE, moe, &K, &N));
    EXPECT_FALSE(lora_proj_expected(LoraProj::UP, moe, &K, &N));
    EXPECT_FALSE(lora_proj_expected(LoraProj::DOWN, moe, &K, &N));
    EXPECT_TRUE(lora_proj_expected(LoraProj::Q, moe, &K, &N));
}

// Qwen3.8-27B: q_proj carries a per-head output gate (24 x [q 256 | gate 256] = 12288 rows) and the
// 48 GDN layers adapt linear_attn.{in_proj_qkv 10240, in_proj_z 6144, in_proj_b / in_proj_a 48, out_proj}.
TEST(LoraDimsTest, Qwen38GatedQAndGdnProjections) {
    LoraDims q38{5120, 6144, 1024, 17408};
    q38.q_proj_out = 12288;
    q38.gdn_qkv = 10240, q38.gdn_inner = 6144, q38.gdn_heads = 48;
    struct Row {
        LoraProj p;
        int K, N;
    };
    const Row rows[] = {{LoraProj::Q, 5120, 12288},       {LoraProj::O, 6144, 5120},
                        {LoraProj::GDN_QKV, 5120, 10240}, {LoraProj::GDN_Z, 5120, 6144},
                        {LoraProj::GDN_B, 5120, 48},      {LoraProj::GDN_A, 5120, 48},
                        {LoraProj::GDN_OUT, 6144, 5120}};
    for (const Row& r : rows) {
        int K = 0, N = 0;
        ASSERT_TRUE(lora_proj_expected(r.p, q38, &K, &N)) << static_cast<int>(r.p);
        EXPECT_EQ(K, r.K) << static_cast<int>(r.p);
        EXPECT_EQ(N, r.N) << static_cast<int>(r.p);
    }
    int K = 0, N = 0;
    EXPECT_FALSE(lora_proj_expected(LoraProj::GDN_QKV, kLlama3B, &K, &N));  // no GDN layers
    ASSERT_TRUE(lora_proj_expected(LoraProj::Q, kLlama3B, &K, &N));
    EXPECT_EQ(N, 3072);  // no gate: q_out
}

TEST(LoraDimsTest, GdnKeysMapToTheirProjections) {
    struct Row {
        const char* key;
        LoraProj p;
        bool is_A;
    };
    const Row rows[] = {
        {"base_model.model.model.language_model.layers.24.linear_attn.in_proj_qkv.lora_A.weight",
         LoraProj::GDN_QKV, true},
        {"base_model.model.model.layers.3.linear_attn.in_proj_z.lora_B.weight", LoraProj::GDN_Z, false},
        {"base_model.model.model.layers.3.linear_attn.in_proj_b.lora_A.weight", LoraProj::GDN_B, true},
        {"base_model.model.model.layers.3.linear_attn.in_proj_a.lora_B.weight", LoraProj::GDN_A, false},
        {"base_model.model.model.layers.3.linear_attn.out_proj.lora_A.weight", LoraProj::GDN_OUT, true},
    };
    for (const Row& r : rows) {
        int layer = -1;
        LoraProj proj{};
        bool is_A = !r.is_A;
        ASSERT_TRUE(lora_parse_key(r.key, &layer, &proj, &is_A)) << r.key;
        EXPECT_EQ(proj, r.p) << r.key;
        EXPECT_EQ(is_A, r.is_A) << r.key;
        EXPECT_GE(layer, 0) << r.key;
    }
}

// H-012: "layers.x" is a malformed index, not layer 0 (atoi), and "3x" is not layer 3.
TEST(LoraDimsTest, MalformedLayerIndexIsNotMapped) {
    for (const char* key : {"base_model.model.model.layers.x.self_attn.q_proj.lora_A.weight",
                            "base_model.model.model.layers.3x.self_attn.q_proj.lora_A.weight",
                            "base_model.model.model.layers.4294967296.self_attn.q_proj.lora_A.weight"}) {
        int layer = 99;
        LoraProj proj{};
        bool is_A = false;
        ASSERT_TRUE(lora_parse_key(key, &layer, &proj, &is_A)) << key;
        EXPECT_EQ(layer, -1) << key;
    }
    int layer = -1;
    LoraProj proj{};
    bool is_A = false;
    ASSERT_TRUE(lora_parse_key("base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight", &layer,
                               &proj, &is_A));
    EXPECT_EQ(layer, 3);
    EXPECT_EQ(proj, LoraProj::Q);
    EXPECT_TRUE(is_A);
}

// The load refuses the adapter and names the tensor, before any device upload.
TEST(LoraDimsTest, MalformedLayerIndexRefusesTheLoad) {
    const std::string key = "base_model.model.model.layers.x.self_attn.q_proj.lora_A.weight";
    const std::string hdr = "{\"" + key + "\":{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[0,32]}}";
    const auto path = std::filesystem::temp_directory_path() /
                      ("imp_lora_malformed_" + std::to_string(::getpid()) + ".safetensors");
    {
        std::ofstream f(path, std::ios::binary);
        const uint64_t n = hdr.size();
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        const std::string payload(32, '\0');
        f.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }
    LoraAdapter a;
    testing::internal::CaptureStderr();
    const bool ok = a.load(path.string(), 4);
    const std::string log = testing::internal::GetCapturedStderr();
    std::filesystem::remove(path);
    EXPECT_FALSE(ok);
    EXPECT_NE(log.find("malformed layer index"), std::string::npos) << log;
    EXPECT_NE(log.find(key), std::string::npos) << log;
}

// AUDIT_SURFACES S-4: a base-model shard passes the header-size check; it is refused from its
// header alone, with zero payload bytes read (the old load read the whole payload first).
TEST(LoraDimsTest, BaseShardRefusedBeforeAnyPayloadRead) {
    const std::string hdr =
        "{\"model.layers.0.self_attn.q_proj.weight\":{\"dtype\":\"BF16\",\"shape\":[64,64],"
        "\"data_offsets\":[0,8192]}}";
    const auto path = std::filesystem::temp_directory_path() /
                      ("imp_lora_base_shard_" + std::to_string(::getpid()) + ".safetensors");
    {
        std::ofstream f(path, std::ios::binary);
        const uint64_t n = hdr.size();
        f.write(reinterpret_cast<const char*>(&n), sizeof(n));
        f.write(hdr.data(), static_cast<std::streamsize>(hdr.size()));
        const std::string payload(8192, '\0');
        f.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    }
    LoraAdapter a;
    testing::internal::CaptureStderr();
    const bool ok = a.load(path.string(), 4);
    const std::string log = testing::internal::GetCapturedStderr();
    std::filesystem::remove(path);
    EXPECT_FALSE(ok);
    EXPECT_EQ(a.payload_bytes_read(), 0u);
    EXPECT_NE(log.find("no usable lora_A/lora_B"), std::string::npos) << log;
}

// The plan holds only the adapter pair: a 1 MiB non-LoRA tensor beside it is never read.
TEST(LoraDimsTest, PlanReadsOnlyDeclaredLoraRanges) {
    const std::string hdr =
        "{\"__metadata__\":{\"format\":\"pt\"},"
        "\"base_model.model.model.layers.1.self_attn.q_proj.lora_A.weight\":"
        "{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[0,32]},"
        "\"base_model.model.model.layers.1.self_attn.q_proj.lora_B.weight\":"
        "{\"dtype\":\"F32\",\"shape\":[8,2],\"data_offsets\":[32,96]},"
        "\"model.embed_tokens.weight\":"
        "{\"dtype\":\"F16\",\"shape\":[512,1024],\"data_offsets\":[96,1048672]}}";
    std::vector<LoraTensorRef> plan;
    ASSERT_EQ(lora_plan_tensors(hdr, 1048672, 4, LoraTargets{}, &plan), "");
    ASSERT_EQ(plan.size(), 2u);
    uint64_t bytes = 0;
    for (const LoraTensorRef& t : plan) {
        EXPECT_EQ(t.layer, 1);
        bytes += t.off1 - t.off0;
    }
    EXPECT_EQ(bytes, 96u);
    // Ranges past the payload, and overlapping ranges that sum past it, are refused.
    EXPECT_NE(lora_plan_tensors(hdr, 95, 4, LoraTargets{}, &plan), "");
    const std::string overlap =
        "{\"m.layers.0.self_attn.q_proj.lora_A.weight\":"
        "{\"dtype\":\"F32\",\"shape\":[2,4],\"data_offsets\":[0,32]},"
        "\"m.layers.0.self_attn.q_proj.lora_B.weight\":"
        "{\"dtype\":\"F32\",\"shape\":[4,2],\"data_offsets\":[0,32]}}";
    EXPECT_NE(lora_plan_tensors(overlap, 32, 4, LoraTargets{}, &plan).find("declare"), std::string::npos);
    EXPECT_EQ(lora_plan_tensors(overlap, 64, 4, LoraTargets{}, &plan), "");
}

}  // namespace
}  // namespace imp
