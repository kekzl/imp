// Persistent prefix cache (roadmap row 126), CPU unit lane: file round trip, identity mismatch matrix,
// corrupt and truncated files, temp + rename, the manager's bind bookkeeping on an accounting pool, the
// config digest, the refusal policy and the save selection. Byte copies through a real pool:
// test_kv_cache_gpu.cpp PersistedBlockBytesRoundTrip.
#include <gtest/gtest.h>

#include "core/config/attention.h"
#include "core/config/kv_cache.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/prefix_persist_file.h"
#include "runtime/config.h"
#include "runtime/engine_config.h"
#include "runtime/prefix_persist/persist_identity.h"

#include <sys/stat.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <numeric>
#include <string>
#include <vector>

namespace imp {
namespace {

namespace pp = prefix_persist;
namespace fs = std::filesystem;

constexpr pp::Identity kId{11, 22, 33, 44, 55};
constexpr uint64_t kBlockBytes = 96;  // not a multiple of 32: digest tails
constexpr uint64_t kSnapBytes = 40;

std::string TempFile(const std::string& name) {
    const std::string p = ::testing::TempDir() + "imp_pp_" + name + ".impkv";
    std::remove(p.c_str());
    return p;
}

std::vector<uint8_t> Payload(uint64_t bytes, int seed) {
    std::vector<uint8_t> v(bytes);
    for (size_t i = 0; i < v.size(); ++i)
        v[i] = static_cast<uint8_t>((seed * 31) + (i * 7));
    return v;
}

// 3 blocks, 1 snapshot over blocks {0, 2}.
void WriteSample(const std::string& path, const pp::Identity& id = kId) {
    pp::Writer w;
    ASSERT_TRUE(w.open(path, id, kBlockBytes, kSnapBytes)) << w.error();
    for (int b = 0; b < 3; ++b)
        ASSERT_TRUE(w.add_block(0x1000 + b, Payload(kBlockBytes, b).data()));
    ASSERT_TRUE(w.add_snapshot({0xABC, 48, {0, 2}}, Payload(kSnapBytes, 9).data()));
    ASSERT_TRUE(w.commit()) << w.error();
}

std::vector<char> ReadBytes(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void WriteBytes(const std::string& path, const std::vector<char>& b) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(b.data(), static_cast<std::streamsize>(b.size()));
}

pp::ReadStatus Read(const std::string& path, std::string* why = nullptr, pp::Loaded* out = nullptr) {
    pp::Loaded local;
    std::string w;
    const auto s = pp::read(path, kId, kBlockBytes, kSnapBytes, out ? *out : local, w);
    if (why)
        *why = w;
    return s;
}

TEST(PrefixPersistFile, RoundTripKeepsIndexPayloadsAndSnapshots) {
    const std::string path = TempFile("roundtrip");
    WriteSample(path);
    pp::Loaded f;
    std::string why;
    ASSERT_EQ(Read(path, &why, &f), pp::ReadStatus::Ok) << why;
    ASSERT_EQ(f.hashes, (std::vector<uint64_t>{0x1000, 0x1001, 0x1002}));
    for (int b = 0; b < 3; ++b)
        EXPECT_EQ(std::vector<uint8_t>(f.block(b), f.block(b) + kBlockBytes), Payload(kBlockBytes, b));
    ASSERT_EQ(f.snapshots.size(), 1u);
    EXPECT_EQ(f.snapshots[0].key, 0xABCu);
    EXPECT_EQ(f.snapshots[0].n_tokens, 48);
    EXPECT_EQ(f.snapshots[0].chain, (std::vector<uint32_t>{0, 2}));
    EXPECT_EQ(std::vector<uint8_t>(f.snapshot(0), f.snapshot(0) + kSnapBytes), Payload(kSnapBytes, 9));
    std::remove(path.c_str());
}

TEST(PrefixPersistFile, MissingFileIsMissing) {
    EXPECT_EQ(Read(TempFile("absent")), pp::ReadStatus::Missing);
}

// Every identity field, the payload sizes and the format version refuse on their own.
TEST(PrefixPersistFile, EachIdentityFieldChangedIsRefused) {
    const std::string path = TempFile("identity");
    WriteSample(path);
    const std::vector<std::pair<const char*, std::function<void(pp::Identity&)>>> fields = {
        {"model", [](pp::Identity& i) { ++i.model; }},
        {"kv_layout", [](pp::Identity& i) { ++i.kv_layout; }},
        {"recurrent", [](pp::Identity& i) { ++i.recurrent; }},
        {"config", [](pp::Identity& i) { ++i.config; }},
        {"build", [](pp::Identity& i) { ++i.build; }},
    };
    for (const auto& [name, bump] : fields) {
        pp::Identity want = kId;
        bump(want);
        pp::Loaded f;
        std::string why;
        EXPECT_EQ(pp::read(path, want, kBlockBytes, kSnapBytes, f, why), pp::ReadStatus::Mismatch) << name;
        EXPECT_TRUE(why.starts_with(name)) << why;
        EXPECT_TRUE(f.hashes.empty());
    }
    pp::Loaded f;
    std::string why;
    EXPECT_EQ(pp::read(path, kId, kBlockBytes + 16, kSnapBytes, f, why), pp::ReadStatus::Mismatch);
    EXPECT_EQ(pp::read(path, kId, kBlockBytes, kSnapBytes + 8, f, why), pp::ReadStatus::Mismatch);
    EXPECT_EQ(pp::identity_mismatch(kId, kId), nullptr);
    // Format version (offset 8): refused as a mismatch, before any digest.
    auto bytes = ReadBytes(path);
    bytes[8] = static_cast<char>(pp::kFormatVersion + 1);
    WriteBytes(path, bytes);
    EXPECT_EQ(Read(path, &why), pp::ReadStatus::Mismatch);
    EXPECT_TRUE(why.starts_with("format version")) << why;
    std::remove(path.c_str());
}

// Truncation at every byte boundary, one flipped bit in each region, trailing garbage: all Corrupt.
TEST(PrefixPersistFile, CorruptOrTruncatedFileIsRefused) {
    const std::string path = TempFile("corrupt");
    WriteSample(path);
    const auto good = ReadBytes(path);
    ASSERT_GT(good.size(), 80u);
    for (size_t n = 0; n < good.size(); ++n) {
        WriteBytes(path, std::vector<char>(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(n)));
        pp::Loaded f;
        std::string why;
        ASSERT_EQ(pp::read(path, kId, kBlockBytes, kSnapBytes, f, why), pp::ReadStatus::Corrupt) << n;
        EXPECT_TRUE(f.hashes.empty() && f.snapshots.empty()) << n;
    }
    // Header identity byte, first block payload, snapshot chain, snapshot payload, trailer.
    for (size_t at : {size_t{20}, size_t{80 + 24 + 5}, good.size() - 48 - 8 - kSnapBytes - 8,
                      good.size() - 48 - 8 - 3, good.size() - 9}) {
        auto bad = good;
        bad[at] = static_cast<char>(bad[at] ^ 0x01);
        WriteBytes(path, bad);
        std::string why;
        EXPECT_EQ(Read(path, &why), pp::ReadStatus::Corrupt) << "byte " << at;
    }
    auto longer = good;
    longer.push_back('x');
    WriteBytes(path, longer);
    EXPECT_EQ(Read(path), pp::ReadStatus::Corrupt);
    WriteBytes(path, good);
    EXPECT_EQ(Read(path), pp::ReadStatus::Ok);
    std::remove(path.c_str());
}

// Readers see the old file until commit's rename; an abandoned write leaves no temp behind.
TEST(PrefixPersistFile, TempFileThenRename) {
    const std::string path = TempFile("rename");
    WriteSample(path, pp::Identity{1, 1, 1, 1, 1});
    std::string tmp;
    {
        pp::Writer w;
        ASSERT_TRUE(w.open(path, kId, kBlockBytes, kSnapBytes));
        tmp = w.temp_path();
        EXPECT_NE(tmp, path);
        EXPECT_TRUE(fs::exists(tmp));
        ASSERT_TRUE(w.add_block(7, Payload(kBlockBytes, 7).data()));
        // Mid-write the old file still reads (as another identity), never a torn new one.
        EXPECT_EQ(Read(path), pp::ReadStatus::Mismatch);
        struct stat st{};
        ASSERT_EQ(::stat(tmp.c_str(), &st), 0);
        EXPECT_EQ(st.st_mode & 0777, 0600u);
    }  // destroyed uncommitted
    EXPECT_FALSE(fs::exists(tmp));
    EXPECT_EQ(Read(path), pp::ReadStatus::Mismatch);
    {
        pp::Writer w;
        ASSERT_TRUE(w.open(path, kId, kBlockBytes, kSnapBytes));
        tmp = w.temp_path();
        ASSERT_TRUE(w.add_block(7, Payload(kBlockBytes, 7).data()));
        ASSERT_TRUE(w.commit());
    }
    EXPECT_FALSE(fs::exists(tmp));
    pp::Loaded f;
    ASSERT_EQ(Read(path, nullptr, &f), pp::ReadStatus::Ok);
    EXPECT_EQ(f.hashes, (std::vector<uint64_t>{7}));
    std::remove(path.c_str());
}

TEST(PrefixPersistFile, SnapshotChainMustNameEarlierBlocks) {
    const std::string path = TempFile("chain");
    pp::Writer w;
    ASSERT_TRUE(w.open(path, kId, kBlockBytes, kSnapBytes));
    ASSERT_TRUE(w.add_block(1, Payload(kBlockBytes, 1).data()));
    EXPECT_FALSE(w.add_snapshot({2, 16, {1}}, Payload(kSnapBytes, 2).data()));
    EXPECT_FALSE(fs::exists(path));
}

TEST(PrefixPersistFile, DigestSeesEveryByte) {
    auto a = Payload(1031, 3);
    const uint64_t d = pp::digest(a.data(), a.size());
    EXPECT_EQ(d, pp::digest(a.data(), a.size()));
    for (size_t i : {size_t{0}, size_t{31}, size_t{32}, size_t{1024}, size_t{1027}, size_t{1030}}) {
        auto b = a;
        b[i] ^= 0x80;
        EXPECT_NE(pp::digest(b.data(), b.size()), d) << i;
    }
    EXPECT_NE(pp::digest(a.data(), a.size(), 1), d);
}

// ── KVCacheManager bookkeeping (accounting pool: ids and refcounts, no bytes) ──

std::unique_ptr<KVCacheManager> Manager(int blocks) {
    auto m = std::make_unique<KVCacheManager>(KVCache::for_accounting(2, 4, 64, QType::F16, blocks));
    m->set_prefix_caching_enabled(true);
    return m;
}

std::vector<int32_t> Tokens(int n_blocks, int base) {
    std::vector<int32_t> t(static_cast<size_t>(n_blocks) * 16);
    std::iota(t.begin(), t.end(), base);
    return t;
}

TEST(PrefixPersistManager, BindingsReAdoptedServeThePrefix) {
    auto src = Manager(16);
    const auto a = Tokens(3, 100), b = Tokens(2, 900);
    ASSERT_EQ(src->allocate_blocks_with_prefix(0, a), 0);
    src->register_block_hashes(0, a);
    src->free_sequence(0);
    ASSERT_EQ(src->allocate_blocks_with_prefix(1, b), 0);
    src->register_block_hashes(1, b);
    src->free_sequence(1);
    const auto bindings = src->persist_bindings();
    ASSERT_EQ(bindings.size(), 5u);  // LRU order: a's 3 blocks, then b's 2
    std::vector<size_t> hashes;
    for (const auto& x : bindings) {
        EXPECT_GT(x.identity.serial, 0u);
        hashes.push_back(x.identity.hash);
    }
    std::vector<size_t> chain;
    (void)src->longest_cached_prefix_blocks(a, chain);
    EXPECT_EQ(std::vector<size_t>(hashes.begin(), hashes.begin() + 3), chain);

    auto dst = Manager(16);
    for (size_t h : hashes) {
        const KvChainLink l = dst->adopt_persisted_block(h, dst->kv_cache()->acquire_block_ref());
        EXPECT_GE(l.block_id, 0);
        EXPECT_EQ(l.hash, h);
    }
    EXPECT_EQ(dst->num_cached_blocks(), 5);
    EXPECT_EQ(dst->num_reclaimable_cached_blocks(), 5);
    EXPECT_EQ(dst->allocate_blocks_with_prefix(2, a), 3);
    EXPECT_EQ(dst->allocate_blocks_with_prefix(3, b), 2);
}

TEST(PrefixPersistManager, SecondBindingOfAHashIsAShadowItsChainStillPairs) {
    auto m = Manager(8);
    const auto a = Tokens(1, 100);
    std::vector<size_t> chain;
    (void)m->longest_cached_prefix_blocks(a, chain);
    ASSERT_EQ(chain.size(), 1u);
    const KvChainLink p = m->adopt_persisted_block(chain[0], m->kv_cache()->acquire_block_ref());
    const KvChainLink s = m->adopt_persisted_block(chain[0], m->kv_cache()->acquire_block_ref());
    ASSERT_GE(s.block_id, 0);
    EXPECT_NE(p.block_id, s.block_id);
    EXPECT_NE(p.serial, s.serial);
    EXPECT_TRUE(m->chain_intact(std::vector<KvChainLink>{p}));
    EXPECT_TRUE(m->chain_intact(std::vector<KvChainLink>{s}));
    EXPECT_EQ(m->persist_bindings().size(), 2u);
    // Only the primary serves a plain prefix hit.
    EXPECT_EQ(m->allocate_blocks_with_prefix(0, a), 1);
    EXPECT_EQ(m->block_table(0)[0], p.block_id);
}

TEST(PrefixPersistManager, AdoptRefusesWithoutCachingOrBlock) {
    auto m = Manager(4);
    EXPECT_LT(m->adopt_persisted_block(1, BlockRef{}).block_id, 0);
    m->set_prefix_caching_enabled(false);
    EXPECT_LT(m->adopt_persisted_block(1, m->kv_cache()->acquire_block_ref()).block_id, 0);
    EXPECT_EQ(m->num_free_blocks(), 4);  // the dropped ref went back to the pool
}

// ── Identity digests, policy, selection ──

TEST(PrefixPersistIdentity, ConfigDigestFollowsKvChangingKeysOnly) {
    const RuntimeConfig base_rc;
    const EngineRuntimeState base_rt;
    const uint64_t d0 = pp::config_digest(base_rc, base_rt);
    EXPECT_EQ(d0, pp::config_digest(base_rc, base_rt));
    const std::vector<std::pair<const char*, std::function<void(RuntimeConfig&, EngineRuntimeState&)>>>
        changes = {
            {"kv dtype", [](RuntimeConfig&, EngineRuntimeState& rt) { rt.kv_cache_dtype = QType::NVFP4; }},
            {"block size", [](RuntimeConfig&, EngineRuntimeState& rt) { rt.kv_block_size = 32; }},
            {"fp8 prefill", [](RuntimeConfig&, EngineRuntimeState& rt) { rt.use_fp8_prefill = true; }},
            {"nvfp4 decode", [](RuntimeConfig&, EngineRuntimeState& rt) { rt.use_nvfp4_decode = 1; }},
            {"ssm dtype", [](RuntimeConfig&, EngineRuntimeState& rt) { rt.ssm_state_dtype = QType::BF16; }},
            {"rope", [](RuntimeConfig& rc, EngineRuntimeState&) { rc.rope.factor = 2.0f; }},
            {"rope scaling", [](RuntimeConfig& rc, EngineRuntimeState&) { rc.rope.scaling = "yarn"; }},
            {"fp8 scale",
             [](RuntimeConfig& rc, EngineRuntimeState&) { rc.kv_cache->fp8_scale = "checkpoint"; }},
            {"fmha", [](RuntimeConfig& rc, EngineRuntimeState&) { rc.attention->fmha_fa2 = "never"; }},
            {"sparse prefill",
             [](RuntimeConfig& rc, EngineRuntimeState&) { rc.attention->sparse_prefill_topk_tokens = 0; }},
            {"explicit gemm",
             [](RuntimeConfig& rc, EngineRuntimeState&) {
                 (void)rc.apply_overrides({"gemm.moe_imma_prefill=false"});
             }},
    };
    for (const auto& [name, change] : changes) {
        RuntimeConfig rc;
        EngineRuntimeState rt;
        change(rc, rt);
        EXPECT_NE(pp::config_digest(rc, rt), d0) << name;
    }
    // Serving keys and determinism leave the key alone.
    RuntimeConfig rc;
    ASSERT_TRUE(rc.apply_overrides({"runtime.deterministic=true", "server.prefix_pin_budget_pct=10",
                                    "runtime.max_batch_size=4", "kv_cache.persist_max_gb=1"})
                    .empty());
    EXPECT_EQ(pp::config_digest(rc, base_rt), d0);
}

// explicit_values pairs with explicit_keys by index: an unknown key, a bad value and a range refusal
// add neither. The digest of two configs differing only in a numerics value must differ.
TEST(PrefixPersistIdentity, ExplicitValuesStayPairedWithKeys) {
    RuntimeConfig rc;
    EXPECT_EQ(rc.apply_overrides({"no.such_key=1", "runtime.max_batch_size=abc",
                                  "gemm.moe_imma_prefill=false", "runtime.video_pruning_rate=2",
                                  "attention.fmha_fa2=never"})
                  .size(),
              3u);
    ASSERT_EQ(rc.explicit_keys.size(), rc.explicit_values.size());
    ASSERT_EQ(rc.explicit_keys, (std::vector<std::string>{"gemm.moe_imma_prefill", "attention.fmha_fa2"}));
    EXPECT_EQ(rc.explicit_values, (std::vector<std::string>{"false", "never"}));
    RuntimeConfig a, b;
    ASSERT_TRUE(a.apply_overrides({"gemm.moe_imma_prefill=false"}).empty());
    ASSERT_TRUE(b.apply_overrides({"gemm.moe_imma_prefill=true"}).empty());
    EXPECT_NE(pp::config_digest(a, EngineRuntimeState{}), pp::config_digest(b, EngineRuntimeState{}));
}

TEST(PrefixPersistIdentity, LayoutAndRecurrentDigests) {
    const pp::KvLayout base{1, 16, 36, 8, 128, 4096};
    const uint64_t d0 = pp::kv_layout_digest(base);
    for (int f = 0; f < 6; ++f) {
        pp::KvLayout l = base;
        switch (f) {
            case 0:
                l.dtype = 2;
                break;
            case 1:
                l.block_size = 32;
                break;
            case 2:
                l.n_layers = 35;
                break;
            case 3:
                l.n_kv_heads = 4;
                break;
            case 4:
                l.head_dim = 64;
                break;
            default:
                l.block_bytes = 4097;
                break;
        }
        EXPECT_NE(pp::kv_layout_digest(l), d0) << f;
    }
    EXPECT_EQ(pp::recurrent_digest(0, 0, 1), 0u);
    const uint64_t r = pp::recurrent_digest(1000, 0, 1);
    EXPECT_NE(r, 0u);
    EXPECT_NE(pp::recurrent_digest(1000, 8, 1), r);
    EXPECT_NE(pp::recurrent_digest(1000, 0, 2), r);
}

TEST(PrefixPersistIdentity, RefusalPolicy) {
    pp::Gate ok;
    ok.prefix_caching = true;
    EXPECT_EQ(pp::refusal(ok), nullptr);
    pp::Gate fp8 = ok;
    fp8.fp8_kv = true;
    EXPECT_NE(pp::refusal(fp8), nullptr);
    fp8.fp8_scale_static = true;
    EXPECT_EQ(pp::refusal(fp8), nullptr);
    pp::Gate hyb = ok;
    hyb.hybrid = true;
    EXPECT_NE(pp::refusal(hyb), nullptr);
    hyb.snapshots = true;
    EXPECT_EQ(pp::refusal(hyb), nullptr);
    for (bool pp::Gate::* f : {&pp::Gate::inkling, &pp::Gate::mla, &pp::Gate::swa_layers}) {
        pp::Gate g = ok;
        g.*f = true;
        EXPECT_NE(pp::refusal(g), nullptr);
    }
    EXPECT_NE(pp::refusal(pp::Gate{}), nullptr);
}

TEST(PrefixPersistIdentity, FilePathNamesModelAndPathHash) {
    const std::string p = pp::file_path("/var/imp/", "/srv/models/Qwen3-8B-FP8/");
    EXPECT_TRUE(p.starts_with("/var/imp/Qwen3-8B-FP8-")) << p;
    EXPECT_TRUE(p.ends_with(".impkv")) << p;
    EXPECT_EQ(p, pp::file_path("/var/imp", "/srv/models/Qwen3-8B-FP8"));
    EXPECT_NE(p, pp::file_path("/var/imp", "/models/Qwen3-8B-FP8"));
}

// 6 bindings oldest first; snapshot 0 over {0,1}, snapshot 1 over {0,1,2,3}, snapshot 2 has a lost link.
TEST(PrefixPersistIdentity, SelectionTakesNewestSnapshotsWithChainsThenNewestBlocks) {
    const std::vector<std::vector<int>> chains = {{0, 1}, {0, 1, 2, 3}, {0, -1}};
    auto all = pp::select(6, chains, 10, 100, 0);
    EXPECT_EQ(all.n_blocks, 6u);
    EXPECT_EQ(all.snapshot, (std::vector<char>{1, 1, 0}));
    EXPECT_EQ(all.bytes, 260u);
    // 150 bytes: snapshot 1 (100 + 4 blocks) fits, snapshot 0 (100, blocks shared) does not, 1 newest block.
    auto capped = pp::select(6, chains, 10, 100, 150);
    EXPECT_EQ(capped.snapshot, (std::vector<char>{0, 1, 0}));
    EXPECT_EQ(capped.block, (std::vector<char>{1, 1, 1, 1, 0, 1}));
    EXPECT_EQ(capped.bytes, 150u);
    // Dense: blocks only, newest first.
    auto dense = pp::select(6, {}, 10, 0, 35);
    EXPECT_EQ(dense.block, (std::vector<char>{0, 0, 0, 1, 1, 1}));
}

// CPU throughput of one file (run with --gtest_also_run_disabled_tests): IMP_PP_BENCH_MIB, default 2048.
TEST(PrefixPersistFile, DISABLED_Throughput) {
    const char* env = std::getenv("IMP_PP_BENCH_MIB");
    const uint64_t mib = env ? std::strtoull(env, nullptr, 10) : 2048;
    constexpr uint64_t kBlock = 147456;  // Qwen3-8B F16 KV: 36 layers x 2 x 16 tokens x 8 heads x 128 x 2 B
    const uint64_t n = (mib << 20) / kBlock;
    const std::string path = TempFile("bench");
    const auto payload = Payload(kBlock, 5);
    auto t0 = std::chrono::steady_clock::now();
    {
        pp::Writer w;
        ASSERT_TRUE(w.open(path, kId, kBlock, 0));
        for (uint64_t i = 0; i < n; ++i)
            ASSERT_TRUE(w.add_block(i, payload.data()));
        ASSERT_TRUE(w.commit());
    }
    const double write_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    t0 = std::chrono::steady_clock::now();
    pp::Loaded f;
    std::string why;
    ASSERT_EQ(pp::read(path, kId, kBlock, 0, f, why), pp::ReadStatus::Ok) << why;
    const double read_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    const double mb = static_cast<double>(n * kBlock) / (1024.0 * 1024.0);
    std::printf(
        "prefix_persist bench: %llu blocks, %.0f MiB, write+fsync %.0f ms (%.0f MiB/s), read+verify %.0f ms "
        "(%.0f MiB/s)\n",
        static_cast<unsigned long long>(n), mb, write_ms, mb / (write_ms / 1000.0), read_ms,
        mb / (read_ms / 1000.0));
    std::remove(path.c_str());
}

}  // namespace
}  // namespace imp
