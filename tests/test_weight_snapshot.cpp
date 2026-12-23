// Suspend-to-RAM weight snapshot plumbing, CPU-only: key canonicalization, /proc/meminfo
// parsing, WeightUploadLog record/evict semantics, pending-arm slot. D2H capture + warm
// restore need a GPU + real model (test_suspend_resume.cpp).

#include <gtest/gtest.h>

#include "core/tensor.h"
#include "memory/weight_snapshot.h"

#include <cstdint>

namespace {

using imp::make_weight_key;
using imp::parse_cgroup_headroom;
using imp::parse_meminfo_available;
using imp::Tensor;
using imp::QType;
using imp::WeightUploadLog;

TEST(WeightKeyTest, CanonicalFormats) {
    char buf[96];
    EXPECT_STREQ(make_weight_key(buf, "wq", 5), "L5.wq");
    EXPECT_STREQ(make_weight_key(buf, "expert_w_gate.7", 12), "L12.expert_w_gate.7");
    EXPECT_STREQ(make_weight_key(buf, "tok_emb", -1), "tok_emb");
    EXPECT_STREQ(make_weight_key(buf, "q_norm", imp::kMtpKeyLayer), "mtp.q_norm");
}

TEST(MeminfoParseTest, ParsesMemAvailable) {
    EXPECT_EQ(parse_meminfo_available("MemTotal:       65536000 kB\n"
                                      "MemFree:         1234 kB\n"
                                      "MemAvailable:   32768000 kB\n"),
              32768000ull * 1024);
    // Leading lines missing / label absent → 0 (gate degrades to "no check").
    EXPECT_EQ(parse_meminfo_available("MemTotal: 1 kB\nMemFree: 1 kB\n"), 0u);
    // Malformed digits → 0.
    EXPECT_EQ(parse_meminfo_available("MemAvailable:   garbage kB\n"), 0u);
    EXPECT_EQ(parse_meminfo_available(""), 0u);
}

TEST(CgroupHeadroomTest, LimitMinusNonReclaimable) {
    // docker run --memory=8g, 1 GiB charged, no page cache: 7 GiB left, not the host's
    // MemAvailable.
    EXPECT_EQ(parse_cgroup_headroom("8589934592\n", "1073741824\n", ""), 7ull << 30);
    // The measured case: a 70 GiB container after a model load is at its limit, but 68.9
    // GiB of that is mmap'd checkpoint the kernel can drop. Headroom is what anon holds.
    EXPECT_EQ(parse_cgroup_headroom("75161927680\n", "75160621056\n",
                                    "anon 751619276\nfile 73970352128\ninactive_file 1\n"),
              75161927680ull - (75160621056ull - 73970352128ull));
    // "file" must not match "inactive_file" on the line above it.
    EXPECT_EQ(parse_cgroup_headroom("8589934592\n", "4294967296\n",
                                    "inactive_file 4294967296\nfile 2147483648\n"),
              8589934592ull - (4294967296ull - 2147483648ull));
    // 0 means "no ceiling to report", so a cgroup with nothing left reports 1, not 0.
    EXPECT_EQ(parse_cgroup_headroom("8589934592\n", "8589934592\n", "file 0\n"), 1u);
    EXPECT_EQ(parse_cgroup_headroom("8589934592\n", "9000000000\n", ""), 1u);
    // cgroup v2 unlimited, v1's near-int64 sentinel, and missing files: no ceiling.
    EXPECT_EQ(parse_cgroup_headroom("max\n", "1073741824\n", ""), 0u);
    EXPECT_EQ(parse_cgroup_headroom("9223372036854771712\n", "1073741824\n", ""), 0u);
    EXPECT_EQ(parse_cgroup_headroom("", "", ""), 0u);
    // An unreadable current file charges nothing: the limit itself still caps the answer.
    EXPECT_EQ(parse_cgroup_headroom("8589934592\n", "", ""), 8ull << 30);
}

TEST(MeminfoParseTest, ParsesMemTotalAndCgroupLimit) {
    EXPECT_EQ(imp::parse_meminfo_total("MemTotal:       81788928 kB\nMemAvailable: 1 kB\n"),
              81788928ull * 1024);
    EXPECT_EQ(imp::parse_meminfo_total("MemAvailable: 1 kB\n"), 0u);
    EXPECT_EQ(imp::parse_cgroup_limit("25769803776\n"), 24ull << 30);
    EXPECT_EQ(imp::parse_cgroup_limit("max\n"), 0u);
    EXPECT_EQ(imp::parse_cgroup_limit("9223372036854771712\n"), 0u);  // v1 "no limit"
    EXPECT_EQ(imp::parse_cgroup_limit(""), 0u);
}

TEST(HostRamHeadroomTest, SixGiBFloorOrTenPercent) {
    EXPECT_EQ(imp::host_ram_headroom_bytes(0), 6ull << 30);            // total unknown
    EXPECT_EQ(imp::host_ram_headroom_bytes(32ull << 30), 6ull << 30);  // 3.2 GiB < floor
    EXPECT_EQ(imp::host_ram_headroom_bytes(60ull << 30), 6ull << 30);  // exactly the floor
    EXPECT_EQ(imp::host_ram_headroom_bytes(128ull << 30), (128ull << 30) / 10);
    EXPECT_EQ(imp::host_ram_headroom_bytes(256ull << 30), (256ull << 30) / 10);
}

// Fake "device" allocations — the log never dereferences them.
struct FakeAllocs {
    alignas(16) uint8_t a1[256];
    alignas(16) uint8_t a2[64];
};

TEST(WeightUploadLogTest, RecordResolvesSizesAndOffsets) {
    FakeAllocs f;
    WeightUploadLog log;
    log.note_alloc(f.a1, sizeof(f.a1));
    log.note_alloc(f.a2, sizeof(f.a2));

    int64_t shape[4] = {8, 16, 0, 0};
    Tensor post(f.a1 + 32, QType::F16, 2, shape, /*on_device=*/true);  // interior data pointer
    post.scales = f.a2;                                                // scales in the second alloc

    const void* const allocs[] = {f.a1, f.a2};
    log.record("L0.wq", allocs, 2, post, QType::BF16, 128, 256);

    ASSERT_EQ(log.records().size(), 1u);
    const auto& rec = log.records()[0];
    EXPECT_EQ(rec.key, "L0.wq");
    ASSERT_EQ(rec.allocs.size(), 2u);
    EXPECT_EQ(rec.allocs[0].bytes, sizeof(f.a1));
    EXPECT_EQ(rec.allocs[1].bytes, sizeof(f.a2));
    EXPECT_EQ(rec.data_alloc, 0);
    EXPECT_EQ(rec.data_off, 32u);
    EXPECT_EQ(rec.scales_alloc, 1);
    EXPECT_EQ(rec.scales_off, 0u);
    EXPECT_EQ(rec.src_qtype, QType::BF16);
    EXPECT_EQ(rec.src_numel, 128);
    EXPECT_FALSE(rec.dead);
    EXPECT_EQ(log.live_bytes(), sizeof(f.a1) + sizeof(f.a2));
}

TEST(WeightUploadLogTest, UnknownAllocSizeSkipsRecord) {
    FakeAllocs f;
    WeightUploadLog log;  // note_alloc never called → size unknown
    int64_t shape[4] = {4, 4, 0, 0};
    Tensor post(f.a1, QType::F16, 2, shape, true);
    const void* const allocs[] = {f.a1};
    log.record("L0.wq", allocs, 1, post, QType::F16, 16, 32);
    EXPECT_TRUE(log.records().empty());
}

TEST(WeightUploadLogTest, DataOutsideAllocationsSkipsRecord) {
    FakeAllocs f;
    WeightUploadLog log;
    log.note_alloc(f.a1, sizeof(f.a1));
    int64_t shape[4] = {4, 4, 0, 0};
    Tensor post(f.a2, QType::F16, 2, shape, true);  // data not backed by a1
    const void* const allocs[] = {f.a1};
    log.record("L0.wq", allocs, 1, post, QType::F16, 16, 32);
    EXPECT_TRUE(log.records().empty());
}

// 3 MTP modules shared one key: a warm start gave all 3 the last one's weights (accepted drafts 62.7 % -> 1.2
// %).
TEST(WeightUploadLogTest, KeyOfTwoLiveTensorsIsNotCached) {
    FakeAllocs f;
    WeightUploadLog log;
    log.note_alloc(f.a1, sizeof(f.a1));
    log.note_alloc(f.a2, sizeof(f.a2));
    int64_t shape[4] = {4, 4, 0, 0};
    for (uint8_t* p : {f.a1, f.a2, f.a1}) {
        const Tensor post(p, QType::F16, 2, shape, true);
        const void* const allocs[] = {p};
        log.record("mtp.hc_norm", allocs, 1, post, QType::F16, 16, 32);
    }
    ASSERT_EQ(log.records().size(), 1u);
    EXPECT_TRUE(log.records()[0].dead);
    EXPECT_EQ(log.live_bytes(), 0u);
}

TEST(WeightUploadLogTest, SameKeyReplacesADroppedTensor) {
    FakeAllocs f;
    WeightUploadLog log;
    log.note_alloc(f.a1, sizeof(f.a1));
    log.note_alloc(f.a2, sizeof(f.a2));
    int64_t shape[4] = {4, 4, 0, 0};
    Tensor post1(f.a1, QType::F16, 2, shape, true);
    Tensor post2(f.a2, QType::F16, 2, shape, true);
    const void* const allocs1[] = {f.a1};
    const void* const allocs2[] = {f.a2};
    log.record("L0.wq", allocs1, 1, post1, QType::F16, 16, 32);
    log.evict_ptr(f.a1);
    log.record("L0.wq", allocs2, 1, post2, QType::F16, 16, 32);
    ASSERT_EQ(log.records().size(), 1u);
    EXPECT_EQ(log.records()[0].allocs[0].ptr, static_cast<void*>(f.a2));
}

TEST(WeightUploadLogTest, EvictMarksDeadAndDropsLiveBytes) {
    FakeAllocs f;
    WeightUploadLog log;
    log.note_alloc(f.a1, sizeof(f.a1));
    log.note_alloc(f.a2, sizeof(f.a2));
    int64_t shape[4] = {4, 4, 0, 0};
    Tensor p1(f.a1, QType::F16, 2, shape, true);
    Tensor p2(f.a2, QType::F16, 2, shape, true);
    const void* const allocs1[] = {f.a1};
    const void* const allocs2[] = {f.a2};
    log.record("L0.wq", allocs1, 1, p1, QType::F16, 16, 32);
    log.record("L0.wk", allocs2, 1, p2, QType::F16, 16, 32);
    EXPECT_EQ(log.live_bytes(), sizeof(f.a1) + sizeof(f.a2));

    log.evict_ptr(f.a1);
    ASSERT_EQ(log.records().size(), 2u);
    EXPECT_TRUE(log.records()[0].dead);
    EXPECT_FALSE(log.records()[1].dead);
    EXPECT_EQ(log.live_bytes(), sizeof(f.a2));

    log.evict_ptr(nullptr);  // no-op
    EXPECT_EQ(log.live_bytes(), sizeof(f.a2));
}

TEST(WeightUploadLogTest, RawFromSourceHeuristic) {
    FakeAllocs f;
    WeightUploadLog log;
    log.note_alloc(f.a1, sizeof(f.a1));
    log.note_alloc(f.a2, sizeof(f.a2));
    int64_t shape[4] = {4, 4, 0, 0};

    // Verbatim h2d: one alloc, same qtype, byte count matches the source.
    Tensor raw_post(f.a1, QType::Q8_0, 2, shape, true);
    const void* const a1[] = {f.a1};
    log.record("L0.raw", a1, 1, raw_post, QType::Q8_0, 16, sizeof(f.a1));
    EXPECT_TRUE(log.records().back().raw_from_source);

    // Converted: qtype changed (BF16 -> F16 upload).
    Tensor conv_post(f.a2, QType::F16, 2, shape, true);
    const void* const a2[] = {f.a2};
    log.record("L0.conv", a2, 1, conv_post, QType::BF16, 16, sizeof(f.a2));
    EXPECT_FALSE(log.records().back().raw_from_source);

    // MXFP4 keeps qtype + byte count but reorders — excluded from "raw".
    Tensor mx_post(f.a1, QType::MXFP4, 2, shape, true);
    log.record("L0.mx", a1, 1, mx_post, QType::MXFP4, 16, sizeof(f.a1));
    EXPECT_FALSE(log.records().back().raw_from_source);

    // Split upload (two allocs, scales sidecar) is never raw.
    Tensor split_post(f.a1, QType::Q4_0, 2, shape, true);
    split_post.scales = f.a2;
    const void* const both[] = {f.a1, f.a2};
    log.record("L0.split", both, 2, split_post, QType::Q4_0, 16, sizeof(f.a1) + sizeof(f.a2));
    EXPECT_FALSE(log.records().back().raw_from_source);
}

TEST(WeightSnapshotArmSlotTest, ArmTakeDisarm) {
    // The slot stores a non-owning pointer; a dummy address is fine for the
    // slot mechanics (nothing dereferences it here).
    auto* fake = reinterpret_cast<imp::WeightSnapshot*>(0x1234);

    EXPECT_EQ(imp::weight_snapshot_take_armed(), nullptr);
    imp::weight_snapshot_arm(fake);
    EXPECT_EQ(imp::weight_snapshot_take_armed(), fake);
    EXPECT_EQ(imp::weight_snapshot_take_armed(), nullptr);  // consumed

    imp::weight_snapshot_arm(fake);
    imp::weight_snapshot_disarm(fake);
    EXPECT_EQ(imp::weight_snapshot_take_armed(), nullptr);

    // Disarm of a non-armed pointer leaves an armed one alone.
    imp::weight_snapshot_arm(fake);
    imp::weight_snapshot_disarm(reinterpret_cast<imp::WeightSnapshot*>(0x5678));
    EXPECT_EQ(imp::weight_snapshot_take_armed(), fake);
}

// AUDIT_ARCH_2026 F1-3: every index a warm-cache record carries into the
// restore comes out of the file. The record here is what the reader hands
// to the builder: two allocs of known size, a 4x4 F16 tensor at offset 32.
TEST(WeightRecordIndicesTest, FileSuppliedIndicesAreBoundsChecked) {
    imp::WeightUploadRecord rec;
    rec.allocs.push_back({nullptr, 1024});
    rec.allocs.push_back({nullptr, 64});
    int64_t shape[4] = {4, 4, 0, 0};
    rec.tensor = Tensor(nullptr, QType::F16, 2, shape, true);
    rec.data_alloc = 0;
    rec.data_off = 32;
    rec.scales_alloc = -1;

    std::string why;
    EXPECT_TRUE(imp::weight_record_indices_ok(rec, &why)) << why;
    rec.scales_alloc = 1;
    rec.scales_off = 16;
    EXPECT_TRUE(imp::weight_record_indices_ok(rec, &why)) << why;

    auto refused = [&](auto mutate, const char* what) {
        imp::WeightUploadRecord r = rec;
        mutate(r);
        std::string reason;
        EXPECT_FALSE(imp::weight_record_indices_ok(r, &reason)) << what;
        EXPECT_FALSE(reason.empty()) << what;
    };
    refused([](imp::WeightUploadRecord& r) { r.data_alloc = 0x7fffffff; }, "data_alloc past the table");
    refused([](imp::WeightUploadRecord& r) { r.data_alloc = -1; }, "negative data_alloc");
    refused([](imp::WeightUploadRecord& r) { r.data_off = 1024; }, "data_off at the end of the alloc");
    refused([](imp::WeightUploadRecord& r) { r.data_off = 1024 - 16; }, "tensor bytes run past the alloc");
    refused([](imp::WeightUploadRecord& r) { r.scales_alloc = 2; }, "scales_alloc past the table");
    refused([](imp::WeightUploadRecord& r) { r.scales_alloc = -7; }, "negative scales_alloc");
    refused([](imp::WeightUploadRecord& r) { r.scales_off = 64; }, "scales_off at the end of its alloc");
    refused([](imp::WeightUploadRecord& r) { r.tensor.ndim = 99; }, "ndim past kMaxDims");
    refused([](imp::WeightUploadRecord& r) { r.tensor.ndim = -1; }, "negative ndim");
    refused([](imp::WeightUploadRecord& r) { r.tensor.shape[0] = -4; }, "negative shape");
    refused(
        [](imp::WeightUploadRecord& r) {
            r.tensor.shape[0] = int64_t{1} << 40;
            r.tensor.shape[1] = int64_t{1} << 40;
        },
        "shape product overflows int64");
}

}  // namespace
