// Mixed-adapter batches (roadmap row 129), CPU lane: the slot pool, the server admission gate, the
// per-row slot map, the device byte sizes, the BGMV host twin against a double-precision reference, and
// the server.lora_batch_adapters key. The kernel against the twin: tests/test_lora_rows.cpp (GPU).
#include <gtest/gtest.h>

#include "compute/lora_rows_ref.h"
#include "core/fp_bits.h"
#include "lora/lora_batch.h"
#include "runtime/config.h"

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace imp {
namespace {

TEST(LoraBatchSlots, ConfiguredCountMapsToSlots) {
    EXPECT_EQ(lora_batch_slots(0), 0);
    EXPECT_EQ(lora_batch_slots(1), 0);  // the default: single-adapter engine
    EXPECT_EQ(lora_batch_slots(2), 2);
    EXPECT_EQ(lora_batch_slots(16), 16);
    EXPECT_EQ(lora_batch_slots(1000), kLoraBatchSlotsMax);
}

TEST(LoraBatchSlots, PoolAssignsReleasesAndRefusesWhenFull) {
    LoraSlotPool pool(2);
    EXPECT_EQ(pool.capacity(), 2);
    EXPECT_EQ(pool.assign(0), -1);  // base model: no slot
    EXPECT_EQ(pool.assign(3), 0);
    EXPECT_EQ(pool.assign(3), 0);  // idempotent
    EXPECT_EQ(pool.assign(7), 1);
    EXPECT_EQ(pool.assign(9), -1);  // full
    EXPECT_EQ(pool.used(), 2);
    pool.release(3);
    EXPECT_EQ(pool.slot_of(3), -1);
    EXPECT_EQ(pool.assign(9), 0);  // the freed slot is reused, ids are not
    EXPECT_EQ(pool.slot_of(7), 1);
    pool.release(42);  // unknown id: no-op
    EXPECT_EQ(pool.used(), 2);
}

TEST(LoraBatchGate, SingleAdapterEngineKeepsTheBarrier) {
    // want == active: admit; another adapter with work in flight: wait; idle: switch first.
    EXPECT_EQ(lora_gate(false, 2, 2, true, true), LoraGate::kAdmit);
    EXPECT_EQ(lora_gate(false, 0, 0, false, true), LoraGate::kAdmit);
    EXPECT_EQ(lora_gate(false, 2, 1, true, true), LoraGate::kWait);
    EXPECT_EQ(lora_gate(false, 0, 1, false, true), LoraGate::kWait);
    EXPECT_EQ(lora_gate(false, 2, 1, true, false), LoraGate::kSwitch);
    // An unloaded id still goes through lora_set (it refuses), as before row 129.
    EXPECT_EQ(lora_gate(false, 5, 1, false, false), LoraGate::kSwitch);
}

TEST(LoraBatchGate, MixedEngineAdmitsEveryLoadedAdapterTogether) {
    for (const bool in_flight : {false, true}) {
        EXPECT_EQ(lora_gate(true, 0, 1, false, in_flight), LoraGate::kAdmit);
        EXPECT_EQ(lora_gate(true, 2, 1, true, in_flight), LoraGate::kAdmit);
        EXPECT_EQ(lora_gate(true, 1, 1, true, in_flight), LoraGate::kAdmit);
        EXPECT_EQ(lora_gate(true, 5, 1, false, in_flight), LoraGate::kRefuse);
    }
}

TEST(LoraBatchRows, OneRowPerRequestForDecode) {
    LoraSlotPool pool(4);
    ASSERT_EQ(pool.assign(1), 0);
    ASSERT_EQ(pool.assign(2), 1);
    const std::vector<int> ids{1, 2, 0, 2, 1, 9};
    std::vector<int> rows;
    lora_rows_fill(pool, ids, {}, /*default_id=*/0, rows);
    EXPECT_EQ(rows, (std::vector<int>{0, 1, -1, 1, 0, -1}));  // 9 is not loaded: base row
}

TEST(LoraBatchRows, SegmentsForRaggedPrefillAndVerifyGroups) {
    LoraSlotPool pool(4);
    ASSERT_EQ(pool.assign(4), 0);
    ASSERT_EQ(pool.assign(6), 1);
    std::vector<int> rows;
    const std::vector<int> ids{6, 0, 4};
    const std::vector<int> lens{3, 2, 1};  // two prompt chunks and one decode rider
    lora_rows_fill(pool, ids, lens, 0, rows);
    EXPECT_EQ(rows, (std::vector<int>{1, 1, 1, -1, -1, 0}));
    // A C-API default adapter covers requests that name none.
    lora_rows_fill(pool, ids, lens, /*default_id=*/4, rows);
    EXPECT_EQ(rows, (std::vector<int>{1, 1, 1, 0, 0, 0}));
}

TEST(LoraBatchRows, DeviceBytesArePlannedFromShapes) {
    // Qwen3-8B: 36 layers x 12 projections x 8 slots x 24 B; 4 row buffers of 8192 ints.
    EXPECT_EQ(lora_batch_table_bytes(36, 8), 36u * 12u * 8u * 24u);
    EXPECT_EQ(lora_batch_rows_bytes(4, 8192), 4u * 8192u * 4u);
    EXPECT_EQ(lora_batch_table_bytes(0, 8), 0u);
}

std::vector<uint16_t> rnd_half(size_t n, float scale, uint32_t seed) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<uint16_t> v(n);
    for (uint16_t& x : v)
        x = float_to_half(d(g));
    return v;
}

// Two adapters of different rank, one without the projection, base rows in between: each row gets its
// own adapter's delta (double reference, one fp16 ulp of slack) and base rows keep their bits.
TEST(LoraBatchHostTwin, MixedRowsMatchTheirOwnAdapter) {
    const int K = 264, N = 70, ldx = K + 8, ldy = N + 3, rows = 7;
    const int r0 = 16, r1 = 8;
    const auto A0 = rnd_half(static_cast<size_t>(r0) * K, 0.05f, 1),
               B0 = rnd_half(static_cast<size_t>(N) * r0, 0.05f, 2);
    const auto A1 = rnd_half(static_cast<size_t>(r1) * K, 0.05f, 3),
               B1 = rnd_half(static_cast<size_t>(N) * r1, 0.05f, 4);
    const auto x = rnd_half(static_cast<size_t>(rows) * ldx, 1.0f, 5);
    const auto y0 = rnd_half(static_cast<size_t>(rows) * ldy, 0.5f, 6);
    const std::vector<LoraSlotPairHost> table{{A0.data(), B0.data(), r0, 2.0f},
                                              {A1.data(), B1.data(), r1, 0.5f},
                                              {}};  // slot 2: adapter without this projection
    const std::vector<int> slot{0, 1, -1, 2, 1, 0, -1};
    auto y = y0;
    lora_gather_rows_host(table, slot, K, N, x.data(), ldx, y.data(), ldy);

    int bad = 0;
    for (int i = 0; i < rows; ++i) {
        const int s = slot[static_cast<size_t>(i)];
        for (int c = 0; c < ldy; ++c) {
            const size_t at = (static_cast<size_t>(i) * ldy) + c;
            if (s < 0 || s == 2 || c >= N) {
                bad += y[at] != y0[at];  // untouched: base row, absent pair, pad columns
                continue;
            }
            const LoraSlotPairHost& p = table[static_cast<size_t>(s)];
            double acc = 0.0;
            for (int k = 0; k < p.r; ++k) {
                double t = 0.0;
                for (int j = 0; j < K; ++j)
                    t += static_cast<double>(half_to_float(p.A[(static_cast<size_t>(k) * K) + j])) *
                         half_to_float(x[(static_cast<size_t>(i) * ldx) + j]);
                acc += static_cast<double>(half_to_float(p.B[(static_cast<size_t>(c) * p.r) + k])) * t;
            }
            const double want = half_to_float(y0[at]) + (p.scale * acc);
            const double got = half_to_float(y[at]);
            bad += std::fabs(got - want) > (1e-3 + (std::fabs(want) * 2e-3));
        }
    }
    EXPECT_EQ(bad, 0);
}

// A row's bits do not depend on its neighbours: the same row alone equals the row inside a mixed batch.
TEST(LoraBatchHostTwin, RowBitsIndependentOfTheBatch) {
    const int K = 128, N = 40, rows = 5;
    const auto A0 = rnd_half(static_cast<size_t>(8) * K, 0.05f, 11),
               B0 = rnd_half(static_cast<size_t>(N) * 8, 0.05f, 12);
    const auto A1 = rnd_half(static_cast<size_t>(4) * K, 0.05f, 13),
               B1 = rnd_half(static_cast<size_t>(N) * 4, 0.05f, 14);
    const std::vector<LoraSlotPairHost> table{{A0.data(), B0.data(), 8, 1.0f},
                                              {A1.data(), B1.data(), 4, 1.5f}};
    const auto x = rnd_half(static_cast<size_t>(rows) * K, 1.0f, 15);
    const auto y0 = rnd_half(static_cast<size_t>(rows) * N, 0.5f, 16);
    const std::vector<int> slot{1, 0, 0, 1, 0};
    auto batch = y0;
    lora_gather_rows_host(table, slot, K, N, x.data(), K, batch.data(), N);
    for (int i = 0; i < rows; ++i) {
        std::vector<uint16_t> alone(y0.begin() + (i * N), y0.begin() + ((i + 1) * N));
        const std::vector<int> one{slot[static_cast<size_t>(i)]};
        lora_gather_rows_host(table, one, K, N, x.data() + (static_cast<size_t>(i) * K), K, alone.data(), N);
        for (int c = 0; c < N; ++c)
            ASSERT_EQ(alone[static_cast<size_t>(c)], batch[(static_cast<size_t>(i) * N) + c]) << "row " << i;
    }
}

TEST(LoraBatchConfig, KeyDefaultsToOneAdapterAndParses) {
    RuntimeConfig cfg;
    EXPECT_EQ(cfg.server.lora_batch_adapters, 1);
    EXPECT_TRUE(cfg.apply_overrides({"server.lora_batch_adapters=8"}).empty());
    EXPECT_EQ(cfg.server.lora_batch_adapters, 8);
    EXPECT_EQ(lora_batch_slots(cfg.server.lora_batch_adapters), 8);
    EXPECT_EQ(cfg.apply_overrides({"server.lora_batch_adapters=two"}).size(), 1u);
    EXPECT_EQ(cfg.server.lora_batch_adapters, 8);
}

}  // namespace
}  // namespace imp
