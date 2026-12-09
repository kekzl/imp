// Tier allocators: arena (T1/T2), block pool (T3), scratch stack (T4).
// MEMORY.md A2/A3.3/A3.4/A6, invariants V3-V6. CPU-only, exercised over FakeBackend.

#include <gtest/gtest.h>

#include "memory/arena.h"
#include "memory/block_pool.h"
#include "memory/fake_backend.h"
#include "memory/mem_account.h"
#include "memory/ssm_state.h"
#include "memory/vram_query.h"

#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace imp;

namespace {
constexpr size_t kMiB = 1024 * 1024;
}

// ── Arena (T1/T2) ─────────────────────────────────────────────────────

TEST(Arena, TakesAlignedAndTracksUsage) {
    FakeBackend be;
    ArenaAllocator arena;
    ASSERT_EQ(arena.open(be, 1 * kMiB, RegionTag::EnginePersistent), MemError::Ok);
    EXPECT_EQ(arena.capacity(), 1 * kMiB);

    auto a = arena.take<float>(1000);
    ASSERT_TRUE(a);
    EXPECT_EQ(a.size(), 1000u);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(a.data()) % 256, 0u);

    auto b = arena.take<float>(1000);
    ASSERT_TRUE(b);
    EXPECT_NE(a.data(), b.data()) << "two takes must not overlap";
    EXPECT_GE(reinterpret_cast<char*>(b.data()) - reinterpret_cast<char*>(a.data()),
              static_cast<ptrdiff_t>(1000 * sizeof(float)));

    EXPECT_GE(arena.used(), 2 * 1000 * sizeof(float));
    EXPECT_EQ(arena.used() + arena.remaining(), arena.capacity());
}

// The touch audit reads who took what: every take is recorded with its site, a failed take is not, and
// reset() starts the list again.
TEST(Arena, RecordsEveryTakeWithItsSite) {
    FakeBackend be;
    ArenaAllocator arena;
    ASSERT_EQ(arena.open(be, 1 * kMiB, RegionTag::EnginePersistent), MemError::Ok);
    EXPECT_TRUE(arena.takes().empty());
    const int line = __LINE__ + 1;
    auto a = arena.take_bytes(3000);
    auto b = arena.take<float>(100);
    ASSERT_TRUE(a);
    ASSERT_TRUE(b);
    EXPECT_FALSE(arena.take_bytes(2 * kMiB));  // does not fit
    const std::vector<ArenaAllocator::Take> t = arena.takes();
    ASSERT_EQ(t.size(), 2u);
    EXPECT_EQ(t[0].ptr, static_cast<const void*>(a.data()));
    EXPECT_EQ(t[0].bytes, 3000u);
    EXPECT_EQ(t[0].line, line);
    EXPECT_NE(std::string(t[0].file).find("test_memory_allocators.cpp"), std::string::npos);
    EXPECT_EQ(t[1].ptr, static_cast<const void*>(b.data()));
    EXPECT_EQ(t[1].bytes, 100 * sizeof(float));
    EXPECT_EQ(t[1].line, line + 1);
    EXPECT_NE(std::string(t[1].file).find("test_memory_allocators.cpp"), std::string::npos);
    arena.reset();
    EXPECT_TRUE(arena.takes().empty());
}

// note_range() tells the touch audit where a pool that charges through note() lies; drop_ranges()
// forgets one pool's ranges and leaves the others.
TEST(MemAccountRanges, ListedUntilTheirPoolDropsThem) {
    MemAccount& acc = MemAccount::instance();
    static int a = 0, b = 0, c = 0;
    const auto count = [&](const char* pool) {
        int n = 0;
        for (const MemAccount::Charged& r : acc.charged())
            n += std::string(r.pool) == pool;
        return n;
    };
    acc.note_range("range_test_a", &a, 64);
    acc.note_range("range_test_a", &b, 128);
    acc.note_range("range_test_b", &c, 256);
    acc.note_range("range_test_b", nullptr, 256);  // ignored
    acc.note_range("range_test_b", &b, 0);         // ignored: 0 bytes
    EXPECT_EQ(count("range_test_a"), 2);
    EXPECT_EQ(count("range_test_b"), 1);
    for (const MemAccount::Charged& r : acc.charged())
        if (r.ptr == &b) {
            EXPECT_EQ(r.bytes, 128u);
            EXPECT_STREQ(r.pool, "range_test_a");
        }
    acc.drop_ranges("range_test_a");
    EXPECT_EQ(count("range_test_a"), 0);
    EXPECT_EQ(count("range_test_b"), 1);
    acc.drop_ranges("range_test_b");
    EXPECT_EQ(count("range_test_b"), 0);
}

// AUDIT B13: arena-grow scratch pointers in compute/ are kernel PARAMETERS baked into
// captured CUDA graphs; the old cudaFree+cudaMalloc grow left a replayed graph reading a
// freed address. A grow must leave the previous slice valid and untouched.
TEST(Arena, GrowingATenantLeavesThePreviousSliceValidAndIntact) {
    FakeBackend be;
    ArenaAllocator arena;
    ASSERT_EQ(arena.open(be, 1 * kMiB, RegionTag::EnginePersistent), MemError::Ok);

    auto first = arena.take<uint8_t>(4096);
    ASSERT_TRUE(first);
    std::memset(first.data(), 0xA5, first.size());

    // The "grow": the tenant needs more, so it takes a second, larger slice and
    // drops its reference to the first. Nothing frees.
    auto grown = arena.take<uint8_t>(16384);
    ASSERT_TRUE(grown);
    std::memset(grown.data(), 0x5A, grown.size());

    const auto* f = reinterpret_cast<const uint8_t*>(first.data());
    const auto* g = reinterpret_cast<const uint8_t*>(grown.data());
    EXPECT_TRUE(g + grown.size() <= f || f + first.size() <= g)
        << "the grown slice overlaps the one a captured graph may still be reading";
    for (size_t i = 0; i < first.size(); ++i)
        ASSERT_EQ(f[i], 0xA5) << "byte " << i << " of the pre-grow slice was clobbered";

    // And the guard the tenants use to notice a model swap: close() bumps the
    // generation, so a cached pointer is recognised as stale rather than reused
    // over a released region.
    const uint64_t before = arena.generation();
    arena.close();
    ASSERT_EQ(arena.open(be, 1 * kMiB, RegionTag::EnginePersistent), MemError::Ok);
    EXPECT_NE(arena.generation(), before);
}

TEST(Arena, ExhaustionReturnsAnEmptySpanInsteadOfReachingForTheDriver) {
    FakeBackend be;
    ArenaAllocator arena;
    ASSERT_EQ(arena.open(be, 4096, RegionTag::ModelResident), MemError::Ok);

    ASSERT_TRUE(arena.take_bytes(4000));
    auto over = arena.take_bytes(4000);
    EXPECT_FALSE(over) << "exhaustion is a value the caller handles (I6)";
    EXPECT_EQ(be.stats().acquire_count, 1u) << "the arena must not go back to the backend";
}

// V3: an arena reset frees wholesale.
TEST(Arena, ResetFreesWholesaleAndBumpsTheGeneration) {
    FakeBackend be;
    ArenaAllocator arena;
    ASSERT_EQ(arena.open(be, 64 * 1024, RegionTag::ModelResident), MemError::Ok);

    const uint64_t gen0 = arena.generation();
    for (int i = 0; i < 50; ++i)
        ASSERT_TRUE(arena.take_bytes(512)) << "i=" << i;
    const size_t peak = arena.used();
    ASSERT_GT(peak, 0u);

    arena.reset();
    EXPECT_EQ(arena.used(), 0u) << "V3: nothing is attributable to the arena after reset";
    EXPECT_EQ(arena.high_water(), peak) << "the planner's number survives the reset";
    EXPECT_NE(arena.generation(), gen0)
        << "consumers caching derived pointers must be able to notice";
    EXPECT_EQ(be.stats().live_bytes, 64u * 1024) << "reset rewinds, it does not release";
}

TEST(Arena, CloseReleasesTheRegionAndIsIdempotent) {
    FakeBackend be;
    {
        ArenaAllocator arena;
        ASSERT_EQ(arena.open(be, 8192, RegionTag::EnginePersistent), MemError::Ok);
        EXPECT_EQ(be.stats().live_bytes, 8192u);
        arena.close();
        EXPECT_EQ(be.stats().live_bytes, 0u);
        arena.close();
    }
    EXPECT_EQ(be.stats().release_count, 1u) << "no double release";
}

TEST(Arena, OpenTwiceIsRejected) {
    FakeBackend be;
    ArenaAllocator arena;
    ASSERT_EQ(arena.open(be, 4096, RegionTag::Other), MemError::Ok);
    EXPECT_EQ(arena.open(be, 4096, RegionTag::Other), MemError::InvalidArgument);
}

TEST(Arena, PropagatesTheBackendsTypedFailure) {
    FakeBackend be(1 * kMiB);
    ArenaAllocator arena;
    EXPECT_EQ(arena.open(be, 8 * kMiB, RegionTag::ModelResident), MemError::OutOfMemory);
    EXPECT_FALSE(arena.is_open());
}

// ── BlockPool + BlockRef (T3) ─────────────────────────────────────────

TEST(BlockPool, AcquireAndReleaseAreBalanced) {
    FakeBackend be;
    BlockPool pool;
    ASSERT_EQ(pool.open(be, 1024, 8, RegionTag::KvBlockPool), MemError::Ok);
    EXPECT_EQ(pool.num_blocks(), 8);
    EXPECT_EQ(pool.free_count(), 8);

    {
        auto r = pool.acquire();
        ASSERT_TRUE(r);
        EXPECT_EQ(pool.free_count(), 7);
        EXPECT_EQ(pool.live_blocks(), 1);
        EXPECT_EQ(pool.total_refs(), 1u);
    }
    EXPECT_EQ(pool.free_count(), 8);
    EXPECT_EQ(pool.total_refs(), 0u);
}

TEST(BlockPool, BlocksAreDistinctNonOverlappingAndStable) {
    FakeBackend be;
    BlockPool pool;
    ASSERT_EQ(pool.open(be, 1024, 4, RegionTag::KvBlockPool), MemError::Ok);

    std::vector<BlockRef> refs;
    std::vector<void*> bases;
    for (int i = 0; i < 4; ++i) {
        refs.push_back(pool.acquire());
        ASSERT_TRUE(refs.back()) << "i=" << i;
        auto b = pool.block(refs.back().id());
        ASSERT_EQ(b.size(), 1024u);
        bases.push_back(b.data());
    }
    std::sort(bases.begin(), bases.end());
    EXPECT_EQ(std::unique(bases.begin(), bases.end()), bases.end()) << "block ids must not alias";

    // Address stability (I3): the same id resolves to the same pointer for the
    // pool's lifetime, which is what lets a captured graph bake it.
    for (const auto& r : refs)
        EXPECT_EQ(pool.block(r.id()).data(), pool.block(r.id()).data());
}

TEST(BlockPool, ExhaustionYieldsAnInvalidRefNotACrash) {
    FakeBackend be;
    BlockPool pool;
    ASSERT_EQ(pool.open(be, 256, 2, RegionTag::KvBlockPool), MemError::Ok);
    auto a = pool.acquire();
    auto b = pool.acquire();
    ASSERT_TRUE(a);
    ASSERT_TRUE(b);
    auto c = pool.acquire();
    EXPECT_FALSE(c) << "exhaustion is admission control's problem, not a fault (I6)";
    EXPECT_EQ(pool.free_count(), 0);
}

// The three-referent case from A5.1: sequence table + prefix cache + pin set.
TEST(BlockPool, ThreeReferentsAndTheBlockSurvivesUntilTheLastOneDrops) {
    FakeBackend be;
    BlockPool pool;
    ASSERT_EQ(pool.open(be, 512, 4, RegionTag::KvBlockPool), MemError::Ok);

    auto seq = pool.acquire();  // the owning sequence
    ASSERT_TRUE(seq);
    const int id = seq.id();

    auto prefix_cache = seq.share();  // content-addressed reuse
    auto pin = seq.share();           // agentic prefix pin
    EXPECT_EQ(pool.total_refs(), 3u);
    EXPECT_EQ(pool.free_count(), 3);

    // The sequence finishes (or is cancelled — same path). The block must NOT
    // return to the free list: the prefix cache and the pin still want it.
    seq.reset();
    EXPECT_EQ(pool.total_refs(), 2u);
    EXPECT_EQ(pool.free_count(), 3) << "still held by the cache and the pin";

    prefix_cache.reset();  // evicted from the hash table
    EXPECT_EQ(pool.free_count(), 3) << "still pinned";

    pin.reset();  // unpinned
    EXPECT_EQ(pool.free_count(), 4) << "last referent gone -> reclaimed";
    EXPECT_EQ(pool.total_refs(), 0u);

    auto again = pool.acquire();
    ASSERT_TRUE(again);
    EXPECT_EQ(again.id(), id) << "the id is reusable once it is genuinely free";
}

TEST(BlockRef, MoveTransfersTheRefWithoutChangingTheCount) {
    FakeBackend be;
    BlockPool pool;
    ASSERT_EQ(pool.open(be, 256, 2, RegionTag::KvBlockPool), MemError::Ok);

    auto a = pool.acquire();
    ASSERT_TRUE(a);
    const int id = a.id();

    BlockRef b = std::move(a);
    EXPECT_EQ(pool.total_refs(), 1u) << "a move is not a new referent";
    EXPECT_FALSE(a.valid());
    EXPECT_EQ(b.id(), id);

    b.reset();
    EXPECT_EQ(pool.total_refs(), 0u);
}

// V5: refcounts balance no matter where a request dies.
TEST(BlockPool, RefcountBalancesWhenAnExceptionUnwindsMidSequence) {
    FakeBackend be;
    BlockPool pool;
    ASSERT_EQ(pool.open(be, 256, 16, RegionTag::KvBlockPool), MemError::Ok);

    for (int fail_after = 0; fail_after < 8; ++fail_after) {
        try {
            std::vector<BlockRef> seq;
            std::vector<BlockRef> cache;
            for (int i = 0; i < 8; ++i) {
                seq.push_back(pool.acquire());
                if (!seq.back())
                    break;
                cache.push_back(seq.back().share());
                if (i == fail_after)
                    throw std::runtime_error("cancelled mid-prefill");
            }
        } catch (const std::exception&) {  // NOLINT(bugprone-empty-catch): the unwind is the test
            // The unwind is the whole mechanism: no free_sequence() to forget.
        }
        EXPECT_EQ(pool.total_refs(), 0u) << "fail_after=" << fail_after;
        EXPECT_EQ(pool.free_count(), 16) << "fail_after=" << fail_after;
    }
}

// V4: conservation under a randomised alloc/share/free workload.
TEST(BlockPool, ConservationUnderRandomisedChurn) {
    FakeBackend be;
    BlockPool pool;
    constexpr int kBlocks = 32;
    ASSERT_EQ(pool.open(be, 256, kBlocks, RegionTag::KvBlockPool), MemError::Ok);

    std::mt19937 rng(12345);
    std::vector<BlockRef> held;
    for (int step = 0; step < 5000; ++step) {
        const int op = static_cast<int>(rng() % 3);
        if (op == 0) {
            auto r = pool.acquire();
            if (r)
                held.push_back(std::move(r));
        } else if (op == 1 && !held.empty()) {
            held.push_back(held[rng() % held.size()].share());
        } else if (!held.empty()) {
            const size_t i = rng() % held.size();
            held.erase(held.begin() + static_cast<ptrdiff_t>(i));
        }
        ASSERT_EQ(pool.free_count() + pool.live_blocks(), kBlocks) << "step=" << step;
        ASSERT_GE(pool.total_refs(), static_cast<uint64_t>(pool.live_blocks())) << "step=" << step;
        ASSERT_EQ(pool.total_refs(), held.size()) << "step=" << step;
    }
    held.clear();
    EXPECT_EQ(pool.free_count(), kBlocks);
    EXPECT_EQ(pool.total_refs(), 0u);
}

TEST(BlockPool, OutOfRangeBlockIdYieldsAnEmptySpan) {
    FakeBackend be;
    BlockPool pool;
    ASSERT_EQ(pool.open(be, 256, 2, RegionTag::KvBlockPool), MemError::Ok);
    EXPECT_FALSE(pool.block(-1));
    EXPECT_FALSE(pool.block(2));
}

// ── Spans ─────────────────────────────────────────────────────────────

TEST(Span, StableWidensToDeviceSpanAndSubspansInheritTheGuarantee) {
    FakeBackend be;
    ArenaAllocator arena;
    ASSERT_EQ(arena.open(be, 4096, RegionTag::EnginePersistent), MemError::Ok);

    StableSpan<int32_t> s = arena.take<int32_t>(64);
    ASSERT_TRUE(s);

    DeviceSpan<int32_t> widened = s;  // implicit — dropping a guarantee is safe
    EXPECT_EQ(widened.data(), s.data());
    EXPECT_EQ(widened.size(), s.size());

    StableSpan<int32_t> tail = s.subspan(16, 16);
    EXPECT_EQ(tail.data(), s.data() + 16);
    EXPECT_EQ(tail.size(), 16u);

    // Clamped, not UB, when the caller over-asks.
    EXPECT_EQ(s.subspan(60, 999).size(), 4u);
    EXPECT_TRUE(s.subspan(999, 1).empty());
    EXPECT_EQ(s.first(8).size(), 8u);
}

// I3: no DeviceSpan->StableSpan conversion and no public StableSpan(T*,size_t) exist, so a
// relocatable buffer cannot reach a graph-capturable kernel wrapper. Compile-time guard
// against a future refactor silently reopening this.
static_assert(!std::is_convertible_v<DeviceSpan<int>, StableSpan<int>>,
              "a relocatable view must never convert to a stability guarantee");
static_assert(std::is_convertible_v<StableSpan<int>, DeviceSpan<int>>,
              "dropping the guarantee must stay ergonomic");
static_assert(!std::is_constructible_v<StableSpan<int>, int*, size_t>,
              "StableSpan must not be constructible from a raw pointer");

// ── Lazy arena (vram.lazy_commit) ─────────────────────────────────────

TEST(ArenaLazy, OpenCommitsNothingUntilATakeReachesIn) {
    FakeBackend be;
    ArenaAllocator arena;
    const size_t ledger0 = vram_reserved_uncommitted_bytes();
    ASSERT_EQ(arena.open(be, 1 * kMiB, RegionTag::EnginePersistent, /*lazy=*/true), MemError::Ok);
    EXPECT_TRUE(arena.lazy());
    EXPECT_EQ(arena.capacity(), 1 * kMiB);
    EXPECT_EQ(arena.committed(), 0u);
    EXPECT_EQ(vram_reserved_uncommitted_bytes(), ledger0 + 1 * kMiB)
        << "the reservation is charged, not backed";

    auto a = arena.take_bytes(5000);
    ASSERT_TRUE(a);
    EXPECT_EQ(arena.committed(), 2 * FakeBackend::kGranularity) << "prefix rounded up to the granule";
    EXPECT_EQ(vram_reserved_uncommitted_bytes(), ledger0 + 1 * kMiB - 2 * FakeBackend::kGranularity);

    auto b = arena.take_bytes(1000);
    ASSERT_TRUE(b);
    EXPECT_EQ(arena.committed(), 2 * FakeBackend::kGranularity)
        << "a take inside the committed prefix commits nothing";
    EXPECT_EQ(arena.used() + arena.remaining(), arena.capacity());

    arena.close();
    EXPECT_EQ(vram_reserved_uncommitted_bytes(), ledger0)
        << "close returns the uncommitted rest to the ledger";
}

TEST(ArenaLazy, FallsBackToAFixedRegionWithoutAGrowableBackend) {
    FakeBackend be(/*capacity_bytes=*/0, /*growable=*/false);
    ArenaAllocator arena;
    const size_t ledger0 = vram_reserved_uncommitted_bytes();
    ASSERT_EQ(arena.open(be, 64 * 1024, RegionTag::EnginePersistent, /*lazy=*/true), MemError::Ok);
    EXPECT_FALSE(arena.lazy());
    EXPECT_EQ(arena.committed(), arena.capacity());
    EXPECT_EQ(vram_reserved_uncommitted_bytes(), ledger0);
}

TEST(ArenaLazy, ExhaustionAtTheReservationIsAValue) {
    FakeBackend be;
    ArenaAllocator arena;
    ASSERT_EQ(arena.open(be, 4096, RegionTag::EnginePersistent, /*lazy=*/true), MemError::Ok);
    ASSERT_TRUE(arena.take_bytes(4000));
    EXPECT_FALSE(arena.take_bytes(4000));
    EXPECT_EQ(be.stats().acquire_count, 1u);
    arena.close();
}

// Lazy SSM/GDN state slab: payload (4608 B) is not a granule multiple, so the stride pads
// to 8192 while per_seq_bytes() stays the payload.

namespace {
struct LazySsm {
    SSMState st;
    bool ok = false;
    explicit LazySsm(Backend& be, int max_seqs, int n_reserved = 0) {
        ok = st.init(/*n_ssm_layers=*/2, max_seqs, /*conv_channels=*/64, /*conv_kernel=*/4, /*n_heads=*/2,
                     /*head_dim_ssm=*/8, /*state_size=*/17, QType::F32, /*alloc=*/nullptr, n_reserved, &be);
    }
};
constexpr size_t kSsmPayload = 4608;
constexpr size_t kSsmStride = 8192;
}  // namespace

TEST(SSMStateLazy, ReservesEverySlotAndCommitsNone) {
    FakeBackend be;
    const size_t ledger0 = vram_reserved_uncommitted_bytes();
    {
        LazySsm s(be, /*max_seqs=*/4);
        ASSERT_TRUE(s.ok);
        EXPECT_TRUE(s.st.lazy());
        EXPECT_EQ(s.st.per_seq_bytes(), kSsmPayload);
        EXPECT_EQ(s.st.slot_stride_bytes(), kSsmStride);
        EXPECT_EQ(s.st.reserved_bytes(), 4 * kSsmStride);
        EXPECT_EQ(s.st.committed_bytes(), 0u);
        EXPECT_EQ(s.st.committed_slots(), 0);
        EXPECT_EQ(vram_reserved_uncommitted_bytes(), ledger0 + 4 * kSsmStride);
    }
    EXPECT_EQ(vram_reserved_uncommitted_bytes(), ledger0)
        << "destruction returns the reservation to the ledger";
}

TEST(SSMStateLazy, EnsureSlotCommitsThatSlotOnly) {
    FakeBackend be;
    const size_t ledger0 = vram_reserved_uncommitted_bytes();
    LazySsm s(be, /*max_seqs=*/4);
    ASSERT_TRUE(s.ok);
    // Slot 0: the fake commits ranges as a prefix, so the first slot is the
    // one whose committed delta equals one stride exactly.
    ASSERT_TRUE(s.st.ensure_slot(0));
    EXPECT_EQ(s.st.committed_slots(), 1);
    EXPECT_EQ(s.st.committed_bytes(), kSsmStride);
    EXPECT_TRUE(s.st.slot_committed(0));
    EXPECT_FALSE(s.st.slot_committed(1));
    EXPECT_FALSE(s.st.slot_committed(3));
    EXPECT_EQ(vram_reserved_uncommitted_bytes(), ledger0 + 3 * kSsmStride);
    // Idempotent.
    ASSERT_TRUE(s.st.ensure_slot(0));
    EXPECT_EQ(s.st.committed_slots(), 1);
    // Addressing steps by the padded stride, layers by the payload layout.
    auto* base = static_cast<char*>(s.st.seq_base(2));
    EXPECT_EQ(base, static_cast<char*>(s.st.seq_base(0)) + 2 * kSsmStride);
    EXPECT_EQ(static_cast<char*>(s.st.conv_state(2, 1)), base + 2304);
    EXPECT_EQ(static_cast<char*>(s.st.h_state(2, 0)), base + 1024);
    // Out of range is refused, not committed.
    EXPECT_FALSE(s.st.ensure_slot(4));
    EXPECT_FALSE(s.st.ensure_slot(-1));
    // A reset of an uncommitted slot is a no-op (there is nothing to zero).
    s.st.reset_sequence(3, nullptr);
    EXPECT_EQ(s.st.committed_slots(), 1);
}

TEST(SSMStateLazy, ReservedSlotsCommitAtInit) {
    FakeBackend be;
    // A charge of its own, so a ledger that ends below its start shows (the reading floors at 0).
    const std::ptrdiff_t guard = 1 << 20;
    vram_reserved_uncommitted_add(guard);
    const size_t ledger0 = vram_reserved_uncommitted_bytes();
    {
        LazySsm s(be, /*max_seqs=*/3, /*n_reserved=*/1);
        ASSERT_TRUE(s.ok);
        EXPECT_EQ(s.st.reserved_slot(0), 3);
        EXPECT_TRUE(s.st.slot_committed(3));
        EXPECT_EQ(s.st.committed_slots(), 1);
        EXPECT_FALSE(s.st.slot_committed(0));
    }
    // The fake backend commits a prefix, 4 slots for the one asked: release books what was mapped.
    EXPECT_EQ(vram_reserved_uncommitted_bytes(), ledger0);
    vram_reserved_uncommitted_add(-guard);
}

// Flex slots: the plan charged 2 of 4 live slots, so the ledger holds 2 strides and a third live
// commit draws on none of it. allow_flex=false (a request waits for KV) refuses exactly that commit.
TEST(SSMStateLazy, FlexSlotsCarryNoCharge) {
    FakeBackend be;
    const std::ptrdiff_t guard = 1 << 20;
    vram_reserved_uncommitted_add(guard);
    const size_t ledger0 = vram_reserved_uncommitted_bytes();
    {
        SSMState st;
        ASSERT_TRUE(st.init(/*n_ssm_layers=*/2, /*max_sequences=*/4, /*conv_channels=*/64, /*conv_kernel=*/4,
                            /*n_heads=*/2, /*head_dim_ssm=*/8, /*state_size=*/17, QType::F32,
                            /*alloc=*/nullptr, /*n_reserved=*/0, &be, /*n_reserved_lazy=*/0,
                            /*extra_bytes_per_slot=*/0, /*n_flex=*/2));
        EXPECT_EQ(st.flex_slots(), 2);
        EXPECT_EQ(vram_reserved_uncommitted_bytes(), ledger0 + 2 * kSsmStride) << "2 planned slots pending";
        ASSERT_TRUE(st.ensure_slot(0, /*allow_flex=*/false));
        ASSERT_TRUE(st.ensure_slot(1, /*allow_flex=*/false));
        EXPECT_EQ(vram_reserved_uncommitted_bytes(), ledger0) << "both planned slots committed";
        EXPECT_EQ(st.flex_committed(), 0);
        EXPECT_FALSE(st.ensure_slot(2, /*allow_flex=*/false)) << "the third live slot is a flex slot";
        EXPECT_EQ(st.committed_slots(), 2);
        ASSERT_TRUE(st.ensure_slot(2));
        ASSERT_TRUE(st.ensure_slot(3));
        EXPECT_EQ(st.flex_committed(), 2);
        EXPECT_EQ(vram_reserved_uncommitted_bytes(), ledger0) << "a flex commit moves no charge";
        ASSERT_TRUE(st.ensure_slot(1, /*allow_flex=*/false)) << "a committed slot is not asked again";
    }
    EXPECT_EQ(vram_reserved_uncommitted_bytes(), ledger0) << "nothing pending leaves with the pool";
    vram_reserved_uncommitted_add(-guard);
}

// acquire() hands out the lowest free id, also after ids were freed out of order and after the
// pool grew: the grown tail stays unreferenced while a lower id is free.
TEST(BlockPoolSlots, TheLowestFreeIdGoesOutFirst) {
    BlockPool pool;
    ASSERT_EQ(pool.open_slots(8), MemError::Ok);
    std::vector<BlockRef> refs;
    for (int i = 0; i < 8; ++i) {
        refs.push_back(pool.acquire());
        ASSERT_EQ(refs.back().id(), i);
    }
    refs[5].reset();
    refs[2].reset();
    refs[6].reset();
    ASSERT_EQ(pool.grow_slots(12), MemError::Ok);
    BlockRef a = pool.acquire(), b = pool.acquire(), c = pool.acquire(), d = pool.acquire();
    EXPECT_EQ(a.id(), 2);
    EXPECT_EQ(b.id(), 5);
    EXPECT_EQ(c.id(), 6);
    EXPECT_EQ(d.id(), 8);
    EXPECT_EQ(pool.highest_live_block(), 8);
    EXPECT_EQ(pool.free_count() + pool.live_blocks(), pool.num_blocks());
}

// shrink_slots drops unreferenced ids above the new count and refuses when one is referenced;
// what is left still goes out lowest first, and the dropped ids never come back.
TEST(BlockPoolSlots, ShrinkDropsTheFreeTailOnly) {
    BlockPool pool;
    ASSERT_EQ(pool.open_slots(16), MemError::Ok);
    EXPECT_EQ(pool.highest_live_block(), -1);
    std::vector<BlockRef> refs;
    for (int i = 0; i < 10; ++i)
        refs.push_back(pool.acquire());
    EXPECT_EQ(pool.highest_live_block(), 9);
    EXPECT_EQ(pool.shrink_slots(9), MemError::InvalidArgument) << "id 9 is referenced";
    EXPECT_EQ(pool.shrink_slots(16), MemError::InvalidArgument) << "not below the current count";
    EXPECT_EQ(pool.num_blocks(), 16);
    refs[9].reset();
    refs[3].reset();
    ASSERT_EQ(pool.shrink_slots(9), MemError::Ok);
    EXPECT_EQ(pool.num_blocks(), 9);
    EXPECT_EQ(pool.free_count(), 1);
    EXPECT_EQ(pool.highest_live_block(), 8);
    BlockRef a = pool.acquire();
    EXPECT_EQ(a.id(), 3);
    EXPECT_FALSE(pool.acquire().valid()) << "ids 9..15 are gone";
    ASSERT_EQ(pool.grow_slots(11), MemError::Ok);
    BlockRef b = pool.acquire();
    EXPECT_EQ(b.id(), 9);
}
