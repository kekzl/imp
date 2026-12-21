// Sampled constrained verify (row 125, runtime/spec_masked_rows.h) on a CPU: a toy FSM over an 8-token
// vocabulary, a deterministic toy model, the eager chain (mask, top_k, seeded draw per output index) as
// the reference. Speculation with masked rows must emit the eager tokens exactly, for every seed and any
// draft; the lazy scheme it replaces (draw unmasked, then mask-check) must not.

#include <gtest/gtest.h>

#include "runtime/spec_accept.h"
#include "runtime/spec_mask_econ.h"
#include "runtime/spec_masked_rows.h"

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace imp {
namespace {

constexpr int kVocab = 8;
constexpr int32_t kEos = 7;
constexpr int kTopK = 3;  // truncation after the mask, as the eager row sampler

// Toy FSM: 4 states; token t is legal in state s unless (t + s) % 3 == 0; EOS only in state 2.
bool legal(int s, int32_t t) { return t == kEos ? s == 2 : (t + s) % 3 != 0; }

struct ToyFsm {
    int state = 0;
    int masked_in = -1;  // state of the last mask()

    int snapshot() const { return state; }
    void restore(int s) { state = s; }
    void mask(std::vector<float>& row, int /*j*/) {
        masked_in = state;
        for (int t = 0; t < kVocab; ++t)
            if (!legal(state, t))
                row[static_cast<size_t>(t)] = -FLT_MAX;
    }
    bool last_mask_allows(int32_t t) const { return legal(masked_in, t); }
    void update(int32_t t) { state = (state + t) % 4; }
};

// Toy model: logits of the next token after `prefix`, a fixed function of the prefix.
std::vector<float> logits(const std::vector<int32_t>& prefix) {
    uint64_t h = 1469598103934665603ull;
    for (int32_t t : prefix)
        h = (h ^ static_cast<uint64_t>(t + 1)) * 1099511628211ull;
    std::vector<float> row(kVocab);
    for (int t = 0; t < kVocab; ++t) {
        const uint64_t x = (h ^ static_cast<uint64_t>(t * 7919)) * 6364136223846793005ull;
        row[static_cast<size_t>(t)] = (static_cast<float>((x >> 40) % 4000) / 1000.0f) - 2.0f;
    }
    return row;
}

// Row sampler: top_k of the (masked) row, softmax, one seeded draw.
int32_t draw(const std::vector<float>& row, unsigned seed) {
    std::vector<int32_t> ids(kVocab);
    std::iota(ids.begin(), ids.end(), 0);
    std::stable_sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) {
        return row[static_cast<size_t>(a)] > row[static_cast<size_t>(b)];
    });
    ids.resize(kTopK);
    const float mx = row[static_cast<size_t>(ids[0])];
    std::vector<double> p;
    double sum = 0.0;
    for (int32_t id : ids) {
        const float v = row[static_cast<size_t>(id)];
        p.push_back(v == -FLT_MAX ? 0.0 : std::exp(static_cast<double>(v - mx)));
        sum += p.back();
    }
    std::mt19937 rng(seed);
    double u = std::uniform_real_distribution<double>(0.0, sum)(rng);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (u < p[i])
            return ids[i];
        u -= p[i];
    }
    for (size_t i = ids.size(); i-- > 0;)
        if (p[i] > 0.0)
            return ids[i];
    return ids[0];
}

constexpr int kLen = 24;

// The eager chain: one masked, truncated, seeded draw per output index.
std::vector<int32_t> eager(unsigned base) {
    ToyFsm fsm;
    std::vector<int32_t> out;
    while (static_cast<int>(out.size()) < kLen) {
        std::vector<float> row = logits(out);
        fsm.mask(row, 0);
        const int32_t tok = draw(row, base + static_cast<unsigned>(out.size()));
        out.push_back(tok);
        fsm.update(tok);
        if (tok == kEos)
            break;
    }
    return out;
}

// Drafts: the eager continuation (accepted), a random token (often illegal or rejected) or a mix.
std::vector<int32_t> make_draft(const std::vector<int32_t>& out, const std::vector<int32_t>& oracle,
                                std::mt19937& rng) {
    std::vector<int32_t> d;
    const int n = std::uniform_int_distribution<int>(0, 4)(rng);
    for (int j = 0; j < n; ++j) {
        const size_t at = out.size() + static_cast<size_t>(j);
        const bool truthful = std::uniform_int_distribution<int>(0, 3)(rng) != 0;
        d.push_back(truthful && at < oracle.size()
                        ? oracle[at]
                        : std::uniform_int_distribution<int32_t>(0, kVocab - 1)(rng));
    }
    return d;
}

struct SpecStats {
    int steps = 0, accepted = 0, capped = 0;
};

// Speculation: rows masked along the drafts, all drawn, then the shared accept loop.
std::vector<int32_t> speculate(unsigned base, const std::vector<int32_t>& oracle, bool lazy,
                               SpecStats& stats) {
    ToyFsm fsm;
    std::mt19937 rng(base * 2654435761u);
    std::vector<int32_t> out;
    bool in_think = false;
    while (static_cast<int>(out.size()) < kLen && (out.empty() || out.back() != kEos)) {
        const std::vector<int32_t> draft = make_draft(out, oracle, rng);
        const int n_rows = static_cast<int>(draft.size()) + 1;
        std::vector<std::vector<float>> rows;
        for (int j = 0; j < n_rows; ++j) {
            std::vector<int32_t> ctx = out;
            ctx.insert(ctx.end(), draft.begin(), draft.begin() + j);
            rows.push_back(logits(ctx));
        }
        const int state0 = fsm.state;
        MaskedVerifyRows<ToyFsm> masked(fsm, draft, n_rows);
        if (!lazy)
            for (int j = 0; j < n_rows; ++j)
                masked.mask(rows[static_cast<size_t>(j)], j);
        masked.finish();
        EXPECT_EQ(fsm.state, state0) << "finish() restores the FSM";
        std::vector<int32_t> draws;
        for (int j = 0; j < n_rows; ++j)
            draws.push_back(draw(rows[static_cast<size_t>(j)], base + static_cast<unsigned>(out.size() + j)));
        if (lazy && !legal(fsm.state, draws[0])) {  // old scheme: row 0 masked out = one eager step
            std::vector<float> row = logits(out);
            fsm.mask(row, 0);
            const int32_t tok = draw(row, base + static_cast<unsigned>(out.size()));
            out.push_back(tok);
            fsm.update(tok);
            continue;
        }
        const auto emit = [&](int /*j*/, int32_t tok) {
            out.push_back(tok);
            fsm.update(tok);
            return tok == kEos || static_cast<int>(out.size()) >= kLen;
        };
        // lazy: the next row's draw checked in the state after the emitted tokens
        const auto extends = [&](int j) {
            return lazy ? legal(fsm.state, draws[static_cast<size_t>(j) + 1]) : masked.extends(j);
        };
        const SpecAccept acc = spec_accept_rows(draws.data(), draft.data(), static_cast<int>(draft.size()),
                                                n_rows, false, in_think, INT_MAX, emit, extends);
        stats.steps++;
        stats.accepted += acc.matched;
        stats.capped += !lazy && masked.masked() < n_rows ? 1 : 0;
    }
    return out;
}

}  // namespace

TEST(SpecMaskedRows, SpeculationEmitsTheEagerTokensForEverySeed) {
    SpecStats stats;
    for (unsigned base = 1; base <= 400; ++base) {
        const std::vector<int32_t> ref = eager(base);
        EXPECT_EQ(speculate(base, ref, /*lazy=*/false, stats), ref) << "seed base " << base;
    }
    // Not vacuous: drafts were accepted, and illegal drafts capped the masking.
    EXPECT_GT(stats.accepted, 1000);
    EXPECT_GT(stats.capped, 200);
}

TEST(SpecMaskedRows, LazyMaskCheckOfTheUnmaskedDrawIsNotExact) {
    SpecStats stats;
    int differ = 0;
    for (unsigned base = 1; base <= 400; ++base) {
        const std::vector<int32_t> ref = eager(base);
        differ += speculate(base, ref, /*lazy=*/true, stats) != ref ? 1 : 0;
    }
    EXPECT_GT(differ, 0) << "the control arm must tell the schemes apart";
}

TEST(SpecMaskedRows, MasksAlongTheDraftsAndStopsAtTheFirstIllegalOne) {
    ToyFsm fsm;
    // State 0: tokens 0, 3, 6 and EOS illegal. Draft 1 (legal, state -> 1), 2 (illegal in state 1:
    // (2 + 1) % 3 == 0), 4.
    const std::vector<int32_t> draft = {1, 2, 4};
    std::vector<std::vector<float>> rows(4, std::vector<float>(kVocab, 0.0f));
    {
        MaskedVerifyRows<ToyFsm> m(fsm, draft, 4);
        for (int j = 0; j < 4; ++j)
            m.mask(rows[static_cast<size_t>(j)], j);
        EXPECT_EQ(m.masked(), 2);  // row 0 (state 0) and row 1 (state 1), where draft[1] is illegal
        EXPECT_TRUE(m.extends(0));
        EXPECT_FALSE(m.extends(1));
        EXPECT_EQ(fsm.state, 1);  // advanced past draft[0] only
    }
    EXPECT_EQ(fsm.state, 0) << "destruction restores";
    for (int t = 0; t < kVocab; ++t) {
        EXPECT_EQ(rows[0][static_cast<size_t>(t)] == -FLT_MAX, !legal(0, t)) << t;
        EXPECT_EQ(rows[1][static_cast<size_t>(t)] == -FLT_MAX, !legal(1, t)) << t;
        EXPECT_EQ(rows[2][static_cast<size_t>(t)], 0.0f) << "unreachable row left unmasked";
    }
}

TEST(SpecMaskedRows, OutOfOrderRowStopsTheMasking) {
    ToyFsm fsm;
    const std::vector<int32_t> draft = {1, 1};
    std::vector<float> row(kVocab, 0.0f);
    MaskedVerifyRows<ToyFsm> m(fsm, draft, 3);
    m.mask(row, 1);  // row 0 skipped: row 1's state is unknown
    EXPECT_EQ(m.masked(), 0);
    EXPECT_FALSE(m.extends(0));
    EXPECT_EQ(std::count(row.begin(), row.end(), -FLT_MAX), 0);
}

// spec_mask_econ.h: n verifies of K drafts, each with the given row mask timings and host wall; e emitted
// per verify on average.
namespace {
MaskedVerifyTally tally(int n, int K, const std::vector<double>& rows_ms, double e, double wall) {
    MaskedVerifyTally t;
    const double sum = std::accumulate(rows_ms.begin(), rows_ms.end(), 0.0);
    const double max = *std::max_element(rows_ms.begin(), rows_ms.end());
    for (int i = 0; i < n; i++)
        masked_verify_count(t, {.drafted = K,
                                .masked = static_cast<int>(rows_ms.size()),
                                .emitted = 0,
                                .wall_ms = wall,
                                .mask_sum_ms = sum,
                                .mask_max_ms = max});
    t.emitted = std::llround(e * n);
    return t;
}
}  // namespace

// Without mask cost the verdict is the MTP guard's at the same floor, for every sample and emit rate.
TEST(MaskedVerifyEcon, FreeMasksReduceToTheMtpGuard) {
    for (int n : {1, 7, 8, 20}) {
        for (int K : {1, 2, 3}) {
            for (int emitted = 1; emitted <= 4 * n; emitted++) {
                MaskedVerifyTally t = tally(n, K, std::vector<double>(K + 1, 0.0), 0, 15.0);
                t.emitted = emitted;
                const float floor = mtp_econ_min_emit(n, K * n, -1.0f);
                const bool mtp = mtp_econ_uneconomic(n, emitted, static_cast<long long>(K) * n, floor);
                const float edge = static_cast<float>(n) * floor;
                if (std::abs(static_cast<float>(emitted) - edge) > 1e-3f) {  // < vs <= at the edge
                    EXPECT_EQ(masked_verify_uneconomic(t, -1.0f), mtp) << n << " " << K << " " << emitted;
                }
            }
        }
    }
}

// The GPU A/B before the cheap length mask (Qwen3.8-27B, mtp_k 2): ~15 ms verify, ~8 ms per host mask,
// 3 masked rows and 1.664 emitted per verify. 23.4 ms per token vs ~16.3 eager: doomed. The same
// verify at 0.7 ms per mask and 2.215 emitted: 7.7 vs ~9.0 ms, kept.
TEST(MaskedVerifyEcon, ExpensiveMasksFallBackToEagerCheapOnesKeepSpeculating) {
    const std::vector<double> slow(3, 8.0), cheap(3, 0.7);
    EXPECT_TRUE(masked_verify_uneconomic(tally(8, 2, slow, 1.664, 15.0 + 24.0), -1.0f));
    EXPECT_FALSE(masked_verify_uneconomic(tally(8, 2, cheap, 2.215, 15.0 + 2.1), -1.0f));
    // 8.55 ms per token: above the unmasked break-even (8.33), below it plus eager's own mask (9.03).
    EXPECT_FALSE(masked_verify_uneconomic(tally(8, 2, cheap, 2.0, 15.0 + 2.1), -1.0f));
    // Below the sample, with the guard off (mtp_econ_min_emit 0), or with one masked row per verify
    // (no row without the forward wait), never.
    EXPECT_FALSE(masked_verify_uneconomic(tally(7, 2, slow, 1.664, 15.0 + 24.0), -1.0f));
    EXPECT_FALSE(masked_verify_uneconomic(tally(8, 2, slow, 1.664, 15.0 + 24.0), 0.0f));
    EXPECT_FALSE(masked_verify_uneconomic(tally(8, 2, {15.0}, 1.0, 30.0), -1.0f));
}

// tool_required on the GPU (baa27780, req 222): 10 verifies, 28 emitted, 30 masked rows, 152.1 ms wall of
// which 139.1 ms in row masks, while the XML mask builds in 1.14 ms on the CPU: one row per verify waits
// for the forward. Slowest row dropped: 1.2 ms per row, eager ~7.65 vs 5.43 ms per token, kept. Pricing
// all rows at their mean 4.64 ms doomed it (tool_required 139.58 -> 114.17 tok/s).
TEST(MaskedVerifyEcon, ToolCallRowWaitingForTheForwardIsNotMaskCost) {
    EXPECT_FALSE(masked_verify_uneconomic(tally(10, 2, {11.5, 1.2, 1.2}, 2.8, 15.21), -1.0f));
    EXPECT_TRUE(masked_verify_uneconomic(tally(10, 2, {4.637, 4.637, 4.637}, 2.8, 15.21), -1.0f));
}

}  // namespace imp
