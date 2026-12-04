// Inkling2-Loop decode across slots (InklingForward::run_peers): one call with one row per sequence against
// one run() per slot. Slots in one slab, full-attention K/V in one pool behind a block table per slot, as
// the engine has them. Needs IMP_TEST_MODEL_INKLING only (synthetic prompts, greedy tokens of the run per
// slot); runs in the test-compute process that loads the checkpoint once.

#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>
#include <vector>

#include "compute/inkling_ops.h"
#include "exec/inkling_forward.h"
#include "exec/inkling_kv_layout.h"
#include "exec/inkling_slab_layout.h"
#include "inkling_fixture.h"

using namespace imp;
using namespace imp::inkling_test;

namespace {

// |a - b|^2 and |b|^2, accumulated.
struct Err {
    double num = 0.0, den = 0.0;
    void add(const float* a, const float* b, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            num += (static_cast<double>(a[i]) - b[i]) * (static_cast<double>(a[i]) - b[i]);
            den += static_cast<double>(b[i]) * b[i];
        }
    }
    double rel() const { return std::sqrt(num / (den + 1e-30)); }
};

// logits[v] = unembed[v] . x (fp16 rows, fp32 sums): the greedy pick without the softcap.
__global__ void head_k(const half* unembed, const half* x, float* logits, int V, int H) {
    const int v = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (v >= V)
        return;
    const half* w = unembed + static_cast<size_t>(v) * H;
    float acc = 0.0f;
    for (int i = 0; i < H; ++i)
        acc += __half2float(w[i]) * __half2float(x[i]);
    logits[v] = acc;
}

// Slots of one slab and one K/V pool, the LM head of a final state.
struct Bench {
    const InklingWeights& w;
    cudaStream_t s;
    int H, V, nb = 0;
    std::vector<void*> owned;
    std::vector<InklingForward> f;
    std::byte* slab = nullptr;
    int* d_tbl = nullptr;
    float* d_f = nullptr;
    half *d_h = nullptr, *d_xn = nullptr;
    float* d_logits = nullptr;
    int32_t* d_ids = nullptr;

    Bench(const InklingWeights& w_, cudaStream_t s_, int slots, int ctx)
        : w(w_), s(s_), H(w_.cfg.hidden), V(w_.cfg.vocab), f(static_cast<size_t>(slots)) {
        const InklingSlabLayout sl = inkling_slab_layout(w.cfg, 512);
        slab = static_cast<std::byte*>(alloc(sl.slot_bytes * static_cast<size_t>(slots)));
        for (int i = 0; i < slots; ++i)
            EXPECT_TRUE(f[static_cast<size_t>(i)].init(w, fixture().va, 512, ctx, i ? &f[0] : nullptr,
                                                       /*own_kv=*/false,
                                                       slab + sl.slot_bytes * static_cast<size_t>(i)));
        nb = f[0].kv().table_cap();
        const InklingKvLayout l = inkling_kv_apps(w.cfg, false);
        const size_t KD = static_cast<size_t>(w.cfg.n_kv_heads) * w.cfg.head_dim;
        std::vector<half*> k, v;
        for (int i = 0; i < 2 * l.n_global; ++i) {
            const size_t bytes = static_cast<size_t>(slots) * nb * 16 * KD * sizeof(half);
            void* d = alloc(bytes);
            cudaMemset(d, 0, bytes);
            (i % 2 ? v : k).push_back(static_cast<half*>(d));
        }
        // Slot i reads the pool blocks [i nb, (i + 1) nb) in reverse: a table that is not the identity.
        std::vector<int> ids(static_cast<size_t>(slots) * nb);
        for (size_t i = 0; i < ids.size(); ++i)
            ids[i] = static_cast<int>((i / nb) * nb + (nb - 1 - i % nb));
        d_tbl = static_cast<int*>(alloc(ids.size() * sizeof(int)));
        cudaMemcpy(d_tbl, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice);
        for (int i = 0; i < slots; ++i) {
            EXPECT_TRUE(f[static_cast<size_t>(i)].kv().bind(k, v));
            f[static_cast<size_t>(i)].kv().set_table(d_tbl + static_cast<size_t>(i) * nb, nb, s);
        }
        d_f = static_cast<float*>(alloc(8 * static_cast<size_t>(H) * sizeof(float)));
        d_h = static_cast<half*>(alloc(8 * static_cast<size_t>(H) * sizeof(half)));
        d_xn = static_cast<half*>(alloc(static_cast<size_t>(H) * sizeof(half)));
        d_logits = static_cast<float*>(alloc(static_cast<size_t>(V) * sizeof(float)));
        d_ids = static_cast<int32_t*>(alloc(8 * sizeof(int32_t)));
    }
    ~Bench() {
        cudaStreamSynchronize(s);
        f.clear();
        for (void* d : owned)
            cudaFree(d);
    }
    void* alloc(size_t bytes) {
        void* d = nullptr;
        EXPECT_EQ(cudaMalloc(&d, bytes), cudaSuccess);
        owned.push_back(d);
        return d;
    }
    // Logits of a final state (host fp32 [H]); returns the greedy token.
    int32_t head(const float* state, std::vector<float>& logits) {
        cudaMemcpyAsync(d_f, state, static_cast<size_t>(H) * sizeof(float), cudaMemcpyHostToDevice, s);
        inkling::rms_norm(d_f, w.norm, nullptr, d_xn, 1, H, w.cfg.eps, s);
        head_k<<<(V + 255) / 256, 256, 0, s>>>(w.unembed, d_xn, d_logits, V, H);
        logits.resize(static_cast<size_t>(V));
        cudaMemcpyAsync(logits.data(), d_logits, logits.size() * sizeof(float), cudaMemcpyDeviceToHost, s);
        cudaStreamSynchronize(s);
        return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }
    // One call of rows of sequences: row r = token tok[r] of peers[r] at pos[r]; the final states out.
    bool peers(InklingForward& driver, const std::vector<InklingForward*>& p, const std::vector<int32_t>& tok,
               const std::vector<int>& pos, std::vector<std::vector<float>>& out) {
        const size_t n = p.size();
        cudaMemcpyAsync(d_ids, tok.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice, s);
        inkling::embed_rows(w.embed, d_ids, d_f, static_cast<int>(n), H, s);
        inkling::f32_to_f16(d_f, d_h, n * H, s);
        std::vector<half*> rows(n);
        for (size_t r = 0; r < n; ++r)
            rows[r] = d_h + r * H;
        if (!driver.run_peers(rows, p, tok.data(), pos.data(), s))
            return false;
        inkling::f16_to_f32(d_h, d_f, n * H, s);
        out.assign(n, std::vector<float>(static_cast<size_t>(H)));
        for (size_t r = 0; r < n; ++r)
            cudaMemcpyAsync(out[r].data(), d_f + r * H, static_cast<size_t>(H) * sizeof(float),
                            cudaMemcpyDeviceToHost, s);
        return cudaStreamSynchronize(s) == cudaSuccess;
    }
};

// Ids of a seed's own range: sequences whose states differ.
std::vector<int32_t> prompt(int len, int seed) {
    std::vector<int32_t> t(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i)
        t[static_cast<size_t>(i)] = 1000 + 30000 * seed + (i * (37 + 6 * seed) + 211 * seed) % 5000;
    return t;
}

// Reference: one run() per slot per step, greedy. Fills tok[i] (the prompt's next token, then one per step)
// and the final states and logits of every step.
struct Ref {
    std::vector<std::vector<int32_t>> tok;
    std::vector<std::vector<std::vector<float>>> state, logits;
};

void reference(Bench& b, Stepper& st, const std::vector<std::vector<int32_t>>& prompts, int steps, Ref& ref) {
    const size_t n = prompts.size();
    ref.tok.assign(n, {});
    ref.state.assign(n, {});
    ref.logits.assign(n, {});
    std::vector<float> lg;
    for (size_t i = 0; i < n; ++i) {
        const std::vector<float> rows = run_rows(b.f[i], b.w, prompts[i], 0, {}, st.s);
        ASSERT_FALSE(rows.empty());
        ref.tok[i].push_back(b.head(rows.data() + rows.size() - static_cast<size_t>(b.H), lg));
    }
    for (int k = 0; k < steps; ++k)
        for (size_t i = 0; i < n; ++i) {
            const int pos = static_cast<int>(prompts[i].size()) + k;
            std::vector<float> r = st.step(b.f[i], ref.tok[i][static_cast<size_t>(k)], pos);
            ASSERT_FALSE(r.empty());
            ref.tok[i].push_back(b.head(r.data(), lg));
            ref.state[i].push_back(std::move(r));
            ref.logits[i].push_back(lg);
        }
}

// Three sequences at positions 200 / 231 / 247 onward, 64 steps fed the reference's tokens: steps 0..31 as
// one call of all three rows on slot 0's buffers, 32..63 as one call of slots 2 and 1 (slot 0 not a row)
// beside a run() of slot 0. Pass A puts the rows in the order 0, 1, 2 and 2, 1; pass B in 1, 2, 0 and 1, 2.
// - Against the run per slot: final states, logits, greedy tokens. Other row counts take other kernels
//   (GEMV vs small-M), so close, not bit-equal (eight-row calls sit up to 0.15 from one-row ones).
// - Pass A against pass B: every kernel is row-wise or reads the row's own state, so bit-equal.
TEST(InklingSlotBatch, RowsOfSequencesMatchOneCallPerSlot) {
    const char* model = std::getenv("IMP_TEST_MODEL_INKLING");
    if (!model)
        GTEST_SKIP() << "IMP_TEST_MODEL_INKLING not set";
    Fixture& fx = fixture();
    if (!fx.loaded)
        ASSERT_TRUE(fx.load(model));
    const int kSteps = 64;
    const std::vector<std::vector<int32_t>> prompts = {prompt(200, 0), prompt(231, 1), prompt(247, 2)};
    Stepper st(fx.w);
    Bench b(fx.w, st.s, 3, 4096);
    Ref ref;
    reference(b, st, prompts, kSteps, ref);
    if (HasFatalFailure())
        return;
    std::vector<float> lg;
    // One pass: out[i][k] = sequence i's final state after step k.
    using States = std::vector<std::vector<std::vector<float>>>;
    const auto pass = [&](const std::vector<size_t>& three, const std::vector<size_t>& two, States& out) {
        out.assign(3, std::vector<std::vector<float>>(kSteps));
        for (size_t i = 0; i < 3; ++i)
            ASSERT_FALSE(run_rows(b.f[i], fx.w, prompts[i], 0, {}, st.s).empty());
        for (int k = 0; k < kSteps; ++k) {
            const std::vector<size_t>& rows = k < kSteps / 2 ? three : two;
            std::vector<InklingForward*> p;
            std::vector<int32_t> tok;
            std::vector<int> pos;
            for (size_t i : rows) {
                p.push_back(&b.f[i]);
                tok.push_back(ref.tok[i][static_cast<size_t>(k)]);
                pos.push_back(static_cast<int>(prompts[i].size()) + k);
            }
            std::vector<std::vector<float>> got;
            ASSERT_TRUE(b.peers(b.f[0], p, tok, pos, got)) << "step " << k;
            for (size_t r = 0; r < rows.size(); ++r)
                out[rows[r]][static_cast<size_t>(k)] = std::move(got[r]);
            if (rows.size() == 2) {
                out[0][static_cast<size_t>(k)] = st.step(b.f[0], ref.tok[0][static_cast<size_t>(k)],
                                                         static_cast<int>(prompts[0].size()) + k);
                ASSERT_FALSE(out[0][static_cast<size_t>(k)].empty());
            }
        }
    };
    States a, bb;
    pass({0, 1, 2}, {2, 1}, a);
    if (HasFatalFailure())
        return;
    // The checkpoints on the grid at 256 were taken after the batched steps too: every slot resumes there.
    for (size_t i = 0; i < 3; ++i) {
        std::vector<int32_t> t = prompts[i];
        t.insert(t.end(), ref.tok[i].begin(), ref.tok[i].begin() + kSteps);
        EXPECT_EQ(b.f[i].match(t), 256) << "slot " << i;
    }
    pass({1, 2, 0}, {1, 2}, bb);
    if (HasFatalFailure())
        return;
    for (int arm = 0; arm < 2; ++arm) {
        Err es, el;
        int agree = 0, total = 0, equal = 0;
        for (size_t i = 0; i < 3; ++i)
            for (int k = arm * kSteps / 2; k < (arm + 1) * kSteps / 2; ++k) {
                const std::vector<float>& r = a[i][static_cast<size_t>(k)];
                es.add(r.data(), ref.state[i][static_cast<size_t>(k)].data(), r.size());
                const int32_t g = b.head(r.data(), lg);
                el.add(lg.data(), ref.logits[i][static_cast<size_t>(k)].data(), lg.size());
                agree += g == ref.tok[i][static_cast<size_t>(k) + 1];
                equal += r == bb[i][static_cast<size_t>(k)];
                ++total;
            }
        std::printf(
            "slot batch %s: states rel. error %.4g, logits %.4g, greedy tokens %d / %d agree, "
            "%d / %d rows bit-equal in the other row order\n",
            arm ? "rows of slots 2, 1 + slot 0 alone" : "rows of slots 0, 1, 2", es.rel(), el.rel(), agree,
            total, equal, total);
        EXPECT_LT(es.rel(), 0.08);
        EXPECT_LT(el.rel(), 0.08);
        EXPECT_GE(agree, total * 9 / 10);
        EXPECT_EQ(equal, total);
    }
}

InklingSpecHooks planned(const std::map<int, std::vector<int32_t>>& plan) {
    InklingSpecHooks h;
    h.on_rows = [](const float*, int, int, int, cudaStream_t) {};
    h.propose = [&plan](int32_t, const half*, int pos, int32_t* out, cudaStream_t) {
        const auto it = plan.find(pos);
        if (it == plan.end())
            return 0;
        std::copy(it->second.begin(), it->second.end(), out);
        return static_cast<int>(it->second.size());
    };
    return h;
}

// A slot with the lookahead between calls of rows of sequences: every third step it runs alone and drafts
// the next 3 tokens right (a stored 4-row call), the two steps after are rows of a call with slot 0. The
// stored call must not outlive the call of sequences: its conv state is settled first and it serves no
// later step. States against one run() per slot without drafts.
TEST(InklingSlotBatch, StoredLookaheadCallEndsBeforeRowsOfSequences) {
    const char* model = std::getenv("IMP_TEST_MODEL_INKLING");
    if (!model)
        GTEST_SKIP() << "IMP_TEST_MODEL_INKLING not set";
    Fixture& fx = fixture();
    if (!fx.loaded)
        ASSERT_TRUE(fx.load(model));
    const int kSteps = 60;
    const std::vector<std::vector<int32_t>> prompts = {prompt(190, 3), prompt(214, 4)};
    Stepper st(fx.w);
    Bench b(fx.w, st.s, 2, 4096);
    std::map<int, std::vector<int32_t>> plan;
    ASSERT_TRUE(b.f[0].enable_lookahead(planned(plan), {5, 23, 41, 48}, fx.w.embed));
    ASSERT_TRUE(b.f[1].enable_lookahead(planned(plan), {5, 23, 41, 48}, fx.w.embed));
    Ref ref;
    reference(b, st, prompts, kSteps, ref);  // the plan is empty: one-row calls
    if (HasFatalFailure())
        return;
    const int P1 = static_cast<int>(prompts[1].size());
    for (int k = 0; k + 3 < kSteps; k += 3)
        plan[P1 + k] = std::vector<int32_t>(ref.tok[1].begin() + k + 1, ref.tok[1].begin() + k + 4);
    for (size_t i = 0; i < 2; ++i)
        ASSERT_FALSE(run_rows(b.f[i], fx.w, prompts[i], 0, {}, st.s).empty());
    Err e;
    int stored = 0, served_after = 0;
    const long drafted0 = b.f[1].lookahead().stats().drafted;
    for (int k = 0; k < kSteps; ++k) {
        const int32_t t0 = ref.tok[0][static_cast<size_t>(k)], t1 = ref.tok[1][static_cast<size_t>(k)];
        const int p0 = static_cast<int>(prompts[0].size()) + k, p1 = P1 + k;
        std::vector<std::vector<float>> out;
        if (k % 3 == 0) {
            out.push_back(st.step(b.f[0], t0, p0));
            out.push_back(st.step(b.f[1], t1, p1));
            ASSERT_FALSE(out[0].empty());
            ASSERT_FALSE(out[1].empty());
        } else {
            stored += b.f[1].serves(p1, t1);
            ASSERT_TRUE(b.peers(b.f[0], {&b.f[0], &b.f[1]}, {t0, t1}, {p0, p1}, out)) << "step " << k;
            if (k + 1 < kSteps)
                served_after += b.f[1].serves(p1 + 1, ref.tok[1][static_cast<size_t>(k) + 1]);
        }
        for (size_t i = 0; i < 2; ++i)
            e.add(out[i].data(), ref.state[i][static_cast<size_t>(k)].data(), out[i].size());
    }
    const long drafted = b.f[1].lookahead().stats().drafted - drafted0;
    std::printf(
        "slot batch with lookahead: %ld draft rows, %d steps a stored call could serve ran as rows of "
        "sequences, %d served after, states rel. error %.4g\n",
        drafted, stored, served_after, e.rel());
    EXPECT_GT(drafted, 0);
    EXPECT_GT(stored, 0);
    EXPECT_EQ(served_after, 0);
    EXPECT_LT(e.rel(), 0.08);  // run to run 0.0425..0.052 (no IMP_DETERMINISTIC)
}

}  // namespace
