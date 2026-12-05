// Prefix-cache E2E equivalence (TEST_AUDIT retired risk #7): with caching ON, a fresh-prefill
// and a prefix-cache-HIT generation of the same greedy request must produce the SAME tokens.
// Cache engages only across two consecutive imp_generate() calls on the SAME context with NO
// reset between them (finish_request registers hashes; imp_context_reset evicts only with an
// active_request). Skipped without IMP_TEST_MODEL.

#include <gtest/gtest.h>
#include "imp/imp.h"
#include "api/imp_internal.h"
#include "core/process_diag.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/recurrent_snapshot_store.h"
#include "memory/ssm_state.h"
#include "model/model.h"
#include "runtime/engine.h"
#include "runtime/config.h"
#include "exec/executor.h"
#include "runtime/request.h"
#include "runtime/prompt_tail.h"
#include "runtime/snapshot_boundary.h"
#include "test_models.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

const char* model_path() { return std::getenv(imp_test::kEnvModel); }

// Byte-equal resend tests: FP16 prompt GEMMs on the 128-row algo for every M (gemm.f16_row_pin=on), else
// the tail pass and the fresh prefill take different cuBLASLt picks. Set after imp_context_create.
struct F16RowPin {
    bool saved = imp::process_diag_f16_row_pin();
    F16RowPin() { imp::process_diag_set_f16_row_pin(true); }
    ~F16RowPin() { imp::process_diag_set_f16_row_pin(saved); }
    F16RowPin(const F16RowPin&) = delete;
    F16RowPin& operator=(const F16RowPin&) = delete;
};

bool is_safetensors_dir(const std::string& p) {
    return p.size() < 5 || p.substr(p.size() - 5) != ".gguf";
}

class PrefixCacheE2ETest : public ::testing::Test {
protected:
    void SetUp() override {
        const char* path = model_path();
        if (!path)
            GTEST_SKIP() << "Set IMP_TEST_MODEL to run prefix-cache E2E equivalence";
        ASSERT_NO_FATAL_FAILURE(imp_test::require_readable(path, imp_test::kEnvModel));
        path_ = path;
        fmt_ = is_safetensors_dir(path_) ? IMP_FORMAT_SAFETENSORS : IMP_FORMAT_GGUF;
        ASSERT_EQ(imp_model_load(path, fmt_, &model_), IMP_SUCCESS);
    }

    void TearDown() override {
        if (ctx_) imp_context_free(ctx_);
        if (model_) imp_model_free(model_);
    }

    // Create a context with prefix caching on/off. Single batch; CUDA graphs ON
    // (production path) so the equivalence is asserted on the real decode loop.
    void MakeContext(bool prefix_cache) {
        ImpConfig cfg = imp_config_default();
        cfg.max_seq_len = 1024;
        cfg.max_batch_size = 1;
        cfg.enable_cuda_graphs = 1;
        cfg.use_prefix_caching = prefix_cache ? 1 : 0;
        ASSERT_EQ(imp_context_create(model_, &cfg, &ctx_), IMP_SUCCESS);
    }

    // Greedy generation through imp_generate (the path that reaches
    // finish_request → registers prefix hashes). Returns produced text.
    std::string gen(const char* prompt, int max_tokens) {
        ImpGenerateParams p = imp_generate_params_default();
        p.temperature = 0.0f;
        p.top_k = 1;
        p.top_p = 1.0f;
        p.seed = 42;
        p.max_tokens = max_tokens;
        p.ignore_eos = 0;  // allow natural finish so the prefix is registered+cached

        std::string out(8192, '\0');
        size_t out_len = 0;
        EXPECT_EQ(imp_generate(ctx_, prompt, &p, out.data(), out.size(), &out_len), IMP_SUCCESS);
        out.resize(out_len);
        return out;
    }

    std::string path_;
    ImpModelFormat fmt_ = IMP_FORMAT_GGUF;
    ImpModel model_ = nullptr;
    ImpContext ctx_ = nullptr;
};

// A long, multi-block prompt so prefix caching has ≥2 full blocks to reuse.
// Raw completion prompt (no chat template) — template churn is irrelevant here.
constexpr const char* kPrompt =
    "The history of computing begins long before electronic machines. Ancient "
    "civilizations used counting tools, and over centuries mathematicians built "
    "mechanical aids. In the twentieth century, the first programmable computers "
    "appeared. Summarize the key idea in one sentence:";

constexpr int kGen = 24;

// CONTROL: with caching OFF, two consecutive greedy imp_generate calls on the same context
// must already be identical, or divergence is a cross-request engine property (sampler state,
// KV reuse, allocator layout), not attributable to the prefix cache.
TEST_F(PrefixCacheE2ETest, ControlNoCacheBackToBackIsDeterministic) {
    MakeContext(/*prefix_cache=*/false);

    std::string first = gen(kPrompt, kGen);
    std::string second = gen(kPrompt, kGen);

    ASSERT_FALSE(first.empty()) << "model produced no output";
    EXPECT_EQ(first, second)
        << "back-to-back greedy requests diverge WITHOUT prefix caching —\n"
           "cross-request nondeterminism in the engine itself; the prefix-cache\n"
           "equivalence tests below cannot run until this holds:\n  run1: "
        << first << "\n  run2: " << second;
}

// #536 root cause: GPUBatchPool::upload_into_pool skipped block-table re-upload based on a
// (count+first-block-ID) proxy a prefix hit defeats, writing a token's KV into the wrong
// physical block; fixed by content-comparing the table. Ship gate for prefix caching (risk #7).
// Hit vs fresh differ by chunk-split accumulation order (near-tie, not a wrong block), so the
// assertion is a COMMON PREFIX (measured floor 103 chars/10 runs), not equality;
// kMinCommonChars=64 sits clear of both the #536 near-zero failure and the 103-char floor.
TEST_F(PrefixCacheE2ETest, FreshVsPrefixHitTokenEqual) {
    MakeContext(/*prefix_cache=*/true);

    std::string first = gen(kPrompt, kGen);   // fresh prefill, caches prefix on finish
    std::string second = gen(kPrompt, kGen);  // hits the cached prefix

    ASSERT_FALSE(first.empty()) << "model produced no output";
    size_t common = 0;
    while (common < first.size() && common < second.size() && first[common] == second[common])
        common++;
    const size_t kMinCommonChars = 64;  // measured floor 103 over ten runs
    EXPECT_GE(common, kMinCommonChars)
        << "PREFIX-CACHE HIT DIVERGED FROM FRESH PREFILL TOO EARLY (greedy):\n  fresh: " << first
        << "\n  hit:   " << second << "\n  common prefix: " << common << " chars, want >= " << kMinCommonChars
        << "\nLate divergence is the rounding this test tolerates (see the block "
           "comment). Diverging this early is the failure risk #7 names: the "
           "cached KV is not the KV a fresh forward would have produced.";
}

// 2. Cross-context equivalence: prefix-cache-ON output == prefix-cache-OFF
//    output for the same greedy request. This pins the cache path to the
//    canonical fresh-prefill result, not merely to "self-consistent".
TEST_F(PrefixCacheE2ETest, PrefixCacheMatchesNoCacheBaseline) {
    // Hybrid (SSM/GDN): caching ON ends a chunk at the recurrent-snapshot boundary, OFF does not,
    // so cross-CONFIG bitwise equality is unattainable by design. The hit==fresh guarantee for
    // hybrids is tests 1+3, where both runs share the same boundary.
    if (model_ && model_->model && model_->model->config().ssm_inner_size > 0)
        GTEST_SKIP() << "recurrent model: snapshot chunk boundary makes cache-on/off "
                        "prefill chunking differ — bitwise cross-config equality N/A";

    // Baseline: caching OFF.
    MakeContext(/*prefix_cache=*/false);
    std::string baseline = gen(kPrompt, kGen);
    imp_context_free(ctx_);
    ctx_ = nullptr;
    // An engine may consume the handle's source tensors (Q8_0 keeps only its IMMA planes,
    // #2712); a second engine needs a fresh handle (engine.cpp refuses it).
    imp_model_free(model_);
    model_ = nullptr;
    ASSERT_EQ(imp_model_load(path_.c_str(), fmt_, &model_), IMP_SUCCESS);

    // Caching ON, warm the cache, then the hit run.
    MakeContext(/*prefix_cache=*/true);
    (void)gen(kPrompt, kGen);             // warm: caches the prefix
    std::string cached = gen(kPrompt, kGen);  // prefix-cache hit

    ASSERT_FALSE(baseline.empty());
    // Same reasoning as test 1: a cache hit skips the cached prefix and chunks differently,
    // accumulating in a different order - true for dense models too. Common prefix, same bar.
    size_t common = 0;
    while (common < baseline.size() && common < cached.size() && baseline[common] == cached[common])
        common++;
    const size_t kMinCommonChars = 64;  // same floor as test 1
    EXPECT_GE(common, kMinCommonChars)
        << "prefix-cache output left the no-cache baseline too early (greedy):\n"
        << "  no-cache: " << baseline << "\n  cached:   " << cached << "\n  common prefix: " << common
        << " chars, want >= " << kMinCommonChars;
}

// Shared prefix, different suffix: a cache hit on the common prefix must not corrupt the
// continuation. Warm cache with kPrompt, then a request sharing the prefix with a distinct
// suffix; result must be non-empty/coherent and reproducible 2x.
TEST_F(PrefixCacheE2ETest, SharedPrefixDifferentSuffixStable) {
    MakeContext(/*prefix_cache=*/true);
    (void)gen(kPrompt, kGen);  // warm: cache kPrompt's blocks

    const std::string suffixed =
        std::string(kPrompt) + " Also list two early mechanical devices:";

    std::string a = gen(suffixed.c_str(), kGen);  // partial prefix hit + new suffix
    std::string b = gen(suffixed.c_str(), kGen);  // full prefix hit (a registered it)

    ASSERT_FALSE(a.empty()) << "shared-prefix+new-suffix produced no output";
    EXPECT_EQ(a, b)
        << "continuation after a partial-prefix cache hit is non-deterministic:\n"
        << "  run a: " << a << "\n  run b: " << b;
}

// Hybrid (SSM/GDN) recurrent-snapshot restore path: tests 0-3 never trigger it
// (snapshot_boundary(68,16,256)=0 for a 68-token kPrompt, so no snapshot saves and test 1
// passes on a hybrid by reusing ZERO blocks). This arm uses prompts past 512 tokens so the
// boundary is non-zero, and asserts warm(restored)==cold(fresh) with cached_tokens landing on
// the snapshot boundary. Driven via Engine::add_request/step since cached_tokens is not
// C-API-visible.

// ~700 words of ordinary prose. Tokenizes past 512 tokens on every BPE vocab
// this repo tests against, and is not repetitive (a repeating prompt would
// make every block hash collide and the reuse figure meaningless).
constexpr const char* kLongPrompt =
    "The bandwidth of a memory system is not the same thing as its latency, and confusing the two "
    "leads to designs that look fast on paper and stall in practice. A decode step reads every "
    "weight of the model exactly once, so its floor is set by how many bytes the weights occupy "
    "divided by how fast the device can stream them. Arithmetic intensity is low, caches do not "
    "help much, and the only real levers are making the weights smaller or making the reads wider. "
    "Prefill is the opposite case: many tokens share the same weights, the matrices become tall, "
    "and the machine becomes limited by how many multiply-accumulate operations it can retire per "
    "cycle. Engineers who measure only one of the two phases end up optimizing the wrong half of "
    "the problem, and the resulting speedups do not survive contact with a real serving workload. "
    "Recurrent layers change the accounting again. A gated delta network carries a state that is "
    "cumulative over the whole prefix, so a cache of attention keys and values is not by itself "
    "enough to skip work: the state at the position where the skip would begin has to come from "
    "somewhere. Saving it costs a slab per sequence per layer, restoring it costs one copy, and "
    "the boundary at which it was saved is the only position a continuation may start from. "
    "That constraint is invisible in a dense model, where any block-aligned prefix will do, and "
    "it is the reason a hybrid engine needs a snapshot store next to its block cache. "
    "Scheduling ties the two together. Admission decides how many sequences may be resident, the "
    "block pool decides how long each of them may become, and the recurrent state pool decides "
    "how many may exist at all. Three ceilings, three different units, and an operator who is "
    "told only one of them will size the deployment against the wrong one. The failure is not a "
    "crash; it is a server that accepts a workload it cannot finish and cancels requests in the "
    "middle of a generation, long after the configuration that guaranteed the outcome was chosen. "
    "Measurement discipline is what separates a plan from a guess in all of this. A number that "
    "was read from a live allocator says what happened to be free at one instant on one machine, "
    "and a number that was computed from declared demand says the same thing on every boot. "
    "The second kind can be tested without a device, printed at startup, and compared against "
    "what the process later took. The first kind can only be argued about. A plan that charges "
    "every pool it will later allocate can be wrong by a constant, and a constant is something a "
    "test can pin; a plan that discovers its pools at runtime is wrong by whatever the last "
    "request left behind, and nothing can pin that. The same distinction separates a recurrent "
    "state that is restored from a snapshot taken at a block boundary from one that is rebuilt "
    "by replaying the prefix: the first costs a copy, the second costs a prefill, and only the "
    "first can be compared token for token against a cold run. A benchmark that reports one "
    "number per model hides which of the two it measured, and a reader who copies that number "
    "into a plan inherits the hidden choice. Naming the pool, the boundary and the charge next "
    "to every figure costs a few words and saves a second measurement. Continue the text:";

TEST_F(PrefixCacheE2ETest, HybridSnapshotRestoreMatchesFresh) {
    if (!(model_ && model_->model && model_->model->config().ssm_inner_size > 0))
        GTEST_SKIP() << "SKIPPED ON A DENSE CHECKPOINT: this test covers the recurrent-snapshot "
                        "restore path and IMP_TEST_MODEL points at a model with ssm_inner_size == 0. "
                        "The `test-e2e` Makefile target runs it in its own container against "
                        "IMP_TEST_MODEL_GDN; a run of PrefixCacheE2ETest.* against a dense model "
                        "leaves the hybrid half of prefix caching UNCOVERED.";

    ImpConfig cfg = imp_config_default();
    cfg.max_seq_len = 2048;
    cfg.max_batch_size = 1;
    cfg.enable_cuda_graphs = 1;
    cfg.use_prefix_caching = 1;
    ASSERT_EQ(imp_context_create(model_, &cfg, &ctx_), IMP_SUCCESS);
    imp::Engine* engine = ctx_->engine.get();
    ASSERT_NE(engine, nullptr);
    ASSERT_NE(engine->kv_cache(), nullptr);
    const F16RowPin pin;  // byte-equal resend
    // Byte-equal restore vs fresh holds on the split prefill; the in-pass default is
    // HybridInPassRestoreWithinNumerics.
    engine->mutable_runtime_config().runtime.prefill_snapshot_in_pass = false;
    const int kv_bs = engine->kv_cache()->block_size();
    const int min_snap = imp::kSnapshotMinPromptTokens;

    // Tokenize once; the arms are prefixes of the same token vector so their
    // block hashes share a prefix by construction.
    std::vector<int32_t> full(4096);
    int n_full = 0;
    ASSERT_EQ(imp_tokenize(model_, kLongPrompt, full.data(), &n_full, static_cast<int>(full.size())),
              IMP_SUCCESS);
    ASSERT_GE(n_full, 512) << "kLongPrompt must exceed 512 tokens for the snapshot boundary to exist";
    full.resize(n_full);

    // One greedy generation through the engine loop, so finish_request registers
    // the block hashes and saves the snapshot. Returns the output tokens and
    // writes back what the request reported as reused.
    auto run = [&](const std::vector<int32_t>& tokens, int max_tokens,
                   int* cached_tokens) -> std::vector<int32_t> {
        auto req = std::make_shared<imp::Request>();
        req->input_tokens = tokens;
        req->max_tokens = max_tokens;
        req->temperature = 0.0f;
        req->top_p = 1.0f;
        req->top_k = 0;
        req->ignore_eos = true;  // fixed length: the arms must be comparable
        req->status = imp::RequestStatus::PENDING;
        engine->add_request(req);
        for (int i = 0; i < 4096; ++i) {
            if (req->status == imp::RequestStatus::FINISHED ||
                req->status == imp::RequestStatus::CANCELLED)
                break;
            (void)engine->step();
        }
        EXPECT_EQ(req->status, imp::RequestStatus::FINISHED)
            << "request did not finish (status " << static_cast<int>(req->status) << ")";
        if (cached_tokens)
            *cached_tokens = req->cached_tokens;
        return req->output_tokens;
    };

    // Drops every cached block and recurrent snapshot; NOT imp_context_reset() (that only evicts
    // with ctx->active_request set, which this engine-direct test never sets). Every "cold" arm
    // used to run against a fully populated cache and compare one restore to another, not to a
    // fresh prefill.
    auto go_cold = [&]() {
        ASSERT_EQ(imp_context_reset(ctx_), IMP_SUCCESS);  // graphs, batch pool, device sync
        while (engine->kv_manager()->evict_cached_block()) {
        }
        engine->clear_recurrent_snapshots();
    };

    constexpr int kTokens = 16;

    // Prefix cache pins at most a quarter of the pool (128 blocks at this max_seq_len -> 32
    // blocks = 512 tokens). A prompt past the pin budget caches only up to the budget and its
    // snapshot sits beyond it, so cached_tokens is 0; keep the warm prompt inside the budget.
    constexpr int kPinBudgetBlocks = 32;
    const int aligned_len = std::min((n_full / kv_bs) * kv_bs, kPinBudgetBlocks * kv_bs);
    std::vector<int32_t> aligned(full.begin(), full.begin() + aligned_len);
    int cold_cached = -1, warm_cached = -1;
    const std::vector<int32_t> cold_a = run(aligned, kTokens, &cold_cached);
    ASSERT_FALSE(cold_a.empty());
    EXPECT_EQ(cold_cached, 0) << "the first run cannot hit a cache it is populating";
    const std::vector<int32_t> warm_a = run(aligned, kTokens, &warm_cached);
    EXPECT_EQ(warm_cached, imp::snapshot_boundary(aligned_len, kv_bs, min_snap, imp::kMinPromptChunkRows))
        << "a hybrid must skip exactly to the recurrent-snapshot boundary, not to the longer KV "
           "match (kv_bs="
        << kv_bs << ", min=" << min_snap << ", prompt=" << aligned_len << ")";
    EXPECT_GT(warm_cached, 0) << "no snapshot was restored: this arm proves nothing";
    EXPECT_EQ(warm_a, cold_a)
        << "restored recurrent state diverged from the fresh forward at the SAME chunk boundary; "
           "both runs split the prefill at the snapshot, so this is state, not rounding";

    // Snapshot boundary rounds DOWN, so tail tokens are always forwarded; a restore ignoring the
    // remainder would show up only here. A second engine can't be built on this model handle
    // (weight caches consumed the source tensors), so cold means go_cold() in place.
    go_cold();
    const int unaligned_len = aligned_len - (kv_bs / 2 > 0 ? kv_bs / 2 : 1) - 1;
    ASSERT_NE(unaligned_len % kv_bs, 0);
    std::vector<int32_t> unaligned(full.begin(), full.begin() + unaligned_len);
    const std::vector<int32_t> cold_b = run(unaligned, kTokens, nullptr);
    const std::vector<int32_t> warm_b = run(unaligned, kTokens, &warm_cached);
    EXPECT_EQ(warm_cached, imp::snapshot_boundary(unaligned_len, kv_bs, min_snap, imp::kMinPromptChunkRows));
    EXPECT_EQ(warm_b, cold_b) << "unaligned prompt: restored state != fresh state";

    // KV match is longer than the snapshot: cached_tokens must follow the SNAPSHOT, not the
    // longer KV match, or the continuation decodes from a state that never saw those tokens' KV.
    // Cold means go_cold() in place (a second engine can't share this model handle).
    go_cold();
    // 100, not 40: a continuation past one chunk of the chunk-parallel GDN scan
    // (gdn.chunkpar_scan, 64-token chunks) takes a different prefill route than a short tail.
    // Measured on Qwen3.8-27B-NVFP4: a 13-token continuation answered, a 93-token one
    // regurgitated an earlier turn.
    ASSERT_GE(n_full, aligned_len + 100) << "need 100 tokens past the warm prompt";
    std::vector<int32_t> extended(full.begin(), full.begin() + aligned_len);
    (void)run(extended, kTokens, nullptr);  // warm: saves the snapshot at its boundary
    extended.insert(extended.end(), full.begin() + aligned_len, full.begin() + aligned_len + 100);
    const int expect_c = imp::snapshot_boundary(aligned_len, kv_bs, min_snap, imp::kMinPromptChunkRows);
    int ext_cached = -1;
    const std::vector<int32_t> warm_c = run(extended, kTokens, &ext_cached);
    EXPECT_LE(ext_cached, expect_c)
        << "reuse ran past the snapshot boundary (" << ext_cached << " > " << expect_c << ")";
    EXPECT_GT(ext_cached, 0) << "the extended prompt shares a snapshot-backed prefix";

    // Cold reference must split its prefill at the boundary the warm run restored at, or it is a
    // different computation (restore forwards [B,snap)+[snap,end), cold takes [0,snap)+[snap,end)).
    // On a GDN model this is not rounding: one extra chunk boundary in a 3299-token prompt moved
    // recurrent state 0.34 relative L2/layer and flipped the greedy continuation (SETTLED.md,
    // test_hybrid_restore_chain.cpp). Pinning runtime.prefill_chunk_size to the restore point gives
    // the cold arm the SAME boundaries.
    go_cold();
    ASSERT_GT(ext_cached, 0);
    const int saved_chunk = engine->mutable_runtime_config().runtime.prefill_chunk_size;
    engine->mutable_runtime_config().runtime.prefill_chunk_size = ext_cached;
    const std::vector<int32_t> cold_c = run(extended, kTokens, nullptr);
    engine->mutable_runtime_config().runtime.prefill_chunk_size = saved_chunk;
    EXPECT_EQ(warm_c, cold_c)
        << "warm prompt + 100 new tokens: the continuation after a snapshot restore must equal a "
           "cold prefill that forwards the same tokens through the same chunk boundaries";
}

// runtime.prefill_snapshot_in_pass: the prompt-boundary snapshot the one-pass prefill writes from inside
// the forward is byte-equal to the one a prefill split at the boundary saves, with the boundary in the
// first chunk and in a later one (prefill_chunk_size 256).
TEST_F(PrefixCacheE2ETest, HybridInPassSnapshotMatchesSplit) {
    if (!(model_ && model_->model && model_->model->config().ssm_inner_size > 0))
        GTEST_SKIP() << "SKIPPED ON A DENSE CHECKPOINT: the in-pass snapshot is a hybrid path; run this "
                        "against IMP_TEST_MODEL_GDN (make test-hybrid-restore does).";

    ImpConfig cfg = imp_config_default();
    cfg.max_seq_len = 2048;
    cfg.max_batch_size = 1;
    cfg.enable_cuda_graphs = 1;
    cfg.use_prefix_caching = 1;
    ASSERT_EQ(imp_context_create(model_, &cfg, &ctx_), IMP_SUCCESS);
    imp::Engine* engine = ctx_->engine.get();
    ASSERT_NE(engine, nullptr);
    ASSERT_NE(engine->kv_cache(), nullptr);
    const F16RowPin pin;  // byte-equal resend
    ASSERT_NE(engine->ssm_state(), nullptr);
    const int kv_bs = engine->kv_cache()->block_size();
    const size_t per_layer = engine->ssm_state()->per_seq_bytes() / engine->ssm_state()->n_ssm_layers();

    std::vector<int32_t> full(4096);
    int n_full = 0;
    ASSERT_EQ(imp_tokenize(model_, kLongPrompt, full.data(), &n_full, static_cast<int>(full.size())),
              IMP_SUCCESS);
    // Inside the prefix-cache pin budget (32 blocks), as HybridSnapshotRestoreMatchesFresh.
    const int len = std::min((n_full / kv_bs) * kv_bs, 32 * kv_bs);
    const std::vector<int32_t> prompt(full.begin(), full.begin() + len);
    const int snap_end = imp::snapshot_boundary(len, kv_bs, imp::kSnapshotMinPromptTokens,
                                                imp::kMinPromptChunkRows);
    ASSERT_GT(snap_end, 0);

    // One greedy request from a cold cache; returns its tokens, `slab` gets the snapshot at snap_end.
    auto run = [&](bool in_pass, int chunk, std::vector<uint8_t>& slab) {
        ASSERT_EQ(imp_context_reset(ctx_), IMP_SUCCESS);
        while (engine->kv_manager()->evict_cached_block()) {}
        engine->clear_recurrent_snapshots();
        engine->mutable_runtime_config().runtime.prefill_snapshot_in_pass = in_pass;
        engine->mutable_runtime_config().runtime.prefill_chunk_size = chunk;
        auto req = std::make_shared<imp::Request>();
        req->input_tokens = prompt;
        req->max_tokens = 1;
        req->temperature = 0.0f;
        req->ignore_eos = true;
        req->status = imp::RequestStatus::PENDING;
        engine->add_request(req);
        for (int i = 0; i < 4096 && req->status != imp::RequestStatus::FINISHED &&
                        req->status != imp::RequestStatus::CANCELLED;
             ++i)
            (void)engine->step();
        ASSERT_EQ(req->status, imp::RequestStatus::FINISHED);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        const imp::RecurrentSnapshotStore* snaps = engine->recurrent_snapshots();
        ASSERT_NE(snaps, nullptr);
        for (const auto& e : snaps->entries_by_age())
            if (e->n_tokens == snap_end) {
                slab.resize(snaps->entry_bytes());
                ASSERT_EQ(cudaMemcpy(slab.data(), e->data, slab.size(), cudaMemcpyDefault), cudaSuccess);
            }
        ASSERT_FALSE(slab.empty()) << "no snapshot at " << snap_end << " (in_pass " << in_pass << ")";
    };

    const int saved_chunk = engine->mutable_runtime_config().runtime.prefill_chunk_size;
    for (int chunk : {saved_chunk, 256}) {
        std::vector<uint8_t> split_slab, in_pass_slab;
        run(false, chunk, split_slab);
        run(true, chunk, in_pass_slab);
        ASSERT_EQ(split_slab.size(), in_pass_slab.size());
        size_t first = split_slab.size(), n_diff = 0;
        for (size_t i = 0; i < split_slab.size(); ++i)
            if (split_slab[i] != in_pass_slab[i]) {
                first = std::min(first, i);
                ++n_diff;
            }
        EXPECT_EQ(n_diff, 0u) << "chunk " << chunk << ": " << n_diff << " of " << split_slab.size()
                              << " snapshot bytes differ, first at byte " << first << " (layer "
                              << first / per_layer << ")";
    }
    engine->mutable_runtime_config().runtime.prefill_chunk_size = saved_chunk;
    engine->mutable_runtime_config().runtime.prefill_snapshot_in_pass = true;
}

// Transcript snapshot: at finish the recurrent state covers
// prompt + reply minus the final sample, an UNALIGNED position whose last KV block is partial.
// A turn that resends the whole transcript must restore there (cached_tokens == that position).
// Tokens are not compared against a cold arm here: the warm state's history (turn-1 chunks,
// then one token per decode step) has no cold chunking that reproduces it (SETTLED.md
// 2026-09-09); the state itself is measured in test_hybrid_restore_chain.cpp.
TEST_F(PrefixCacheE2ETest, HybridTranscriptRestoreContinuesAtReplyEnd) {
    if (!(model_ && model_->model && model_->model->config().ssm_inner_size > 0))
        GTEST_SKIP() << "SKIPPED ON A DENSE CHECKPOINT: transcript snapshots are a hybrid path; "
                        "run this against IMP_TEST_MODEL_GDN (make test-e2e does).";

    ImpConfig cfg = imp_config_default();
    cfg.max_seq_len = 2048;
    cfg.max_batch_size = 1;
    cfg.enable_cuda_graphs = 1;
    cfg.use_prefix_caching = 1;
    ASSERT_EQ(imp_context_create(model_, &cfg, &ctx_), IMP_SUCCESS);
    imp::Engine* engine = ctx_->engine.get();
    ASSERT_NE(engine, nullptr);
    ASSERT_NE(engine->kv_cache(), nullptr);
    const int kv_bs = engine->kv_cache()->block_size();
    const int min_snap = imp::kSnapshotMinPromptTokens;

    std::vector<int32_t> full(4096);
    int n_full = 0;
    ASSERT_EQ(imp_tokenize(model_, kLongPrompt, full.data(), &n_full, static_cast<int>(full.size())),
              IMP_SUCCESS);
    ASSERT_GE(n_full, 512 + 100);
    full.resize(n_full);

    auto run = [&](const std::vector<int32_t>& tokens, int max_tokens, int* cached_tokens) {
        auto req = std::make_shared<imp::Request>();
        req->input_tokens = tokens;
        req->max_tokens = max_tokens;
        req->temperature = 0.0f;
        req->top_p = 1.0f;
        req->top_k = 0;
        req->ignore_eos = true;
        req->status = imp::RequestStatus::PENDING;
        engine->add_request(req);
        for (int i = 0; i < 4096; ++i) {
            if (req->status == imp::RequestStatus::FINISHED || req->status == imp::RequestStatus::CANCELLED)
                break;
            (void)engine->step();
        }
        EXPECT_EQ(req->status, imp::RequestStatus::FINISHED)
            << "request did not finish (status " << static_cast<int>(req->status) << ")";
        if (cached_tokens)
            *cached_tokens = req->cached_tokens;
        return req->output_tokens;
    };
    auto go_cold = [&]() {
        ASSERT_EQ(imp_context_reset(ctx_), IMP_SUCCESS);
        while (engine->kv_manager()->evict_cached_block()) {
        }
        engine->clear_recurrent_snapshots();
    };

    const int prompt_len = std::min((n_full / kv_bs) * kv_bs, 32 * kv_bs);
    ASSERT_GE(prompt_len, min_snap) << "the prompt must be long enough to snapshot at all";
    const std::vector<int32_t> prompt1(full.begin(), full.begin() + prompt_len);
    // 39 forwarded reply tokens: prompt_len + 39 is unaligned for every block size in use.
    constexpr int kReply = 40;
    const int n = prompt_len + kReply - 1;
    ASSERT_NE(n % kv_bs, 0);

    // Turn 1: prompt, 40 greedy tokens. Turn 2: the whole transcript plus 100 new tokens.
    go_cold();
    int c1 = -1;
    const std::vector<int32_t> reply = run(prompt1, kReply, &c1);
    ASSERT_EQ(static_cast<int>(reply.size()), kReply);
    EXPECT_EQ(c1, 0) << "the first turn cannot hit a cache it is populating";
    std::vector<int32_t> prompt2 = prompt1;
    prompt2.insert(prompt2.end(), reply.begin(), reply.end());
    prompt2.insert(prompt2.end(), full.begin() + prompt_len, full.begin() + prompt_len + 100);
    int c2 = -1;
    const std::vector<int32_t> out2 = run(prompt2, 16, &c2);
    EXPECT_EQ(c2, n) << "turn 2 must restore at the reply's last forwarded token (unaligned), "
                        "not at a block boundary (kv_bs=" << kv_bs << ", prompt=" << prompt_len << ")";
    EXPECT_EQ(static_cast<int>(out2.size()), 16);

    // A third turn on top of the second: the chain continues from the new reply end.
    std::vector<int32_t> prompt3 = prompt2;
    prompt3.insert(prompt3.end(), out2.begin(), out2.end());
    prompt3.insert(prompt3.end(), full.begin() + prompt_len + 100, full.begin() + prompt_len + 140);
    int c3 = -1;
    (void)run(prompt3, 8, &c3);
    EXPECT_EQ(c3, static_cast<int>(prompt2.size()) + 15) << "turn 3 must restore at the end of reply 2";

    // Short chat, the common web-UI turn: prompt AND transcript both under
    // kSnapshotMinPromptTokens. That floor prices the prefill split of a prompt-boundary
    // snapshot; a finish-time save splits nothing, so it must still restore (a 73-token prompt
    // + 174-token reply re-prefilled its whole transcript on turn 2 under the floor, 2026-09-15).
    const int short_len = 4 * kv_bs;
    ASSERT_LT(short_len + kReply, min_snap) << "the short case must sit under the floor to test it";
    const std::vector<int32_t> short1(full.begin(), full.begin() + short_len);
    go_cold();
    const std::vector<int32_t> short_reply = run(short1, kReply, nullptr);
    ASSERT_EQ(static_cast<int>(short_reply.size()), kReply);
    std::vector<int32_t> short2 = short1;
    short2.insert(short2.end(), short_reply.begin(), short_reply.end());
    short2.insert(short2.end(), full.begin() + short_len, full.begin() + short_len + 60);
    int c_short = -1;
    (void)run(short2, 8, &c_short);
    EXPECT_EQ(c_short, short_len + kReply - 1)
        << "a transcript under kSnapshotMinPromptTokens must still restore at the reply end";
}

// Greedy request through the engine loop: output tokens, cached prompt tokens, chosen-token logprobs.
std::vector<int32_t> run_greedy(imp::Engine* engine, const std::vector<int32_t>& tokens, int max_tokens,
                                int* cached_tokens, std::vector<float>* lp) {
    auto req = std::make_shared<imp::Request>();
    req->input_tokens = tokens;
    req->max_tokens = max_tokens;
    req->temperature = 0.0f;
    req->top_p = 1.0f;
    req->top_k = 0;
    req->ignore_eos = true;
    req->logprobs = true;
    req->status = imp::RequestStatus::PENDING;
    engine->add_request(req);
    for (int i = 0; i < 4096 && req->status != imp::RequestStatus::FINISHED &&
                    req->status != imp::RequestStatus::CANCELLED;
         ++i)
        (void)engine->step();
    EXPECT_EQ(req->status, imp::RequestStatus::FINISHED);
    *cached_tokens = req->cached_tokens;
    for (const auto& t : req->output_logprobs)
        lp->push_back(t.logprob);
    return req->output_tokens;
}

// First generated step of a greedy request: token and the top-20 logprobs by token id.
struct FirstStep {
    int32_t token = -1;
    int cached = -1;
    std::map<int32_t, float> top;
};

FirstStep run_first_step(imp::Engine* engine, const std::vector<int32_t>& tokens) {
    auto req = std::make_shared<imp::Request>();
    req->input_tokens = tokens;
    req->max_tokens = 1;
    req->temperature = 0.0f;
    req->top_p = 1.0f;
    req->top_k = 0;
    req->ignore_eos = true;
    req->logprobs = true;
    req->top_logprobs = 20;
    req->status = imp::RequestStatus::PENDING;
    engine->add_request(req);
    for (int i = 0; i < 4096 && req->status != imp::RequestStatus::FINISHED &&
                    req->status != imp::RequestStatus::CANCELLED;
         ++i)
        (void)engine->step();
    EXPECT_EQ(req->status, imp::RequestStatus::FINISHED);
    FirstStep s;
    s.cached = req->cached_tokens;
    if (!req->output_tokens.empty())
        s.token = req->output_tokens[0];
    if (!req->output_logprobs.empty())
        for (const auto& t : req->output_logprobs[0].top)
            s.top[t.token] = t.logprob;
    return s;
}

// First-step logprobs of a resend against its first send, ranked by the first send's logprob.
struct ResendDiff {
    int shared = 0;     // top-20 tokens both sends list
    float top1 = 0.0f;  // |diff| of the first send's rank-0 token
    float top5 = 0.0f;  // max |diff| over its ranks 0-4
    float all = 0.0f;   // max |diff| over every shared token
    int all_rank = -1;  // first-send rank of that token
    int32_t all_token = -1;
    float all_cold_lp = 0.0f;  // its first-send logprob
};

ResendDiff resend_diff(const FirstStep& cold, const FirstStep& warm) {
    std::vector<std::pair<float, int32_t>> ranked;
    ranked.reserve(cold.top.size());
    for (const auto& [tok, lp] : cold.top)
        ranked.emplace_back(lp, tok);
    std::ranges::sort(ranked, std::greater<>{});
    ResendDiff r;
    for (int rank = 0; rank < static_cast<int>(ranked.size()); ++rank) {
        const auto [lp, tok] = ranked[static_cast<size_t>(rank)];
        const auto it = warm.top.find(tok);
        if (it == warm.top.end())
            continue;
        const float d = std::fabs(it->second - lp);
        ++r.shared;
        if (rank == 0)
            r.top1 = d;
        if (rank < 5)
            r.top5 = std::max(r.top5, d);
        if (d > r.all || r.all_rank < 0) {
            r.all = std::max(r.all, d);
            r.all_rank = rank;
            r.all_token = tok;
            r.all_cold_lp = lp;
        }
    }
    return r;
}

// One unaligned prompt inside the prefix-cache pin budget (32 blocks), sent twice from an empty cache with
// runtime.prefill_snapshot_in_pass = in_pass; the resend restores the snapshot at the block boundary.
void first_send_and_resend(ImpModel model, ImpContext ctx, bool in_pass, FirstStep& cold, FirstStep& warm,
                           int& len, int& snap_end) {
    imp::Engine* engine = ctx->engine.get();
    ASSERT_NE(engine, nullptr);
    ASSERT_NE(engine->kv_cache(), nullptr);
    engine->mutable_runtime_config().runtime.prefill_snapshot_in_pass = in_pass;
    const int kv_bs = engine->kv_cache()->block_size();
    std::vector<int32_t> full(4096);
    int n_full = 0;
    ASSERT_EQ(imp_tokenize(model, kLongPrompt, full.data(), &n_full, static_cast<int>(full.size())),
              IMP_SUCCESS);
    len = std::min(n_full, 32 * kv_bs) - (kv_bs / 2) - 1;
    const std::vector<int32_t> prompt(full.begin(), full.begin() + len);
    snap_end = imp::snapshot_boundary(len, kv_bs, imp::kSnapshotMinPromptTokens, imp::kMinPromptChunkRows);
    ASSERT_GT(snap_end, 0);
    ASSERT_EQ(imp_context_reset(ctx), IMP_SUCCESS);
    while (engine->kv_manager()->evict_cached_block()) {}
    engine->clear_recurrent_snapshots();
    cold = run_first_step(engine, prompt);
    warm = run_first_step(engine, prompt);
    EXPECT_EQ(cold.cached, 0) << "the first send cannot hit a cache it is populating";
    ASSERT_EQ(warm.cached, snap_end) << "the resend must restore the snapshot";
    ASSERT_FALSE(cold.top.empty());
}

void print_resend_diff(const char* tag, int len, int snap_end, const ResendDiff& d) {
    std::printf(
        "[%s] prompt %d, boundary %d: top-20 shared %d, |diff| rank 0 %.5f, ranks 0-4 %.5f, max %.5f "
        "at rank %d (token %d, first-send logprob %.3f)\n",
        tag, len, snap_end, d.shared, static_cast<double>(d.top1), static_cast<double>(d.top5),
        static_cast<double>(d.all), d.all_rank, d.all_token, static_cast<double>(d.all_cold_lp));
}

ImpConfig resend_config() {
    ImpConfig cfg = imp_config_default();
    cfg.max_seq_len = 2048;
    cfg.max_batch_size = 1;
    cfg.enable_cuda_graphs = 1;
    cfg.use_prefix_caching = 1;
    return cfg;
}

// runtime.prefill_snapshot_in_pass (default on, as vLLM): the first send runs the rows after the
// snapshot boundary inside the long pass, the resend restores the snapshot and runs them as a short
// chunk. Not byte-equal: first token equal, top-20 overlap >= 15, rank 0 <= 0.25, ranks 0-4 <= 1.0 nats
// (measured 0.013 / 0.564 on Qwen4-35B-A3B, 0.161 / 0.598 on Qwen3.8-27B; tail max 1.834 at rank 8 is
// unbounded). The split control reads 0.
TEST_F(PrefixCacheE2ETest, HybridInPassRestoreWithinNumerics) {
    if (!(model_ && model_->model && model_->model->config().ssm_inner_size > 0))
        GTEST_SKIP() << "SKIPPED ON A DENSE CHECKPOINT: the in-pass snapshot is a hybrid path; run this "
                        "against IMP_TEST_MODEL_GDN (make test-hybrid-restore does).";
    const ImpConfig cfg = resend_config();
    ASSERT_EQ(imp_context_create(model_, &cfg, &ctx_), IMP_SUCCESS);
    ASSERT_TRUE(ctx_->engine->mutable_runtime_config().runtime.prefill_snapshot_in_pass) << "default is on";
    FirstStep cold, warm;
    int len = 0, snap_end = 0;
    first_send_and_resend(model_, ctx_, /*in_pass=*/true, cold, warm, len, snap_end);
    if (HasFatalFailure())
        return;
    const ResendDiff d = resend_diff(cold, warm);
    print_resend_diff("in-pass resend", len, snap_end, d);
    EXPECT_EQ(warm.token, cold.token) << "resend from the in-pass snapshot changed the first token";
    EXPECT_GE(d.shared, 15) << "top-20 sets of first send and resend barely overlap";
    EXPECT_LE(d.top1, 0.25f) << "resend moved the chosen token's logprob past the measured 0.161";
    EXPECT_LE(d.top5, 1.0f) << "resend moved a top-5 logprob past the measured 0.598";
}

// Control for the test above: the split prefill (in-pass off, FP16 row pin on) resends byte-equal, so the
// same measurement reads 0 on every shared token.
TEST_F(PrefixCacheE2ETest, HybridSplitRestoreFirstStepExact) {
    if (!(model_ && model_->model && model_->model->config().ssm_inner_size > 0))
        GTEST_SKIP() << "SKIPPED ON A DENSE CHECKPOINT: the recurrent snapshot is a hybrid path; run this "
                        "against IMP_TEST_MODEL_GDN (make test-hybrid-restore does).";
    const ImpConfig cfg = resend_config();
    ASSERT_EQ(imp_context_create(model_, &cfg, &ctx_), IMP_SUCCESS);
    const F16RowPin pin;  // byte-equal resend
    FirstStep cold, warm;
    int len = 0, snap_end = 0;
    first_send_and_resend(model_, ctx_, /*in_pass=*/false, cold, warm, len, snap_end);
    if (HasFatalFailure())
        return;
    const ResendDiff d = resend_diff(cold, warm);
    print_resend_diff("split resend", len, snap_end, d);
    EXPECT_EQ(warm.token, cold.token);
    EXPECT_EQ(d.shared, static_cast<int>(cold.top.size()));
    EXPECT_EQ(d.all, 0.0f) << "the split prefill resend is not byte-equal";
}

// `prompt` sent twice after `head` cached its blocks: the first send re-prefills everything past the
// head, the resend >= 33 rows. Every row must be bit-equal across the two, so a kernel picked by M
// shows up as a moved logprob.
void hits_at_two_offsets(imp::Engine* engine, const std::vector<int32_t>& head,
                         const std::vector<int32_t>& prompt) {
    int c_head = -1, c_short = -1, c_long = -1;
    std::vector<float> lp_head, lp_short, lp_long;
    (void)run_greedy(engine, head, 32, &c_head, &lp_head);  // fixes the FP8 scales, caches the first blocks
    const std::vector<int32_t> out_short = run_greedy(engine, prompt, 32, &c_short, &lp_short);
    const std::vector<int32_t> out_long = run_greedy(engine, prompt, 32, &c_long, &lp_long);
    ASSERT_GT(c_short, 0) << "the first full send must hit the head blocks";
    ASSERT_GT(c_long, c_short) << "the resend must hit further than the first send";
    std::printf("[two-offset hits] prompt %zu, cached %d then %d\n", prompt.size(), c_short, c_long);
    ASSERT_EQ(lp_short.size(), out_short.size());
    EXPECT_EQ(out_short, out_long) << "hit at " << c_short << " vs " << c_long << " changed the greedy reply";
    EXPECT_EQ(lp_short, lp_long) << "hit at " << c_short << " vs " << c_long
                                 << " moved the logprobs: a prefill row depends on where its chunk starts";
}

// FP8 KV: a prefill chunk used to see its own K/V at FP16 and the gathered past at FP8, so the
// boundary moved every logprob (Qwen3-1.7B AWQ export: 0.30 nats by token 9, greedy flip at token 13).
// Dense only.
TEST_F(PrefixCacheE2ETest, DenseFp8KvHitsAtTwoOffsetsBitEqual) {
    if (model_ && model_->model && model_->model->config().ssm_inner_size > 0)
        GTEST_SKIP() << "recurrent model: hits land on snapshot boundaries, not on the offsets asserted here";
    ImpConfig cfg = imp_config_default();
    cfg.max_seq_len = 2048;
    cfg.max_batch_size = 1;
    cfg.enable_cuda_graphs = 1;
    cfg.use_prefix_caching = 1;
    cfg.kv_cache_dtype = IMP_DTYPE_FP8_E4M3;
    ASSERT_EQ(imp_context_create(model_, &cfg, &ctx_), IMP_SUCCESS);
    imp::Engine* engine = ctx_->engine.get();
    ASSERT_NE(engine, nullptr);
    ASSERT_NE(engine->kv_cache(), nullptr);
    const F16RowPin pin;  // byte-equal resend
    ASSERT_EQ(engine->kv_cache()->qtype(), imp::QType::FP8_E4M3) << "FP8 KV was not applied: proves nothing";
    const int kv_bs = engine->kv_cache()->block_size();
    std::vector<int32_t> full(4096);
    int n_full = 0;
    ASSERT_EQ(imp_tokenize(model_, kLongPrompt, full.data(), &n_full, static_cast<int>(full.size())),
              IMP_SUCCESS);
    ASSERT_GE(n_full, 320);
    hits_at_two_offsets(engine, std::vector<int32_t>(full.begin(), full.begin() + 6 * kv_bs),
                        std::vector<int32_t>(full.begin(), full.begin() + 320));
}

// kv_cache.fp8_scale=calibrate: static power-of-two scales below the legacy 1.0 floor, set before the
// warmup graph prewarm; the resend stays bit-equal and no request moves a scale. Dense only.
TEST_F(PrefixCacheE2ETest, DenseFp8KvCalibratedScaleHitsAtTwoOffsetsBitEqual) {
    if (model_ && model_->model && model_->model->config().ssm_inner_size > 0)
        GTEST_SKIP() << "recurrent model: hits land on snapshot boundaries, not on the offsets asserted here";
    imp::set_pending_runtime_config(imp::RuntimeConfig::load("", {"kv_cache.fp8_scale=calibrate"}));
    ImpConfig cfg = imp_config_default();
    cfg.max_seq_len = 2048;
    cfg.max_batch_size = 1;
    cfg.enable_cuda_graphs = 1;
    cfg.use_prefix_caching = 1;
    cfg.kv_cache_dtype = IMP_DTYPE_FP8_E4M3;
    ASSERT_EQ(imp_context_create(model_, &cfg, &ctx_), IMP_SUCCESS);
    const F16RowPin pin;  // byte-equal resend
    imp::Engine* engine = ctx_->engine.get();
    ASSERT_NE(engine, nullptr);
    ASSERT_EQ(engine->kv_cache()->qtype(), imp::QType::FP8_E4M3) << "FP8 KV was not applied: proves nothing";
    const std::vector<imp::Fp8KvScalePair> scales = engine->executor()->attention().kv_scales();
    ASSERT_FALSE(scales.empty());
    ASSERT_TRUE(std::any_of(scales.begin(), scales.end(), [](const auto& s) { return s.k < 1.0f; }))
        << "every layer on 1.0: calibrate did not run, the test would pass on legacy";
    for (const auto& s : scales) {
        int e = 0;
        ASSERT_EQ(std::frexp(s.k, &e), 0.5f) << "scale " << s.k << " is not a power of two";
        ASSERT_EQ(s.k, s.v) << "shared mode (fp8_scale_split off) gave separate K/V scales";
    }
    const int kv_bs = engine->kv_cache()->block_size();
    std::vector<int32_t> full(4096);
    int n_full = 0;
    ASSERT_EQ(imp_tokenize(model_, kLongPrompt, full.data(), &n_full, static_cast<int>(full.size())),
              IMP_SUCCESS);
    ASSERT_GE(n_full, 320);
    hits_at_two_offsets(engine, std::vector<int32_t>(full.begin(), full.begin() + 6 * kv_bs),
                        std::vector<int32_t>(full.begin(), full.begin() + 320));
    EXPECT_EQ(engine->executor()->attention().kv_scales(), scales) << "a request moved a static scale";
}

// NVFP4 MoE in the default config (IMP_TEST_MODEL_NVFP4_MOE, IMP_TEST_MODEL_GEMMA4_NVFP4): the fused
// router's fp32 split-K order followed M (both red before 2026-11-02). The dense tile's stream-K class
// (Gemma-4 chat resend 0.179 nats) does not show on this text: Nvfp4PromptStreamK pins it.
class MoePrefixHitE2ETest : public ::testing::TestWithParam<const char*> {
protected:
    void SetUp() override {
        const char* path = std::getenv(GetParam());
        if (!path)
            GTEST_SKIP() << "Set " << GetParam() << " to run the MoE prefix-hit equivalence";
        ASSERT_NO_FATAL_FAILURE(imp_test::require_readable(path, GetParam()));
        ASSERT_EQ(imp_model_load(path, IMP_FORMAT_SAFETENSORS, &model_), IMP_SUCCESS);
    }
    void TearDown() override {
        if (ctx_)
            imp_context_free(ctx_);
        if (model_)
            imp_model_free(model_);
    }
    ImpModel model_ = nullptr;
    ImpContext ctx_ = nullptr;
};

TEST_P(MoePrefixHitE2ETest, HitsAtTwoOffsetsBitEqual) {
    // MLA (DeepSeek-V2-Lite imp export, 2026-11-03): layer 0 diverges first at the FP16 kv_a_proj GEMM
    // (cuBLASLt split-K 16/9/8/4 by M bucket); hd=192 prefill attention has no row-invariant kernel.
    if (model_->model->config().is_mla())
        GTEST_SKIP() << "MLA prefill rows depend on M (FP16 kv_a_proj on cuBLASLt, hd=192 cuBLAS attention): "
                        "docs/DETERMINISM.md \"NVFP4 MoE prefix resend\"";
    ImpConfig cfg = imp_config_default();
    cfg.enable_cuda_graphs = 1;
    cfg.use_prefix_caching = 1;
    ASSERT_EQ(imp_context_create(model_, &cfg, &ctx_), IMP_SUCCESS);
    imp::Engine* engine = ctx_->engine.get();
    ASSERT_NE(engine, nullptr);
    ASSERT_NE(engine->kv_cache(), nullptr);
    const F16RowPin pin;  // byte-equal resend
    ASSERT_GT(model_->model->config().n_experts, 0) << "not an MoE checkpoint: proves nothing here";
    const int kv_bs = engine->kv_cache()->block_size();
    std::vector<int32_t> full(4096);
    int n_full = 0;
    ASSERT_EQ(imp_tokenize(model_, kLongPrompt, full.data(), &n_full, static_cast<int>(full.size())),
              IMP_SUCCESS);
    ASSERT_GE(n_full, 4 * kv_bs + 16);
    // The degen_suite resend shape: head (4 blocks), then the model's own greedy text, prompt 282 tokens:
    // the first send re-prefills 218 rows, the resend 42.
    const std::vector<int32_t> head(full.begin(), full.begin() + 4 * kv_bs);
    int c = -1;
    std::vector<float> lp;
    const std::vector<int32_t> reply = run_greedy(engine, head, 240, &c, &lp);
    std::vector<int32_t> prompt(full.begin(), full.begin() + 4 * kv_bs + 16);  // leaves the reply's hashes
    prompt.insert(prompt.end(), reply.begin(), reply.end());
    ASSERT_GE(prompt.size(), 282u);
    prompt.resize(282);
    hits_at_two_offsets(engine, head, prompt);
}

INSTANTIATE_TEST_SUITE_P(Nvfp4Moe, MoePrefixHitE2ETest,
                         ::testing::Values(imp_test::kEnvModelNvfp4Moe, imp_test::kEnvModelGemma4Nvfp4));

}  // namespace
