// DSpark block drafter (src/runtime/dspark_drafter.cu) against the FP32 reference forward
// tools/analysis/dspark_reference.py on deepseek-ai/dflash_qwen3_8b_block7, same deterministic inputs.
#include "compute/gemm.h"
#include "core/process_diag.h"
#include "memory/vram_allocator.h"
#include "runtime/dspark_drafter.h"

#include <gtest/gtest.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <vector>

namespace {

std::string drafter_dir() {
    const char* v = std::getenv("IMP_TEST_MODEL_DSPARK");
    return (v && *v) ? v : "/models/dflash_qwen3_8b_block7";
}

// dspark_reference.py: feature [i][j] = 2 sin(0.37 i + 0.011 j), rounded to BF16.
std::vector<half> features(int rows, int cols) {
    std::vector<half> f(static_cast<size_t>(rows) * cols);
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < cols; ++j)
            f[(static_cast<size_t>(i) * cols) + j] = __float2half(
                __bfloat162float(__float2bfloat16(2.0f * std::sin((0.37f * i) + (0.011f * j)))));
    return f;
}

// `python3 -I tools/analysis/dspark_reference.py <drafter> <target> out.json 24` (FP32, CPU).
const std::vector<int32_t> kRefIds = {305, 6174, 432, 374,
                                      374, 264,  374};  // block row r -> position C + r + 1

constexpr imp::DSparkOptions kEager16{.fp8 = false, .graph = false, .target_path = {}};

class DSparkDrafterTest : public ::testing::Test {
protected:
    void SetUp() override {
        if (!std::filesystem::exists(drafter_dir() + "/model.safetensors"))
            GTEST_SKIP() << "no drafter checkpoint at " << drafter_dir() << " (IMP_TEST_MODEL_DSPARK)";
        ASSERT_EQ(cudaStreamCreate(&stream_), cudaSuccess);
        ASSERT_TRUE(va_.init());
        const std::string err = dr_.load(va_, drafter_dir(), 4096, 36, 256, stream_, kEager16);
        ASSERT_TRUE(err.empty()) << err;
        const int cols = dr_.feature_dim();
        ASSERT_EQ(cols, 5 * 4096);
        host_ = features(kCtx, cols);
        ASSERT_EQ(cudaMalloc(&feat_, host_.size() * sizeof(half)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(feat_, host_.data(), host_.size() * sizeof(half), cudaMemcpyHostToDevice),
                  cudaSuccess);
    }
    void TearDown() override {
        cudaFree(feat_);
        if (stream_)
            cudaStreamDestroy(stream_);
    }
    const half* rows(int r0) const { return feat_ + (static_cast<size_t>(r0) * dr_.feature_dim()); }

    static constexpr int kCtx = 24;
    imp::VRAMAllocator va_;  // outlives dr_
    imp::DSparkDrafter dr_;
    cudaStream_t stream_ = nullptr;
    std::vector<half> host_;
    half* feat_ = nullptr;
};

TEST_F(DSparkDrafterTest, BlockMatchesReference) {
    dr_.append_ctx(rows(0), dr_.feature_dim(), kCtx, 0, stream_);
    EXPECT_EQ(dr_.ctx_rows(), kCtx);
    EXPECT_EQ(dr_.propose(785, kCtx, stream_), kRefIds);
}

TEST_F(DSparkDrafterTest, ContextInTwoPartsAndRollback) {
    dr_.append_ctx(rows(0), dr_.feature_dim(), kCtx / 2, 0, stream_);
    dr_.append_ctx(rows(kCtx / 2), dr_.feature_dim(), kCtx - (kCtx / 2), kCtx / 2, stream_);
    EXPECT_EQ(dr_.propose(785, kCtx, stream_), kRefIds) << "context K/V appended in two parts";
    // A verify rolls back: rows from position 20 on are replaced by the same rows again.
    dr_.append_ctx(rows(20), dr_.feature_dim(), kCtx - 20, 20, stream_);
    EXPECT_EQ(dr_.ctx_rows(), kCtx);
    EXPECT_EQ(dr_.propose(785, kCtx, stream_), kRefIds) << "rollback to position 20 + re-append";
    dr_.reset();
    EXPECT_EQ(dr_.ctx_rows(), 0);
}

TEST_F(DSparkDrafterTest, Fp8WeightsTrackReference) {
    imp::DSparkDrafter f8;
    ASSERT_TRUE(
        f8.load(va_, drafter_dir(), 4096, 36, 256, stream_, {.fp8 = true, .graph = false, .target_path = {}})
            .empty());
    EXPECT_LT(f8.device_bytes(), dr_.device_bytes() * 6 / 10);
    f8.append_ctx(rows(0), f8.feature_dim(), kCtx, 0, stream_);
    const std::vector<int32_t> ids = f8.propose(785, kCtx, stream_);
    ASSERT_EQ(ids.size(), kRefIds.size());
    int same = 0;
    for (size_t i = 0; i < ids.size(); ++i)
        same += ids[i] == kRefIds[i] ? 1 : 0;
    EXPECT_GE(same, 6) << "FP8 drafts agreeing with the FP32 reference (FP16 weights: 7 of 7)";
    f8.append_ctx(rows(20), f8.feature_dim(), kCtx - 20, 20, stream_);
    EXPECT_EQ(f8.propose(785, kCtx, stream_), ids) << "rollback + re-append";
}

// Propose 1 eager, 2 captured + replayed, 3 replayed after a rollback: the context length the graph
// reads moves 12 -> 24 -> 12.
TEST_F(DSparkDrafterTest, GraphReplayFollowsContextLength) {
    imp::DSparkDrafter g;
    ASSERT_TRUE(
        g.load(va_, drafter_dir(), 4096, 36, 256, stream_, {.fp8 = false, .graph = true, .target_path = {}})
            .empty());
    g.append_ctx(rows(0), g.feature_dim(), kCtx / 2, 0, stream_);
    const std::vector<int32_t> eager12 = g.propose(785, kCtx / 2, stream_);
    ASSERT_EQ(eager12.size(), kRefIds.size());
    EXPECT_EQ(g.graph_replays(), 0);
    g.append_ctx(rows(kCtx / 2), g.feature_dim(), kCtx - (kCtx / 2), kCtx / 2, stream_);
    EXPECT_EQ(g.propose(785, kCtx, stream_), kRefIds);
    EXPECT_EQ(g.graph_replays(), 1);
    g.append_ctx(nullptr, g.feature_dim(), 0, kCtx / 2, stream_);
    EXPECT_EQ(g.propose(785, kCtx / 2, stream_), eager12);
    EXPECT_EQ(g.graph_replays(), 2);
}

// z-lab DFlash layout (z-lab/Qwen3-8B-DFlash-b16): 16-row block, rows 1..15 draft, embed / lm_head borrowed
// from the target checkpoint. Same reference script and features; FP16 eager, then FP8 + graph.
std::string env_or(const char* name, const char* dflt) {
    const char* v = std::getenv(name);
    return (v && *v) ? v : dflt;
}

const std::vector<int32_t> kDFlashRefIds = {277, 11,  11,  594, 374, 374, 304, 304,
                                            382, 382, 382, 279, 311, 311, 311};  // row r -> C + r

TEST(DFlashDrafterTest, BlockMatchesReference) {
    const std::string dir = env_or("IMP_TEST_MODEL_DFLASH", "/models/Qwen3-8B-DFlash-b16");
    const std::string target = env_or("IMP_TEST_MODEL_DSPARK_TARGET", "/models/Qwen3-8B-NVFP4-cortecs");
    if (!std::filesystem::exists(dir + "/model.safetensors") || !std::filesystem::exists(target))
        GTEST_SKIP() << "no DFlash drafter at " << dir << " or target at " << target;
    // The reference ids hold for a fresh process. After the test-e2e suites before this one (engine flags
    // in ProcessDiag, cuBLASLt algos cached per M bucket) row 4 read 8, not 374; either reset alone fixed it.
    struct FreshProcessState {
        imp::ProcessDiag prev = imp::process_diag_current();
        FreshProcessState() {
            imp::process_diag_set(imp::ProcessDiag{});
            imp::gemm_cleanup();
        }
        ~FreshProcessState() { imp::process_diag_set(prev); }
    } const fresh;
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    imp::VRAMAllocator va;
    ASSERT_TRUE(va.init());
    constexpr int kCtx = 24;
    {
        imp::DSparkDrafter none;
        EXPECT_FALSE(none.load(va, dir, 4096, 36, 256, stream, kEager16).empty())
            << "no target path: embed / lm_head must be refused, not read from nowhere";
    }
    imp::DSparkDrafter dr;
    imp::DSparkOptions opt = kEager16;
    opt.target_path = target;
    const std::string err = dr.load(va, dir, 4096, 36, 256, stream, opt);
    ASSERT_TRUE(err.empty()) << err;
    ASSERT_EQ(dr.block_size(), 16);
    ASSERT_EQ(dr.draft_len(), 15);
    const std::vector<half> host = features(kCtx, dr.feature_dim());
    half* feat = nullptr;
    ASSERT_EQ(cudaMalloc(&feat, host.size() * sizeof(half)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(feat, host.data(), host.size() * sizeof(half), cudaMemcpyHostToDevice), cudaSuccess);
    dr.append_ctx(feat, dr.feature_dim(), kCtx, 0, stream);
    EXPECT_EQ(dr.propose(785, kCtx, stream), kDFlashRefIds);
    {
        // Target residual outliers (Qwen3-8B-NVFP4 features reach 7096): an FP16 fc output overflowed to inf
        // and every draft came back NaN (argmax INT_MAX, cut by propose).
        std::vector<half> big = host;
        for (size_t i = 0; i < big.size(); i += 61)
            big[i] = __float2half(7096.0f);
        half* bf = nullptr;
        ASSERT_EQ(cudaMalloc(&bf, big.size() * sizeof(half)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(bf, big.data(), big.size() * sizeof(half), cudaMemcpyHostToDevice), cudaSuccess);
        imp::DSparkDrafter o;
        ASSERT_TRUE(o.load(va, dir, 4096, 36, 256, stream, opt).empty());
        o.append_ctx(bf, o.feature_dim(), kCtx, 0, stream);
        EXPECT_EQ(o.propose(785, kCtx, stream).size(), kDFlashRefIds.size())
            << "non-finite drafts on outliers";
        cudaFree(bf);
    }

    imp::DSparkDrafter g;
    opt.fp8 = true;
    opt.graph = true;
    ASSERT_TRUE(g.load(va, dir, 4096, 36, 256, stream, opt).empty());
    g.append_ctx(feat, g.feature_dim(), kCtx, 0, stream);
    const std::vector<int32_t> eager = g.propose(785, kCtx, stream);
    ASSERT_EQ(eager.size(), kDFlashRefIds.size());
    int same = 0;
    for (size_t i = 0; i < eager.size(); ++i)
        same += eager[i] == kDFlashRefIds[i] ? 1 : 0;
    EXPECT_GE(same, 12) << "FP8 drafts agreeing with the FP32 reference (measured 12 of 15; FP16 15 of 15)";
    EXPECT_EQ(g.propose(785, kCtx, stream), eager) << "graph replay";
    EXPECT_EQ(g.graph_replays(), 1);
    cudaFree(feat);
    cudaStreamDestroy(stream);
}

// DFlash2 (RadixArk/Qwen4-35B-A3B-Dflash2): causal block, conv around every sublayer, chain selector over
// the top-16 logits, 2047-key window. `dspark_reference.py <drafter> <target> out.json <ctx>` per case.
struct DFlash2Case {
    int ctx;
    int chunk;  // rows per append_ctx call
    std::vector<int32_t> ids;
};

TEST(DFlash2DrafterTest, BlockMatchesReference) {
    const std::string dir = env_or("IMP_TEST_MODEL_DFLASH2", "/models/Qwen4-35B-A3B-Dflash2");
    const std::string target = env_or("IMP_TEST_MODEL_DFLASH2_TARGET", "/models/Qwen4-35B-A3B-NVFP4");
    if (!std::filesystem::exists(dir + "/model.safetensors") || !std::filesystem::exists(target))
        GTEST_SKIP() << "no DFlash2 drafter at " << dir << " or target at " << target;
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    imp::VRAMAllocator va;
    ASSERT_TRUE(va.init());
    imp::DSparkOptions opt = kEager16;
    opt.target_path = target;
    // 2500: the window drops 453 rows. 6000 in 1000-row appends: the K / V rows compact. FP16 activations
    // against the FP32 reference: 53 of 56 ids (one late row off at 24, 25 and 57).
    int same_ids = 0;
    const std::vector<DFlash2Case> cases = {{24, 24, {3578, 11, 3238, 92, 80286, 209490, 55705}},
                                            {23, 23, {3578, 11, 3238, 92, 81232, 211305, 185194}},
                                            {25, 25, {3578, 11, 3238, 11304, 22462, 58404, 7794}},
                                            {56, 56, {1277, 45586, 2228, 6374, 98560, 22853, 167742}},
                                            {57, 57, {1278, 2357, 2228, 6374, 126141, 216035, 232901}},
                                            {200, 200, {455, 1657, 735, 220, 15243, 48593, 7420}},
                                            {2500, 1000, {267, 25, 42, 11, 264, 11173, 49825}},
                                            {6000, 1000, {267, 25, 220, 220, 264, 314, 24039}}};
    for (const DFlash2Case& c : cases) {
        imp::DSparkDrafter dr;
        const std::string err = dr.load(va, dir, 2048, 40, 1 << 20, stream, opt);
        ASSERT_TRUE(err.empty()) << err;
        ASSERT_EQ(dr.block_size(), 8);
        ASSERT_EQ(dr.draft_len(), 7);
        ASSERT_EQ(dr.feature_dim(), 5 * 2048);
        const std::vector<half> host = features(c.ctx, dr.feature_dim());
        half* feat = nullptr;
        ASSERT_EQ(cudaMalloc(&feat, host.size() * sizeof(half)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(feat, host.data(), host.size() * sizeof(half), cudaMemcpyHostToDevice),
                  cudaSuccess);
        for (int r = 0; r < c.ctx; r += c.chunk)
            dr.append_ctx(feat + (static_cast<size_t>(r) * dr.feature_dim()), dr.feature_dim(),
                          std::min(c.chunk, c.ctx - r), r, stream);
        const std::vector<int32_t> ids = dr.propose(785, c.ctx, stream);
        ASSERT_EQ(ids.size(), c.ids.size()) << "ctx " << c.ctx;
        int same = 0;
        for (size_t i = 0; i < ids.size(); ++i)
            same += ids[i] == c.ids[i] ? 1 : 0;
        EXPECT_GE(same, 6) << "ctx " << c.ctx;
        same_ids += same;
        cudaFree(feat);
    }
    EXPECT_GE(same_ids, 53) << "of 56 over 8 contexts";
    // FP8 weights + graph replay: the serving configuration.
    imp::DSparkDrafter g;
    opt.fp8 = true;
    opt.graph = true;
    ASSERT_TRUE(g.load(va, dir, 2048, 40, 1 << 20, stream, opt).empty());
    const std::vector<half> host = features(24, g.feature_dim());
    half* feat = nullptr;
    ASSERT_EQ(cudaMalloc(&feat, host.size() * sizeof(half)), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(feat, host.data(), host.size() * sizeof(half), cudaMemcpyHostToDevice), cudaSuccess);
    g.append_ctx(feat, g.feature_dim(), 24, 0, stream);
    const std::vector<int32_t> eager = g.propose(785, 24, stream);
    ASSERT_EQ(eager.size(), cases[0].ids.size());
    int same = 0;
    for (size_t i = 0; i < eager.size(); ++i)
        same += eager[i] == cases[0].ids[i] ? 1 : 0;
    EXPECT_GE(same, 4) << "FP8 drafts agreeing with the FP32 reference";
    EXPECT_EQ(g.propose(785, 24, stream), eager) << "graph replay";
    EXPECT_EQ(g.graph_replays(), 1);
    cudaFree(feat);
    cudaStreamDestroy(stream);
}

// NVFP4 DFlash2 (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant): block 16, is_causal false, W4A16 weights,
// embedding and head from the NVFP4 target. Reference: dspark_reference.py <drafter> <target> out.json <ctx>.
TEST(DFlash2DrafterTest, Nvfp4NonCausalBlockMatchesReference) {
    const std::string dir = env_or("IMP_TEST_MODEL_DFLASH2_NVFP4",
                                   "/models/Muse-Glimmer-1.5-30B-NVFP4-assistant");
    const std::string target = env_or("IMP_TEST_MODEL_DFLASH2_NVFP4_TARGET",
                                      "/models/Muse-Glimmer-1.5-30B-NVFP4");
    if (!std::filesystem::exists(dir + "/model.safetensors") || !std::filesystem::exists(target))
        GTEST_SKIP() << "no NVFP4 DFlash2 drafter at " << dir << " or target at " << target;
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    imp::VRAMAllocator va;
    ASSERT_TRUE(va.init());
    imp::DSparkDrafter dr;
    const std::string err = dr.load(va, dir, 6656, 52, 1 << 20, stream,
                                    {.graph = true, .target_path = target});
    ASSERT_TRUE(err.empty()) << err;
    ASSERT_EQ(dr.block_size(), 16);
    ASSERT_EQ(dr.draft_len(), 15);
    const std::vector<DFlash2Case> cases = {
        {24, 24, {2491, 38, 34110, 72, 328, 26436, 328, 4296, 220, 107528, 328, 14569, 37058, 7682, 8437}},
        {57, 57, {277, 704, 27879, 109387, 328, 41, 481, 923, 26, 33, 25, 28, 26, 430, 2330}},
        {2500,
         1000,
         {6497, 111917, 571, 198, 1303, 18001, 183277, 52943, 87172, 27325, 118686, 74778, 194601, 40305,
          46557}}};
    int same = 0;
    for (const DFlash2Case& c : cases) {
        dr.reset();
        const std::vector<half> host = features(c.ctx, dr.feature_dim());
        half* feat = nullptr;
        ASSERT_EQ(cudaMalloc(&feat, host.size() * sizeof(half)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(feat, host.data(), host.size() * sizeof(half), cudaMemcpyHostToDevice),
                  cudaSuccess);
        for (int r = 0; r < c.ctx; r += c.chunk)
            dr.append_ctx(feat + (static_cast<size_t>(r) * dr.feature_dim()), dr.feature_dim(),
                          std::min(c.chunk, c.ctx - r), r, stream);
        const std::vector<int32_t> ids = dr.propose(785, c.ctx, stream);
        ASSERT_EQ(ids.size(), c.ids.size()) << "ctx " << c.ctx;
        int hits = 0;
        for (size_t i = 0; i < ids.size(); ++i)
            hits += ids[i] == c.ids[i] ? 1 : 0;
        std::printf("ctx %d: %d of 15 reference ids\n", c.ctx, hits);
        same += hits;
        EXPECT_EQ(dr.propose(785, c.ctx, stream), ids) << "graph replay, ctx " << c.ctx;
        cudaFree(feat);
    }
    EXPECT_GE(same, 43) << "of 45 over 3 contexts (measured 44)";
    EXPECT_GT(dr.graph_replays(), 0);
    cudaStreamDestroy(stream);
}

// Two sequences in one propose pass get the drafts and the lattice each gets alone, eager and replayed.
TEST(DFlash2DrafterTest, SequencesProposeTogetherAsAlone) {
    const std::string dir = env_or("IMP_TEST_MODEL_DFLASH2_NVFP4",
                                   "/models/Muse-Glimmer-1.5-30B-NVFP4-assistant");
    const std::string target = env_or("IMP_TEST_MODEL_DFLASH2_NVFP4_TARGET",
                                      "/models/Muse-Glimmer-1.5-30B-NVFP4");
    if (!std::filesystem::exists(dir + "/model.safetensors") || !std::filesystem::exists(target))
        GTEST_SKIP() << "no NVFP4 DFlash2 drafter at " << dir << " or target at " << target;
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    imp::VRAMAllocator va;
    ASSERT_TRUE(va.init());
    imp::DSparkDrafter dr;
    imp::DSparkOptions opt;
    opt.graph = true;
    opt.lattice = true;
    opt.sequences = 3;
    opt.target_path = target;
    const std::string err = dr.load(va, dir, 6656, 52, 1 << 20, stream, opt);
    ASSERT_TRUE(err.empty()) << err;
    ASSERT_EQ(dr.sequences(), 3);

    const std::vector<imp::DSparkDrafter::Query> queries = {{0, 785, 24}, {2, 4296, 57}};
    for (const auto& q : queries) {
        const std::vector<half> host = features(q.pos, dr.feature_dim());
        half* feat = nullptr;
        ASSERT_EQ(cudaMalloc(&feat, host.size() * sizeof(half)), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(feat, host.data(), host.size() * sizeof(half), cudaMemcpyHostToDevice),
                  cudaSuccess);
        dr.select(q.seq);
        dr.append_ctx(feat, dr.feature_dim(), q.pos, 0, stream);
        EXPECT_EQ(dr.ctx_rows(), q.pos);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        cudaFree(feat);
    }
    const auto scores = [&](int i) {
        const imp::DraftLattice lat = dr.lattice(i);
        std::vector<float> s;
        for (int e = 0; e < lat.slots; ++e)
            for (int c = 0; c < lat.k; ++c)  // slot 0 has one predecessor, the others start at p = 0 too
                s.push_back(lat.score[(((e * lat.k) + 0) * lat.k) + c]);
        return s;
    };
    std::vector<std::vector<int32_t>> alone;
    std::vector<std::vector<float>> alone_scores;
    for (const auto& q : queries) {
        dr.select(q.seq);
        alone.push_back(dr.propose(q.anchor, q.pos, stream));
        alone_scores.push_back(scores(0));
        ASSERT_EQ(alone.back().size(), 15u);
    }
    ASSERT_NE(alone[0], alone[1]);
    for (int round = 0; round < 3; ++round) {
        EXPECT_EQ(dr.propose_many(queries, stream), alone) << "round " << round;
        EXPECT_EQ(scores(0), alone_scores[0]) << "round " << round;
        EXPECT_EQ(scores(1), alone_scores[1]) << "round " << round;
    }
    EXPECT_GE(dr.graph_replays(), 3);
    EXPECT_TRUE(dr.propose_many({queries[1], queries[0]}, stream)[0].empty()) << "not ascending by seq";
    cudaStreamDestroy(stream);
}

}  // namespace
