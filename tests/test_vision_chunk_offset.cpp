// Both vision kernels locate "the k-th placeholder" by scanning the ids of the chunk they
// were handed, not the prompt, so a second chunk's k-th placeholder looks like the image's
// k-th placeholder and silently re-reads the wrong region (no error, still answers).
// Reachable with defaults (chunk 2048, FP8 KV admits Qwen3 chunked prefill). Guard: emb_offset
// (image tokens earlier chunks consumed), which both kernels must agree on.

#include "model/image_placeholders.h"
#include "vision/deepstack_inject.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <random>
#include <vector>

namespace imp {

namespace {

constexpr int kD = 4;
constexpr int kImg = 42;
constexpr int kAudio = 77;  // second splice id (Gemma-4 audio beside images, B-176)

bool gpu_available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

// One embedding per image token, each filled with a distinct value, so a wrong
// index is visible as a wrong number rather than as noise.
std::vector<float> distinct_embeddings(int n_vision_tokens) {
    std::vector<float> e(static_cast<size_t>(n_vision_tokens) * kD);
    for (int k = 0; k < n_vision_tokens; ++k)
        for (int d = 0; d < kD; ++d)
            e[static_cast<size_t>(k) * kD + d] = 1.0f + static_cast<float>(k);
    return e;
}

enum class Op { Replace, Add };

// Run one chunk through one of the two kernels and return the hidden state.
std::vector<float> run_chunk(Op op, const std::vector<int32_t>& chunk_tokens,
                             const std::vector<float>& hidden_in, const std::vector<float>& emb,
                             int n_vision_tokens, int emb_offset, int id2 = -1) {
    const int n = static_cast<int>(chunk_tokens.size());
    std::vector<half> h(hidden_in.size()), e(emb.size());
    for (size_t i = 0; i < hidden_in.size(); ++i)
        h[i] = __float2half(hidden_in[i]);
    for (size_t i = 0; i < emb.size(); ++i)
        e[i] = __float2half(emb[i]);

    half *d_h = nullptr, *d_e = nullptr;
    int32_t* d_t = nullptr;
    EXPECT_EQ(cudaMalloc(&d_h, h.size() * sizeof(half)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_e, e.size() * sizeof(half)), cudaSuccess);
    EXPECT_EQ(cudaMalloc(&d_t, chunk_tokens.size() * sizeof(int32_t)), cudaSuccess);
    cudaMemcpy(d_h, h.data(), h.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_e, e.data(), e.size() * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_t, chunk_tokens.data(), chunk_tokens.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    if (op == Op::Replace)
        launch_replace_vision_embeddings(d_h, d_t, d_e, kImg, id2, n, kD, n_vision_tokens, emb_offset,
                                         nullptr);
    else
        launch_add_vision_embeddings(d_h, d_t, d_e, kImg, id2, n, kD, n_vision_tokens, emb_offset, nullptr);
    EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    cudaMemcpy(h.data(), d_h, h.size() * sizeof(half), cudaMemcpyDeviceToHost);
    cudaFree(d_h);
    cudaFree(d_e);
    cudaFree(d_t);

    std::vector<float> out(h.size());
    for (size_t i = 0; i < h.size(); ++i)
        out[i] = __half2float(h[i]);
    return out;
}

// The prompt is [text, IMG, IMG, IMG, IMG, text] split after position 2, so the
// image run straddles the boundary: 2 of its 4 tokens land in each chunk.
struct SplitPrompt {
    std::vector<int32_t> chunk0{7, kImg, kImg};
    std::vector<int32_t> chunk1{kImg, kImg, 8};
    int n_vision_tokens = 4;
    int consumed_by_chunk0 = 2;
};

TEST(VisionChunkOffset, SecondChunkTakesTheEmbeddingsItsPositionsEarned) {
    if (!gpu_available())
        GTEST_SKIP() << "no CUDA device";

    const SplitPrompt p;
    const auto emb = distinct_embeddings(p.n_vision_tokens);
    const std::vector<float> hidden(p.chunk1.size() * kD, 0.0f);

    const auto out = run_chunk(Op::Replace, p.chunk1, hidden, emb, p.n_vision_tokens, p.consumed_by_chunk0);

    // Positions 0 and 1 of this chunk are the image's tokens 2 and 3.
    for (int d = 0; d < kD; ++d) {
        EXPECT_NEAR(out[0 * kD + d], 3.0f, 1e-3) << "took embedding 0 (the first chunk's) instead of 2";
        EXPECT_NEAR(out[1 * kD + d], 4.0f, 1e-3) << "took embedding 1 (the first chunk's) instead of 3";
        EXPECT_NEAR(out[2 * kD + d], 0.0f, 1e-3) << "text token was overwritten";
    }
}

TEST(VisionChunkOffset, DeepStackFollowsTheSameOffset) {
    if (!gpu_available())
        GTEST_SKIP() << "no CUDA device";

    const SplitPrompt p;
    const auto emb = distinct_embeddings(p.n_vision_tokens);
    const std::vector<float> hidden(p.chunk1.size() * kD, 10.0f);

    const auto out = run_chunk(Op::Add, p.chunk1, hidden, emb, p.n_vision_tokens, p.consumed_by_chunk0);

    // An ADD, so 10 + the right embedding. The two kernels must not disagree
    // about which position gets which feature, or DeepStack stacks a tap from
    // one part of the image onto the embedding of another.
    for (int d = 0; d < kD; ++d) {
        EXPECT_NEAR(out[0 * kD + d], 13.0f, 2e-2) << "added embedding 0 instead of 2";
        EXPECT_NEAR(out[1 * kD + d], 14.0f, 2e-2) << "added embedding 1 instead of 3";
        EXPECT_NEAR(out[2 * kD + d], 10.0f, 2e-2) << "text token was touched";
    }
}

// The first chunk is the case that already worked; it must keep working, since
// offset 0 is what every unchunked prompt passes.
TEST(VisionChunkOffset, FirstChunkIsUnchangedAtOffsetZero) {
    if (!gpu_available())
        GTEST_SKIP() << "no CUDA device";

    const SplitPrompt p;
    const auto emb = distinct_embeddings(p.n_vision_tokens);
    const std::vector<float> hidden(p.chunk0.size() * kD, 0.0f);

    const auto out = run_chunk(Op::Replace, p.chunk0, hidden, emb, p.n_vision_tokens, 0);

    for (int d = 0; d < kD; ++d) {
        EXPECT_NEAR(out[0 * kD + d], 0.0f, 1e-3) << "text token was overwritten";
        EXPECT_NEAR(out[1 * kD + d], 1.0f, 1e-3);
        EXPECT_NEAR(out[2 * kD + d], 2.0f, 1e-3);
    }
}

// Reassembling both chunks must reproduce the unchunked result exactly —
// the property the offset exists to preserve.
TEST(VisionChunkOffset, ChunkedMatchesUnchunked) {
    if (!gpu_available())
        GTEST_SKIP() << "no CUDA device";

    const SplitPrompt p;
    const auto emb = distinct_embeddings(p.n_vision_tokens);

    std::vector<int32_t> whole = p.chunk0;
    whole.insert(whole.end(), p.chunk1.begin(), p.chunk1.end());
    const std::vector<float> zero_whole(whole.size() * kD, 0.0f);
    const auto unchunked = run_chunk(Op::Replace, whole, zero_whole, emb, p.n_vision_tokens, 0);

    const std::vector<float> zero0(p.chunk0.size() * kD, 0.0f);
    const std::vector<float> zero1(p.chunk1.size() * kD, 0.0f);
    auto a = run_chunk(Op::Replace, p.chunk0, zero0, emb, p.n_vision_tokens, 0);
    const auto b = run_chunk(Op::Replace, p.chunk1, zero1, emb, p.n_vision_tokens, p.consumed_by_chunk0);
    a.insert(a.end(), b.begin(), b.end());

    ASSERT_EQ(a.size(), unchunked.size());
    for (size_t i = 0; i < a.size(); ++i)
        EXPECT_NEAR(a[i], unchunked[i], 1e-3) << "chunked and unchunked disagree at " << i;
}

// A chunk whose image tokens are entirely behind us must not write at all,
// rather than read past the embedding buffer.
TEST(VisionChunkOffset, OffsetPastTheBufferWritesNothing) {
    if (!gpu_available())
        GTEST_SKIP() << "no CUDA device";

    const std::vector<int32_t> tokens{kImg, kImg};
    const auto emb = distinct_embeddings(2);
    const std::vector<float> hidden(tokens.size() * kD, 5.0f);

    const auto out = run_chunk(Op::Replace, tokens, hidden, emb, /*n_vision_tokens=*/2, /*emb_offset=*/2);

    for (float v : out)
        EXPECT_NEAR(v, 5.0f, 1e-3) << "wrote with nothing left to write";
}

// B-176: a Gemma-4 prompt with image rows and audio rows in one buffer, prompt order. Text, image
// (3), text, audio (4), image (3), text; rows are random, so a row taken from the wrong place
// shows as a wrong number. Split into chunks at every cut; each chunk's offset counts both ids.
struct MixedPrompt {
    std::vector<int32_t> tokens{5, kImg, kImg, kImg, 6, kAudio, kAudio, kAudio, kAudio, kImg, kImg, kImg, 9};
    int n_rows = 10;
};

std::vector<float> random_rows(int n_rows, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    std::vector<float> e(static_cast<size_t>(n_rows) * kD);
    for (float& v : e)
        v = u(rng);
    return e;
}

// Host oracle: placeholder k of either id takes row k; text keeps `base`.
std::vector<float> expected_mixed(const std::vector<int32_t>& tokens, const std::vector<float>& rows,
                                  float base, bool add) {
    std::vector<float> out(tokens.size() * kD, base);
    int k = 0;
    for (size_t p = 0; p < tokens.size(); ++p) {
        if (tokens[p] != kImg && tokens[p] != kAudio)
            continue;
        for (int d = 0; d < kD; ++d)
            out[(p * kD) + d] = (add ? base : 0.0f) + rows[(static_cast<size_t>(k) * kD) + d];
        ++k;
    }
    return out;
}

std::vector<float> run_mixed_chunked(Op op, const MixedPrompt& p, const std::vector<float>& rows, float base,
                                     size_t cut) {
    std::vector<float> out;
    for (size_t at = 0; at < p.tokens.size(); at = std::min(p.tokens.size(), at + cut)) {
        const size_t end = std::min(p.tokens.size(), at + cut);
        const std::vector<int32_t> chunk(p.tokens.begin() + static_cast<std::ptrdiff_t>(at),
                                         p.tokens.begin() + static_cast<std::ptrdiff_t>(end));
        const int offset = image_tokens_before(p.tokens, kImg, static_cast<int>(at), kAudio);
        const auto part = run_chunk(op, chunk, std::vector<float>(chunk.size() * kD, base), rows, p.n_rows,
                                    offset, kAudio);
        out.insert(out.end(), part.begin(), part.end());
    }
    return out;
}

TEST(VisionChunkOffset, TwoIdsTakeRowsInPromptOrderAcrossChunks) {
    if (!gpu_available())
        GTEST_SKIP() << "no CUDA device";
    const MixedPrompt p;
    const auto rows = random_rows(p.n_rows, 176);
    const auto want = expected_mixed(p.tokens, rows, 0.0f, /*add=*/false);
    for (size_t cut = 1; cut <= p.tokens.size(); ++cut) {
        const auto got = run_mixed_chunked(Op::Replace, p, rows, 0.0f, cut);
        ASSERT_EQ(got.size(), want.size());
        for (size_t i = 0; i < got.size(); ++i)
            ASSERT_NEAR(got[i], want[i], 2e-3)
                << "chunk " << cut << ", value " << i << " (position " << i / kD << ")";
    }
}

TEST(VisionChunkOffset, DeepStackAgreesOnTwoIds) {
    if (!gpu_available())
        GTEST_SKIP() << "no CUDA device";
    const MixedPrompt p;
    const auto rows = random_rows(p.n_rows, 177);
    const auto want = expected_mixed(p.tokens, rows, 1.0f, /*add=*/true);
    for (size_t cut = 1; cut <= p.tokens.size(); ++cut) {
        const auto got = run_mixed_chunked(Op::Add, p, rows, 1.0f, cut);
        ASSERT_EQ(got.size(), want.size());
        for (size_t i = 0; i < got.size(); ++i)
            ASSERT_NEAR(got[i], want[i], 2e-2) << "chunk " << cut << ", value " << i;
    }
}

// id2 = -1 (every model but a Gemma-4 image + audio request): the second kind is text.
TEST(VisionChunkOffset, NoSecondIdLeavesTheOtherKindAlone) {
    if (!gpu_available())
        GTEST_SKIP() << "no CUDA device";
    const MixedPrompt p;
    const auto rows = random_rows(6, 178);  // the 6 image tokens only
    const auto got = run_chunk(Op::Replace, p.tokens, std::vector<float>(p.tokens.size() * kD, 0.0f), rows, 6,
                               0);
    int k = 0;
    for (size_t pos = 0; pos < p.tokens.size(); ++pos)
        for (int d = 0; d < kD; ++d) {
            const float want = p.tokens[pos] == kImg ? rows[(static_cast<size_t>(k) * kD) + d] : 0.0f;
            EXPECT_NEAR(got[(pos * kD) + d], want, 2e-3) << "position " << pos;
            if (d == kD - 1 && p.tokens[pos] == kImg)
                ++k;
        }
}

}  // namespace
}  // namespace imp
