// Muse-Glimmer-1.5-30B-NVFP4's vision tower through the pipeline imp serves with (decode, Lanczos resize,
// encoder, adapter, projection) against the FP32 CPU reference (tools/analysis/muse_vision_reference.py).
// Committed strip: 700 x 90 px, 6 x 50 patches, ragged windows only; photos: IMP_TEST_MUSE_VISION_REF_DIR.
// The bound is on the mean row cosine: single rows are chaotic in the tower itself. On four photos, pixel
// noise of 1e-3 in the FP32 reference moves it by relL2 1.8e-2 .. 6.1e-2 (worst row 0.63), BF16 by 1.5e-1 ..
// 2.4e-1 (worst row 0.38); this encoder sits at 1.0e-2 .. 7.9e-2.

#include "model/model.h"
#include "model/safetensors_loader.h"
#include "scoped_engine_arena.h"
#include "vision/image_processor.h"
#include "vision/qwen3vl_pipeline.h"
#include "vision/qwen3vl_vision_load.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace imp {
namespace {

std::vector<uint8_t> slurp(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

TEST(MuseVision, EmbeddingsMatchTheFp32Reference) {
    const char* dir = std::getenv("IMP_TEST_MODEL_MUSE_GLIMMER");
    if (!dir)
        GTEST_SKIP() << "IMP_TEST_MODEL_MUSE_GLIMMER not set";
    const char* ref_env = std::getenv("IMP_TEST_MUSE_VISION_REF_DIR");
    const std::string ref_dir = ref_env ? ref_env : std::string(IMP_TEST_FIXTURES_DIR) + "/muse_vision";

    auto model = load_safetensors(dir, /*load_mtp_head=*/false);
    ASSERT_NE(model, nullptr);
    ASSERT_NE(model->vision_tower, nullptr) << "muse_glimmer_vision tower not loaded";
    VisionModel& tower = *model->vision_tower;
    const int budget = 4 * tower.config.max_tokens_per_image;  // what the reference resizes to
    const size_t demand = qwen3vl_vision_arena_bytes(tower, budget);
    ScopedEngineArena arena(demand + (demand / 8));
    ASSERT_TRUE(arena.opened());
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    Qwen3VLPipeline pipe;
    ASSERT_TRUE(pipe.init(tower, budget));
    EXPECT_EQ(pipe.taken_bytes(), Qwen3VLPipeline::demand_bytes(tower, budget))
        << "plan and takes drifted apart";
    std::printf("[muse vision] tower %.1f MiB, workspace %.1f MiB (%d patches)\n",
                static_cast<double>(qwen3vl_vision_tower_device_bytes(tower)) / (1024.0 * 1024.0),
                static_cast<double>(pipe.taken_bytes()) / (1024.0 * 1024.0), budget);

    int checked = 0;
    for (const auto& e : std::filesystem::directory_iterator(ref_dir)) {
        const std::string name = e.path().filename().string();
        if (!name.ends_with("_embeds.f16"))
            continue;
        const std::string stem = name.substr(0, name.size() - 11);
        const std::vector<uint8_t> raw = slurp(e.path().string());
        QwenPatches p;
        ASSERT_TRUE(pipe.preprocess(slurp(ref_dir + "/" + stem + ".png"), p)) << stem;
        const int tokens = pipe.merged_tokens_of(p), dim = pipe.embedding_dim();
        ASSERT_EQ(raw.size(), static_cast<size_t>(tokens) * dim * 2) << stem;
        Qwen3VLImage shape;
        double ms = 0.0;
        for (int pass = 0; pass < 2; ++pass) {  // the second pass is the timed one
            const auto t0 = std::chrono::steady_clock::now();
            ASSERT_TRUE(pipe.encode_patches_to(p, nullptr, {}, shape, stream)) << stem;
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::vector<half> got(static_cast<size_t>(tokens) * dim);
        void* d_out = nullptr;
        ASSERT_EQ(cudaMalloc(&d_out, got.size() * 2), cudaSuccess);
        ASSERT_TRUE(pipe.encode_patches_to(p, static_cast<half*>(d_out), {}, shape, stream));
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(got.data(), d_out, got.size() * 2, cudaMemcpyDeviceToHost), cudaSuccess);
        cudaFree(d_out);
        double worst = 1.0, sum = 0.0, err = 0.0, norm = 0.0;
        for (int r = 0; r < tokens; ++r) {
            double dot = 0, na = 0, nb = 0;
            for (int c = 0; c < dim; ++c) {
                const size_t i = (static_cast<size_t>(r) * dim) + c;
                half h;
                std::memcpy(&h, &raw[i * 2], 2);
                const double a = __half2float(got[i]), b = __half2float(h);
                dot += a * b;
                na += a * a;
                nb += b * b;
                err += (a - b) * (a - b);
            }
            const double cs = dot / std::sqrt((na * nb) + 1e-30);
            worst = std::min(worst, cs);
            sum += cs;
            norm += nb;
        }
        const double rel = std::sqrt(err / norm);
        std::printf(
            "[muse vision] %-14s %dx%d patches %4d tokens relL2=%.3e worst_row_cos=%.6f "
            "mean_row_cos=%.6f encode %.1f ms\n",
            stem.c_str(), p.grid_h, p.grid_w, tokens, rel, worst, sum / tokens, ms);
        EXPECT_GE(sum / tokens, 0.995) << stem;
        EXPECT_LE(rel, 0.1) << stem;
        ++checked;
    }
    (void)cudaStreamDestroy(stream);
    EXPECT_GT(checked, 0) << "no <stem>_embeds.f16 in " << ref_dir;
}

}  // namespace
}  // namespace imp
