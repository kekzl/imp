// Gemma-4-26B-A4B-it-NVFP4's BF16 vision tower loaded from SafeTensors, through the pipeline imp serves
// with (PNG decode, aspect-preserving resize, gemma4v encoder, embed_vision projection), vs HF
// Gemma4VisionModel + Gemma4MultimodalEmbedder fp32 on CPU (tools/gemma4v_fixture/run_ref.sh). Bound:
// worst-row cosine >= 0.999 per image (committed scene: 0.99934); a photo reaches 0.9859
// (IMP_TEST_GEMMA4V_REF_DIR). shapes: 768 x 768, which HF's processor passes unresized; wide: 1024 x 576,
// resized to 1056 x 576 (36 x 66 patches, 264 tokens, B-175). gemma-4-E4B-it (clipped linears) against
// tests/fixtures/gemma4v_e4b: committed scene 0.999996, 0.41-0.66 with the clamps off.

#include "memory/vram_allocator.h"
#include "model/model.h"
#include "model/safetensors_loader.h"
#include "scoped_engine_arena.h"
#include "vision/gemma4v_vision_load.h"
#include "vision/image_processor.h"
#include "vision/vision_pipeline.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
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

TEST(Gemma4vVisionSafeTensors, EmbeddingsMatchHfFp32) {
    const char* dir = std::getenv("IMP_TEST_MODEL_GEMMA4_NVFP4");
    if (!dir)
        GTEST_SKIP() << "IMP_TEST_MODEL_GEMMA4_NVFP4 not set";
    const char* ref_env = std::getenv("IMP_TEST_GEMMA4V_REF_DIR");
    const std::string ref_dir = ref_env ? ref_env : std::string(IMP_TEST_FIXTURES_DIR) + "/gemma4v";

    auto model = load_safetensors(dir, /*load_mtp_head=*/false);
    ASSERT_NE(model, nullptr);
    ASSERT_NE(model->vision_tower, nullptr) << "gemma4_vision tower not loaded";
    VisionModel& tower = *model->vision_tower;
    ASSERT_TRUE(tower.config.is_gemma4v);
    EXPECT_EQ(tower.config.image_size, 768);
    EXPECT_EQ(tower.config.num_image_tokens, 256);
    EXPECT_EQ(tower.lm_d_model, model->config().d_model);

    const size_t demand = gemma4v_vision_arena_bytes(tower);
    ScopedEngineArena arena(demand + (demand / 8));
    ASSERT_TRUE(arena.opened());
    cudaStream_t stream = nullptr;  // the pixel upload takes a real stream, as in the engine
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    VisionPipeline pipeline;
    ASSERT_TRUE(pipeline.init_from_tower(tower, model.get(), stream));
    EXPECT_EQ(pipeline.taken_bytes(), demand) << "arena plan and takes drifted apart";
    EXPECT_EQ(pipeline.soft_token_id(), tower.config.image_token_id);
    std::printf("[gemma4v] tower + workspace %.1f MiB\n", static_cast<double>(demand) / (1024.0 * 1024.0));

    const int dim = pipeline.lm_d();
    EXPECT_EQ(tower.config.max_image_tokens(), 280);  // a picture that keeps its aspect ratio: up to 280 rows
    VRAMAllocator alloc;
    ASSERT_TRUE(alloc.init(0.10f));
    half* d_out = static_cast<half*>(
        alloc.allocate(pipeline.embeddings_bytes(tower.config.max_image_tokens()), "gemma4v_out"));
    ASSERT_NE(d_out, nullptr);

    int checked = 0;
    for (const auto& e : std::filesystem::directory_iterator(ref_dir)) {
        const std::string name = e.path().filename().string();
        if (!name.ends_with("_embeds.f16"))
            continue;
        const std::string stem = name.substr(0, name.size() - 11);
        const std::vector<uint8_t> png = slurp(ref_dir + "/" + stem + ".png");
        ASSERT_FALSE(png.empty()) << stem << ".png";
        const std::vector<uint8_t> raw = slurp(e.path().string());

        ImageData img;
        ASSERT_TRUE(pipeline.preprocess(png, img)) << stem;
        // HF's row count is its num_soft_tokens_per_image for this picture's aspect ratio.
        const int tokens = pipeline.image_tokens(img);
        ASSERT_EQ(raw.size(), static_cast<size_t>(tokens) * dim * 2)
            << name << ": " << img.grid_h << " x " << img.grid_w << " patches";
        ASSERT_TRUE(pipeline.encode_to(img, d_out, stream)) << stem;
        std::vector<half> got(static_cast<size_t>(tokens) * dim);
        ASSERT_EQ(cudaMemcpy(got.data(), d_out, got.size() * sizeof(half), cudaMemcpyDeviceToHost),
                  cudaSuccess);

        double worst = 1.0, sum = 0.0;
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
            }
            const double cs = dot / std::sqrt((na * nb) + 1e-30);
            worst = std::min(worst, cs);
            sum += cs;
        }
        std::printf("[gemma4v] %-10s grid=%dx%d tokens=%d worst_row_cos=%.6f mean_row_cos=%.6f\n",
                    stem.c_str(), img.grid_h, img.grid_w, tokens, worst, sum / tokens);
        EXPECT_GE(worst, 0.999) << stem;
        ++checked;
    }
    alloc.free(d_out);
    (void)cudaStreamDestroy(stream);
    EXPECT_GT(checked, 0) << "no <stem>_embeds.f16 in " << ref_dir;
}

}  // namespace
}  // namespace imp
