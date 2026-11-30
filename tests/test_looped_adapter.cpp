// Looped Qwen3.8 host side: loop plan indices and the per-pass folding of the reference plugin
// (vllm_looped_qwen38/layers.py stage_from_ckpt / fold_lora_pair), on a synthetic d=4 adapter.
#include <gtest/gtest.h>
#include "model/looped_adapter.h"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace imp {
namespace {

// Qwen3.8-27B plan: 64 layers, core 24..39, T=3 -> 96 executed layers.
TEST(LoopedPlan, ExecutedIndicesMapBackToBaseLayers) {
    LoopedPlan p;
    p.base_layers = 64;
    EXPECT_EQ(p.total_layers(), 96);
    EXPECT_EQ(p.pass_layer(1, 0), 40);
    EXPECT_EQ(p.pass_layer(2, 15), 71);
    EXPECT_EQ(p.coda_start(), 72);
    EXPECT_EQ(p.coda_layer(63), 95);
    EXPECT_EQ(p.base_of(23), 23);
    EXPECT_EQ(p.base_of(39), 39);
    EXPECT_EQ(p.base_of(40), 24);
    EXPECT_EQ(p.base_of(71), 39);
    EXPECT_EQ(p.base_of(72), 40);
    EXPECT_EQ(p.base_of(95), 63);
    p.passes = 1;
    EXPECT_EQ(p.total_layers(), 64);
    EXPECT_EQ(p.base_of(50), 50);
}

TEST(LoopedPlan, SlotClampFollowsTMax) {
    EXPECT_EQ(looped_clamp_slot(5, 7, -1), 5);
    EXPECT_EQ(looped_clamp_slot(5, 7, 2), 2);  // T_max 4
    EXPECT_EQ(looped_clamp_slot(9, 7, -1), 6);
    EXPECT_EQ(looped_clamp_slot(-1, 7, 2), 0);
}

// d=4, 2 core layers (cs=1, ce=3), base 5 layers, T=3, entry / mixer rank 2, LoRA rank 2, 7 slots.
LoopedTensors make_adapter() {
    LoopedTensors t;
    const int d = 4, r = 2, slots = 7;
    auto fill = [](size_t n, float base) {
        std::vector<float> v(n);
        for (size_t i = 0; i < n; ++i)
            v[i] = base + (0.01f * static_cast<float>(i));
        return v;
    };
    const std::string w = "workspace_entry.";
    t.put(w + "norm_s.weight", {d}, fill(d, 1.0f));
    t.put(w + "norm_a.weight", {d}, fill(d, 1.0f));
    t.put(w + "entry_a", {r, 2 * d}, fill(r * 2 * d, 0.1f));
    t.put(w + "entry_b", {d, r}, fill(d * r, 0.2f));
    for (const char* g : {"g_state", "g_mix"}) {
        t.put(w + g + "_base", {d}, fill(d, 0.5f));
        t.put(w + g + "_pass", {slots, d}, fill(slots * d, 0.1f));
        t.put(w + g + "_rem", {slots, d}, fill(slots * d, -0.2f));
    }
    for (int i = 0; i < 2; ++i) {
        const std::string m = "core_steps." + std::to_string(i) + ".mixer.";
        t.put(m + "norm.weight", {d}, fill(d, 1.0f));
        t.put(m + "mix_a", {r, d}, fill(r * d, 0.3f));
        t.put(m + "mix_b", {d, r}, fill(d * r, 0.4f));
        t.put(m + "gamma", {d}, fill(d, 0.05f));
        t.put(m + "gamma_pass", {slots, d}, fill(slots * d, 0.01f));
        t.put(m + "gamma_rem", {slots, d}, fill(slots * d, 0.02f));
        t.put(m + "delta_kappa", {d}, fill(d, -0.05f));
        t.put(m + "dkappa_pass", {slots, d}, fill(slots * d, 0.03f));
        t.put(m + "dkappa_rem", {slots, d}, fill(slots * d, 0.04f));
        const std::string l = "core_steps." + std::to_string(i) + ".layer.mlp.down_proj.";
        t.put(l + "lora_a", {r, 6}, fill(r * 6, 0.1f));
        t.put(l + "lora_b", {d, r}, fill(d * r, 1.0f));
        t.put(l + "pass_delta", {slots, r}, fill(slots * r, 0.1f));
        t.put(l + "rem_delta", {slots, r}, fill(slots * r, 0.2f));
    }
    t.put("coda.0.linear_attn.out_proj.lora_a", {r, 6}, fill(r * 6, 0.1f));
    t.put("coda.0.linear_attn.out_proj.lora_b", {d, r}, fill(d * r, 1.0f));
    return t;
}

TEST(LoopedFold, GatesFoldPerPassAndRemainder) {
    LoopedPlan p;
    p.core_start = 1, p.core_end = 3, p.passes = 3, p.base_layers = 5;
    p.entry_rank = 2, p.mixer_rank = 2, p.lora_alpha = 32.0f, p.coda_lora_layers = 12;
    LoopedFolded f;
    std::string why;
    ASSERT_TRUE(looped_fold(make_adapter(), p, 4, 6, &f, &why)) << why;
    ASSERT_EQ(f.entries.size(), 2u);
    ASSERT_EQ(f.mixers.size(), 2u);
    ASSERT_EQ(f.mixers[0].size(), 2u);
    // Pass 1: pass slot 0, remainder slot T-1-1 = 1. g_state[i] = 0.5+0.01i + (0.1+0.01i) +
    // (-0.2+0.01*(4+i)).
    for (int i = 0; i < 4; ++i) {
        const float gs = 0.5f + (0.01f * i) + 0.1f + (0.01f * i) - 0.2f + (0.01f * (4 + i));
        EXPECT_NEAR(f.entries[0].gs[i], std::tanh(gs), 1e-6f) << i;
        EXPECT_NEAR(f.entries[0].gm[i], gs, 1e-6f) << i;  // same tables, no tanh on g_mix
    }
    // Pass 2: pass slot 1, remainder slot 0.
    const float gs2 = 0.5f + 0.1f + 0.04f - 0.2f;  // i = 0
    EXPECT_NEAR(f.entries[1].gs[0], std::tanh(gs2), 1e-6f);
    // Mixer pass 1 step 0: gamma[0] = 0.05 + 0.01 + (0.02 + 0.04).
    EXPECT_NEAR(f.mixers[0][0].g[0], 0.05f + 0.01f + 0.02f + 0.04f, 1e-6f);
    // LoRAs: 2 per pass (core down_proj) + 1 coda out_proj.
    ASSERT_EQ(f.loras.size(), 5u);
    const LoopedLora& l = f.loras[0];
    EXPECT_EQ(l.layer, 3);  // pass 1 step 0 executes at ce + 0
    EXPECT_EQ(l.sub, "mlp.down_proj");
    EXPECT_EQ(l.r, 2);
    EXPECT_EQ(l.K, 6);
    EXPECT_EQ(l.N, 4);
    // B_eff[o][k] = b[o][k] * scale * (1 + pass[0][k] + rem[1][k]), scale = 32 / 2.
    const float gate0 = 1.0f + 0.1f + (0.2f + (0.01f * 2));  // rem slot 1, k 0 = element 2
    EXPECT_NEAR(l.B[0], 1.0f * 16.0f * gate0, 1e-4f);
    const LoopedLora& coda = f.loras.back();
    EXPECT_EQ(coda.layer, 7);  // base 3 behind two passes of 2 layers
    EXPECT_EQ(coda.sub, "linear_attn.out_proj");
    EXPECT_NEAR(coda.B[0], 16.0f, 1e-4f);  // no per-pass gate on the coda
}

TEST(LoopedFold, MissingTensorRefusesTheWholeAdapter) {
    LoopedPlan p;
    p.core_start = 1, p.core_end = 3, p.passes = 3, p.base_layers = 5, p.entry_rank = 2, p.mixer_rank = 2;
    LoopedTensors t = make_adapter();
    t.put("core_steps.1.mixer.mix_b", {4, 3}, std::vector<float>(12));  // wrong rank
    LoopedFolded f;
    std::string why;
    EXPECT_FALSE(looped_fold(t, p, 4, 6, &f, &why));
    EXPECT_NE(why.find("core_steps.1.mixer.mix_b"), std::string::npos) << why;
}

TEST(LoopedPlan, JsonLoopConfigAndTMax) {
    const auto dir = std::filesystem::temp_directory_path() / "imp_looped_plan_test";
    std::filesystem::create_directories(dir);
    {
        std::ofstream j(dir / "ckpt_200.json");
        j << R"({"loop_config": {"core_start": 24, "core_end": 40, "lora_alpha": 32.0, "coda_lora_layers": 12,
                "per_pass_conditioning": true}, "T_max": 4})";
    }
    LoopedPlan p;
    std::string why;
    ASSERT_TRUE(looped_read_plan_json((dir / "ckpt_200.safetensors").string(), &p, &why)) << why;
    EXPECT_EQ(p.core_start, 24);
    EXPECT_EQ(p.core_end, 40);
    EXPECT_EQ(p.max_slot, 2);
    EXPECT_TRUE(p.per_pass);
    std::filesystem::remove_all(dir);
}

}  // namespace
}  // namespace imp
