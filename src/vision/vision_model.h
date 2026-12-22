#pragma once

#include "core/tensor.h"
#include <array>
#include <cstdint>
#include <limits>
#include <vector>

namespace imp {


struct VisionConfig {
    int image_size = 896;
    int patch_size = 14;
    int hidden_size = 1152;
    int intermediate_size = 4304;
    int num_layers = 27;
    int num_heads = 16;
    int head_dim = 72;           // hidden_size / num_heads
    int num_patches = 4096;      // (image_size / patch_size)^2
    int num_image_tokens = 256;  // after avg pooling
    int n_merge = 4;             // spatial avg-pool kernel (gemma3=4, gemma4v=3)
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3] = {0.5f, 0.5f, 0.5f};
    // gemma4v: a structurally different encoder (RMSNorm blocks, per-head q/k/v
    // norm, 2D axial NEOX RoPE, sandwich post-norms, GeGLU FFN, scale-1 attn).
    bool is_gemma4v = false;
    float rope_theta = 0.0f;  // gemma4v vision RoPE base (100.0)
    // gemma4v from SafeTensors (config.json root): splice / begin / end ids, -1 = by tokenizer string.
    int32_t image_token_id = -1, boi_token_id = -1, eoi_token_id = -1;
    bool gemma4v_standardize = false;  // vision_config.standardize: std_bias / std_scale tail
    bool gemma4v_clipped = false;      // vision_config.use_clipped_linears: VisionLayerWeights::clip
    // gemma4v from SafeTensors: HF max_soft_tokens. > 0 = each picture keeps its aspect ratio
    // (gemma4v_aspect_grid); image_size / num_patches / num_image_tokens describe a square picture
    // and the workspace is sized for the budget (B-175). 0 = one fixed square (GGUF mmproj).
    int gemma4v_max_soft = 0;

    // Workspace bounds over every picture: the square geometry, or the aspect budget.
    [[nodiscard]] int max_patches() const noexcept {
        return gemma4v_max_soft > 0 ? gemma4v_max_soft * n_merge * n_merge : num_patches;
    }
    [[nodiscard]] int max_image_tokens() const noexcept {
        return gemma4v_max_soft > 0 ? gemma4v_max_soft : num_image_tokens;
    }
    [[nodiscard]] int64_t max_pixels() const noexcept {  // per channel
        return gemma4v_max_soft > 0 ? static_cast<int64_t>(max_patches()) * patch_size * patch_size
                                    : static_cast<int64_t>(image_size) * image_size;
    }

    // Qwen3-VL: dynamic resolution (no fixed image_size — num_patches varies per
    // image), fused QKV, plain (non-gated) MLP, and a two-layer patch merger
    // instead of a single projection. See docs/archive/plans/2026-07-31-qwen3-vl-vision.md.
    bool is_qwen3vl = false;
    int merge_size = 1;           // spatial merge factor (2 => 2x2 patches per token)
    int temporal_patch_size = 1;  // still images repeat along this axis
    int out_hidden_size = 0;      // merger output width (the LM's d_model)
    // Side of the LEARNED position-embedding grid (48 for Qwen3-VL, from
    // num_position_embeddings=2304). A real image rarely matches this grid, so the table is
    // resampled per image; this is the SOURCE resolution, not the image's.
    int pos_embed_grid = 0;
    // Vision blocks whose hidden state is tapped for DeepStack. NOTE these index
    // VISION blocks; the LM-side injection happens at LM layers 0..n-1, a
    // different index space entirely.
    std::vector<int> deepstack_indexes;

    // InternVL (InternViT + pixel-shuffle projector): fixed image_size, CLS token + absolute
    // position table [1 + num_patches, hidden], pre-LN blocks with per-channel layer scale,
    // separate q/k/v (fused to wq/bq at load), merge_size 2 = downsample_ratio 0.5,
    // projector LN(hidden*4) -> fc1 -> GELU(erf) -> fc2 in `merger`. LayerNorm eps per config.
    bool is_internvl = false;
    float layer_norm_eps = 1e-6f;

    // Muse Glimmer 1.5 (vision/muse_vision.h): dynamic resolution, separate q/k/v with bias, 2-D RoPE,
    // window_layers[l] = 1: attention in pos_embed_grid-sided patch windows. Merged token -> adapter
    // fc1/fc2 (adapter_hidden_size) -> projection (out_hidden_size) -> weightless RMSNorm.
    bool is_muse = false;
    std::vector<uint8_t> window_layers;
    int adapter_hidden_size = 0;
    float projector_norm_eps = 1e-5f;
    int max_tokens_per_image = 4096;  // processor_config.json image_processor.max_image_tokens
};

// Qwen3-VL patch merger: norm->fc1->GELU->fc2. Main merger normalises BEFORE the 2x2 concat
// (norm width=hidden_size); each DeepStack merger normalises AFTER it (width=hidden_size*
// merge_size^2). Upstream flags this as use_postshuffle_norm; here the norm tensor's own
// width says which, so nothing needs remembering.
struct VisionMergerWeights {
    Tensor norm_w, norm_b;
    Tensor fc1_w, fc1_b;
    Tensor fc2_w, fc2_b;
};

// gemma4v use_clipped_linears (E2B / E4B towers, HF Gemma4ClippableLinear): x = clamp(x, in), y = x W^T,
// y = clamp(y, out). Infinite = no bound.
struct ClipBounds {
    float in_min = -std::numeric_limits<float>::infinity();
    float in_max = std::numeric_limits<float>::infinity();
    float out_min = -std::numeric_limits<float>::infinity();
    float out_max = std::numeric_limits<float>::infinity();
};
enum G4vLinear : int { kG4vQ, kG4vK, kG4vV, kG4vO, kG4vGate, kG4vUp, kG4vDown, kG4vLinears };
enum MuseLinear : int { kMuseQ, kMuseK, kMuseV, kMuseO, kMuseFc1, kMuseFc2, kMuseLinears };

struct VisionLayerWeights {
    Tensor ln1_w, ln1_b;            // pre-attention LayerNorm / RMSNorm
    Tensor wq, wk, wv;              // [hidden, hidden]
    Tensor bq, bk, bv;              // [hidden] biases
    Tensor wo, bo;                  // attention output projection + bias
    Tensor ln2_w, ln2_b;            // pre-FFN LayerNorm / RMSNorm
    Tensor ffn_up_w, ffn_up_b;      // [intermediate, hidden]
    Tensor ffn_down_w, ffn_down_b;  // [hidden, intermediate]
    // gemma4v-only
    Tensor q_norm, k_norm;                 // per-head RMSNorm weights [head_dim]
    Tensor attn_post_norm, ffn_post_norm;  // sandwich post-norms [hidden]
    Tensor ffn_gate_w;                     // GeGLU gate [intermediate, hidden]
    std::array<ClipBounds, kG4vLinears> clip{};  // by G4vLinear, read when config.gemma4v_clipped
    // InternVL layer scale: h += ls1 * attn(...), h += ls2 * mlp(...), per channel [hidden]
    Tensor ls1, ls2;
    // Muse, by MuseLinear: MXFP8 exponent bytes [N, K/32] (kMuseFc1: NVFP4 micro-scales [N, K/16]) and the
    // largest exponent byte of each MXFP8 matrix (muse_scan_exponents).
    std::array<Tensor, kMuseLinears> quant_scale;
    std::array<int, kMuseLinears> mx_max_exp{};
};

struct VisionModel {
    VisionConfig config;

    // Patch embedding
    Tensor patch_embd_w;  // [hidden_size, patch_size*patch_size*3]
    Tensor patch_embd_b;  // [hidden_size]

    // Positional embedding
    Tensor position_embd;  // [num_patches, hidden_size]
    Tensor cls_token;      // InternVL [hidden_size], prepended before the position table is added

    // Host buffers the loader built (InternVL fused q|k|v): Tensors above may point into these
    // until upload, so they live as long as the model.
    std::vector<std::vector<uint8_t>> host_owned;

    // Post-encoder LayerNorm; Muse also normalises before block 0
    Tensor post_norm_w, post_norm_b;
    Tensor pre_norm_w, pre_norm_b;

    // Qwen3-VL mergers: `merger` produces the image tokens the LM consumes;
    // `deepstack_mergers` are the extra taps, one per config.deepstack_indexes.
    VisionMergerWeights merger;
    std::vector<VisionMergerWeights> deepstack_mergers;

    // Multimodal projector
    Tensor mm_pre_norm_w;   // RMSNorm before linear projection
    Tensor mm_proj_w;       // [d_model, hidden_size]
    Tensor mm_proj_b;       // [d_model]
    Tensor mm_post_norm_w;  // RMSNorm after projection

    // gemma4v projector tail: per-channel affine before the pre-projection RMSNorm
    Tensor std_scale, std_bias;  // [hidden_size]

    // Transformer layers
    std::vector<VisionLayerWeights> layers;

    int lm_d_model = 0;  // LLM hidden dimension (from mm_proj output)

    // Both towers are T2 arena tenants (F-12): VisionModel owns no device memory and needs no
    // teardown of its own. The old per-tensor cudaFree list (and its use-after-free hazard) is
    // gone; the arena outliving every model it served is what answers that.
    ~VisionModel();
};

}  // namespace imp
