#pragma once

#include <functional>
#include <string>
#include <vector>
#include <span>
#include <cstdint>
#include <cuda_fp16.h>

namespace imp {

struct ImageData {
    std::vector<half> pixels;  // [3, H, W] CHW layout, normalized FP16
    int width = 0;
    int height = 0;
    // gemma4v_preprocess: patch grid and soft tokens of this picture. 0 = the tower's fixed square.
    int grid_h = 0;
    int grid_w = 0;
    int tokens = 0;
    [[nodiscard]] int soft_tokens(int square_tokens) const noexcept {
        return tokens > 0 ? tokens : square_tokens;
    }
};

// Gemma-4 SafeTensors tower (HF Gemma4ImageProcessor, B-175): the picture keeps its aspect ratio,
// resized to gemma4v_aspect_grid(height, width, patch, max_soft, pooling). A square picture takes the
// fixed-square path unchanged (stb, square x square); any other resizes with Pillow 8-bit bicubic
// (HF's torchvision antialiased bicubic within 1 LSB), skipped when the size already matches.
struct Gemma4vPreprocessConfig {
    int square = 768;  // VisionConfig::image_size
    int patch = 16;
    int pooling = 3;
    int max_soft = 280;
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std[3] = {0.5f, 0.5f, 0.5f};
};
[[nodiscard]] bool gemma4v_preprocess(const uint8_t* rgb, int width, int height,
                                      const Gemma4vPreprocessConfig& cfg, ImageData& out);

// Qwen-VL smart resize: target size for a dynamic-resolution encoder. Both dims come out
// divisible by factor (patch_size*merge_size, 32 for Qwen3-VL); total pixels pulled into
// [min_pixels,max_pixels]; aspect ratio preserved as closely as those two allow. Ported
// from transformers' smart_resize; two details are faithful on purpose:
//   initial rounding is Python round() (banker's, ties to even), not round-half-away
//   (differs at exact .5, e.g. a 16px side/factor 32 gives 0 vs std::round's 1, changing
//   the whole image's token count);
//   max_pixels floors with a max(factor,...) guard, min_pixels ceils WITHOUT one - not
//   symmetric, not a typo.
// `ok` is false when aspect ratio exceeds 200:1 (upstream raises on this).
struct SmartResize {
    int height = 0;
    int width = 0;
    bool ok = false;
};
SmartResize qwen_smart_resize(int height, int width, int factor, int64_t min_pixels, int64_t max_pixels);

// Qwen-VL patchification: an image becomes [tokens, C*T*P*P] FP16, matching the flattened
// patch_embed matrix ([1024,1536] for Qwen3-VL). Ported from Qwen2VLImageProcessorFast;
// two non-obvious facts, read off its reshape/permute:
//   TOKEN order is grouped by 2x2 MERGE BLOCK, not raster: (grid_h/merge, grid_w/merge,
//   merge_h, merge_w) - the patch merger consumes four CONSECUTIVE tokens because of this;
//   WITHIN a token the layout is (C,T,patch_h,patch_w), channel-major then temporal; for a
//   still image the temporal axis is a plain REPEAT of the same spatial patch (qwen_patchify_video
//   puts a real frame pair there).
// tokens == grid_h*grid_w; both even since smart_resize aligns to patch_size*merge_size.
struct QwenPatches {
    std::vector<half> data;  // [tokens, channels * temporal * patch * patch]
    int grid_h = 0;          // in patches
    int grid_w = 0;
    int tokens = 0;
    int features = 0;  // channels * temporal * patch * patch
    // Inkling2 (vision/inkling_vision.h) carries the decoded picture instead: [px_h, px_w, 3] bytes,
    // data empty, grid_h x grid_w = tokens.
    std::vector<uint8_t> rgb;
    int px_h = 0, px_w = 0;
};

struct QwenPatchifyConfig {
    int patch_size = 16;
    int merge_size = 2;
    int temporal_patch_size = 2;
    int64_t min_pixels = 65536;     // 256^2 — a PIXEL COUNT, despite upstream
    int64_t max_pixels = 16777216;  // 4096^2  spelling it shortest/longest_edge
    float mean[3] = {0.5f, 0.5f, 0.5f};
    float std[3] = {0.5f, 0.5f, 0.5f};
};

// Resize (smart_resize target, Catmull-Rom), rescale to [0,1], normalise, and
// patchify. Returns false on a decode/size failure. `rgb` is [h, w, 3] u8.
[[nodiscard]] bool qwen_patchify(const uint8_t* rgb, int width, int height, const QwenPatchifyConfig& cfg,
                   QwenPatches& out);

// Qwen3VLVideoProcessor smart_resize: pixel bounds apply to t_bar*h*w, t_bar = num_frames rounded
// (ties to even) to temporal_factor. A side below `factor` is first scaled up (int truncation).
// `ok` false for num_frames < temporal_factor or aspect ratio > 200:1 (upstream raises).
SmartResize qwen_video_smart_resize(int num_frames, int height, int width, int temporal_factor, int factor,
                                    int64_t min_pixels, int64_t max_pixels);

// max_pixels for qwen_video_smart_resize so one frame pair stays <= pair_max_pixels:
// min(num_frames, t_bar) x pair_max_pixels. num_frames x pair let 5 frames give 1.25x (audit V-7).
int64_t qwen_video_max_pixels(int num_frames, int temporal_factor, int64_t pair_max_pixels);

// Qwen/Qwen3-VL-*-Instruct video_preprocessor_config.json: min 4096, max 25165824 over t*h*w.
QwenPatchifyConfig qwen_video_patchify_config();

// Video frames -> one QwenPatches per frame pair (frames 2g, 2g+1 on the temporal axis; an odd
// count repeats the last frame). Concatenated in order == HF pixel_values_videos; each group is
// an image-shaped grid (HF splits video_grid_thw into t=1 rows). `frames` are [h, w, 3] u8, same size.
[[nodiscard]] bool qwen_patchify_video(std::span<const uint8_t* const> frames, int width, int height,
                                       const QwenPatchifyConfig& cfg, std::vector<QwenPatches>& out);

// Same output, frames pulled in order: frame(f) returns frame f as [height, width, 3] u8, valid until
// the next call (nullptr = failure). Each frame is resized before the next is asked for.
using VideoFrameSource = std::function<const uint8_t*(size_t frame)>;
[[nodiscard]] bool qwen_patchify_video_from(size_t num_frames, int width, int height,
                                            const VideoFrameSource& frame, const QwenPatchifyConfig& cfg,
                                            std::vector<QwenPatches>& out);

// Encoded (PNG/JPEG) frames: frame 0 gives the size, then decode + resize one frame at a
// time, so <= 1 full-size frame is live (768 x 4096^2 frames held 38.6 GB, audit V-1). Frames
// must share frame 0's size. Output == decode all + qwen_patchify_video.
[[nodiscard]] bool qwen_patchify_encoded_video(std::span<const std::span<const uint8_t>> frames,
                                               const QwenPatchifyConfig& cfg, std::vector<QwenPatches>& out);

// InternVL (GotOcr2 processor, crop_to_patches false): one square tile. Resize to size x size with
// Pillow 8-bit bicubic (== torchvision uint8 antialiased bicubic), rescale, normalise by
// mean/std, patchify to [patches, 3*P*P] FP16 in raster patch order, (channel, row, col) inside a
// patch: the flatten order of the Conv2d patch embedding. `resized` (optional) gets the u8 tile.
struct InternVLPreprocessConfig {
    int image_size = 448;
    int patch_size = 14;
    float mean[3] = {0.485f, 0.456f, 0.406f};
    float std[3] = {0.229f, 0.224f, 0.225f};
};
[[nodiscard]] bool internvl_preprocess(const uint8_t* rgb, int width, int height,
                                       const InternVLPreprocessConfig& cfg, std::vector<half>& patches,
                                       std::vector<uint8_t>* resized = nullptr);

// Muse Glimmer (HF MuseGlimmerImageProcessor): sides snapped to patch cells of 2 x patch_size with at most
// max_tokens cells, the floor / ceil pair closest to the picture's aspect ratio; small pictures are not
// scaled up. Then Pillow 8-bit Lanczos and x / 127.5 - 1.
[[nodiscard]] SmartResize muse_smart_resize(int height, int width, int cell, int max_tokens);
// [grid_h * grid_w, 2 * 3 * P * P] FP16, RASTER patch order, (temporal copy, channel, row, col) in a patch.
[[nodiscard]] bool muse_patchify(const uint8_t* rgb, int width, int height, int patch_size, int max_tokens,
                                 QwenPatches& out);

// Load image from file, resize to target_size x target_size, normalize, convert to FP16 CHW.
[[nodiscard]] bool load_and_preprocess_image(const std::string& path, int target_size, const float mean[3],
                               const float std[3], ImageData& out);

// Load image from memory buffer, resize + normalize + FP16 CHW.
[[nodiscard]] bool load_and_preprocess_image_from_memory(std::span<const uint8_t> data, int target_size,
                                           const float mean[3], const float std[3], ImageData& out);

}  // namespace imp
