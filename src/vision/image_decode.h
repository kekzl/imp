#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace imp {

// Decoded picture: [height, width, 3] u8 RGB, row-major.
struct DecodedImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
};

// The one image decoder of every vision family. JPEG: libjpeg-turbo with Pillow's settings
// (ISLOW IDCT, fancy upsampling, Pillow's CMYK->RGB), bit-identical to Image.convert("RGB").
// PNG: stb_image. Every other format is refused (#2401). Either side <= 16384 px, area <=
// kMaxImagePixels (read from the header, before any pixel buffer); false on any failure.
//
// 64 Mpx (8192^2, 192 MiB RGB): 4x the largest encoder input (Qwen3-VL max_pixels 4096^2), a
// 48 Mpx photo fits; a flat 16384^2 PNG (780 KB) decoded to 1.6 GB transient before (audit V-2).
inline constexpr int64_t kMaxImagePixels = int64_t{1} << 26;

[[nodiscard]] bool decode_image(std::span<const uint8_t> data, DecodedImage& out);
[[nodiscard]] bool decode_image_file(const std::string& path, DecodedImage& out);

}  // namespace imp
