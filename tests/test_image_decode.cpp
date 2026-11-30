// decode_image() vs Pillow's Image.open(f).convert("RGB"): max abs diff 0/255 on every fixture in
// tests/fixtures/jpeg (baseline/progressive 4:2:0, 4:2:2, 4:4:4, gray, CMYK; #2381). stb was 3/255.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "png_test_util.h"
#include "vision/image_decode.h"

namespace imp {
namespace {

const std::string kDir = std::string(IMP_TEST_FIXTURES_DIR) + "/jpeg";

std::vector<uint8_t> read_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>()};
}

struct Ref {
    std::string name;
    int width = 0, height = 0;
};

std::vector<Ref> read_refs() {
    std::ifstream f(kDir + "/pillow_ref.txt");
    std::vector<Ref> refs;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream s(line);
        Ref r;
        s >> r.name >> r.width >> r.height;
        refs.push_back(r);
    }
    return refs;
}

TEST(ImageDecode, JpegMatchesPillowBitForBit) {
    const std::vector<Ref> refs = read_refs();
    ASSERT_EQ(refs.size(), 6u) << kDir << "/pillow_ref.txt";
    for (const Ref& r : refs) {
        const std::vector<uint8_t> jpg = read_bytes(kDir + "/" + r.name);
        const std::vector<uint8_t> ref = read_bytes(kDir + "/" + r.name.substr(0, r.name.size() - 4) +
                                                    ".rgb");
        ASSERT_FALSE(jpg.empty()) << r.name;
        ASSERT_EQ(ref.size(), static_cast<size_t>(r.width) * r.height * 3) << r.name;
        DecodedImage img;
        ASSERT_TRUE(decode_image(jpg, img)) << r.name;
        ASSERT_EQ(img.width, r.width) << r.name;
        ASSERT_EQ(img.height, r.height) << r.name;
        ASSERT_EQ(img.rgb.size(), ref.size()) << r.name;
        int max_diff = 0;
        for (size_t i = 0; i < ref.size(); ++i)
            max_diff = std::max(max_diff, std::abs(static_cast<int>(img.rgb[i]) - static_cast<int>(ref[i])));
        EXPECT_EQ(max_diff, 0) << r.name << ": max abs diff vs Pillow (/255)";
    }
}

TEST(ImageDecode, FileAndMemoryAgree) {
    DecodedImage a, b;
    ASSERT_TRUE(decode_image_file(kDir + "/progressive_420.jpg", a));
    ASSERT_TRUE(decode_image(read_bytes(kDir + "/progressive_420.jpg"), b));
    EXPECT_EQ(a.width, b.width);
    EXPECT_EQ(a.height, b.height);
    EXPECT_EQ(a.rgb, b.rgb);
    EXPECT_FALSE(decode_image_file(kDir + "/imp_no_such_image.jpg", a));
    EXPECT_TRUE(a.rgb.empty());
}

TEST(ImageDecode, PngStaysOnStb) {
    DecodedImage img;
    ASSERT_TRUE(decode_image_file(std::string(IMP_TEST_FIXTURES_DIR) + "/vision_test_64.png", img));
    EXPECT_EQ(img.width, 64);
    EXPECT_EQ(img.height, 64);
    EXPECT_EQ(img.rgb.size(), 64u * 64u * 3u);
}

TEST(ImageDecode, InMemoryPngDecodes) {
    const std::vector<uint8_t> png = test::make_png_rgb({{{{1, 2, 3}}, {{4, 5, 6}}}});
    DecodedImage img;
    ASSERT_TRUE(decode_image(png, img));
    EXPECT_EQ(img.width, 2);
    EXPECT_EQ(img.height, 1);
    EXPECT_EQ(img.rgb, (std::vector<uint8_t>{1, 2, 3, 4, 5, 6}));
}

// stb is compiled STBI_ONLY_PNG: GIF (CVE-2026-5185) and BMP are refused, not decoded (#2401).
TEST(ImageDecode, GifIsRefused) {
    // Valid 1x1 GIF89a, white pixel.
    const std::vector<uint8_t> gif = {0x47, 0x49, 0x46, 0x38, 0x39, 0x61, 0x01, 0x00, 0x01, 0x00, 0x80,
                                      0x00, 0x00, 0xFF, 0xFF, 0xFF, 0x00, 0x00, 0x00, 0x2C, 0x00, 0x00,
                                      0x00, 0x00, 0x01, 0x00, 0x01, 0x00, 0x00, 0x02, 0x02, 0x44, 0x01,
                                      0x00, 0x3B};
    DecodedImage img;
    EXPECT_FALSE(decode_image(gif, img));
    EXPECT_TRUE(img.rgb.empty());
}

TEST(ImageDecode, BmpIsRefused) {
    // Valid 1x1 24-bit BMP (BITMAPINFOHEADER), one red pixel, row padded to 4 bytes.
    std::vector<uint8_t> bmp(58, 0);
    const uint8_t head[] = {'B', 'M', 58, 0, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0, 40, 0, 0, 0,
                            1,   0,   0,  0, 1, 0, 0, 0, 1, 0, 24, 0, 0, 0, 0, 0, 4, 0};
    std::copy(std::begin(head), std::end(head), bmp.begin());
    bmp[56] = 0xFF;  // BGR: red
    DecodedImage img;
    EXPECT_FALSE(decode_image(bmp, img));
    EXPECT_TRUE(img.rgb.empty());
}

TEST(ImageDecode, TruncatedJpegFails) {
    std::vector<uint8_t> jpg = read_bytes(kDir + "/baseline_444.jpg");
    ASSERT_GT(jpg.size(), 1000u);
    jpg.resize(jpg.size() / 2);
    DecodedImage img;
    EXPECT_FALSE(decode_image(jpg, img));
    EXPECT_TRUE(img.rgb.empty());
}

TEST(ImageDecode, CorruptJpegFailsWithoutExit) {
    std::vector<uint8_t> junk = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x02, 0x13, 0x37, 0x00, 0x00};
    DecodedImage img;
    EXPECT_FALSE(decode_image(junk, img));
    EXPECT_TRUE(img.rgb.empty());
}

// SOF0 patched to 20000 px wide: refused at the header, before any allocation.
TEST(ImageDecode, OversizeJpegRefused) {
    std::vector<uint8_t> jpg = read_bytes(kDir + "/baseline_420.jpg");
    size_t sof = 0;
    for (size_t i = 2; i + 9 < jpg.size(); ++i)
        if (jpg[i] == 0xFF && jpg[i + 1] == 0xC0) {
            sof = i;
            break;
        }
    ASSERT_NE(sof, 0u);
    jpg[sof + 7] = 20000 >> 8;
    jpg[sof + 8] = 20000 & 0xFF;
    DecodedImage img;
    EXPECT_FALSE(decode_image(jpg, img));
    EXPECT_TRUE(img.rgb.empty());
}

// --- V-2 (AUDIT_SURFACES_2026_11_30): area cap from the header -----------------------------

// Valid black PNG one row over the cap (1.3 MB file, 201 MB decoded without the cap): refused.
// The control at 64x48 proves the file is decodable, so the refusal is the cap.
TEST(ImageDecode, PngOverAreaCapRefused) {
    static_assert(kMaxImagePixels == 8192LL * 8192LL);
    DecodedImage img;
    ASSERT_TRUE(decode_image(test::make_png_black(64, 48), img));
    EXPECT_EQ(img.width, 64);
    EXPECT_EQ(img.height, 48);
    EXPECT_EQ(std::count(img.rgb.begin(), img.rgb.end(), 0), 64 * 48 * 3);
    EXPECT_FALSE(decode_image(test::make_png_black(8192, 8193), img));
    EXPECT_TRUE(img.rgb.empty());
}

// IHDR claiming 16384x16384 (268 Mpx, both sides at the side cap): refused at the header.
TEST(ImageDecode, PngHeaderClaimingFullSideSquareRefused) {
    std::vector<uint8_t> png = test::make_png_rgb({{{{1, 2, 3}}}});
    for (int i = 0; i < 4; ++i)
        png[16 + i] = png[20 + i] = static_cast<uint8_t>(16384u >> (24 - (8 * i)));
    DecodedImage img;
    EXPECT_FALSE(decode_image(png, img));
    EXPECT_TRUE(img.rgb.empty());
}

// A long thin picture is within the area cap: the cap is area, not a tighter side.
TEST(ImageDecode, PngAtFullSideWithinAreaDecodes) {
    std::vector<std::vector<std::array<uint8_t, 3>>> rows(1, std::vector<std::array<uint8_t, 3>>(16384));
    rows[0][16383] = {7, 8, 9};
    DecodedImage img;
    ASSERT_TRUE(decode_image(test::make_png_rgb(rows), img));
    EXPECT_EQ(img.width, 16384);
    EXPECT_EQ(img.height, 1);
    EXPECT_EQ(img.rgb[(16383 * 3) + 2], 9);
}

// Baseline grayscale JPEG, every 8x8 block DC diff 0 + EOB (2 bits, one 1-bit Huffman code per
// table): decodes to flat 128. 16384x4104 is a 263 KB file of 67.2 Mpx.
std::vector<uint8_t> make_jpeg_gray(uint16_t w, uint16_t h) {
    std::vector<uint8_t> j = {0xFF, 0xD8, 0xFF, 0xDB, 0x00, 67, 0x00};  // SOI, DQT table 0
    j.insert(j.end(), 64, 1);
    const uint8_t sof[] = {0xFF,
                           0xC0,
                           0x00,
                           11,
                           8,
                           static_cast<uint8_t>(h >> 8),
                           static_cast<uint8_t>(h),
                           static_cast<uint8_t>(w >> 8),
                           static_cast<uint8_t>(w),
                           1,
                           1,
                           0x11,
                           0};
    j.insert(j.end(), std::begin(sof), std::end(sof));
    for (const uint8_t tc : std::array<uint8_t, 2>{0x00, 0x10}) {  // DC 0, AC 0: one 1-bit code, symbol 0
        const uint8_t dht[] = {0xFF, 0xC4, 0x00, 20, tc, 1};
        j.insert(j.end(), std::begin(dht), std::end(dht));
        j.insert(j.end(), 15, 0);
        j.push_back(0);
    }
    const uint8_t sos[] = {0xFF, 0xDA, 0x00, 8, 1, 1, 0x00, 0, 63, 0};
    j.insert(j.end(), std::begin(sos), std::end(sos));
    const uint64_t bits = 2ULL * ((w + 7) / 8) * ((h + 7) / 8);
    j.insert(j.end(), bits / 8, 0);
    if (bits % 8)
        j.push_back(static_cast<uint8_t>((1u << (8 - (bits % 8))) - 1));  // pad with 1 bits
    j.insert(j.end(), {0xFF, 0xD9});
    return j;
}

// Each side within 16384, area 67.2 Mpx (32 rows past the cap): refused. The 64x48 control proves
// the stream decodes, so the refusal is the cap.
TEST(ImageDecode, JpegOverAreaCapRefused) {
    DecodedImage img;
    ASSERT_TRUE(decode_image(make_jpeg_gray(64, 48), img));
    EXPECT_EQ(img.width, 64);
    EXPECT_EQ(img.height, 48);
    EXPECT_EQ(std::count(img.rgb.begin(), img.rgb.end(), 128), 64 * 48 * 3);
    EXPECT_FALSE(decode_image(make_jpeg_gray(16384, 4104), img));
    EXPECT_TRUE(img.rgb.empty());
}

}  // namespace
}  // namespace imp
