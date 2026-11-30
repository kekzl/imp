#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace imp {
namespace test {

inline void png_be32(std::vector<uint8_t>& v, uint32_t x) {
    for (int s = 24; s >= 0; s -= 8)
        v.push_back(static_cast<uint8_t>(x >> s));
}

// 8-bit RGB PNG around a finished zlib stream: IHDR, one IDAT, IEND.
inline std::vector<uint8_t> png_from_zlib(uint32_t w, uint32_t h, const std::vector<uint8_t>& z) {
    auto crc32 = [](const uint8_t* p, size_t n) {
        uint32_t c = 0xFFFFFFFFu;
        for (size_t i = 0; i < n; ++i) {
            c ^= p[i];
            for (int k = 0; k < 8; ++k)
                c = (c >> 1) ^ (0xEDB88320u & (0u - (c & 1u)));
        }
        return c ^ 0xFFFFFFFFu;
    };
    std::vector<uint8_t> png = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    auto chunk = [&](const char* type, const std::vector<uint8_t>& data) {
        png_be32(png, static_cast<uint32_t>(data.size()));
        const size_t start = png.size();
        png.insert(png.end(), type, type + 4);
        png.insert(png.end(), data.begin(), data.end());
        png_be32(png, crc32(png.data() + start, png.size() - start));
    };
    std::vector<uint8_t> ihdr;
    png_be32(ihdr, w);
    png_be32(ihdr, h);
    ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0});  // depth 8, RGB, deflate, filter 0, no interlace
    chunk("IHDR", ihdr);
    chunk("IDAT", z);
    chunk("IEND", {});
    return png;
}

// 8-bit RGB PNG, stored (uncompressed) deflate, filter 0. rows[y][x] = {r,g,b}, row 0 = top.
// stb decodes PNG only (#2401), so in-memory test pictures are PNG.
inline std::vector<uint8_t> make_png_rgb(const std::vector<std::vector<std::array<uint8_t, 3>>>& rows) {
    const uint32_t h = static_cast<uint32_t>(rows.size());
    const uint32_t w = static_cast<uint32_t>(rows[0].size());

    std::vector<uint8_t> raw;
    for (const auto& row : rows) {
        raw.push_back(0);  // filter: none
        for (const auto& p : row)
            raw.insert(raw.end(), p.begin(), p.end());
    }

    std::vector<uint8_t> z = {0x78, 0x01};  // zlib header, deflate 32K window
    for (size_t off = 0;;) {
        const size_t len = std::min<size_t>(raw.size() - off, 65535);
        const bool last = off + len == raw.size();
        z.push_back(last ? 1 : 0);  // BFINAL, BTYPE=00 (stored)
        z.push_back(static_cast<uint8_t>(len));
        z.push_back(static_cast<uint8_t>(len >> 8));
        z.push_back(static_cast<uint8_t>(~len));
        z.push_back(static_cast<uint8_t>(~len >> 8));
        z.insert(z.end(), raw.begin() + static_cast<std::ptrdiff_t>(off),
                 raw.begin() + static_cast<std::ptrdiff_t>(off + len));
        off += len;
        if (last)
            break;
    }
    uint32_t a = 1, b = 0;
    for (uint8_t c : raw) {
        a = (a + c) % 65521;
        b = (b + a) % 65521;
    }
    png_be32(z, (b << 16) | a);
    return png_from_zlib(w, h, z);
}

// All-black w x h RGB PNG, fixed-Huffman deflate: one literal 0, then length-258 distance-1
// matches (13 bits per 258 bytes). 8192x8193 is a 1.3 MB file that decodes to 201 MB.
inline std::vector<uint8_t> make_png_black(uint32_t w, uint32_t h) {
    std::vector<uint8_t> z = {0x78, 0x01};
    uint32_t acc = 0;
    int nbits = 0;
    auto put = [&](uint32_t v, int n, bool huffman) {  // huffman codes go MSB first
        for (int i = 0; i < n; ++i) {
            const uint32_t bit = huffman ? (v >> (n - 1 - i)) & 1u : (v >> i) & 1u;
            acc |= bit << nbits;
            if (++nbits == 8) {
                z.push_back(static_cast<uint8_t>(acc));
                acc = 0;
                nbits = 0;
            }
        }
    };
    const uint64_t raw = static_cast<uint64_t>(h) * ((static_cast<uint64_t>(w) * 3) + 1);
    put(1, 1, false);    // BFINAL
    put(1, 2, false);    // BTYPE = 01, fixed Huffman
    put(0x30, 8, true);  // literal 0
    uint64_t left = raw - 1;
    for (; left >= 258; left -= 258) {
        put(0xC5, 8, true);  // length symbol 285 = 258
        put(0, 5, true);     // distance code 0 = 1
    }
    for (; left > 0; --left)
        put(0x30, 8, true);
    put(0, 7, true);  // end of block (256)
    if (nbits)
        z.push_back(static_cast<uint8_t>(acc));
    png_be32(z, (static_cast<uint32_t>(raw % 65521) << 16) | 1u);  // adler32 of n zeros: a 1, b n mod 65521
    return png_from_zlib(w, h, z);
}

}  // namespace test
}  // namespace imp
