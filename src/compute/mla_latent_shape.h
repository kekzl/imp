#pragma once
// Geometry of the MLA latent KV (compute/mla_latent.h) and its host-side sizes: no CUDA, so the memory
// plan and the init resolvers read the same rules as the kernels.

#include <algorithm>
#include <cstddef>

namespace imp {

struct MlaLatentShape {
    int n_heads = 0;
    int rope_dim = 0;
    int nope_dim = 0;
    int v_dim = 0;
    int kv_lora = 0;
};

inline constexpr int kMlaLora = 512;
inline constexpr int kMlaRope = 64;
inline constexpr int kMlaHeadsPerBlock = 4;
inline constexpr int kMlaThreads = 256;
inline constexpr int kMlaInFlight = 32;      // weight loads one thread issues before the first use
inline constexpr int kMlaSplitTokens = 128;  // context one block walks before another split pays
inline constexpr int kMlaMaxSplits = 64;
inline constexpr int kMlaMaxAttnBlocks = 680;     // 4 per SM
inline constexpr int kMlaPartial = kMlaLora + 2;  // weighted latent sum, max score, denominator

// The kernels are compiled for the DeepSeek geometry: latent 512, rope 64, heads in fours.
[[nodiscard]] constexpr bool mla_latent_supported(const MlaLatentShape& s) {
    return s.kv_lora == kMlaLora && s.rope_dim == kMlaRope && s.n_heads > 0 &&
           s.n_heads % kMlaHeadsPerBlock == 0 && s.nope_dim > 0 && s.nope_dim <= 256 &&
           s.nope_dim % kMlaInFlight == 0 && s.v_dim >= 64 && s.v_dim <= kMlaThreads &&
           kMlaThreads % s.v_dim == 0;
}

// Context splits per row: 8 blocks of 4 heads per row and split at 32 heads.
[[nodiscard]] constexpr int mla_latent_splits(int rows, int max_context) {
    const int want = (max_context + kMlaSplitTokens - 1) / kMlaSplitTokens;
    const int room = kMlaMaxAttnBlocks / (std::max(rows, 1) * 8);
    return std::clamp(want, 1, std::clamp(room, 1, kMlaMaxSplits));
}

// Decode scratch for any batch up to `rows`.
[[nodiscard]] constexpr size_t mla_latent_scratch_bytes(int rows, const MlaLatentShape& s) {
    size_t most = 0;
    for (int r = 1; r <= rows; ++r) {
        const size_t partials = static_cast<size_t>(mla_latent_splits(r, 1 << 30)) * kMlaPartial;
        const size_t heads = static_cast<size_t>(r) * static_cast<size_t>(s.n_heads);
        most = std::max(most, heads * (static_cast<size_t>(kMlaLora + kMlaRope) + partials));
    }
    return most * sizeof(float);
}

}  // namespace imp
