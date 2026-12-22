#pragma once

// Auto max_seq_len against the device expert cache, pure over byte counts: init_resolver.cpp sizes the
// context with it, tests/test_config.cpp runs it for simulated 32 / 48 / 96 GB cards.

#include "compute/fa2_kv_window_plan.h"
#include "runtime/engine_config.h"

#include <algorithm>
#include <climits>
#include <cstddef>

namespace imp {

// Context the expert cache yields to: below it the cache shrinks toward its auto share, above it the KV pool
// takes what a full-coverage cache leaves. 262144 = the auto context before QWEN4_EXP's model window.
inline constexpr int kExpertCacheContextFloor = 262144;

// KV tokens the expert cache regrow keeps free: an auto context its floor, an operator context all (0).
constexpr int expert_regrow_keep_tokens(bool max_seq_len_explicit) {
    return max_seq_len_explicit ? 0 : kExpertCacheContextFloor;
}

// What chunked prefill holds beside the pool to gather a quantized KV cache back to FP16 K and V for one
// layer (attention_runner_prefill.cpp), in 64 MiB grow steps per plane. FP16 KV is read in place (APA): 0.
struct KvGatherCharge {
    size_t keep_bytes = 0;  // fixed
    size_t per_block = 0;   // per KV block of context
};
inline constexpr size_t kKvGatherGrowStep = 64ULL << 20;

// The whole context as FP16 K and V: 2 x n_kv_heads x head_dim x 2 B per token plus one grow step per plane.
// Also what a chunk holds over an MLA latent pool, which it expands back to K and V.
constexpr KvGatherCharge kv_gather_charge_whole(int block_size, int n_kv_heads, int head_dim) {
    const size_t row = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim) * 2;
    return {.keep_bytes = 2 * kKvGatherGrowStep, .per_block = 2 * static_cast<size_t>(block_size) * row};
}

// windowed (HD=256 FA2 on every attention layer, fa2_kv_window.h): window + chunk rows per plane plus the FA2
// window state (rows rounded to 128, f32 PV bound: (hd + 8) x 4 B per row and head), whatever the context.
// Else the whole context (above).
// Qwen4-35B-A3B: 2048 B/token next to 5760 unwindowed.
constexpr KvGatherCharge kv_gather_charge(QType kv_dtype, int block_size, int n_kv_heads, int head_dim,
                                          bool windowed, int chunk_rows, int n_heads) {
    if (kv_dtype == QType::F16 || block_size <= 0 || n_kv_heads <= 0 || head_dim <= 0)
        return {};
    if (!windowed)
        return kv_gather_charge_whole(block_size, n_kv_heads, head_dim);
    const size_t row = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(head_dim) * 2;
    const size_t chunk = static_cast<size_t>(std::max(chunk_rows, 0));
    const size_t rows = static_cast<size_t>(kv_window_rows(n_kv_heads, head_dim, block_size)) + chunk;
    const size_t plane = (rows * row + kKvGatherGrowStep - 1) / kKvGatherGrowStep * kKvGatherGrowStep;
    const size_t state = (chunk + 127) / 128 * 128 * static_cast<size_t>(std::max(n_heads, 0)) *
                         (static_cast<size_t>(head_dim) + 8) * 4;
    return {.keep_bytes = (2 * plane) + state, .per_block = 0};
}

// An MLA latent pool beside host experts: 1 GiB with the prefill expansion on Kimi-Linear (32 KiB per token).
inline constexpr int kLatentContextFloor = 32768;

struct AutoContextInput {
    size_t free_for_kv = 0;         // install free VRAM minus the weights and the decode caches
    size_t expert_full_bytes = 0;   // device expert cache with a slot for every host expert, 0 = none
    int expert_share_pct = 0;       // share of free_for_kv the cache keeps at least
    size_t kv_bytes_per_token = 0;  // K+V data and scales over the attention layers
    int context_floor = 0;          // context kept beside the expert cache, 0 = expert_context_floor
    double kv_use = 0.75;           // share of the KV room the context is sized to (0.75 x vram.kv_fraction)
    int model_ctx = 0;              // the checkpoint's declared context
    int arch_cap = 0;               // auto_max_seq_len_cap, 0 = kAutoMaxSeqLenCap
};

struct AutoContextPlan {
    int max_seq_len = 0;
    int max_by_vram = 0;  // context the KV room holds
    size_t kv_room_bytes = 0;
    size_t expert_cache_bytes = 0;
    bool expert_cache_full = false;
};

// kExpertCacheContextFloor; with KV from 64 KiB per token on what an eighth of the room holds, 16384 at the
// least. Kimi-Linear, 168 KiB: a 50627-token context left the cache 433 of 768 slots, 8 streams 274 tok/s,
// 18748 tokens 525.
constexpr int expert_context_floor(size_t room, size_t kv_bytes_per_token) {
    constexpr size_t kLeast = 16384;
    if (kv_bytes_per_token < (size_t{64} << 10))
        return kExpertCacheContextFloor;
    return static_cast<int>(std::min(static_cast<size_t>(kExpertCacheContextFloor),
                                     std::max(kLeast, room / 8 / kv_bytes_per_token)));
}

// Full-coverage expert cache first while kExpertCacheContextFloor (or the model window, if smaller) fits
// beside it; else the cache gives way down to its share. Families capped at <= the floor resolve as before.
constexpr AutoContextPlan plan_auto_context(const AutoContextInput& in) {
    AutoContextPlan p;
    const size_t room = in.free_for_kv;
    p.kv_room_bytes = room;
    p.expert_cache_full = in.expert_full_bytes == 0;
    if (in.expert_full_bytes > 0) {
        // room / 100 * (100 - pct) stays the KV side, byte for byte as before the full-coverage plan.
        const size_t pct = static_cast<size_t>(std::clamp(in.expert_share_pct, 0, 100));
        const size_t share = std::min(room - room / 100 * (100 - pct), in.expert_full_bytes);
        const int floor_tokens = std::min(in.model_ctx,
                                          in.context_floor > 0
                                              ? in.context_floor
                                              : expert_context_floor(room, in.kv_bytes_per_token));
        // + one token of KV: the round trip through kv_use must not land a token below the floor.
        const size_t floor_kv = static_cast<size_t>(static_cast<double>(floor_tokens) *
                                                    static_cast<double>(in.kv_bytes_per_token) / in.kv_use) +
                                in.kv_bytes_per_token;
        size_t cache = room >= in.expert_full_bytes + floor_kv
                           ? in.expert_full_bytes
                           : std::max(share, room > floor_kv ? room - floor_kv : 0);
        cache = std::min(cache, room);
        p.expert_cache_bytes = cache;
        p.expert_cache_full = cache >= in.expert_full_bytes;
        p.kv_room_bytes = room - cache;
    }
    if (in.kv_bytes_per_token == 0) {
        p.max_by_vram = 131072;
    } else {
        const double tokens = static_cast<double>(p.kv_room_bytes) * in.kv_use /
                              static_cast<double>(in.kv_bytes_per_token);
        p.max_by_vram = tokens >= static_cast<double>(INT_MAX) ? INT_MAX : static_cast<int>(tokens);
    }
    p.max_seq_len = resolve_auto_max_seq_len(in.model_ctx, p.max_by_vram, in.arch_cap);
    return p;
}

}  // namespace imp
