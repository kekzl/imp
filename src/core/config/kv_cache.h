#pragma once

// One of nine RuntimeConfig sections split from core/dispatch_policy.h:
// isolates a TU that touches only this section from the other eight's churn.
// Pure move, byte-identical; dispatch_policy.h still includes all nine.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "core/config/swa_sizing_mode.h"

namespace imp::cfg {

struct KVCache {
    // "auto" (default): keep FP16, upgrade to FP8 E4M3 when the model declares
    // kv_cache_quant_algo=FP8 AND the arch family is hint-verified safe for
    // long-context FP8 KV. "fp16" opts out; fp8|int8|int4|nvfp4|mxfp4 force it.
    std::string dtype = "auto";
    // FP8 E4M3 KV scale per layer (src/core/kv_fp8_scale.h). "legacy" (default): first real prefill's
    // absmax / 448, floored at 1.0. "checkpoint": k_scale / v_scale tensors, static from load, 1.0
    // where absent. "calibrate": fixed-text prefill at warmup, amax * kKvFp8ScaleHeadroom / 448.
    // Static modes round up to a power of two and never move after load (prefix cache, row invariance).
    std::string fp8_scale = "legacy";
    // checkpoint / calibrate only: K and V each get their own power-of-two scale per layer (Gemma-4 K amax
    // ~1.6, V ~16); false = one shared scale, max of the two. Legacy is always shared.
    bool fp8_scale_split = false;
    // Growable KV pool: reserves the configured address space, commits
    // physical memory for what's free now, grows into more as it frees up.
    // Fixes pools sized once at the least-trustworthy free-VRAM moment. Needs
    // CUDA VMM; falls back to a fixed pool where absent. Growth is capped by
    // KVPoolGrowth::try_grow_to so it cannot overshoot into a WDDM spill. Default on.
    bool growable = true;
    // Percent of the planned pool to commit at startup when growable. 100
    // commits whatever the residual clamp allowed, growing only if short; a
    // lower value (default 25) commits that share, at most 512 MiB
    // (kKvInitialCommitCapBytes), and grows at admission: the pool starts as a
    // buffer and the rest of the card stays free until a request needs it.
    int growable_initial_pct = 25;
    // Seconds without an admission after which a growable pool returns its committed tail above the
    // highest referenced block plus one grow-ahead step (256 MiB) to the driver, never below its
    // start size. The next large prompt maps it again (39 ms for 2.8 GiB measured). 0 = never.
    int idle_release_s = 120;
    // SWA-aware KV sizing: sliding-window layers allocate only the trailing
    // window instead of full-length KV. Auto-disabled for models without SWA,
    // INT8/INT4 KV, hybrids, MLA, StreamingLLM, deterministic mode. Numerically
    // exact (PPL bit-parity vs full KV). Tri-state: "auto" only when prefix
    // caching is off, "on" forces sizing and disables prefix caching, "off" disables.
    std::string swa_sizing = "auto";

    // SWA window snapshots: device budget (MiB) for packed windowed-layer KV
    // snapshots, what makes prefix caching valid under SWA sizing (freed window
    // blocks can't back reuse otherwise). One snapshot per prefill end, LRU. 0 = off. Unset with prefix
    // caching on, Flint takes 256 and Muse Glimmer 512 (ModelProfile::swa_snapshot_default_mb): Flint context
    // 2 x 7625 -> 131072 tokens, Muse 131072 -> 262144. Evicted snapshots move to host RAM.
    int swa_snapshot_mb = 0;

    // Host spill tier (#2203): pinned host RAM (MiB) for prefix-cache blocks reclaimed under pool
    // pressure; a later prefix hit restores them by H2D copy instead of re-prefill. 0 = off.
    // Needs prefix caching; refused on SWA layers. A spilled block carries its sparse key min/max pages;
    // a GDN hybrid restores it through recurrent snapshot chains (8 chats x 31k, 8000 blocks: TTFT -90 %).
    // -1 = auto: two thirds of the host RAM above the pin headroom (max(6 GiB, 10 %)), whole GiB, at
    // most 16384; pinned in 64 MiB steps as blocks spill, never past that headroom.
    int host_spill_mb = -1;

    // Persistent prefix cache (roadmap row 126): a directory; "" = off. At engine teardown (shutdown,
    // model swap, idle unload) the cached prefix blocks, and on GDN/SSM hybrids their recurrent
    // snapshots, go to "<dir>/<model>-<path-hash>.impkv" (temp file, fsync, rename); the next load of
    // the same checkpoint restores them before serving. Valid only for the same checkpoint files, KV
    // layout, KV-changing config and imp binary, else ignored with one INFO line. Off for Inkling,
    // MLA, SWA layers, FP8 KV unless fp8_scale=checkpoint, and a save after a LoRA, control vector or
    // SAE was loaded. Keep the directory outside the model directory (whose file sizes and newest mtime
    // are part of the key).
    std::string persist_dir;
    // Cap on that file, GiB: the newest snapshots with their KV chains first, then the newest blocks.
    // 0 = no cap. Restore reads the whole file before serving (bounded by this).
    float persist_max_gb = 8.0f;

    // Pin the KV pool to exactly this many blocks; 0 = size from the VRAM
    // budget. Lets an operator sharing a card declare pool size explicitly and
    // reach the admission guardrail (I6) from config, not only the C API.
    int max_blocks = 0;

    // Tokens per KV block. 0 = auto = 16 for every model. An explicit value
    // must be a multiple of 16 in [16,256]: 16 is the FP8 TC decode tile and
    // the NVFP4 WMMA tile, and the prefix cache's reuse granularity. Refused
    // at load when outside that set, not silently rounded (AUDIT_ARCH_2026 B-5).
    int block_size = 0;

    SwaSizingMode swa_sizing_mode() const {
        if (swa_sizing == "auto")
            return SwaSizingMode::Auto;
        if (swa_sizing == "on" || swa_sizing == "true" || swa_sizing == "True" || swa_sizing == "1" ||
            swa_sizing == "yes")
            return SwaSizingMode::On;
        return SwaSizingMode::Off;
    }

    // Mode gate shared by the max_seq_len resolver and init_kv_cache: auto yields to prefix
    // caching unless a snapshot budget lets the two coexist.
    [[nodiscard]] bool swa_sizing_wanted(bool prefix_caching) const {
        const SwaSizingMode m = swa_sizing_mode();
        return m == SwaSizingMode::On ||
               (m == SwaSizingMode::Auto && (!prefix_caching || swa_snapshot_mb > 0));
    }
};

// The snapshot budget an unset kv_cache.swa_snapshot_mb resolves to: the arch default while prefix caching
// is on (without it SWA sizing needs no snapshots), 0 = leave the key alone.
// dense_drafter: a dense model with a block drafter keeps full KV: SWA sizing turns batched prefill and the
// decode pipeline off (docs/LIMITATIONS.md). Set the key for context: one stream verifies as fast.
[[nodiscard]] constexpr int swa_snapshot_auto_mb(bool key_set, bool prefix_caching, int arch_default_mb,
                                                 bool dense_drafter = false) {
    return !key_set && prefix_caching && !dense_drafter && arch_default_mb > 0 ? arch_default_mb : 0;
}
// Bytes one more block of context costs the KV pool: under SWA sizing only the global layers grow, the
// windowed layers hold a fixed group (kv_pool_swa_fixed_bytes).
[[nodiscard]] constexpr size_t kv_pool_block_bytes(int n_kv_layers, int n_swa_layers, bool swa_active,
                                                   size_t layer_block_bytes) {
    const int grow = swa_active ? n_kv_layers - n_swa_layers : n_kv_layers;
    return static_cast<size_t>(grow > 0 ? grow : 0) * layer_block_bytes;
}
[[nodiscard]] constexpr size_t kv_pool_swa_fixed_bytes(int n_swa_layers, bool swa_active,
                                                       int swa_group_blocks, size_t layer_block_bytes) {
    return swa_active && swa_group_blocks > 0
               ? static_cast<size_t>(n_swa_layers) * static_cast<size_t>(swa_group_blocks) * layer_block_bytes
               : 0;
}

// fp8_scale = "calibrate": margin over the calibration amax before E4M3 saturates (448), never swept.
inline constexpr float kKvFp8ScaleHeadroom = 2.0f;
// Growable pool capped by free VRAM: after a refused growth, skip the free-VRAM query for this
// many ms (default since the grow-ahead worker, never swept).
inline constexpr int kKvGrowRetryMs = 100;
}  // namespace imp::cfg
