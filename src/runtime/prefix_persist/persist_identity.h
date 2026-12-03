#pragma once

// Persistent prefix cache (roadmap row 126): identity digests, the refusal policy and the save
// selection under kv_cache.persist_max_gb. Plain inputs only, so the CPU unit lane covers them; the
// engine side (prefix_persist.h) feeds them from the live engine.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace imp {
struct RuntimeConfig;
struct EngineRuntimeState;
}  // namespace imp

namespace imp::prefix_persist {

// What a KV block holds for given tokens depends on: the resolved quant stack and KV dtype (init
// state), RoPE overrides, the FP8 KV scale mode, the FMHA prefill variant, sparse prefill, and every
// key set explicitly in a numerics section (attention, gemm, moe, gdn, looped, rope, kv_cache dtype /
// scale / block size). runtime.deterministic is left out on purpose (row 126); serving-only keys too.
[[nodiscard]] uint64_t config_digest(const RuntimeConfig& rc, const EngineRuntimeState& rt);

struct KvLayout {
    int dtype = 0;  // std::to_underlying(QType)
    int block_size = 0;
    int n_layers = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    uint64_t block_bytes = 0;  // kv_host_block_bytes: K, V, scales, key min/max pages over all layers
};
[[nodiscard]] uint64_t kv_layout_digest(const KvLayout& l);
// 0 when entry_bytes is 0 (dense, or no snapshot store).
[[nodiscard]] uint64_t recurrent_digest(uint64_t entry_bytes, uint64_t sidecar_bytes, int ssm_state_dtype);

// Inputs of "can this engine persist its prefix cache at all".
struct Gate {
    bool prefix_caching = false;
    bool inkling = false;     // slot state outside the KV pool and the snapshot store's slab layout
    bool mla = false;         // the absorbed decode cache is not in the paged blocks
    bool swa_layers = false;  // separate SWA id space, kv_host_spill_supported() is false
    bool fp8_kv = false;
    bool fp8_scale_static = false;  // kv_cache.fp8_scale=checkpoint: scales fixed at load
    bool hybrid = false;            // GDN/SSM layers
    bool snapshots = false;         // recurrent snapshot store enabled
};
// nullptr = persistence can run, else the reason it is off (one INFO line).
[[nodiscard]] const char* refusal(const Gate& g);

// "<dir>/<model-basename>-<FNV of the model path, 16 hex>.impkv".
[[nodiscard]] std::string file_path(const std::string& dir, const std::string& model_path);

// Which bindings and snapshots one file takes. Snapshots newest first, each with the blocks of its
// chain (chain entries are binding indices; a -1 entry = a link no longer on the device, the snapshot
// cannot restore and is skipped); then the remaining blocks newest first. Inputs are oldest first.
// cap_bytes 0 = no cap.
struct Selection {
    std::vector<char> block;     // per binding
    std::vector<char> snapshot;  // per snapshot
    size_t n_blocks = 0, n_snapshots = 0;
    uint64_t bytes = 0;
};
[[nodiscard]] Selection select(size_t n_bindings, std::span<const std::vector<int>> snapshot_chains,
                               uint64_t block_bytes, uint64_t snapshot_bytes, uint64_t cap_bytes);

}  // namespace imp::prefix_persist
