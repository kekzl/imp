#include "runtime/prefix_persist/persist_identity.h"

#include "core/config/attention.h"
#include "core/config/kv_cache.h"
#include "memory/prefix_persist_file.h"
#include "runtime/config.h"
#include "runtime/engine_config.h"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <filesystem>
#include <map>
#include <string_view>
#include <utility>

namespace imp::prefix_persist {

namespace {

// Sections whose keys change the forward numerics, so the KV a block holds.
bool numerics_key(std::string_view k) {
    for (std::string_view p : {"attention.", "gemm.", "moe.", "gdn.", "looped.", "rope."})
        if (k.starts_with(p))
            return true;
    return k == "kv_cache.dtype" || k == "kv_cache.fp8_scale" || k == "kv_cache.fp8_scale_split" ||
           k == "kv_cache.block_size";
}

uint64_t mixf(uint64_t h, float v) { return mix(h, std::bit_cast<uint32_t>(v)); }

}  // namespace

uint64_t config_digest(const RuntimeConfig& rc, const EngineRuntimeState& rt) {
    uint64_t h = 0x5052454649585043ULL;  // "PREFIXPC"
    for (uint64_t v : {static_cast<uint64_t>(std::to_underlying(rt.kv_cache_dtype)),
                       static_cast<uint64_t>(rt.kv_block_size), static_cast<uint64_t>(rt.use_fp8_prefill),
                       static_cast<uint64_t>(static_cast<int64_t>(rt.use_nvfp4_decode)),
                       static_cast<uint64_t>(rt.dual_path_quant),
                       static_cast<uint64_t>(std::to_underlying(rt.ssm_state_dtype)),
                       static_cast<uint64_t>(rt.nvfp4_decode_all), static_cast<uint64_t>(rt.q8_drop_source),
                       static_cast<uint64_t>(rt.q4k_in_place)})
        h = mix(h, v);
    h = mix(h, rc.rope.scaling);
    h = mixf(mixf(mixf(mixf(h, rc.rope.factor), rc.rope.attn_factor), rc.rope.beta_fast), rc.rope.beta_slow);
    h = mix(h, static_cast<uint64_t>(rc.rope.orig_ctx));
    h = mix(mix(h, rc.kv_cache->fp8_scale), static_cast<uint64_t>(rc.kv_cache->fp8_scale_split));
    h = mix(mix(h, rc.attention->fmha_fa2), static_cast<uint64_t>(rc.attention->sparse_prefill_topk_tokens));
    // The last value per explicit key, in key order: a repeated --set or file order does not matter.
    std::map<std::string_view, std::string_view> set;
    const size_t n = std::min(rc.explicit_keys.size(), rc.explicit_values.size());
    for (size_t i = 0; i < n; ++i)
        if (numerics_key(rc.explicit_keys[i]))
            set[rc.explicit_keys[i]] = rc.explicit_values[i];
    for (const auto& [k, v] : set)
        h = mix(mix(h, std::string(k)), std::string(v));
    return h;
}

uint64_t kv_layout_digest(const KvLayout& l) {
    uint64_t h = 0x4B564C41594F5554ULL;  // "KVLAYOUT"
    for (int v : {l.dtype, l.block_size, l.n_layers, l.n_kv_heads, l.head_dim})
        h = mix(h, static_cast<uint64_t>(static_cast<int64_t>(v)));
    return mix(h, l.block_bytes);
}

uint64_t recurrent_digest(uint64_t entry_bytes, uint64_t sidecar_bytes, int ssm_state_dtype) {
    if (entry_bytes == 0)
        return 0;
    return mix(mix(mix(0x5245435552524E54ULL, entry_bytes), sidecar_bytes),
               static_cast<uint64_t>(static_cast<int64_t>(ssm_state_dtype)));
}

const char* refusal(const Gate& g) {
    if (!g.prefix_caching)
        return "prefix caching is off";
    if (g.inkling)
        return "Inkling2 slot state is not in the KV pool";
    if (g.mla)
        return "MLA (the absorbed decode cache is not in the paged blocks)";
    if (g.swa_layers)
        return "SWA layers (separate block id space)";
    if (g.fp8_kv && !g.fp8_scale_static)
        return "FP8 KV with a runtime scale (set kv_cache.fp8_scale=checkpoint)";
    if (g.hybrid && !g.snapshots)
        return "hybrid without recurrent snapshots (server.recurrent_snapshot_mb=0)";
    return nullptr;
}

std::string file_path(const std::string& dir, const std::string& model_path) {
    std::string p = model_path;
    while (p.size() > 1 && p.back() == '/')
        p.pop_back();
    std::string d = dir;
    while (d.size() > 1 && d.back() == '/')
        d.pop_back();
    uint64_t h = 1469598103934665603ULL;  // FNV-1a over the model path, as weight_cache_path_for
    for (unsigned char c : p) {
        h ^= c;
        h *= 1099511628211ULL;
    }
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(h));
    return d + "/" + std::filesystem::path(p).filename().string() + "-" + hex + ".impkv";
}

Selection select(size_t n_bindings, std::span<const std::vector<int>> snapshot_chains, uint64_t block_bytes,
                 uint64_t snapshot_bytes, uint64_t cap_bytes) {
    Selection s;
    s.block.assign(n_bindings, 0);
    s.snapshot.assign(snapshot_chains.size(), 0);
    const auto fits = [&](uint64_t cost) { return cap_bytes == 0 || s.bytes + cost <= cap_bytes; };
    for (size_t i = snapshot_chains.size(); i-- > 0;) {
        const auto& chain = snapshot_chains[i];
        uint64_t cost = snapshot_bytes;
        bool restorable = !chain.empty();
        for (int b : chain) {
            if (b < 0 || static_cast<size_t>(b) >= n_bindings) {
                restorable = false;
                break;
            }
            cost += s.block[static_cast<size_t>(b)] ? 0 : block_bytes;
        }
        if (!restorable || !fits(cost))
            continue;
        for (int b : chain)
            if (!s.block[static_cast<size_t>(b)]) {
                s.block[static_cast<size_t>(b)] = 1;
                ++s.n_blocks;
            }
        s.snapshot[i] = 1;
        ++s.n_snapshots;
        s.bytes += cost;
    }
    for (size_t i = n_bindings; i-- > 0 && fits(block_bytes);) {
        if (s.block[i])
            continue;
        s.block[i] = 1;
        ++s.n_blocks;
        s.bytes += block_bytes;
    }
    return s;
}

}  // namespace imp::prefix_persist
