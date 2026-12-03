#pragma once

// Persistent prefix cache (roadmap row 126): the prefix cache survives a restart, a model swap and
// an idle unload. Held by value in Engine; reads engine state through EngineServices, never an
// Engine*. restore() runs at the end of Engine::init (after warmup, before the serving phase),
// save() first thing in Engine teardown, the one path shutdown, swap and idle unload share.
// File format and identity: memory/prefix_persist_file.h, persist_identity.h.

#include "memory/kv_cache_manager.h"
#include "memory/prefix_persist_file.h"
#include "memory/recurrent_snapshot_store.h"
#include "runtime/engine_services.h"

#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace imp {

class RequestSteering;

class PrefixPersist {
public:
    PrefixPersist(EngineServices svc, const EngineConfig& config, const RequestSteering& steering)
        : svc_(svc), config_(config), steering_(steering) {}
    PrefixPersist(const PrefixPersist&) = delete;
    PrefixPersist& operator=(const PrefixPersist&) = delete;

    // Resolves the file (EngineConfig::prefix_cache_path, else kv_cache.persist_dir), the identity,
    // and restores what the file holds into the KV pool and the recurrent-snapshot store. Arms save().
    void restore(cudaStream_t stream);
    // Writes the cached blocks and snapshots (newest first under kv_cache.persist_max_gb). No-op
    // unless restore() armed it; runs once. Never throws.
    void save(cudaStream_t stream) noexcept;

private:
    using Bindings = std::vector<KVCacheManager::PersistedBinding>;
    using Snapshots = std::vector<std::shared_ptr<const RecurrentSnapshotEntry>>;

    [[nodiscard]] prefix_persist::Identity identity_() const;
    // Resolves path, refusal gate, payload sizes and identity; true = save() is armed.
    [[nodiscard]] bool arm_();
    // Returns blocks adopted (-1 on a copy failure); links[i] = binding of file block i.
    int restore_blocks_(const prefix_persist::Loaded& file, cudaStream_t stream,
                        std::vector<KvChainLink>& links);
    int restore_snapshots_(const prefix_persist::Loaded& file, const std::vector<KvChainLink>& links,
                           cudaStream_t stream);
    void save_(cudaStream_t stream);
    [[nodiscard]] bool write_blocks_(prefix_persist::Writer& w, const Bindings& bindings,
                                     const std::vector<char>& selected, cudaStream_t stream,
                                     std::vector<uint32_t>& index, uint32_t& written);
    [[nodiscard]] bool write_snapshots_(prefix_persist::Writer& w, const Snapshots& snaps,
                                        const std::vector<std::vector<int>>& chains,
                                        const std::vector<char>& selected, const std::vector<uint32_t>& index,
                                        size_t& n_snaps) const;

    EngineServices svc_;
    const EngineConfig& config_;
    const RequestSteering& steering_;
    std::string path_;
    prefix_persist::Identity id_{};
    uint64_t block_bytes_ = 0;
    uint64_t snapshot_bytes_ = 0;
    bool armed_ = false;
};

}  // namespace imp
