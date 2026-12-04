#include "runtime/prefix_persist/prefix_persist.h"

#include "core/config/kv_cache.h"
#include "core/logging.h"
#include "memory/kv_cache.h"
#include "memory/kv_cache_manager.h"
#include "memory/kv_host_spill.h"
#include "memory/recurrent_snapshot_store.h"
#include "memory/weight_cache_file.h"
#include "model/model.h"
#include "runtime/config.h"
#include "runtime/init/engine_init_plan.h"
#include "runtime/kv_fp8_scale_init.h"
#include "runtime/prefix_persist/persist_identity.h"
#include "runtime/steering/request_steering.h"

#include <cuda_runtime.h>
#include <dlfcn.h>
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <unordered_map>
#include <utility>
#include <vector>

namespace imp {

namespace pp = prefix_persist;
namespace fs = std::filesystem;

namespace {

double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

// The *.json files next to the weights (config, quantization, tokenizer): an mtime-preserving
// copy that edits one still changes the key. 64 MiB cap per file, larger ones count by size only.
uint64_t json_digest(const std::string& model_path) {
    std::error_code ec;
    const fs::path dir = fs::is_directory(model_path, ec) ? fs::path(model_path) : fs::path();
    if (dir.empty())
        return 0;
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(dir, fs::directory_options::skip_permission_denied, ec))
        if (std::error_code fec; e.is_regular_file(fec) && e.path().extension() == ".json")
            files.push_back(e.path());
    std::sort(files.begin(), files.end());
    uint64_t h = 0;
    for (const auto& f : files) {
        h = pp::mix(h, f.filename().string());
        std::error_code fec;
        const auto bytes = fs::file_size(f, fec);
        if (fec || bytes > (uint64_t{64} << 20)) {
            h = pp::mix(h, static_cast<uint64_t>(bytes));
            continue;
        }
        std::ifstream in(f, std::ios::binary);
        const std::string body((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        h = pp::digest(body.data(), body.size(), h);
    }
    return h;
}

// The object file holding this code (libimp or the tool binary): any rebuild may move kernel
// numerics, so a new binary never restores an old one's KV.
uint64_t build_digest() {
    uint64_t h = pp::mix(pp::mix(0x4255494C44ULL, std::string(IMP_VERSION_STRING)), pp::kFormatVersion);
    Dl_info info{};
    struct stat st{};
    // dli_fname of the main program can be its argv[0]; /proc/self/exe is the same binary.
    const bool found = dladdr(reinterpret_cast<const void*>(&build_digest), &info) != 0 &&
                       info.dli_fname != nullptr && ::stat(info.dli_fname, &st) == 0;
    if (found || ::stat("/proc/self/exe", &st) == 0) {
        h = pp::mix(h, static_cast<uint64_t>(st.st_size));
        h = pp::mix(h, static_cast<uint64_t>(st.st_mtim.tv_sec));
        h = pp::mix(h, static_cast<uint64_t>(st.st_mtim.tv_nsec));
    }
    return h;
}

}  // namespace

pp::Identity PrefixPersist::identity_() const {
    const Model& model = *svc_.model;
    KVCache& kv = *svc_.kv_cache;
    pp::Identity id;
    const WeightCacheFingerprint files = weight_cache_fingerprint(model.source_path());
    id.model = pp::mix(pp::mix(pp::mix(model_fingerprint(model), files.total_bytes),
                               static_cast<uint64_t>(files.mtime_max)),
                       json_digest(model.source_path()));
    // Image tokens: the projector's output is the prompt's KV, keyed by content hash only.
    if (const std::string mm = config_.mmproj_path.value_or(""); !mm.empty()) {
        const WeightCacheFingerprint m = weight_cache_fingerprint(mm);
        id.model = pp::mix(pp::mix(id.model, m.total_bytes), static_cast<uint64_t>(m.mtime_max));
    }
    id.kv_layout = pp::kv_layout_digest({.dtype = static_cast<int>(std::to_underlying(kv.qtype())),
                                         .block_size = kv.block_size(),
                                         .n_layers = kv.n_layers(),
                                         .n_kv_heads = kv.n_kv_heads(),
                                         .head_dim = kv.head_dim(),
                                         .block_bytes = block_bytes_});
    const RecurrentSnapshotStore* snaps = svc_.recurrent_snapshots.get();
    if (svc_.ssm_state && snaps && snaps->enabled())
        id.recurrent = pp::recurrent_digest(snaps->entry_bytes(), snaps->sidecar_bytes(),
                                            static_cast<int>(std::to_underlying(svc_.rt.ssm_state_dtype)));
    id.config = pp::config_digest(svc_.rc, svc_.rt);
    id.build = build_digest();
    return id;
}

namespace {

constexpr uint32_t kNone = UINT32_MAX;

// Per snapshot, its KV chain as binding indices; -1 = the link's block is not bound any more (a link
// names a binding by its serial, unique per bind).
std::vector<std::vector<int>> chains_by_binding(
    const std::vector<KVCacheManager::PersistedBinding>& bindings,
    const std::vector<std::shared_ptr<const RecurrentSnapshotEntry>>& snaps) {
    std::unordered_map<uint64_t, int> by_serial;
    for (size_t i = 0; i < bindings.size(); ++i)
        by_serial.emplace(bindings[i].identity.serial, static_cast<int>(i));
    std::vector<std::vector<int>> chains(snaps.size());
    for (size_t s = 0; s < snaps.size(); ++s)
        for (const KvChainLink& l : snaps[s]->kv_chain) {
            const auto it = by_serial.find(l.serial);
            const bool same = it != by_serial.end() && bindings[it->second].identity.hash == l.hash &&
                              bindings[it->second].identity.block_id == l.block_id;
            chains[s].push_back(same ? it->second : -1);
        }
    return chains;
}

uint64_t cap_bytes(float gb) {
    return gb > 0.0f ? static_cast<uint64_t>(static_cast<double>(gb) * double(uint64_t{1} << 30)) : 0;
}

bool writer_failed(const pp::Writer& w) {
    IMP_LOG_WARN("kv_cache.persist: not saved (%s)", w.error().c_str());
    return false;
}

}  // namespace

bool PrefixPersist::arm_() {
    path_ = config_.prefix_cache_path;
    const std::string& dir = svc_.rc.kv_cache->persist_dir;
    if (path_.empty() && !dir.empty() && svc_.model) {
        std::error_code ec;
        fs::create_directories(dir, ec);  // best-effort: a failed save names the path
        path_ = pp::file_path(dir, svc_.model->source_path());
    }
    if (path_.empty() || !svc_.model || !svc_.kv_manager || !svc_.kv_cache)
        return false;
    KVCache& kv = *svc_.kv_cache;
    const RecurrentSnapshotStore* snaps = svc_.recurrent_snapshots.get();
    const ModelConfig& mc = svc_.model->config();
    pp::Gate gate;
    gate.prefix_caching = svc_.kv_manager->prefix_caching_enabled();
    gate.inkling = mc.arch == ModelArch::INKLING2;
    gate.mla = mc.is_mla();
    gate.swa_layers = svc_.swa_sizing_active || !kv_host_spill_supported(kv);
    gate.fp8_kv = kv.qtype() == QType::FP8_E4M3;
    gate.fp8_scale_static = gate.fp8_kv && resolve_fp8_kv_scale_mode(svc_.rc) == Fp8KvScaleMode::Checkpoint;
    gate.hybrid = svc_.ssm_state != nullptr;
    gate.snapshots = snaps != nullptr && snaps->enabled();
    if (const char* why = pp::refusal(gate)) {
        IMP_LOG_INFO("kv_cache.persist: off (%s)", why);
        return false;
    }
    block_bytes_ = kv_host_block_bytes(kv);
    snapshot_bytes_ = gate.hybrid ? snaps->entry_bytes() + snaps->sidecar_bytes() : 0;
    id_ = identity_();
    armed_ = true;
    return true;
}

void PrefixPersist::restore(cudaStream_t stream) {
    if (!arm_())
        return;
    const auto t0 = std::chrono::steady_clock::now();
    pp::Loaded file;
    std::string why;
    switch (pp::read(path_, id_, block_bytes_, snapshot_bytes_, file, why)) {
        case pp::ReadStatus::Missing:
            IMP_LOG_INFO("kv_cache.persist: no file at %s, cold start", path_.c_str());
            return;
        case pp::ReadStatus::Mismatch:
            IMP_LOG_INFO("kv_cache.persist: %s ignored, written for another %s", path_.c_str(), why.c_str());
            return;
        case pp::ReadStatus::Corrupt:
            IMP_LOG_WARN("kv_cache.persist: %s ignored, corrupt or truncated (%s)", path_.c_str(),
                         why.c_str());
            return;
        case pp::ReadStatus::Ok:
            break;
    }
    const double read_ms = ms_since(t0);
    std::vector<KvChainLink> links;
    const int adopted = restore_blocks_(file, stream, links);
    if (adopted < 0)
        return;
    const int restored_snaps = restore_snapshots_(file, links, stream);
    const double mib = ((static_cast<double>(adopted) * static_cast<double>(block_bytes_)) +
                        (static_cast<double>(restored_snaps) * static_cast<double>(snapshot_bytes_))) /
                       (1024.0 * 1024.0);
    IMP_LOG_INFO(
        "kv_cache.persist: restored %d of %zu blocks (%d tokens), %d of %zu snapshots, %.1f MiB in %.0f ms "
        "(read %.0f ms) from %s",
        adopted, file.hashes.size(), adopted * svc_.kv_cache->block_size(), restored_snaps,
        file.snapshots.size(), mib, ms_since(t0), read_ms, path_.c_str());
}

int PrefixPersist::restore_blocks_(const pp::Loaded& file, cudaStream_t stream,
                                   std::vector<KvChainLink>& links) {
    KVCache& kv = *svc_.kv_cache;
    const int n = static_cast<int>(file.hashes.size());
    // Room through the pool's own allocator: a growable pool grows (capped at free VRAM above its
    // headroom), never sized here. The oldest records that still do not fit are dropped.
    if (kv.num_free_blocks() < n && kv.growable())
        (void)kv.growth().try_grow_to(kv.total_blocks() + (n - kv.num_free_blocks()));
    const int first = n - std::min(n, kv.num_free_blocks());
    std::vector<BlockRef> refs(static_cast<size_t>(n));
    for (int i = first; i < n; ++i) {
        refs[i] = kv.acquire_block_ref();
        if (!refs[i])
            break;
        if (!kv_block_from_host(kv, file.block(static_cast<size_t>(i)), refs[i].id(), stream))
            refs[i].reset();  // back to the pool unbound
    }
    if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
        IMP_LOG_ERROR("kv_cache.persist: restore copy failed (%s), nothing restored",
                      cudaGetErrorString(err));
        return -1;
    }
    // Bound only after the bytes landed: a failed copy never becomes a cache entry.
    links.assign(static_cast<size_t>(n), KvChainLink{});
    int adopted = 0;
    for (int i = first; i < n; ++i)
        if (refs[i]) {
            links[i] = svc_.kv_manager->adopt_persisted_block(file.hashes[static_cast<size_t>(i)],
                                                              std::move(refs[i]));
            adopted += links[i].block_id >= 0 ? 1 : 0;
        }
    return adopted;
}

int PrefixPersist::restore_snapshots_(const pp::Loaded& file, const std::vector<KvChainLink>& links,
                                      cudaStream_t stream) {
    RecurrentSnapshotStore* snaps = svc_.recurrent_snapshots.get();
    if (snaps == nullptr || file.snapshots.empty())
        return 0;
    int restored = 0;
    for (size_t s = 0; s < file.snapshots.size(); ++s) {
        const pp::SnapshotMeta& m = file.snapshots[s];
        std::vector<KvChainLink> chain;
        chain.reserve(m.chain.size());
        for (uint32_t b : m.chain) {
            if (links[b].block_id < 0)
                break;  // a chain block did not fit or failed: the state alone cannot restore
            chain.push_back(links[b]);
        }
        if (chain.size() != m.chain.size())
            continue;
        const uint8_t* p = file.snapshot(s);
        const void* sidecar = snaps->sidecar_bytes() > 0 ? p + snaps->entry_bytes() : nullptr;
        restored += snaps->save(m.key, m.n_tokens, p, stream, sidecar, std::move(chain)) ? 1 : 0;
    }
    if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess)
        IMP_LOG_ERROR("kv_cache.persist: snapshot restore failed: %s", cudaGetErrorString(err));
    return restored;
}

void PrefixPersist::save(cudaStream_t stream) noexcept {
    if (!armed_)
        return;
    armed_ = false;
    try {
        save_(stream);
    } catch (const std::exception& e) {
        IMP_LOG_WARN("kv_cache.persist: save to %s failed: %s", path_.c_str(), e.what());
    }
}

void PrefixPersist::save_(cudaStream_t stream) {
    if (steering_.process_local_salts()) {
        IMP_LOG_INFO(
            "kv_cache.persist: not saved, a LoRA adapter, control vector or SAE was loaded (their prefix "
            "salts are ids of this process)");
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    // Host-tier snapshot demotions are D2H on any engine stream; their bytes must have landed.
    if (const cudaError_t err = cudaDeviceSynchronize(); err != cudaSuccess) {
        IMP_LOG_WARN("kv_cache.persist: not saved, device sync failed: %s", cudaGetErrorString(err));
        return;
    }
    const std::vector<KVCacheManager::PersistedBinding> bindings = svc_.kv_manager->persist_bindings();
    const RecurrentSnapshotStore* store = snapshot_bytes_ > 0 ? svc_.recurrent_snapshots.get() : nullptr;
    const auto snaps = store ? store->entries_by_age()
                             : std::vector<std::shared_ptr<const RecurrentSnapshotEntry>>{};
    const std::vector<std::vector<int>> chains = chains_by_binding(bindings, snaps);
    const pp::Selection sel = pp::select(bindings.size(), chains, block_bytes_, snapshot_bytes_,
                                         cap_bytes(svc_.rc.kv_cache->persist_max_gb));
    if (sel.n_blocks == 0) {
        IMP_LOG_INFO("kv_cache.persist: nothing cached, %s left as it is", path_.c_str());
        return;
    }
    pp::Writer w;
    if (!w.open(path_, id_, block_bytes_, snapshot_bytes_)) {
        IMP_LOG_WARN("kv_cache.persist: not saved (%s)", w.error().c_str());
        return;
    }
    std::vector<uint32_t> index(bindings.size(), kNone);
    uint32_t written = 0;
    size_t n_snaps = 0;
    if (!write_blocks_(w, bindings, sel.block, stream, index, written) ||
        !write_snapshots_(w, snaps, chains, sel.snapshot, index, n_snaps))
        return;  // the writer drops its temp file
    const uint64_t bytes = w.bytes_written();
    if (!w.commit()) {
        writer_failed(w);
        return;
    }
    IMP_LOG_INFO("kv_cache.persist: saved %u blocks (%d tokens), %zu snapshots, %.1f MiB in %.0f ms to %s",
                 written, static_cast<int>(written) * svc_.kv_cache->block_size(), n_snaps,
                 static_cast<double>(bytes) / (1024.0 * 1024.0), ms_since(t0), path_.c_str());
}

// Blocks oldest first, so the restore's append order rebuilds the LRU. D2H in 64 MiB chunks into
// pageable staging; index[i] = record number of binding i (kNone = not written).
bool PrefixPersist::write_blocks_(pp::Writer& w, const Bindings& bindings, const std::vector<char>& selected,
                                  cudaStream_t stream, std::vector<uint32_t>& index, uint32_t& written) {
    KVCache& kv = *svc_.kv_cache;
    const size_t chunk = std::max<size_t>(1, (size_t{64} << 20) / std::max<uint64_t>(1, block_bytes_));
    std::vector<uint8_t> stage(chunk * block_bytes_);
    std::vector<size_t> batch;
    std::vector<char> copied;
    for (size_t i = 0; i <= bindings.size(); ++i) {
        if (i < bindings.size() && selected[i])
            batch.push_back(i);
        if (batch.size() < chunk && i < bindings.size())
            continue;
        copied.assign(batch.size(), 0);
        for (size_t j = 0; j < batch.size(); ++j)
            copied[j] = kv_block_to_host(kv, bindings[batch[j]].block_id, stage.data() + (j * block_bytes_),
                                         stream)
                            ? 1
                            : 0;
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            IMP_LOG_WARN("kv_cache.persist: not saved, block copy failed: %s", cudaGetErrorString(err));
            return false;
        }
        for (size_t j = 0; j < batch.size(); ++j) {
            if (!copied[j])
                continue;
            if (!w.add_block(bindings[batch[j]].identity.hash, stage.data() + (j * block_bytes_)))
                return writer_failed(w);
            index[batch[j]] = written++;
        }
        batch.clear();
    }
    return true;
}

// Snapshots whose whole chain was written; a device entry goes through one host slab.
bool PrefixPersist::write_snapshots_(pp::Writer& w, const Snapshots& snaps,
                                     const std::vector<std::vector<int>>& chains,
                                     const std::vector<char>& selected, const std::vector<uint32_t>& index,
                                     size_t& n_snaps) const {
    std::vector<uint8_t> slab(snapshot_bytes_);
    for (size_t s = 0; s < snaps.size(); ++s) {
        if (!selected[s])
            continue;
        pp::SnapshotMeta m{snaps[s]->key, snaps[s]->n_tokens, {}};
        for (int b : chains[s])
            if (b >= 0 && index[static_cast<size_t>(b)] != kNone)
                m.chain.push_back(index[static_cast<size_t>(b)]);
        if (m.chain.size() != chains[s].size())
            continue;
        const void* src = snaps[s]->data;
        if (!snaps[s]->on_host) {
            if (cudaMemcpy(slab.data(), src, snapshot_bytes_, cudaMemcpyDeviceToHost) != cudaSuccess)
                continue;
            src = slab.data();
        }
        if (!w.add_snapshot(m, src))
            return writer_failed(w);
        ++n_snaps;
    }
    return true;
}

}  // namespace imp
