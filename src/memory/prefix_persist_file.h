#pragma once

// Persistent prefix-cache file (roadmap row 126): cached KV blocks (one record per binding, the
// kv_host_block_bytes layout of memory/kv_host_spill.h) and, on hybrids, recurrent-state snapshots
// that name their KV chain by block-record index. Host bytes only, no CUDA: the engine side
// (runtime/prefix_persist/) does the device copies.
// Layout: header (magic, version, Identity, payload sizes, header digest), then tagged records,
// each closed by a digest over its bytes, then a trailer (record counts, digest over the record
// digests). Written to "<path>.tmp.<pid>" (0600), fsync, rename, fsync of the directory: a reader
// sees the old file or the new one, never a torn one. A truncated or corrupt file reads as Corrupt.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <span>
#include <string>
#include <vector>

namespace imp::prefix_persist {

// Bumped on any change of the byte layout below.
inline constexpr uint32_t kFormatVersion = 1;

// What a persisted entry is valid for. Restore requires every field equal; identity_mismatch()
// names the first that differs (the INFO line).
struct Identity {
    uint64_t model = 0;      // checkpoint: weight samples + config scalars, file bytes + newest mtime, *.json
    uint64_t kv_layout = 0;  // KV dtype, block size, layers, heads, head_dim, bytes per block
    uint64_t recurrent = 0;  // snapshot slab + sidecar bytes and SSM state dtype; 0 = no snapshots
    uint64_t config = 0;     // RuntimeConfig keys that change KV contents (persist_config_digest)
    uint64_t build = 0;      // imp version + the binary that holds the engine code (size, mtime)
    bool operator==(const Identity&) const = default;
};

// nullptr when equal, else the name of the first differing field.
[[nodiscard]] const char* identity_mismatch(const Identity& want, const Identity& got);

// 64-bit digest of n bytes, 4 independent lanes (several GB/s); seed chains digests.
[[nodiscard]] uint64_t digest(const void* data, size_t n, uint64_t seed = 0);
// Folds one value into an identity hash.
[[nodiscard]] uint64_t mix(uint64_t h, uint64_t v);
[[nodiscard]] uint64_t mix(uint64_t h, const std::string& s);

// One recurrent snapshot: the chained-hash key, its token count and the block records (indices in
// file order) whose KV its forward attended to.
struct SnapshotMeta {
    uint64_t key = 0;
    int32_t n_tokens = 0;
    std::vector<uint32_t> chain;
};

class Writer {
public:
    Writer() = default;
    ~Writer();  // an uncommitted temp file is removed
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;

    // Creates the temp file and writes the header. block_bytes / snapshot_bytes: payload of one record.
    [[nodiscard]] bool open(const std::string& path, const Identity& id, uint64_t block_bytes,
                            uint64_t snapshot_bytes);
    [[nodiscard]] bool add_block(uint64_t hash, const void* payload);
    // Every chain index must name a block added before.
    [[nodiscard]] bool add_snapshot(const SnapshotMeta& meta, const void* payload);
    // Trailer, fflush, fsync, rename over path, fsync of the directory.
    [[nodiscard]] bool commit();
    void abandon();

    const std::string& temp_path() const { return tmp_; }
    const std::string& error() const { return err_; }
    uint64_t bytes_written() const { return written_; }

private:
    [[nodiscard]] bool put_(const void* p, size_t n);
    [[nodiscard]] bool fail_(const char* what);

    FILE* f_ = nullptr;
    std::string path_, tmp_, err_;
    uint64_t block_bytes_ = 0, snapshot_bytes_ = 0, written_ = 0;
    uint64_t n_blocks_ = 0, n_snapshots_ = 0, records_digest_ = 0;
    std::vector<char> buf_;
};

enum class ReadStatus { Ok, Missing, Mismatch, Corrupt };

struct Loaded {
    Identity id;
    uint64_t block_bytes = 0, snapshot_bytes = 0;
    std::vector<uint64_t> hashes;  // block records in file order (oldest first)
    std::vector<uint8_t> blocks;   // hashes.size() * block_bytes
    std::vector<SnapshotMeta> snapshots;
    std::vector<uint8_t> snapshot_payload;  // snapshots.size() * snapshot_bytes

    [[nodiscard]] const uint8_t* block(size_t i) const { return blocks.data() + (i * block_bytes); }
    [[nodiscard]] const uint8_t* snapshot(size_t i) const {
        return snapshot_payload.data() + (i * snapshot_bytes);
    }
};

// Mismatch: format version, identity field or payload size differs (why names it); nothing else read.
// Corrupt: bad magic, truncation, digest or structure error (why says where); out is cleared.
[[nodiscard]] ReadStatus read(const std::string& path, const Identity& want, uint64_t block_bytes,
                              uint64_t snapshot_bytes, Loaded& out, std::string& why);

}  // namespace imp::prefix_persist
