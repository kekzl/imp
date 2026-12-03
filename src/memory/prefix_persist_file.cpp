#include "memory/prefix_persist_file.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <system_error>

namespace imp::prefix_persist {

namespace {

constexpr char kMagic[8] = {'I', 'M', 'P', 'K', 'V', 'P', 'C', '1'};
constexpr uint32_t kTagBlock = 0x4B4C4250;     // "PBLK"
constexpr uint32_t kTagSnapshot = 0x50414E53;  // "SNAP"
constexpr uint32_t kTagEnd = 0x30444E45;       // "END0"

struct FileHeader {
    char magic[8] = {};
    uint32_t version = 0;
    uint32_t header_bytes = 0;
    Identity id;
    uint64_t block_bytes = 0;
    uint64_t snapshot_bytes = 0;
    uint64_t digest = 0;  // over every byte above
};
static_assert(sizeof(FileHeader) == 80);

// Opens every record and the trailer. Block: key = hash, chain_len 0. Snapshot: key, n_tokens,
// chain_len u32 indices (padded to 8 bytes). Trailer: key = block count.
struct RecordHead {
    uint32_t tag = 0;
    uint32_t chain_len = 0;
    uint64_t key = 0;
    int32_t n_tokens = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(RecordHead) == 24);

struct TrailerTail {
    uint64_t n_snapshots = 0;
    uint64_t records_digest = 0;
    uint64_t digest = 0;  // over the trailer's RecordHead and the two fields above
};

constexpr uint64_t P1 = 0x9E3779B185EBCA87ULL, P2 = 0xC2B2AE3D27D4EB4FULL, P3 = 0x165667B19E3779F9ULL,
                   P4 = 0x85EBCA77C2B2AE63ULL, P5 = 0x27D4EB2F165667C5ULL;

constexpr uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
constexpr uint64_t round_(uint64_t acc, uint64_t w) { return rotl(acc + (w * P2), 31) * P1; }
uint64_t load64(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof v);
    return v;
}

size_t chain_pad_bytes(uint32_t chain_len) { return (chain_len % 2) != 0 ? sizeof(uint32_t) : 0; }

uint64_t record_digest(const RecordHead& h, const uint32_t* chain, const void* payload,
                       size_t payload_bytes) {
    uint64_t d = digest(&h, sizeof h);
    if (h.chain_len > 0)
        d = digest(chain, static_cast<size_t>(h.chain_len) * sizeof(uint32_t), d);
    return digest(payload, payload_bytes, d);
}

}  // namespace

const char* identity_mismatch(const Identity& want, const Identity& got) {
    if (want.model != got.model)
        return "model (checkpoint files or weights)";
    if (want.kv_layout != got.kv_layout)
        return "kv_layout (KV dtype, block size or geometry)";
    if (want.recurrent != got.recurrent)
        return "recurrent (snapshot slab or SSM state dtype)";
    if (want.config != got.config)
        return "config (a RuntimeConfig key that changes KV contents)";
    if (want.build != got.build)
        return "build (another imp binary)";
    return nullptr;
}

// XXH64 structure: 4 lanes over 32-byte stripes, then 8/4/1-byte tails and the avalanche.
uint64_t digest(const void* data, size_t n, uint64_t seed) {
    const auto* p = static_cast<const uint8_t*>(data);
    const uint8_t* const end = p + n;
    uint64_t h = 0;
    if (n >= 32) {
        uint64_t v1 = seed + P1 + P2, v2 = seed + P2, v3 = seed, v4 = seed - P1;
        for (; p + 32 <= end; p += 32) {
            v1 = round_(v1, load64(p));
            v2 = round_(v2, load64(p + 8));
            v3 = round_(v3, load64(p + 16));
            v4 = round_(v4, load64(p + 24));
        }
        h = rotl(v1, 1) + rotl(v2, 7) + rotl(v3, 12) + rotl(v4, 18);
        for (uint64_t v : {v1, v2, v3, v4})
            h = ((h ^ round_(0, v)) * P1) + P4;
    } else {
        h = seed + P5;
    }
    h += n;
    for (; p + 8 <= end; p += 8)
        h = (rotl(h ^ round_(0, load64(p)), 27) * P1) + P4;
    if (p + 4 <= end) {
        uint32_t w = 0;
        std::memcpy(&w, p, sizeof w);
        h = (rotl(h ^ (static_cast<uint64_t>(w) * P1), 23) * P2) + P3;
        p += 4;
    }
    for (; p < end; ++p)
        h = rotl(h ^ (*p * P5), 11) * P1;
    h ^= h >> 33;
    h *= P2;
    h ^= h >> 29;
    h *= P3;
    h ^= h >> 32;
    return h;
}

uint64_t mix(uint64_t h, uint64_t v) { return digest(&v, sizeof v, h); }
uint64_t mix(uint64_t h, const std::string& s) { return digest(s.data(), s.size(), mix(h, s.size())); }

// ─── Writer ─────────────────────────────────────────────────────────

Writer::~Writer() { abandon(); }

bool Writer::fail_(const char* what) {
    err_ = std::string(what) + " " + tmp_ + ": " + std::generic_category().message(errno);
    abandon();
    return false;
}

bool Writer::put_(const void* p, size_t n) {
    if (n == 0)
        return true;
    if (std::fwrite(p, n, 1, f_) != 1)
        return fail_("write");
    written_ += n;
    return true;
}

bool Writer::open(const std::string& path, const Identity& id, uint64_t block_bytes,
                  uint64_t snapshot_bytes) {
    abandon();
    path_ = path;
    tmp_ = path + ".tmp." + std::to_string(::getpid());
    block_bytes_ = block_bytes;
    snapshot_bytes_ = snapshot_bytes;
    written_ = n_blocks_ = n_snapshots_ = records_digest_ = 0;
    // 0600: the file holds raw KV of conversations.
    const int fd = ::open(tmp_.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0)
        return fail_("open");
    f_ = ::fdopen(fd, "wb");
    if (f_ == nullptr) {
        ::close(fd);
        return fail_("fdopen");
    }
    buf_.resize(size_t{4} << 20);
    std::setvbuf(f_, buf_.data(), _IOFBF, buf_.size());
    FileHeader h;
    std::memcpy(h.magic, kMagic, sizeof kMagic);
    h.version = kFormatVersion;
    h.header_bytes = sizeof(FileHeader);
    h.id = id;
    h.block_bytes = block_bytes;
    h.snapshot_bytes = snapshot_bytes;
    h.digest = digest(&h, offsetof(FileHeader, digest));
    return put_(&h, sizeof h);
}

bool Writer::add_block(uint64_t hash, const void* payload) {
    if (f_ == nullptr)
        return false;
    RecordHead h;
    h.tag = kTagBlock;
    h.key = hash;
    const uint64_t d = record_digest(h, nullptr, payload, block_bytes_);
    if (!put_(&h, sizeof h) || !put_(payload, block_bytes_) || !put_(&d, sizeof d))
        return false;
    records_digest_ = mix(records_digest_, d);
    ++n_blocks_;
    return true;
}

bool Writer::add_snapshot(const SnapshotMeta& meta, const void* payload) {
    if (f_ == nullptr)
        return false;
    for (uint32_t i : meta.chain)
        if (i >= n_blocks_) {
            err_ = "snapshot chain names block record " + std::to_string(i) + " of " +
                   std::to_string(n_blocks_);
            abandon();
            return false;
        }
    RecordHead h;
    h.tag = kTagSnapshot;
    h.chain_len = static_cast<uint32_t>(meta.chain.size());
    h.key = meta.key;
    h.n_tokens = meta.n_tokens;
    const uint64_t d = record_digest(h, meta.chain.data(), payload, snapshot_bytes_);
    const uint32_t pad = 0;
    if (!put_(&h, sizeof h) || !put_(meta.chain.data(), meta.chain.size() * sizeof(uint32_t)) ||
        !put_(&pad, chain_pad_bytes(h.chain_len)) || !put_(payload, snapshot_bytes_) || !put_(&d, sizeof d))
        return false;
    records_digest_ = mix(records_digest_, d);
    ++n_snapshots_;
    return true;
}

bool Writer::commit() {
    if (f_ == nullptr)
        return false;
    RecordHead h;
    h.tag = kTagEnd;
    h.key = n_blocks_;
    TrailerTail t;
    t.n_snapshots = n_snapshots_;
    t.records_digest = records_digest_;
    t.digest = digest(&t, offsetof(TrailerTail, digest), digest(&h, sizeof h));
    if (!put_(&h, sizeof h) || !put_(&t, sizeof t))
        return false;
    if (std::fflush(f_) != 0 || ::fsync(::fileno(f_)) != 0)
        return fail_("fsync");
    const int rc = std::fclose(f_);
    f_ = nullptr;
    if (rc != 0)
        return fail_("close");
    if (std::rename(tmp_.c_str(), path_.c_str()) != 0)
        return fail_("rename");
    tmp_.clear();
    // The rename is durable only once the directory entry is.
    std::string dir = std::filesystem::path(path_).parent_path().string();
    if (dir.empty())
        dir = ".";
    if (const int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC); dfd >= 0) {
        (void)::fsync(dfd);
        ::close(dfd);
    }
    return true;
}

void Writer::abandon() {
    if (f_ != nullptr) {
        std::fclose(f_);
        f_ = nullptr;
    }
    if (!tmp_.empty()) {
        std::remove(tmp_.c_str());
        tmp_.clear();
    }
}

// ─── Reader ─────────────────────────────────────────────────────────

namespace {

// One pass over the file: header() then record() until it reports the trailer. Every refusal sets
// why; a Corrupt result clears out.
class FileReader {
public:
    FileReader(FILE* f, Loaded& out, std::string& why) : f_(f), out_(out), why_(why), buf_(size_t{4} << 20) {
        std::setvbuf(f_, buf_.data(), _IOFBF, buf_.size());
    }
    FileReader(const FileReader&) = delete;
    FileReader& operator=(const FileReader&) = delete;
    ~FileReader() { std::fclose(f_); }

    ReadStatus header(const Identity& want, uint64_t block_bytes, uint64_t snapshot_bytes) {
        FileHeader h;
        if (!get(&h, sizeof h) || std::memcmp(h.magic, kMagic, sizeof kMagic) != 0)
            return corrupt("bad magic or short header");
        if (h.version != kFormatVersion)
            return mismatch("format version " + std::to_string(h.version) + " (this build writes " +
                            std::to_string(kFormatVersion) + ")");
        if (h.header_bytes != sizeof(FileHeader) || h.digest != digest(&h, offsetof(FileHeader, digest)))
            return corrupt("header digest");
        if (const char* field = identity_mismatch(want, h.id))
            return mismatch(field);
        if (h.block_bytes != block_bytes || h.snapshot_bytes != snapshot_bytes)
            return mismatch("payload size (block " + std::to_string(h.block_bytes) + " vs " +
                            std::to_string(block_bytes) + ", snapshot " + std::to_string(h.snapshot_bytes) +
                            " vs " + std::to_string(snapshot_bytes) + ")");
        out_.id = h.id;
        out_.block_bytes = block_bytes;
        out_.snapshot_bytes = snapshot_bytes;
        struct stat st{};
        if (block_bytes > 0 && ::fstat(::fileno(f_), &st) == 0 &&
            static_cast<uint64_t>(st.st_size) > sizeof h) {
            const uint64_t est = (static_cast<uint64_t>(st.st_size) - sizeof h) /
                                 (block_bytes + sizeof(RecordHead) + sizeof(uint64_t));
            out_.hashes.reserve(est);
            out_.blocks.reserve(est * block_bytes);
        }
        return ReadStatus::Ok;
    }

    // Ok with *done once the trailer checked out.
    ReadStatus record(bool* done) {
        RecordHead r;
        if (!get(&r, sizeof r))
            return corrupt("truncated after " + std::to_string(out_.hashes.size()) + " blocks");
        if (r.tag == kTagEnd) {
            *done = true;
            return trailer(r);
        }
        const bool block = r.tag == kTagBlock;
        if (const char* bad = shape_error(r, block))
            return corrupt(bad);
        chain_.resize(r.chain_len);
        uint32_t pad = 0;
        if (!get(chain_.data(), chain_.size() * sizeof(uint32_t)) || !get(&pad, chain_pad_bytes(r.chain_len)))
            return corrupt("truncated snapshot chain");
        for (uint32_t i : chain_)
            if (i >= out_.hashes.size())
                return corrupt("snapshot chain names a missing block");
        std::vector<uint8_t>& dst = block ? out_.blocks : out_.snapshot_payload;
        const size_t bytes = block ? out_.block_bytes : out_.snapshot_bytes;
        const size_t at = dst.size();
        dst.resize(at + bytes);
        uint64_t d = 0;
        if (!get(dst.data() + at, bytes) || !get(&d, sizeof d))
            return corrupt("truncated record payload");
        if (d != record_digest(r, chain_.data(), dst.data() + at, bytes))
            return corrupt(std::string(block ? "block" : "snapshot") + " record digest (record " +
                           std::to_string(out_.hashes.size() + out_.snapshots.size()) + ")");
        records_digest_ = mix(records_digest_, d);
        if (block)
            out_.hashes.push_back(r.key);
        else
            out_.snapshots.push_back(SnapshotMeta{r.key, r.n_tokens, chain_});
        return ReadStatus::Ok;
    }

private:
    bool get(void* p, size_t n) { return n == 0 || std::fread(p, n, 1, f_) == 1; }

    ReadStatus corrupt(const std::string& what) {
        out_ = Loaded{};
        why_ = what;
        return ReadStatus::Corrupt;
    }
    ReadStatus mismatch(const std::string& what) {
        why_ = what;
        return ReadStatus::Mismatch;
    }

    const char* shape_error(const RecordHead& r, bool block) const {
        if (!block && r.tag != kTagSnapshot)
            return "unknown record tag";
        if (block ? r.chain_len != 0 : (r.n_tokens <= 0 || out_.snapshot_bytes == 0))
            return "malformed record";
        if (r.chain_len > out_.hashes.size())
            return "snapshot chain longer than the blocks before it";
        return nullptr;
    }

    ReadStatus trailer(const RecordHead& r) {
        TrailerTail t;
        if (!get(&t, sizeof t))
            return corrupt("truncated trailer");
        const bool counts = r.key == out_.hashes.size() && t.n_snapshots == out_.snapshots.size();
        if (t.digest != digest(&t, offsetof(TrailerTail, digest), digest(&r, sizeof r)) || !counts ||
            t.records_digest != records_digest_)
            return corrupt("trailer does not match the records");
        if (std::fgetc(f_) != EOF)
            return corrupt("bytes after the trailer");
        return ReadStatus::Ok;
    }

    FILE* f_;
    Loaded& out_;
    std::string& why_;
    std::vector<char> buf_;
    std::vector<uint32_t> chain_;
    uint64_t records_digest_ = 0;
};

}  // namespace

ReadStatus read(const std::string& path, const Identity& want, uint64_t block_bytes, uint64_t snapshot_bytes,
                Loaded& out, std::string& why) {
    out = Loaded{};
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        why = std::generic_category().message(errno);
        return ReadStatus::Missing;
    }
    FileReader r(f, out, why);
    ReadStatus s = r.header(want, block_bytes, snapshot_bytes);
    for (bool done = false; s == ReadStatus::Ok && !done;)
        s = r.record(&done);
    return s;
}

}  // namespace imp::prefix_persist
