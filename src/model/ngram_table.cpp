#include "model/ngram_table.h"

#include "compute/ple.h"
#include "core/fp_bits.h"
#include "memory/host_pinned.h"
#include "core/logging.h"
#include "model/json_util.h"
#include "model/model_limits.h"
#include "model/safetensors_loader.h"
#include "memory/weight_snapshot.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <thread>

namespace imp {

namespace {

constexpr int kMaxTableShards = 1024;
constexpr int kMaxNGramHeads = 256;
constexpr int kMaxNGramSize = 8;
// Pinned device copy registered in 64 MiB pieces (2-3 ms of driver time each, measured 33.9 MiB
// 0.35-0.5 ms, 128 MiB 5-6.6 ms): one 19.1 GiB call stalled decode 0.46-1.1 s (B-185).
constexpr size_t kRegisterChunkBytes = size_t{64} << 20;

// One SafeTensors file opened for header-driven access: I64 buffers by pread, shards by mmap.
struct StFile {
    int fd = -1;
    uint64_t file_size = 0;
    uint64_t data_offset = 0;  // 8 + header_size
    JValue root;
    StFile() = default;
    ~StFile() {
        if (fd >= 0)
            ::close(fd);
    }
    StFile(const StFile&) = delete;
    StFile& operator=(const StFile&) = delete;
    bool open(const std::string& path) {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) {
            IMP_LOG_ERROR("ngram table: cannot open %s", path.c_str());
            return false;
        }
        struct stat st {};
        if (fstat(fd, &st) != 0 || st.st_size < 8) {
            IMP_LOG_ERROR("ngram table: %s is not a SafeTensors file", path.c_str());
            return false;
        }
        file_size = static_cast<uint64_t>(st.st_size);
        uint64_t header_size = 0;
        if (pread(fd, &header_size, 8, 0) != 8)
            return false;
        std::string err;
        if (!safetensors_internal::validate_header_size(file_size, header_size, &err)) {
            IMP_LOG_ERROR("ngram table: %s: %s", path.c_str(), err.c_str());
            return false;
        }
        std::string json(static_cast<size_t>(header_size), '\0');
        if (pread(fd, json.data(), json.size(), 8) != static_cast<ssize_t>(json.size()))
            return false;
        JsonParser parser(json);
        root = parser.parse();
        if (!parser.ok() || root.type != JType::OBJECT) {
            IMP_LOG_ERROR("ngram table: %s: header is not a JSON object", path.c_str());
            return false;
        }
        data_offset = 8 + header_size;
        return true;
    }
    // dtype of `name` as the header spells it, "" when absent.
    std::string dtype_of(const std::string& name) const {
        const JValue* meta = jobj_find(root, name);
        const JValue* dt = meta && meta->type == JType::OBJECT ? jobj_find(*meta, "dtype") : nullptr;
        return dt && dt->type == JType::STRING ? dt->str_val : std::string();
    }
    // Locates `name`, checks dtype and byte span, returns the absolute file offset.
    bool locate(const std::string& name, const char* want_dtype, std::vector<int64_t>* shape,
                uint64_t* abs_offset, uint64_t* nbytes) const {
        const JValue* meta = jobj_find(root, name);
        if (!meta || meta->type != JType::OBJECT) {
            IMP_LOG_ERROR("ngram table: tensor %s missing from its shard header", name.c_str());
            return false;
        }
        const JValue* dt = jobj_find(*meta, "dtype");
        if (!dt || dt->type != JType::STRING || dt->str_val != want_dtype) {
            IMP_LOG_ERROR("ngram table: %s: dtype %s, expected %s", name.c_str(),
                          dt && dt->type == JType::STRING ? dt->str_val.c_str() : "?", want_dtype);
            return false;
        }
        const JValue* sh = jobj_find(*meta, "shape");
        const JValue* off = jobj_find(*meta, "data_offsets");
        if (!sh || sh->type != JType::ARRAY || !off || off->type != JType::ARRAY || off->arr.size() != 2)
            return false;
        shape->clear();
        uint64_t numel = 1;
        for (const auto& d : sh->arr) {
            if (d.type != JType::NUMBER || d.num_val < 0)
                return false;
            shape->push_back(d.as_int());
            numel *= static_cast<uint64_t>(d.as_int());
        }
        const size_t width = std::strcmp(want_dtype, "I64") == 0    ? 8
                             : std::strcmp(want_dtype, "F32") == 0  ? 4
                             : std::strcmp(want_dtype, "BF16") == 0 ? 2
                                                                    : 1;
        const uint64_t start = static_cast<uint64_t>(off->arr[0].as_int());
        const uint64_t end = static_cast<uint64_t>(off->arr[1].as_int());
        std::string err;
        if (!safetensors_internal::validate_tensor_offsets(start, end, numel * width, data_offset, file_size,
                                                           &err)) {
            IMP_LOG_ERROR("ngram table: %s: %s", name.c_str(), err.c_str());
            return false;
        }
        *abs_offset = data_offset + start;
        *nbytes = end - start;
        return true;
    }
    bool read_i64(const std::string& name, std::vector<int64_t>& out, int max_count) const {
        std::vector<int64_t> shape;
        uint64_t off = 0, nbytes = 0;
        if (!locate(name, "I64", &shape, &off, &nbytes))
            return false;
        if (shape.size() != 1 || shape[0] <= 0 || shape[0] > max_count) {
            IMP_LOG_ERROR("ngram table: %s: shape not [1..%d]", name.c_str(), max_count);
            return false;
        }
        out.resize(static_cast<size_t>(shape[0]));
        return pread(fd, out.data(), nbytes, static_cast<off_t>(off)) == static_cast<ssize_t>(nbytes);
    }
    // Per-tensor scale: BF16 on Flash-Next, F32 on Qwen4-35B-A3B (modelopt 0.48); > 0 and finite.
    bool read_scale(const std::string& name, float* out) const {
        const bool f32 = dtype_of(name) == "F32";
        const uint64_t want = f32 ? 4 : 2;
        std::vector<int64_t> shape;
        uint64_t off = 0, nbytes = 0;
        if (!locate(name, f32 ? "F32" : "BF16", &shape, &off, &nbytes) || nbytes != want)
            return false;
        uint8_t raw[4] = {};
        if (pread(fd, raw, want, static_cast<off_t>(off)) != static_cast<ssize_t>(want))
            return false;
        uint16_t b = 0;
        std::memcpy(f32 ? static_cast<void*>(out) : static_cast<void*>(&b), raw, want);
        if (!f32)
            *out = bf16_to_float(b);
        if (std::isfinite(*out) && *out > 0.0f)
            return true;
        IMP_LOG_ERROR("ngram table: scale %g is not a positive finite number", static_cast<double>(*out));
        return false;
    }
};

int64_t py_mod(int64_t a, int64_t m) {
    int64_t r = a % m;
    if (r < 0)
        r += m;
    return r;
}

}  // namespace

uint16_t ngram_fp8_to_half(uint8_t q, float scale) {
    return float_to_half_as<HalfSubnormal::kNearestEven>(e4m3_to_float<E4m3Nan::kSigned>(q) * scale);
}

void ngram_hash(const NGramHashParams& p, const int32_t* ctx, const int32_t* tokens, int n,
                int64_t* ids_out) {
    const int c = p.ngram_size - 1;
    const int heads_per_ngram = p.n_heads / c;
    // history = ctx ++ tokens; output row t reads history positions t + c - shift.
    auto hist = [&](int i) -> int64_t { return i < c ? ctx[i] : tokens[i - c]; };
    for (int t = 0; t < n; t++) {
        const int pos = t + c;
        int64_t shifted[kMaxNGramSize];
        bool blocked = false;  // an EOS at any position in [pos-s, pos-1] ends the segment
        for (int s = 0; s < p.ngram_size; s++) {
            if (s > 0 && hist(pos - s) == p.eos_token_id)
                blocked = true;
            shifted[s] = blocked ? p.eos_token_id : hist(pos - s);
        }
        uint64_t mixed = static_cast<uint64_t>(shifted[0]) * static_cast<uint64_t>(p.multipliers[0]);
        for (int g = 2; g <= p.ngram_size; g++) {
            mixed ^= static_cast<uint64_t>(shifted[g - 1]) * static_cast<uint64_t>(p.multipliers[g - 1]);
            const int64_t m = static_cast<int64_t>(mixed);
            for (int h = (g - 2) * heads_per_ngram; h < (g - 1) * heads_per_ngram; h++)
                ids_out[(static_cast<size_t>(t) * p.n_heads) + h] = py_mod(m, p.vocab_sizes[h]) +
                                                                    p.offsets[h];
        }
    }
}

NGramTable::~NGramTable() {
    if (dev_copy_.joinable()) {
        dev_copy_.request_stop();
        dev_copy_.join();
    }
    if (populate_.joinable()) {
        populate_.request_stop();
        populate_.join();
    }
    for (const Mapping& m : maps_)
        munmap(m.base, m.size);
}

std::unique_ptr<NGramTable> NGramTable::open(const std::string& model_dir, int layer, int eos_token_id) {
    const std::string index_path = model_dir + "/model.safetensors.index.json";
    std::ifstream ifs(index_path);
    if (!ifs.is_open()) {
        IMP_LOG_ERROR("ngram table: no %s", index_path.c_str());
        return nullptr;
    }
    std::string index_json((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    JsonParser parser(index_json);
    JValue root = parser.parse();
    const JValue* wm = parser.ok() ? jobj_find(root, "weight_map") : nullptr;
    if (!wm || wm->type != JType::OBJECT) {
        IMP_LOG_ERROR("ngram table: %s has no weight_map", index_path.c_str());
        return nullptr;
    }
    const std::string key = ".layers." + std::to_string(layer) + ".ple.ple_embedding.";
    std::map<std::string, std::string> file_of;  // suffix after key -> shard file
    std::string prefix;
    for (const auto& kv : wm->obj) {
        const size_t at = kv.key.find(key);
        if (at == std::string::npos || kv.value.type != JType::STRING)
            continue;
        if (!safetensors_shard_name_is_safe(kv.value.str_val)) {
            IMP_LOG_ERROR("ngram table: shard name escapes the model directory: %s",
                          kv.value.str_val.c_str());
            return nullptr;
        }
        prefix = kv.key.substr(0, at + key.size());
        file_of[kv.key.substr(at + key.size())] = kv.value.str_val;
    }
    if (file_of.empty()) {
        IMP_LOG_ERROR("ngram table: no *%s* tensors in %s", key.c_str(), index_path.c_str());
        return nullptr;
    }
    std::map<std::string, std::unique_ptr<StFile>> files;
    auto file = [&](const std::string& suffix) -> StFile* {
        auto it = file_of.find(suffix);
        if (it == file_of.end()) {
            IMP_LOG_ERROR("ngram table: %s%s missing from the index", prefix.c_str(), suffix.c_str());
            return nullptr;
        }
        auto& f = files[it->second];
        if (!f) {
            f = std::make_unique<StFile>();
            if (!f->open(model_dir + "/" + it->second))
                return nullptr;
        }
        return f.get();
    };

    std::unique_ptr<NGramTable> t(new NGramTable());
    t->eos_ = eos_token_id;
    StFile* f = file("layer_multipliers");
    if (!f || !f->read_i64(prefix + "layer_multipliers", t->multipliers_, kMaxNGramSize))
        return nullptr;
    f = file("ngram_heads_offsets");
    if (!f || !f->read_i64(prefix + "ngram_heads_offsets", t->offsets_, kMaxNGramHeads))
        return nullptr;
    f = file("ngram_heads_vocab_sizes");
    if (!f || !f->read_i64(prefix + "ngram_heads_vocab_sizes", t->vocab_sizes_, kMaxNGramHeads))
        return nullptr;
    t->ngram_size_ = static_cast<int>(t->multipliers_.size());
    t->n_heads_ = static_cast<int>(t->offsets_.size());
    if (t->ngram_size_ < 2 || t->vocab_sizes_.size() != t->offsets_.size() ||
        t->n_heads_ % (t->ngram_size_ - 1) != 0) {
        IMP_LOG_ERROR("ngram table: ngram_size=%d heads=%d/%zu do not form (ngram_size-1) x heads_per_ngram",
                      t->ngram_size_, t->n_heads_, t->vocab_sizes_.size());
        return nullptr;
    }
    for (int h = 0; h < t->n_heads_; h++) {
        if (t->vocab_sizes_[h] <= 0 || t->offsets_[h] < 0) {
            IMP_LOG_ERROR("ngram table: head %d vocab_size=%lld offset=%lld", h,
                          static_cast<long long>(t->vocab_sizes_[h]), static_cast<long long>(t->offsets_[h]));
            return nullptr;
        }
    }

    // The scale and the shards may sit in different files (Qwen4-35B-A3B: 00006 vs 00001-00005).
    f = file("ngram_embedding.weight_scale");
    if (!f || !f->read_scale(prefix + "ngram_embedding.weight_scale", &t->scale_))
        return nullptr;
    int n_shards = 0;
    for (const auto& [suffix, fname] : file_of) {
        if (suffix.starts_with("ngram_embedding.shard_"))
            n_shards++;
    }
    if (n_shards == 0 || n_shards > kMaxTableShards) {
        IMP_LOG_ERROR("ngram table: %d shards (limit %d)", n_shards, kMaxTableShards);
        return nullptr;
    }
    // Each file holding shards is mapped once, without populate.
    std::map<const StFile*, const uint8_t*> base_of;
    for (int k = 0; k < n_shards; k++) {
        const std::string suffix = "ngram_embedding.shard_" + std::to_string(k) + ".weight";
        StFile* sf = file(suffix);
        if (sf == nullptr)
            return nullptr;
        auto [it, fresh] = base_of.try_emplace(sf, nullptr);
        if (fresh) {
            void* base = mmap(nullptr, sf->file_size, PROT_READ, MAP_PRIVATE, sf->fd, 0);
            if (base == MAP_FAILED) {
                IMP_LOG_ERROR("ngram table: mmap of %llu bytes failed",
                              static_cast<unsigned long long>(sf->file_size));
                return nullptr;
            }
            madvise(base, sf->file_size, MADV_RANDOM);
            t->maps_.push_back({base, static_cast<size_t>(sf->file_size)});
            it->second = static_cast<const uint8_t*>(base);
        }
        std::vector<int64_t> shape;
        uint64_t off = 0, nbytes = 0;
        if (!sf->locate(prefix + suffix, "F8_E4M3", &shape, &off, &nbytes))
            return nullptr;
        if (shape.size() != 2 || shape[0] <= 0 || shape[1] <= 0 || shape[1] > kMaxHeadDim) {
            IMP_LOG_ERROR("ngram table: shard_%d shape is not [rows, head_dim]", k);
            return nullptr;
        }
        if (k == 0)
            t->head_dim_ = static_cast<int>(shape[1]);
        else if (shape[1] != t->head_dim_) {
            IMP_LOG_ERROR("ngram table: shard_%d head_dim %lld != %d", k, static_cast<long long>(shape[1]),
                          t->head_dim_);
            return nullptr;
        }
        t->shards_.push_back({t->total_rows_, shape[0], it->second + off});
        t->total_rows_ += shape[0];
    }
    for (int h = 0; h < t->n_heads_; h++) {
        if (t->offsets_[h] + t->vocab_sizes_[h] > t->total_rows_) {
            IMP_LOG_ERROR("ngram table: head %d reaches row %lld past %lld", h,
                          static_cast<long long>(t->offsets_[h] + t->vocab_sizes_[h]),
                          static_cast<long long>(t->total_rows_));
            return nullptr;
        }
    }
    {
        std::string s;
        for (int p = 0; p < t->ngram_size_; p++)
            s += " m" + std::to_string(p) + "=" + std::to_string(t->multipliers_[p]);
        for (int h = 0; h < t->n_heads_; h++)
            s += " h" + std::to_string(h) + "=" + std::to_string(t->offsets_[h]) + "+" +
                 std::to_string(t->vocab_sizes_[h]);
        IMP_LOG_INFO("ngram table: hash constants%s", s.c_str());
    }
    IMP_LOG_INFO(
        "ngram table: layer %d, %d shards in %zu files, %lld rows x %d, %d heads x ngram %d, scale %.5g, "
        "eos %d, %.1f GiB host-mapped (page cache, not resident)",
        layer, n_shards, t->maps_.size(), static_cast<long long>(t->total_rows_), t->head_dim_, t->n_heads_,
        t->ngram_size_, t->scale_, eos_token_id,
        static_cast<double>(t->total_rows_) * t->head_dim_ / (1024.0 * 1024.0 * 1024.0));
    t->start_populate_();
    return t;
}

// The gather of a 3744-token prefill (59904 random rows) faults its pages in one by one: 10.56 ms on a
// fresh mapping, 4.39 ms by the sixth request, 0.52 ms once every page is mapped (CPU bench, 16
// threads, Qwen4-35B-A3B) - the GPU idles behind it after layer 0. A background thread maps every
// shard page (4.0 s from a warm page cache, 47 s cold) when the table fits half the free host RAM.
void NGramTable::start_populate_() {
#ifdef MADV_POPULATE_READ
    size_t bytes = 0;
    for (const Shard& s : shards_)
        bytes += static_cast<size_t>(s.rows) * static_cast<size_t>(head_dim_);
    const size_t avail = host_mem_available_bytes();
    if (!populate_fits(bytes, avail)) {
        IMP_LOG_INFO(
            "ngram table: %.1f GiB not pre-mapped (%.1f GiB host RAM free): pages fault in per gather",
            static_cast<double>(bytes) / (1 << 30), static_cast<double>(avail) / (1 << 30));
        return;
    }
    populate_ = std::jthread([this, bytes](const std::stop_token& stop) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto page = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
        constexpr uintptr_t kStep = uintptr_t{64} << 20;  // stop checked every 64 MiB
        for (const Shard& s : shards_) {
            const auto beg = reinterpret_cast<uintptr_t>(s.data) & ~(page - 1);
            const uintptr_t end = reinterpret_cast<uintptr_t>(s.data) +
                                  (static_cast<uintptr_t>(s.rows) * static_cast<uintptr_t>(head_dim_));
            for (uintptr_t a = beg; a < end; a += kStep) {
                if (stop.stop_requested())
                    return;
                if (madvise(reinterpret_cast<void*>(a), std::min(kStep, end - a), MADV_POPULATE_READ) != 0) {
                    IMP_LOG_WARN("ngram table: page populate stopped: errno %d", errno);
                    return;
                }
            }
        }
        IMP_LOG_INFO("ngram table: %.1f GiB pre-mapped in %.1f s", static_cast<double>(bytes) / (1 << 30),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    });
#endif
}

bool NGramTable::start_device_copy() {
    if (dev_copy_.joinable() || dev_ready_.load(std::memory_order_acquire))
        return false;
    if (head_dim_ % 16 != 0 || n_heads_ > kPleMaxHeads || ngram_size_ > kPleMaxNGram ||
        n_heads_ % (ngram_size_ - 1) != 0) {
        IMP_LOG_INFO("ngram table: no device copy (heads %d, head_dim %d, ngram %d unsupported)", n_heads_,
                     head_dim_, ngram_size_);
        return false;
    }
    const size_t bytes = static_cast<size_t>(total_rows_) * static_cast<size_t>(head_dim_);
    const size_t avail = host_mem_available_bytes();
    if (!populate_fits(bytes, avail)) {
        IMP_LOG_INFO(
            "ngram table: no device copy, %.1f GiB vs %.1f GiB host RAM free: batched decode stays on the "
            "host gather (no decode pipeline)",
            static_cast<double>(bytes) / (1 << 30), static_cast<double>(avail) / (1 << 30));
        return false;
    }
    dev_copy_ = std::jthread([this, bytes](const std::stop_token& stop) {
        const auto t0 = std::chrono::steady_clock::now();
        auto t_filled = t0;
        struct Settle {
            std::atomic<bool>& f;
            const std::stop_token& s;
            ~Settle() {
                if (!s.stop_requested())
                    f.store(true, std::memory_order_release);
            }
        } settle{dev_settled_, stop};
        const size_t hd = static_cast<size_t>(head_dim_);
        PinnedBuffer buf = PinnedBuffer::acquire_filled_chunked(
            bytes, HostPinnedKind::Mapped,
            [&](void* host) {
                auto* dst = static_cast<uint8_t*>(host);
                const int n_threads = static_cast<int>(
                    std::clamp(std::thread::hardware_concurrency(), 1u, 8u));
                auto run = [&](int t) {
                    for (size_t k = t; k < shards_.size() && !stop.stop_requested(); k += n_threads) {
                        const Shard& s = shards_[k];
                        std::memcpy(dst + (static_cast<size_t>(s.row_start) * hd), s.data,
                                    static_cast<size_t>(s.rows) * hd);
                    }
                };
                std::vector<std::thread> pool;
                pool.reserve(n_threads - 1);
                for (int t = 1; t < n_threads; t++)
                    pool.emplace_back(run, t);
                run(0);
                for (auto& th : pool)
                    th.join();
                t_filled = std::chrono::steady_clock::now();
            },
            kRegisterChunkBytes);
        if (stop.stop_requested())
            return;
        if (!buf || buf.device() == nullptr) {
            IMP_LOG_WARN(
                "ngram table: %.1f GiB mapped pinned copy failed: batched decode stays on the host gather",
                static_cast<double>(bytes) / (1 << 30));
            return;
        }
        auto d = std::make_unique<PleNGramDevice>();
        d->rows = static_cast<const uint8_t*>(buf.device());
        d->total_rows = total_rows_;
        for (int g = 0; g < ngram_size_; g++)
            d->multipliers[g] = multipliers_[static_cast<size_t>(g)];
        for (int h = 0; h < n_heads_; h++) {
            d->offsets[h] = offsets_[static_cast<size_t>(h)];
            d->vocab_sizes[h] = vocab_sizes_[static_cast<size_t>(h)];
        }
        d->head_dim = head_dim_;
        d->n_heads = n_heads_;
        d->ngram_size = ngram_size_;
        d->eos = eos_;
        dev_pin_ = std::make_unique<PinnedBuffer>(std::move(buf));
        dev_ = std::move(d);
        host_rows_.store(static_cast<const uint8_t*>(dev_pin_->data()), std::memory_order_release);
        dev_ready_.store(true, std::memory_order_release);
        const auto t_end = std::chrono::steady_clock::now();
        IMP_LOG_INFO(
            "ngram table: %.1f GiB mapped pinned copy for device gathers in %.1f s (register %.2f s)",
            static_cast<double>(bytes) / (1 << 30), std::chrono::duration<double>(t_end - t0).count(),
            std::chrono::duration<double>(t_end - t_filled).count());
    });
    return true;
}

const PleNGramDevice* NGramTable::device_table() const {
    return dev_ready_.load(std::memory_order_acquire) ? dev_.get() : nullptr;
}

void NGramTable::hash(const int32_t* ctx, const int32_t* tokens, int n, int64_t* ids_out) const {
    NGramHashParams p{multipliers_.data(), offsets_.data(), vocab_sizes_.data(), ngram_size_, n_heads_, eos_};
    ngram_hash(p, ctx, tokens, n, ids_out);
}

void NGramTable::gather(const int64_t* ids, int n, uint16_t* out) const {
    const size_t count = static_cast<size_t>(n) * n_heads_;
    auto row_ptr = [&](int64_t id) -> const uint8_t* {
        if (id < 0 || id >= total_rows_)
            return nullptr;
        auto it = std::upper_bound(shards_.begin(), shards_.end(), id,
                                   [](int64_t v, const Shard& s) { return v < s.row_start; });
        --it;
        return it->data + (static_cast<size_t>(id - it->row_start) * head_dim_);
    };
    const long page = sysconf(_SC_PAGESIZE);
    for (size_t i = 0; i < count; i++) {
        const uint8_t* p = row_ptr(ids[i]);
        if (p == nullptr)
            continue;
        const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~static_cast<uintptr_t>(page - 1);
        const uintptr_t e = reinterpret_cast<uintptr_t>(p) + head_dim_;
        madvise(reinterpret_cast<void*>(a), e - a, MADV_WILLNEED);
    }
    for (size_t i = 0; i < count; i++) {
        uint16_t* o = out + (i * head_dim_);
        const uint8_t* p = row_ptr(ids[i]);
        if (p == nullptr) {
            if (n_out_of_range_++ == 0)
                IMP_LOG_ERROR("ngram table: id %lld outside [0, %lld), row zeroed",
                              static_cast<long long>(ids[i]), static_cast<long long>(total_rows_));
            std::memset(o, 0, static_cast<size_t>(head_dim_) * 2);
            continue;
        }
        for (int j = 0; j < head_dim_; j++)
            o[j] = ngram_fp8_to_half(p[j], scale_);
    }
}

void NGramTable::gather_raw(const int64_t* ids, int n, uint8_t* out) const {
    const size_t count = static_cast<size_t>(n) * n_heads_;
    const size_t hd = static_cast<size_t>(head_dim_);
    const uint8_t* copy = host_rows_.load(std::memory_order_acquire);  // resident pinned rows, no faults
    // Rows [b, e): returns the out-of-range count (zeroed rows).
    auto run = [&](size_t b, size_t e) -> int64_t {
        int64_t bad = 0;
        for (size_t i = b; i < e; i++) {
            uint8_t* o = out + (i * hd);
            const int64_t id = ids[i];
            if (id < 0 || id >= total_rows_) {
                std::memset(o, 0, hd);
                if (bad++ == 0 && n_out_of_range_ == 0)
                    IMP_LOG_ERROR("ngram table: id %lld outside [0, %lld), row zeroed",
                                  static_cast<long long>(id), static_cast<long long>(total_rows_));
                continue;
            }
            if (copy != nullptr) {
                std::memcpy(o, copy + (static_cast<size_t>(id) * hd), hd);
                continue;
            }
            auto it = std::upper_bound(shards_.begin(), shards_.end(), id,
                                       [](int64_t v, const Shard& s) { return v < s.row_start; });
            --it;
            std::memcpy(o, it->data + (static_cast<size_t>(id - it->row_start) * hd), hd);
        }
        return bad;
    };
    constexpr size_t kParallelRows = 8192;
    const int n_threads = count < kParallelRows
                              ? 1
                              : static_cast<int>(std::clamp(std::thread::hardware_concurrency(), 1u, 16u));
    if (n_threads == 1) {
        n_out_of_range_ += run(0, count);
        return;
    }
    std::vector<int64_t> bad(n_threads, 0);
    std::vector<std::thread> pool;
    pool.reserve(n_threads - 1);
    const size_t per = (count + n_threads - 1) / n_threads;
    for (int t = 1; t < n_threads; t++)
        pool.emplace_back([&, t] { bad[t] = run(std::min(count, t * per), std::min(count, (t + 1) * per)); });
    bad[0] = run(0, std::min(count, per));
    for (auto& th : pool)
        th.join();
    for (int64_t b : bad)
        n_out_of_range_ += b;
}

}  // namespace imp
