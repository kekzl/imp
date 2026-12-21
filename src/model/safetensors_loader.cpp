#include "model/safetensors_loader.h"
#include "model/model_limits.h"
#include "model/model_arch.h"
#include "model/mxfp8_widen.h"
#include "model/fp8_block_widen.h"
#include "model/inkling_loader_hooks.h"
#include "model/weight_map.h"
#include "model/weight_map_arch.h"
#include "model/hf_config_loader.h"
#include "model/llm_compressor_loader.h"
#include "model/ngram_table.h"
#include "model/qwen4_declared.h"
#include "model/nvfp4_module_policy.h"
#include "model/tokenizer.h"
#include "model/json_util.h"
#include "model/awq_load.h"
#include "quant/dequant_gptq.h"
#include "core/logging.h"
#include "model/mtp_head.h"
#include "model/safetensors_post_load.h"
#include "audio/gemma4_audio_model.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <optional>
#include <filesystem>
#include <fstream>
#include <set>
#include <map>
#include <unordered_map>
#include <vector>
#include <string>
#include <string_view>
#include <algorithm>
#include <thread>
#include <mutex>
#include <atomic>
#include <utility>

namespace imp {

namespace safetensors_internal {

bool validate_header_size(uint64_t file_size, uint64_t declared_header_size, std::string* err) {
    if (file_size < 8) {
        if (err)
            *err = "file truncated below the 8-byte header_size prefix";
        return false;
    }
    // Overflow-safe: declared_header_size > (file_size - 8) cannot overflow since file_size-8 is
    // a valid subtraction (file_size >= 8). The naive 8+declared_header_size > file_size wraps to
    // a small value near UINT64_MAX, bypassing the check.
    if (declared_header_size > file_size - 8) {
        if (err)
            *err = "declared header_size exceeds file size (file may be truncated or corrupt)";
        return false;
    }
    if (declared_header_size > kMaxHeaderBytes) {
        if (err)
            *err = "declared header_size exceeds 128 MiB cap (suspicious file or pathological input)";
        return false;
    }
    return true;
}

bool validate_tensor_offsets(uint64_t offset_start, uint64_t offset_end, uint64_t expected_nbytes,
                             uint64_t tensor_data_offset, uint64_t file_size, std::string* err) {
    if (offset_start > offset_end) {
        if (err)
            *err = "offset_start > offset_end (data_offsets swap or corrupt)";
        return false;
    }
    // Overflow-safe: tensor_data_offset + offset_end > file_size becomes
    // offset_end > file_size - tensor_data_offset; file_size >= tensor_data_offset is guaranteed
    // by validate_header_size upstream (tensor_data_offset = 8 + header_size <= file_size).
    if (tensor_data_offset > file_size) {
        if (err)
            *err = "tensor_data_offset > file_size (header_size validation invariant violated)";
        return false;
    }
    if (offset_end > file_size - tensor_data_offset) {
        if (err)
            *err = "tensor offset_end past end of file (file truncated or corrupt)";
        return false;
    }
    if (offset_end - offset_start != expected_nbytes) {
        if (err)
            *err = "tensor byte count does not match shape × dtype width";
        return false;
    }
    return true;
}

bool validate_shape(const std::vector<JValue>& dims, uint64_t* numel, std::string* err) {
    // Sign and running product checked BEFORE multiplication: a wrapped product passes the offset check.
    uint64_t nelem = 1;
    for (const JValue& d : dims) {
        if (!(d.num_val >= -0x1p63 && d.num_val < 0x1p63)) {
            if (err)
                *err = "shape dimension is not representable as int64";
            return false;
        }
        const int64_t dim = d.as_int();
        const auto udim = static_cast<uint64_t>(dim);
        if (dim < 0 || (udim != 0 && nelem > UINT64_MAX / udim)) {
            if (err)
                *err = "negative or overflowing shape dimension";
            return false;
        }
        nelem *= udim;
    }
    // Tensor::numel() redoes this product in int64_t: above INT64_MAX is signed overflow there.
    if (nelem > static_cast<uint64_t>(INT64_MAX)) {
        if (err)
            *err = "negative or overflowing shape dimension";
        return false;
    }
    if (numel)
        *numel = nelem;
    return true;
}

}  // namespace safetensors_internal

namespace {

// #1604: the width a tensor is validated with and the width its consumer reads it with must
// be the same number (I16 disagreed: 2 bytes on disk vs 4 for the QType::INT32 it mapped to,
// so a passing tensor was read 2x past its window). A dtype with no equal-width engine type
// is refused, not re-typed: a "closest proxy" of a different width reads element i from the
// wrong byte stride.
struct SafeTensorsDtype {
    std::string_view name;
    size_t wire_bytes;  // bytes per element on disk
    QType qtype;        // engine type; only meaningful when servable
    bool servable;
    const char* once_note;  // logged once, the first time this dtype appears
};

static constexpr SafeTensorsDtype kSafeTensorsDtypes[] = {
    {"F32", 4, QType::F32, true, nullptr},
    {"F16", 2, QType::F16, true, nullptr},
    {"BF16", 2, QType::BF16, true, nullptr},
    {"F8_E4M3", 1, QType::FP8_E4M3, true, nullptr},
    // Lossy but equal-width, so the stride is right and only the exponent
    // interpretation is approximate.
    {"F8_E5M2", 1, QType::FP8_E4M3, true,
     "SafeTensors F8_E5M2 tensors found; mapping to FP8_E4M3 as a lossy proxy "
     "(no native E5M2 path). Activation-style tensors may lose precision. (Logged once.)"},
    {"I8", 1, QType::INT8, true, nullptr},
    {"U8", 1, QType::INT8, true, nullptr},
    {"BOOL", 1, QType::INT8, true, nullptr},
    {"I32", 4, QType::INT32, true, nullptr},
    {"U32", 4, QType::INT32, true, nullptr},
    // Not servable: no 8-byte or 16-bit integer engine type exists for an equal-width mapping.
    // These used to map F64/I64->INT32 (8->4, wrong stride) and I16/U16->INT32 or F32 default
    // (2->4, a 100% over-read past the last tensor in a shard).
    {"F64", 8, QType::F32, false, nullptr},
    {"I64", 8, QType::INT32, false, nullptr},
    {"U64", 8, QType::INT32, false, nullptr},
    {"I16", 2, QType::INT32, false, nullptr},
    {"U16", 2, QType::INT32, false, nullptr},
};

const SafeTensorsDtype* safetensors_dtype_entry(const std::string& s) {
    for (const auto& e : kSafeTensorsDtypes) {
        if (e.name == s)
            return &e;
    }
    return nullptr;
}
}  // namespace

// Shard loading is multi-threaded, so the once-per-dtype note needs a lock;
// the previous plain `static bool warned` raced (harmlessly, but it raced).
static void log_dtype_note_once(const SafeTensorsDtype& dt) {
    if (!dt.once_note)
        return;
    static std::mutex note_mutex;
    static std::set<std::string> noted;
    std::lock_guard<std::mutex> lock(note_mutex);
    if (noted.insert(std::string(dt.name)).second)
        IMP_LOG_WARN("%s", dt.once_note);
}

namespace safetensors_internal {

size_t dtype_table_size() { return sizeof(kSafeTensorsDtypes) / sizeof(kSafeTensorsDtypes[0]); }

DtypeTableRow dtype_table_row(size_t i) {
    const auto& e = kSafeTensorsDtypes[i];
    return DtypeTableRow{std::string(e.name), e.wire_bytes, e.qtype, e.servable};
}

}  // namespace safetensors_internal

// ---- Architecture detection from weight names ----

static ModelArch detect_arch_from_weights(const std::unordered_map<std::string, Tensor>& tensors) {
    bool has_block_sparse_moe = false;
    bool has_mlp_experts = false;
    bool has_ssm = false;
    bool has_layers = false;
    bool has_gptq = false;

    for (const auto& kv : tensors) {
        const auto& name = kv.first;
        if (name.contains("model.layers"))
            has_layers = true;
        if (name.contains("block_sparse_moe"))
            has_block_sparse_moe = true;
        if (name.contains("mlp.experts"))
            has_mlp_experts = true;
        if (name.contains("mamba") || name.contains("ssm"))
            has_ssm = true;
        if (name.contains(".qweight"))
            has_gptq = true;
    }

    if (has_gptq) {
        IMP_LOG_INFO("Detected GPTQ quantized weights");
    }

    if (has_ssm)
        return ModelArch::NEMOTRON_H_MOE;
    if (has_mlp_experts)
        return ModelArch::DEEPSEEK;
    if (has_block_sparse_moe)
        return ModelArch::MIXTRAL;
    if (has_layers)
        return ModelArch::LLAMA;
    return ModelArch::GENERIC;
}

// ---- Extract layer index from a HuggingFace weight name ----
// e.g. "model.layers.5.self_attn.q_proj.weight" -> 5
// Returns -1 if not a layer weight.

static int extract_layer_index(const std::string& name) {
    const char* prefix = "model.layers.";
    size_t plen = std::strlen(prefix);
    if (name.compare(0, plen, prefix) != 0)
        return -1;

    // `idx*10 + digit` on an unchecked digit run is signed overflow (UB), and the result sizes
    // model->layers_ via infer_n_layers when config.json is absent. Stop at the limit: a name
    // past it isn't a layer this build can serve either way.
    int idx = 0;
    size_t i = plen;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        idx = (idx * 10) + (name[i] - '0');
        if (idx > kMaxModelLayers)
            return -1;
        i++;
    }
    if (i == plen)
        return -1;  // no digits found
    return idx;
}

// ---- Infer max layer index to determine n_layers ----

static int infer_n_layers(const std::unordered_map<std::string, Tensor>& tensors) {
    int max_idx = -1;
    for (const auto& kv : tensors) {
        int idx = extract_layer_index(kv.first);
        max_idx = std::max(max_idx, idx);
    }
    return max_idx + 1;  // 0-indexed, so count = max + 1
}

// ---- Infer model config from weight shapes ----

static void infer_config(ModelConfig& cfg, const std::unordered_map<std::string, Tensor>& tensors) {
    // Only infer fields that are still at their default (zero) values.
    // config.json (via HFConfigLoader) is authoritative when present.

    if (cfg.n_layers == 0)
        cfg.n_layers = infer_n_layers(tensors);

    // token embedding: shape = [vocab_size, d_model]
    auto it = tensors.find("model.embed_tokens.weight");
    if (it != tensors.end() && it->second.ndim == 2) {
        if (cfg.vocab_size == 0)
            cfg.vocab_size = static_cast<int>(it->second.shape[0]);
        if (cfg.d_model == 0)
            cfg.d_model = static_cast<int>(it->second.shape[1]);
    }

    // Only infer heads from weights if config.json didn't set them
    if (cfg.n_heads == 0) {
        auto it_q = tensors.find("model.layers.0.self_attn.q_proj.weight");
        auto it_k = tensors.find("model.layers.0.self_attn.k_proj.weight");
        if (it_q != tensors.end() && it_q->second.ndim == 2 && cfg.d_model > 0) {
            int q_out = static_cast<int>(it_q->second.shape[0]);
            int head_dim = cfg.d_model;
            for (int hd : {128, 64, 96, 80, 256}) {
                if (q_out % hd == 0) {
                    cfg.n_heads = q_out / hd;
                    head_dim = hd;
                    break;
                }
            }
            if (cfg.n_kv_heads == 0 && it_k != tensors.end() && it_k->second.ndim == 2 && head_dim > 0) {
                cfg.n_kv_heads = static_cast<int>(it_k->second.shape[0]) / head_dim;
            }
        }
    }

    if (cfg.d_ff == 0) {
        auto it_gate = tensors.find("model.layers.0.mlp.gate_proj.weight");
        if (it_gate != tensors.end() && it_gate->second.ndim == 2) {
            cfg.d_ff = static_cast<int>(it_gate->second.shape[0]);
        }
    }

    // MoE inference (only if not set by config.json)
    if (cfg.n_experts == 0) {
        auto it_moe = tensors.find("model.layers.0.block_sparse_moe.gate.weight");
        if (it_moe != tensors.end() && it_moe->second.ndim == 2) {
            cfg.n_experts = static_cast<int>(it_moe->second.shape[0]);
            cfg.n_experts_active = std::min(2, cfg.n_experts);
        }
    }

    if (cfg.expert_d_ff == 0 && cfg.n_experts > 0) {
        // Try Mixtral-style (w1) then DeepSeek/Qwen-style (gate_proj)
        for (const char* name : {"model.layers.0.block_sparse_moe.experts.0.w1.weight",
                                 "model.layers.0.mlp.experts.0.gate_proj.weight"}) {
            auto it_expert = tensors.find(name);
            if (it_expert != tensors.end() && it_expert->second.ndim == 2) {
                cfg.expert_d_ff = static_cast<int>(it_expert->second.shape[0]);
                break;
            }
        }
    }

    // Defaults for fields we couldn't infer
    if (cfg.max_seq_len == 0)
        cfg.max_seq_len = 4096;
    if (cfg.n_kv_heads == 0)
        cfg.n_kv_heads = cfg.n_heads;
}

// ---- Per-shard loading helper ----

namespace {
struct ShardInfo {
    void* mmap_base = nullptr;
    size_t mmap_size = 0;
};
// Why a whole shard is dropped: the PLE n-gram table is read host-side, not unused.
const char* skipped_shard_reason(const std::vector<std::string>& tensors) {
    return std::all_of(tensors.begin(), tensors.end(), imp::llm_compressor::name_is_ple_host_table)
               ? "PLE n-gram table, read host-side by NGramTable"
               : "MTP/vision-only and unused";
}
}  // namespace

// mtp_out (optional): when non-null, mtp.*/model.mtp.* tensors (which translate_name would
// otherwise SKIP) are collected under their raw mtp.* name. keep_vision: passed through to
// translate_name; not defaulted, since a caller that forgets it silently loses the tower.
// sparse: shard kept only for MTP tensors next to unused ones (Qwen4Exp FP8 shard, 50 GiB of
// PLE table vs 2.5 GiB head): no MAP_POPULATE, unused names dropped, WILLNEED on kept ranges only.
static bool load_shard(const std::string& path, std::unordered_map<std::string, Tensor>& tensor_map,
                       ShardInfo& shard, bool llm_compressor_format, bool keep_vision,
                       imp::llm_compressor::TranslationCounters& counters,
                       std::unordered_map<std::string, Tensor>* mtp_out = nullptr, bool sparse = false) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        IMP_LOG_ERROR("Failed to open: %s", path.c_str());
        return false;
    }

    struct stat st {};
    if (fstat(fd, &st) != 0) {
        close(fd);
        return false;
    }
    size_t file_size = static_cast<size_t>(st.st_size);
    if (file_size < 8) {
        close(fd);
        return false;
    }

    void* mmap_base = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE | (sparse ? 0 : MAP_POPULATE), fd, 0);
    close(fd);
    if (mmap_base == MAP_FAILED) {
        // MAP_POPULATE may fail on some filesystems; retry without it.
        int fd2 = open(path.c_str(), O_RDONLY);
        if (fd2 < 0)
            return false;
        mmap_base = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd2, 0);
        close(fd2);
        if (mmap_base == MAP_FAILED)
            return false;
    }
    if (!sparse) {
        madvise(mmap_base, file_size, MADV_WILLNEED);
        madvise(mmap_base, file_size, MADV_SEQUENTIAL);
    }
    int n_sparse_unused = 0;
    int n_host_table = 0;
    size_t sparse_willneed_bytes = 0;

    shard.mmap_base = mmap_base;
    shard.mmap_size = file_size;

    auto data = reinterpret_cast<const uint8_t*>(mmap_base);
    uint64_t header_size = 0;
    std::memcpy(&header_size, data, sizeof(uint64_t));
    {
        std::string vh_err;
        if (!safetensors_internal::validate_header_size(file_size, header_size, &vh_err)) {
            IMP_LOG_ERROR("SafeTensors %s: %s (file_size=%zu, header_size=%llu)", path.c_str(),
                          vh_err.c_str(), file_size, static_cast<unsigned long long>(header_size));
            munmap(mmap_base, file_size);
            return false;
        }
    }

    const char* json_data = reinterpret_cast<const char*>(data + 8);
    JsonParser parser(std::string_view(json_data, static_cast<size_t>(header_size)));
    JValue root = parser.parse();
    if (!parser.ok() || root.type != JType::OBJECT) {
        munmap(mmap_base, file_size);
        return false;
    }

    size_t tensor_data_offset = 8 + static_cast<size_t>(header_size);
    uint8_t* tensor_data_base = const_cast<uint8_t*>(data + tensor_data_offset);

    // Counters for malformed-entry diagnostics (F5). Each silent skip is
    // counted; a per-shard summary is logged at end of load_shard so users
    // can see which checkpoints have structural issues.
    int n_dropped_no_dtype = 0;
    int n_dropped_no_shape = 0;
    int n_dropped_too_many_dims = 0;
    int n_dropped_no_offsets = 0;
    int n_dropped_offset_validation = 0;
    int n_dropped_dtype_unsupported = 0;
    int n_dropped_bad_shape = 0;
    auto warn_drop = [&](const char* tensor_name, const char* reason) {
        IMP_LOG_WARN("SafeTensors %s: dropping tensor '%s' — %s", path.c_str(), tensor_name, reason);
    };

    for (const auto& kv : root.obj) {
        std::string tensor_name = kv.key;  // copy — may be mutated by translation
        const JValue& tensor_meta = kv.value;

        if (tensor_name == "__metadata__")
            continue;
        if (tensor_meta.type != JType::OBJECT)
            continue;
        if (sparse && imp::llm_compressor::name_is_unused(tensor_name, keep_vision, /*keep_mtp=*/true)) {
            n_sparse_unused++;
            continue;
        }
        // NGramTable reads ple.ple_embedding.* host-side from the file; in the main map its 3 I64
        // buffers (Qwen3.8-Flash-Next shard 1) were 3 WARN "dropping tensor".
        if (imp::llm_compressor::name_is_ple_host_table(tensor_name)) {
            n_host_table++;
            continue;
        }

        // Translate llm-compressor names → modelopt names if applicable.
        bool divert_to_mtp = false;
        if (llm_compressor_format) {
            auto translated = imp::llm_compressor::translate_name(tensor_name, counters, keep_vision);
            if (translated.action == imp::llm_compressor::NameTranslation::SKIP) {
                // Embedded MTP head: keep the tensor, but route it to the
                // separate MTP map under its raw mtp.* name.
                if (mtp_out != nullptr && name_is_mtp_tensor(tensor_name)) {
                    if (tensor_name.starts_with("model.mtp."))
                        tensor_name = tensor_name.substr(6);
                    divert_to_mtp = true;
                }
                if (!divert_to_mtp)
                    continue;
            } else {
                tensor_name = std::move(translated.out_name);
            }
        }

        const JValue* dtype_val = jobj_find(tensor_meta, "dtype");
        if (!dtype_val || dtype_val->type != JType::STRING) {
            n_dropped_no_dtype++;
            warn_drop(tensor_name.c_str(), "missing or non-string 'dtype' field");
            continue;
        }
        // #1603/#1604: the dtype decides both the QType and the width the
        // offsets are validated with, so an unknown or unservable one is a
        // drop here and never reaches a lenient validation branch below.
        const SafeTensorsDtype* dt = safetensors_dtype_entry(dtype_val->str_val);
        if (!dt || !dt->servable) {
            n_dropped_dtype_unsupported++;
            std::string reason = dt ? ("dtype '" + dtype_val->str_val +
                                       "' has no equal-width engine type, refusing to re-type it")
                                    : ("unknown SafeTensors dtype '" + dtype_val->str_val + "'");
            warn_drop(tensor_name.c_str(), reason.c_str());
            continue;
        }
        log_dtype_note_once(*dt);
        QType dtype = dt->qtype;

        const JValue* shape_val = jobj_find(tensor_meta, "shape");
        if (!shape_val || shape_val->type != JType::ARRAY) {
            n_dropped_no_shape++;
            warn_drop(tensor_name.c_str(), "missing or non-array 'shape' field");
            continue;
        }

        int ndim = static_cast<int>(shape_val->arr.size());
        int64_t shape[kMaxDims] = {};

        // #1605: dims are JSON doubles narrowed to int64 (same guard as gguf_tensor_byte_size()).
        uint64_t nelem = 1;
        if (!safetensors_internal::validate_shape(shape_val->arr, &nelem, nullptr)) {
            n_dropped_bad_shape++;
            warn_drop(tensor_name.c_str(), "negative or overflowing shape dimension");
            continue;
        }

        if (ndim > kMaxDims) {
            // Flatten trailing dims into dim 1 ([d0,d1..dn]->[d0,d1*..*dn]) instead of dropping the
            // tensor with a WARN (Qwen3-VL's [1024,3,2,16,16] patch embed used to vanish that way).
            // Row-major order is untouched; a same-stride kernel conv is exactly this flattened matrix.
            // shape[0]==0 zeroes the total product while the tail alone can still overflow, so the tail
            // gets its own saturating guard.
            uint64_t tail = 1;
            bool tail_overflow = false;
            for (int d = 1; d < ndim; d++) {
                uint64_t udim = static_cast<uint64_t>(shape_val->arr[d].as_int());
                if (udim != 0 && tail > static_cast<uint64_t>(INT64_MAX) / udim) {
                    tail_overflow = true;
                    break;
                }
                tail *= udim;
            }
            if (tail_overflow) {
                n_dropped_bad_shape++;
                warn_drop(tensor_name.c_str(), "trailing shape dims overflow when flattened");
                continue;
            }
            shape[0] = shape_val->arr[0].as_int();
            shape[1] = static_cast<int64_t>(tail);
            IMP_LOG_WARN("SafeTensors %s: tensor '%s' has %d dims; flattening trailing dims to [%lld, %lld]",
                         path.c_str(), tensor_name.c_str(), ndim, static_cast<long long>(shape[0]),
                         static_cast<long long>(shape[1]));
            ndim = 2;
        } else {
            for (int d = 0; d < ndim; d++) {
                shape[d] = shape_val->arr[d].as_int();
            }
        }

        const JValue* offsets_val = jobj_find(tensor_meta, "data_offsets");
        if (!offsets_val || offsets_val->type != JType::ARRAY || offsets_val->arr.size() != 2) {
            n_dropped_no_offsets++;
            warn_drop(tensor_name.c_str(), "missing or malformed 'data_offsets' field");
            continue;
        }

        uint64_t offset_start = static_cast<uint64_t>(offsets_val->arr[0].as_int());
        uint64_t offset_end = static_cast<uint64_t>(offsets_val->arr[1].as_int());

        // Per-tensor offset/size validation (F4): reject swap, OOB end, shape-vs-byte-count
        // mismatch (expected_nbytes = nelem*wire_bytes). #1603: no lenient branch any more; the old
        // one never checked offset_start and its own check summed two file-controlled uint64s,
        // wrapping for offset_end >= 2^64 - tensor_data_offset (validate_header_size now rejects that).
        if (nelem != 0 && dt->wire_bytes > UINT64_MAX / nelem) {
            n_dropped_bad_shape++;
            warn_drop(tensor_name.c_str(), "shape times dtype width overflows");
            continue;
        }
        uint64_t expected_nbytes = nelem * static_cast<uint64_t>(dt->wire_bytes);
        std::string vt_err;
        if (!safetensors_internal::validate_tensor_offsets(offset_start, offset_end, expected_nbytes,
                                                           tensor_data_offset, file_size, &vt_err)) {
            n_dropped_offset_validation++;
            warn_drop(tensor_name.c_str(), vt_err.c_str());
            continue;
        }

        void* tensor_ptr = tensor_data_base + offset_start;
        if (sparse && expected_nbytes > 0) {
            // Page-aligned WILLNEED on this tensor's bytes only.
            static const uintptr_t kPage = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
            const uintptr_t lo = reinterpret_cast<uintptr_t>(tensor_ptr) & ~(kPage - 1);
            const uintptr_t hi = reinterpret_cast<uintptr_t>(tensor_ptr) + expected_nbytes;
            madvise(reinterpret_cast<void*>(lo), hi - lo, MADV_WILLNEED);
            sparse_willneed_bytes += expected_nbytes;
        }
        Tensor t(tensor_ptr, dtype, ndim, shape, /*on_device=*/false);
        (divert_to_mtp ? *mtp_out : tensor_map).emplace(tensor_name, t);

        IMP_LOG_DEBUG("Tensor: %s dtype=%s shape=[%ld%s%s%s%s] offsets=[%lu,%lu]", tensor_name.c_str(),
                      dtype_val->str_val.c_str(), (long)shape[0], ndim > 1 ? "," : "",
                      ndim > 1 ? std::to_string(shape[1]).c_str() : "", ndim > 2 ? "," : "",
                      ndim > 2 ? std::to_string(shape[2]).c_str() : "", (unsigned long)offset_start,
                      (unsigned long)offset_end);
    }

    int n_total_dropped = n_dropped_no_dtype + n_dropped_no_shape + n_dropped_too_many_dims +
                          n_dropped_no_offsets + n_dropped_offset_validation + n_dropped_dtype_unsupported +
                          n_dropped_bad_shape;
    if (n_total_dropped > 0) {
        IMP_LOG_WARN(
            "SafeTensors %s: dropped %d malformed tensors (no_dtype=%d no_shape=%d "
            "too_many_dims=%d no_offsets=%d offset_validation=%d dtype_unsupported=%d bad_shape=%d)",
            path.c_str(), n_total_dropped, n_dropped_no_dtype, n_dropped_no_shape, n_dropped_too_many_dims,
            n_dropped_no_offsets, n_dropped_offset_validation, n_dropped_dtype_unsupported,
            n_dropped_bad_shape);
    }
    if (sparse) {
        IMP_LOG_INFO("SafeTensors %s: sparse map, %d unused tensors skipped, WILLNEED on %zu of %zu MiB",
                     path.c_str(), n_sparse_unused, sparse_willneed_bytes >> 20, file_size >> 20);
    }
    if (n_host_table > 0)
        IMP_LOG_INFO("SafeTensors %s: %d ple.ple_embedding tensors left to the n-gram table reader",
                     path.c_str(), n_host_table);

    return true;
}

// A shard name from model.safetensors.index.json is file content, not an operator path, and
// gets concatenated onto the model directory and opened/mmap'd: a separator escapes the
// directory ("../../../etc/hostname", or an absolute path via "dir"+"/"+"/etc/shadow").
// Rule: a bare filename, nothing else. GGUF split shards derive names from the operator's
// own path instead, so this does not apply there.
bool safetensors_shard_name_is_safe(const std::string& name) {
    if (name.empty())
        return false;
    if (name.contains('/') || name.contains('\\'))
        return false;
    if (name == "." || name == "..")
        return false;
    return true;
}

// ---- Sharded SafeTensors loading ----

// mtp_out: same contract as load_shard's - non-null means an embedded MTP head is wanted,
// so mtp.* tensors are collected and a shard made only of them is NOT dropped. Passing
// nullptr (the old implicit behavior) silently loses the draft head on every sharded
// llm-compressor checkpoint: translate_name SKIPs the names, so they never reach the map.
static bool load_sharded(const std::string& model_dir, std::unordered_map<std::string, Tensor>& tensor_map,
                         std::vector<ShardInfo>& shards, bool keep_vision,
                         std::unordered_map<std::string, Tensor>* mtp_out) {
    std::string index_path = model_dir + "/model.safetensors.index.json";

    // Read the index file
    std::ifstream ifs(index_path);
    if (!ifs.is_open()) {
        IMP_LOG_ERROR("Failed to open index: %s", index_path.c_str());
        return false;
    }
    std::string index_json((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    ifs.close();

    JsonParser parser(index_json);
    JValue root = parser.parse();
    if (!parser.ok() || root.type != JType::OBJECT) {
        IMP_LOG_ERROR("Failed to parse index JSON: %s", index_path.c_str());
        return false;
    }

    const JValue* weight_map = jobj_find(root, "weight_map");
    if (!weight_map || weight_map->type != JType::OBJECT) {
        IMP_LOG_ERROR("No weight_map in index: %s", index_path.c_str());
        return false;
    }

    // Collect tensors per shard (need this to decide whether a shard is
    // entirely skippable — e.g. an MTP-only shard when spec decode is off,
    // or a vision-only shard when no mmproj is configured).
    std::map<std::string, std::vector<std::string>> shard_tensors;
    for (const auto& kv : weight_map->obj) {
        if (kv.value.type == JType::STRING) {
            if (!safetensors_shard_name_is_safe(kv.value.str_val)) {
                IMP_LOG_ERROR("Shard name escapes the model directory: '%s' (tensor '%s' in %s)",
                              kv.value.str_val.c_str(), kv.key.c_str(), index_path.c_str());
                return false;
            }
            shard_tensors[kv.value.str_val].push_back(kv.key);
        }
    }

    // Drops shards where translate_name would skip every tensor, saving mmap + header parse +
    // page cache pressure for an unused file. keep_vision must reach this loop, not just
    // translate_name: a vision tower usually ships as its own shard, so the drop decides its
    // fate before any tensor is looked at.
    std::set<std::string> shard_files;
    std::set<std::string> sparse_shards;
    const bool keep_mtp = mtp_out != nullptr;
    for (auto& [fname, tensors] : shard_tensors) {
        auto all_unused = [&](bool mtp) {
            return !tensors.empty() && std::all_of(tensors.begin(), tensors.end(), [&](const std::string& n) {
                       return imp::llm_compressor::name_is_unused(n, keep_vision, mtp);
                   });
        };
        if (all_unused(keep_mtp)) {
            IMP_LOG_INFO("Skipping shard %s (%zu tensors: %s)", fname.c_str(), tensors.size(),
                         skipped_shard_reason(tensors));
            continue;
        }
        // Kept only for its MTP tensors, next to unused ones: map sparse (see load_shard).
        const bool any_unused = std::any_of(tensors.begin(), tensors.end(), [&](const std::string& n) {
            return imp::llm_compressor::name_is_unused(n, keep_vision, keep_mtp);
        });
        if (keep_mtp && all_unused(false) && any_unused)
            sparse_shards.insert(fname);
        shard_files.insert(fname);
    }

    IMP_LOG_INFO("Sharded SafeTensors: %zu shards", shard_files.size());

    // Detect format ONCE so all shards translate consistently.
    imp::HFConfigLoader::NvFP4Config probe_cfg;
    bool probe_ok = imp::HFConfigLoader::load_nvfp4_config(model_dir, probe_cfg);
    bool llm_compressor_format = probe_ok &&
                                 probe_cfg.format == imp::HFConfigLoader::NvFP4Format::LLM_COMPRESSOR;
    imp::llm_compressor::TranslationCounters tcounters{};

    // Parse shards in parallel (mmap + header decode are independent per file).
    std::vector<std::string> shard_list(shard_files.begin(), shard_files.end());
    std::vector<std::unordered_map<std::string, Tensor>> per_shard_maps(shard_list.size());
    std::vector<ShardInfo> per_shard_info(shard_list.size());
    std::vector<imp::llm_compressor::TranslationCounters> per_shard_counters(shard_list.size());
    // Per-shard MTP collection, merged below: the head's tensors are not
    // guaranteed to share one shard, and the maps are filled in parallel.
    std::vector<std::unordered_map<std::string, Tensor>> per_shard_mtp(shard_list.size());
    std::atomic<bool> any_failure{false};

    std::atomic<size_t> shards_done{0};
    const size_t total_shards = shard_list.size();
    auto worker = [&](size_t i) {
        std::string shard_path = model_dir + "/" + shard_list[i];
        if (!load_shard(shard_path, per_shard_maps[i], per_shard_info[i], llm_compressor_format, keep_vision,
                        per_shard_counters[i], keep_mtp ? &per_shard_mtp[i] : nullptr,
                        sparse_shards.contains(shard_list[i]))) {
            IMP_LOG_ERROR("Failed to load shard: %s", shard_path.c_str());
            any_failure.store(true);
        }
        const size_t done = shards_done.fetch_add(1) + 1;
        IMP_LOG_INFO("  [%zu/%zu] mmap'd shard: %s (%zu tensors)", done, total_shards, shard_list[i].c_str(),
                     per_shard_maps[i].size());
    };

    {
        std::vector<std::thread> ts;
        ts.reserve(shard_list.size());
        for (size_t i = 0; i < shard_list.size(); ++i)
            ts.emplace_back(worker, i);
        for (auto& t : ts)
            t.join();
    }

    if (any_failure.load())
        return false;

    // Merge per-shard results into the caller-owned aggregates.
    for (size_t i = 0; i < shard_list.size(); ++i) {
        for (auto& kv : per_shard_maps[i])
            tensor_map.emplace(kv.first, kv.second);
        if (keep_mtp)
            for (auto& kv : per_shard_mtp[i])
                mtp_out->emplace(kv.first, kv.second);
        shards.push_back(per_shard_info[i]);
        const auto& c = per_shard_counters[i];
        tcounters.suffix_renames += c.suffix_renames;
        tcounters.prefix_strips += c.prefix_strips;
        tcounters.vision_skipped += c.vision_skipped;
        tcounters.vision_kept += c.vision_kept;
        tcounters.mtp_skipped += c.mtp_skipped;
        tcounters.gemma4_extras += c.gemma4_extras;
        tcounters.passed_through += c.passed_through;
        IMP_LOG_INFO("Loaded shard: %s (%zu tensors total)", shard_list[i].c_str(), tensor_map.size());
    }

    if (llm_compressor_format) {
        imp::llm_compressor::log_summary(tcounters);
    }

    return true;
}

// ---- Main SafeTensors loader ----

// Name-only MTP presence check across all three layouts a head can carry (sidecar
// model_mtp.safetensors, sharded index.json entry, single-file header), via the same
// name_is_mtp_head_key() dispatch_mtp() keys its shapes on, so "yes" here means enabling
// would actually load. Only names are read, never a weight, so this costs nothing otherwise.
bool probe_mtp_head(const std::string& model_dir) {
    namespace fs = std::filesystem;
    if (model_dir.empty())
        return false;

    auto json_has_head = [](const char* data, size_t len) {
        JsonParser parser(std::string_view(data, len));
        JValue root = parser.parse();
        if (!parser.ok() || root.type != JType::OBJECT)
            return false;
        // The index nests names under weight_map; a shard header lists them at
        // the top level.
        const JValue* map = jobj_find(root, "weight_map");
        const JValue& obj = (map && map->type == JType::OBJECT) ? *map : root;
        for (const auto& kv : obj.obj)
            if (name_is_mtp_head_key(kv.key))
                return true;
        return false;
    };

    // Read a safetensors header without mapping the body.
    auto header_has_head = [&](const std::string& file) {
        std::error_code ec;
        auto total = fs::file_size(file, ec);
        if (ec || total < 8)
            return false;
        std::ifstream f(file, std::ios::binary);
        if (!f.is_open())
            return false;
        uint64_t header_size = 0;
        if (!f.read(reinterpret_cast<char*>(&header_size), sizeof(header_size)))
            return false;
        std::string vh_err;
        if (!safetensors_internal::validate_header_size(total, header_size, &vh_err))
            return false;
        std::string header(static_cast<size_t>(header_size), '\0');
        if (!f.read(header.data(), static_cast<std::streamsize>(header_size)))
            return false;
        return json_has_head(header.data(), header.size());
    };

    if (header_has_head(model_dir + "/model_mtp.safetensors"))
        return true;

    std::ifstream idx(model_dir + "/model.safetensors.index.json");
    if (idx.is_open()) {
        std::string text((std::istreambuf_iterator<char>(idx)), std::istreambuf_iterator<char>());
        return json_has_head(text.data(), text.size());
    }
    return header_has_head(model_dir + "/model.safetensors");
}

// Reconstructs the checkpoint's declared partition from the tensor map and logs it; rules
// live in nvfp4_module_policy.h. Driven off the tensor map rather than imp's slots because
// the ignore list is written in the checkpoint's own namespace, which a slot cannot name.
static bool nvfp4_inventory_refuses(const std::unordered_map<std::string, Tensor>& tensor_map,
                                    const ModelConfig& cfg, std::string* why) {
    namespace pol = imp::nvfp4_policy;
    std::vector<pol::SlotObservation> slots;
    for (const auto& [name, t] : tensor_map) {
        if (name.size() < 7 || !name.ends_with(".weight"))
            continue;
        const std::string module = name.substr(0, name.size() - 7);
        pol::SlotObservation s;
        s.name = name;
        s.ndim = t.ndim;
        s.has_micro_scale = tensor_map.contains(module + ".weight_scale");
        s.has_global_scale = tensor_map.contains(module + ".weight_scale_2");
        // A packed NVFP4 weight still carries its on-disk [N, K/2] byte width
        // here; the logical K is what the group-size rule is about.
        s.K = (t.ndim == 2) ? (s.has_micro_scale ? 2 * t.shape[1] : t.shape[1]) : 0;
        slots.push_back(std::move(s));
    }
    const pol::Inventory inv = pol::classify(slots, cfg.nvfp4_exclude_modules);
    // Slots and ignore entries are two different populations and the line keeps
    // them apart: "1 ignored" next to a 170-entry list reads as "169 dropped".
    IMP_LOG_INFO("NVFP4 inventory: %d Linear modules quantized, %d ignored, %d unclassified, "
                 "%d missing global scale; quantization_config.ignore %d entries = %d on a Linear "
                 "slot, %d outside the Linear set (vision tower, conv1d, embeddings), %d with no "
                 "tensor in the map (MTP head, dropped shards)",
                 inv.quantized, inv.ignored, inv.unclassified, inv.missing_global_scale,
                 inv.ignore_entries, inv.ignore_on_linear_slot, inv.ignore_outside_linear_set,
                 inv.ignore_unmatched);
    return pol::refuses(inv, cfg.is_llm_compressor_nvfp4, why);
}

static bool gptq_projection_ok(TransformerLayer::GPTQWeight& gw, int group_size, std::string* why) {
    const bool dtypes_ok = gw.qweight.qtype == QType::INT32 && gw.qweight.ndim == 2 && gw.qzeros.data &&
                           gw.qzeros.qtype == QType::INT32 && gw.qzeros.ndim == 2 && gw.scales.data &&
                           gw.scales.qtype == QType::F16 && gw.scales.ndim == 2;
    if (!dtypes_ok) {
        *why = "needs qweight INT32 2-D, qzeros INT32 2-D, scales F16 2-D";
        return false;
    }
    gptq::Dims d;
    if (!gptq::check_shapes(gw.qweight.shape, gw.qzeros.shape, gw.scales.shape, group_size, &d, why))
        return false;
    gw.group_size = d.group_size;
    if (!gw.g_idx.data)
        return true;
    if (gw.g_idx.qtype != QType::INT32 || gw.g_idx.ndim != 1) {
        *why = "g_idx is not INT32 1-D";
        return false;
    }
    return gptq::check_g_idx(static_cast<const int32_t*>(gw.g_idx.data), gw.g_idx.shape[0], d, why);
}

// GPTQ (#2249): checks every projection and stamps bits/group_size/zero format for upload.
// Refuses unknown checkpoint formats, bits != 4, bad shapes, and a .qweight with no projection slot.
static bool gptq_refuses(Model& model, const std::unordered_map<std::string, Tensor>& tensor_map,
                         const std::string& model_dir) {
    HFConfigLoader::GPTQConfig c;
    if (!HFConfigLoader::load_gptq_config(model_dir, c))
        return false;
    const std::string detected = "bits=" + std::to_string(c.bits) +
                                 " group_size=" + std::to_string(c.group_size) +
                                 " desc_act=" + (c.desc_act ? "true" : "false") + " checkpoint_format=" +
                                 (c.checkpoint_format.empty() ? "unspecified" : c.checkpoint_format);
    gptq::ZeroFormat fmt;
    if (c.bits != 4 || !gptq::parse_zero_format(c.checkpoint_format, &fmt)) {
        IMP_LOG_ERROR(
            "GPTQ SafeTensors detected (%s): variant not supported. Only bits=4 with checkpoint_format "
            "gptq (v1, default) or gptq_v2 dequantizes (#2249).",
            detected.c_str());
        return true;
    }
    static constexpr const char* kProj[] = {"q_proj",    "k_proj",  "v_proj",   "o_proj",
                                            "gate_proj", "up_proj", "down_proj"};
    size_t n_proj = 0;
    for (size_t li = 0; li < model.layers_.size(); ++li) {
        auto& L = model.layers_[li];
        size_t pi = 0;
        for (auto* gw :
             {&L.gptq_q, &L.gptq_k, &L.gptq_v, &L.gptq_o, &L.gptq_gate, &L.gptq_up, &L.gptq_down}) {
            const char* proj = kProj[pi++];
            if (!gw->qweight.data)
                continue;
            std::string why;
            if (!gptq_projection_ok(*gw, c.group_size, &why)) {
                IMP_LOG_ERROR("GPTQ SafeTensors (%s) refused: layer %zu: %s", detected.c_str(), li,
                              why.c_str());
                return true;
            }
            // #2253: desc_act=true without g_idx would dequantize with sequential groups.
            if (c.desc_act && !gw->g_idx.data) {
                IMP_LOG_ERROR(
                    "GPTQ SafeTensors (%s) refused: layer %zu %s: desc_act=true but no g_idx tensor",
                    detected.c_str(), li, proj);
                return true;
            }
            gw->bits = 4;
            gw->desc_act = c.desc_act;
            gw->zero_offset = static_cast<int>(fmt);
            ++n_proj;
        }
    }
    size_t n_qweight = 0;
    for (const auto& kv : tensor_map)
        if (kv.first.size() > 8 && kv.first.ends_with(".qweight"))
            ++n_qweight;
    if (n_proj != n_qweight) {
        IMP_LOG_ERROR(
            "GPTQ SafeTensors (%s) refused: %zu .qweight tensors, %zu on a q/k/v/o/gate/up/down slot",
            detected.c_str(), n_qweight, n_proj);
        return true;
    }
    IMP_LOG_INFO("GPTQ 4-bit: %zu projections, %s, zero offset +%d, dequantized to FP16 at upload", n_proj,
                 detected.c_str(), static_cast<int>(fmt));
    return false;
}

// Gemma 4 proportional RoPE: global layers read the table as rope_freqs, the slot the GGUF
// path fills from rope_freqs.weight (64 rotated pairs of 256 at hd=512, #2519).
static void install_gemma4_rope_freqs(Model& model, const ModelConfig& cfg) {
    if (cfg.arch != ModelArch::GEMMA4 || cfg.rope_inv_freqs_global.empty())
        return;
    const size_t n = cfg.rope_inv_freqs_global.size();
    auto* host = static_cast<float*>(std::malloc(n * sizeof(float)));
    if (!host)
        throw std::bad_alloc();
    std::memcpy(host, cfg.rope_inv_freqs_global.data(), n * sizeof(float));
    model.host_owned_buffers_.push_back(host);
    int64_t shape[4] = {static_cast<int64_t>(n), 0, 0, 0};
    int n_global = 0;
    for (int i = 0; i < cfg.n_layers && i < static_cast<int>(cfg.swa_layers.size()); ++i) {
        if (!cfg.swa_layers[i]) {
            model.layers_[i].rope_freqs = Tensor(host, QType::F32, 1, shape, /*on_device=*/false);
            n_global++;
        }
    }
    IMP_LOG_INFO("Gemma 4: proportional RoPE table (%zu pairs) on %d global layers", n, n_global);
}

// ---- load_safetensors phases, in call order (the steps after the quant checks are in
//      safetensors_post_load.cpp) ----

// A directory is the checkpoint; a file is a single shard whose parent holds the side files.
static bool resolve_safetensors_path(const std::string& path, std::string& model_dir,
                                     std::string& single_file) {
    namespace fs = std::filesystem;
    if (fs::is_directory(path)) {
        model_dir = path;
    } else if (fs::is_regular_file(path)) {
        single_file = path;
        model_dir = fs::path(path).parent_path().string();
    } else {
        IMP_LOG_ERROR("Path does not exist: %s", path.c_str());
        return false;
    }
    return true;
}

// Decided once per checkpoint, before any shard is mapped, so all shards translate consistently.
struct ShardFlags {
    bool llm_compressor_format = false;
    bool keep_vision = false;
    std::unordered_map<std::string, Tensor>* mtp_collect = nullptr;
};

// single_file, else model.safetensors.index.json (sharded), else model.safetensors; true when mapped.
static bool map_checkpoint_shards(const std::string& single_file, const std::string& model_dir,
                                  const ShardFlags& fl, std::unordered_map<std::string, Tensor>& tensor_map,
                                  std::vector<ShardInfo>& shards) {
    imp::llm_compressor::TranslationCounters tcounters{};
    bool loaded = false;
    if (!single_file.empty()) {
        // Single file mode
        ShardInfo shard;
        loaded = load_shard(single_file, tensor_map, shard, fl.llm_compressor_format, fl.keep_vision,
                            tcounters, fl.mtp_collect);
        if (loaded)
            shards.push_back(shard);
    } else {
        // Directory mode: try sharded first, then single
        std::string index_path = model_dir + "/model.safetensors.index.json";
        if (std::filesystem::exists(index_path)) {
            loaded = load_sharded(model_dir, tensor_map, shards, fl.keep_vision, fl.mtp_collect);
        }
        if (!loaded) {
            std::string st_path = model_dir + "/model.safetensors";
            if (std::filesystem::exists(st_path)) {
                ShardInfo shard;
                loaded = load_shard(st_path, tensor_map, shard, fl.llm_compressor_format, fl.keep_vision,
                                    tcounters, fl.mtp_collect);
                if (loaded)
                    shards.push_back(shard);
            }
        }
    }

    // For the single-file paths (single_file mode or directory fallback to model.safetensors),
    // emit the summary here. The sharded path (load_sharded) emits its own summary internally
    // with its own counters — tcounters is only populated by the two load_shard calls above.
    if (fl.llm_compressor_format &&
        (tcounters.suffix_renames + tcounters.prefix_strips + tcounters.vision_skipped +
         tcounters.vision_kept + tcounters.mtp_skipped + tcounters.gemma4_extras + tcounters.passed_through) >
            0) {
        imp::llm_compressor::log_summary(tcounters);
    }
    return loaded;
}

// Sidecar variant: model_mtp.safetensors as a standalone shard; its mmap is returned in mtp_shard.
static std::optional<imp::MtpHead> load_mtp_sidecar(const std::string& mtp_path, size_t file_bytes,
                                                    ShardInfo& mtp_shard) {
    std::unordered_map<std::string, Tensor> mtp_tensor_map;
    // llm_compressor_format=false so translate_name() is NOT applied —
    // MTP tensor names need to stay literal for dispatch.
    imp::llm_compressor::TranslationCounters mtp_counters{};
    bool mtp_loaded = load_shard(mtp_path, mtp_tensor_map, mtp_shard,
                                 /*llm_compressor_format=*/false,
                                 /*keep_vision=*/false, mtp_counters);
    if (mtp_loaded)
        return dispatch_mtp_head(mtp_tensor_map, mtp_path, file_bytes);
    IMP_LOG_WARN("MTP head file %s present but failed to load", mtp_path.c_str());
    return std::nullopt;
}

// Embedded variant: llm-compressor checkpoints divert their mtp.* tensors into
// embedded_mtp_map during load_shard (translate_name SKIPs them); Model-Optimizer
// checkpoints keep them in the main tensor_map (weight_map skips them later) - harvest
// from there instead.
static std::optional<imp::MtpHead> load_mtp_embedded(
    const std::unordered_map<std::string, Tensor>& tensor_map,
    std::unordered_map<std::string, Tensor>& embedded_mtp_map, const std::string& path) {
    if (embedded_mtp_map.empty()) {
        for (const auto& kv : tensor_map) {
            if (!name_is_mtp_tensor(kv.first))
                continue;
            const bool prefixed = kv.first.starts_with("model.mtp.");
            embedded_mtp_map.emplace(prefixed ? kv.first.substr(6) : kv.first, kv.second);
        }
    }
    if (embedded_mtp_map.empty())
        return std::nullopt;
    size_t bytes = 0;
    for (const auto& kv : embedded_mtp_map)
        bytes += kv.second.nbytes();
    return dispatch_mtp_head(embedded_mtp_map, path + " (embedded mtp.*)", bytes);
}

// Detects + loads the MTP head (DeepSeek-V3-family, e.g. Qwen3.6): sidecar, else embedded mtp.*.
// Without load_mtp_head, mtp_available_unloaded marks a head this load did not take (#1537), so
// /health can report it instead of only the startup log.
static std::optional<imp::MtpHead> resolve_mtp_head(bool load_mtp_head, const std::string& model_dir,
                                                    const std::string& path,
                                                    const std::unordered_map<std::string, Tensor>& tensor_map,
                                                    std::unordered_map<std::string, Tensor>& embedded_mtp_map,
                                                    ShardInfo& mtp_shard, bool& mtp_available_unloaded) {
    if (load_mtp_head && !model_dir.empty()) {
        std::string mtp_path = model_dir + "/model_mtp.safetensors";
        std::error_code ec;
        auto sz = std::filesystem::file_size(mtp_path, ec);
        if (!ec && sz > 0)
            return load_mtp_sidecar(mtp_path, static_cast<size_t>(sz), mtp_shard);
        return load_mtp_embedded(tensor_map, embedded_mtp_map, path);
    }
    if (probe_mtp_head(model_dir)) {
        // The caller asked for no head and this checkpoint has one: say so once, since
        // speculative.mtp_k=auto declines the head outside a single-stream run, and an option
        // nobody is told about isn't a choice the operator gets to make. Costs a name scan, no bytes.
        IMP_LOG_INFO(
            "MTP head present in this checkpoint but not loaded. speculative.mtp_k=auto takes it "
            "on a single-stream run or a concurrent GDN-hybrid server with "
            "runtime.deterministic off; "
            "force it with --set speculative.mtp_k=2 --set speculative.ngram=false: measured "
            "+17-21 %% plain and +27-30 %% thinking single-stream decode on Qwen3.8-27B-NVFP4 "
            "(2026-08-27), in exchange for the head's VRAM (0.79 GiB there) and eager-equal "
            "greedy trajectories. See docs/LIMITATIONS.md");
        mtp_available_unloaded = true;
    }
    return std::nullopt;
}

// The Model owns every mapping: the first shard as mmap_base_, the MTP sidecar and the other
// shards in split_mmaps_ (freed by ~Model).
static std::unique_ptr<Model> new_model_owning_shards(const std::string& path, bool mtp_available_unloaded,
                                                      std::optional<imp::MtpHead>& mtp_local,
                                                      const ShardInfo& mtp_shard,
                                                      const std::vector<ShardInfo>& shards) {
    auto model = std::make_unique<Model>();
    model->mtp_head_available_unloaded_ = mtp_available_unloaded;
    model->source_path_ = path;
    if (mtp_local.has_value()) {
        model->mtp_ = std::make_unique<imp::MtpHead>(std::move(*mtp_local));
        // Retain MTP mmap so Tensor data pointers stay valid for the lifetime
        // of the Model. Cleaned up by Model destructor like other shard mmaps.
        if (mtp_shard.mmap_base != nullptr) {
            model->split_mmaps_.emplace_back(mtp_shard.mmap_base, mtp_shard.mmap_size);
        }
    }

    // Store mmap info for cleanup
    model->mmap_base_ = shards[0].mmap_base;
    model->mmap_size_ = shards[0].mmap_size;
    for (size_t i = 1; i < shards.size(); i++) {
        model->split_mmaps_.emplace_back(shards[i].mmap_base, shards[i].mmap_size);
    }
    return model;
}

// Steps 1-4: config.json, arch from weights, shape inference, arch defaults. True for an
// Inkling2-Loop checkpoint (its vocab tensors are taken here, its layers skip the weight map).
static bool resolve_safetensors_config(Model& model, const std::string& model_dir,
                                       std::unordered_map<std::string, Tensor>& tensor_map) {
    ModelConfig& cfg = model.config_;
    // 1. Try config.json (authoritative for all hyperparams)
    bool has_config = HFConfigLoader::load_config(model_dir, cfg, &model.vision_tower);
    model.inkling_dir = inkling_take_vocab(cfg, model_dir, tensor_map, model.tok_emb_, model.out_norm_,
                                           model.out_proj_);
    const bool inkling = !model.inkling_dir.empty();
    widen_mxfp8_pairs(tensor_map, model.host_owned_buffers_);
    model.widened_bytes_ +=
        convert_fp8_block_pairs(tensor_map, model.host_owned_buffers_).widened_extra_bytes;

    // 2. Detect architecture from weights if config.json didn't provide it
    if (!has_config || cfg.arch == ModelArch::GENERIC) {
        ModelArch detected = detect_arch_from_weights(tensor_map);
        if (cfg.arch == ModelArch::GENERIC && detected != ModelArch::GENERIC) {
            cfg.arch = detected;
        }
    }

    // 3. Infer remaining config from weight shapes (fills fields still at defaults)
    infer_config(cfg, tensor_map);

    // 4. Apply arch-specific defaults
    apply_arch_defaults(cfg);

    // SafeTensors stores Q/K in HF-native NeoX-style (rotate-half) RoPE: pairs (i, i+rope_dim/2).
    // The arch table defaults LLAMA/MISTRAL/MIXTRAL/LLAMA4 to interleaved because GGUF
    // pre-permutes Q/K so interleaved reproduces NeoX; that permutation is NOT applied to
    // SafeTensors weights, so the interleaved default scrambles positions (coherent but
    // prompt-blind output). Force NeoX on the SafeTensors path; rope_neox=true arches unaffected.
    if (safetensors_forces_neox_rope(cfg.arch))
        cfg.rope_neox = true;

    IMP_LOG_INFO("Architecture: %s", model_arch_name(cfg.arch));
    IMP_LOG_INFO("Config: layers=%d d_model=%d d_ff=%d heads=%d kv_heads=%d vocab=%d ctx=%d", cfg.n_layers,
                 cfg.d_model, cfg.d_ff, cfg.n_heads, cfg.n_kv_heads, cfg.vocab_size, cfg.max_seq_len);
    IMP_LOG_INFO(
        "RoPE: theta=%.0f freq_scale=%.4f head_dim=%d sliding_window=%d "
        "rope_theta_swa=%.0f rope_local_theta=%.0f rope_n_ctx_orig=%d",
        cfg.rope_theta, cfg.rope_freq_scale, cfg.head_dim, cfg.sliding_window, cfg.rope_theta_swa,
        cfg.rope_local_theta, cfg.rope_n_ctx_orig);
    if (cfg.n_experts > 0) {
        IMP_LOG_INFO("MoE: %d experts, %d active, expert_d_ff=%d", cfg.n_experts, cfg.n_experts_active,
                     cfg.expert_d_ff);
    }
    return inkling;
}

// Every number below came out of the file (config.json, or inferred from tensor names when
// absent), so it is checked before it sizes anything: num_hidden_layers alone reaches
// 18.9 TiB at INT_MAX.
static bool allocate_layers(Model& model) {
    const ModelConfig& cfg = model.config_;
    std::string dim_err;
    if (!validate_declared_dimensions(cfg, &dim_err)) {
        IMP_LOG_ERROR("SafeTensors: %s", dim_err.c_str());
        return false;
    }
    model.layers_.resize(cfg.n_layers);
    if (cfg.n_experts > 0) {
        for (auto& layer : model.layers_) {
            layer.expert_w_gate.resize(cfg.n_experts);
            layer.expert_w_up.resize(cfg.n_experts);
            layer.expert_w_down.resize(cfg.n_experts);
        }
    }
    return true;
}

// 6a. Qwen4Exp PLE: the layer's projections came through the weight map, its n-gram table
// (F8 shards + I64 hash buffers) is opened host-side. Missing table = unservable, refuse.
static bool open_ple_ngram_tables(Model& model, const std::string& model_dir) {
    for (size_t i = 0; i < model.layers_.size(); i++) {
        if (model.layers_[i].ple_key_proj.data == nullptr)
            continue;
        model.ngram_table_ = NGramTable::open(model_dir, static_cast<int>(i), model.config_.ple_eos_token_id);
        if (!model.ngram_table_) {
            IMP_LOG_ERROR("SafeTensors: layer %zu has PLE weights but no n-gram table; refusing to load", i);
            return false;
        }
    }
    return true;
}

// MXFP4: gpt-oss experts decode natively (transcoded MXFP4->NVFP4 at init, prefill on the grouped
// NVFP4 GEMM); other MXFP4 SafeTensors archs have no decode path yet and still need the GGUF
// conversion warning.
static void apply_mxfp4_config(ModelConfig& cfg, const std::string& model_dir) {
    HFConfigLoader::MxFP4Config mxfp4_cfg;
    if (!HFConfigLoader::load_mxfp4_config(model_dir, mxfp4_cfg))
        return;
    cfg.is_mxfp4_prequant = true;
    cfg.mxfp4_block_size = mxfp4_cfg.block_size;
    if (cfg.arch == ModelArch::GPT_OSS) {
        IMP_LOG_INFO(
            "MXFP4 SafeTensors (block_size=%d): gpt-oss experts will be "
            "transcoded MXFP4→NVFP4 at init (native decode).",
            cfg.mxfp4_block_size);
    } else {
        IMP_LOG_WARN(
            "MXFP4 SafeTensors detected (block_size=%d) — imp has no SafeTensors "
            "MXFP4 decode path for this architecture yet. Weights will load as "
            "their wire dtype and inference will likely be incorrect. Convert to "
            "GGUF for actual MXFP4 support.",
            cfg.mxfp4_block_size);
    }
}

// AWQ and NVFP4 declarations against the tensor inventory, then the author's KV-cache hint;
// false (logged) when the load is refused.
static bool apply_quant_declarations(Model& model, const std::unordered_map<std::string, Tensor>& tensor_map,
                                     const std::string& model_dir, bool inkling) {
    ModelConfig& cfg = model.config_;
    HFConfigLoader::NvFP4Config nvfp4_cfg;
    bool is_nvfp4 = load_nvfp4_config_unless(inkling, model_dir, nvfp4_cfg);
    if (awq_refuses(model, cfg, tensor_map, model_dir) || nvfp4_undeclared(tensor_map, is_nvfp4, model_dir))
        return false;
    if (is_nvfp4) {
        cfg.is_nvfp4_prequant = true;
        cfg.nvfp4_group_size = nvfp4_cfg.group_size;
        cfg.is_llm_compressor_nvfp4 = (nvfp4_cfg.format == HFConfigLoader::NvFP4Format::LLM_COMPRESSOR);
        cfg.nvfp4_exclude_modules = nvfp4_cfg.exclude_modules;
        cfg.nvfp4_attn_a16 = nvfp4_cfg.n_a16_attn_tensors > 0 && nvfp4_cfg.n_a4_attn_tensors == 0;
        std::string refusal;
        if (nvfp4_inventory_refuses(tensor_map, cfg, &refusal)) {
            IMP_LOG_ERROR("%s", refusal.c_str());
            return false;
        }
        IMP_LOG_INFO("NVFP4 pre-quantized: %zu scratch entries (group_size=%d)", model.nvfp4_scratch_.size(),
                     nvfp4_cfg.group_size);
    }
    // Any Modelopt quant_algo carries the KV hint, not only NVFP4 (Qwen3-8B-FP8 ran FP16 KV).
    cfg.kv_cache_quant_hint = nvfp4_cfg.kv_cache_quant_algo;
    if (!cfg.kv_cache_quant_hint.empty()) {
        IMP_LOG_INFO(
            "Model author declared kv_cache_quant_algo=%s; with kv_cache.dtype=auto "
            "(default) imp honors it for arch families verified safe for long-context "
            "FP8 KV, else keeps FP16. Force with --kv-fp8 or opt out with kv_cache.dtype=fp16.",
            cfg.kv_cache_quant_hint.c_str());
    }
    return true;
}

std::unique_ptr<Model> load_safetensors(const std::string& path, bool load_mtp_head) {
    std::string model_dir;
    std::string single_file;
    if (!resolve_safetensors_path(path, model_dir, single_file))
        return nullptr;

    std::unordered_map<std::string, Tensor> tensor_map;
    std::vector<ShardInfo> shards;

    // Detect format ONCE so all shards translate consistently.
    imp::HFConfigLoader::NvFP4Config probe_cfg;
    bool probe_ok = imp::HFConfigLoader::load_nvfp4_config(model_dir, probe_cfg);
    ShardFlags flags;
    flags.llm_compressor_format = probe_ok &&
                                  probe_cfg.format == imp::HFConfigLoader::NvFP4Format::LLM_COMPRESSOR;

    // Whether to keep model.visual.*. Decided here from config.json alone, since load_config()
    // runs only after shards are mapped and a dropped shard cannot be recovered later. A
    // checkpoint with no vision_config answers false and loads byte-for-byte as before.
    flags.keep_vision = imp::HFConfigLoader::probe_vision_tower(model_dir);

    // Try loading tensors. embedded_mtp_map collects `mtp.*` tensors that
    // dense Qwen3.6 checkpoints embed in the main shard (no sidecar); only
    // populated when the caller asked for the MTP head.
    std::unordered_map<std::string, Tensor> embedded_mtp_map;
    flags.mtp_collect = load_mtp_head ? &embedded_mtp_map : nullptr;
    const bool loaded = map_checkpoint_shards(single_file, model_dir, flags, tensor_map, shards);

    if (!loaded || tensor_map.empty()) {
        IMP_LOG_ERROR("Failed to load SafeTensors from %s", path.c_str());
        return nullptr;
    }

    IMP_LOG_INFO("Parsed %zu tensors from SafeTensors", tensor_map.size());

    // The MTP head is ~1.57 GiB BF16 (Qwen3.6) of dead VRAM unless MTP spec-decode is actually
    // enabled, hence gated on load_mtp_head; its mmap is retained via Model::split_mmaps_.
    ShardInfo mtp_shard{};
    bool mtp_available_unloaded = false;
    std::optional<imp::MtpHead> mtp_local = resolve_mtp_head(load_mtp_head, model_dir, path, tensor_map,
                                                             embedded_mtp_map, mtp_shard,
                                                             mtp_available_unloaded);

    auto model = new_model_owning_shards(path, mtp_available_unloaded, mtp_local, mtp_shard, shards);
    ModelConfig& cfg = model->config_;
    const bool inkling = resolve_safetensors_config(*model, model_dir, tensor_map);
    if (!allocate_layers(*model))
        return nullptr;

    // 5a. Gemma-4 audio tower: same shard map, own loader; the weight map skips its names.
    if (cfg.has_audio_config)
        model->audio_tower = load_gemma4_audio_from_checkpoint(model_dir, tensor_map);

    // 6. Assign tensors via WeightMap (after the arch whole-map rewrite, model/weight_map_arch.h)
    arch_prepare_tensor_map(cfg, tensor_map, model->host_owned_buffers_);
    WeightMap wmap(cfg.arch);
    if (!apply_weights_unless(inkling, wmap, *model, tensor_map))
        return nullptr;  // logged by apply_weights
    install_gemma4_rope_freqs(*model, cfg);
    if (!open_ple_ngram_tables(*model, model_dir) || !check_qwen4_declared(*model))
        return nullptr;

    // 6b. GPTQ: validate projections, stamp bits/group_size/zero format for upload_gptq_weight.
    if (gptq_refuses(*model, tensor_map, model_dir))
        return nullptr;

    // NVFP4: scale tensors were already routed into model->nvfp4_scratch_ by weight_map.cpp;
    // executor_pre_dequant.cpp Phase 0 promote() resolves them back onto the weight's sidecars,
    // no load-side linking needed here.
    apply_mxfp4_config(cfg, model_dir);
    if (!apply_quant_declarations(*model, tensor_map, model_dir, inkling))
        return nullptr;

    if (!finish_safetensors_load(*model, model_dir))
        return nullptr;

    IMP_LOG_INFO("SafeTensors model loaded successfully from %s", path.c_str());
    return model;
}

bool load_raw_safetensors_file(const std::string& path, std::unordered_map<std::string, Tensor>& tensors,
                               void*& mmap_base, size_t& mmap_size) {
    ShardInfo shard{};
    imp::llm_compressor::TranslationCounters counters{};
    if (!load_shard(path, tensors, shard, /*llm_compressor_format=*/false, /*keep_vision=*/false, counters))
        return false;
    mmap_base = shard.mmap_base;
    mmap_size = shard.mmap_size;
    return true;
}

}  // namespace imp
