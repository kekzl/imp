// STATUS: LEGACY/MAINTENANCE MODE. GGUF is supported for compatibility only; NVFP4+SafeTensors
// is the active dev surface. For GGUF bugs: ship the cleanup fix and move on, do not chase
// quality issues on community MXFP4 quants or require an external reference engine.

#include "model/gguf_loader.h"
#include "model/model_limits.h"
#include "model/gguf_loader_internal.h"
#include "core/fp_bits.h"
#include "model/loader_assign.h"
#include "model/model_arch.h"
#include "model/tensor_kind_matcher.h"
#include "model/tokenizer.h"
#include "quant/dequant_gpu.h"
#include "core/logging.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <utility>

namespace imp {

// Reportable family of a tensor name: first path segment with digit runs collapsed to N.
// Groups a dropped subtree into one line instead of hundreds; a name with no dot is its own family.
std::string gguf_name_family(const std::string& name) {
    const size_t dot = name.find('.');
    std::string head = (dot == std::string::npos) ? name : name.substr(0, dot);
    std::string out;
    bool in_digits = false;
    for (char c : head) {
        if (c >= '0' && c <= '9') {
            if (!in_digits)
                out += 'N';
            in_digits = true;
        } else {
            out += c;
            in_digits = false;
        }
    }
    return out.empty() ? std::string("(empty)") : out;
}

// Host half/bf16 <-> float helpers for the gpt-oss 2^-4 residual rescale live in
// core/fp_bits.h, the tree's single copy of them (see test_fp_bits.cpp).

// Format tables, BinaryReader/GGUFValue, metadata decoding, tensor-info parsing, and bounds
// checks live in gguf_parse.cpp. Tensor -> weight-slot assignment in gguf_tensor_assign.cpp.
// metadata -> ModelConfig in gguf_config.cpp, tokenizer.ggml.* -> Tokenizer in gguf_tokenizer.cpp.
// Shared declarations in gguf_loader_internal.h. This TU: top-level load orchestration only.

// ---- load_gguf phases, in call order ----

using GgufMmaps = std::vector<std::pair<void*, size_t>>;

// 1. Open and mmap the file
static bool gguf_map_file(const std::string& path, void*& mmap_base, size_t& file_size) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        IMP_LOG_ERROR("Failed to open GGUF file: %s", path.c_str());
        return false;
    }

    struct stat st {};
    if (fstat(fd, &st) != 0) {
        IMP_LOG_ERROR("Failed to stat GGUF file: %s", path.c_str());
        close(fd);
        return false;
    }
    file_size = static_cast<size_t>(st.st_size);

    mmap_base = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
    if (mmap_base == MAP_FAILED) {
        // Retry without MAP_POPULATE (some FS / mount-options reject it).
        mmap_base = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    }
    close(fd);

    if (mmap_base == MAP_FAILED) {
        IMP_LOG_ERROR("Failed to mmap GGUF file: %s (size=%zu)", path.c_str(), file_size);
        return false;
    }

    // Hint kernel: sequential read pattern + load pages now.
    madvise(mmap_base, file_size, MADV_WILLNEED);
    madvise(mmap_base, file_size, MADV_SEQUENTIAL);
    return true;
}

// 2.-4. Header, metadata KVs and tensor infos of the primary file; false (logged) on a bad magic or
// version or a truncation.
static bool gguf_parse_primary(BinaryReader& reader, const std::string& path,
                               std::unordered_map<std::string, GGUFValue>& metadata,
                               std::vector<GGUFTensorInfo>& tensor_infos) {
    uint32_t magic = reader.read_u32();
    if (magic != GGUF_MAGIC) {
        IMP_LOG_ERROR("Invalid GGUF magic: 0x%08x", magic);
        return false;
    }

    uint32_t version = reader.read_u32();
    if (version < 2 || version > 3) {
        IMP_LOG_ERROR("Unsupported GGUF version: %u (expected 2 or 3)", version);
        return false;
    }

    uint64_t tensor_count = reader.read_u64();
    uint64_t kv_count = reader.read_u64();

    if (reader.failed()) {
        IMP_LOG_ERROR("GGUF header truncated: %s", path.c_str());
        return false;
    }

    IMP_LOG_INFO("GGUF v%u: %lu tensors, %lu metadata KVs", version, (unsigned long)tensor_count,
                 (unsigned long)kv_count);

    // 3. Parse metadata key-value pairs
    // Clamp reserve to what the file could hold: each KV pair is >= 12 bytes (8-byte len prefix
    // + 4-byte type tag). Without this, kv_count=2^60 reserves petabytes before a read fails.
    metadata.reserve(std::min<uint64_t>(kv_count, reader.remaining() / 12));

    for (uint64_t i = 0; i < kv_count && !reader.failed(); i++) {
        std::string key = reader.read_string();
        auto vtype = static_cast<GGUFValueType>(reader.read_u32());
        GGUFValue value = read_gguf_value(reader, vtype);
        metadata.emplace(std::move(key), std::move(value));
    }

    if (reader.failed()) {
        IMP_LOG_ERROR("GGUF metadata truncated: %s", path.c_str());
        return false;
    }

    // 4. Parse tensor info entries
    // Clamp like the metadata reserve above: a tensor-info entry is at least
    // name-len(8) + n_dims(4) + type(4) + offset(8) = 24 bytes, so a corrupt
    // tensor_count cannot drive an unbounded allocation.
    tensor_infos.reserve(std::min<uint64_t>(tensor_count, reader.remaining() / 24));
    parse_tensor_infos(reader, tensor_count, tensor_infos);

    if (reader.failed()) {
        IMP_LOG_ERROR("GGUF tensor info truncated: %s", path.c_str());
        return false;
    }
    return true;
}

static size_t gguf_alignment(const std::unordered_map<std::string, GGUFValue>& metadata) {
    size_t alignment = GGUF_DEFAULT_ALIGNMENT;
    auto it_align = metadata.find("general.alignment");
    if (it_align != metadata.end()) {
        alignment = static_cast<size_t>(val_uint(it_align->second));
        if (alignment == 0)
            alignment = GGUF_DEFAULT_ALIGNMENT;
    }
    return alignment;
}

// Tensors [first, end) read from `base`; data_limit = bytes of mapped file available past the
// tensor-data section, used to bounds-check each tensor's [offset, offset+size) window.
static void set_tensor_data_window(std::vector<GGUFTensorInfo>& infos, size_t first, const uint8_t* base,
                                   size_t avail) {
    for (size_t ti = first; ti < infos.size(); ti++) {
        infos[ti].data_base = base;
        infos[ti].data_limit = avail;
    }
}

static void unmap_all(const GgufMmaps& maps) {
    for (const auto& [p, s] : maps)
        munmap(p, s);
}

// One extra shard: mapped (kept in extra_mmaps), header checked, metadata skipped, tensor infos
// appended with their data window. False (logged) on any failure.
static bool gguf_map_shard(const char* shard_path, int shard, size_t alignment,
                           std::vector<GGUFTensorInfo>& tensor_infos, GgufMmaps& extra_mmaps) {
    int sfd = open(shard_path, O_RDONLY);
    if (sfd < 0) {
        IMP_LOG_ERROR("Failed to open shard %d: %s", shard, shard_path);
        return false;
    }

    struct stat sst{};
    fstat(sfd, &sst);
    size_t shard_size = static_cast<size_t>(sst.st_size);
    void* shard_mmap = mmap(nullptr, shard_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, sfd, 0);
    if (shard_mmap == MAP_FAILED) {
        shard_mmap = mmap(nullptr, shard_size, PROT_READ, MAP_PRIVATE, sfd, 0);
    }
    close(sfd);

    if (shard_mmap == MAP_FAILED) {
        IMP_LOG_ERROR("Failed to mmap shard %d: %s", shard, shard_path);
        return false;
    }
    madvise(shard_mmap, shard_size, MADV_WILLNEED);
    madvise(shard_mmap, shard_size, MADV_SEQUENTIAL);
    extra_mmaps.emplace_back(shard_mmap, shard_size);

    // Parse shard header to get tensor infos
    auto* sdata = reinterpret_cast<const uint8_t*>(shard_mmap);
    BinaryReader sreader(std::span(sdata, shard_size));
    uint32_t smagic = sreader.read_u32();
    sreader.read_u32();  // sversion (unused)
    uint64_t stensor_count = sreader.read_u64();
    uint64_t skv_count = sreader.read_u64();

    if (smagic != GGUF_MAGIC || sreader.failed()) {
        IMP_LOG_ERROR("Invalid shard %d header", shard);
        return false;
    }

    // Skip shard metadata (we already have it from shard 0)
    for (uint64_t i = 0; i < skv_count && !sreader.failed(); i++) {
        sreader.read_string();
        auto vtype = static_cast<GGUFValueType>(sreader.read_u32());
        read_gguf_value(sreader, vtype);
    }

    // Truncated shard appends fewer than stensor_count entries; size() - stensor_count then
    // wraps (AUDIT_ARCH_2026 F1-11). Primary shard checks this; so does this one.
    parse_tensor_infos(sreader, stensor_count, tensor_infos);
    if (sreader.failed()) {
        IMP_LOG_ERROR("GGUF shard %d tensor info truncated: %s", shard, shard_path);
        return false;
    }

    // Compute shard tensor data start
    size_t salign = alignment;  // use same alignment as primary
    sreader.align(salign);
    size_t shard_data_start = sreader.pos();

    // Set data_base for this shard's tensors
    size_t shard_tensor_start = tensor_infos.size() - static_cast<size_t>(stensor_count);
    size_t shard_data_avail = (shard_data_start <= shard_size) ? shard_size - shard_data_start : 0;
    set_tensor_data_window(tensor_infos, shard_tensor_start, sdata + shard_data_start, shard_data_avail);

    IMP_LOG_INFO("  Shard %d: %lu tensors, %.1f MiB", shard, (unsigned long)stensor_count,
                 shard_size / (1024.0 * 1024.0));
    return true;
}

// 5b. Handle split GGUF files (multiple shards); false (logged, shard maps released) when one fails.
static bool gguf_map_split_shards(const std::string& path, int split_count, size_t alignment,
                                  std::vector<GGUFTensorInfo>& tensor_infos, GgufMmaps& extra_mmaps) {
    IMP_LOG_INFO("Split GGUF: %d shards", split_count);

    // Derive shard filenames: path ends with -00001-of-NNNNN.gguf
    // Replace the shard number for each additional shard
    const std::string& base_path = path;
    auto dash_pos = base_path.rfind("-00001-of-");
    if (dash_pos == std::string::npos) {
        // Try without the -00001 suffix (user passed the base name)
        IMP_LOG_WARN("Split GGUF: cannot derive shard paths from '%s'", path.c_str());
        return true;
    }
    for (int shard = 2; shard <= split_count; shard++) {
        char shard_path[4096];
        snprintf(shard_path, sizeof(shard_path), "%.*s-%05d-of-%05d.gguf", static_cast<int>(dash_pos),
                 base_path.c_str(), shard, split_count);
        if (!gguf_map_shard(shard_path, shard, alignment, tensor_infos, extra_mmaps)) {
            unmap_all(extra_mmaps);
            return false;
        }
    }
    return true;
}

// Tensor descriptor over the mmap'd bytes (supports split GGUF via per-tensor data_base).
static Tensor gguf_tensor_view(const GGUFTensorInfo& info) {
    auto* tensor_data = const_cast<void*>(static_cast<const void*>(info.data_base + info.offset));

    // GGUF stores dims as ne[0]=innermost. We reverse for shape[0]=outermost.
    int ndim = static_cast<int>(info.n_dims);
    int64_t shape[4] = {1, 1, 1, 1};
    for (int d = 0; d < ndim; d++) {
        shape[d] = info.dims[ndim - 1 - d];
    }

    Tensor t(tensor_data, gguf_type_to_qtype(info.type), ndim, shape, /*on_device=*/false);
    t.kind = match_tensor_kind(info.name);
    if (info.type == GgufWireType::MXFP4_V2) {
        t.mxfp4_layout_v2 = true;
    }
    return t;
}

struct GgufAssignCounts {
    int assigned = 0;
    int skipped = 0;
    // Skipped tensors grouped by name family so a dropped subtree is one greppable line instead
    // of hundreds of DEBUG lines. src/model/CLAUDE.md: "a skip reported only at DEBUG is not
    // reported." SafeTensors got its breakdown in #1929; this mirrors it for GGUF.
    std::map<std::string, int> skipped_families;
};

// Every tensor into its weight slot or the nextn head, then the head itself.
static GgufAssignCounts gguf_assign_tensors(Model& model, const std::vector<GGUFTensorInfo>& tensor_infos,
                                            const std::string& path) {
    GgufAssignCounts c;
    GgufNextnHead mtp;  // the first nextn block under MtpHead keys (Unsloth UD Qwen3.8)

    for (const auto& info : tensor_infos) {
        // Reject tensors whose [offset, offset+size) escapes the mapped file before forming a
        // pointer into it. A corrupt offset/dim-product overflow would otherwise yield a wild
        // pointer that weight_upload reads. Skip leaves the slot null; load fails via the
        // missing-weight path instead of faulting.
        if (!gguf_tensor_in_bounds(info)) {
            IMP_LOG_ERROR(
                "GGUF tensor '%s' out of bounds (offset=%lu, limit=%zu) — skipping; file is corrupt",
                info.name.c_str(), (unsigned long)info.offset, info.data_limit);
            c.skipped++;
            continue;
        }

        if (assign_or_collect_tensor(model, mtp, info.name, gguf_tensor_view(info), info.type)) {
            c.assigned++;
        } else {
            IMP_LOG_DEBUG("Unassigned tensor: %s [%s] shape=[%ld,%ld,%ld,%ld]", info.name.c_str(),
                          gguf_type_name(info.type), (long)info.dims[0], (long)info.dims[1],
                          (long)info.dims[2], (long)info.dims[3]);
            c.skipped_families[gguf_name_family(info.name)]++;
            c.skipped++;
        }
    }

    finish_nextn_head(model, mtp, path);
    return c;
}

// Split fused gate+up FFN (Phi-4/phi3): ffn_up contains gate||up concatenated
// Detected when: w_gate is null, w_up exists, and w_up.shape[0] == 2 * d_ff
static void gguf_split_fused_gate_up(Model& model) {
    const ModelConfig& cfg = model.config_;
    int fused_count = 0;
    for (int i = 0; i < cfg.n_layers; i++) {
        auto& ly = model.layers_[i];
        if (ly.w_gate.data == nullptr && ly.w_up.data != nullptr &&
            ly.w_up.shape[0] == static_cast<int64_t>(2) * cfg.d_ff) {
            int64_t d_model = ly.w_up.shape[1];
            int64_t d_ff = cfg.d_ff;
            size_t row_bytes = qtype_row_bytes(ly.w_up.qtype, d_model);

            uint8_t* base = static_cast<uint8_t*>(ly.w_up.data);
            int64_t half_shape[4] = {d_ff, d_model, 1, 1};

            ly.w_gate = Tensor(base, ly.w_up.qtype, 2, half_shape, ly.w_up.on_device);
            ly.w_gate.qtype = ly.w_up.qtype;
            ly.w_up = Tensor(base + (static_cast<size_t>(d_ff) * row_bytes), ly.w_up.qtype, 2, half_shape,
                             ly.w_up.on_device);
            // w_up_qtype unchanged
            fused_count++;
        }
    }
    if (fused_count > 0) {
        IMP_LOG_INFO("Split fused gate+up FFN in %d layers (d_ff=%d)", fused_count, cfg.d_ff);
    }
}

// vocab_size from token_embd, LM head tying, fused gate+up split, then the assignment summary.
static void gguf_finish_weights(Model& model, const GgufAssignCounts& c) {
    ModelConfig& cfg = model.config_;
    // Infer vocab_size from token_embd if not in metadata
    if (cfg.vocab_size == 0 && model.tok_emb_.data != nullptr) {
        cfg.vocab_size = static_cast<int>(model.tok_emb_.shape[0]);
        IMP_LOG_INFO("Inferred vocab_size=%d from token_embd.weight", cfg.vocab_size);
    }

    // Weight tying: if no output.weight, share token_embd
    if (model.out_proj_.data == nullptr && model.tok_emb_.data != nullptr) {
        model.out_proj_ = model.tok_emb_;
        model.out_proj_.qtype = model.tok_emb_.qtype;
        IMP_LOG_INFO("Weight tying: output projection shares token embedding");
    }

    if (cfg.d_ff > 0)
        gguf_split_fused_gate_up(model);

    IMP_LOG_INFO("Weights: %d assigned, %d skipped", c.assigned, c.skipped);
    if (!c.skipped_families.empty()) {
        std::string families;
        for (const auto& [fam, n] : c.skipped_families) {
            if (!families.empty())
                families += ", ";
            families += fam + " x" + std::to_string(n);
        }
        IMP_LOG_WARN(
            "  skipped, by name family: %s. These tensors are in the checkpoint and imp "
            "reads none of them.",
            families.c_str());
    }
}

struct GgufLayerCensus {
    int n_attn = 0, n_moe = 0, n_dense_ffn = 0, n_shared_exp = 0;
    int n_qk_norm = 0, n_ssm = 0, n_gdn = 0, n_remapped = 0;
    int n_empty = 0;
    int first_empty = -1;
};

// MoE layer with dense FFN tensors loaded alongside expert tensors: some GGUF converters output
// shared experts as ffn_gate/ffn_up/ffn_down; they move to the shared-expert slots.
static void remap_dense_ffn_to_shared(TransformerLayer& ly) {
    ly.w_gate_shared = ly.w_gate;
    ly.w_gate_shared.qtype = ly.w_gate.qtype;
    ly.w_up_shared = ly.w_up;
    ly.w_up_shared.qtype = ly.w_up.qtype;
    ly.w_down_shared = ly.w_down;
    ly.w_down_shared.qtype = ly.w_down.qtype;
    ly.w_gate = Tensor();
    ly.w_gate.qtype = QType::NONE;
    ly.w_up = Tensor();
    ly.w_up.qtype = QType::NONE;
    ly.w_down = Tensor();
    ly.w_down.qtype = QType::NONE;
}

static void census_layer(TransformerLayer& ly, int i, GgufLayerCensus& c) {
    bool has_moe = (ly.moe_gate.data != nullptr);
    bool has_dense = (ly.w_up.data != nullptr);
    bool has_shared = (ly.w_up_shared.data != nullptr);

    // A declared block must carry SOMETHING. Every architecture here
    // mixes attention, GDN and SSM blocks freely, so no single tensor
    // is universally required — but a block with none of them and no
    // FFN either cannot be executed (#1312). Before this check a
    // truncated download or an interrupted conversion produced a Model
    // reporting n_layers=N with every weight null and no diagnostic
    // beyond an unrelated tokenizer warning.
    if (ly.wq.data == nullptr && ly.gdn_gate.data == nullptr && ly.ssm_in.data == nullptr && !has_moe &&
        !has_dense && !has_shared) {
        if (c.first_empty < 0)
            c.first_empty = i;
        c.n_empty++;
    }

    if (ly.wq.data != nullptr)
        c.n_attn++;
    if (has_moe)
        c.n_moe++;
    if (ly.attn_q_norm.data != nullptr)
        c.n_qk_norm++;
    if (ly.ssm_in.data != nullptr)
        c.n_ssm++;
    if (ly.gdn_gate.data != nullptr)
        c.n_gdn++;

    if (has_moe && has_dense && !has_shared) {
        remap_dense_ffn_to_shared(ly);
        c.n_remapped++;
        has_shared = true;
    }

    if (has_shared)
        c.n_shared_exp++;
    if (has_dense && !has_moe)
        c.n_dense_ffn++;
}

// Gemma 4: verify MoE-specific norms and router scale loaded
static void log_gemma4_moe_norms(const Model& model) {
    const int n_layers = model.config_.n_layers;
    int n_pre2 = 0, n_post1 = 0, n_post2 = 0, n_gscale = 0, n_dscale = 0;
    for (int i = 0; i < n_layers; ++i) {
        if (model.layers_[i].ffn_pre_norm_2.data)
            n_pre2++;
        if (model.layers_[i].ffn_post_norm_1.data)
            n_post1++;
        if (model.layers_[i].ffn_post_norm_2.data)
            n_post2++;
        if (model.layers_[i].ffn_gate_inp_scale.data)
            n_gscale++;
        if (model.layers_[i].expert_down_scale.data)
            n_dscale++;
    }
    IMP_LOG_INFO(
        "Gemma 4 MoE norms: pre_ffw_norm_2=%d, post_ffw_norm_1=%d, "
        "post_ffw_norm_2=%d, gate_inp_scale=%d, down_exps_scale=%d (of %d layers)",
        n_pre2, n_post1, n_post2, n_gscale, n_dscale, n_layers);
}

// Shared-expert config from the first layer carrying one (config declared none).
static void infer_shared_expert_config(Model& model) {
    ModelConfig& cfg = model.config_;
    cfg.n_experts_shared = 1;
    for (int i = 0; i < cfg.n_layers; i++) {
        if (model.layers_[i].w_up_shared.data != nullptr) {
            cfg.expert_shared_d_ff = static_cast<int>(model.layers_[i].w_up_shared.shape[0]);
            break;
        }
    }
    IMP_LOG_INFO("Inferred shared expert config: n_shared=%d, shared_d_ff=%d", cfg.n_experts_shared,
                 cfg.expert_shared_d_ff);
}

// Warn about config/tensor mismatches
static void warn_census_mismatch(const ModelConfig& cfg, const GgufLayerCensus& c) {
    if (cfg.n_experts_shared > 0 && c.n_shared_exp == 0) {
        IMP_LOG_WARN(
            "Config declares %d shared expert(s) but no shared expert "
            "tensors found — GGUF may be incomplete",
            cfg.n_experts_shared);
    }

    if (cfg.n_experts > 0 && c.n_moe == 0) {
        IMP_LOG_WARN("Config declares %d experts but no MoE gate tensors found", cfg.n_experts);
    }

    if (c.n_moe > 0 && c.n_moe < cfg.n_layers && c.n_dense_ffn == 0 && c.n_ssm == 0) {
        IMP_LOG_WARN("Only %d/%d layers have MoE, remaining layers have no FFN", c.n_moe, cfg.n_layers);
    }
}

// 7b. Tensor validation and shared expert detection
//     Inspect actual loaded tensors to detect capabilities, remap shared
//     experts stored as regular FFN tensors, and warn about mismatches.
//     False (logged) when a declared layer carries no tensor at all.
static bool gguf_layer_census(Model& model) {
    ModelConfig& cfg = model.config_;
    GgufLayerCensus c;
    for (int i = 0; i < cfg.n_layers; i++)
        census_layer(model.layers_[i], i, c);

    IMP_LOG_INFO(
        "Layer census: %d attn, %d GDN, %d MoE, %d dense FFN, %d shared expert, "
        "%d QK-norm, %d SSM  (of %d layers)",
        c.n_attn, c.n_gdn, c.n_moe, c.n_dense_ffn, c.n_shared_exp, c.n_qk_norm, c.n_ssm, cfg.n_layers);

    if (c.n_empty > 0) {
        IMP_LOG_ERROR(
            "GGUF declares %d layers but %d of them carry no attention, GDN, SSM or FFN "
            "tensors at all (first: layer %d) — the file is incomplete or truncated",
            cfg.n_layers, c.n_empty, c.first_empty);
        return false;
    }

    if (c.n_remapped > 0) {
        IMP_LOG_INFO("Remapped %d layers: dense FFN tensors -> shared expert", c.n_remapped);
    }
    if (cfg.arch == ModelArch::GEMMA4)
        log_gemma4_moe_norms(model);

    // Qwen3.5: GGUF converter adds +1 to non-GDN norm weights.
    // imp's RMSNorm expects raw weights (w, not w+1). Subtract 1 back.
    // Qwen3.5: GGUF converter adds +1 to norm weights (same as Gemma).
    // imp's rmsnorm uses weight directly, which is correct since the +1 is
    // already baked into the stored weights. No adjustment needed.

    // Update config from actual tensor presence
    if (c.n_shared_exp > 0 && cfg.n_experts_shared == 0)
        infer_shared_expert_config(model);

    apply_gguf_rope_freq_factors(model);

    warn_census_mismatch(cfg, c);
    return true;
}

// x2^-4 helpers per dtype for gpt-oss residual contributors (Wo, o_bias, expert down bias).
// All scale in the float domain (gguf_*_to_float * 0.0625, back), correct across denormals.
// Q8_0: only the per-block fp16 d is scaled, int8 quants untouched. Writes into fresh
// host_owned_buffers_ (GGUF mmap is read-only).
static bool gpt_oss_scale_f32(Model& model, Tensor& t) {
    int64_t n = t.numel();
    float* dst = static_cast<float*>(std::malloc(sizeof(float) * n));
    if (!dst)
        return false;
    const float* src = static_cast<const float*>(t.data);
    for (int64_t i = 0; i < n; i++)
        dst[i] = src[i] * 0.0625f;
    model.host_owned_buffers_.push_back(dst);
    t.data = dst;
    return true;
}
static bool gpt_oss_scale_f16(Model& model, Tensor& t) {
    int64_t n = t.numel();
    uint16_t* dst = static_cast<uint16_t*>(std::malloc(sizeof(uint16_t) * n));
    if (!dst)
        return false;
    const uint16_t* src = static_cast<const uint16_t*>(t.data);
    for (int64_t i = 0; i < n; i++)
        dst[i] = float_to_half(half_to_float(src[i]) * 0.0625f);
    model.host_owned_buffers_.push_back(dst);
    t.data = dst;
    return true;
}
static bool gpt_oss_scale_bf16(Model& model, Tensor& t) {
    int64_t n = t.numel();
    uint16_t* dst = static_cast<uint16_t*>(std::malloc(sizeof(uint16_t) * n));
    if (!dst)
        return false;
    const uint16_t* src = static_cast<const uint16_t*>(t.data);
    for (int64_t i = 0; i < n; i++)
        dst[i] = float_to_bf16(bf16_to_float(src[i]) * 0.0625f);
    model.host_owned_buffers_.push_back(dst);
    t.data = dst;
    return true;
}
static bool gpt_oss_scale_q8_0(Model& model, Tensor& t) {
    int64_t n = t.numel();
    if (n % 32 != 0) {
        IMP_LOG_ERROR("gpt-oss GGUF rescale: Q8_0 numel %lld not 32-block-aligned", (long long)n);
        return false;
    }
    int64_t nblocks = n / 32;
    size_t bytes = static_cast<size_t>(nblocks) * 34;  // [fp16 d | 32 int8]
    uint8_t* dst = static_cast<uint8_t*>(std::malloc(bytes));
    if (!dst)
        return false;
    std::memcpy(dst, t.data, bytes);
    for (int64_t b = 0; b < nblocks; b++) {
        uint16_t* d = reinterpret_cast<uint16_t*>(dst + (static_cast<size_t>(b) * 34));
        *d = float_to_half(half_to_float(*d) * 0.0625f);
    }
    model.host_owned_buffers_.push_back(dst);
    t.data = dst;
    return true;
}
static bool gpt_oss_scale_any(Model& model, Tensor& t) {
    if (!t.data || t.on_device)
        return true;
    switch (t.qtype) {
        case QType::F32:
            return gpt_oss_scale_f32(model, t);
        case QType::F16:
            return gpt_oss_scale_f16(model, t);
        case QType::BF16:
            return gpt_oss_scale_bf16(model, t);
        case QType::Q8_0:
            return gpt_oss_scale_q8_0(model, t);
        default:
            IMP_LOG_ERROR("gpt-oss GGUF rescale: unsupported qtype %d", std::to_underlying(t.qtype));
            return false;
    }
}

// gpt-oss residual-stream 2^-4 rescale (#547): FP16 hidden overflows to inf/NaN without it.
// RMSNorm/lm_head are scale-invariant so scaling every residual contributor is exact.
// Handled elsewhere: embeddings (cfg.embed_scale), expert down weights (tensor_scales in
// pre_dequant_phase3_nvfp4_decode.cpp). Handled here into fresh host_owned_buffers_ (GGUF
// mmap is read-only): attention Wo + o_bias, expert down bias.
static bool gguf_rescale_gpt_oss(Model& model) {
    // gpt-oss's blk.N.post_attention_norm.weight is its PRE-FFN norm (llama convention routes
    // post_attention_layernorm to ffn_norm), not the Gemma-3 sandwich-norm slot post_attn_norm.
    // Move to ffn_norm; gpt-oss has no sandwich norm.
    for (auto& ly : model.layers_) {
        if (!ly.ffn_norm.data && ly.post_attn_norm.data) {
            ly.ffn_norm = ly.post_attn_norm;
            ly.post_attn_norm = Tensor();
        }
    }

    bool ok = true;
    for (auto& ly : model.layers_)
        ok = ok && gpt_oss_scale_any(model, ly.wo) && gpt_oss_scale_any(model, ly.o_bias) &&
             gpt_oss_scale_any(model, ly.expert_down_bias);
    if (!ok) {
        IMP_LOG_ERROR("gpt-oss GGUF: residual-stream rescale failed");
        return false;
    }
    IMP_LOG_INFO("gpt-oss GGUF: residual stream rescaled by 2^-4 (Wo + o_bias + expert down bias)");
    return true;
}

// ---- Main GGUF loader ----

std::unique_ptr<Model> load_gguf(const std::string& path) {
    void* mmap_base = nullptr;
    size_t file_size = 0;
    if (!gguf_map_file(path, mmap_base, file_size))
        return nullptr;

    auto data = reinterpret_cast<const uint8_t*>(mmap_base);
    BinaryReader reader(std::span(data, file_size));

    std::unordered_map<std::string, GGUFValue> metadata;
    std::vector<GGUFTensorInfo> tensor_infos;
    if (!gguf_parse_primary(reader, path, metadata, tensor_infos)) {
        munmap(mmap_base, file_size);
        return nullptr;
    }

    // 5. Compute tensor data start offset (aligned)
    const size_t alignment = gguf_alignment(metadata);
    reader.align(alignment);
    size_t tensor_data_start = reader.pos();

    IMP_LOG_DEBUG("Tensor data starts at offset %zu (alignment=%zu)", tensor_data_start, alignment);

    // Set data_base for primary shard tensors before we hand out a raw pointer.
    size_t primary_data_avail = (tensor_data_start <= file_size) ? file_size - tensor_data_start : 0;
    set_tensor_data_window(tensor_infos, 0, data + tensor_data_start, primary_data_avail);

    // 5b. Split GGUF: extra shard mmaps for cleanup (primary shard stored separately in model)
    auto it_split = metadata.find("split.count");
    int split_count = (it_split != metadata.end()) ? static_cast<int>(val_uint(it_split->second)) : 1;
    GgufMmaps extra_mmaps;
    if (split_count > 1 && !gguf_map_split_shards(path, split_count, alignment, tensor_infos, extra_mmaps)) {
        munmap(mmap_base, file_size);
        return nullptr;
    }

    // 6. Extract model config from metadata
    auto model = std::make_unique<Model>();
    model->source_path_ = path;
    model->mmap_base_ = mmap_base;
    model->mmap_size_ = file_size;
    model->split_mmaps_ = std::move(extra_mmaps);

    ModelConfig& cfg = model->config_;
    if (!gguf_read_config(cfg, metadata))
        return nullptr;

    // block_count and expert count are the file's claim about itself; both checked before
    // anything is sized from them.
    {
        std::string dim_err;
        if (!validate_declared_dimensions(cfg, &dim_err)) {
            IMP_LOG_ERROR("GGUF: %s", dim_err.c_str());
            return nullptr;
        }
    }
    model->layers_.resize(cfg.n_layers);

    if (cfg.n_experts > 0) {
        for (auto& layer : model->layers_) {
            layer.expert_w_gate.resize(cfg.n_experts);
            layer.expert_w_up.resize(cfg.n_experts);
            layer.expert_w_down.resize(cfg.n_experts);
        }
    }

    gguf_finish_weights(*model, gguf_assign_tensors(*model, tensor_infos, path));

    if (!gguf_layer_census(*model)) {
        munmap(mmap_base, file_size);
        return nullptr;
    }

    if (cfg.arch == ModelArch::GPT_OSS && !gguf_rescale_gpt_oss(*model))
        return nullptr;

    // 8. Extract tokenizer from GGUF metadata
    auto tokenizer = gguf_load_tokenizer(metadata);
    if (!tokenizer)
        return nullptr;
    model->set_tokenizer(std::move(tokenizer));

    IMP_LOG_INFO("GGUF model loaded successfully from %s", path.c_str());
    IMP_LOG_WARN("GGUF is legacy: it loads, new speedups go to SafeTensors (docs/DESIGN_DECISIONS.md)");
    return model;
}

}  // namespace imp
