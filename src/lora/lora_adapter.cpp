#include "lora/lora_adapter.h"
#include "memory/device_owned.h"
#include "core/logging.h"
#include "model/json_util.h"
#include "model/model_limits.h"
#include "core/fp_bits.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <climits>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <utility>

namespace imp {

bool lora_parse_key(const std::string& key, int* layer, LoraProj* proj, bool* is_A) {
    size_t lpos = key.find(".layers.");
    if (lpos == std::string::npos)
        return false;
    size_t num_start = lpos + 8;
    size_t num_end = key.find('.', num_start);
    if (num_end == std::string::npos)
        return false;
    *layer = parse_index(key.substr(num_start, num_end - num_start));

    // HF names, then Inkling2-Loop's model.llm.layers.{i}.attn.{wq_du, wk_dv, wv_dv, wo_ud}.
    struct {
        const char* needle;
        LoraProj p;
    } kMap[] = {
        {".self_attn.q_proj.", LoraProj::Q},
        {".self_attn.k_proj.", LoraProj::K},
        {".self_attn.v_proj.", LoraProj::V},
        {".self_attn.o_proj.", LoraProj::O},
        {".mlp.gate_proj.", LoraProj::GATE},
        {".mlp.up_proj.", LoraProj::UP},
        {".mlp.down_proj.", LoraProj::DOWN},
        {".attn.wq_du.", LoraProj::Q},
        {".attn.wk_dv.", LoraProj::K},
        {".attn.wv_dv.", LoraProj::V},
        {".attn.wo_ud.", LoraProj::O},
        {".linear_attn.in_proj_qkv.", LoraProj::GDN_QKV},
        {".linear_attn.in_proj_z.", LoraProj::GDN_Z},
        {".linear_attn.in_proj_b.", LoraProj::GDN_B},
        {".linear_attn.in_proj_a.", LoraProj::GDN_A},
        {".linear_attn.out_proj.", LoraProj::GDN_OUT},
    };
    bool found = false;
    for (const auto& m : kMap) {
        if (key.contains(m.needle)) {
            *proj = m.p;
            found = true;
            break;
        }
    }
    if (!found)
        return false;

    if (key.contains("lora_A")) {
        *is_A = true;
        return true;
    }
    if (key.contains("lora_B")) {
        *is_A = false;
        return true;
    }
    return false;
}

std::string lora_key_refusal(const std::string& key, const LoraTargets& t) {
    if (!t.strict || !key.contains("lora"))
        return {};
    int layer = -1;
    LoraProj proj{};
    bool is_A = false;
    if (!lora_parse_key(key, &layer, &proj, &is_A))
        return "tensor '" + key + "' adapts a module this forward does not (q/k/v/o only)";
    if ((t.mask & lora_proj_bit(proj)) == 0)
        return "tensor '" + key + "' adapts a projection this forward does not (q/k/v/o only)";
    return {};
}

namespace {

// Convert one host tensor (F32 / F16 / BF16 wire dtype) to an F16 device
// buffer. Empty on failure.
DeviceOwned<void> upload_f16(const uint8_t* src, size_t nbytes, const std::string& dtype, int64_t numel) {
    std::vector<uint16_t> h(numel);
    if (dtype == "F16") {
        if (nbytes != static_cast<size_t>(numel) * 2)
            return {};
        std::memcpy(h.data(), src, nbytes);
    } else if (dtype == "BF16") {
        if (nbytes != static_cast<size_t>(numel) * 2)
            return {};
        const uint16_t* bf = reinterpret_cast<const uint16_t*>(src);
        for (int64_t i = 0; i < numel; i++) {
            const __half_raw hf(__float2half(bf16_to_float(bf[i])));
            h[i] = hf.x;
        }
    } else if (dtype == "F32") {
        if (nbytes != static_cast<size_t>(numel) * 4)
            return {};
        const float* f = reinterpret_cast<const float*>(src);
        for (int64_t i = 0; i < numel; i++) {
            const __half_raw hf(__float2half(f[i]));
            h[i] = hf.x;
        }
    } else {
        return {};
    }
    DeviceOwned<void> owned = DeviceOwned<void>::allocate_plain(static_cast<size_t>(numel) * 2);
    void* dev = owned.get();
    if (!dev)
        return owned;
    // Pageable H2D may return before the DMA lands: drain it before a LoRA GEMM reads it (#2275).
    if (cudaMemcpy(dev, h.data(), static_cast<size_t>(numel) * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaStreamSynchronize(nullptr) != cudaSuccess)
        owned.reset();
    return owned;
}

}  // namespace

LoraAdapter::~LoraAdapter() {
    for (DeviceOwned<void>& b : device_allocs_)  // front to back, as the loop it replaces
        b.reset();
}

bool LoraAdapter::check_dims(const LoraDims& d, std::string* why) const {
    static constexpr const char* kProjName[] = {"q_proj",    "k_proj",    "v_proj",    "o_proj",
                                                "gate_proj", "up_proj",   "down_proj", "in_proj_qkv",
                                                "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"};
    static_assert(std::size(kProjName) == std::to_underlying(LoraProj::COUNT));
    for (size_t li = 0; li < layers_.size(); li++) {
        for (int pi = 0; pi < std::to_underlying(LoraProj::COUNT); pi++) {
            const LoraWeights& w = layers_[li].proj[pi];
            if (!w.A || !w.B)
                continue;
            int K = 0, N = 0;
            char buf[192];
            if (!lora_proj_expected(static_cast<LoraProj>(pi), d, &K, &N)) {
                std::snprintf(buf, sizeof(buf), "layer %zu %s: the base model has no such projection", li,
                              kProjName[pi]);
                *why = buf;
                return false;
            }
            if (w.K != K || w.N != N) {
                std::snprintf(buf, sizeof(buf),
                              "layer %zu %s: adapter is [K=%d, N=%d], the base model needs [K=%d, N=%d]", li,
                              kProjName[pi], w.K, w.N, K, N);
                *why = buf;
                return false;
            }
        }
    }
    return true;
}

namespace {

// adapter_config.json: r, lora_alpha, use_rslora; a missing file or key leaves the default.
void read_adapter_config(const std::string& cfg_path, int& cfg_r, float& alpha, bool& rslora) {
    namespace fs = std::filesystem;
    if (!cfg_path.empty() && fs::exists(cfg_path)) {
        std::ifstream f(cfg_path);
        std::string js((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        JsonParser p(js);
        JValue root = p.parse();
        if (p.ok() && root.type == JType::OBJECT) {
            jobj_opt_int(root, "r", cfg_r);
            jobj_opt_float(root, "lora_alpha", alpha);
            if (const JValue* v = jobj_find(root, "use_rslora"); v && v->type == JType::NUMBER)
                rslora = v->num_val != 0.0;
            log_unread_keys(cfg_path, "root", root);
        }
    }
}

std::string first_key_refusal(const JValue& header, const LoraTargets& t) {
    for (const auto& [key, tv] : header.obj)
        if (std::string why = lora_key_refusal(key, t); !why.empty())
            return why;
    return {};
}

// dtype, shape and data_offsets of one header entry into r.
std::vector<int64_t> read_tensor_fields(const JValue& tv, LoraTensorRef& r) {
    std::vector<int64_t> shape;
    for (auto& [tk, tvv] : tv.obj) {
        if (tk == "dtype")
            r.dtype = tvv.str_val;
        else if (tk == "shape" && tvv.type == JType::ARRAY)
            for (auto& d : tvv.arr)
                shape.push_back(d.as_int());
        else if (tk == "data_offsets" && tvv.type == JType::ARRAY && tvv.arr.size() == 2) {
            r.off0 = static_cast<uint64_t>(tvv.arr[0].num_val);
            r.off1 = static_cast<uint64_t>(tvv.arr[1].num_val);
        }
    }
    return shape;
}

// One entry: 2-D, range inside the payload, dims in int32, dtype x shape == declared bytes.
std::string tensor_ref_refusal(const std::string& key, const JValue& tv, uint64_t payload_bytes,
                               LoraTensorRef& r) {
    const std::vector<int64_t> shape = read_tensor_fields(tv, r);
    if (shape.size() != 2 || r.off1 <= r.off0 || r.off1 > payload_bytes)
        return "tensor '" + key + "' bad shape/offsets";
    // Dims arrive as JSON doubles narrowed to int64 (#1605 class): sign, ceiling and product
    // are checked before anything is sized from them (AUDIT F1-6).
    if (shape[0] <= 0 || shape[1] <= 0 || shape[0] > INT32_MAX || shape[1] > INT32_MAX ||
        shape[0] > INT64_MAX / shape[1])
        return "tensor '" + key + "' dims [" + std::to_string(shape[0]) + ", " + std::to_string(shape[1]) +
               "] out of range";
    r.rows = shape[0];
    r.cols = shape[1];
    const uint64_t elem = (r.dtype == "F32") ? 4 : (r.dtype == "F16" || r.dtype == "BF16") ? 2 : 0;
    if (elem == 0 || r.off1 - r.off0 != static_cast<uint64_t>(r.rows * r.cols) * elem)
        return "tensor '" + key + "' payload " + std::to_string(r.off1 - r.off0) +
               " bytes does not match shape [" + std::to_string(r.rows) + ", " + std::to_string(r.cols) +
               "] " + r.dtype;
    return {};
}

}  // namespace

std::string lora_plan_tensors(const std::string& header_json, uint64_t payload_bytes, int n_layers,
                              const LoraTargets& t, std::vector<LoraTensorRef>* out) {
    out->clear();
    JsonParser p(header_json);
    JValue root = p.parse();
    if (!p.ok() || root.type != JType::OBJECT)
        return "safetensors header JSON parse failed";
    // A strict forward refuses the whole adapter, not the tensors it would skip.
    if (std::string why = first_key_refusal(root, t); !why.empty())
        return why;

    uint64_t declared = 0;
    for (auto& [key, tv] : root.obj) {
        if (key == "__metadata__" || tv.type != JType::OBJECT)
            continue;
        LoraTensorRef r;
        if (!lora_parse_key(key, &r.layer, &r.proj, &r.is_A)) {
            if (key.contains("lora"))
                IMP_LOG_WARN(
                    "LoRA: unsupported tensor '%s' skipped (per-layer q/k/v/o/gate/up/down, GDN "
                    "in_proj_*/out_proj)",
                    key.c_str());
            continue;
        }
        if (r.layer < 0)
            return "tensor '" + key + "' has a malformed layer index";
        if (r.layer >= n_layers)
            return "tensor '" + key + "' layer out of range (n_layers=" + std::to_string(n_layers) + ")";
        if (std::string why = tensor_ref_refusal(key, tv, payload_bytes, r); !why.empty())
            return why;
        // Each range is inside the payload; together they may not exceed it either (overlap = re-reads).
        declared += r.off1 - r.off0;
        if (declared > payload_bytes)
            return "tensors declare " + std::to_string(declared) + " bytes, the payload holds " +
                   std::to_string(payload_bytes);
        r.key = key;
        out->push_back(std::move(r));
    }
    if (out->empty())
        return "no usable lora_A/lora_B pairs (keys ...layers.N.<proj>.lora_{A,B}.weight)";
    return {};
}

bool LoraAdapter::load(const std::string& path, int n_layers) {
    namespace fs = std::filesystem;
    std::string st_path = path;
    std::string cfg_path;
    if (fs::is_directory(path)) {
        st_path = path + "/adapter_model.safetensors";
        cfg_path = path + "/adapter_config.json";
    }
    if (!fs::exists(st_path)) {
        IMP_LOG_ERROR("LoRA: %s not found", st_path.c_str());
        return false;
    }

    int cfg_r = 0;
    float alpha = 0.0f;
    bool rslora = false;
    read_adapter_config(cfg_path, cfg_r, alpha, rslora);

    // ---- adapter_model.safetensors ----
    std::ifstream f(st_path, std::ios::binary);
    f.seekg(0, std::ios::end);
    uint64_t fsize = static_cast<uint64_t>(f.tellg());
    f.seekg(0);
    if (fsize < 8) {
        IMP_LOG_ERROR("LoRA: %s too small", st_path.c_str());
        return false;
    }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (hdr_len == 0 || hdr_len > 64ull * 1024 * 1024 || 8 + hdr_len > fsize) {
        IMP_LOG_ERROR("LoRA: bad safetensors header size %llu", (unsigned long long)hdr_len);
        return false;
    }
    std::string hdr(hdr_len, '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));

    std::vector<LoraTensorRef> plan;
    if (const std::string why = lora_plan_tensors(hdr, fsize - 8 - hdr_len, n_layers, targets_, &plan);
        !why.empty()) {
        IMP_LOG_ERROR("LoRA: %s refused: %s", st_path.c_str(), why.c_str());
        return false;
    }
    layers_.assign(static_cast<size_t>(n_layers), {});
    payload_bytes_read_ = 0;

    std::vector<uint8_t> buf;
    for (const LoraTensorRef& t : plan) {
        // Only the declared range of a planned tensor is read (S-4), never the whole payload.
        buf.resize(t.off1 - t.off0);
        f.seekg(static_cast<std::streamoff>(8 + hdr_len + t.off0));
        if (!f.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
            IMP_LOG_ERROR("LoRA: tensor '%s' short read", t.key.c_str());
            return false;
        }
        payload_bytes_read_ += buf.size();
        DeviceOwned<void> owned = upload_f16(buf.data(), buf.size(), t.dtype, t.rows * t.cols);
        void* dev = owned.get();
        if (!dev) {
            IMP_LOG_ERROR("LoRA: tensor '%s' upload failed (dtype=%s)", t.key.c_str(), t.dtype.c_str());
            return false;
        }
        device_allocs_.push_back(std::move(owned));

        LoraWeights& w = layers_[t.layer].proj[std::to_underlying(t.proj)];
        // A is [r, K], B is [N, r]: the rank is declared twice and has to agree
        // whichever tensor the file lists first.
        const int r_here = static_cast<int>(t.is_A ? t.rows : t.cols);
        if (w.r != 0 && w.r != r_here) {
            IMP_LOG_ERROR("LoRA: tensor '%s' rank %d disagrees with its pair (%d)", t.key.c_str(), r_here,
                          w.r);
            return false;
        }
        w.r = r_here;
        if (t.is_A) {
            w.A = dev;
            w.K = static_cast<int>(t.cols);
        } else {
            w.B = dev;
            w.N = static_cast<int>(t.rows);
        }
        n_tensors_++;
    }

    // Validate pairs + collect max rank.
    for (size_t li = 0; li < layers_.size(); li++) {
        for (int pi = 0; pi < std::to_underlying(LoraProj::COUNT); pi++) {
            LoraWeights& w = layers_[li].proj[pi];
            if ((w.A == nullptr) != (w.B == nullptr)) {
                IMP_LOG_ERROR("LoRA: layer %zu proj %d has unpaired A/B", li, pi);
                return false;
            }
            if (w.A)
                max_rank_ = std::max(max_rank_, w.r);
        }
    }
    if (n_tensors_ == 0) {
        IMP_LOG_ERROR("LoRA: no usable lora_A/lora_B pairs in %s", st_path.c_str());
        return false;
    }

    int r_eff = (cfg_r > 0) ? cfg_r : max_rank_;
    if (alpha > 0.0f && r_eff > 0)
        scale_ = rslora ? (alpha / std::sqrt(static_cast<float>(r_eff)))
                        : (alpha / static_cast<float>(r_eff));
    else
        scale_ = 1.0f;

    IMP_LOG_INFO("LoRA: loaded %d tensors from %s (r=%d, alpha=%.1f%s, scale=%.4f, max_rank=%d)",
                 n_tensors_, st_path.c_str(), r_eff, alpha, rslora ? ", rslora" : "", scale_, max_rank_);
    return true;
}

void LoraAdapter::init_empty(int n_layers, std::string name) {
    layers_.assign(static_cast<size_t>(n_layers), {});
    scale_ = 1.0f;
    name_ = std::move(name);
}

void LoraAdapter::view_reset(int n_layers) {
    layers_.assign(static_cast<size_t>(std::max(n_layers, 0)), {});
    device_allocs_.clear();
    scale_ = 1.0f;
    max_rank_ = 0;
    n_tensors_ = 0;
    name_ = "mixed";
}

void LoraAdapter::view_set(int layer, LoraProj p, const LoraWeights& w) {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()) || w.A == nullptr || w.B == nullptr)
        return;
    LoraWeights& slot = layers_[static_cast<size_t>(layer)].proj[std::to_underlying(p)];
    if (slot.A == nullptr)
        n_tensors_ += 2;
    if (slot.A == nullptr || w.r > slot.r)
        slot = w;  // K and N agree across adapters (check_dims); r only feeds max_rank
    max_rank_ = std::max(max_rank_, w.r);
}

bool LoraAdapter::add_f32(int layer, LoraProj p, const float* A, const float* B, int r, int K, int N) {
    if (layer < 0 || layer >= static_cast<int>(layers_.size()) || r <= 0 || K <= 0 || N <= 0)
        return false;
    const int64_t na = static_cast<int64_t>(r) * K, nb = static_cast<int64_t>(N) * r;
    DeviceOwned<void> da = upload_f16(reinterpret_cast<const uint8_t*>(A), static_cast<size_t>(na) * 4, "F32",
                                      na);
    DeviceOwned<void> db = upload_f16(reinterpret_cast<const uint8_t*>(B), static_cast<size_t>(nb) * 4, "F32",
                                      nb);
    if (!da || !db)
        return false;
    LoraWeights& w = layers_[static_cast<size_t>(layer)].proj[std::to_underlying(p)];
    w = LoraWeights{da.get(), db.get(), r, K, N};
    device_allocs_.push_back(std::move(da));
    device_allocs_.push_back(std::move(db));
    n_tensors_ += 2;
    max_rank_ = std::max(max_rank_, r);
    return true;
}

}  // namespace imp
