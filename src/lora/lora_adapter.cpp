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
            for (auto& [k, v] : root.obj) {
                if (k == "r" && v.type == JType::NUMBER)
                    cfg_r = static_cast<int>(v.num_val);
                else if (k == "lora_alpha" && v.type == JType::NUMBER)
                    alpha = static_cast<float>(v.num_val);
                else if (k == "use_rslora" && v.type == JType::NUMBER)
                    rslora = v.num_val != 0.0;
            }
        }
    }
}

std::string first_key_refusal(const JValue& header, const LoraTargets& t) {
    for (const auto& [key, tv] : header.obj)
        if (std::string why = lora_key_refusal(key, t); !why.empty())
            return why;
    return {};
}

}  // namespace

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
    std::vector<uint8_t> data(fsize - 8 - hdr_len);
    f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));

    JsonParser p(hdr);
    JValue root = p.parse();
    if (!p.ok() || root.type != JType::OBJECT) {
        IMP_LOG_ERROR("LoRA: safetensors header JSON parse failed");
        return false;
    }

    // Before any upload: a strict forward refuses the whole adapter, not the tensors it would skip.
    if (const std::string why = first_key_refusal(root, targets_); !why.empty()) {
        IMP_LOG_ERROR("LoRA: %s refused: %s", st_path.c_str(), why.c_str());
        return false;
    }
    layers_.assign(static_cast<size_t>(n_layers), {});

    for (auto& [key, tv] : root.obj) {
        if (key == "__metadata__" || tv.type != JType::OBJECT)
            continue;
        int layer = -1;
        LoraProj proj{};
        bool is_A = false;
        if (!lora_parse_key(key, &layer, &proj, &is_A)) {
            if (key.contains("lora"))
                IMP_LOG_WARN(
                    "LoRA: unsupported tensor '%s' skipped (per-layer q/k/v/o/gate/up/down, GDN "
                    "in_proj_*/out_proj)",
                    key.c_str());
            continue;
        }
        if (layer < 0) {
            IMP_LOG_ERROR("LoRA: tensor '%s' has a malformed layer index", key.c_str());
            return false;
        }
        if (layer >= n_layers) {
            IMP_LOG_ERROR("LoRA: tensor '%s' layer out of range (n_layers=%d)", key.c_str(), n_layers);
            return false;
        }

        std::string dtype;
        std::vector<int64_t> shape;
        uint64_t off0 = 0, off1 = 0;
        for (auto& [tk, tvv] : tv.obj) {
            if (tk == "dtype")
                dtype = tvv.str_val;
            else if (tk == "shape" && tvv.type == JType::ARRAY)
                for (auto& d : tvv.arr)
                    shape.push_back(d.as_int());
            else if (tk == "data_offsets" && tvv.type == JType::ARRAY && tvv.arr.size() == 2) {
                off0 = static_cast<uint64_t>(tvv.arr[0].num_val);
                off1 = static_cast<uint64_t>(tvv.arr[1].num_val);
            }
        }
        if (shape.size() != 2 || off1 <= off0 || off1 > data.size()) {
            IMP_LOG_ERROR("LoRA: tensor '%s' bad shape/offsets", key.c_str());
            return false;
        }
        // Dims arrive as JSON doubles narrowed to int64 (#1605 class): sign, ceiling and product
        // are checked before anything is sized from them, and the payload must match the shape
        // before the host copy is allocated (AUDIT F1-6).
        if (shape[0] <= 0 || shape[1] <= 0 || shape[0] > INT32_MAX || shape[1] > INT32_MAX ||
            shape[0] > INT64_MAX / shape[1]) {
            IMP_LOG_ERROR("LoRA: tensor '%s' dims [%lld, %lld] out of range", key.c_str(),
                          static_cast<long long>(shape[0]), static_cast<long long>(shape[1]));
            return false;
        }
        const int64_t numel = shape[0] * shape[1];
        const uint64_t elem = (dtype == "F32") ? 4 : (dtype == "F16" || dtype == "BF16") ? 2 : 0;
        if (elem == 0 || off1 - off0 != static_cast<uint64_t>(numel) * elem) {
            IMP_LOG_ERROR("LoRA: tensor '%s' payload %llu bytes does not match shape [%lld, %lld] %s",
                          key.c_str(), static_cast<unsigned long long>(off1 - off0),
                          static_cast<long long>(shape[0]), static_cast<long long>(shape[1]), dtype.c_str());
            return false;
        }
        DeviceOwned<void> owned = upload_f16(data.data() + off0, off1 - off0, dtype, numel);
        void* dev = owned.get();
        if (!dev) {
            IMP_LOG_ERROR("LoRA: tensor '%s' upload failed (dtype=%s)", key.c_str(), dtype.c_str());
            return false;
        }
        device_allocs_.push_back(std::move(owned));

        LoraWeights& w = layers_[layer].proj[std::to_underlying(proj)];
        // A is [r, K], B is [N, r]: the rank is declared twice and has to agree
        // whichever tensor the file lists first.
        const int r_here = static_cast<int>(is_A ? shape[0] : shape[1]);
        if (w.r != 0 && w.r != r_here) {
            IMP_LOG_ERROR("LoRA: tensor '%s' rank %d disagrees with its pair (%d)", key.c_str(), r_here, w.r);
            return false;
        }
        w.r = r_here;
        if (is_A) {
            w.A = dev;
            w.K = static_cast<int>(shape[1]);
        } else {
            w.B = dev;
            w.N = static_cast<int>(shape[0]);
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
