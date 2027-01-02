// NVFP4 DFlash2 weights (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant, W4A16): copied as stored, every
// projection one gemm_nvfp4_smallm launch per <= 32 rows. The target's NVFP4 embedding rows decode on the
// host.

#include "runtime/dspark_drafter_impl.h"

#include "model/host_embedding.h"  // nvfp4_row_to_float
#include "quant/nvfp4_gemm.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace imp {

namespace {

constexpr int kGroup = 16;                        // micro-block columns per scale
constexpr int kRowsMax = 32;                      // rows of one small-M launch
constexpr int kNMultiple = 32, kKMultiple = 128;  // gemm_nvfp4_smallm_multi shapes

const RawTensor* find(const std::map<std::string, const RawTensor*>& by_name, const std::string& name,
                      const char* dtype, int64_t numel) {
    const auto it = by_name.find(name);
    return it != by_name.end() && it->second->dtype == dtype && it->second->numel() == numel ? it->second
                                                                                             : nullptr;
}

}  // namespace

bool DSparkDrafter::Impl::is_nvfp4(const std::map<std::string, const RawTensor*>& by_name) {
    const auto it = by_name.find("layers.0.self_attn.q_proj.weight");
    return it != by_name.end() && it->second->dtype == "U8";
}

DSparkDrafter::Impl::HostNv4 DSparkDrafter::Impl::host_nvfp4(
    const std::map<std::string, const RawTensor*>& by_name, const std::string& name, int64_t rows,
    int64_t k) {
    const RawTensor* w = find(by_name, name, "U8", rows * (k / 2));
    const RawTensor* s = find(by_name, name + "_scale", "F8_E4M3", rows * (k / kGroup));
    const RawTensor* g = find(by_name, name + "_scale_2", "F32", 1);
    if (!w || !s || !g || k % kGroup != 0)
        return {};
    HostNv4 m{static_cast<const uint8_t*>(w->data), static_cast<const uint8_t*>(s->data), 1.0f};
    std::memcpy(&m.scale, g->data, sizeof(float));
    return m;
}

NvFP4QuantResult DSparkDrafter::Impl::upload_nvfp4(const std::map<std::string, const RawTensor*>& by_name,
                                                   const std::string& name, int64_t rows, int64_t k) {
    const HostNv4 src = host_nvfp4(by_name, name, rows, k);
    if (!src.w || rows % kNMultiple != 0 || k % kKMultiple != 0)
        return {};
    const size_t wb = static_cast<size_t>(rows) * (k / 2), sb = static_cast<size_t>(rows) * (k / kGroup);
    NvFP4QuantResult m;
    m.packed_data = dev<uint8_t>(wb);
    m.micro_scales = dev<uint8_t>(sb);
    m.tensor_scale = src.scale;
    m.N = rows;
    m.K = k;
    if (!m.packed_data || !m.micro_scales ||
        cudaMemcpyAsync(m.packed_data, src.w, wb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(m.micro_scales, src.s, sb, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess)
        return {};
    return m;
}

std::string DSparkDrafter::Impl::upload_layers_nvfp4(const std::map<std::string, const RawTensor*>& by_name) {
    const int64_t dd = d, qd = static_cast<int64_t>(nh) * kDsparkHeadDim, kvd = kv_dim();
    nv_fc = upload_nvfp4(by_name, "fc.weight", dd, static_cast<int64_t>(layer_ids.size()) * dd);
    if (nv_head.packed_data == nullptr)  // no resident target head to share
        nv_head = upload_nvfp4(by_name, "lm_head.weight", vocab, dd);
    if (!nv_fc.packed_data || !nv_head.packed_data || nv_head.N != vocab || nv_head.K != dd)
        return "fc / lm_head missing, not NVFP4, or mis-shaped";
    nv.resize(static_cast<size_t>(n_layers));
    for (int l = 0; l < n_layers; ++l) {
        NvLayer& L = nv[static_cast<size_t>(l)];
        const std::string pre = "layers." + std::to_string(l) + ".";
        struct Spec {
            NvFP4QuantResult* q;
            const char* name;
            int64_t rows, k;
        };
        const std::array<Spec, 7> specs = {{{&L.q, "self_attn.q_proj", qd, dd},
                                            {&L.k, "self_attn.k_proj", kvd, dd},
                                            {&L.v, "self_attn.v_proj", kvd, dd},
                                            {&L.o, "self_attn.o_proj", dd, qd},
                                            {&L.gate, "mlp.gate_proj", ff, dd},
                                            {&L.up, "mlp.up_proj", ff, dd},
                                            {&L.down, "mlp.down_proj", dd, ff}}};
        for (const Spec& spec : specs) {
            *spec.q = upload_nvfp4(by_name, pre + spec.name + ".weight", spec.rows, spec.k);
            if (!spec.q->packed_data)
                return pre + spec.name + ": not a complete NVFP4 matrix, mis-shaped, or out of VRAM";
        }
    }
    const size_t ws = std::max({gemm_nvfp4_smallm_multi_workspace_bytes(2 * ff),
                                gemm_nvfp4_smallm_multi_workspace_bytes(static_cast<int>(qd + (2 * kvd))),
                                gemm_nvfp4_smallm_multi_workspace_bytes(d),
                                gemm_nvfp4_smallm_workspace_bytes(vocab)});
    nv_ws = dev<char>(ws);
    return nv_ws ? "" : "NVFP4 workspace allocation failed";
}

void DSparkDrafter::Impl::nv_check(bool served, const char* what) {
    if (!served)
        IMP_LOG_ERROR("dspark: NVFP4 %s refused", what);
}

void DSparkDrafter::Impl::nv_out32(const NvFP4QuantResult& w, const half* x, float* y, int rows,
                                   cudaStream_t st_) const {
    const int n = static_cast<int>(w.N), k = static_cast<int>(w.K);
    for (int r = 0; r < rows; r += kRowsMax)
        nv_check(gemm_nvfp4_smallm_f32(w, x + (static_cast<size_t>(r) * k), y + (static_cast<size_t>(r) * n),
                                       std::min(kRowsMax, rows - r), n, k, nv_ws, st_),
                 "FP32-output projection");
}

void DSparkDrafter::Impl::nv_kv(size_t l, const half* x, half* k, half* v, int rows, cudaStream_t st_) const {
    const NvLayer& L = nv[l];
    const int kvd = kv_dim();
    for (int r = 0; r < rows; r += kRowsMax) {
        const SmallMV2Sibling sib[2] = {{&L.k, k + (static_cast<size_t>(r) * kvd), kvd},
                                        {&L.v, v + (static_cast<size_t>(r) * kvd), kvd}};
        nv_check(gemm_nvfp4_smallm_multi(sib, 2, x + (static_cast<size_t>(r) * d),
                                         std::min(kRowsMax, rows - r), d, nv_ws, st_),
                 "k | v projection");
    }
}

void DSparkDrafter::Impl::nv_qkv(size_t l, const half* x, cudaStream_t st_) const {
    const NvLayer& L = nv[l];
    const int rows = run_rows(), kvd = kv_dim(), qd = static_cast<int>(L.q.N);
    for (int r = 0; r < rows; r += kRowsMax) {
        const auto at = static_cast<size_t>(r);
        const SmallMV2Sibling sib[3] = {{&L.q, q + (at * qd), qd},
                                        {&L.k, kb + (at * kvd), kvd},
                                        {&L.v, vb + (at * kvd), kvd}};
        nv_check(gemm_nvfp4_smallm_multi(sib, 3, x + (at * d), std::min(kRowsMax, rows - r), d, nv_ws, st_),
                 "q | k | v projection");
    }
}

void DSparkDrafter::Impl::nv_gate_up(size_t l, const half* x, cudaStream_t st_) const {
    const int rows = run_rows();
    for (int r = 0; r < rows; r += kRowsMax) {
        const auto at = static_cast<size_t>(r);
        const SmallMV2Sibling sib[2] = {{&nv[l].gate, gate + (at * ff), ff}, {&nv[l].up, up + (at * ff), ff}};
        nv_check(gemm_nvfp4_smallm_multi(sib, 2, x + (at * d), std::min(kRowsMax, rows - r), d, nv_ws, st_),
                 "gate | up projection");
    }
}

void DSparkDrafter::Impl::nv_logits(const half* x, cudaStream_t st_) const {
    const int rows = run_rows();
    for (int r = 0; r < rows; r += kRowsMax) {
        const auto at = static_cast<size_t>(r);
        nv_check(gemm_nvfp4_smallm(nv_head, x + (at * d), logits + (at * vocab), std::min(kRowsMax, rows - r),
                                   vocab, d, nv_ws, st_),
                 "LM head");
    }
}

void DSparkDrafter::Impl::embed_row(int32_t id, half* dst) const {
    if (embed_bf16) {
        for (int i = 0; i < d; ++i)
            dst[i] = dspark_bf16_to_half(embed_bf16[(static_cast<int64_t>(id) * d) + i]);
        return;
    }
    std::vector<float> row(static_cast<size_t>(d));
    nvfp4_row_to_float(embed_nv4.w + (static_cast<int64_t>(id) * (d / 2)),
                       embed_nv4.s + (static_cast<int64_t>(id) * (d / kGroup)), embed_nv4.scale, d,
                       row.data());
    std::transform(row.begin(), row.end(), dst, [](float v) { return __float2half(v); });
}

}  // namespace imp
