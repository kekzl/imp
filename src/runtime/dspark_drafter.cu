#include "runtime/dspark_drafter_impl.h"

#include "compute/activation.h"
#include "compute/dspark_attention.h"
#include "compute/gemm.h"
#include "compute/dflash2_ops.h"
#include "compute/head_norm_rope.h"
#include "compute/layernorm.h"
#include "compute/rms_norm_rows.h"
#include "core/graph_epoch.h"
#include "core/log_once.h"
#include "core/logging.h"
#include "core/tensor.h"
#include "model/json_util.h"
#include "memory/host_pinned.h"
#include "memory/vram_owned.h"
#include "model/safetensors_raw.h"
#include "quant/fp8_quant.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <sstream>
#include <utility>

namespace imp {

namespace {

constexpr int kHeadDim = kDsparkHeadDim;
constexpr auto bf16_to_half = dspark_bf16_to_half;
inline Tensor t2(void* p, int64_t rows, int64_t cols, QType q = QType::F16) {
    return dspark_t2(p, rows, cols, q);
}

__global__ void dspark_iota_kernel(int* __restrict__ out, int base, int n) {
    const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (i < n)
        out[i] = base + i;
}

__global__ void dspark_iota_dev_kernel(int* __restrict__ out, const int* __restrict__ base, int n) {
    const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (i < n)
        out[i] = *base + i;
}

// dst[*row0 * row_elems + i] = src[i]: a block's K / V rows to the cache row the device holds.
__global__ void dspark_store_rows_kernel(half* __restrict__ dst, const half* __restrict__ src,
                                         const int* __restrict__ row0, int row_elems, int n) {
    const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (i < n)
        dst[(static_cast<size_t>(*row0) * row_elems) + i] = src[i];
}

__global__ void dspark_add_kernel(half* __restrict__ h, const half* __restrict__ t, int n) {
    const int i = static_cast<int>((blockIdx.x * blockDim.x) + threadIdx.x);
    if (i < n)
        h[i] = __hadd(h[i], t[i]);
}

// One block per row: index of the largest logit (lowest index on ties).
__global__ void dspark_argmax_rows_kernel(const half* __restrict__ logits, int vocab,
                                          int32_t* __restrict__ out) {
    const half* r = logits + (static_cast<size_t>(blockIdx.x) * vocab);
    float best = -INFINITY;
    int idx = 0x7fffffff;
    for (int j = threadIdx.x; j < vocab; j += blockDim.x) {
        const float v = __half2float(r[j]);
        if (v > best) {
            best = v;
            idx = j;
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        const float ob = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ob > best || (ob == best && oi < idx)) {
            best = ob;
            idx = oi;
        }
    }
    __shared__ float sb[32];
    __shared__ int si[32];
    if ((threadIdx.x & 31) == 0) {
        sb[threadIdx.x >> 5] = best;
        si[threadIdx.x >> 5] = idx;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int k = 1; k < static_cast<int>(blockDim.x >> 5); ++k)
            if (sb[k] > best || (sb[k] == best && si[k] < idx)) {
                best = sb[k];
                idx = si[k];
            }
        out[blockIdx.x] = idx;
    }
}

}  // namespace

void DSparkDrafter::Impl::enqueue_block_inputs(cudaStream_t st_) {
    const size_t n = run.size(), row = static_cast<size_t>(d);
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(d_params, h_params, 4 * n * sizeof(int), cudaMemcpyHostToDevice, st_));
    for (size_t i = 0; i < n; ++i) {
        half* const hb = h + (i * block * row);
        IMP_CUDA_CHECK_LOG(
            cudaMemcpyAsync(hb, h_anchor + (i * row), row * sizeof(half), cudaMemcpyHostToDevice, st_));
        for (int r = 1; r < block; ++r)
            IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(hb + (static_cast<size_t>(r) * row), mask_emb,
                                               row * sizeof(half), cudaMemcpyDeviceToDevice, st_));
        dspark_iota_dev_kernel<<<1, 32, 0, st_>>>(d_pos + (i * block), d_params + (4 * i), block);
        IMP_CUDA_CHECK_LAUNCH();
    }
}

void DSparkDrafter::Impl::store_and_attend(size_t l, cudaStream_t st_) {
    const Layer& L = layers[l];
    const int kvd = kv_dim(), n = block * kvd, qd = nh * kHeadDim;
    head_norm_rope(q, run_rows(), qd, nh, L.qn, st_);
    head_norm_rope(kb, run_rows(), kvd, nkv, L.kn, st_);
    for (size_t i = 0; i < run.size(); ++i) {
        const Seq& s_ = seqs[static_cast<size_t>(run[i])];
        const size_t row = i * static_cast<size_t>(block);
        const int* const params = d_params + (4 * i);
        for (const auto& [cache, rows] : {std::pair{s_.k[l], kb}, std::pair{s_.v[l], vb}}) {
            dspark_store_rows_kernel<<<(n + 255) / 256, 256, 0, st_>>>(cache, rows + (row * kvd), params + 1,
                                                                       kvd, n);
            IMP_CUDA_CHECK_LAUNCH();
        }
        IMP_CUDA_CHECK_LOG(dspark_attention_dev({.q = q + (row * qd),
                                                 .k = s_.k[l],
                                                 .v = s_.v[l],
                                                 .o = o + (row * qd),
                                                 .work = s,
                                                 .rows = block,
                                                 .n_heads = nh,
                                                 .n_kv_heads = nkv,
                                                 .d_ctx = params + 3,
                                                 .max_kv_len = cap,
                                                 .scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim)),
                                                 .stream = st_,
                                                 .d_first = params + 2,
                                                 .causal = causal}));
    }
}

void DSparkDrafter::Impl::upload_positions(int pos0, int n, cudaStream_t st_) const {
    dspark_iota_kernel<<<(n + 255) / 256, 256, 0, st_>>>(d_pos, pos0, n);
    IMP_CUDA_CHECK_LAUNCH();
}

DSparkDrafter::DSparkDrafter() = default;
DSparkDrafter::~DSparkDrafter() = default;

int DSparkDrafter::block_size() const { return p_ ? p_->block : 0; }
int DSparkDrafter::draft_len() const { return p_ ? p_->block - p_->row0 : 0; }
const std::vector<int>& DSparkDrafter::target_layer_ids() const { return p_->layer_ids; }
int DSparkDrafter::feature_dim() const { return p_ ? static_cast<int>(p_->layer_ids.size()) * p_->d : 0; }
size_t DSparkDrafter::device_bytes() const { return p_ ? p_->bytes : 0; }
int DSparkDrafter::sequences() const { return p_ ? static_cast<int>(p_->seqs.size()) : 0; }
void DSparkDrafter::select(int seq) {
    if (p_ && seq >= 0 && seq < sequences())
        p_->seq = seq;
}
void DSparkDrafter::reset() {
    if (p_)
        p_->cur().ctx_pos.clear();
}
int DSparkDrafter::ctx_rows() const { return p_ ? static_cast<int>(p_->cur().ctx_pos.size()) : 0; }
int DSparkDrafter::next_pos() const {
    return (p_ && !p_->cur().ctx_pos.empty()) ? p_->cur().ctx_pos.back() + 1 : 0;
}

namespace {

bool all_set(std::initializer_list<const void*> ptrs) {
    return std::all_of(ptrs.begin(), ptrs.end(), [](const void* q) { return q != nullptr; });
}

// architectures[0] == "DFlashDraftModel": the z-lab layout (rows 1.. draft, dflash_config sub-object).
bool is_dflash_layout(const JValue& cfg) {
    const JValue* a = jobj_find(cfg, "architectures");
    return a && a->type == JType::ARRAY && !a->arr.empty() && a->arr[0].type == JType::STRING &&
           (a->arr[0].str_val == "DFlashDraftModel" || a->arr[0].str_val == "DFlash2DraftModel");
}

// config.json -> dims, block, mask id, theta, target layers. "" or a one-line reason.
std::string parse_dspark_config(const JValue& cfg, int& d, int& n_layers, int& nh, int& nkv, int& ff,
                                int& vocab, int& block, int& mask_id, float& eps, float& log2_theta,
                                std::vector<int>& ids) {
    // DFlash keeps mask_token_id / target_layer_ids in dflash_config; DSpark at the top level.
    const JValue* sub = jobj_find(cfg, "dflash_config");
    const JValue& lay = (sub && sub->type == JType::OBJECT) ? *sub : cfg;
    d = jobj_num_or<int>(cfg, "hidden_size", 0);
    n_layers = jobj_num_or<int>(cfg, "num_hidden_layers", 0);
    nh = jobj_num_or<int>(cfg, "num_attention_heads", 0);
    nkv = jobj_num_or<int>(cfg, "num_key_value_heads", 0);
    ff = jobj_num_or<int>(cfg, "intermediate_size", 0);
    vocab = jobj_num_or<int>(cfg, "vocab_size", 0);
    block = jobj_num_or<int>(cfg, "block_size", jobj_num_or<int>(lay, "block_size", 0));
    mask_id = jobj_num_or<int>(lay, "mask_token_id", -1);
    eps = static_cast<float>(jobj_num_or<double>(cfg, "rms_norm_eps", 1e-6));
    double theta = jobj_num_or<double>(cfg, "rope_theta", 1e6);
    if (const JValue* rp = jobj_find(cfg, "rope_parameters"); rp && rp->type == JType::OBJECT)
        theta = jobj_num_or<double>(*rp, "rope_theta", theta);
    log2_theta = static_cast<float>(std::log2(theta));
    if (const JValue* v = jobj_find(lay, "target_layer_ids"); v && v->type == JType::ARRAY)
        for (const JValue& e : v->arr)
            ids.push_back(static_cast<int>(e.num_val));
    if (jobj_num_or<double>(cfg, "markov_rank", 0) != 0)
        return "markov_rank != 0 (DSpark Markov head) is not supported";
    if (jobj_num_or<int>(cfg, "head_dim", kHeadDim) != kHeadDim || nh <= 0 || nkv <= 0 || nh % nkv ||
        nh / nkv > 8)
        return "needs head_dim 128 and n_heads a multiple of n_kv_heads";
    if (block < 2 || block > kDSparkMaxRows || mask_id < 0 || mask_id >= vocab || ids.empty())
        return "block_size / mask_token_id / target_layer_ids missing or out of range";
    return "";
}

}  // namespace

// BF16 tensor `name` with `numel` elements -> FP16 device copy; nullptr when missing, mis-typed or
// mis-shaped.
half* DSparkDrafter::Impl::upload(const std::map<std::string, const RawTensor*>& by_name,
                                  const std::string& name, int64_t numel) {
    auto it = by_name.find(name);
    if (it == by_name.end() || it->second->dtype != "BF16" || it->second->numel() != numel)
        return nullptr;
    std::vector<half> host(static_cast<size_t>(numel));
    const auto* src = static_cast<const uint16_t*>(it->second->data);
    for (int64_t i = 0; i < numel; ++i)
        host[static_cast<size_t>(i)] = bf16_to_half(src[i]);
    half* dst = dev<half>(static_cast<size_t>(numel));
    if (dst && (cudaMemcpyAsync(dst, host.data(), numel * sizeof(half), cudaMemcpyHostToDevice, stream) !=
                    cudaSuccess ||
                cudaStreamSynchronize(stream) != cudaSuccess))
        return nullptr;
    return dst;
}

// BF16 [rows, k] -> per-row E4M3 + scales, converted in row chunks through `stage`.
DSparkDrafter::Impl::Fp8Mat DSparkDrafter::Impl::upload_fp8(
    const std::map<std::string, const RawTensor*>& by_name, const std::string& name, int64_t rows, int64_t k,
    half* stage, int64_t stage_elems) {
    auto it = by_name.find(name);
    if (it == by_name.end() || it->second->dtype != "BF16" || it->second->numel() != rows * k)
        return {};
    Fp8Mat m{dev<uint8_t>(static_cast<size_t>(rows * k)), dev<float>(static_cast<size_t>(rows))};
    if (!m.w || !m.sc)
        return {};
    const auto* src = static_cast<const uint16_t*>(it->second->data);
    const int64_t chunk = std::max<int64_t>(1, stage_elems / k);
    std::vector<half> host(static_cast<size_t>(std::min(rows, chunk) * k));
    for (int64_t r0 = 0; r0 < rows; r0 += chunk) {
        const int64_t nr = std::min(chunk, rows - r0);
        for (int64_t i = 0; i < nr * k; ++i)
            host[static_cast<size_t>(i)] = bf16_to_half(src[(r0 * k) + i]);
        if (cudaMemcpyAsync(stage, host.data(), nr * k * sizeof(half), cudaMemcpyHostToDevice, stream) !=
            cudaSuccess)
            return {};
        quantize_fp8_rows_async(stage, m.w + (r0 * k), static_cast<int>(nr), static_cast<int>(k), m.sc + r0,
                                stream);
        if (cudaStreamSynchronize(stream) != cudaSuccess)
            return {};
    }
    return m;
}

void DSparkDrafter::Impl::proj(const half* x, int k, const half* w16, const Fp8Mat& w8, half* y, int m,
                               bool accumulate, cudaStream_t st_) const {
    if (!w8.w) {
        Tensor yt = t2(y, block, m);
        gemm(t2(const_cast<half*>(x), block, k), t2(const_cast<half*>(w16), m, k), yt, 1.0f,
             accumulate ? 1.0f : 0.0f, st_);
        return;
    }
    half* dst = accumulate ? res : y;
    if (!gemv_fp8_rowscale_f16(w8.w, w8.sc, x, dst, m, k, block, st_)) {
        IMP_LOG_ERROR("dspark: FP8 projection %d x %d refused", m, k);
        return;
    }
    if (accumulate) {
        const int n = block * m;
        dspark_add_kernel<<<(n + 255) / 256, 256, 0, st_>>>(y, res, n);
        IMP_CUDA_CHECK_LAUNCH();
    }
}

// embed_tokens / lm_head from the target checkpoint (a .safetensors file or every *.safetensors in a
// directory) into `by_name` under the drafter's names; a tied target serves lm_head from embed_tokens.
std::string DSparkDrafter::Impl::borrow_target_tensors(std::map<std::string, const RawTensor*>& by_name) {
    if (target_path.empty())
        return "embed_tokens / lm_head not in the drafter and no target checkpoint path";
    std::vector<std::string> files;
    std::error_code ec;
    if (std::filesystem::is_directory(target_path, ec)) {
        for (const auto& e : std::filesystem::directory_iterator(target_path, ec))
            if (e.path().extension() == ".safetensors")
                files.push_back(e.path().string());
        std::sort(files.begin(), files.end());
    } else {
        files.push_back(target_path);
    }
    for (const std::string& f : files) {
        RawSafeTensors t;
        if (!t.open(f).empty())
            continue;
        const bool wanted = std::any_of(t.tensors().begin(), t.tensors().end(), [](const RawTensor& rt) {
            return rt.name == "lm_head.weight" || rt.name == "model.embed_tokens.weight" ||
                   rt.name == "model.language_model.embed_tokens.weight";
        });
        if (wanted)
            target_st.push_back(std::move(t));
    }
    for (const RawSafeTensors& t : target_st)
        for (const RawTensor& rt : t.tensors()) {
            // An NVFP4 target adds .weight_scale and .weight_scale_2.
            for (const auto& [from, to] :
                 {std::pair{"lm_head.", "lm_head."}, std::pair{"model.embed_tokens.", "embed_tokens."},
                  std::pair{"model.language_model.embed_tokens.", "embed_tokens."}})
                if (rt.name.starts_with(from))
                    by_name.emplace(to + rt.name.substr(std::strlen(from)), &rt);
        }
    if (!by_name.contains("lm_head.weight") && by_name.contains("embed_tokens.weight"))
        by_name.emplace("lm_head.weight", by_name.at("embed_tokens.weight"));
    if (!by_name.contains("lm_head.weight") || !by_name.contains("embed_tokens.weight"))
        return "embed_tokens / lm_head neither in the drafter nor in " + target_path;
    return "";
}

// BF16 checkpoint matrices, FP16 or per-row FP8 on the device. FP8: propose-only matrices (q, o, gate, up,
// down, lm_head) keep no FP16 copy; k / v also feed append_ctx's up-to-1024-row GEMMs and stay FP16.
std::string DSparkDrafter::Impl::upload_matrices_bf16(
    const std::map<std::string, const RawTensor*>& by_name) {
    const int64_t qd = static_cast<int64_t>(nh) * kHeadDim, kvd = kv_dim(), dd = d;
    constexpr int64_t kStageElems = int64_t{32} << 20;  // 64 MiB FP16 staging, freed after load
    VramOwned<char> stage_buf;
    half* stage = nullptr;
    if (fp8) {
        if (dd % 256 || qd % 256 || ff % 256)
            return "FP8 weights need hidden, q and ffn widths divisible by 256";
        stage_buf = VramOwned<char>(*alloc, kStageElems * sizeof(half), "dspark_stage");
        stage = reinterpret_cast<half*>(stage_buf.get());
        if (!stage)
            return "FP8 staging buffer allocation failed";
    }
    // DFlash2: o / down write the FP32 residual stream through cuBLAS and stay FP16 (out8 false).
    const bool out8 = fp8 & !dflash2;
    auto mat = [&](const std::string& name, int64_t rows, int64_t k, half*& w16, Fp8Mat& w8, bool as8) {
        if (as8)
            w8 = upload_fp8(by_name, name, rows, k, stage, kStageElems);
        else
            w16 = upload(by_name, name, rows * k);
        return w16 != nullptr || w8.w != nullptr;
    };
    fc = upload(by_name, "fc.weight", dd * static_cast<int64_t>(layer_ids.size()) * dd);
    if (!mat("lm_head.weight", vocab, dd, lm_head, head8, fp8) || !fc)
        return "fc / lm_head missing, not BF16, or mis-shaped";
    for (size_t l = 0; l < layers.size(); ++l) {
        Layer& L = layers[l];
        const std::string pre = "layers." + std::to_string(l) + ".";
        L.wk = upload(by_name, pre + "self_attn.k_proj.weight", kvd * dd);
        L.wv = upload(by_name, pre + "self_attn.v_proj.weight", kvd * dd);
        const bool mats = mat(pre + "self_attn.q_proj.weight", qd, dd, L.wq, L.q8, fp8) &&
                          mat(pre + "self_attn.o_proj.weight", dd, qd, L.wo, L.o8, out8) &&
                          mat(pre + "mlp.gate_proj.weight", ff, dd, L.gate, L.gate8, fp8) &&
                          mat(pre + "mlp.up_proj.weight", ff, dd, L.up, L.up8, fp8) &&
                          mat(pre + "mlp.down_proj.weight", dd, ff, L.down, L.down8, out8);
        if (!mats || !L.wk || !L.wv)
            return pre + "matrix missing, not BF16, mis-shaped, or out of VRAM";
    }
    return "";
}

// The host-side embedding table: BF16 or NVFP4 rows in the checkpoint mapping (embed_row).
bool DSparkDrafter::Impl::map_embedding(const std::map<std::string, const RawTensor*>& by_name) {
    const auto it = by_name.find("embed_tokens.weight");
    if (it == by_name.end())
        return false;
    if (it->second->dtype == "BF16" && it->second->numel() == static_cast<int64_t>(vocab) * d)
        embed_bf16 = static_cast<const uint16_t*>(it->second->data);
    else
        embed_nv4 = host_nvfp4(by_name, "embed_tokens.weight", vocab, d);
    return embed_bf16 || embed_nv4.w;
}

std::string DSparkDrafter::Impl::upload_weights() {
    std::map<std::string, const RawTensor*> by_name;
    for (const RawTensor& rt : st.tensors())
        by_name[rt.name] = &rt;
    if (!by_name.contains("lm_head.weight") || !by_name.contains("embed_tokens.weight"))
        if (std::string err = borrow_target_tensors(by_name); !err.empty())
            return err;
    nv4 = dflash2 && is_nvfp4(by_name);
    fp8 = fp8 && !nv4;
    layers.resize(static_cast<size_t>(n_layers));
    if (std::string err = nv4 ? upload_layers_nvfp4(by_name) : upload_matrices_bf16(by_name); !err.empty())
        return err;
    const size_t cache_elems = static_cast<size_t>(cap) * kv_dim();
    hidden_norm = upload(by_name, "hidden_norm.weight", d);
    norm = upload(by_name, "norm.weight", d);
    if (!all_set({hidden_norm, norm}))
        return "hidden_norm / norm missing, not BF16, or mis-shaped";
    for (size_t l = 0; l < layers.size(); ++l) {
        Layer& L = layers[l];
        const std::string pre = "layers." + std::to_string(l) + ".";
        L.in_norm = upload(by_name, pre + "input_layernorm.weight", d);
        L.post_norm = upload(by_name, pre + "post_attention_layernorm.weight", d);
        L.qn = upload(by_name, pre + "self_attn.q_norm.weight", kHeadDim);
        L.kn = upload(by_name, pre + "self_attn.k_norm.weight", kHeadDim);
        if (!all_set({L.in_norm, L.post_norm, L.qn, L.kn}))
            return pre + "norm missing / mis-shaped, or out of VRAM";
    }
    if (!nv4)
        seqs.resize(1);
    for (Seq& sq : seqs)
        for (size_t l = 0; l < layers.size(); ++l) {
            sq.k.push_back(dev<half>(cache_elems));
            sq.v.push_back(dev<half>(cache_elems));
            if (!all_set({sq.k.back(), sq.v.back()}))
                return "context K / V does not fit";
        }
    if (std::string err = upload_dflash2(by_name); !err.empty())
        return err;
    return map_embedding(by_name) ? "" : "embed_tokens missing, neither BF16 nor NVFP4, or mis-shaped";
}

std::string DSparkDrafter::Impl::alloc_scratch(cudaStream_t stream) {
    // Propose buffers hold `block` rows of every sequence.
    const size_t qd = static_cast<size_t>(nh) * kHeadDim, n_seq = seqs.size(), b = n_seq * block;
    const int rows = std::max(kMaxAppendRows, static_cast<int>(b));
    t32 = dev<float>(static_cast<size_t>(rows) * d);
    tn = dev<half>(static_cast<size_t>(rows) * d);
    h = dev<half>(b * d);
    xn = dev<half>(b * d);
    q = dev<half>(b * qd);
    o = dev<half>(b * qd);
    res = dev<half>(b * d);
    kb = dev<half>(b * kv_dim());
    vb = dev<half>(b * kv_dim());
    d_params = dev<int>(4 * n_seq);
    gate = dev<half>(b * ff);
    up = dev<half>(b * ff);
    act = dev<half>(b * ff);
    logits = dev<half>(b * vocab);
    s = dev<float>(dspark_attention_work_floats(block, nh, cap));
    d_pos = dev<int>(static_cast<size_t>(rows));
    d_ids = dev<int32_t>(b);
    mask_emb = dev<half>(static_cast<size_t>(d));
    if (!all_set(
            {t32, tn, h, xn, q, o, res, kb, vb, d_params, gate, up, act, logits, s, d_pos, d_ids, mask_emb}))
        return "scratch allocation failed";
    pin_anchor = PinnedBuffer::acquire(cuda_host_pinned_allocator(), n_seq * d * sizeof(half));
    pin_ids = PinnedBuffer::acquire(cuda_host_pinned_allocator(), b * sizeof(int32_t));
    pin_params = PinnedBuffer::acquire(cuda_host_pinned_allocator(), 4 * n_seq * sizeof(int));
    h_anchor = pin_anchor.as<half>();
    h_ids = pin_ids.as<int32_t>();
    h_params = pin_params.as<int>();
    if (!all_set({h_anchor, h_ids, h_params}))
        return "pinned host scratch allocation failed";
    embed_row(mask_id, h_anchor);
    if (cudaMemcpyAsync(mask_emb, h_anchor, d * sizeof(half), cudaMemcpyHostToDevice, stream) !=
            cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess)
        return "mask embedding upload failed";
    return "";
}

std::string DSparkDrafter::load(VRAMAllocator& alloc, const std::string& dir, int target_d_model,
                                int target_layers, int max_ctx, cudaStream_t stream,
                                const DSparkOptions& opt) {
    auto p = std::make_unique<Impl>();
    p->alloc = &alloc;
    p->fp8 = opt.fp8;
    p->graph = opt.graph;
    p->lattice = opt.lattice;
    p->stream = stream;
    p->target_path = opt.target_path;
    if (opt.target_head)
        p->nv_head = *opt.target_head;
    std::ifstream cf(dir + "/config.json");
    if (!cf)
        return "no " + dir + "/config.json";
    std::stringstream ss;
    ss << cf.rdbuf();
    const std::string text = ss.str();
    JsonParser parser(text);
    const JValue cfg = parser.parse();
    if (!parser.ok() || cfg.type != JType::OBJECT)
        return "config.json does not parse";
    if (std::string err = parse_dspark_config(cfg, p->d, p->n_layers, p->nh, p->nkv, p->ff, p->vocab,
                                              p->block, p->mask_id, p->eps, p->log2_theta, p->layer_ids);
        !err.empty())
        return err;
    p->row0 = is_dflash_layout(cfg) ? 1 : 0;
    if (std::string err = Impl::parse_dflash2(cfg, *p); !err.empty())
        return err;
    log_unread_keys(dir + "/config.json", "root", cfg);
    if (p->d != target_d_model)
        return "hidden_size " + std::to_string(p->d) + " != target d_model " + std::to_string(target_d_model);
    for (int id : p->layer_ids)
        if (id < 0 || id >= target_layers)
            return "target_layer_ids entry " + std::to_string(id) + " outside the target's layers";
    if (std::string err = p->st.open(dir + "/model.safetensors"); !err.empty())
        return err;
    // Windowed (DFlash2): the K / V rows a block can see plus one append and one block; compact_window
    // moves the window to the front when they fill up.
    p->cap = p->window > 0 ? std::min(max_ctx, (2 * p->window) + kMaxAppendRows + 64) + p->block
                           : max_ctx + p->block;
    p->seqs.resize(p->window > 0 ? static_cast<size_t>(std::max(opt.sequences, 1)) : 1);
    if (std::string err = p->upload_weights(); !err.empty())
        return err;
    if (std::string err = p->alloc_scratch(stream); !err.empty())
        return err;
    if (p->dflash2)
        if (std::string err = p->alloc_dflash2(); !err.empty())
            return err;
    p_ = std::move(p);
    return "";
}

void DSparkDrafter::append_ctx(const half* feat, int ld, int n, int pos0, cudaStream_t stream) {
    Impl& P = *p_;
    // Rollback: rows at positions >= pos0 are superseded.
    std::vector<int>& ctx_pos = P.cur().ctx_pos;
    ctx_pos.erase(std::lower_bound(ctx_pos.begin(), ctx_pos.end(), pos0), ctx_pos.end());
    if (n <= 0)
        return;
    if (ld != feature_dim()) {
        IMP_LOG_ERROR("dspark: append of %d rows with ld %d (want %d) refused", n, ld, feature_dim());
        return;
    }
    if (P.window > 0 && n > P.window) {  // rows no later block can see
        const int skip = n - P.window;
        feat += static_cast<size_t>(skip) * ld;
        pos0 += skip;
        n = P.window;
    }
    if (n > kMaxAppendRows) {
        for (int off = 0; off < n; off += kMaxAppendRows)
            append_ctx(feat + (static_cast<size_t>(off) * ld), ld, std::min(kMaxAppendRows, n - off),
                       pos0 + off, stream);
        return;
    }
    if (P.window > 0)
        P.compact_window(n, stream);
    else if (static_cast<int>(ctx_pos.size()) + n + P.block > P.cap)
        ctx_pos.clear();  // past the sized context: restart from these rows
    const int row0 = static_cast<int>(ctx_pos.size());
    const int kvd = P.kv_dim();
    P.upload_positions(pos0, n, stream);
    // fc in FP32 out, then hidden_norm to FP16: Qwen3-8B residual features reach 7096 and the z-lab b16 fc
    // (absmax 6.56) overflowed an FP16 fc output (48 of 65536 inf on a 16-row prompt, every draft NaN).
    Tensor tt = t2(P.t32, n, P.d, QType::F32);
    if (P.nv4)
        P.nv_out32(P.nv_fc, feat, P.t32, n, stream);
    else
        gemm(t2(const_cast<half*>(feat), n, ld), t2(P.fc, P.d, ld), tt, 1.0f, 0.0f, stream);
    Tensor tn = t2(P.tn, n, P.d);
    rms_norm_rows(P.t32, P.hidden_norm, nullptr, P.tn, n, P.d, P.eps,
                  stream);  // compute/rms_norm_rows.h (D-14)
    for (size_t l = 0; l < P.layers.size(); ++l) {
        const auto& L = P.layers[l];
        half* k = P.cur().k[l] + (static_cast<size_t>(row0) * kvd);
        half* v = P.cur().v[l] + (static_cast<size_t>(row0) * kvd);
        Tensor kt = t2(k, n, kvd);
        Tensor vt = t2(v, n, kvd);
        if (P.nv4) {
            P.nv_kv(l, P.tn, k, v, n, stream);
        } else {
            gemm(tn, t2(L.wk, kvd, P.d), kt, 1.0f, 0.0f, stream);
            gemm(tn, t2(L.wv, kvd, P.d), vt, 1.0f, 0.0f, stream);
        }
        P.head_norm_rope(k, n, kvd, P.nkv, L.kn, stream);
    }
    for (int i = 0; i < n; ++i)
        ctx_pos.push_back(pos0 + i);
}

void DSparkDrafter::Impl::enqueue_propose(cudaStream_t st_) {
    const int b = block;
    const int qd = nh * kHeadDim;
    const int kvd = kv_dim();
    enqueue_block_inputs(st_);
    const int64_t dshape[1] = {d};
    Tensor ht = t2(h, b, d);
    Tensor xt = t2(xn, b, d);
    Tensor gt = t2(gate, b, ff);
    Tensor ut = t2(up, b, ff);
    Tensor at = t2(act, b, ff);
    Tensor kt = t2(kb, b, kvd);
    Tensor vt = t2(vb, b, kvd);
    for (size_t l = 0; l < layers.size(); ++l) {
        const Layer& L = layers[l];
        rmsnorm(ht, Tensor(L.in_norm, QType::F16, 1, dshape, true), xt, eps, st_);
        proj(xn, d, L.wq, L.q8, q, qd, false, st_);
        gemm(xt, t2(L.wk, kvd, d), kt, 1.0f, 0.0f, st_);
        gemm(xt, t2(L.wv, kvd, d), vt, 1.0f, 0.0f, st_);
        store_and_attend(l, st_);
        proj(o, qd, L.wo, L.o8, h, d, true, st_);
        rmsnorm(ht, Tensor(L.post_norm, QType::F16, 1, dshape, true), xt, eps, st_);
        proj(xn, d, L.gate, L.gate8, gate, ff, false, st_);
        proj(xn, d, L.up, L.up8, up, ff, false, st_);
        swiglu(gt, ut, at, st_);
        proj(act, ff, L.down, L.down8, h, d, true, st_);
    }
    rmsnorm(ht, Tensor(norm, QType::F16, 1, dshape, true), xt, eps, st_);
    proj(xn, d, lm_head, head8, logits, vocab, false, st_);
    dspark_argmax_rows_kernel<<<b, 1024, 0, st_>>>(logits, vocab, d_ids);
    IMP_CUDA_CHECK_LAUNCH();
    IMP_CUDA_CHECK_LOG(cudaMemcpyAsync(h_ids, d_ids, sizeof(int32_t) * b, cudaMemcpyDeviceToHost, st_));
}

void DSparkDrafter::Impl::capture_propose(uint32_t mask, cudaStream_t st_) {
    cudaGraph_t g = nullptr;
    Graph made{.exec = nullptr, .epoch = graph_epoch()};
    if (cudaStreamBeginCapture(st_, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
        dflash2 ? enqueue_propose_dflash2(st_) : enqueue_propose(st_);
        const cudaError_t end = cudaStreamEndCapture(st_, &g);
        if (end != cudaSuccess || !g || cudaGraphInstantiate(&made.exec, g, 0) != cudaSuccess)
            made.exec = nullptr;
        if (g)
            IMP_CUDA_CHECK_LOG(cudaGraphDestroy(g));
    }
    (void)cudaGetLastError();
    if (made.exec) {
        graphs[mask] = made;
        return;
    }
    IMP_LOG_WARN("dspark: propose graph capture failed, proposing eagerly");
    graph = false;
}

// Eager on the first propose (cuBLAS picks its algorithms outside a capture), captured on the next one of
// each sequence set, replayed after; a failed capture stays eager.
void DSparkDrafter::Impl::launch_propose(cudaStream_t st_) {
    uint32_t mask = 0;
    for (int i : run)
        mask |= 1u << i;
    // I3: a graph of an older epoch is dropped and captured again below (the last propose synced).
    if (const auto it = graphs.find(mask); it != graphs.end() && it->second.epoch != graph_epoch()) {
        IMP_CUDA_CHECK_LOG(cudaGraphExecDestroy(it->second.exec));
        graphs.erase(it);
    }
    if (graph && warm && !graphs.contains(mask))
        capture_propose(mask, st_);
    warm = true;
    if (const auto it = graphs.find(mask);
        it != graphs.end() && cudaGraphLaunch(it->second.exec, st_) == cudaSuccess) {
        ++replays;
        return;
    }
    dflash2 ? enqueue_propose_dflash2(st_) : enqueue_propose(st_);
}

std::vector<int32_t> DSparkDrafter::propose(int32_t anchor, int pos, cudaStream_t stream) {
    return propose_many({{.seq = p_->seq, .anchor = anchor, .pos = pos}}, stream).front();
}

std::vector<std::vector<int32_t>> DSparkDrafter::propose_many(const std::vector<Query>& queries,
                                                              cudaStream_t stream) {
    Impl& P = *p_;
    std::vector<std::vector<int32_t>> out(queries.size());
    P.run.clear();
    for (size_t i = 0; i < queries.size(); ++i) {
        const Query& qy = queries[i];
        if (qy.seq < 0 || qy.seq >= sequences() || (i > 0 && qy.seq <= queries[i - 1].seq))
            return out;
        const int n_ctx = static_cast<int>(P.seqs[static_cast<size_t>(qy.seq)].ctx_pos.size());
        if (qy.anchor < 0 || qy.anchor >= P.vocab || n_ctx + P.block > P.cap)
            return out;
        // The previous propose synced: the pinned inputs are free to overwrite.
        P.embed_row(qy.anchor, P.h_anchor + (i * P.d));
        int* const params = P.h_params + (4 * i);
        params[0] = qy.pos;
        params[1] = n_ctx;
        // Windowed: the launch's key 0 and its context key count (dspark_attention d_first / d_ctx).
        params[2] = P.window > 0 ? std::max(0, n_ctx - P.window) : 0;
        params[3] = n_ctx - params[2];
        if (P.h_anchor_id)
            P.h_anchor_id[i] = qy.anchor;
        P.run.push_back(qy.seq);
    }
    if (P.run.empty())
        return out;
    P.launch_propose(stream);
    if (cudaStreamSynchronize(stream) != cudaSuccess)
        return out;
    for (size_t i = 0; i < out.size(); ++i) {
        const int32_t* const ids = P.h_ids + (i * P.block);
        std::vector<int32_t>& ot = out[i];
        ot.assign(ids + P.row0, ids + P.block);
        // An argmax over NaN logits leaves INT_MAX: such a draft would index the target's embedding.
        const auto bad = std::ranges::find_if(ot, [&](int32_t id) { return id < 0 || id >= P.vocab; });
        if (bad == ot.end())
            continue;
        static LogOnce s_said;
        if (s_said.first()) {
            IMP_LOG_WARN("dspark: drafter produced token %d outside the vocabulary (non-finite logits)",
                         *bad);
        }
        ot.erase(bad, ot.end());
    }
    return out;
}

DraftLattice DSparkDrafter::lattice(int i) const {
    if (!p_ || !p_->pair || i < 0 || i >= sequences())
        return {};
    const int slots = p_->block - 1;
    const auto* score = p_->pin_lattice.as<float>();
    const auto* ids = reinterpret_cast<const int32_t*>(score + (p_->seqs.size() * p_->pair_elems())) +
                      (static_cast<ptrdiff_t>(i) * p_->block * kDflash2TopK);
    return {.score = score + (static_cast<size_t>(i) * p_->pair_elems()),
            .ids = ids + kDflash2TopK,
            .slots = slots,
            .k = kDflash2TopK,
            .vocab = p_->vocab};
}

int DSparkDrafter::graph_replays() const { return p_ ? p_->replays : 0; }

}  // namespace imp
