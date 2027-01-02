#pragma once

// DSparkDrafter::Impl: shared by dspark_drafter.cu (load, context, DSpark / DFlash propose) and
// dspark_drafter_dflash2.cu (DFlash2 weights and propose).

#include "runtime/dspark_drafter.h"

#include "compute/head_norm_rope.h"
#include "core/logging.h"
#include "core/tensor.h"
#include "memory/host_pinned.h"
#include "memory/vram_owned.h"
#include "model/safetensors_raw.h"
#include "quant/nvfp4_quant.h"

#include "core/fp_bits.h"  // bf16_to_float, e4m3_to_float

#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace imp {

constexpr int kDsparkHeadDim = kHeadNormRopeDim;  // the norm + RoPE kernel's pair layout (64 threads x 2)

inline half dspark_bf16_to_half(uint16_t b) { return __float2half(bf16_to_float(b)); }

inline Tensor dspark_t2(void* p, int64_t rows, int64_t cols, QType q = QType::F16) {
    const int64_t s[2] = {rows, cols};
    return Tensor(p, q, 2, s, true);
}

struct DSparkDrafter::Impl {
    // Per-row E4M3 weight [rows, K] + FP32 row scales; w == nullptr: the FP16 copy serves.
    struct Fp8Mat {
        uint8_t* w = nullptr;
        float* sc = nullptr;
    };
    struct Layer {
        half *in_norm = nullptr, *post_norm = nullptr, *wq = nullptr, *wk = nullptr, *wv = nullptr,
             *wo = nullptr;
        half *qn = nullptr, *kn = nullptr, *gate = nullptr, *up = nullptr, *down = nullptr;
        Fp8Mat q8, o8, gate8, up8, down8;
    };
    int d = 0, n_layers = 0, nh = 0, nkv = 0, ff = 0, vocab = 0, block = 0, mask_id = 0, cap = 0;
    int row0 = 0;  // first drafting block row: 0 DSpark, 1 DFlash
    float eps = 1e-6f, log2_theta = 0.0f;
    bool fp8 = false;
    bool graph = false;  // capture on the next eager-warmed propose
    bool warm = false;
    int replays = 0;
    // Per proposing sequence [pos, cache row of the block, first key, context keys].
    int* d_params = nullptr;
    int* h_params = nullptr;            // pin_params
    half *kb = nullptr, *vb = nullptr;  // [block, kv_dim] before the cache row store
    std::vector<int> layer_ids;
    std::vector<Layer> layers;
    half *fc = nullptr, *hidden_norm = nullptr, *norm = nullptr, *lm_head = nullptr, *mask_emb = nullptr;
    Fp8Mat head8;
    // Scratch.
    float* t32 = nullptr;  // [append rows, d] fc output
    half *tn = nullptr, *h = nullptr, *xn = nullptr, *q = nullptr, *o = nullptr, *res = nullptr;
    half *gate = nullptr, *up = nullptr, *act = nullptr, *logits = nullptr;
    float* s = nullptr;  // dspark_attention split partials
    int* d_pos = nullptr;
    int32_t* d_ids = nullptr;
    PinnedBuffer pin_anchor, pin_ids, pin_params;
    half* h_anchor = nullptr;  // pin_anchor [d]
    int32_t* h_ids = nullptr;  // pin_ids
    RawSafeTensors st;
    std::vector<RawSafeTensors> target_st;  // target shards holding embed_tokens / lm_head (DFlash)
    std::string target_path;
    const uint16_t* embed_bf16 = nullptr;  // host mmap [vocab, d]
    // An NVFP4 matrix in a checkpoint mapping: nibbles (low = even column), E4M3 scale per 16 columns.
    struct HostNv4 {
        const uint8_t* w = nullptr;
        const uint8_t* s = nullptr;
        float scale = 1.0f;
    };
    HostNv4 embed_nv4;                     // the target's table when embed_bf16 is null
    size_t bytes = 0;
    VRAMAllocator* alloc = nullptr;
    cudaStream_t stream = nullptr;  // load-time uploads
    std::vector<VramOwned<char>> owned;

    struct Seq {
        std::vector<half*> k, v;   // per layer [cap, n_kv * head_dim]
        std::vector<int> ctx_pos;  // position of every held context row, ascending
    };
    std::vector<Seq> seqs;
    int seq = 0;           // DSparkDrafter::select
    std::vector<int> run;  // sequences of the propose being enqueued, `block` rows each
    Seq& cur() { return seqs[static_cast<size_t>(seq)]; }
    int run_rows() const { return static_cast<int>(run.size()) * block; }
    struct Graph {
        cudaGraphExec_t exec = nullptr;
        uint64_t epoch = 0;  // graph_epoch() before the capture (I3)
    };
    std::map<uint32_t, Graph> graphs;  // by the sequences that propose together, one bit each

    Impl() = default;
    Impl(const Impl&) = delete;
    Impl& operator=(const Impl&) = delete;
    ~Impl() {
        for (const auto& [mask, g] : graphs)
            IMP_CUDA_CHECK_LOG(cudaGraphExecDestroy(g.exec));
    }

    template <typename T>
    T* dev(size_t n) {
        owned.emplace_back(*alloc, n * sizeof(T), "dspark");
        if (!owned.back())
            return nullptr;
        bytes += n * sizeof(T);
        return reinterpret_cast<T*>(owned.back().get());
    }

    int kv_dim() const { return nkv * kDsparkHeadDim; }
    half* upload(const std::map<std::string, const RawTensor*>& by_name, const std::string& name,
                 int64_t numel);
    Fp8Mat upload_fp8(const std::map<std::string, const RawTensor*>& by_name, const std::string& name,
                      int64_t rows, int64_t k, half* stage, int64_t stage_elems);
    // y[b, m] (+)= x[b, k] W^T through the FP8 copy when present, else cuBLAS on the FP16 one.
    void proj(const half* x, int k, const half* w16, const Fp8Mat& w8, half* y, int m, bool accumulate,
              cudaStream_t st_) const;
    std::string borrow_target_tensors(std::map<std::string, const RawTensor*>& by_name);
    std::string upload_matrices_bf16(const std::map<std::string, const RawTensor*>& by_name);
    [[nodiscard]] bool map_embedding(const std::map<std::string, const RawTensor*>& by_name);
    std::string upload_weights();
    std::string alloc_scratch(cudaStream_t stream);
    // d_params, h = [anchor | mask x (block - 1)] and d_pos from the pinned inputs.
    void enqueue_block_inputs(cudaStream_t st_);
    // q, kb, vb of layer l: norm + RoPE, K / V rows into the caches, attention over window + block into o.
    void store_and_attend(size_t l, cudaStream_t st_);
    // The whole propose from h_params / h_anchor to h_ids, fixed pointers only: graph-capturable.
    void enqueue_propose(cudaStream_t st_);
    void launch_propose(cudaStream_t st_);
    void capture_propose(uint32_t mask, cudaStream_t st_);

    void head_norm_rope(half* x, int rows, int row_stride, int heads, const half* w, cudaStream_t st_) const {
        head_norm_rope_fp16(x, rows, row_stride, heads, w, d_pos, log2_theta, eps, st_);
    }

    // Positions pos0 .. pos0 + n - 1 written on the device: no pinned staging reused across async copies.
    void upload_positions(int pos0, int n, cudaStream_t st_) const;

    // ---- DFlash2 (architectures DFlash2DraftModel; dspark_drafter_dflash2.cu) ----
    struct Conv {
        half* base = nullptr;  // [2 sides, 2 taps, d]
        half* proj = nullptr;  // kernel_projection [2 * 2 * d / conv_group, d]
    };
    bool dflash2 = false;
    int window = 0;      // context keys a block sees (sliding_window - 1), 0 = all
    int conv_group = 0;  // channels per dynamic conv coefficient
    int sel_rank = 0;
    std::vector<Conv> attn_conv, mlp_conv;  // per layer
    half *sel_proj = nullptr, *sel_pred = nullptr, *sel_succ = nullptr;
    half *coef = nullptr, *u = nullptr, *t = nullptr, *hs_proj = nullptr;  // block scratch
    float *h32 = nullptr, *f32 = nullptr;  // FP32 residual stream and sublayer output [block, d]
    float *top_vals = nullptr, *part_vals = nullptr;
    int32_t *top_ids = nullptr, *part_ids = nullptr, *d_anchor = nullptr;
    int32_t* h_anchor_id = nullptr;  // pin_anchor_id
    PinnedBuffer pin_anchor_id;
    bool lattice = false;      // DSparkOptions::lattice
    size_t pair_elems() const { return static_cast<size_t>(block - 1) * 16 * 16; }
    float* pair = nullptr;     // per proposing sequence [block - 1, 16, 16] dflash2_pair_scores
    PinnedBuffer pin_lattice;  // pair of every sequence, then top_ids [sequences * block, 16]
    bool causal =
        false;  // DFlash2 is_causal: a block row sees block keys up to its own, else the whole block
    static std::string parse_dflash2(const struct JValue& cfg, Impl& p);
    std::string upload_dflash2(const std::map<std::string, const RawTensor*>& by_name);
    std::string alloc_dflash2();
    void enqueue_propose_dflash2(cudaStream_t st_);

    // ---- NVFP4 weights (dspark_drafter_nvfp4.cpp) ----
    struct NvLayer {
        NvFP4QuantResult q, k, v, o, gate, up, down;
    };
    bool nv4 = false;
    std::vector<NvLayer> nv;
    NvFP4QuantResult nv_fc, nv_head;  // nv_head: shared with the target or uploaded
    char* nv_ws = nullptr;
    [[nodiscard]] static bool is_nvfp4(const std::map<std::string, const RawTensor*>& by_name);
    static HostNv4 host_nvfp4(const std::map<std::string, const RawTensor*>& by_name, const std::string& name,
                              int64_t rows, int64_t k);
    static void nv_check(bool served, const char* what);
    NvFP4QuantResult upload_nvfp4(const std::map<std::string, const RawTensor*>& by_name,
                                  const std::string& name, int64_t rows, int64_t k);
    std::string upload_layers_nvfp4(const std::map<std::string, const RawTensor*>& by_name);
    // y[rows, N] = x[rows, K] W^T in FP32.
    void nv_out32(const NvFP4QuantResult& w, const half* x, float* y, int rows, cudaStream_t st_) const;
    void nv_kv(size_t l, const half* x, half* k, half* v, int rows, cudaStream_t st_) const;
    void nv_qkv(size_t l, const half* x, cudaStream_t st_) const;      // into q, kb, vb
    void nv_gate_up(size_t l, const half* x, cudaStream_t st_) const;  // into gate, up
    void nv_logits(const half* x, cudaStream_t st_) const;
    void embed_row(int32_t id, half* dst) const;

    // Rows the K / V cache keeps: the window plus one append and one block when windowed.
    void compact_window(int incoming, cudaStream_t st_);
};

}  // namespace imp
