// MLA two-step KV projection (Task 2.3): kv_a = norm_out@kv_a_proj^T; latent =
// rmsnorm(kv_a[:lora]); k_rope = kv_a[lora:] shared across heads; kv_b = latent@kv_b_proj^T
// -> K=[pe|nope], V. RoPE layout: pe first in each head, matching the existing rope kernel.

#include <gtest/gtest.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "compute/gemm.h"
#include "compute/layernorm.h"
#include "compute/mla_kv_assemble.h"  // production mla_assemble_kv / mla_reorder_q
#include "compute/mla_absorb.h"       // production mla_absorbed_decode (Phase 3)
#include "compute/attention_paged.h"  // paged_attention_decode with v_head_dim
#include "core/tensor.h"
#include "test_cuda_skip.h"

#include <vector>
#include <cmath>
#include <cstdlib>
#include <random>

namespace imp {
namespace {

// ---------------------------------------------------------------------------
// Test dimensions — use the real DeepSeek-V2-Lite MLA geometry
// ---------------------------------------------------------------------------
static constexpr int kNTokens = 3;      // small batch
static constexpr int kDModel = 32;      // shrunk hidden dim (real=2048; use small for fast test)
static constexpr int kNHeads = 2;       // real=16; use 2 for fast test
static constexpr int kKvLoraRank = 16;  // real=512
static constexpr int kRopeDim = 8;      // real=64 (qk_rope_head_dim)
static constexpr int kNopeDim = 16;     // real=128 (qk_nope_head_dim)
static constexpr int kVHeadDim = 16;    // real=128
static constexpr int kKvAOut = kKvLoraRank + kRopeDim;            // 24
static constexpr int kKvBOut = kNHeads * (kNopeDim + kVHeadDim);  // 64
static constexpr int kHeadDim = kNopeDim + kRopeDim;              // 24 (full K head dim)
static constexpr float kEps = 1e-5f;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
static Tensor make_gpu_fp16(const std::vector<float>& h, std::initializer_list<int64_t> shape) {
    Tensor t;
    t.qtype = QType::F16;
    t.ndim = static_cast<int>(shape.size());
    int i = 0;
    for (auto s : shape)
        t.shape[i++] = s;
    t.compute_strides();
    t.on_device = true;
    cudaMalloc(&t.data, t.nbytes());
    std::vector<half> hh(h.size());
    for (size_t j = 0; j < h.size(); j++)
        hh[j] = __float2half(h[j]);
    cudaMemcpy(t.data, hh.data(), t.nbytes(), cudaMemcpyHostToDevice);
    return t;
}

static Tensor alloc_gpu_fp16(std::initializer_list<int64_t> shape) {
    Tensor t;
    t.qtype = QType::F16;
    t.ndim = static_cast<int>(shape.size());
    int i = 0;
    for (auto s : shape)
        t.shape[i++] = s;
    t.compute_strides();
    t.on_device = true;
    cudaMalloc(&t.data, t.nbytes());
    cudaMemset(t.data, 0, t.nbytes());
    return t;
}

static std::vector<float> read_gpu_fp16(const Tensor& t) {
    std::vector<half> hh(t.numel());
    cudaMemcpy(hh.data(), t.data, t.nbytes(), cudaMemcpyDeviceToHost);
    std::vector<float> out(t.numel());
    for (size_t j = 0; j < out.size(); j++)
        out[j] = __half2float(hh[j]);
    return out;
}

static void free_gpu(Tensor& t) {
    if (t.data) {
        cudaFree(t.data);
        t.data = nullptr;
    }
}

// ---------------------------------------------------------------------------
// CPU reference: RMSNorm (single-precision)
// ---------------------------------------------------------------------------
static void ref_rmsnorm(const float* x, const float* w, float* out, int rows, int cols, float eps) {
    for (int r = 0; r < rows; r++) {
        float ss = 0.f;
        for (int c = 0; c < cols; c++) {
            float v = x[r * cols + c];
            ss += v * v;
        }
        float inv = 1.f / std::sqrt(ss / cols + eps);
        for (int c = 0; c < cols; c++)
            out[r * cols + c] = x[r * cols + c] * inv * w[c];
    }
}

// CPU reference: FP16-precision matmul C = A@B^T with float accumulator (matches
// half-precision GEMM).
static void ref_gemm_fp16(const std::vector<float>& A, int rowsA, const std::vector<float>& B, int rowsB,
                          int K, std::vector<float>& C) {
    C.assign(rowsA * rowsB, 0.f);
    for (int m = 0; m < rowsA; m++)
        for (int n = 0; n < rowsB; n++) {
            float acc = 0.f;
            for (int k = 0; k < K; k++)
                // Convert to fp16 and back to match gemv rounding
                acc += __half2float(__float2half(A[m * K + k])) * __half2float(__float2half(B[n * K + k]));
            C[m * rowsB + n] = acc;
        }
}

// CPU reference for the MLA KV projection: inputs norm_out, kv_a_w, kv_a_norm_w, kv_b_w;
// outputs K[n,heads,head_dim] layout [pe|nope], V[n,heads,v_head_dim].
static void ref_mla_kv(const std::vector<float>& norm_out,  // [n, D]
                       const std::vector<float>& kv_a_w,    // [kv_a_out, D]
                       const std::vector<float>& kv_a_norm_w,
                       const std::vector<float>& kv_b_w,  // [kv_b_out, kv_lora_rank]
                       int n, int D,
                       std::vector<float>& K_ref,  // [n, n_heads, head_dim]
                       std::vector<float>& V_ref)  // [n, n_heads, v_head_dim]
{
    const int kva_out = kKvAOut;
    const int kva_out_proj = kKvLoraRank;
    const int rope_dim = kRopeDim;
    const int nope_dim = kNopeDim;
    const int v_head_dim = kVHeadDim;
    const int n_heads = kNHeads;
    const int head_dim = kHeadDim;

    // Step 1: kv_a = norm_out @ kv_a_w^T   [n, kva_out]
    std::vector<float> kv_a(n * kva_out);
    ref_gemm_fp16(norm_out, n, kv_a_w, kva_out, D, kv_a);

    // Step 2: split latent / k_rope
    std::vector<float> latent(n * kva_out_proj);
    std::vector<float> k_rope(n * rope_dim);
    for (int t = 0; t < n; t++) {
        for (int j = 0; j < kva_out_proj; j++)
            latent[t * kva_out_proj + j] = kv_a[t * kva_out + j];
        for (int j = 0; j < rope_dim; j++)
            k_rope[t * rope_dim + j] = kv_a[t * kva_out + kva_out_proj + j];
    }

    // Step 3: latent = rmsnorm(latent, kv_a_norm_w)
    std::vector<float> latent_n(n * kva_out_proj);
    ref_rmsnorm(latent.data(), kv_a_norm_w.data(), latent_n.data(), n, kva_out_proj, kEps);

    // Step 4: kv_b = latent_n @ kv_b_w^T   [n, kv_b_out]
    const int kv_b_out = kKvBOut;
    std::vector<float> kv_b(n * kv_b_out);
    ref_gemm_fp16(latent_n, n, kv_b_w, kv_b_out, kva_out_proj, kv_b);

    // Step 5: assemble K and V
    // kv_b layout: [n_heads * (nope_dim + v_head_dim)] per token
    // K layout: [pe(rope_dim) | nope(nope_dim)] — approach (b), pe first
    K_ref.assign(n * n_heads * head_dim, 0.f);
    V_ref.assign(n * n_heads * v_head_dim, 0.f);
    for (int t = 0; t < n; t++) {
        for (int h = 0; h < n_heads; h++) {
            const float* kv_b_h = kv_b.data() + t * kv_b_out + h * (nope_dim + v_head_dim);
            const float* nope_src = kv_b_h;
            const float* v_src = kv_b_h + nope_dim;
            const float* rope_src = k_rope.data() + t * rope_dim;

            float* k_dst = K_ref.data() + t * n_heads * head_dim + h * head_dim;
            float* v_dst = V_ref.data() + t * n_heads * v_head_dim + h * v_head_dim;

            // K = [pe | nope]
            for (int j = 0; j < rope_dim; j++)
                k_dst[j] = rope_src[j];  // pe first
            for (int j = 0; j < nope_dim; j++)
                k_dst[rope_dim + j] = nope_src[j];
            // V
            for (int j = 0; j < v_head_dim; j++)
                v_dst[j] = v_src[j];
        }
    }
}

// mla_assemble_kv/mla_reorder_q are the PRODUCTION kernels (src/compute/mla_kv_assemble.cu),
// not shadow copies: a regression in production code is caught here.

// ---------------------------------------------------------------------------
// Full MLA projection on GPU using gemm() + rmsnorm() + scatter kernel
// ---------------------------------------------------------------------------
static void run_mla_kv_gpu(const Tensor& norm_out,       // [n, D]  FP16
                           const Tensor& kv_a_w,         // [kva_out, D]  FP16
                           const Tensor& kv_a_norm_w_t,  // [kv_lora_rank]  FP16
                           const Tensor& kv_b_w,         // [kv_b_out, kv_lora_rank]  FP16
                           int n_tokens,
                           Tensor& K_out,  // [n, n_heads, head_dim]
                           Tensor& V_out,  // [n, n_heads, v_head_dim]
                           cudaStream_t stream = nullptr) {
    const int kva_out = kKvAOut;
    const int kv_lora_rank = kKvLoraRank;
    const int rope_dim = kRopeDim;
    const int n_heads = kNHeads;
    const int nope_dim = kNopeDim;
    const int v_head_dim = kVHeadDim;

    // Step 1: kv_a = norm_out @ kv_a_w^T   [n, kva_out]
    Tensor kv_a;
    kv_a.qtype = QType::F16;
    kv_a.ndim = 2;
    kv_a.shape[0] = n_tokens;
    kv_a.shape[1] = kva_out;
    kv_a.compute_strides();
    kv_a.on_device = true;
    cudaMalloc(&kv_a.data, kv_a.nbytes());

    gemm(norm_out, kv_a_w, kv_a, 1.f, 0.f, stream);

    // latent = kv_a[:, :kv_lora_rank], k_rope = kv_a[:, kv_lora_rank:], kv_a is row-major.
    // rmsnorm() needs contiguous rows, so latent is extracted into a compact buffer first.
    Tensor latent;
    latent.qtype = QType::F16;
    latent.ndim = 2;
    latent.shape[0] = n_tokens;
    latent.shape[1] = kv_lora_rank;
    latent.compute_strides();
    latent.on_device = true;
    cudaMalloc(&latent.data, latent.nbytes());

    // Extract latent: 2D memcpy (strided)
    cudaMemcpy2DAsync(latent.data,
                      kv_lora_rank * sizeof(half),  // dst pitch
                      kv_a.data,
                      kva_out * sizeof(half),       // src pitch
                      kv_lora_rank * sizeof(half),  // width in bytes
                      n_tokens, cudaMemcpyDeviceToDevice, stream);

    // k_rope: point into kv_a at offset kv_lora_rank per row — extract to compact
    Tensor k_rope;
    k_rope.qtype = QType::F16;
    k_rope.ndim = 2;
    k_rope.shape[0] = n_tokens;
    k_rope.shape[1] = rope_dim;
    k_rope.compute_strides();
    k_rope.on_device = true;
    cudaMalloc(&k_rope.data, k_rope.nbytes());
    cudaMemcpy2DAsync(k_rope.data, rope_dim * sizeof(half),
                      static_cast<const char*>(kv_a.data) + kv_lora_rank * sizeof(half),
                      kva_out * sizeof(half), rope_dim * sizeof(half), n_tokens, cudaMemcpyDeviceToDevice,
                      stream);

    // Step 3: latent = rmsnorm(latent, kv_a_norm_w)
    rmsnorm(latent, kv_a_norm_w_t, latent, kEps, stream);

    // Step 4: kv_b = latent @ kv_b_w^T   [n, kv_b_out]
    const int kv_b_out = kKvBOut;
    Tensor kv_b;
    kv_b.qtype = QType::F16;
    kv_b.ndim = 2;
    kv_b.shape[0] = n_tokens;
    kv_b.shape[1] = kv_b_out;
    kv_b.compute_strides();
    kv_b.on_device = true;
    cudaMalloc(&kv_b.data, kv_b.nbytes());
    gemm(latent, kv_b_w, kv_b, 1.f, 0.f, stream);

    // Step 5: scatter into K and V
    mla_assemble_kv(static_cast<const half*>(kv_b.data), static_cast<const half*>(k_rope.data),
                    static_cast<half*>(K_out.data), static_cast<half*>(V_out.data), n_tokens, n_heads,
                    nope_dim, v_head_dim, rope_dim, stream);

    cudaStreamSynchronize(stream);
    cudaFree(kv_a.data);
    cudaFree(latent.data);
    cudaFree(k_rope.data);
    cudaFree(kv_b.data);
}

// ---------------------------------------------------------------------------
// Test: MLAProjection.TwoStepKVMatchesCPUReference
// ---------------------------------------------------------------------------
TEST(MLAProjection, TwoStepKVMatchesCPUReference) {
    SKIP_IF_NO_CUDA();

    const int n = kNTokens;
    const int D = kDModel;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto rand_vec = [&](int sz) {
        std::vector<float> v(sz);
        for (auto& x : v)
            x = dist(rng);
        return v;
    };

    // Random weight matrices
    auto h_norm_out = rand_vec(n * D);
    auto h_kv_a_w = rand_vec(kKvAOut * D);
    auto h_kv_a_norm = rand_vec(kKvLoraRank);
    auto h_kv_b_w = rand_vec(kKvBOut * kKvLoraRank);

    // CPU reference
    std::vector<float> K_ref, V_ref;
    ref_mla_kv(h_norm_out, h_kv_a_w, h_kv_a_norm, h_kv_b_w, n, D, K_ref, V_ref);

    // Upload to GPU
    Tensor g_norm_out = make_gpu_fp16(h_norm_out, {n, D});
    Tensor g_kv_a_w = make_gpu_fp16(h_kv_a_w, {kKvAOut, D});
    // kv_a_norm_w: [kv_lora_rank] — 1D tensor used by rmsnorm
    Tensor g_kv_a_norm;
    {
        g_kv_a_norm.qtype = QType::F16;
        g_kv_a_norm.ndim = 1;
        g_kv_a_norm.shape[0] = kKvLoraRank;
        g_kv_a_norm.compute_strides();
        g_kv_a_norm.on_device = true;
        cudaMalloc(&g_kv_a_norm.data, kKvLoraRank * sizeof(half));
        std::vector<half> hh(kKvLoraRank);
        for (int i = 0; i < kKvLoraRank; i++)
            hh[i] = __float2half(h_kv_a_norm[i]);
        cudaMemcpy(g_kv_a_norm.data, hh.data(), kKvLoraRank * sizeof(half), cudaMemcpyHostToDevice);
    }
    Tensor g_kv_b_w = make_gpu_fp16(h_kv_b_w, {kKvBOut, kKvLoraRank});

    // Output buffers
    Tensor g_K = alloc_gpu_fp16({n, kNHeads, kHeadDim});
    Tensor g_V = alloc_gpu_fp16({n, kNHeads, kVHeadDim});

    run_mla_kv_gpu(g_norm_out, g_kv_a_w, g_kv_a_norm, g_kv_b_w, n, g_K, g_V);

    auto gpu_K = read_gpu_fp16(g_K);
    auto gpu_V = read_gpu_fp16(g_V);

    // Compare K
    ASSERT_EQ((int)gpu_K.size(), n * kNHeads * kHeadDim);
    for (int i = 0; i < (int)gpu_K.size(); i++) {
        EXPECT_NEAR(gpu_K[i], K_ref[i], 1e-2f)
            << "K mismatch at flat index " << i << " (token=" << (i / (kNHeads * kHeadDim))
            << " head=" << ((i / kHeadDim) % kNHeads) << " dim=" << (i % kHeadDim) << ")";
    }

    // Compare V
    ASSERT_EQ((int)gpu_V.size(), n * kNHeads * kVHeadDim);
    for (int i = 0; i < (int)gpu_V.size(); i++) {
        EXPECT_NEAR(gpu_V[i], V_ref[i], 1e-2f) << "V mismatch at flat index " << i;
    }

    // Verify pe (k_rope) is correctly replicated across all heads for token 0
    // K[t=0, h=0, 0..rope_dim) and K[t=0, h=1, 0..rope_dim) must be identical
    if (kNHeads >= 2) {
        for (int j = 0; j < kRopeDim; j++) {
            float k_h0 = gpu_K[0 * kNHeads * kHeadDim + 0 * kHeadDim + j];
            float k_h1 = gpu_K[0 * kNHeads * kHeadDim + 1 * kHeadDim + j];
            EXPECT_NEAR(k_h0, k_h1, 1e-4f) << "k_rope should be identical across heads at pe dim " << j;
        }
    }

    free_gpu(g_norm_out);
    free_gpu(g_kv_a_w);
    free_gpu(g_kv_a_norm);
    free_gpu(g_kv_b_w);
    free_gpu(g_K);
    free_gpu(g_V);
}

// If kv_a_norm_w is all-ones, latent after norm must be unit-length
// (l2-norm per row = sqrt(kv_lora_rank)).
TEST(MLAProjection, RMSNormAppliedToLatent) {
    SKIP_IF_NO_CUDA();

    const int n = 2;
    const int rank = kKvLoraRank;

    // Input: constant vector (all 1.0f)
    std::vector<float> h_input(n * rank, 1.f);
    std::vector<float> h_weight(rank, 1.f);  // identity norm weight

    Tensor g_in = make_gpu_fp16(h_input, {n, rank});
    Tensor g_out = alloc_gpu_fp16({n, rank});

    Tensor g_w;
    g_w.qtype = QType::F16;
    g_w.ndim = 1;
    g_w.shape[0] = rank;
    g_w.compute_strides();
    g_w.on_device = true;
    cudaMalloc(&g_w.data, rank * sizeof(half));
    std::vector<half> hh(rank, __float2half(1.f));
    cudaMemcpy(g_w.data, hh.data(), rank * sizeof(half), cudaMemcpyHostToDevice);

    rmsnorm(g_in, g_w, g_out, kEps, nullptr);
    cudaDeviceSynchronize();

    auto result = read_gpu_fp16(g_out);

    // For all-ones input, rmsnorm with weight=1 => out[i] = 1/rms = sqrt(rank/(rank*1+eps)) ≈ 1
    const float expected = 1.f / std::sqrt(1.f + kEps);  // rms(1,1,...) * 1 = 1*inv_rms*1
    for (int i = 0; i < n * rank; i++) {
        EXPECT_NEAR(result[i], expected, 2e-2f) << "at index " << i;
    }

    free_gpu(g_in);
    free_gpu(g_out);
    free_gpu(g_w);
}

// paged_attention_decode with v_head_dim != head_dim (MLA asymmetric QK/V) must output width
// n_heads*v_head_dim, not n_heads*head_dim, with V correctly accumulated.
// Geometry: qk_hd=12, v_hd=8, n_heads=2, n_kv_heads=2, block_size=4, n_ctx=2.
TEST(MLAAttnOutput, VHeadDimWidth) {
    SKIP_IF_NO_CUDA();

    // Small test geometry
    static constexpr int qk_hd = 12;  // QK head dim (head_dim in K cache slots)
    static constexpr int v_hd = 8;    // V head dim (output head dim)
    static constexpr int n_heads = 2;
    static constexpr int n_kv_heads = 2;
    static constexpr int block_size = 4;
    static constexpr int n_ctx = 2;  // 2 context tokens (1 KV block)
    static constexpr int batch = 1;
    static constexpr int n_blocks = 1;  // one KV block covers n_ctx tokens

    // K cache: [n_blocks, block_size, n_kv_heads, qk_hd] — slots are qk_hd-wide
    // V cache: [n_blocks, block_size, n_kv_heads, qk_hd] — over-allocated; only v_hd valid
    // This mirrors the over-allocation approach: V slots are qk_hd-sized in the pool.
    const int kv_slot_elems = n_kv_heads * qk_hd;           // elements per KV token slot
    const int kv_block_elems = block_size * kv_slot_elems;  // elements per KV block
    const int cache_elems = n_blocks * kv_block_elems;

    // Allocate K/V caches on GPU
    half* d_k_cache = nullptr;
    half* d_v_cache = nullptr;
    cudaMalloc(&d_k_cache, cache_elems * sizeof(half));
    cudaMalloc(&d_v_cache, cache_elems * sizeof(half));
    cudaMemset(d_k_cache, 0, cache_elems * sizeof(half));
    cudaMemset(d_v_cache, 0, cache_elems * sizeof(half));

    // K all-ones; V per slot/head is a distinct scaled sequence. Junk values at positions
    // v_hd..qk_hd-1 must not appear in the output.
    std::vector<half> h_k(cache_elems), h_v(cache_elems, __float2half(0.f));
    for (int i = 0; i < cache_elems; i++)
        h_k[i] = __float2half(1.0f);  // K = 1 everywhere (uniform attention weights)

    // Layout: [block][slot][kv_head][qk_hd]
    // For block=0, slot t, kv_head h, dim d:
    //   index = t * kv_slot_elems + h * qk_hd + d
    for (int t = 0; t < n_ctx; t++) {
        for (int kh = 0; kh < n_kv_heads; kh++) {
            float head_scale = (kh == 0) ? 1.0f : 10.0f;  // head 1 values are 10× bigger
            for (int d = 0; d < v_hd; d++) {
                // Valid V values: distinct per (t, kh, d)
                float val = head_scale * (float)(d + 1) * (float)(t + 1);
                h_v[t * kv_slot_elems + kh * qk_hd + d] = __float2half(val);
            }
            // Junk values at d = v_hd..qk_hd-1 (should be ignored by kernel)
            for (int d = v_hd; d < qk_hd; d++) {
                h_v[t * kv_slot_elems + kh * qk_hd + d] = __float2half(9999.0f);
            }
        }
    }
    cudaMemcpy(d_k_cache, h_k.data(), cache_elems * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_cache, h_v.data(), cache_elems * sizeof(half), cudaMemcpyHostToDevice);

    // Q: [batch=1, 1, n_heads, qk_hd] — uniform query (all 1/qk_hd for unit dot)
    const int q_elems = batch * n_heads * qk_hd;
    std::vector<half> h_q(q_elems);
    for (int i = 0; i < q_elems; i++)
        h_q[i] = __float2half(1.0f);  // Q all-ones, scale=1/sqrt(qk_hd) applied below
    half* d_q = nullptr;
    cudaMalloc(&d_q, q_elems * sizeof(half));
    cudaMemcpy(d_q, h_q.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice);

    // O: [batch=1, 1, n_heads, v_hd] — the key assertion: width is v_hd, not qk_hd
    const int o_elems = batch * n_heads * v_hd;
    half* d_o = nullptr;
    cudaMalloc(&d_o, o_elems * sizeof(half));
    cudaMemset(d_o, 0, o_elems * sizeof(half));

    // Block tables: block 0 for sequence 0
    int h_bt[1] = {0};
    int* d_bt = nullptr;
    cudaMalloc(&d_bt, sizeof(int));
    cudaMemcpy(d_bt, h_bt, sizeof(int), cudaMemcpyHostToDevice);

    // Context lens: n_ctx = 2
    int h_cl[1] = {n_ctx};
    int* d_cl = nullptr;
    cudaMalloc(&d_cl, sizeof(int));
    cudaMemcpy(d_cl, h_cl, sizeof(int), cudaMemcpyHostToDevice);

    // Build Tensor wrappers
    // Q: [1, 1, n_heads, qk_hd]
    int64_t q_shape[4] = {batch, 1, n_heads, qk_hd};
    Tensor Q_t(d_q, QType::F16, 4, q_shape, true);

    // K_cache / V_cache: [n_blocks, block_size, n_kv_heads, qk_hd]
    int64_t kv_cache_shape[4] = {n_blocks, block_size, n_kv_heads, qk_hd};
    Tensor K_c(d_k_cache, QType::F16, 4, kv_cache_shape, true);
    Tensor V_c(d_v_cache, QType::F16, 4, kv_cache_shape, true);

    // O: [1, 1, n_heads, v_hd]
    int64_t o_shape[4] = {batch, 1, n_heads, v_hd};
    Tensor O_t(d_o, QType::F16, 4, o_shape, true);

    // Scale: 1/sqrt(qk_hd) makes each Q.K dot = qk_hd * 1 * (1/sqrt(qk_hd)) = sqrt(qk_hd)
    float scale = 1.0f / sqrtf((float)qk_hd);

    // Call paged_attention_decode with v_head_dim=v_hd
    paged_attention_decode({.Q = &Q_t,
                            .K_cache = &K_c,
                            .V_cache = &V_c,
                            .O = &O_t,
                            .block_tables = d_bt,
                            .context_lens = d_cl,
                            .block_size = block_size,
                            .scale = scale,
                            .max_context_len = n_ctx,
                            .max_blocks_per_seq = 1,
                            .v_head_dim = v_hd});
    cudaDeviceSynchronize();

    // Read output — should be [batch=1, n_heads=2, v_hd=8] = 16 floats
    std::vector<half> h_o(o_elems);
    cudaMemcpy(h_o.data(), d_o, o_elems * sizeof(half), cudaMemcpyDeviceToHost);

    // Assert output size: n_heads * v_hd = 16 (not 24 = n_heads * qk_hd)
    ASSERT_EQ(o_elems, n_heads * v_hd) << "Output width must be n_heads * v_hd (" << n_heads * v_hd
                                       << "), got " << o_elems << " — expected MLA asymmetric dim";

    // Expected: uniform softmax (K=1, Q=1, scale=1/sqrt(qk_hd)) over n_ctx tokens, so
    // output[h,d] = mean_t(V[t,h,d]).
    for (int h = 0; h < n_heads; h++) {
        float head_scale = (h == 0) ? 1.0f : 10.0f;
        for (int d = 0; d < v_hd; d++) {
            float sum_v = 0.0f;
            for (int t = 0; t < n_ctx; t++)
                sum_v += head_scale * (float)(d + 1) * (float)(t + 1);
            float expected = sum_v / (float)n_ctx;
            float got = __half2float(h_o[h * v_hd + d]);
            EXPECT_NEAR(got, expected, 0.1f)
                << "head=" << h << " dim=" << d << ": expected " << expected << " got " << got;
        }
    }

    // Also assert that no junk values (9999) leaked into the output
    for (int i = 0; i < o_elems; i++) {
        float val = __half2float(h_o[i]);
        EXPECT_LT(fabsf(val), 200.0f) << "junk value leaked at output index " << i << ": " << val;
    }

    cudaFree(d_k_cache);
    cudaFree(d_v_cache);
    cudaFree(d_q);
    cudaFree(d_o);
    cudaFree(d_bt);
    cudaFree(d_cl);
}

// Prefill V-output compaction: kernels accumulate V zero-padded to head_dim, producing
// [n,heads,head_dim]; mla_compact_attn_output must compact to [n,heads,v_head_dim] per-head,
// not a naive contiguous slice.
TEST(MLAAttnOutput, PrefillCompaction) {
    SKIP_IF_NO_CUDA();

    static constexpr int n_tokens = 3;
    static constexpr int n_heads = 4;
    static constexpr int hd = 12;   // QK head dim (padded V width)
    static constexpr int v_hd = 8;  // real V head dim

    // Build hd-strided source: head h, dim d -> value (h*100 + d) for d<v_hd,
    // 7777 (junk that must be dropped) for d in [v_hd, hd).
    const int src_elems = n_tokens * n_heads * hd;
    const int dst_elems = n_tokens * n_heads * v_hd;
    // Values kept < 2048 so FP16 represents each integer exactly (the kernel is
    // a pure copy — any rounding here would be a test artifact, not a kernel bug).
    auto src_val = [](int t, int h, int d) { return (float)(t * 200 + h * 40 + d); };
    std::vector<float> h_src(src_elems);
    for (int t = 0; t < n_tokens; t++)
        for (int h = 0; h < n_heads; h++)
            for (int d = 0; d < hd; d++) {
                int idx = (t * n_heads + h) * hd + d;
                h_src[idx] = (d < v_hd) ? src_val(t, h, d) : 7777.0f;
            }

    Tensor g_src = make_gpu_fp16(h_src, {n_tokens, n_heads, hd});
    Tensor g_dst = alloc_gpu_fp16({n_tokens, n_heads, v_hd});

    mla_compact_attn_output(static_cast<const half*>(g_src.data), static_cast<half*>(g_dst.data), n_tokens,
                            n_heads, hd, v_hd, nullptr);
    cudaDeviceSynchronize();

    auto out = read_gpu_fp16(g_dst);
    ASSERT_EQ((int)out.size(), dst_elems);

    // Every compacted element must equal its source first-v_hd value; no 7777.
    for (int t = 0; t < n_tokens; t++)
        for (int h = 0; h < n_heads; h++)
            for (int d = 0; d < v_hd; d++) {
                int idx = (t * n_heads + h) * v_hd + d;
                float expected = src_val(t, h, d);
                EXPECT_NEAR(out[idx], expected, 0.5f)
                    << "compaction mismatch at t=" << t << " h=" << h << " d=" << d;
            }
    for (int i = 0; i < dst_elems; i++)
        EXPECT_LT(out[i], 7000.0f) << "junk leaked into compacted output at " << i;

    free_gpu(g_src);
    free_gpu(g_dst);
}

// Ling-3.0 head-wise gate: out[t,h,:] *= sigmoid(gate[t,h]); every head scaled by its own gate.
TEST(MLAAttnOutput, HeadGateSigmoidPerHead) {
    SKIP_IF_NO_CUDA();
    static constexpr int n_tokens = 3, n_heads = 4, v_hd = 128;
    std::vector<float> h_out(n_tokens * n_heads * v_hd), h_gate(n_tokens * n_heads);
    for (size_t i = 0; i < h_out.size(); i++)
        h_out[i] = 0.25f * static_cast<float>(static_cast<int>(i % 17) - 8);
    for (size_t i = 0; i < h_gate.size(); i++)
        h_gate[i] = -3.0f + 0.5f * static_cast<float>(i);
    Tensor g_out = make_gpu_fp16(h_out, {n_tokens, n_heads, v_hd});
    Tensor g_gate = make_gpu_fp16(h_gate, {n_tokens, n_heads});
    head_gate_sigmoid_mul(static_cast<half*>(g_out.data), static_cast<const half*>(g_gate.data), n_tokens,
                          n_heads, v_hd, nullptr);
    cudaDeviceSynchronize();
    auto out = read_gpu_fp16(g_out);
    for (int t = 0; t < n_tokens; t++)
        for (int h = 0; h < n_heads; h++) {
            const float gt = __half2float(__float2half(h_gate[t * n_heads + h]));
            const float s = 1.0f / (1.0f + std::exp(-gt));
            for (int d = 0; d < v_hd; d++) {
                const int idx = (t * n_heads + h) * v_hd + d;
                EXPECT_NEAR(out[idx], h_out[idx] * s, 2e-3f) << "t=" << t << " h=" << h << " d=" << d;
            }
        }
    free_gpu(g_out);
    free_gpu(g_gate);
}

// mla_assemble_kv with v_dst_head_dim > v_head_dim must write V into the first v_head_dim
// dims of each hd-wide head slot and zero the tail; this over-allocation lets prefill
// kernels accumulate V at head_dim.
TEST(MLAAttnOutput, PaddedVAssembleZeroesTail) {
    SKIP_IF_NO_CUDA();

    static constexpr int n = 2;
    static constexpr int n_heads = 2;
    static constexpr int nope = 4;
    static constexpr int v_hd = 3;
    static constexpr int rope = 2;
    static constexpr int hd = nope + rope;  // 6 — padded V width
    static constexpr int kvb_out = n_heads * (nope + v_hd);

    std::vector<float> h_kvb(n * kvb_out), h_rope(n * rope);
    for (int i = 0; i < n * kvb_out; i++)
        h_kvb[i] = (float)(i + 1);
    for (int i = 0; i < n * rope; i++)
        h_rope[i] = (float)(i + 1) * 0.5f;

    Tensor g_kvb = make_gpu_fp16(h_kvb, {n, kvb_out});
    Tensor g_rope = make_gpu_fp16(h_rope, {n, rope});
    Tensor g_K = alloc_gpu_fp16({n, n_heads, hd});
    Tensor g_V = alloc_gpu_fp16({n, n_heads, hd});  // padded to hd

    mla_assemble_kv(static_cast<const half*>(g_kvb.data), static_cast<const half*>(g_rope.data),
                    static_cast<half*>(g_K.data), static_cast<half*>(g_V.data), n, n_heads, nope, v_hd, rope,
                    nullptr, /*v_dst_head_dim=*/hd);
    cudaDeviceSynchronize();

    auto V = read_gpu_fp16(g_V);
    // Per head: first v_hd dims = kv_b[nope..nope+v_hd), tail [v_hd, hd) = 0.
    for (int t = 0; t < n; t++)
        for (int h = 0; h < n_heads; h++) {
            const float* kv_b_h = h_kvb.data() + t * kvb_out + h * (nope + v_hd);
            for (int d = 0; d < hd; d++) {
                float got = V[(t * n_heads + h) * hd + d];
                float expected = (d < v_hd) ? kv_b_h[nope + d] : 0.0f;
                EXPECT_NEAR(got, expected, 1e-2f) << "padded V mismatch t=" << t << " h=" << h << " d=" << d;
            }
        }

    free_gpu(g_kvb);
    free_gpu(g_rope);
    free_gpu(g_K);
    free_gpu(g_V);
}

// Real DeepSeek-V2-Lite geometry: n_heads=n_kv_heads=16, head_dim=192, v_head_dim=128.
// Regression guard: an nkv==1 assumption (removed IMP_CHECK in executor_kv_write.cu) would
// have aborted here. Exercises mla_assemble_kv -> paged_attention_decode -> mla_compact_attn_output.
TEST(MLAAttnOutput, RealGeometryNkv16) {
    SKIP_IF_NO_CUDA();

    // Real DeepSeek-V2-Lite geometry
    static constexpr int n_heads = 16;  // n_heads == n_kv_heads in Stage A
    static constexpr int n_kv_heads = 16;
    static constexpr int head_dim = 192;  // rope_dim(64) + nope_dim(128)
    static constexpr int v_head_dim = 128;
    static constexpr int nope_dim = 128;
    static constexpr int rope_dim = 64;
    static constexpr int block_size = 16;
    static constexpr int n_ctx = 4;  // 4 context tokens
    static constexpr int batch = 1;
    static constexpr int n_blocks = 1;  // one KV block covers n_ctx tokens

    // ---- Part 1: mla_assemble_kv with v_dst_head_dim=head_dim ---
    // kv_b layout: [n_ctx, n_heads * (nope_dim + v_head_dim)]
    const int kvb_stride = n_heads * (nope_dim + v_head_dim);  // 16 * 256 = 4096
    std::vector<float> h_kvb(n_ctx * kvb_stride, 0.f);
    std::vector<float> h_rope_in(n_ctx * rope_dim, 0.f);

    // Set V values: V[t][h][d] = (h+1)*(d+1)*(t+1) for d < v_head_dim
    // (nope dims set to 0.5 so K has non-trivial content but uniform dot with Q)
    for (int t = 0; t < n_ctx; t++) {
        for (int h = 0; h < n_heads; h++) {
            float* base = h_kvb.data() + t * kvb_stride + h * (nope_dim + v_head_dim);
            for (int d = 0; d < nope_dim; d++)
                base[d] = 0.5f;  // nope (K)
            for (int d = 0; d < v_head_dim; d++)
                base[nope_dim + d] = (float)(h + 1) * (float)(d + 1) * (float)(t + 1);
        }
        // k_rope: 0 (RoPE not tested here — focus on V correctness)
        for (int d = 0; d < rope_dim; d++)
            h_rope_in[t * rope_dim + d] = 0.f;
    }

    Tensor g_kvb = make_gpu_fp16(h_kvb, {n_ctx, kvb_stride});
    Tensor g_rope = make_gpu_fp16(h_rope_in, {n_ctx, rope_dim});
    Tensor g_K = alloc_gpu_fp16({n_ctx, n_heads, head_dim});
    Tensor g_V_pad = alloc_gpu_fp16({n_ctx, n_heads, head_dim});  // padded to head_dim

    mla_assemble_kv(static_cast<const half*>(g_kvb.data), static_cast<const half*>(g_rope.data),
                    static_cast<half*>(g_K.data), static_cast<half*>(g_V_pad.data), n_ctx, n_heads, nope_dim,
                    v_head_dim, rope_dim,
                    /*stream=*/nullptr, /*v_dst_head_dim=*/head_dim);
    cudaDeviceSynchronize();

    // Verify zero-padding in V: dims [v_head_dim, head_dim) must be 0.0
    {
        auto V_pad_host = read_gpu_fp16(g_V_pad);
        for (int t = 0; t < n_ctx; t++) {
            for (int h = 0; h < n_heads; h++) {
                for (int d = v_head_dim; d < head_dim; d++) {
                    float val = V_pad_host[(t * n_heads + h) * head_dim + d];
                    EXPECT_EQ(val, 0.0f) << "V tail not zeroed at t=" << t << " h=" << h << " d=" << d;
                }
            }
        }
    }

    // ---- Part 2: paged_attention_decode with nkv=16, hd=192, vhd=128 ---
    // Build KV cache from assembled K/V (copy per-token into paged layout)
    // Cache layout: [n_blocks, block_size, n_kv_heads, head_dim]
    const int kv_block_elems = block_size * n_kv_heads * head_dim;
    const int cache_total = n_blocks * kv_block_elems;
    half* d_k_cache = nullptr;
    half* d_v_cache = nullptr;
    cudaMalloc(&d_k_cache, cache_total * sizeof(half));
    cudaMalloc(&d_v_cache, cache_total * sizeof(half));
    cudaMemset(d_k_cache, 0, cache_total * sizeof(half));
    cudaMemset(d_v_cache, 0, cache_total * sizeof(half));

    // Copy assembled K/V into paged cache slots for each token
    auto K_host = read_gpu_fp16(g_K);
    auto V_host = read_gpu_fp16(g_V_pad);
    std::vector<half> k_cache_h(cache_total, __float2half(0.f));
    std::vector<half> v_cache_h(cache_total, __float2half(0.f));
    for (int t = 0; t < n_ctx; t++) {
        for (int h = 0; h < n_kv_heads; h++) {
            for (int d = 0; d < head_dim; d++) {
                // paged layout: block[0], slot[t], kv_head[h], dim[d]
                int paged_idx = t * n_kv_heads * head_dim + h * head_dim + d;
                int src_idx = (t * n_heads + h) * head_dim + d;
                k_cache_h[paged_idx] = __float2half(K_host[src_idx]);
                v_cache_h[paged_idx] = __float2half(V_host[src_idx]);
            }
        }
    }
    cudaMemcpy(d_k_cache, k_cache_h.data(), cache_total * sizeof(half), cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_cache, v_cache_h.data(), cache_total * sizeof(half), cudaMemcpyHostToDevice);

    // Q all-ones: with K nope=0.5 and rope=0, dot products are equal across tokens
    // (uniform attention via the scale factor).
    const int q_elems = batch * n_heads * head_dim;
    std::vector<half> h_q_dec(q_elems, __float2half(1.0f));
    half* d_q_dec = nullptr;
    cudaMalloc(&d_q_dec, q_elems * sizeof(half));
    cudaMemcpy(d_q_dec, h_q_dec.data(), q_elems * sizeof(half), cudaMemcpyHostToDevice);

    // Output: [batch=1, 1, n_heads, v_head_dim] = 16*128 = 2048 halfs
    const int o_elems = batch * n_heads * v_head_dim;
    half* d_o_dec = nullptr;
    cudaMalloc(&d_o_dec, o_elems * sizeof(half));
    cudaMemset(d_o_dec, 0, o_elems * sizeof(half));

    int h_bt[1] = {0};
    int h_cl[1] = {n_ctx};
    int* d_bt = nullptr;
    int* d_cl = nullptr;
    cudaMalloc(&d_bt, sizeof(int));
    cudaMalloc(&d_cl, sizeof(int));
    cudaMemcpy(d_bt, h_bt, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cl, h_cl, sizeof(int), cudaMemcpyHostToDevice);

    int64_t q_shape[4] = {batch, 1, n_heads, head_dim};
    int64_t kv_shape[4] = {n_blocks, block_size, n_kv_heads, head_dim};
    int64_t o_shape[4] = {batch, 1, n_heads, v_head_dim};
    Tensor Q_dec(d_q_dec, QType::F16, 4, q_shape, true);
    Tensor K_c(d_k_cache, QType::F16, 4, kv_shape, true);
    Tensor V_c(d_v_cache, QType::F16, 4, kv_shape, true);
    Tensor O_dec(d_o_dec, QType::F16, 4, o_shape, true);

    float scale = 1.0f / sqrtf((float)head_dim);
    paged_attention_decode({.Q = &Q_dec,
                            .K_cache = &K_c,
                            .V_cache = &V_c,
                            .O = &O_dec,
                            .block_tables = d_bt,
                            .context_lens = d_cl,
                            .block_size = block_size,
                            .scale = scale,
                            .max_context_len = n_ctx,
                            .max_blocks_per_seq = 1,
                            .v_head_dim = v_head_dim});
    cudaDeviceSynchronize();

    // Verify decode output dimensions and values
    ASSERT_EQ(o_elems, n_heads * v_head_dim);

    std::vector<half> h_o_dec(o_elems);
    cudaMemcpy(h_o_dec.data(), d_o_dec, o_elems * sizeof(half), cudaMemcpyDeviceToHost);

    // With uniform softmax (equal K dots), output[h][d] = (1/n_ctx) * sum_t(V[t][h][d])
    //   = (h+1)*(d+1) * (sum_t(t+1)) / n_ctx
    //   = (h+1)*(d+1) * (n_ctx*(n_ctx+1)/2) / n_ctx
    float t_avg = (float)(n_ctx + 1) / 2.0f;  // average of (1,2,...,n_ctx)
    for (int h = 0; h < n_heads; h++) {
        for (int d = 0; d < v_head_dim; d++) {
            float expected = (float)(h + 1) * (float)(d + 1) * t_avg;
            float got = __half2float(h_o_dec[h * v_head_dim + d]);
            // FP16 tolerance scales with magnitude; clamp large values loosely
            float tol = std::max(1.0f, 0.02f * fabsf(expected));
            EXPECT_NEAR(got, expected, tol)
                << "decode: head=" << h << " dim=" << d << " expected=" << expected << " got=" << got;
        }
    }

    // Part 3: mla_compact_attn_output on simulated prefill output (real values in the first
    // v_head_dim dims, zero tail), reusing g_V_pad as the hd-strided attention output.
    const int compact_elems = n_ctx * n_heads * v_head_dim;
    half* d_compact = nullptr;
    cudaMalloc(&d_compact, compact_elems * sizeof(half));
    cudaMemset(d_compact, 0, compact_elems * sizeof(half));

    mla_compact_attn_output(static_cast<const half*>(g_V_pad.data), d_compact, n_ctx, n_heads, head_dim,
                            v_head_dim, nullptr);
    cudaDeviceSynchronize();

    std::vector<half> h_compact(compact_elems);
    cudaMemcpy(h_compact.data(), d_compact, compact_elems * sizeof(half), cudaMemcpyDeviceToHost);

    // Compact output must match the first v_head_dim dims of V_host per head
    for (int t = 0; t < n_ctx; t++) {
        for (int h = 0; h < n_heads; h++) {
            for (int d = 0; d < v_head_dim; d++) {
                int compact_idx = (t * n_heads + h) * v_head_dim + d;
                int src_idx = (t * n_heads + h) * head_dim + d;
                float expected = V_host[src_idx];
                float got = __half2float(h_compact[compact_idx]);
                EXPECT_NEAR(got, expected, 0.02f * fabsf(expected) + 0.5f)
                    << "compact: t=" << t << " h=" << h << " d=" << d << " expected=" << expected
                    << " got=" << got;
            }
        }
    }

    // Cleanup
    free_gpu(g_kvb);
    free_gpu(g_rope);
    free_gpu(g_K);
    free_gpu(g_V_pad);
    cudaFree(d_k_cache);
    cudaFree(d_v_cache);
    cudaFree(d_q_dec);
    cudaFree(d_o_dec);
    cudaFree(d_bt);
    cudaFree(d_cl);
    cudaFree(d_compact);
}

// #2374: MLA decode over the zero-padded V cache runs symmetric (HD 192, split-K) + compaction
// and must match the asymmetric generic kernel. Tolerance 1e-2 abs, not bit-identity: split-K
// sums the context in a different order (10 splits here), so FP32 accumulators differ.
TEST(MLAAttnOutput, PaddedSymmetricSplitKMatchesGeneric) {
    SKIP_IF_NO_CUDA();

    static constexpr int nh = 16, nkv = 16, hd = 192, vhd = 128, bs = 16;
    static constexpr int batch = 2, blocks_per_seq = 40, n_blocks = batch * blocks_per_seq;
    const int ctx[batch] = {blocks_per_seq * bs - 5, 23 * bs + 3};

    std::mt19937 rng(2374);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    const size_t cache_elems = static_cast<size_t>(n_blocks) * bs * nkv * hd;
    std::vector<float> h_k(cache_elems), h_v(cache_elems), h_q(batch * nh * hd);
    for (size_t i = 0; i < cache_elems; i++) {
        h_k[i] = u(rng);
        h_v[i] = (static_cast<int>(i % hd) < vhd) ? u(rng) : 0.f;  // zero tail, as mla_assemble_kv writes
    }
    for (auto& x : h_q)
        x = u(rng);
    // Seq 0 walks its blocks in reverse, seq 1 forward: block tables must be honoured.
    std::vector<int> h_bt(batch * blocks_per_seq);
    for (int b = 0; b < blocks_per_seq; b++) {
        h_bt[b] = blocks_per_seq - 1 - b;
        h_bt[blocks_per_seq + b] = blocks_per_seq + b;
    }

    Tensor K_c = make_gpu_fp16(h_k, {n_blocks, bs, nkv, hd});
    Tensor V_c = make_gpu_fp16(h_v, {n_blocks, bs, nkv, hd});
    Tensor Q = make_gpu_fp16(h_q, {batch, 1, nh, hd});
    Tensor O_ref = alloc_gpu_fp16({batch, 1, nh, vhd});
    Tensor O_fast = alloc_gpu_fp16({batch, 1, nh, vhd});
    Tensor O_full = alloc_gpu_fp16({batch, nh, hd});
    int* d_bt = nullptr;
    int* d_cl = nullptr;
    cudaMalloc(&d_bt, h_bt.size() * sizeof(int));
    cudaMalloc(&d_cl, batch * sizeof(int));
    cudaMemcpy(d_bt, h_bt.data(), h_bt.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_cl, ctx, batch * sizeof(int), cudaMemcpyHostToDevice);
    const float scale = 1.0f / sqrtf(static_cast<float>(hd));
    const int max_ctx = ctx[0];

    // Reference: asymmetric call, the generic kernel (split-K is off for vhd != hd).
    PagedDecodeTensorArgs args{.Q = &Q,
                               .K_cache = &K_c,
                               .V_cache = &V_c,
                               .O = &O_ref,
                               .block_tables = d_bt,
                               .context_lens = d_cl,
                               .block_size = bs,
                               .scale = scale,
                               .max_context_len = max_ctx,
                               .max_blocks_per_seq = blocks_per_seq,
                               .v_head_dim = vhd};
    paged_attention_decode(args);

    // Fast path: symmetric HD 192 with split-K scratch for up to 64 splits.
    void* d_splitk = nullptr;
    const size_t splitk_bytes = static_cast<size_t>(batch) * nh * 64 * (2 + hd) * sizeof(float);
    cudaMalloc(&d_splitk, splitk_bytes);
    args.O = &O_fast;  // the same fields through the padded route, split-K on
    args.splitk = {.ptr = d_splitk, .size = splitk_bytes};
    paged_attention_decode_mla_padded(args, static_cast<half*>(O_full.data), O_full.numel());
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    auto ref = read_gpu_fp16(O_ref);
    auto fast = read_gpu_fp16(O_fast);
    float max_diff = 0.f;
    for (size_t i = 0; i < ref.size(); i++) {
        const float d = fabsf(ref[i] - fast[i]);
        max_diff = std::max(max_diff, d);
        EXPECT_NEAR(fast[i], ref[i], 1e-2f) << "i=" << i;
    }
    // Different summation order proves the split-K kernel ran, not the generic one.
    EXPECT_GT(max_diff, 0.f) << "fast path bit-identical to the generic kernel: split-K did not engage";

    free_gpu(K_c);
    free_gpu(V_c);
    free_gpu(Q);
    free_gpu(O_ref);
    free_gpu(O_fast);
    free_gpu(O_full);
    cudaFree(d_bt);
    cudaFree(d_cl);
    cudaFree(d_splitk);
}

// Phase 3 equivalence: mla_absorbed_decode must match the materialized formulation
// (a mathematically equivalent reformulation). CPU fp32 materialized reference vs GPU
// absorbed kernel, cosine similarity > 0.999 per head.
TEST(MLAAbsorb, MatchesMaterializedReference) {
    SKIP_IF_NO_CUDA();

    static constexpr int nh = 2;
    static constexpr int kv_lora = 16;
    static constexpr int rope_dim = 8;
    static constexpr int nope_dim = 16;
    static constexpr int v_hd = 16;
    static constexpr int hd = rope_dim + nope_dim;    // 24
    static constexpr int head_out = nope_dim + v_hd;  // 32 kv_b rows/head
    static constexpr int ctx = 5;
    static constexpr int max_seq = 8;
    const float scale = 1.0f / std::sqrt((float)hd);

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    auto rand_vec = [&](int n) {
        std::vector<float> v(n);
        for (auto& x : v)
            x = dist(rng);
        return v;
    };

    // q: [nh, hd] = [pe(rope_dim)|nope(nope_dim)]
    std::vector<float> h_q = rand_vec(nh * hd);
    // kv_b: [nh*head_out, kv_lora] row-major (W_UK rows then W_UV rows per head)
    std::vector<float> h_kvb = rand_vec(nh * head_out * kv_lora);
    // latent cache: [max_seq, kv_lora + rope_dim] — only first ctx rows valid
    const int width = kv_lora + rope_dim;
    std::vector<float> h_cache(max_seq * width, 0.0f);
    {
        std::vector<float> tmp = rand_vec(ctx * width);
        for (int i = 0; i < ctx * width; i++)
            h_cache[i] = tmp[i];
    }

    // ---- CPU materialized reference ----
    std::vector<float> ref(nh * v_hd, 0.0f);
    for (int h = 0; h < nh; h++) {
        const float* WUK = h_kvb.data() + (size_t)h * head_out * kv_lora;               // [nope, kv_lora]
        const float* WUV = h_kvb.data() + ((size_t)h * head_out + nope_dim) * kv_lora;  // [v, kv_lora]
        const float* q_pe = h_q.data() + (size_t)h * hd;
        const float* q_nope = q_pe + rope_dim;
        std::vector<float> scores(ctx);
        for (int t = 0; t < ctx; t++) {
            const float* lat = h_cache.data() + (size_t)t * width;
            const float* kr = lat + kv_lora;
            // k_nope[t][j] = sum_c lat[c]*WUK[j][c]; score += q_nope[j]*k_nope[t][j]
            float s = 0.0f;
            for (int j = 0; j < nope_dim; j++) {
                float kn = 0.0f;
                for (int c = 0; c < kv_lora; c++)
                    kn += lat[c] * WUK[(size_t)j * kv_lora + c];
                s += q_nope[j] * kn;
            }
            for (int i = 0; i < rope_dim; i++)
                s += q_pe[i] * kr[i];
            scores[t] = s * scale;
        }
        float mx = scores[0];
        for (int t = 1; t < ctx; t++)
            mx = std::max(mx, scores[t]);
        float sum = 0.0f;
        for (int t = 0; t < ctx; t++) {
            scores[t] = std::exp(scores[t] - mx);
            sum += scores[t];
        }
        for (int t = 0; t < ctx; t++)
            scores[t] /= sum;
        // out[d] = sum_t p[t] * v[t][d]; v[t][d] = sum_c lat[c]*WUV[d][c]
        for (int d = 0; d < v_hd; d++) {
            float acc = 0.0f;
            for (int t = 0; t < ctx; t++) {
                const float* lat = h_cache.data() + (size_t)t * width;
                float vd = 0.0f;
                for (int c = 0; c < kv_lora; c++)
                    vd += lat[c] * WUV[(size_t)d * kv_lora + c];
                acc += scores[t] * vd;
            }
            ref[h * v_hd + d] = acc;
        }
    }

    // ---- GPU absorbed kernel ----
    Tensor g_q = make_gpu_fp16(h_q, {nh, hd});
    Tensor g_kvb = make_gpu_fp16(h_kvb, {nh * head_out, kv_lora});
    Tensor g_cache = make_gpu_fp16(h_cache, {max_seq, width});
    Tensor g_out = alloc_gpu_fp16({nh, v_hd});
    float* d_scores = nullptr;
    cudaMalloc(&d_scores, (size_t)nh * max_seq * sizeof(float));
    int* d_cl = nullptr;
    cudaMalloc(&d_cl, sizeof(int));
    int h_cl = ctx;
    cudaMemcpy(d_cl, &h_cl, sizeof(int), cudaMemcpyHostToDevice);

    mla_absorbed_decode({.q = static_cast<const half*>(g_q.data),
                         .kv_b = static_cast<const half*>(g_kvb.data),
                         .cache = static_cast<const half*>(g_cache.data),
                         .out = static_cast<half*>(g_out.data),
                         .scores = d_scores,
                         .context_lens = d_cl,
                         .n_heads = nh,
                         .head_dim = hd,
                         .rope_dim = rope_dim,
                         .nope_dim = nope_dim,
                         .kv_lora_rank = kv_lora,
                         .v_head_dim = v_hd,
                         .max_seq = max_seq,
                         .scale = scale,
                         .stream = nullptr});
    cudaDeviceSynchronize();

    auto got = read_gpu_fp16(g_out);
    ASSERT_EQ((int)got.size(), nh * v_hd);

    // Per-head cosine similarity > 0.999.
    for (int h = 0; h < nh; h++) {
        double dot = 0, na = 0, nb = 0;
        for (int d = 0; d < v_hd; d++) {
            float a = got[h * v_hd + d];
            float b = ref[h * v_hd + d];
            dot += (double)a * b;
            na += (double)a * a;
            nb += (double)b * b;
        }
        double cos = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        EXPECT_GT(cos, 0.999) << "absorbed vs materialized cosine too low for head " << h << " (cos=" << cos
                              << ")";
    }

    free_gpu(g_q);
    free_gpu(g_kvb);
    free_gpu(g_cache);
    free_gpu(g_out);
    cudaFree(d_scores);
    cudaFree(d_cl);
}

}  // namespace
}  // namespace imp
