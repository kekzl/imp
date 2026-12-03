#include "vision/vision_encoder.h"
#include "vision/deepstack_inject.h"
#include "vision/gemma4v_encoder_kernels.h"
#include "memory/engine_arena.h"
#include "compute/gemm_lt_ex.h"
#include "compute/warp_reduce.cuh"
#include "memory/vram_allocator.h"
#include "core/cublas_check.h"
#include "core/logging.h"
#include "core/process_diag.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cfloat>
#include <cmath>
#include <vector>

namespace imp {

// ---- Helper: cuBLAS GEMM  C = alpha * A @ B^T ----
// A: [M, K], B: [N, K], C: [M, N]  (row-major)
static void vision_gemm(const half* A, const half* B, half* C, int M, int N, int K, float alpha, float beta,
                        cudaStream_t stream) {
    // FP32 accumulation (FP16 in/out): the FFN down-projection sums thousands of terms; FP16
    // accumulation overflows for high-magnitude tokens (inf, then RMSNorm turns inf*0 into
    // NaN). alpha/beta must be float for COMPUTE_32F.
    float f_alpha = alpha;
    float f_beta = beta;

    // cuBLAS uses column-major, so we compute C^T = B @ A^T
    // C^T [N, M] = B [N, K] @ A^T [K, M]
    IMP_CUBLAS_CHECK_LOG(lt_gemm_ex({.transa = CUBLAS_OP_T,  // A^T
                                     .transb = CUBLAS_OP_N,  // B
                                     .m = N,                 // m, n, k in col-major terms
                                     .n = M,
                                     .k = K,
                                     .alpha = &f_alpha,
                                     .A = B,  // B [N, K] col-major stride = K
                                     .a_type = CUDA_R_16F,
                                     .lda = K,
                                     .B = A,  // A [M, K] col-major stride = K
                                     .b_type = CUDA_R_16F,
                                     .ldb = K,
                                     .beta = &f_beta,
                                     .C = C,  // C [M, N] col-major stride = N
                                     .c_type = CUDA_R_16F,
                                     .ldc = N,
                                     .compute = CUBLAS_COMPUTE_32F,
                                     .stream = stream}));
}

// ======================================================================
//  CUDA Kernels
// ======================================================================

// Extract patches: [3, H, W] -> [num_patches, patch_size*patch_size*3]
__global__ void extract_patches_kernel(const half* __restrict__ pixels,  // [3, H, W]
                                       half* __restrict__ patches,       // [num_patches, patch_dim]
                                       int H, int W, int patch_size, int grid_h, int grid_w, int patch_dim) {
    int patch_idx = blockIdx.x;
    int tid = threadIdx.x;

    int py = patch_idx / grid_w;
    int px = patch_idx % grid_w;
    int y0 = py * patch_size;
    int x0 = px * patch_size;

    // Each thread copies one element of the flattened patch
    for (int i = tid; i < patch_dim; i += blockDim.x) {
        int c = i / (patch_size * patch_size);
        int rem = i % (patch_size * patch_size);
        int dy = rem / patch_size;
        int dx = rem % patch_size;

        int y = y0 + dy;
        int x = x0 + dx;
        half val = pixels[(c * H * W) + (y * W) + x];
        patches[(patch_idx * patch_dim) + i] = val;
    }
}

// Standard LayerNorm: out = (x - mean) / sqrt(var + eps) * weight + bias
__global__ void vision_layernorm_kernel(const half* __restrict__ x, const half* __restrict__ weight,
                                        const half* __restrict__ bias, half* __restrict__ out, int D,
                                        float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const half* x_row = x + (static_cast<int64_t>(row) * D);
    half* o_row = out + (static_cast<int64_t>(row) * D);

    // Compute mean
    __shared__ float s_buf[32];
    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x)
        sum += __half2float(x_row[i]);
    float mean = block_reduce_sum(sum, s_buf) / D;

    // Compute variance
    float var_sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = __half2float(x_row[i]) - mean;
        var_sum += v * v;
    }
    float inv_std = rsqrtf((block_reduce_sum(var_sum, s_buf) / D) + eps);

    // Normalize + scale + bias
    for (int i = tid; i < D; i += blockDim.x) {
        float v = (__half2float(x_row[i]) - mean) * inv_std;
        v = (v * __half2float(weight[i])) + __half2float(bias[i]);
        o_row[i] = __float2half(v);
    }
}

// RMSNorm: out = x / sqrt(mean(x^2) + eps) * weight
__global__ void vision_rmsnorm_kernel(const half* __restrict__ x, const half* __restrict__ weight,
                                      half* __restrict__ out, int D, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;

    const half* x_row = x + (static_cast<int64_t>(row) * D);
    half* o_row = out + (static_cast<int64_t>(row) * D);

    __shared__ float s_buf[32];
    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = __half2float(x_row[i]);
        ss += v * v;
    }
    float inv_rms = rsqrtf((block_reduce_sum(ss, s_buf) / D) + eps);

    for (int i = tid; i < D; i += blockDim.x) {
        float v = __half2float(x_row[i]) * inv_rms * __half2float(weight[i]);
        o_row[i] = __float2half(v);
    }
}

// Add bias: x[row, i] += bias[i]
__global__ void add_bias_kernel(half* __restrict__ x, const half* __restrict__ bias, int N, int D) {
    int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (idx >= N * D)
        return;
    int col = idx % D;
    x[idx] = __float2half(__half2float(x[idx]) + __half2float(bias[col]));
}

// Element-wise add: out = a + b
__global__ void add_tensors_kernel(const half* __restrict__ a, const half* __restrict__ b,
                                   half* __restrict__ out, int N) {
    int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (idx >= N)
        return;
    out[idx] = __float2half(__half2float(a[idx]) + __half2float(b[idx]));
}

// GELU tanh approximation: gelu(x) = 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))
__global__ void gelu_tanh_kernel(half* __restrict__ x, int N) {
    int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (idx >= N)
        return;
    float v = __half2float(x[idx]);
    float c = 0.7978845608f;  // sqrt(2/pi)
    float inner = c * (v + (0.044715f * v * v * v));
    float gelu = 0.5f * v * (1.0f + tanhf(inner));
    x[idx] = __float2half(gelu);
}

// Non-causal row-wise softmax for attention scores
// scores: [num_heads, num_patches, num_patches]
// Each block handles one row.
__global__ void softmax_2d_kernel(half* __restrict__ scores, int cols) {
    int row = blockIdx.x;  // flattened: head * num_patches + patch
    int tid = threadIdx.x;

    half* row_ptr = scores + (static_cast<int64_t>(row) * cols);

    __shared__ float s_buf[32];

    // Find max
    float max_val = -FLT_MAX;
    for (int j = tid; j < cols; j += blockDim.x)
        max_val = fmaxf(max_val, __half2float(row_ptr[j]));
    max_val = block_reduce_max(max_val, s_buf);

    // Exp and sum
    float sum = 0.0f;
    for (int j = tid; j < cols; j += blockDim.x) {
        float e = expf(__half2float(row_ptr[j]) - max_val);
        row_ptr[j] = __float2half(e);
        sum += e;
    }
    float inv_sum = 1.0f / block_reduce_sum(sum, s_buf);

    // Normalize
    for (int j = tid; j < cols; j += blockDim.x)
        row_ptr[j] = __float2half(__half2float(row_ptr[j]) * inv_sum);
}

// Average pool: [grid_h, grid_w, D] -> [grid_h/pool, grid_w/pool, D]
// Input: [num_patches, D] interpreted as [grid_h, grid_w, D]
__global__ void avg_pool_spatial_kernel(const half* __restrict__ in,  // [grid_h, grid_w, D]
                                        half* __restrict__ out,       // [out_h, out_w, D]
                                        int grid_h, int grid_w, int D, int pool, int out_h, int out_w) {
    int out_idx = blockIdx.x;  // output spatial index
    int tid = threadIdx.x;

    int oy = out_idx / out_w;
    int ox = out_idx % out_w;

    for (int d = tid; d < D; d += blockDim.x) {
        float sum = 0.0f;
        int count = 0;
        for (int py = 0; py < pool; py++) {
            for (int px = 0; px < pool; px++) {
                int iy = (oy * pool) + py;
                int ix = (ox * pool) + px;
                if (iy < grid_h && ix < grid_w) {
                    sum += __half2float(in[(((iy * grid_w) + ix) * D) + d]);
                    count++;
                }
            }
        }
        out[(out_idx * D) + d] = __float2half(sum / count);
    }
}

// RMSNorm over contiguous rows of width D, optional weight (null = no weight).
// Used by gemma4v for per-head q/k/v norm (D=head_dim, n_rows=np*nh) and the
// weightless pre-projection norm (D=hidden, n_rows=n_tokens).
__global__ void vision_rmsnorm_opt_kernel(const half* __restrict__ x, const half* __restrict__ weight,
                                          half* __restrict__ out, int D, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const half* x_row = x + (static_cast<int64_t>(row) * D);
    half* o_row = out + (static_cast<int64_t>(row) * D);

    __shared__ float s_buf[32];
    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = __half2float(x_row[i]);
        ss += v * v;
    }
    float inv_rms = rsqrtf((block_reduce_sum(ss, s_buf) / D) + eps);

    for (int i = tid; i < D; i += blockDim.x) {
        float v = __half2float(x_row[i]) * inv_rms;
        if (weight)
            v *= __half2float(weight[i]);
        o_row[i] = __float2half(v);
    }
}

// 2D axial NEOX RoPE for gemma4v vision attention. qk: [np, nh, head_dim].
// The head_dim is split in half: first half rotated by the patch column (pos_x),
// second half by the patch row (pos_y); each half is NEOX (pairs i, i+half/2).
__global__ void vision_rope2d_neox_kernel(half* __restrict__ qk, const int* __restrict__ pos_x,
                                          const int* __restrict__ pos_y, int np, int nh, int head_dim,
                                          float base) {
    int half_dim = head_dim / 2;       // dims rotated per axis
    int pairs = half_dim / 2;          // rotation pairs per axis
    int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
    int total = np * nh * pairs;
    if (idx >= total)
        return;
    int j = idx % pairs;          // 0..pairs-1
    int hp = idx / pairs;         // patch*nh + head
    int p = hp / nh;
    half* vec = qk + (static_cast<int64_t>(hp) * head_dim);

    float inv = powf(base, -2.0f * j / half_dim);
    // first half: column position
    {
        float ang = pos_x[p] * inv;
        float c = cosf(ang), s = sinf(ang);
        float a = __half2float(vec[j]);
        float b = __half2float(vec[j + pairs]);
        vec[j] = __float2half((a * c) - (b * s));
        vec[j + pairs] = __float2half((a * s) + (b * c));
    }
    // second half: row position
    {
        int o = half_dim;
        float ang = pos_y[p] * inv;
        float c = cosf(ang), s = sinf(ang);
        float a = __half2float(vec[o + j]);
        float b = __half2float(vec[o + j + pairs]);
        vec[o + j] = __float2half((a * c) - (b * s));
        vec[o + j + pairs] = __float2half((a * s) + (b * c));
    }
}

// gemma4v projector tail fused in FP32: out = rmsnorm((x*scale_factor - std_bias)*std_scale).
// Gemma vision activations are large (absmax ~3000); the sqrt(D) scale would overflow FP16
// if materialized, so the whole tail runs in FP32 registers, only the RMS-normalized
// (small) result is written back as FP16.
__global__ void gemma4v_tail_norm_kernel(const float* __restrict__ x, const half* __restrict__ std_bias,
                                         const half* __restrict__ std_scale, half* __restrict__ out, int D,
                                         float scale_factor, float eps) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    const float* x_row = x + (static_cast<int64_t>(row) * D);
    half* o_row = out + (static_cast<int64_t>(row) * D);
    extern __shared__ float sv[];  // [D] FP32 scratch
    __shared__ float s_buf[32];
    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = x_row[i] * scale_factor;
        if (std_bias && std_scale)
            v = (v - __half2float(std_bias[i])) * __half2float(std_scale[i]);
        sv[i] = v;
        ss += v * v;
    }
    float inv = rsqrtf((block_reduce_sum(ss, s_buf) / D) + eps);
    for (int i = tid; i < D; i += blockDim.x)
        o_row[i] = __float2half(sv[i] * inv);
}

// Element-wise multiply: out = a * b (GeGLU gate combine).
__global__ void mul_tensors_kernel(const half* __restrict__ a, const half* __restrict__ b,
                                   half* __restrict__ out, int N) {
    int idx = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (idx >= N)
        return;
    out[idx] = __float2half(__half2float(a[idx]) * __half2float(b[idx]));
}

// Optimized version: one block per vision token position
__global__ void replace_vision_embeddings_v2_kernel(half* __restrict__ hidden,
                                                    const int32_t* __restrict__ token_ids,
                                                    const half* __restrict__ vision_emb, int vision_token_id,
                                                    int vision_token_id2, int n_tokens, int d_model,
                                                    int n_vision_tokens, int emb_offset) {
    // blockIdx.x = vision token index within THIS call's token span. Under
    // chunked prefill that span is one chunk, so the embedding this position
    // wants sits `emb_offset` further into the buffer.
    int vision_idx = blockIdx.x;
    int emb_idx = vision_idx + emb_offset;
    if (emb_idx >= n_vision_tokens)
        return;

    // Find the vision_idx-th placeholder of either id (rows are in prompt order across both)
    int count = 0;
    int token_pos = -1;
    for (int i = 0; i < n_tokens; i++) {
        const int32_t t = token_ids[i];
        if (t == vision_token_id || (vision_token_id2 >= 0 && t == vision_token_id2)) {
            if (count == vision_idx) {
                token_pos = i;
                break;
            }
            count++;
        }
    }
    if (token_pos < 0)
        return;

    // Copy vision embedding into hidden state
    for (int d = threadIdx.x; d < d_model; d += blockDim.x) {
        hidden[(token_pos * d_model) + d] = vision_emb[(emb_idx * d_model) + d];
    }
}

// ======================================================================
//  VisionEncoder implementation
// ======================================================================

VisionEncoder::~VisionEncoder() { free_buffers(); }

// The workspace is T2 arena slices; the arena releases wholesale on close, so
// this only drops pointers. Freeing them individually would hand arena memory
// back to the driver.
void VisionEncoder::free_buffers() {
    d_patches_ = d_hidden_ = d_residual_ = {};
    d_q_ = d_k_ = d_v_ = d_attn_out_ = {};
    d_attn_scores_ = d_ffn_ = d_pooled_ = d_gate_ = {};
    d_pos_x_ = d_pos_y_ = {};
    d_resid32_ = d_proj32_ = {};
    taken_bytes_ = 0;
}

size_t VisionEncoder::demand_bytes(const VisionConfig& cfg) {
    const int64_t np = cfg.max_patches();  // gemma4v aspect budget: 280 tokens -> 2520 patches
    const int64_t hd = cfg.hidden_size;
    const int64_t ff = cfg.intermediate_size;
    const int64_t nh = cfg.num_heads;
    const int64_t pd = static_cast<int64_t>(cfg.patch_size) * cfg.patch_size * 3;
    size_t total = static_cast<size_t>(np * pd) * sizeof(half);          // patches
    total += static_cast<size_t>(np * hd) * sizeof(half) * 6;            // hidden,residual,q,k,v,attn_out
    total += static_cast<size_t>(nh * np * np) * sizeof(half);           // attn scores
    total += static_cast<size_t>(np * ff) * sizeof(half);                // ffn
    total += static_cast<size_t>(cfg.max_image_tokens() * hd) * sizeof(half);  // pooled
    if (cfg.is_gemma4v) {
        total += static_cast<size_t>(np * ff) * sizeof(half);            // geglu gate
        total += static_cast<size_t>(np) * sizeof(int) * 2;              // axial pos x/y
        total += static_cast<size_t>(np * hd) * sizeof(float) * 2;       // FP32 residual + projection out
    }
    return total;
}

bool VisionEncoder::init(const VisionModel& model, int lm_d_model, cudaStream_t stream) {
    model_ = &model;
    lm_d_model_ = lm_d_model;
    taken_bytes_ = 0;

    const auto& cfg = model.config;
    int np = cfg.max_patches();                    // 4096; gemma4v aspect budget 2520
    int hd = cfg.hidden_size;                      // 1152
    int ff = cfg.intermediate_size;                // 4304
    int nh = cfg.num_heads;                        // 16
    int pd = cfg.patch_size * cfg.patch_size * 3;  // 588

    auto take = [this](size_t bytes) -> StableSpan<std::byte> {
        StableSpan<std::byte> slab = engine_arena().take_bytes(bytes);
        if (slab.empty()) {
            IMP_LOG_ERROR("Vision encoder: engine arena exhausted for %zu bytes — the arena was "
                          "reserved without this encoder",
                          bytes);
            return {};
        }
        taken_bytes_ += bytes;
        return slab;
    };
    auto alloc = [&take](StableSpan<half>& ptr, size_t n) -> bool {
        ptr = take(n * sizeof(half)).as<half>();
        return ptr.data() != nullptr;
    };

    if (!alloc(d_patches_, static_cast<int64_t>(np) * pd) ||
        !alloc(d_hidden_, static_cast<int64_t>(np) * hd) ||
        !alloc(d_residual_, static_cast<int64_t>(np) * hd) || !alloc(d_q_, static_cast<int64_t>(np) * hd) ||
        !alloc(d_k_, static_cast<int64_t>(np) * hd) || !alloc(d_v_, static_cast<int64_t>(np) * hd) ||
        !alloc(d_attn_out_, static_cast<int64_t>(np) * hd) ||
        !alloc(d_attn_scores_, static_cast<size_t>(nh) * np * np) ||
        !alloc(d_ffn_, static_cast<int64_t>(np) * ff) ||
        !alloc(d_pooled_, static_cast<int64_t>(cfg.max_image_tokens()) * hd)) {
        IMP_LOG_ERROR("Vision encoder: workspace allocation failed");
        free_buffers();
        return false;
    }

    // gemma4v needs a separate GeGLU gate buffer and per-grid axial position indices (column, row),
    // here the square's.
    if (cfg.is_gemma4v) {
        int grid = cfg.image_size / cfg.patch_size;
        d_pos_x_ = take(np * sizeof(int)).as<int>();
        d_pos_y_ = take(np * sizeof(int)).as<int>();
        d_resid32_ = take(static_cast<size_t>(np) * hd * sizeof(float)).as<float>();
        d_proj32_ = take(static_cast<size_t>(np) * hd * sizeof(float)).as<float>();
        if (!alloc(d_gate_, static_cast<int64_t>(np) * ff) || !d_pos_x_.data() || !d_pos_y_.data() ||
            !d_resid32_.data() || !d_proj32_.data()) {
            IMP_LOG_ERROR("Vision encoder: gemma4v workspace allocation failed");
            free_buffers();
            return false;
        }
        grid_h_ = grid_w_ = 0;
        if (!upload_positions_(grid, grid, stream) || cudaStreamSynchronize(stream) != cudaSuccess) {
            free_buffers();
            return false;
        }
    }

    IMP_LOG_INFO("Vision encoder: workspace %.1f MiB (patches=%d, hidden=%d, ffn=%d, attn_scores=%dx%dx%d)",
                 static_cast<double>(taken_bytes_) / (1024.0 * 1024.0), np, hd, ff, nh, np, np);

    return true;
}

// (col, row) of every patch of a grid_h x grid_w picture, row-major (HF image_position_ids, x = col).
bool VisionEncoder::upload_positions_(int grid_h, int grid_w, cudaStream_t stream) {
    const int np = grid_h * grid_w;
    h_pos_.resize(static_cast<size_t>(2) * np);
    for (int i = 0; i < np; i++) {
        h_pos_[static_cast<size_t>(i)] = i % grid_w;
        h_pos_[static_cast<size_t>(np) + i] = i / grid_w;
    }
    // Pageable source: the copy is staged before the call returns, so h_pos_ may change afterwards.
    cudaError_t e = cudaMemcpyAsync(d_pos_x_.data(), h_pos_.data(), np * sizeof(int), cudaMemcpyHostToDevice,
                                    stream);
    if (e == cudaSuccess)
        e = cudaMemcpyAsync(d_pos_y_.data(), h_pos_.data() + np, np * sizeof(int), cudaMemcpyHostToDevice,
                            stream);
    if (e != cudaSuccess) {
        IMP_LOG_ERROR("Vision encoder: gemma4v position upload failed: %s", cudaGetErrorString(e));
        grid_h_ = grid_w_ = 0;
        return false;
    }
    grid_h_ = grid_h;
    grid_w_ = grid_w;
    return true;
}

bool VisionEncoder::encode(const half* d_pixels, half* d_output, cudaStream_t stream, int grid_h,
                           int grid_w) {
    const VisionConfig& cfg = model_->config;
    if (cfg.is_gemma4v) {
        if (grid_h <= 0 || grid_w <= 0)
            grid_h = grid_w = cfg.image_size / cfg.patch_size;
        if (grid_h % cfg.n_merge != 0 || grid_w % cfg.n_merge != 0 ||
            static_cast<int64_t>(grid_h) * grid_w > cfg.max_patches()) {
            IMP_LOG_ERROR("Vision encoder: %d x %d patch grid outside the %d-patch workspace (pool %d)",
                          grid_h, grid_w, cfg.max_patches(), cfg.n_merge);
            return false;
        }
        if ((grid_h != grid_h_ || grid_w != grid_w_) && !upload_positions_(grid_h, grid_w, stream))
            return false;
    }
    // Captures/replays the full encoder forward as a CUDA graph: the 27-layer SigLIP ViT
    // launches 200+ kernels per image, graph replay eliminates per-kernel launch overhead. Keyed
    // on (d_pixels, d_output, gemma4v grid); any change invalidates the captured slot.
    if (d_pixels != graph_d_pixels_ || d_output != graph_d_output_ || grid_h_ != graph_grid_h_ ||
        grid_w_ != graph_grid_w_) {
        encode_graph_.invalidate();
        graph_d_pixels_ = d_pixels;
        graph_d_output_ = d_output;
        graph_grid_h_ = grid_h_;
        graph_grid_w_ = grid_w_;
    }

    bool ok = true;
    encode_graph_.set_decode_fn(
        [this, d_pixels, d_output, &ok](cudaStream_t s) { ok = encode_impl(d_pixels, d_output, s); });
    // false only without a decode fn; capture/replay failures fall back to eager inside execute().
    (void)encode_graph_.execute(stream);
    return ok;
}

bool VisionEncoder::encode_impl(const half* d_pixels, half* d_output, cudaStream_t stream) {
    if (model_->config.is_gemma4v)
        return encode_impl_gemma4v(d_pixels, d_output, stream);

    const auto& cfg = model_->config;
    int np = cfg.num_patches;
    int hd = cfg.hidden_size;
    int ff = cfg.intermediate_size;
    int nh = cfg.num_heads;
    int head_dim = cfg.head_dim;
    int ps = cfg.patch_size;
    int img = cfg.image_size;
    int grid = img / ps;
    int patch_dim = ps * ps * 3;  // 588
    float eps = 1e-6f;

    // ---- Step 1: Extract patches ----
    extract_patches_kernel<<<np, 256, 0, stream>>>(d_pixels, d_patches_.data(), img, img, ps, grid, grid,
                                                   patch_dim);
    IMP_CUDA_CHECK_LAUNCH();

    // Patch embedding: patches @ patch_embd_w^T + bias -> hidden. patch_embd_w
    // [hidden_size,patch_dim]; patches [num_patches,patch_dim]; hidden [num_patches,hidden_size].
    vision_gemm(d_patches_.data(), static_cast<const half*>(model_->patch_embd_w.data), d_hidden_.data(), np,
                hd, patch_dim, 1.0f, 0.0f, stream);

    if (model_->patch_embd_b.data) {
        int total = np * hd;
        add_bias_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            d_hidden_.data(), static_cast<const half*>(model_->patch_embd_b.data), np, hd);
        IMP_CUDA_CHECK_LAUNCH();
    }

    // ---- Step 3: Add position embeddings ----
    if (model_->position_embd.data) {
        int total = np * hd;
        add_tensors_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            d_hidden_.data(), static_cast<const half*>(model_->position_embd.data), d_hidden_.data(), total);
        IMP_CUDA_CHECK_LAUNCH();
    }

    // ---- Step 4: Transformer layers ----
    for (int layer = 0; layer < cfg.num_layers; layer++) {
        const auto& lw = model_->layers[layer];

        // Pre-attention LayerNorm
        vision_layernorm_kernel<<<np, 256, 0, stream>>>(d_hidden_.data(),
                                                        static_cast<const half*>(lw.ln1_w.data),
                                                        static_cast<const half*>(lw.ln1_b.data),
                                                        d_residual_.data(), hd, eps);
        IMP_CUDA_CHECK_LAUNCH();

        // Q, K, V projections
        vision_gemm(d_residual_.data(), static_cast<const half*>(lw.wq.data), d_q_.data(), np, hd, hd, 1.0f,
                    0.0f, stream);
        vision_gemm(d_residual_.data(), static_cast<const half*>(lw.wk.data), d_k_.data(), np, hd, hd, 1.0f,
                    0.0f, stream);
        vision_gemm(d_residual_.data(), static_cast<const half*>(lw.wv.data), d_v_.data(), np, hd, hd, 1.0f,
                    0.0f, stream);

        // Add biases
        if (lw.bq.data) {
            int total = np * hd;
            add_bias_kernel<<<(total + 255) / 256, 256, 0, stream>>>(d_q_.data(),
                                                                     static_cast<const half*>(lw.bq.data), np,
                                                                     hd);
            IMP_CUDA_CHECK_LAUNCH();
            add_bias_kernel<<<(total + 255) / 256, 256, 0, stream>>>(d_k_.data(),
                                                                     static_cast<const half*>(lw.bk.data), np,
                                                                     hd);
            IMP_CUDA_CHECK_LAUNCH();
            add_bias_kernel<<<(total + 255) / 256, 256, 0, stream>>>(d_v_.data(),
                                                                     static_cast<const half*>(lw.bv.data), np,
                                                                     hd);
            IMP_CUDA_CHECK_LAUNCH();
        }

        // Multi-head attention via batched GEMM: Q/K/V stored [np,nh,head_dim]=[np,nh*head_dim].
        // cuBLAS's arbitrary strides let this be treated as [nh,np,head_dim] without a physical
        // transpose: stride_batch=head_dim (between heads, same row), stride_row=nh*head_dim
        // (between rows, same head).

        // scores=Q@K^T per head h: Q_h/K_h [np,head_dim] with stride nh*head_dim, batch stride
        // head_dim; scores [nh,np,np].

        float scale = 1.0f / sqrtf(static_cast<float>(head_dim));

        {

            half h_alpha = __float2half(scale);
            half h_beta = __float2half(0.0f);

            // Q_h[i, d] = d_q_[i * nh*hd + h*hd + d],  lda = nh*hd, batch_stride = hd
            // K_h[j, d] = d_k_[j * nh*hd + h*hd + d],  same layout
            // S_h[i, j] = scores[h * np*np + i*np + j]

            // In col-major for cuBLAS: computing S^T[np, np] = K @ Q^T
            // where Q, K have leading dim nh*hd and batch stride hd
            IMP_CUBLAS_CHECK_LOG(lt_gemm_strided_batched({.transa = CUBLAS_OP_T,  // K^T
                                                          .transb = CUBLAS_OP_N,  // Q
                                                          .m = np,
                                                          .n = np,
                                                          .k = head_dim,
                                                          .alpha = &h_alpha,
                                                          .A = d_k_.data(),
                                                          .a_type = CUDA_R_16F,
                                                          .lda = nh * head_dim,
                                                          .stride_a = head_dim,  // next head
                                                          .B = d_q_.data(),
                                                          .b_type = CUDA_R_16F,
                                                          .ldb = nh * head_dim,
                                                          .stride_b = head_dim,
                                                          .beta = &h_beta,
                                                          .C = d_attn_scores_.data(),
                                                          .c_type = CUDA_R_16F,
                                                          .ldc = np,
                                                          .stride_c = static_cast<long long>(np) * np,
                                                          .batch = nh,
                                                          .compute = CUBLAS_COMPUTE_16F,
                                                          .stream = stream}));
        }

        // Non-causal softmax
        int total_rows = nh * np;
        softmax_2d_kernel<<<total_rows, 256, 0, stream>>>(d_attn_scores_.data(), np);
        IMP_CUDA_CHECK_LAUNCH();

        // attn_out = scores @ V
        {

            half h_one = __float2half(1.0f);
            half h_zero = __float2half(0.0f);

            // scores_h: [np, np] at scores + h*np*np
            // V_h[j, d] = d_v_[j * nh*hd + h*hd + d]
            // out_h[i, d] = d_attn_out_[i * nh*hd + h*hd + d]

            // Col-major: out^T[hd, np] = V^T[hd, np] @ scores^T[np, np]
            IMP_CUBLAS_CHECK_LOG(lt_gemm_strided_batched(
                {.transa = CUBLAS_OP_N,  // V^T is what we want, but V stored row-major...
                 .transb = CUBLAS_OP_N,  // scores
                 .m = head_dim,
                 .n = np,
                 .k = np,
                 .alpha = &h_one,
                 .A = d_v_.data(),
                 .a_type = CUDA_R_16F,
                 .lda = nh * head_dim,
                 .stride_a = head_dim,
                 .B = d_attn_scores_.data(),
                 .b_type = CUDA_R_16F,
                 .ldb = np,
                 .stride_b = static_cast<long long>(np) * np,
                 .beta = &h_zero,
                 .C = d_attn_out_.data(),
                 .c_type = CUDA_R_16F,
                 .ldc = nh * head_dim,
                 .stride_c = head_dim,
                 .batch = nh,
                 .compute = CUBLAS_COMPUTE_16F,
                 .stream = stream}));
        }

        // Output projection: attn_out @ wo^T + bo
        vision_gemm(d_attn_out_.data(), static_cast<const half*>(lw.wo.data), d_residual_.data(), np, hd, hd,
                    1.0f, 0.0f, stream);

        if (lw.bo.data) {
            int total = np * hd;
            add_bias_kernel<<<(total + 255) / 256, 256, 0, stream>>>(d_residual_.data(),
                                                                     static_cast<const half*>(lw.bo.data), np,
                                                                     hd);
            IMP_CUDA_CHECK_LAUNCH();
        }

        // Residual add: hidden += attn_output
        {
            int total = np * hd;
            add_tensors_kernel<<<(total + 255) / 256, 256, 0, stream>>>(d_hidden_.data(), d_residual_.data(),
                                                                        d_hidden_.data(), total);
            IMP_CUDA_CHECK_LAUNCH();
        }

        // Pre-FFN LayerNorm
        vision_layernorm_kernel<<<np, 256, 0, stream>>>(d_hidden_.data(),
                                                        static_cast<const half*>(lw.ln2_w.data),
                                                        static_cast<const half*>(lw.ln2_b.data),
                                                        d_residual_.data(), hd, eps);
        IMP_CUDA_CHECK_LAUNCH();

        // FFN up: residual @ ffn_up_w^T + bias -> ffn
        vision_gemm(d_residual_.data(), static_cast<const half*>(lw.ffn_up_w.data), d_ffn_.data(), np, ff, hd,
                    1.0f, 0.0f, stream);
        if (lw.ffn_up_b.data) {
            int total = np * ff;
            add_bias_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                d_ffn_.data(), static_cast<const half*>(lw.ffn_up_b.data), np, ff);
            IMP_CUDA_CHECK_LAUNCH();
        }

        // GELU activation
        {
            int total = np * ff;
            gelu_tanh_kernel<<<(total + 255) / 256, 256, 0, stream>>>(d_ffn_.data(), total);
            IMP_CUDA_CHECK_LAUNCH();
        }

        // FFN down: ffn @ ffn_down_w^T + bias -> residual
        vision_gemm(d_ffn_.data(), static_cast<const half*>(lw.ffn_down_w.data), d_residual_.data(), np, hd,
                    ff, 1.0f, 0.0f, stream);
        if (lw.ffn_down_b.data) {
            int total = np * hd;
            add_bias_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
                d_residual_.data(), static_cast<const half*>(lw.ffn_down_b.data), np, hd);
            IMP_CUDA_CHECK_LAUNCH();
        }

        // Residual add: hidden += ffn_output
        {
            int total = np * hd;
            add_tensors_kernel<<<(total + 255) / 256, 256, 0, stream>>>(d_hidden_.data(), d_residual_.data(),
                                                                        d_hidden_.data(), total);
            IMP_CUDA_CHECK_LAUNCH();
        }
    }

    // ---- Step 5: Post-encoder LayerNorm ----
    if (model_->post_norm_w.data) {
        vision_layernorm_kernel<<<np, 256, 0, stream>>>(d_hidden_.data(),
                                                        static_cast<const half*>(model_->post_norm_w.data),
                                                        static_cast<const half*>(model_->post_norm_b.data),
                                                        d_hidden_.data(), hd, eps);
        IMP_CUDA_CHECK_LAUNCH();
    }

    // ---- Step 6: Average pool 4x4 spatial ----
    // hidden: [grid_h, grid_w, hidden_size] = [64, 64, 1152]
    // pooled: [16, 16, 1152] = [256, 1152]
    int pool_factor = 4;
    int out_h = grid / pool_factor;
    int out_w = grid / pool_factor;
    int n_pooled = out_h * out_w;

    avg_pool_spatial_kernel<<<n_pooled, 256, 0, stream>>>(d_hidden_.data(), d_pooled_.data(), grid, grid, hd,
                                                          pool_factor, out_h, out_w);
    IMP_CUDA_CHECK_LAUNCH();

    // ---- Step 7: Multimodal projector ----
    // RMSNorm -> Linear -> RMSNorm

    // Pre-projection RMSNorm
    if (model_->mm_pre_norm_w.data) {
        vision_rmsnorm_kernel<<<n_pooled, 256, 0, stream>>>(d_pooled_.data(),
                                                            static_cast<const half*>(
                                                                model_->mm_pre_norm_w.data),
                                                            d_pooled_.data(), hd, eps);
        IMP_CUDA_CHECK_LAUNCH();
    }

    // Linear projection: [256, 1152] @ mm_proj_w^T + bias -> [256, d_model]
    vision_gemm(d_pooled_.data(), static_cast<const half*>(model_->mm_proj_w.data), d_output, n_pooled,
                lm_d_model_, hd, 1.0f, 0.0f, stream);

    if (model_->mm_proj_b.data) {
        int total = n_pooled * lm_d_model_;
        add_bias_kernel<<<(total + 255) / 256, 256, 0, stream>>>(
            d_output, static_cast<const half*>(model_->mm_proj_b.data), n_pooled, lm_d_model_);
        IMP_CUDA_CHECK_LAUNCH();
    }

    // Post-projection RMSNorm
    if (model_->mm_post_norm_w.data) {
        vision_rmsnorm_kernel<<<n_pooled, 256, 0, stream>>>(
            d_output, static_cast<const half*>(model_->mm_post_norm_w.data), d_output, lm_d_model_, eps);
        IMP_CUDA_CHECK_LAUNCH();
    }

    return true;
}

namespace {

// HF Gemma4ClippableLinear input clamp: `in` clamped into `scratch` (may equal `in`); `in` when off.
const half* g4v_clip_in(const half* in, half* scratch, int64_t n, const ClipBounds* b, cudaStream_t stream) {
    if (b == nullptr)
        return in;
    g4v_clamp16(in, scratch, n, b->in_min, b->in_max, stream);
    return scratch;
}

// C[M, N] = clamp(A) @ W^T, then the output clamp; `b` null = a plain linear.
void g4v_linear16(const half* A, half* scratch, const Tensor& W, half* C, int M, int N, int K,
                  const ClipBounds* b, cudaStream_t stream) {
    const half* a = g4v_clip_in(A, scratch, static_cast<int64_t>(M) * K, b, stream);
    vision_gemm(a, static_cast<const half*>(W.data), C, M, N, K, 1.0f, 0.0f, stream);
    if (b != nullptr)
        g4v_clamp16(C, C, static_cast<int64_t>(M) * N, b->out_min, b->out_max, stream);
}

void g4v_linear32(const half* A, half* scratch, const Tensor& W, float* C, int M, int N, int K,
                  const ClipBounds* b, cudaStream_t stream) {
    const half* a = g4v_clip_in(A, scratch, static_cast<int64_t>(M) * K, b, stream);
    g4v_gemm_f32out(a, static_cast<const half*>(W.data), C, M, N, K, stream);
    if (b != nullptr)
        g4v_clamp32(C, static_cast<int64_t>(M) * N, b->out_min, b->out_max, stream);
}

}  // namespace

// gemma4v encoder: RMSNorm blocks, per-head q/k/v norm, 2D axial NEOX RoPE, sandwich
// post-norms, GeGLU FFN, scale-1 attention, avg-pool(3) + sqrt(D) + std-affine + pre-proj
// RMSNorm + linear projector. See docs/internals/VISION_GEMMA4V_SPEC.md.
bool VisionEncoder::encode_impl_gemma4v(const half* d_pixels, half* d_output, cudaStream_t stream) {
    const auto& cfg = model_->config;
    const int grid_h = grid_h_, grid_w = grid_w_;  // this picture's patch grid (encode)
    int np = grid_h * grid_w;
    int hd = cfg.hidden_size;
    int ff = cfg.intermediate_size;
    int nh = cfg.num_heads;
    int head_dim = cfg.head_dim;
    int ps = cfg.patch_size;
    int patch_dim = ps * ps * 3;
    float eps = 1e-6f;
    float rope_base = cfg.rope_theta;

    // ---- Patch embed (no bias) ----
    extract_patches_kernel<<<np, 256, 0, stream>>>(d_pixels, d_patches_.data(), grid_h * ps, grid_w * ps, ps,
                                                   grid_h, grid_w, patch_dim);
    IMP_CUDA_CHECK_LAUNCH();
    g4v_gemm_f32out(d_patches_.data(), static_cast<const half*>(model_->patch_embd_w.data), d_resid32_.data(),
                    np, hd, patch_dim, stream);

    // ---- Axial learned position embeddings (x=col, y=row tables) ----
    {
        int pos_size = static_cast<int>(model_->position_embd.shape[1]);  // 10240
        g4v_axial_pos_add(d_resid32_.data(), static_cast<const half*>(model_->position_embd.data),
                          d_pos_x_.data(), d_pos_y_.data(), np, hd, pos_size, stream);
    }

    // ---- 27 transformer layers ----
    for (int layer = 0; layer < cfg.num_layers; layer++) {
        const auto& lw = model_->layers[layer];
        int rows = np * nh;

        // pre-attention RMSNorm (full-width, weighted)
        g4v_rmsnorm_f32in(d_resid32_.data(), static_cast<const half*>(lw.ln1_w.data), d_residual_.data(), np,
                          hd, eps, stream);

        // Q, K, V projections (no bias); clipped towers clamp each input into d_attn_out_ (free until
        // the attention writes it), so q / k / v keep their own bounds.
        auto clip = [&](int l) { return cfg.gemma4v_clipped ? &lw.clip[static_cast<size_t>(l)] : nullptr; };
        g4v_linear16(d_residual_.data(), d_attn_out_.data(), lw.wq, d_q_.data(), np, hd, hd, clip(kG4vQ),
                     stream);
        g4v_linear16(d_residual_.data(), d_attn_out_.data(), lw.wk, d_k_.data(), np, hd, hd, clip(kG4vK),
                     stream);
        g4v_linear16(d_residual_.data(), d_attn_out_.data(), lw.wv, d_v_.data(), np, hd, hd, clip(kG4vV),
                     stream);

        // per-head q/k RMSNorm (weighted [head_dim]) → 2D RoPE; per-head v RMSNorm (weightless)
        vision_rmsnorm_opt_kernel<<<rows, 64, 0, stream>>>(d_q_.data(),
                                                           static_cast<const half*>(lw.q_norm.data),
                                                           d_q_.data(), head_dim, eps);
        IMP_CUDA_CHECK_LAUNCH();
        vision_rmsnorm_opt_kernel<<<rows, 64, 0, stream>>>(d_k_.data(),
                                                           static_cast<const half*>(lw.k_norm.data),
                                                           d_k_.data(), head_dim, eps);
        IMP_CUDA_CHECK_LAUNCH();
        {
            int pairs = (head_dim / 2) / 2;
            int total = np * nh * pairs;
            int blocks = (total + 127) / 128;
            vision_rope2d_neox_kernel<<<blocks, 128, 0, stream>>>(d_q_.data(), d_pos_x_.data(),
                                                                  d_pos_y_.data(), np, nh, head_dim,
                                                                  rope_base);
            IMP_CUDA_CHECK_LAUNCH();
            vision_rope2d_neox_kernel<<<blocks, 128, 0, stream>>>(d_k_.data(), d_pos_x_.data(),
                                                                  d_pos_y_.data(), np, nh, head_dim,
                                                                  rope_base);
            IMP_CUDA_CHECK_LAUNCH();
        }
        vision_rmsnorm_opt_kernel<<<rows, 64, 0, stream>>>(d_v_.data(), nullptr, d_v_.data(), head_dim, eps);
        IMP_CUDA_CHECK_LAUNCH();

        // attention: scores = Q @ K^T, kq_scale = 1.0 (q/k-norm controls magnitude)
        {
            float f_alpha = 1.0f;  // kq_scale = 1.0; FP32 accumulate to avoid FP16 overflow
            float f_beta = 0.0f;
            IMP_CUBLAS_CHECK_LOG(lt_gemm_strided_batched({.transa = CUBLAS_OP_T,
                                                          .transb = CUBLAS_OP_N,
                                                          .m = np,
                                                          .n = np,
                                                          .k = head_dim,
                                                          .alpha = &f_alpha,
                                                          .A = d_k_.data(),
                                                          .a_type = CUDA_R_16F,
                                                          .lda = nh * head_dim,
                                                          .stride_a = head_dim,
                                                          .B = d_q_.data(),
                                                          .b_type = CUDA_R_16F,
                                                          .ldb = nh * head_dim,
                                                          .stride_b = head_dim,
                                                          .beta = &f_beta,
                                                          .C = d_attn_scores_.data(),
                                                          .c_type = CUDA_R_16F,
                                                          .ldc = np,
                                                          .stride_c = static_cast<long long>(np) * np,
                                                          .batch = nh,
                                                          .compute = CUBLAS_COMPUTE_32F,
                                                          .stream = stream}));
        }
        softmax_2d_kernel<<<nh * np, 256, 0, stream>>>(d_attn_scores_.data(), np);
        IMP_CUDA_CHECK_LAUNCH();
        {
            float f_one = 1.0f;
            float f_zero = 0.0f;
            IMP_CUBLAS_CHECK_LOG(lt_gemm_strided_batched({.transa = CUBLAS_OP_N,
                                                          .transb = CUBLAS_OP_N,
                                                          .m = head_dim,
                                                          .n = np,
                                                          .k = np,
                                                          .alpha = &f_one,
                                                          .A = d_v_.data(),
                                                          .a_type = CUDA_R_16F,
                                                          .lda = nh * head_dim,
                                                          .stride_a = head_dim,
                                                          .B = d_attn_scores_.data(),
                                                          .b_type = CUDA_R_16F,
                                                          .ldb = np,
                                                          .stride_b = static_cast<long long>(np) * np,
                                                          .beta = &f_zero,
                                                          .C = d_attn_out_.data(),
                                                          .c_type = CUDA_R_16F,
                                                          .ldc = nh * head_dim,
                                                          .stride_c = head_dim,
                                                          .batch = nh,
                                                          .compute = CUBLAS_COMPUTE_32F,
                                                          .stream = stream}));
        }

        // output projection (no bias, FP32 out); sandwich post-attention RMSNorm, then the residual add
        g4v_linear32(d_attn_out_.data(), d_attn_out_.data(), lw.wo, d_proj32_.data(), np, hd, hd, clip(kG4vO),
                     stream);
        g4v_rmsnorm_add(d_resid32_.data(), d_proj32_.data(), static_cast<const half*>(lw.attn_post_norm.data),
                        np, hd, eps, stream);

        // pre-FFN RMSNorm → GeGLU(up, gate) → down
        g4v_rmsnorm_f32in(d_resid32_.data(), static_cast<const half*>(lw.ln2_w.data), d_residual_.data(), np,
                          hd, eps, stream);
        g4v_linear16(d_residual_.data(), d_attn_out_.data(), lw.ffn_up_w, d_ffn_.data(), np, ff, hd,
                     clip(kG4vUp), stream);
        g4v_linear16(d_residual_.data(), d_attn_out_.data(), lw.ffn_gate_w, d_gate_.data(), np, ff, hd,
                     clip(kG4vGate), stream);
        {
            int total = np * ff;
            gelu_tanh_kernel<<<(total + 255) / 256, 256, 0, stream>>>(d_gate_.data(), total);
            IMP_CUDA_CHECK_LAUNCH();
            mul_tensors_kernel<<<(total + 255) / 256, 256, 0, stream>>>(d_gate_.data(), d_ffn_.data(),
                                                                        d_ffn_.data(), total);
            IMP_CUDA_CHECK_LAUNCH();
        }
        g4v_linear32(d_ffn_.data(), d_ffn_.data(), lw.ffn_down_w, d_proj32_.data(), np, hd, ff,
                     clip(kG4vDown), stream);
        // sandwich: post-FFN RMSNorm, then the residual add
        g4v_rmsnorm_add(d_resid32_.data(), d_proj32_.data(), static_cast<const half*>(lw.ffn_post_norm.data),
                        np, hd, eps, stream);
    }

    // ---- Pooler: avg-pool(n_merge) ----
    int pool = cfg.n_merge;
    int n_pooled = (grid_h / pool) * (grid_w / pool);
    g4v_avg_pool(d_resid32_.data(), d_proj32_.data(), grid_h, grid_w, hd, pool, stream);

    // ---- Fused FP32 tail: ×√hd → (x-std_bias)*std_scale → pre-projection RMSNorm.
    // Gemma vision activations reach ~3000; ×√hd would overflow FP16 if stored, so
    // the whole tail runs in FP32 and only the RMS-normalized result is written. ----
    gemma4v_tail_norm_kernel<<<n_pooled, 256, hd * sizeof(float), stream>>>(
        d_proj32_.data(), static_cast<const half*>(model_->std_bias.data),
        static_cast<const half*>(model_->std_scale.data), d_pooled_.data(), hd, sqrtf(static_cast<float>(hd)),
        eps);
    IMP_CUDA_CHECK_LAUNCH();

    // ---- Linear projection ----
    vision_gemm(d_pooled_.data(), static_cast<const half*>(model_->mm_proj_w.data), d_output, n_pooled,
                lm_d_model_, hd, 1.0f, 0.0f, stream);

    return true;
}

// ---- Public kernel launcher for embedding replacement ----
// Contract in vision/deepstack_inject.h, whose add kernel has to agree with this one.
void launch_replace_vision_embeddings(half* hidden, const int32_t* token_ids, const half* vision_emb,
                                      int vision_token_id, int vision_token_id2, int n_tokens, int d_model,
                                      int n_vision_tokens, int emb_offset, cudaStream_t stream) {
    if (n_vision_tokens <= 0)
        return;
    const int remaining = n_vision_tokens - emb_offset;
    if (emb_offset < 0 || remaining <= 0)
        return;
    replace_vision_embeddings_v2_kernel<<<remaining, 256, 0, stream>>>(hidden, token_ids, vision_emb,
                                                                       vision_token_id, vision_token_id2,
                                                                       n_tokens, d_model, n_vision_tokens,
                                                                       emb_offset);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp
