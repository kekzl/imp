// Kernels of the MTP draft head and their launch wrappers (mtp_forward_internal.h). Host side:
// mtp_forward.cpp (draft step), mtp_feed.cpp (batched feed), mtp_workspace.cpp (buffers).
#include "compute/warp_reduce.cuh"
#include "compute/mtp_forward.h"
#include "compute/mtp_forward_internal.h"
#include "compute/rope_yarn.cuh"  // rope_yarn (shared YaRN device math)
#include "core/logging.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace imp {

// ---------------------------------------------------------------------------
// Tiny kernels
// ---------------------------------------------------------------------------

// Concatenate two [n_rows, hidden_dim] FP16 buffers row-wise into
// [n_rows, 2*hidden_dim]: out[r, 0..hd) = a[r], out[r, hd..2hd) = b[r].
__global__ void mtp_concat_kernel(const __half* __restrict__ a, const __half* __restrict__ b,
                                  __half* __restrict__ out, int hidden_dim, int n_rows) {
    int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= n_rows * 2 * hidden_dim)
        return;
    int r = t / (2 * hidden_dim);
    int i = t % (2 * hidden_dim);
    out[t] = (i < hidden_dim) ? a[(r * hidden_dim) + i] : b[(r * hidden_dim) + i - hidden_dim];
}

__device__ __forceinline__ float mtp_logit_to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ float mtp_logit_to_float(float v) { return v; }

// Argmax over an FP16/FP32 vector [vocab_size]. Single CTA; uses shared-memory
// reduction. Writes the argmax index to *out_idx as int32. Caller must ensure
// vocab_size fits one block (i.e., we strip-mine over vocab_size).
template <typename T>
__global__ void mtp_argmax_kernel(const T* __restrict__ logits, int vocab_size, int* __restrict__ out_idx) {
    constexpr int kThreads = 256;
    __shared__ float s_val[kThreads];
    __shared__ int s_idx[kThreads];

    int tid = threadIdx.x;
    float best_val = -1.0e38f;
    int best_idx = 0;
    for (int i = tid; i < vocab_size; i += kThreads) {
        float v = mtp_logit_to_float(logits[i]);
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }
    s_val[tid] = best_val;
    s_idx[tid] = best_idx;
    __syncthreads();
    for (int off = kThreads / 2; off > 0; off >>= 1) {
        if (tid < off) {
            if (s_val[tid + off] > s_val[tid]) {
                s_val[tid] = s_val[tid + off];
                s_idx[tid] = s_idx[tid + off];
            }
        }
        __syncthreads();
    }
    if (tid == 0)
        *out_idx = s_idx[0];
}

// Gated attention, M=1, no KV history (Qwen3.6 MTP attn_output_gate=True):
// q_proj -> [num_heads, 2, head_dim] interleaved per head as (q, gate).
// Softmax over one token = identity, so attn_out[h] = V[h/group_size] (GQA broadcast).
// out[h,d] = sigmoid(gate[h,d]) * v[h/group_size,d], group_size = num_heads/num_kv_heads.
__global__ void mtp_gated_v_broadcast_kernel(const __half* __restrict__ q_full,  // [num_heads, 2 * head_dim]
                                             const __half* __restrict__ v,       // [num_kv_heads, head_dim]
                                             __half* __restrict__ out,           // [num_heads * head_dim]
                                             int num_heads, int num_kv_heads, int head_dim) {
    int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    int total = num_heads * head_dim;
    if (t >= total)
        return;
    int h = t / head_dim;
    int d = t % head_dim;
    int kv_h = h * num_kv_heads / num_heads;  // GQA broadcast

    // gate is the SECOND head_dim slice of q_full[h]
    int gate_idx = (h * (2 * head_dim)) + head_dim + d;
    float g = __half2float(q_full[gate_idx]);
    // Qwen3-Next attn_output_gate: attn_out *= sigmoid(gate) (NOT silu).
    // Ref: vLLM Qwen3NextAttention.forward — attn_output * torch.sigmoid(gate).
    float gate_act = 1.0f / (1.0f + expf(-g));

    float v_val = __half2float(v[(kv_h * head_dim) + d]);
    out[t] = __float2half(gate_act * v_val);
}

// y[i] += x[i]
__global__ void mtp_add_kernel(__half* __restrict__ y, const __half* __restrict__ x, int n) {
    int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= n)
        return;
    float v = __half2float(y[t]) + __half2float(x[t]);
    y[t] = __float2half(v);
}

// Apply sigmoid(gate) elementwise to attn_out in-place. gate is the second
// head_dim slice of q_full[h]. Used after the attention scan.
__global__ void mtp_gate_attn_out_kernel(
    __half* __restrict__ attn_out,      // [n_rows, num_heads, head_dim] in/out
    const __half* __restrict__ q_full,  // [n_rows, num_heads, 2*head_dim]
    int num_heads, int head_dim, int n_rows) {
    int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    int total = n_rows * num_heads * head_dim;
    if (t >= total)
        return;
    int r = t / (num_heads * head_dim);
    int rem = t % (num_heads * head_dim);
    int h = rem / head_dim;
    int d = rem % head_dim;
    int64_t gate_idx = (((static_cast<int64_t>(r) * num_heads) + h) * (int64_t{2} * head_dim)) + head_dim + d;
    float g = __half2float(q_full[gate_idx]);
    // Qwen3-Next attn_output_gate: attn_out *= sigmoid(gate) (NOT silu).
    // Ref: vLLM Qwen3NextAttention.forward — attn_output * torch.sigmoid(gate).
    float gate_act = 1.0f / (1.0f + expf(-g));
    float v = __half2float(attn_out[t]);
    attn_out[t] = __float2half(gate_act * v);
}

// Append n_rows steps' k_proj/v_proj outputs (each [num_kv_heads, head_dim])
// into the cache at positions pos..pos+n_rows.
__global__ void mtp_kv_append_kernel(const __half* __restrict__ k_step,  // [n_rows, num_kv_heads * head_dim]
                                     const __half* __restrict__ v_step,
                                     __half* __restrict__ k_cache,  // [max_seq, num_kv_heads, head_dim]
                                     __half* __restrict__ v_cache, int pos, int num_kv_heads, int head_dim,
                                     int n_rows, int ring, int* __restrict__ hi) {
    int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    int row_elems = num_kv_heads * head_dim;
    if (t >= n_rows * row_elems)
        return;
    int r = t / row_elems;
    int rem = t % row_elems;
    const int p = pos + r;  // ring > 0: row p % ring, hi = largest position written + 1
    int64_t off = (static_cast<int64_t>(ring > 0 ? p % ring : p) * row_elems) + rem;
    k_cache[off] = k_step[t];
    v_cache[off] = v_step[t];
    if (hi != nullptr && rem == 0)
        atomicMax(hi, p + 1);
}

void mtp_kv_append_rows(const MtpDraftWorkspace& ws, const void* d_k, const void* d_v, int n,
                        cudaStream_t stream) {
    const int grid = ((n * ws.num_kv_heads * ws.head_dim) + 255) / 256;
    mtp_kv_append_kernel<<<grid, 256, 0, stream>>>(static_cast<const __half*>(d_k),
                                                   static_cast<const __half*>(d_v),
                                                   static_cast<__half*>(ws.d_k_cache),
                                                   static_cast<__half*>(ws.d_v_cache), ws.mtp_pos,
                                                   ws.num_kv_heads, ws.head_dim, n, ws.max_seq_len,
                                                   mtp_active_hi(ws));
    IMP_CUDA_CHECK_LAUNCH();
}

// MTP mrope (Qwen3-VL style, mrope_section=[11,11,10] half-counts): pair k in [0,11) ->
// section T (positions[0]); [11,22) -> H (positions[1]); [22,32) -> W (positions[2]).
// Text-only tokens: positions[0]=[1]=[2]=mtp_pos, so mrope reduces to standard partial-rope.
// NeoX pairing: (x[k], x[k+rope_dim/2]) rotated by inv_freq[k]=theta^(-2k/rope_dim).
__global__ void mtp_mrope_kernel(
    __half* __restrict__ x,  // Q: [n_rows, n_heads, head_dim], K: [n_rows, n_kv_heads, head_dim]
    int n_heads, int head_dim, int rope_dim, float theta, int sec0, int sec1,
    int sec2,                         // mrope_section half-counts (sec0+sec1+sec2 == rope_dim/2)
    int pos_t, int pos_h, int pos_w,  // BASE positions; query row (grid y) is added
    // RoPE scaling — mirrors rope.cu's rope_forward_kernel so the draft head
    // rotates identically to the verifier (issue #897). inv_scaling = 1/freq_scale;
    // ext_factor > 0 engages YaRN blending (corr_dim_0/1, attn_factor=mscale).
    float inv_scaling, float ext_factor, float attn_factor, float corr_dim_0, float corr_dim_1,
    // Per-row positions (ragged multi-slot feed); nullptr = base + row.
    const int* __restrict__ d_row_pos = nullptr) {
    int h = blockIdx.x;
    int r = blockIdx.y;  // query row within a batched feed; 0 for M=1 decode
    if (h >= n_heads)
        return;
    __half* row = x + (((static_cast<int64_t>(r) * n_heads) + h) * head_dim);
    int pairs = rope_dim / 2;
    int s01 = sec0;
    int s12 = sec0 + sec1;
    for (int k = threadIdx.x; k < pairs; k += blockDim.x) {
        // Determine which section this pair belongs to.
        int pos;
        if (d_row_pos != nullptr)
            pos = d_row_pos[r];
        else if (k < s01)
            pos = pos_t + r;
        else if (k < s12)
            pos = pos_h + r;
        else
            pos = pos_w + r;
        // cos/sin with the same YaRN / linear-scaling math as the main forward.
        float c, s;
        if (ext_factor != 0.0f) {
            // YaRN mode: per-dimension frequency blending.
            double theta_extrap = static_cast<double>(pos) /
                                  pow(static_cast<double>(theta),
                                      static_cast<double>(2 * k) / static_cast<double>(rope_dim));
            rope_yarn(theta_extrap, inv_scaling, corr_dim_0, corr_dim_1, 2 * k, ext_factor, attn_factor, c,
                      s);
        } else {
            // Linear mode: frequency = theta^(-2k/rope_dim), scaled by inv_scaling.
            float freq = inv_scaling / powf(theta, static_cast<float>(2 * k) / static_cast<float>(rope_dim));
            float angle = static_cast<float>(pos) * freq;
            c = __cosf(angle);
            s = __sinf(angle);
        }
        // NeoX-style pair: (x[k], x[k + rope_dim/2])
        int i0 = k;
        int i1 = k + pairs;
        float x0 = __half2float(row[i0]);
        float x1 = __half2float(row[i1]);
        row[i0] = __float2half((x0 * c) - (x1 * s));
        row[i1] = __float2half((x0 * s) + (x1 * c));
    }
}

// Host wrapper: apply YaRN-aware mrope rotation to one MTP step's Q[n_heads,head_dim] and
// K[n_kv_heads,head_dim] in place. Text-only, so the 3 mrope components collapse to `pos`.
// Shared by the draft step and the rope-parity unit test (#897).
void mtp_apply_mrope(const MtpMropeArgs& a) {
    const auto& [d_q, n_heads, d_k, n_kv_heads, head_dim, rope_dim, theta, sec0, sec1, sec2, pos, inv_scaling,
                 ext_factor, attn_factor, corr_dim_0, corr_dim_1, stream, n_rows, d_row_pos] = a;
    if (rope_dim <= 0 || sec0 + sec1 + sec2 != rope_dim / 2 || n_rows <= 0)
        return;
    const int kBlock = 128;
    if (n_heads > 0 && d_q) {
        mtp_mrope_kernel<<<dim3(n_heads, n_rows), kBlock, 0, stream>>>(static_cast<__half*>(d_q), n_heads,
                                                                       head_dim, rope_dim, theta, sec0, sec1,
                                                                       sec2, pos, pos, pos, inv_scaling,
                                                                       ext_factor, attn_factor, corr_dim_0,
                                                                       corr_dim_1, d_row_pos);
        IMP_CUDA_CHECK_LAUNCH();
    }
    if (n_kv_heads > 0 && d_k) {
        mtp_mrope_kernel<<<dim3(n_kv_heads, n_rows), kBlock, 0, stream>>>(
            static_cast<__half*>(d_k), n_kv_heads, head_dim, rope_dim, theta, sec0, sec1, sec2, pos, pos, pos,
            inv_scaling, ext_factor, attn_factor, corr_dim_0, corr_dim_1, d_row_pos);
        IMP_CUDA_CHECK_LAUNCH();
    }
}

// Ragged multi-slot feed kernels (batched verify): each row carries its own KV slot
// and position.
__global__ void mtp_gather_rows_kernel(const __half* __restrict__ src, const int* __restrict__ idx,
                                       __half* __restrict__ dst, int H, int n_rows) {
    const int64_t t = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (t >= static_cast<int64_t>(n_rows) * H)
        return;
    const int r = static_cast<int>(t / H);
    const int c = static_cast<int>(t % H);
    dst[t] = src[(static_cast<int64_t>(idx[r]) * H) + c];
}

__global__ void mtp_kv_append_rows_kernel(const __half* __restrict__ k_step,
                                          const __half* __restrict__ v_step, __half* __restrict__ k_base,
                                          __half* __restrict__ v_base, const int* __restrict__ slots,
                                          const int* __restrict__ pos, int64_t slot_elems, int row_elems,
                                          int n_rows, int ring, int* __restrict__ hi) {
    const int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= n_rows * row_elems)
        return;
    const int r = t / row_elems;
    const int rem = t % row_elems;
    const int p = pos[r];
    const int64_t off = (static_cast<int64_t>(slots[r]) * slot_elems) +
                        (static_cast<int64_t>(ring > 0 ? p % ring : p) * row_elems) + rem;
    k_base[off] = k_step[t];
    v_base[off] = v_step[t];
    if (hi != nullptr && rem == 0)
        atomicMax(hi + slots[r], p + 1);
}

void mtp_gather_rows(const void* d_src, const int* d_idx, void* d_dst, int cols, int n_rows,
                     cudaStream_t stream) {
    if (n_rows <= 0 || cols <= 0)
        return;
    const int64_t total = static_cast<int64_t>(n_rows) * cols;
    const int grid = static_cast<int>((total + 255) / 256);
    mtp_gather_rows_kernel<<<grid, 256, 0, stream>>>(static_cast<const __half*>(d_src), d_idx,
                                                     static_cast<__half*>(d_dst), cols, n_rows);
    IMP_CUDA_CHECK_LAUNCH();
}

void mtp_concat_rows(const void* a, const void* b, void* out, int hidden_dim, int n_rows,
                     cudaStream_t stream) {
    const int grid = ((n_rows * 2 * hidden_dim) + 255) / 256;
    mtp_concat_kernel<<<grid, 256, 0, stream>>>(static_cast<const __half*>(a), static_cast<const __half*>(b),
                                                static_cast<__half*>(out), hidden_dim, n_rows);
    IMP_CUDA_CHECK_LAUNCH();
}

void mtp_add_inplace(void* y, const void* x, int n, cudaStream_t stream) {
    const int grid = (n + 255) / 256;
    mtp_add_kernel<<<grid, 256, 0, stream>>>(static_cast<__half*>(y), static_cast<const __half*>(x), n);
    IMP_CUDA_CHECK_LAUNCH();
}

void mtp_gate_attn_out(void* attn_out, const void* q_full, int num_heads, int head_dim, int n_rows,
                       cudaStream_t stream) {
    const int grid = ((n_rows * num_heads * head_dim) + 255) / 256;
    mtp_gate_attn_out_kernel<<<grid, 256, 0, stream>>>(static_cast<__half*>(attn_out),
                                                       static_cast<const __half*>(q_full), num_heads,
                                                       head_dim, n_rows);
    IMP_CUDA_CHECK_LAUNCH();
}

void mtp_gated_v_broadcast(const void* q_full, const void* v, void* out, int num_heads, int num_kv_heads,
                           int head_dim, cudaStream_t stream) {
    const int grid = ((num_heads * head_dim) + 255) / 256;
    mtp_gated_v_broadcast_kernel<<<grid, 256, 0, stream>>>(static_cast<const __half*>(q_full),
                                                           static_cast<const __half*>(v),
                                                           static_cast<__half*>(out), num_heads, num_kv_heads,
                                                           head_dim);
    IMP_CUDA_CHECK_LAUNCH();
}

void mtp_argmax_logits(const MtpDraftWorkspace& ws, bool f32, int vocab_size, int* d_out,
                       cudaStream_t stream) {
    if (f32)
        mtp_argmax_kernel<<<1, 256, 0, stream>>>(static_cast<const float*>(ws.d_logits_f32), vocab_size,
                                                 d_out);
    else
        mtp_argmax_kernel<<<1, 256, 0, stream>>>(static_cast<const __half*>(ws.d_logits), vocab_size, d_out);
    IMP_CUDA_CHECK_LAUNCH();
}

void mtp_kv_append_slot_rows(const MtpDraftWorkspace& ws, const int* d_slots, const int* d_pos, int n,
                             cudaStream_t stream) {
    const int row_elems = ws.num_kv_heads * ws.head_dim;
    const int grid = ((n * row_elems) + 255) / 256;
    mtp_kv_append_rows_kernel<<<grid, 256, 0, stream>>>(static_cast<const __half*>(ws.d_b_k),
                                                        static_cast<const __half*>(ws.d_b_v),
                                                        static_cast<__half*>(ws.d_k_cache_base),
                                                        static_cast<__half*>(ws.d_v_cache_base), d_slots,
                                                        d_pos, static_cast<int64_t>(ws.kv_slot_elems),
                                                        row_elems, n, ws.max_seq_len, ws.d_slot_hi);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp
