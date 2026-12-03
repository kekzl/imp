// MTP draft REDUCED forward path (transformer block skipped, future work):
//   emb_norm = RMSNorm(tok_emb[prev_token_id], pre_fc_norm_embedding)
//   h_norm   = RMSNorm(d_h_prev, pre_fc_norm_hidden)
//   fc_in    = concat(emb_norm, h_norm)          // [2*hidden_dim]
//   fc_out   = fc @ fc_in                         // [hidden_dim]
//   h_final  = RMSNorm(fc_out, final_norm)
//   logits   = lm_head @ h_final                  // [vocab]
//   token    = argmax(logits)

#include "compute/warp_reduce.cuh"
#include "memory/device_alloc_all.h"
#include "memory/device_owned.h"
#include "compute/mtp_forward.h"
#include "compute/mtp_forward_internal.h"
#include "compute/mtp_draft_rows.h"
#include "compute/rowwise_topm.h"  // rowwise_top2_probe (diagnostics.mtp_alt_probe)
#include "compute/activation.h"     // swiglu, shared_expert_gate_scale
#include "compute/embedding.h"      // embedding_lookup (handles quantized tables)
#include "compute/gemm.h"
#include "quant/nvfp4_gemm.h"       // gemv_nvfp4_kpar_fp32 (NVFP4 chain lm_head)
#include "quant/nvfp4_quant.h"      // quantize_fp16_to_nvfp4_into (the MTP body NVFP4 copy)
#include "compute/layernorm.h"
#include "compute/moe_routing.h"
// relu_sqr_inplace — activation for the non-gated (Nemotron) MTP experts.
#include "compute/ssm.h"
#include "compute/rope.h"           // qknorm_rope_fused
#include "compute/rope_yarn.cuh"    // rope_yarn (shared YaRN device math)
#include "core/logging.h"
#include "memory/mem_account.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <iterator>

namespace imp {

// ---------------------------------------------------------------------------
// Tiny kernels
// ---------------------------------------------------------------------------

// Concatenate two [n_rows, hidden_dim] FP16 buffers row-wise into
// [n_rows, 2*hidden_dim]: out[r, 0..hd) = a[r], out[r, hd..2hd) = b[r].
__global__ void mtp_concat_kernel(const __half* __restrict__ a, const __half* __restrict__ b,
                                   __half* __restrict__ out, int hidden_dim, int n_rows) {
    int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= n_rows * 2 * hidden_dim) return;
    int r = t / (2 * hidden_dim);
    int i = t % (2 * hidden_dim);
    out[t] = (i < hidden_dim) ? a[(r * hidden_dim) + i] : b[(r * hidden_dim) + i - hidden_dim];
}

__device__ __forceinline__ float mtp_logit_to_float(__half v) { return __half2float(v); }
__device__ __forceinline__ float mtp_logit_to_float(float v)  { return v; }

// Argmax over an FP16/FP32 vector [vocab_size]. Single CTA; uses shared-memory
// reduction. Writes the argmax index to *out_idx as int32. Caller must ensure
// vocab_size fits one block (i.e., we strip-mine over vocab_size).
template <typename T>
__global__ void mtp_argmax_kernel(const T* __restrict__ logits, int vocab_size,
                                   int* __restrict__ out_idx) {
    constexpr int kThreads = 256;
    __shared__ float s_val[kThreads];
    __shared__ int   s_idx[kThreads];

    int tid = threadIdx.x;
    float best_val = -1.0e38f;
    int   best_idx = 0;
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
    if (tid == 0) *out_idx = s_idx[0];
}

// MoE residual + shared-expert combine: fc_out[i] += moe_out[i] + shared_out[i].
// moe_out already carries the residual add; shared_out is pre-scaled by
// shared_expert_gate_scale (sigmoid gate).
__global__ void mtp_add_shared_kernel(__half* __restrict__ fc_out,
                                       const __half* __restrict__ shared_out,
                                       int hidden_dim) {
    int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= hidden_dim) return;
    float v = __half2float(fc_out[t]) + __half2float(shared_out[t]);
    fc_out[t] = __float2half(v);
}

// Gated attention, M=1, no KV history (Qwen3.6 MTP attn_output_gate=True):
// q_proj -> [num_heads, 2, head_dim] interleaved per head as (q, gate).
// Softmax over one token = identity, so attn_out[h] = V[h/group_size] (GQA broadcast).
// out[h,d] = silu(gate[h,d]) * v[h/group_size,d], group_size = num_heads/num_kv_heads.
__global__ void mtp_gated_v_broadcast_kernel(
    const __half* __restrict__ q_full,    // [num_heads, 2 * head_dim]
    const __half* __restrict__ v,         // [num_kv_heads, head_dim]
    __half* __restrict__ out,             // [num_heads * head_dim]
    int num_heads, int num_kv_heads, int head_dim) {
    int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    int total = num_heads * head_dim;
    if (t >= total) return;
    int h = t / head_dim;
    int d = t % head_dim;
    int kv_h = h * num_kv_heads / num_heads;  // GQA broadcast

    // gate is the SECOND head_dim slice of q_full[h]
    int gate_idx = (h * (2 * head_dim)) + head_dim + d;
    float g = __half2float(q_full[gate_idx]);
    // silu(g) = g * sigmoid(g)
    // Qwen3-Next attn_output_gate: attn_out *= sigmoid(gate) (NOT silu).
    // Ref: vLLM Qwen3NextAttention.forward — attn_output * torch.sigmoid(gate).
    float gate_act = 1.0f / (1.0f + expf(-g));

    float v_val = __half2float(v[(kv_h * head_dim) + d]);
    out[t] = __float2half(gate_act * v_val);
}

// Elementwise add: fc_out += attn_residual
__global__ void mtp_add_kernel(__half* __restrict__ fc_out,
                                const __half* __restrict__ attn_residual,
                                int hidden_dim) {
    int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (t >= hidden_dim) return;
    float v = __half2float(fc_out[t]) + __half2float(attn_residual[t]);
    fc_out[t] = __float2half(v);
}

// Apply silu(gate) elementwise to attn_out in-place. gate is the second
// head_dim slice of q_full[h]. Used after the attention scan.
__global__ void mtp_gate_attn_out_kernel(
    __half* __restrict__ attn_out,            // [n_rows, num_heads, head_dim] in/out
    const __half* __restrict__ q_full,        // [n_rows, num_heads, 2*head_dim]
    int num_heads, int head_dim, int n_rows) {
    int t = (blockIdx.x * blockDim.x) + threadIdx.x;
    int total = n_rows * num_heads * head_dim;
    if (t >= total) return;
    int r   = t / (num_heads * head_dim);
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
    if (t >= n_rows * row_elems) return;
    int r   = t / row_elems;
    int rem = t % row_elems;
    const int p = pos + r;  // ring > 0: row p % ring, hi = largest position written + 1
    int64_t off = (static_cast<int64_t>(ring > 0 ? p % ring : p) * row_elems) + rem;
    k_cache[off] = k_step[t];
    v_cache[off] = v_step[t];
    if (hi != nullptr && rem == 0)
        atomicMax(hi, p + 1);
}

// MTP mrope (Qwen3-VL style, mrope_section=[11,11,10] half-counts): pair k in [0,11) ->
// section T (positions[0]); [11,22) -> H (positions[1]); [22,32) -> W (positions[2]).
// Text-only tokens: positions[0]=[1]=[2]=mtp_pos, so mrope reduces to standard partial-rope.
// NeoX pairing: (x[k], x[k+rope_dim/2]) rotated by inv_freq[k]=theta^(-2k/rope_dim).
template <bool IsKv>
__global__ void mtp_mrope_kernel(
    __half* __restrict__ x,           // Q: [n_rows, n_heads, head_dim], K: [n_rows, n_kv_heads, head_dim]
    int n_heads, int head_dim, int rope_dim, float theta,
    int sec0, int sec1, int sec2,    // mrope_section half-counts (sec0+sec1+sec2 == rope_dim/2)
    int pos_t, int pos_h, int pos_w,  // BASE positions; query row (grid y) is added
    // RoPE scaling — mirrors rope.cu's rope_forward_kernel so the draft head
    // rotates identically to the verifier (issue #897). inv_scaling = 1/freq_scale;
    // ext_factor > 0 engages YaRN blending (corr_dim_0/1, attn_factor=mscale).
    float inv_scaling, float ext_factor, float attn_factor, float corr_dim_0, float corr_dim_1,
    // Per-row positions (ragged multi-slot feed); nullptr = base + row.
    const int* __restrict__ d_row_pos = nullptr) {
    int h = blockIdx.x;
    int r = blockIdx.y;  // query row within a batched feed; 0 for M=1 decode
    if (h >= n_heads) return;
    __half* row = x + (((static_cast<int64_t>(r) * n_heads) + h) * head_dim);
    int pairs = rope_dim / 2;
    int s01 = sec0;
    int s12 = sec0 + sec1;
    for (int k = threadIdx.x; k < pairs; k += blockDim.x) {
        // Determine which section this pair belongs to.
        int pos;
        if (d_row_pos != nullptr) pos = d_row_pos[r];
        else if (k < s01) pos = pos_t + r;
        else if (k < s12) pos = pos_h + r;
        else              pos = pos_w + r;
        // cos/sin with the same YaRN / linear-scaling math as the main forward.
        float c, s;
        if (ext_factor != 0.0f) {
            // YaRN mode: per-dimension frequency blending.
            double theta_extrap = static_cast<double>(pos) /
                                  pow(static_cast<double>(theta),
                                      static_cast<double>(2 * k) / static_cast<double>(rope_dim));
            rope_yarn(theta_extrap, inv_scaling, corr_dim_0, corr_dim_1, 2 * k, ext_factor, attn_factor, c, s);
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
    // (void) IsKv — currently unused but reserved for any future per-head
    // GQA/MQA divergences. Both Q and K paths share the same rotation math.
    if (false) (void)IsKv;
}

// Host wrapper: apply YaRN-aware mrope rotation to one MTP step's Q[n_heads,head_dim] and
// K[n_kv_heads,head_dim] in place. Text-only, so the 3 mrope components collapse to `pos`.
// Shared by the draft step and the rope-parity unit test (#897).
void mtp_apply_mrope(const MtpMropeArgs& a) {
    const auto& [d_q, n_heads, d_k, n_kv_heads, head_dim, rope_dim, theta, sec0, sec1, sec2, pos, inv_scaling,
                 ext_factor, attn_factor, corr_dim_0, corr_dim_1, stream, n_rows, d_row_pos] = a;
    if (rope_dim <= 0 || sec0 + sec1 + sec2 != rope_dim / 2 || n_rows <= 0) return;
    const int kBlock = 128;
    if (n_heads > 0 && d_q) {
        mtp_mrope_kernel<false><<<dim3(n_heads, n_rows), kBlock, 0, stream>>>(
            static_cast<__half*>(d_q), n_heads, head_dim, rope_dim, theta, sec0, sec1, sec2,
            pos, pos, pos, inv_scaling, ext_factor, attn_factor, corr_dim_0, corr_dim_1, d_row_pos);
        IMP_CUDA_CHECK_LAUNCH();
    }
    if (n_kv_heads > 0 && d_k) {
        mtp_mrope_kernel<true><<<dim3(n_kv_heads, n_rows), kBlock, 0, stream>>>(
            static_cast<__half*>(d_k), n_kv_heads, head_dim, rope_dim, theta, sec0, sec1, sec2,
            pos, pos, pos, inv_scaling, ext_factor, attn_factor, corr_dim_0, corr_dim_1, d_row_pos);
        IMP_CUDA_CHECK_LAUNCH();
    }
}

// Ragged multi-slot feed kernels (batched verify): each row carries its own KV slot
// and position.
__global__ void mtp_gather_rows_kernel(const __half* __restrict__ src, const int* __restrict__ idx,
                                       __half* __restrict__ dst, int H, int n_rows) {
    const int64_t t = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x;
    if (t >= static_cast<int64_t>(n_rows) * H) return;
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
    if (t >= n_rows * row_elems) return;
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

void mtp_gather_rows(const void* d_src, const int* d_idx, void* d_dst, int cols, int n_rows, cudaStream_t stream) {
    if (n_rows <= 0 || cols <= 0) return;
    const int64_t total = static_cast<int64_t>(n_rows) * cols;
    const int grid = static_cast<int>((total + 255) / 256);
    mtp_gather_rows_kernel<<<grid, 256, 0, stream>>>(static_cast<const __half*>(d_src), d_idx,
                                                     static_cast<__half*>(d_dst), cols, n_rows);
    IMP_CUDA_CHECK_LAUNCH();
}

void mtp_select_slot(MtpDraftWorkspace& ws, int slot) {
    if (slot < 0 || slot >= ws.n_kv_slots || slot == ws.cur_slot || ws.d_k_cache_base == nullptr ||
        !mtp_commit_slot(ws, slot))
        return;
    ws.slot_pos[static_cast<size_t>(ws.cur_slot)] = ws.mtp_pos;
    ws.cur_slot = slot;
    ws.mtp_pos = ws.slot_pos[static_cast<size_t>(slot)];
    ws.d_k_cache = static_cast<__half*>(ws.d_k_cache_base) + (static_cast<size_t>(slot) * ws.kv_slot_elems);
    ws.d_v_cache = static_cast<__half*>(ws.d_v_cache_base) + (static_cast<size_t>(slot) * ws.kv_slot_elems);
}

bool mtp_kv_hi_reset(MtpDraftWorkspace& ws, int slot, cudaStream_t stream) {
    if (ws.d_slot_hi == nullptr)
        return true;
    const bool all = slot < 0 || slot >= ws.n_kv_slots;
    for (int s = 0; s < ws.n_kv_slots; ++s)
        if (all || s == slot)
            ws.slot_hi_bound[static_cast<size_t>(s)] = 0;
    return cudaMemsetAsync(all ? ws.d_slot_hi : ws.d_slot_hi + slot, 0,
                           (all ? static_cast<size_t>(ws.n_kv_slots) : 1) * sizeof(int),
                           stream) == cudaSuccess;
}

bool mtp_kv_hi_floor(MtpDraftWorkspace& ws, int slot, int floor, cudaStream_t stream) {
    if (ws.d_slot_hi == nullptr || slot < 0 || slot >= ws.n_kv_slots)
        return false;
    const int hi = mtp_ring_floor_hi(floor, ws.max_seq_len);
    ws.slot_hi_bound[static_cast<size_t>(slot)] = hi;
    return cudaMemcpyAsync(ws.d_slot_hi + slot, &hi, sizeof(int), cudaMemcpyHostToDevice, stream) ==
           cudaSuccess;
}

// ---------------------------------------------------------------------------
// Workspace alloc/free
// ---------------------------------------------------------------------------
// ws.d_scan_part lives kMtpScanPartOffset bytes into the d_mtp_position allocation.
static float* mtp_scan_part_of(int* pos) {
    return pos != nullptr ? reinterpret_cast<float*>(reinterpret_cast<char*>(pos) + kMtpScanPartOffset)
                          : nullptr;
}
static_assert(sizeof(block_q8_1) == kMtpQ8_1BlockBytes, "mtp_workspace_bytes prices d_q8_1 at this stride");

// Every device buffer of the head goes through here: ws.device_bytes is checked against the plan's
// mtp_workspace_bytes, and the VRAM audit shows the pool as mtp_workspace.
bool mtp_dev_alloc(MtpDraftWorkspace& ws, void** p, size_t bytes) {
    DeviceAllocReq req{p, bytes};
    if (device_alloc_all_n(&req, 1, /*async=*/false, nullptr) != cudaSuccess)
        return false;
    DeviceOwned<void> own;
    own.adopt(*p, bytes, nullptr);  // owned before the push_back can throw
    ws.owned.push_back(std::move(own));
    const size_t footprint = mtp_alloc_footprint(bytes);
    ws.device_bytes += footprint;
    MemAccount::instance().note("mtp_workspace", static_cast<std::ptrdiff_t>(footprint));
    MemAccount::instance().note_range("mtp_workspace", *p, bytes);
    return true;
}

bool mtp_carry_allocate(MtpDraftWorkspace& ws, int rows) {
    if (rows <= 0 || rows > ws.feed_rows_cap || ws.hc_count > 0 || ws.d_carry != nullptr)
        return false;
    const size_t bytes = static_cast<size_t>(std::max(1, ws.n_kv_slots)) * rows * ws.hidden_dim *
                         sizeof(__half);
    if (!mtp_dev_alloc(ws, &ws.d_carry, bytes)) {
        ws.d_carry = nullptr;
        return false;
    }
    ws.carry_rows_cap = rows;
    return true;
}

bool mtp_prenorm_allocate(MtpDraftWorkspace& ws, int rows) {
    if (rows <= 0 || ws.hc_count > 0 || ws.d_prenorm_rows != nullptr)
        return false;
    if (!mtp_dev_alloc(ws, &ws.d_prenorm_rows, static_cast<size_t>(rows) * ws.hidden_dim * sizeof(__half))) {
        ws.d_prenorm_rows = nullptr;
        return false;
    }
    ws.prenorm_rows_cap = rows;
    return true;
}

static void mtp_body_weights(const MtpHead& mtp, const Tensor* (&w)[8]) {
    const Tensor* all[8] = {&mtp.fc,
                            &mtp.q_proj,
                            &mtp.k_proj,
                            &mtp.v_proj,
                            &mtp.o_proj,
                            &mtp.shared_expert_gate_proj,
                            &mtp.shared_expert_up_proj,
                            &mtp.shared_expert_down_proj};
    std::copy(std::begin(all), std::end(all), std::begin(w));
}

constexpr size_t kNvBodyAlign = 256;
constexpr int kNvBodySmallmK = 128;  // gemm_nvfp4_smallm K tile

size_t mtp_body_nvfp4_bytes(const MtpHead& mtp) {
    const Tensor* w[8];
    mtp_body_weights(mtp, w);
    if (mtp.hc_count > 0 || mtp.router.ndim > 0)
        return 0;
    size_t bytes = kNvBodyAlign;  // the absmax scratch float
    for (const Tensor* t : w) {
        if (t->ndim != 2 || t->shape[0] <= 0 || t->shape[1] <= 0 || t->shape[1] % kNvBodySmallmK != 0)
            return 0;
        const size_t n = static_cast<size_t>(t->shape[0]);
        const size_t k = static_cast<size_t>(t->shape[1]);
        bytes += (n * (k / 2) + kNvBodyAlign - 1) / kNvBodyAlign * kNvBodyAlign;
        bytes += (n * (k / 16) + kNvBodyAlign - 1) / kNvBodyAlign * kNvBodyAlign;
    }
    return bytes;
}

size_t mtp_body_nvfp4_ws_bytes(const MtpHead& mtp) {
    if (mtp_body_nvfp4_bytes(mtp) == 0)
        return 0;
    const Tensor* w[8];
    mtp_body_weights(mtp, w);
    int64_t n_max = 0;
    for (const Tensor* t : w)
        n_max = std::max(n_max, t->shape[0]);
    return gemm_nvfp4_smallm_workspace_bytes(static_cast<int>(n_max));
}

bool mtp_body_nvfp4_allocate(const MtpHead& mtp, MtpDraftWorkspace& ws, cudaStream_t stream) {
    const Tensor* w[8];
    mtp_body_weights(mtp, w);
    const size_t bytes = mtp_body_nvfp4_bytes(mtp);
    if (ws.d_nv_body != nullptr || ws.hc_count > 0 || bytes == 0)
        return false;
    for (const Tensor* t : w)
        if (!t->data || !t->on_device || t->qtype != QType::F16)
            return false;
    if (!mtp_dev_alloc(ws, &ws.d_nv_body, bytes)) {
        ws.d_nv_body = nullptr;
        return false;
    }
    if (!mtp_dev_alloc(ws, &ws.d_nv_ws, mtp_body_nvfp4_ws_bytes(mtp)))
        ws.d_nv_ws = nullptr;  // one-row reads only
    auto* base = static_cast<uint8_t*>(ws.d_nv_body);
    size_t off = kNvBodyAlign;
    for (int i = 0; i < 8; i++) {
        const size_t n = static_cast<size_t>(w[i]->shape[0]);
        const size_t k = static_cast<size_t>(w[i]->shape[1]);
        uint8_t* packed = base + off;
        off += (n * (k / 2) + kNvBodyAlign - 1) / kNvBodyAlign * kNvBodyAlign;
        uint8_t* micro = base + off;
        off += (n * (k / 16) + kNvBodyAlign - 1) / kNvBodyAlign * kNvBodyAlign;
        const float ts = calibrate_nvfp4_scales(*w[i], stream, static_cast<float*>(ws.d_nv_body));
        quantize_fp16_to_nvfp4_into(w[i]->data, static_cast<int>(n), static_cast<int>(k), packed, micro, ts,
                                    stream);
        ws.nv_p[i] = packed;
        ws.nv_m[i] = micro;
        ws.nv_ts[i] = ts;
    }
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

bool mtp_workspace_allocate(const MtpWorkspaceAllocateArgs& a) {
    const auto& [ws_p, hidden_dim, vocab_size, n_experts, top_k, expert_d_ff, shared_d_ff, num_heads,
                 num_kv_heads, head_dim, max_seq_len, n_kv_slots_in, hc_count, hc_lowrank] = a;
    MtpDraftWorkspace& ws = *ws_p;
    if (hidden_dim <= 0 || vocab_size <= 0) return false;
    const int n_kv_slots = std::max(1, n_kv_slots_in);
    auto alloc = [&ws](void** p, size_t bytes) { return mtp_dev_alloc(ws, p, bytes); };
    bool ok = true;
    // Phase 2.1 buffers (always allocated)
    ok &= alloc(&ws.d_emb_norm,   hidden_dim * sizeof(__half));
    ok &= alloc(&ws.d_h_norm, hidden_dim * sizeof(__half));
    ok &= alloc(&ws.d_fc_in, sizeof(__half) * 2 * hidden_dim);
    ok &= alloc(&ws.d_fc_out, hidden_dim * sizeof(__half));
    ok &= alloc(&ws.d_h_final, hidden_dim * sizeof(__half));
    ok &= alloc(&ws.d_logits, vocab_size * sizeof(__half));
    ok &= alloc(&ws.d_logits_f32, vocab_size * sizeof(float));
    ok &= alloc(&ws.d_q8_1, sizeof(block_q8_1) * ((hidden_dim + 31) / 32));
    ok &= alloc(&ws.d_d8, sizeof(float) * ((hidden_dim + 31) / 32));
    ok &= alloc(reinterpret_cast<void**>(&ws.d_chain_tokens),
                sizeof(int32_t) * kMtpChainSlots * kMtpMaxChainK);
    ok &= alloc(reinterpret_cast<void**>(&ws.d_argmax), sizeof(int));
    ok &= alloc(reinterpret_cast<void**>(&ws.d_tok), sizeof(int32_t));

    ws.hidden_dim   = hidden_dim;
    ws.n_experts    = n_experts;
    ws.top_k        = top_k;
    ws.expert_d_ff  = expert_d_ff;
    ws.shared_d_ff  = shared_d_ff;
    ws.num_heads    = num_heads;
    ws.num_kv_heads = num_kv_heads;
    ws.head_dim     = head_dim;

    // Phase 2.2.Attn buffers (only if attention dims > 0)
    if (ok && num_heads > 0 && head_dim > 0) {
        ok &= alloc(&ws.d_input_norm,    hidden_dim * sizeof(__half));
        ok &= alloc(&ws.d_q_full, sizeof(__half) * 2 * num_heads * head_dim);
        ok &= alloc(&ws.d_q_attn, sizeof(__half) * num_heads * head_dim);
        if (num_kv_heads > 0) {
            ok &= alloc(&ws.d_k_proj, sizeof(__half) * num_kv_heads * head_dim);
            ok &= alloc(&ws.d_v_proj, sizeof(__half) * num_kv_heads * head_dim);
        }
        ok &= alloc(&ws.d_attn_out, sizeof(__half) * num_heads * head_dim);
        ok &= alloc(&ws.d_attn_residual, hidden_dim * sizeof(__half));
        // Device int for RoPE position (single int); the split-K partials of the scan 256 B behind it, then
        // d_slot_hi [n_kv_slots].
        ok &= alloc(reinterpret_cast<void**>(&ws.d_mtp_position),
                    mtp_slot_hi_offset(num_heads, head_dim) +
                        (static_cast<size_t>(n_kv_slots) * sizeof(int)));
        ws.d_scan_part = mtp_scan_part_of(ws.d_mtp_position);
        ok &= mtp_attn_scan_supported(head_dim);
    }
    // Phase 2.2.Attn+KV buffers: a ring of max_seq_len rows per slot
    if (ok && num_heads > 0 && head_dim > 0 && num_kv_heads > 0 && max_seq_len > 0) {
        ws.d_slot_hi = reinterpret_cast<int*>(reinterpret_cast<char*>(ws.d_mtp_position) +
                                              mtp_slot_hi_offset(num_heads, head_dim));
        ok &= cudaMemset(ws.d_slot_hi, 0, static_cast<size_t>(n_kv_slots) * sizeof(int)) == cudaSuccess;
        ws.slot_hi_bound.assign(static_cast<size_t>(n_kv_slots), 0);
        // n_kv_slots caches in one allocation; the active-slot view starts at
        // slot 0 (mtp_select_slot moves it).
        ws.kv_slot_elems = static_cast<size_t>(max_seq_len) * num_kv_heads * head_dim;
        const size_t kv_bytes = ws.kv_slot_elems * static_cast<size_t>(n_kv_slots) * sizeof(__half);
        ok &= mtp_kv_allocate(ws, kv_bytes, n_kv_slots, ws.kv_growable);
        ws.d_k_cache = ws.d_k_cache_base;
        ws.d_v_cache = ws.d_v_cache_base;
        ws.n_kv_slots = n_kv_slots;
        ws.cur_slot = 0;
        ws.slot_pos.assign(static_cast<size_t>(n_kv_slots), 0);
        ws.max_seq_len = max_seq_len;
        ws.mtp_pos = 0;
    }

    // Phase 2.2 MoE buffers (only if n_experts > 0)
    const bool has_moe = n_experts > 0 && top_k > 0 && expert_d_ff > 0;
    if (ok && has_moe) {
        // Qwen4Exp runs all top_k experts per launch: [top_k, 2 * d_ff] gate|up, [top_k, d_ff] act.
        const size_t slots = hc_count > 0 ? static_cast<size_t>(top_k) : 1;
        ok &= alloc(&ws.d_expert_gate_up,  slots * 2 * expert_d_ff * sizeof(__half));
        ok &= alloc(&ws.d_expert_act,      slots * expert_d_ff * sizeof(__half));
        ok &= alloc(&ws.d_expert_outputs, sizeof(__half) * top_k * hidden_dim);

        // Routing pool (max 1 token for M=1 decode).
        ok &= ws.routing_buf.allocate(/*max_tokens=*/1, /*max_experts=*/n_experts, /*top_k=*/top_k);

        // Pinned host buffers for D2H of routing decision.
        if (ok) {
            ws.h_expert_indices = PinnedBuffer::acquire(cuda_host_pinned_allocator(),
                                                       top_k * sizeof(int));
            ws.h_expert_weights = PinnedBuffer::acquire(cuda_host_pinned_allocator(),
                                                       top_k * sizeof(float));
            ok &= !ws.h_expert_indices.empty() && !ws.h_expert_weights.empty();
        }
    }
    // MLP scratch shared by both variants: the MoE shared expert AND the
    // dense MTP MLP (Qwen3.6 dense checkpoints embed a plain SwiGLU MLP,
    // mapped onto the shared_expert fields — no router, no sigmoid gate).
    if (ok && (has_moe || shared_d_ff > 0)) {
        ok &= alloc(&ws.d_post_norm, hidden_dim * sizeof(__half));
        ok &= alloc(&ws.d_moe_out,   hidden_dim * sizeof(__half));
    }
    if (ok && hc_count > 0 && hc_lowrank > 0) {
        const size_t hw = static_cast<size_t>(hc_count) * hidden_dim * sizeof(__half);
        ok &= alloc(&ws.d_hc_x, hw);
        ok &= alloc(&ws.d_hc_normed, hw);
        ok &= alloc(&ws.d_hc_mixw, hw);
        ok &= alloc(&ws.d_hc_low, static_cast<size_t>(hc_lowrank) * sizeof(__half));
        ok &= alloc(&ws.d_hc_inj, static_cast<size_t>(hc_count) * sizeof(__half));
        ws.hc_count = hc_count;
        ws.hc_lowrank = hc_lowrank;
    }
    if (ok && shared_d_ff > 0) {
        ok &= alloc(&ws.d_shared_gate, shared_d_ff * sizeof(__half));
        ok &= alloc(&ws.d_shared_up,   shared_d_ff * sizeof(__half));
        ok &= alloc(&ws.d_shared_act,  shared_d_ff * sizeof(__half));
        ok &= alloc(&ws.d_shared_out,  hidden_dim * sizeof(__half));
    }

    // Batched prefill-feed scratch: dense-MLP heads with attention + KV cache
    // only (Qwen3.8/3.6-27B embedded head). MoE heads keep the per-pair loop
    // (their routing is per-token anyway). ~61 MiB at Qwen3.8-27B dims.
    if (ok && !has_moe && shared_d_ff > 0 && num_heads > 0 && num_kv_heads > 0 &&
        head_dim > 0 && max_seq_len > 0) {
        const size_t n = kMtpFeedRows;
        bool bok = true;
        // [tokens | row slots | row pos | row src | head pass tables] for the
        // multi-slot feed in one block; its gathered rows and final_norm rows
        // alias batch scratch that is free at those points (see mtp_feed_rows_multislot).
        bok &= alloc(reinterpret_cast<void**>(&ws.d_feed_tokens),
                     ((4 * n) + kMtpPassTableInts) * sizeof(int32_t));
        bok &= mtp_pass_staging_create(ws);
        bok &= alloc(&ws.d_b_emb,      n * hidden_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_h_norm,   n * hidden_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_fc_in,    n * 2 * hidden_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_fc_out,   n * hidden_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_norm,     n * hidden_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_q_full,   n * 2 * num_heads * head_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_q_attn,   n * num_heads * head_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_k,        n * num_kv_heads * head_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_v,        n * num_kv_heads * head_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_attn_out, n * num_heads * head_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_res,      n * hidden_dim * sizeof(__half));
        bok &= alloc(&ws.d_b_gate,     n * shared_d_ff * sizeof(__half));
        bok &= alloc(&ws.d_b_up,       n * shared_d_ff * sizeof(__half));
        bok &= alloc(&ws.d_b_act,      n * shared_d_ff * sizeof(__half));
        if (bok) {
            ws.feed_rows_cap = kMtpFeedRows;
            ws.d_row_slots = ws.d_feed_tokens + n;
            ws.d_row_pos = ws.d_feed_tokens + (2 * n);
            ws.d_row_src = ws.d_feed_tokens + (3 * n);
            ws.d_pass_tables = ws.d_feed_tokens + (4 * n);
            ws.d_b_gather = ws.d_b_h_norm;   // gathered rows, normed in place
            ws.d_b_h_final = ws.d_b_norm;    // free once the MLP consumed the post-norm
        } else {
            // Non-fatal: the per-pair loop still works, just slowly.
            IMP_LOG_WARN("mtp_workspace_allocate: batched-feed scratch alloc failed, "
                         "prefill feed falls back to the per-pair loop");
            ws.feed_rows_cap = 0;
        }
    }

    if (!ok) mtp_workspace_free(ws);
    return ok;
}

void mtp_workspace_free(MtpDraftWorkspace& ws) {
    ws.owned.clear();  // every mtp_dev_alloc buffer; the members below are views of them
    auto frfn = [](void*& p) { p = nullptr; };
    frfn(ws.d_emb_norm);
    frfn(ws.d_h_norm);
    frfn(ws.d_fc_in);
    frfn(ws.d_fc_out);
    frfn(ws.d_h_final);
    frfn(ws.d_logits);
    frfn(ws.d_logits_f32);
    frfn(ws.d_q8_1);
    frfn(ws.d_d8);
    ws.d_chain_tokens = nullptr;
    ws.d_argmax = nullptr;
    ws.d_tok = nullptr;
    frfn(ws.d_post_norm);
    frfn(ws.d_expert_gate_up);
    frfn(ws.d_expert_act);
    frfn(ws.d_prenorm_rows);
    frfn(ws.d_nv_body);
    frfn(ws.d_nv_ws);
    std::fill(std::begin(ws.nv_p), std::end(ws.nv_p), nullptr);
    std::fill(std::begin(ws.nv_m), std::end(ws.nv_m), nullptr);
    ws.prenorm_rows_cap = 0;
    frfn(ws.d_carry);
    ws.carry_rows_cap = 0;
    frfn(ws.d_expert_outputs);
    frfn(ws.d_moe_out);
    frfn(ws.d_shared_gate);
    frfn(ws.d_shared_up);
    frfn(ws.d_shared_act);
    frfn(ws.d_shared_out);
    frfn(ws.d_hc_x);
    frfn(ws.d_hc_normed);
    frfn(ws.d_hc_mixw);
    frfn(ws.d_hc_low);
    frfn(ws.d_hc_inj);
    ws.hc_count = ws.hc_lowrank = 0;
    ws.routing_buf.free();
    ws.h_expert_indices.reset();
    ws.h_expert_weights.reset();
    frfn(ws.d_input_norm);
    frfn(ws.d_q_full);
    frfn(ws.d_q_attn);
    frfn(ws.d_k_proj);
    frfn(ws.d_v_proj);
    frfn(ws.d_attn_out);
    frfn(ws.d_attn_residual);
    ws.d_mtp_position = nullptr;
    ws.d_scan_part = nullptr;  // alias into the d_mtp_position allocation
    mtp_kv_release(ws);        // d_k_cache / d_v_cache are views into the slot allocation
    frfn(ws.d_k_cache_base);
    frfn(ws.d_v_cache_base);
    ws.d_slot_hi = nullptr;  // alias into the d_mtp_position allocation
    ws.d_k_cache = nullptr;
    ws.d_v_cache = nullptr;
    ws.slot_pos.clear();
    ws.slot_hi_bound.clear();
    ws.n_kv_slots = 1;
    ws.cur_slot = 0;
    // Aliases into d_feed_tokens / the batch scratch, never freed on their own.
    ws.d_row_slots = ws.d_row_pos = ws.d_row_src = ws.d_pass_tables = nullptr;
    ws.h_pass_tables.reset();
    ws.pass_tables_copied.reset();
    ws.d_b_gather = ws.d_b_h_final = nullptr;
    ws.d_feed_tokens = nullptr;
    frfn(ws.d_b_emb);
    frfn(ws.d_b_h_norm);
    frfn(ws.d_b_fc_in);
    frfn(ws.d_b_fc_out);
    frfn(ws.d_b_norm);
    frfn(ws.d_b_q_full);
    frfn(ws.d_b_q_attn);
    frfn(ws.d_b_k);
    frfn(ws.d_b_v);
    frfn(ws.d_b_attn_out);
    frfn(ws.d_b_res);
    frfn(ws.d_b_gate);
    frfn(ws.d_b_up);
    frfn(ws.d_b_act);
    ws.feed_rows_cap = 0;
    MemAccount::instance().note("mtp_workspace", -static_cast<std::ptrdiff_t>(ws.device_bytes));
    MemAccount::instance().drop_ranges("mtp_workspace");
    ws.device_bytes = 0;
    ws.mtp_pos = 0;
    ws.max_seq_len = 0;
    ws.hidden_dim = ws.n_experts = ws.top_k = ws.expert_d_ff = ws.shared_d_ff = 0;
    ws.num_heads = ws.num_kv_heads = ws.head_dim = 0;
}

// Body weight w (mtp_body_weights order) applied to `in`: the NVFP4 copy at <= 32 rows, else FP16 gemm.
static void mtp_body_proj(const MtpDraftWorkspace& ws, int w, const Tensor& in, const Tensor& W, Tensor& out,
                          cudaStream_t stream) {
    const int rows = static_cast<int>(in.shape[0]);
    if (ws.nv_p[w] != nullptr && (rows == 1 || (rows <= 32 && ws.d_nv_ws != nullptr))) {
        NvFP4QuantResult nv;
        nv.packed_data = const_cast<void*>(ws.nv_p[w]);
        nv.micro_scales = const_cast<void*>(ws.nv_m[w]);
        nv.tensor_scale = ws.nv_ts[w];
        nv.N = W.shape[0];
        nv.K = W.shape[1];
        const auto* x = static_cast<const half*>(in.data);
        auto* y = static_cast<half*>(out.data);
        if (rows == 1) {
            gemv_nvfp4_kpar(nv, x, y, static_cast<int>(nv.N), static_cast<int>(nv.K), stream);
            return;
        }
        if (gemm_nvfp4_smallm(nv, x, y, rows, static_cast<int>(nv.N), static_cast<int>(nv.K), ws.d_nv_ws,
                              stream))
            return;
    }
    imp::gemm(in, W, out, 1.0f, 0.0f, stream);
}

// ---------------------------------------------------------------------------
// Draft step
// ---------------------------------------------------------------------------
// Gated one-row attention over the MTP KV cache: ws.d_input_norm -> ws.d_attn_residual (o_proj
// output), appends this row's K/V at ws.mtp_pos and advances it. Shared by every layout.
bool mtp_attention_row(const MtpHead& mtp, MtpDraftWorkspace& ws, int hidden_dim, cudaStream_t stream) {
    const int hd = hidden_dim;
    const int nh = ws.num_heads;
    const int nkv = ws.num_kv_heads;
    const int hdh = ws.head_dim;
    // 5.A.2 — Q (full, including gate): q_proj @ d_input_norm → [2 * nh * hdh]
    {
        int64_t in_shape[2]  = {1, hd};
        int64_t out_shape[2] = {1, int64_t{2} * nh * hdh};
        Tensor in_view (ws.d_input_norm, QType::F16, 2, in_shape,  true);
        Tensor out_view(ws.d_q_full,     QType::F16, 2, out_shape, true);
        mtp_body_proj(ws, 1, in_view, mtp.q_proj, out_view, stream);
    }
    // 5.A.3 — K, V: k_proj/v_proj @ d_input_norm → [nkv * hdh] each
    if (ws.d_k_proj && nkv > 0) {
        int64_t in_shape[2]  = {1, hd};
        int64_t out_shape[2] = {1, static_cast<int64_t>(nkv) * hdh};
        Tensor in_view (ws.d_input_norm, QType::F16, 2, in_shape,  true);
        Tensor out_view(ws.d_k_proj,     QType::F16, 2, out_shape, true);
        mtp_body_proj(ws, 2, in_view, mtp.k_proj, out_view, stream);
    }
    if (ws.d_v_proj && nkv > 0) {
        int64_t in_shape[2]  = {1, hd};
        int64_t out_shape[2] = {1, static_cast<int64_t>(nkv) * hdh};
        Tensor in_view (ws.d_input_norm, QType::F16, 2, in_shape,  true);
        Tensor out_view(ws.d_v_proj,     QType::F16, 2, out_shape, true);
        mtp_body_proj(ws, 3, in_view, mtp.v_proj, out_view, stream);
    }

    // Attention path: with a KV ring present, extract Q per-head, apply fused qk-norm+RoPE,
    // append rotated K+V at mtp_pos, run softmax attention over its window (mtp_ring_lo),
    // apply silu(gate). Else fall back to the M=1 broadcast MVP.
    bool use_kv_scan = (ws.d_k_cache != nullptr && ws.d_v_cache != nullptr && ws.max_seq_len > 0);
    if (use_kv_scan) {
        // Extract Q (no gate) from q_full[h,0..head_dim). Layout per head: [q(head_dim),
        // gate(head_dim)] when attn_output_gate=True (Qwen3.6). Nemotron has no gate half:
        // its q_full is already contiguous Q, so this strided copy must not run for it.
        const size_t q_src_pitch = static_cast<size_t>(mtp.attn_output_gate ? 2 * hdh : hdh) *
                                   sizeof(__half);
        if (cudaMemcpy2DAsync(
            /*dst=*/ws.d_q_attn,
            /*dpitch=*/static_cast<size_t>(hdh) * sizeof(__half),
            /*src=*/ws.d_q_full,
            /*spitch=*/q_src_pitch,
            /*width=*/static_cast<size_t>(hdh) * sizeof(__half),
            /*height=*/static_cast<size_t>(nh), cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
            return false;  // before mtp_pos advances: the position is not consumed
        // Per-head RMSNorm on Q and K (Qwen3-style): reshape to [n_heads,head_dim], apply
        // rmsnorm with arch_norm_offset for Qwen3.5/3.6's gamma=1+W convention.
        // Independent of RoPE.
        if (mtp.q_norm.data) {
            int64_t q_shape[2] = {nh, hdh};
            Tensor q_view(ws.d_q_attn, QType::F16, 2, q_shape, /*on_device=*/true);
            imp::rmsnorm(q_view, mtp.q_norm, q_view, ws.rms_norm_eps, stream,
                         ws.arch_norm_offset);
        }
        if (mtp.k_norm.data) {
            int64_t k_shape[2] = {nkv, hdh};
            Tensor k_view(ws.d_k_proj, QType::F16, 2, k_shape, /*on_device=*/true);
            imp::rmsnorm(k_view, mtp.k_norm, k_view, ws.rms_norm_eps, stream,
                         ws.arch_norm_offset);
        }
        // mrope-aware Q/K rotation; text-only tokens reduce all 3 mrope positions to mtp_pos
        // (standard partial-rope). NeoX pairing only.
        // Skipped on NoPE heads (Nemotron-H): main-model attention carries no position either
        // (Mamba layers do); rotating here would put the draft in a different frame, costing
        // accept rate, not correctness.
        if (mtp.attn_rope && ws.rope_dim > 0 &&
            ws.mrope_sec0 + ws.mrope_sec1 + ws.mrope_sec2 == ws.rope_dim / 2) {
            // RoPE-scaling params mirrored from the main forward (issue #897):
            // inv_scaling = 1/freq_scale; ext_factor>0 → YaRN. Defaults leave
            // the base (unscaled) rope unchanged. Text-only → single position.
            mtp_apply_mrope({.d_q = ws.d_q_attn,
                             .n_heads = nh,
                             .d_k = ws.d_k_proj,
                             .n_kv_heads = nkv,
                             .head_dim = hdh,
                             .rope_dim = ws.rope_dim,
                             .theta = ws.rope_theta,
                             .sec0 = ws.mrope_sec0,
                             .sec1 = ws.mrope_sec1,
                             .sec2 = ws.mrope_sec2,
                             .pos = ws.mtp_pos,
                             .inv_scaling = 1.0f / ws.rope_freq_scale,
                             .ext_factor = ws.yarn_ext_factor,
                             .attn_factor = ws.yarn_attn_factor,
                             .corr_dim_0 = ws.yarn_corr_dim_0,
                             .corr_dim_1 = ws.yarn_corr_dim_1,
                             .stream = stream});
        }
        const int pos = ws.mtp_pos;
        // 5.A.4.a — append k_step, v_step into cache at pos
        {
            int block = 256;
            int grid = ((nkv * hdh) + block - 1) / block;
            mtp_kv_append_kernel<<<grid, block, 0, stream>>>(static_cast<const __half*>(ws.d_k_proj),
                                                             static_cast<const __half*>(ws.d_v_proj),
                                                             static_cast<__half*>(ws.d_k_cache),
                                                             static_cast<__half*>(ws.d_v_cache), pos, nkv,
                                                             hdh, /*n_rows=*/1, ws.max_seq_len,
                                                             mtp_active_hi(ws));
            IMP_CUDA_CHECK_LAUNCH();
        }
        // Softmax attention scan over [0,pos+1); scores in dynamic smem (opted in at workspace allocate).
        mtp_attn_scan(ws.d_q_attn, ws.d_k_cache, ws.d_v_cache, ws.d_attn_out, /*base_ctx=*/pos, 1, nh, nkv,
                      hdh, stream, ws.d_scan_part, ws.max_seq_len, mtp_active_hi(ws));
        // 5.A.4.c — silu(gate) * attn_out (in-place). Only when the head
        // actually has a gate half; without one this would multiply the
        // output by a sigmoid of Q itself.
        if (mtp.attn_output_gate) {
            int block = 256;
            int grid = ((nh * hdh) + block - 1) / block;
            mtp_gate_attn_out_kernel<<<grid, block, 0, stream>>>(
                static_cast<__half*>(ws.d_attn_out),
                static_cast<const __half*>(ws.d_q_full),
                nh, hdh, /*n_rows=*/1);
            IMP_CUDA_CHECK_LAUNCH();
        }
        ws.mtp_pos = pos + 1;
    } else if (mtp.attn_output_gate) {
        // MVP fallback: silu(gate) * V_broadcast
        int block = 256;
        int grid = ((nh * hdh) + block - 1) / block;
        mtp_gated_v_broadcast_kernel<<<grid, block, 0, stream>>>(
            static_cast<const __half*>(ws.d_q_full),
            static_cast<const __half*>(ws.d_v_proj),
            static_cast<__half*>(ws.d_attn_out),
            nh, nkv, hdh);
        IMP_CUDA_CHECK_LAUNCH();
    } else {
        // Same fallback without a gate: softmax over one token is identity,
        // so attn_out[h] is just V broadcast across the GQA group.
        const int group = (nkv > 0) ? (nh / nkv) : 1;
        for (int h = 0; h < nh; ++h) {
            const int kv = (group > 0) ? (h / group) : 0;
            if (cudaMemcpyAsync(static_cast<__half*>(ws.d_attn_out) + (static_cast<size_t>(h) * hdh),
                                static_cast<const __half*>(ws.d_v_proj) + (static_cast<size_t>(kv) * hdh),
                                static_cast<size_t>(hdh) * sizeof(__half), cudaMemcpyDeviceToDevice,
                                stream) != cudaSuccess)
                return false;
        }
    }
    // 5.A.5 — o_proj @ d_attn_out → d_attn_residual
    {
        int64_t in_shape[2] = {1, static_cast<int64_t>(nh) * hdh};
        int64_t out_shape[2] = {1, hd};
        Tensor in_view (ws.d_attn_out,      QType::F16, 2, in_shape,  true);
        Tensor out_view(ws.d_attn_residual, QType::F16, 2, out_shape, true);
        mtp_body_proj(ws, 4, in_view, mtp.o_proj, out_view, stream);
    }
    return true;
}

// GGUF lm_head types gemv_dp4a_fp32_batched serves (Q8_0 is its default arm).
static bool mtp_dp4a_lm_head(QType q) {
    switch (q) {
        case QType::Q8_0:
        case QType::Q6_K:
        case QType::Q5_K:
        case QType::Q4_K:
        case QType::Q4_0:
        case QType::Q3_K:
        case QType::Q2_K:
        case QType::IQ4_NL:
        case QType::IQ4_XS:
        case QType::IQ3_S:
            return true;
        default:
            return false;
    }
}

// lm_head GEMV of ws.d_h_final: FP8 / NVFP4 / GGUF dp4a -> d_logits_f32, FP16 / BF16 -> d_logits.
// False (ERROR logged) when the FP8 GEMV refuses its shape or the head has no route: the logits were never
// written. A Q6_K head without an NVFP4 cache entry went to gemm(), which refused it, and the argmax of the
// stale logits fed an out-of-range token to the next draft (illegal address, Qwen3.8-27B-UD-Q4_K_M).
static bool mtp_lm_head_logits(MtpDraftWorkspace& ws, const Tensor& main_lm_head, int hidden_dim,
                               int vocab_size, cudaStream_t stream, const NvFP4QuantResult* lm_head_nvfp4,
                               const void* lm_head_fp8, const float* lm_head_fp8_scales, bool& f32_lm) {
    const bool fp8_lm = lm_head_fp8 != nullptr && lm_head_fp8_scales != nullptr && ws.d_logits_f32 != nullptr;
    const bool nvfp4_lm = !fp8_lm && lm_head_nvfp4 != nullptr && ws.d_logits_f32 != nullptr;
    const bool dp4a_lm = !fp8_lm && !nvfp4_lm && ws.d_logits_f32 != nullptr && ws.d_q8_1 != nullptr &&
                         hidden_dim % 32 == 0 && mtp_dp4a_lm_head(main_lm_head.qtype);
    f32_lm = fp8_lm || nvfp4_lm || dp4a_lm;
    if (fp8_lm) {
        if (gemv_fp8_rowscale_fp32(lm_head_fp8, lm_head_fp8_scales, static_cast<const half*>(ws.d_h_final),
                                   static_cast<float*>(ws.d_logits_f32), vocab_size, hidden_dim, 1, stream))
            return true;
        IMP_LOG_ERROR("mtp: FP8 lm_head GEMV refused its shape (vocab=%d hidden=%d)", vocab_size, hidden_dim);
        return false;
    }
    if (nvfp4_lm) {
        gemv_nvfp4_kpar_fp32(*lm_head_nvfp4, static_cast<const half*>(ws.d_h_final),
                             static_cast<float*>(ws.d_logits_f32), vocab_size, hidden_dim, stream);
        return true;
    }
    if (dp4a_lm) {
        auto* q8 = static_cast<block_q8_1*>(ws.d_q8_1);
        auto* d8 = static_cast<float*>(ws.d_d8);
        quantize_fp16_to_q8_1(static_cast<const half*>(ws.d_h_final), q8, d8, hidden_dim, stream);
        gemv_dp4a_fp32_batched(main_lm_head.qtype, main_lm_head.data, q8, d8,
                               static_cast<float*>(ws.d_logits_f32), vocab_size, hidden_dim, 1,
                               hidden_dim / 32, stream);
        return true;
    }
    if (main_lm_head.qtype != QType::F16 && main_lm_head.qtype != QType::BF16) {
        IMP_LOG_ERROR("mtp: lm_head %s has no draft GEMV (no NVFP4 / FP8 form, no dp4a kernel)",
                      qtype_name(main_lm_head.qtype));
        return false;
    }
    int64_t h_final_shape[2] = {1, hidden_dim};
    int64_t logits_shape[2] = {1, vocab_size};
    Tensor h_final_view(ws.d_h_final, QType::F16, 2, h_final_shape, true);
    Tensor logits_view(ws.d_logits, QType::F16, 2, logits_shape, true);
    imp::gemm(h_final_view, main_lm_head, logits_view, 1.0f, 0.0f, stream);
    return true;
}

// Logits of ws.d_h_final, then argmax into the caller's slot (see mtp_draft_step).
bool mtp_emit_token(MtpDraftWorkspace& ws, const Tensor& main_lm_head, int hidden_dim, int vocab_size,
                    int* out_token_id, cudaStream_t stream, const NvFP4QuantResult* lm_head_nvfp4,
                    int32_t* d_out_token, const void* lm_head_fp8, const float* lm_head_fp8_scales,
                    int32_t* d_top2) {
    // Feed-only step (prefill / verify catch-up): the KV append above is the
    // whole point — skip the lm_head GEMV, argmax and stream sync.
    if (out_token_id == nullptr && d_out_token == nullptr)
        return true;

    // logits = lm_head @ h_final. Prefer the NVFP4 decode-cache view of lm_head when
    // available: full-vocab weight read dominates per-draft cost (~2.5 GB FP16 on Qwen3.6's
    // 248k vocab); NVFP4 reads ~4x less. Draft-only precision; verification stays lossless.
    // FP8 head (gemm.nvfp4_lm_head=fp8) first: its source head may be freed after load.
    // An NVFP4 draft copy over a head prefix (speculative.mtp_draft_vocab) scores rows [0, N) only.
    if (lm_head_nvfp4 != nullptr && lm_head_nvfp4->N > 0 && ws.d_logits_f32 != nullptr &&
        (lm_head_fp8 == nullptr || lm_head_fp8_scales == nullptr))
        vocab_size = mtp_draft_pass_rows(vocab_size, lm_head_nvfp4->N, /*fp8=*/false, /*draft_vocab=*/0);
    bool f32_lm = false;
    if (!mtp_lm_head_logits(ws, main_lm_head, hidden_dim, vocab_size, stream, lm_head_nvfp4, lm_head_fp8,
                            lm_head_fp8_scales, f32_lm))
        return false;
    rowwise_top2_probe(f32_lm ? static_cast<const float*>(ws.d_logits_f32) : nullptr, 1, vocab_size, d_top2,
                       0, stream);

    // argmax straight into caller's device slot: no D2H, no sync (caller drains in one copy).
    if (d_out_token != nullptr) {
        if (f32_lm) {
            mtp_argmax_kernel<<<1, 256, 0, stream>>>(
                static_cast<const float*>(ws.d_logits_f32), vocab_size, d_out_token);
            IMP_CUDA_CHECK_LAUNCH();
        } else {
            mtp_argmax_kernel<<<1, 256, 0, stream>>>(
                static_cast<const __half*>(ws.d_logits), vocab_size, d_out_token);
            IMP_CUDA_CHECK_LAUNCH();
        }
        return true;
    }

    // Step 8: argmax -> device int -> D2H.
    // Host path: persistent argmax scratch (ws.d_argmax) — a per-draft
    // cudaMallocAsync/cudaFreeAsync pair costs host time on the chain.
    int* d_idx = ws.d_argmax;
    DeviceOwned<int> idx_own;  // holds the per-call scratch only (no ws.d_argmax)
    if (d_idx == nullptr) {
        if (device_alloc_all_async(stream, dev_req(d_idx, sizeof(int))) != cudaSuccess) {
            IMP_LOG_ERROR("mtp_draft_step: argmax scratch alloc failed");
            return false;
        }
        idx_own.adopt_async(d_idx, sizeof(int), stream);
    }
    if (f32_lm) {
        mtp_argmax_kernel<<<1, 256, 0, stream>>>(
            static_cast<const float*>(ws.d_logits_f32), vocab_size, d_idx);
        IMP_CUDA_CHECK_LAUNCH();
    } else {
        mtp_argmax_kernel<<<1, 256, 0, stream>>>(
            static_cast<const __half*>(ws.d_logits), vocab_size, d_idx);
        IMP_CUDA_CHECK_LAUNCH();
    }
    if (cudaMemcpyAsync(out_token_id, d_idx, sizeof(int),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        idx_own.reset();
        return false;
    }
    idx_own.reset();
    return cudaStreamSynchronize(stream) == cudaSuccess;  // false: *out_token_id not valid
}

// Attention sub-block gate of mtp_draft_step; Qwen4Exp runs its own layer.
static bool mtp_has_attention(const MtpHead& mtp, const MtpDraftWorkspace& ws) {
    return mtp.layout != MtpLayout::Qwen4Exp && ws.num_heads > 0 && ws.head_dim > 0 &&
           mtp.input_layernorm.data && mtp.q_proj.data && mtp.k_proj.data && mtp.v_proj.data &&
           mtp.o_proj.data;
}

// mtp_attention_row offsets d_v_proj per KV head; num_kv_heads == 0 leaves it unallocated (#2288).
static bool mtp_attention_v_missing(const MtpHead& mtp, const MtpDraftWorkspace& ws) {
    return mtp_has_attention(mtp, ws) && (ws.num_kv_heads <= 0 || ws.d_v_proj == nullptr);
}

// First failure wins (#2211).
static void keep_first(cudaError_t& first, cudaError_t err) {
    if (first == cudaSuccess) first = err;
}

bool mtp_draft_step(const MtpDraftStepArgs& a) {
    const auto& [prev_token_id, d_h_prev, mtp_p, main_tok_emb_p, main_lm_head_p, ws_p, hidden_dim, vocab_size,
                 out_token_id, stream, lm_head_nvfp4, d_prev_token, d_out_token, lm_head_fp8,
                 lm_head_fp8_scales, d_top2] = a;
    const MtpHead& mtp = *mtp_p;
    const Tensor& main_tok_emb = *main_tok_emb_p;
    const Tensor& main_lm_head = *main_lm_head_p;
    MtpDraftWorkspace& ws = *ws_p;
    if (!mtp.loaded) {
        IMP_LOG_ERROR("mtp_draft_step: MTP head not loaded");
        return false;
    }
    if (!d_h_prev) return false;  // out_token_id == nullptr → feed-only step
    if (!ws.d_emb_norm || !ws.d_h_norm || !ws.d_fc_in || !ws.d_fc_out ||
        !ws.d_h_final || !ws.d_logits) {
        IMP_LOG_ERROR("mtp_draft_step: workspace not allocated");
        return false;
    }
    if (main_tok_emb.data == nullptr || main_lm_head.data == nullptr) {
        IMP_LOG_ERROR("mtp_draft_step: main embedding or lm_head not on GPU");
        return false;
    }
    if (d_prev_token == nullptr && (prev_token_id < 0 || prev_token_id >= vocab_size)) {
        IMP_LOG_ERROR("mtp_draft_step: token_id %d out of range [0,%d)",
                      prev_token_id, vocab_size);
        return false;
    }
    if (mtp_attention_v_missing(mtp, ws)) {
        IMP_LOG_ERROR("mtp_draft_step: attention weights without a V projection buffer (num_kv_heads=%d)",
                      ws.num_kv_heads);
        return false;
    }

    // CRITICAL: main model's embedding table is NVFP4-quantized on Qwen3.6-NVFP4 (lm_head
    // is the only ignored module); reading raw FP16 yields the same bit pattern for every
    // token, locking MTP to one prediction. imp::embedding_lookup dispatches by qtype.
    if (d_prev_token != nullptr) {
        // Device-chain input: the previous step's argmax already lives on
        // device — no upload, no scratch.
        int64_t out_shape[2] = {1, hidden_dim};
        Tensor  out_view(ws.d_fc_in, QType::F16, 2, out_shape, /*on_device=*/true);
        imp::embedding_lookup(main_tok_emb, d_prev_token, /*n_tokens=*/1, out_view,
                              main_tok_emb.qtype, stream);
    } else {
        // Upload prev_token_id to the workspace's persistent token-id slot for embedding_lookup's
        // dispatch signature (graph-friendly _from_device overload also exists).
        // Persistent (not per-step): see ws.d_tok in the header; allocated once by mtp_workspace_allocate.
        if (ws.d_tok == nullptr) {
            IMP_LOG_ERROR("mtp_draft_step: token-id scratch not allocated");
            return false;
        }
        int32_t h_tok = static_cast<int32_t>(prev_token_id);
        if (cudaMemcpyAsync(ws.d_tok, &h_tok, sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess)
            return false;
        int64_t out_shape[2] = {1, hidden_dim};
        Tensor  out_view(ws.d_fc_in, QType::F16, 2, out_shape, /*on_device=*/true);
        imp::embedding_lookup(main_tok_emb, ws.d_tok, /*n_tokens=*/1, out_view, main_tok_emb.qtype, stream);
    }

    // Qwen4Exp: hyper-connection layer (compute/mtp_forward_qwen4exp.cu) on the embedding in d_fc_in.
    if (mtp.layout == MtpLayout::Qwen4Exp) {
        if (!mtp_qwen4exp_layer(d_h_prev, mtp, ws, hidden_dim, stream))
            return false;
        return mtp_emit_token(ws, main_lm_head, hidden_dim, vocab_size, out_token_id, stream, lm_head_nvfp4,
                              d_out_token, lm_head_fp8, lm_head_fp8_scales, d_top2);
    }
    cudaError_t copy_err = cudaSuccess;  // first failed D2D copy below; checked before emitting a token

    // emb_norm = RMSNorm(emb, pre_fc_norm_embedding). imp::rmsnorm reads shape[0]=rows,
    // shape[1]=d_model and early-returns when d_model==0; a 1D [hidden_dim] tensor would be
    // misread as rows=hidden_dim, d_model=0 (no-op, uninitialized output). MUST use [1,hidden_dim].
    int64_t shape_2d[2]  = {1, hidden_dim};
    Tensor emb_view(ws.d_fc_in,   QType::F16, 2, shape_2d, /*on_device=*/true);
    Tensor h_view  (const_cast<void*>(d_h_prev), QType::F16, 2, shape_2d, true);
    Tensor emb_n   (ws.d_emb_norm, QType::F16, 2, shape_2d, true);
    Tensor h_n     (ws.d_h_norm,   QType::F16, 2, shape_2d, true);
    imp::rmsnorm(emb_view, mtp.pre_fc_norm_embedding, emb_n, 1e-6f, stream);
    imp::rmsnorm(h_view,   mtp.pre_fc_norm_hidden,    h_n,   1e-6f, stream);

    // Step 3: concat(emb_n, h_n) into d_fc_in (overwrites the temp emb storage).
    {
        int block = 256;
        int grid = ((2 * hidden_dim) + block - 1) / block;
        mtp_concat_kernel<<<grid, block, 0, stream>>>(
            static_cast<const __half*>(ws.d_emb_norm),
            static_cast<const __half*>(ws.d_h_norm),
            static_cast<__half*>(ws.d_fc_in),
            hidden_dim, /*n_rows=*/1);
        IMP_CUDA_CHECK_LAUNCH();
    }

    // Step 4: fc_out = fc @ fc_in  ([hidden_dim, 2*hidden_dim] x [2*hidden_dim] = [hidden_dim])
    {
        int64_t fc_in_shape[2] = {1, int64_t{2} * hidden_dim};
        int64_t fc_out_shape[2] = {1, hidden_dim};
        Tensor fc_in_view (ws.d_fc_in,  QType::F16, 2, fc_in_shape,  true);
        Tensor fc_out_view(ws.d_fc_out, QType::F16, 2, fc_out_shape, true);
        mtp_body_proj(ws, 0, fc_in_view, mtp.fc, fc_out_view, stream);
    }

    // Attention (Qwen3.6 MTP attn_output_gate=True, vllm Qwen3NextAttention): q_proj ->
    // [num_heads,2*head_dim] split per-head into (q,gate); GQA attention -> out[h], then
    // out *= silu(gate) before o_proj. M=1 MVP (no MTP KV history): softmax over one token
    // is identity, so attn_out[h]=V[h//GQA_group] (broadcast); K computed but unused.
    if (mtp_has_attention(mtp, ws)) {
        const int hd  = hidden_dim;

        // 5.A.1 — input_layernorm(fc_out) → d_input_norm
        {
            int64_t hd1[2] = {1, hd};
            Tensor fc_out_view (ws.d_fc_out,    QType::F16, 2, hd1, true);
            Tensor in_view     (ws.d_input_norm,QType::F16, 2, hd1, true);
            imp::rmsnorm(fc_out_view, mtp.input_layernorm, in_view, 1e-6f, stream);
        }
        if (!mtp_attention_row(mtp, ws, hidden_dim, stream))  // 5.A.2 - 5.A.5
            return false;
        // 5.A.6 — residual: fc_out += attn_residual
        {
            int block = 256;
            int grid  = (hd + block - 1) / block;
            mtp_add_kernel<<<grid, block, 0, stream>>>(
                static_cast<__half*>(ws.d_fc_out),
                static_cast<const __half*>(ws.d_attn_residual),
                hd);
            IMP_CUDA_CHECK_LAUNCH();
        }
    }

    // MLP block, two checkpoint variants: MoE (Qwen3.6-35B sidecar) 256-expert top-8 +
    // shared expert with sigmoid gating; Dense (Qwen3.6-27B embedded head) plain SwiGLU MLP
    // loaded onto shared_expert fields, no router/gate, runs as residual+shared path only.
    const bool mtp_has_moe = ws.n_experts > 0 && ws.top_k > 0 && ws.expert_d_ff > 0 &&
                             mtp.router.data != nullptr;
    const bool mtp_has_dense_mlp = !mtp_has_moe && ws.shared_d_ff > 0 &&
                                   mtp.shared_expert_gate_proj.data != nullptr &&
                                   mtp.shared_expert_up_proj.data != nullptr &&
                                   mtp.shared_expert_down_proj.data != nullptr;
    if (mtp_has_moe || mtp_has_dense_mlp) {
        const int hd = hidden_dim;
        const int d_ff_e = ws.expert_d_ff;
        const int d_ff_s = ws.shared_d_ff;
        const int top_k  = ws.top_k;
        const int ne     = ws.n_experts;

        // 5.B.1 — post_attention_layernorm(fc_out) → d_post_norm
        {
            int64_t hd1[2] = {1, hd};
            Tensor fc_out_view (ws.d_fc_out,   QType::F16, 2, hd1, true);
            Tensor pn_view     (ws.d_post_norm,QType::F16, 2, hd1, true);
            imp::rmsnorm(fc_out_view, mtp.post_attention_layernorm, pn_view, 1e-6f, stream);
        }

        if (mtp_has_moe) {
        // 5.B.2 — Router + top-k. moe_gate_topk_fused: router @ post_norm,
        //         softmax, top-k. Writes into ws.routing_buf.
        MoeRoutingResult routing{};
        // Nemotron adds a DeepSeek-style additive bias to the router logits
        // before top-k (`e_score_correction_bias`). Null on the Qwen layout, so
        // that path is unchanged.
        imp::moe_gate_topk_fused(mtp.router.data, ws.d_post_norm, ne, hd, top_k, ws.routing_buf, routing,
                                 stream,
                                 /*use_sigmoid=*/false, /*normalize_weights=*/true,
                                 /*score_bias=*/mtp.router_score_bias.data);

        // D2H copy of expert indices+weights for host-loop per-expert GEMV dispatch.
        // Device-side path (Nemotron, experts restacked at upload): GEMV reads expert id from
        // device memory, so routing never reaches the host - the difference between a
        // capturable draft and one that stalls the pipeline per draft token via a host round trip.
        const bool device_side_experts = mtp.experts_up_stacked.data != nullptr &&
                                         mtp.experts_down_stacked.data != nullptr;
        if (device_side_experts) {
            const int32_t* d_idx = static_cast<const int32_t*>(ws.routing_buf.expert_indices);
            const size_t up_stride = static_cast<size_t>(d_ff_e) * hd;
            const size_t dn_stride = static_cast<size_t>(hd) * d_ff_e;
            // up: y[k] = W_up[e_k] @ post_norm  (shared input → x_stride 0)
            imp::gemv_f16_moe_decode(mtp.experts_up_stacked.data, d_idx,
                                     static_cast<const __half*>(ws.d_post_norm),
                                     static_cast<__half*>(ws.d_expert_gate_up), d_ff_e, hd, up_stride,
                                     /*x_stride=*/0, top_k, stream);
            // act = relu(up)^2 over all top_k slots at once.
            {
                int64_t act_shape[2] = {top_k, d_ff_e};
                Tensor act_t(ws.d_expert_gate_up, QType::F16, 2, act_shape, true);
                imp::relu_sqr_inplace(act_t, stream);
            }
            // down: y[k] = W_down[e_k] @ act[k]  (per-expert input → x_stride d_ff_e)
            imp::gemv_f16_moe_decode(mtp.experts_down_stacked.data, d_idx,
                                     static_cast<const __half*>(ws.d_expert_gate_up),
                                     static_cast<__half*>(ws.d_expert_outputs), hd, d_ff_e, dn_stride,
                                     /*x_stride=*/d_ff_e, top_k, stream);
        } else {
            cudaError_t rb = cudaMemcpyAsync(ws.h_expert_indices.as<int>(), ws.routing_buf.expert_indices,
                                             top_k * sizeof(int), cudaMemcpyDeviceToHost, stream);
            keep_first(rb, cudaMemcpyAsync(ws.h_expert_weights.as<float>(), ws.routing_buf.expert_weights,
                                           top_k * sizeof(float), cudaMemcpyDeviceToHost, stream));
            keep_first(rb, cudaStreamSynchronize(stream));
            if (rb != cudaSuccess)
                return false;  // host expert ids not valid: no GEMV indexes by them

            // Per chosen expert: GEMV gate_up_packed[e]@post_norm, swiglu, GEMV down_packed[e]@act,
            // store to d_expert_outputs[k].
            // experts_gate_up_packed: [ne,2*d_ff_e,hd] FP16; experts_down_packed: [ne,hd,d_ff_e] FP16.
            const size_t gu_per_expert_bytes = static_cast<size_t>(2) * d_ff_e * hd * sizeof(__half);
            const size_t dn_per_expert_bytes = static_cast<size_t>(hd) * d_ff_e * sizeof(__half);

            int64_t gu_shape[2] = {int64_t{2} * d_ff_e, hd};
            int64_t dn_shape[2] = {hd, d_ff_e};

            for (int k = 0; k < top_k; ++k) {
                int e_idx = ws.h_expert_indices.as<int>()[k];
                if (e_idx < 0 || e_idx >= ne) {
                    IMP_LOG_WARN("mtp MoE: invalid expert index %d (top_k=%d)", e_idx, k);
                    continue;
                }

                // Two layouts. Qwen: one packed [ne, 2*d_ff_e, hd] stack, addressed
                // by offset, gate+up → SwiGLU. Nemotron: per-expert 2-D tensors and
                // no gate half at all — squared ReLU, exactly like its main FFN.
                const bool non_gated = mtp.experts_non_gated;
                Tensor gu_view, dn_view;
                if (non_gated) {
                    gu_view = mtp.experts_up[static_cast<size_t>(e_idx)];
                    dn_view = mtp.experts_down[static_cast<size_t>(e_idx)];
                } else {
                    char* gu_base = static_cast<char*>(mtp.experts_gate_up_packed.data) +
                                    (static_cast<size_t>(e_idx) * gu_per_expert_bytes);
                    char* dn_base = static_cast<char*>(mtp.experts_down_packed.data) +
                                    (static_cast<size_t>(e_idx) * dn_per_expert_bytes);
                    gu_view = Tensor(gu_base, QType::F16, 2, gu_shape, true);
                    dn_view = Tensor(dn_base, QType::F16, 2, dn_shape, true);
                }

                // gate_up = gu_view @ post_norm  (width 2*d_ff_e gated, d_ff_e not)
                {
                    int64_t in_shape[2] = {1, hd};
                    int64_t out_shape[2] = {1, non_gated ? d_ff_e : 2 * d_ff_e};
                    Tensor in_view(ws.d_post_norm, QType::F16, 2, in_shape, true);
                    Tensor out_view(ws.d_expert_gate_up, QType::F16, 2, out_shape, true);
                    imp::gemm(in_view, gu_view, out_view, 1.0f, 0.0f, stream);
                }
                if (non_gated) {
                    // act = relu(up)^2, in place — then copied to the act buffer the
                    // down projection reads, keeping the two paths' plumbing identical.
                    int64_t act_shape[2] = {1, d_ff_e};
                    Tensor up_t(ws.d_expert_gate_up, QType::F16, 2, act_shape, true);
                    imp::relu_sqr_inplace(up_t, stream);
                    keep_first(copy_err, cudaMemcpyAsync(ws.d_expert_act, ws.d_expert_gate_up,
                                                         static_cast<size_t>(d_ff_e) * sizeof(__half),
                                                         cudaMemcpyDeviceToDevice, stream));
                } else {
                    // swiglu: gate = first half, up = second half → act = silu(gate)*up
                    int64_t half_shape[2] = {1, d_ff_e};
                    Tensor gate_view(ws.d_expert_gate_up, QType::F16, 2, half_shape, true);
                    Tensor up_view(static_cast<char*>(ws.d_expert_gate_up) + (d_ff_e * sizeof(__half)),
                                   QType::F16, 2, half_shape, true);
                    Tensor act_view(ws.d_expert_act, QType::F16, 2, half_shape, true);
                    imp::swiglu(gate_view, up_view, act_view, stream);
                }
                // down = dn_view @ act → write directly into d_expert_outputs[k * hd]
                {
                    int64_t in_shape[2] = {1, d_ff_e};
                    int64_t out_shape[2] = {1, hd};
                    Tensor in_view(ws.d_expert_act, QType::F16, 2, in_shape, true);
                    __half* out_base = static_cast<__half*>(ws.d_expert_outputs) +
                                       (static_cast<ptrdiff_t>(k) * hd);
                    Tensor out_view(out_base, QType::F16, 2, out_shape, true);
                    imp::gemm(in_view, dn_view, out_view, 1.0f, 0.0f, stream);
                }
            }
        }  // device_side_experts ? ... : host-loop

        // 5.B.5 — Weighted sum + residual: moe_out = fc_out + Σ_k w[k]*expert_outputs[k]
        // Reads expert_weights straight from device memory, so it needs no host
        // copy either — true for both paths above.
        imp::moe_weighted_sum_residual(
            /*expert_outputs=*/ws.d_expert_outputs,
            /*expert_weights=*/ws.routing_buf.expert_weights,
            /*residual=*/      ws.d_fc_out,
            /*output=*/        ws.d_moe_out,
            /*d_model=*/       hd,
            /*top_k=*/         top_k,
            stream);
        } else {
            // Dense variant: no experts — the accumulator starts as the pure
            // residual and the "shared" path below IS the MLP.
            keep_first(copy_err, cudaMemcpyAsync(ws.d_moe_out, ws.d_fc_out, hd * sizeof(__half),
                                                 cudaMemcpyDeviceToDevice, stream));
        }

        // Shared expert / dense MLP: silu(gate_proj*x) * (up_proj*x), optionally scaled by
        // sigmoid(shared_expert_gate*x) (MoE checkpoints only), added to moe_out.
        // Nemotron shared expert is non-gated (up_proj+down_proj only): null gate_proj must not
        // disable it the way it does for a Qwen dense-MLP head.
        const bool shared_non_gated = mtp.experts_non_gated;
        if (d_ff_s > 0 && (mtp.shared_expert_gate_proj.data || shared_non_gated) &&
            mtp.shared_expert_up_proj.data && mtp.shared_expert_down_proj.data) {
            // shared_gate = shared_expert_gate_proj @ post_norm  → [d_ff_s]
            if (!shared_non_gated) {
                int64_t in_shape[2]  = {1, hd};
                int64_t out_shape[2] = {1, d_ff_s};
                Tensor in_view (ws.d_post_norm,   QType::F16, 2, in_shape,  true);
                Tensor out_view(ws.d_shared_gate, QType::F16, 2, out_shape, true);
                mtp_body_proj(ws, 5, in_view, mtp.shared_expert_gate_proj, out_view, stream);
            }
            // shared_up = shared_expert_up_proj @ post_norm  → [d_ff_s]
            {
                int64_t in_shape[2]  = {1, hd};
                int64_t out_shape[2] = {1, d_ff_s};
                Tensor in_view (ws.d_post_norm, QType::F16, 2, in_shape,  true);
                Tensor out_view(ws.d_shared_up, QType::F16, 2, out_shape, true);
                mtp_body_proj(ws, 6, in_view, mtp.shared_expert_up_proj, out_view, stream);
            }
            // shared_act = silu(shared_gate) * shared_up, or relu(up)^2 when the
            // checkpoint has no gate half.
            {
                int64_t s_shape[2] = {1, d_ff_s};
                if (shared_non_gated) {
                    Tensor up_t(ws.d_shared_up, QType::F16, 2, s_shape, true);
                    imp::relu_sqr_inplace(up_t, stream);
                    keep_first(copy_err, cudaMemcpyAsync(ws.d_shared_act, ws.d_shared_up,
                                                         static_cast<size_t>(d_ff_s) * sizeof(__half),
                                                         cudaMemcpyDeviceToDevice, stream));
                } else {
                    Tensor gate_view(ws.d_shared_gate, QType::F16, 2, s_shape, true);
                    Tensor up_view(ws.d_shared_up, QType::F16, 2, s_shape, true);
                    Tensor act_view(ws.d_shared_act, QType::F16, 2, s_shape, true);
                    imp::swiglu(gate_view, up_view, act_view, stream);
                }
            }
            // shared_out = shared_expert_down_proj @ shared_act  → [hd]
            {
                int64_t in_shape[2]  = {1, d_ff_s};
                int64_t out_shape[2] = {1, hd};
                Tensor in_view (ws.d_shared_act, QType::F16, 2, in_shape,  true);
                Tensor out_view(ws.d_shared_out, QType::F16, 2, out_shape, true);
                mtp_body_proj(ws, 7, in_view, mtp.shared_expert_down_proj, out_view, stream);
            }
            // Apply sigmoid(shared_expert_gate · post_norm) scalar to shared_out
            // in-place via the existing fused kernel. MoE checkpoints only —
            // the dense-MLP variant has no gate tensor and is unscaled.
            if (mtp.shared_expert_gate.data != nullptr) {
                imp::shared_expert_gate_scale(
                    /*x_fp16=*/ws.d_post_norm,
                    /*W_fp16=*/mtp.shared_expert_gate.data,
                    /*y_fp16_inout=*/ws.d_shared_out,
                    /*n=*/1,
                    /*d_model=*/hd,
                    /*d=*/hd, stream);
            }

            // moe_out += shared_out → write back into d_fc_out for downstream
            {
                int block = 256;
                int grid  = (hd + block - 1) / block;
                mtp_add_shared_kernel<<<grid, block, 0, stream>>>(
                    static_cast<__half*>(ws.d_moe_out),
                    static_cast<const __half*>(ws.d_shared_out),
                    hd);
                IMP_CUDA_CHECK_LAUNCH();
            }
        }
        // Copy d_moe_out -> d_fc_out (overwrite) so downstream RMSNorm reads the post-transformer
        // hidden state; moe_weighted_sum_residual already added fc_out as residual into d_moe_out.
        keep_first(copy_err, cudaMemcpyAsync(ws.d_fc_out, ws.d_moe_out, hd * sizeof(__half),
                                             cudaMemcpyDeviceToDevice, stream));
    }
    // else: legacy reduced forward (Phase 2.1 behavior) — d_fc_out unchanged.

    // Step 6: h_final = RMSNorm(fc_out, final_norm)
    {
        int64_t hd1_shape[2] = {1, hidden_dim};
        Tensor fc_out_view (ws.d_fc_out,  QType::F16, 2, hd1_shape, true);
        Tensor h_final_view(ws.d_h_final, QType::F16, 2, hd1_shape, true);
        imp::rmsnorm(fc_out_view, mtp.final_norm, h_final_view, 1e-6f, stream);
    }
    if (copy_err != cudaSuccess) {
        IMP_LOG_ERROR("mtp_draft_step: device copy failed: %s", cudaGetErrorString(copy_err));
        return false;
    }

    return mtp_emit_token(ws, main_lm_head, hidden_dim, vocab_size, out_token_id, stream, lm_head_nvfp4,
                          d_out_token, lm_head_fp8, lm_head_fp8_scales, d_top2);
}

namespace {

// Dense-MLP + attention + KV cache only: mirror of the alloc-time gate.
bool mtp_feed_dense_supported(const MtpHead& mtp, const MtpDraftWorkspace& ws) {
    const bool dense_mlp = ws.n_experts == 0 && ws.shared_d_ff > 0 &&
                           mtp.shared_expert_gate_proj.data != nullptr &&
                           mtp.shared_expert_up_proj.data != nullptr &&
                           mtp.shared_expert_down_proj.data != nullptr;
    if (!dense_mlp || ws.num_heads <= 0 || ws.num_kv_heads <= 0 || ws.head_dim <= 0)
        return false;
    return mtp.input_layernorm.data && mtp.q_proj.data && mtp.k_proj.data && mtp.v_proj.data &&
           mtp.o_proj.data && mtp.post_attention_layernorm.data;
}

// Steps 2-6 of the dense feed over n rows: pre-fc norms, concat, fc and K/V for all n; Q, attention, o_proj
// and SwiGLU MLP for the last m rows only (1 = prefill feed, only the last h_final is read).
// kv_attn() appends the n K/V rows and fills ws.d_b_attn_out for the m rows; RoPE rotates row r at rope_pos +
// r or d_rope_pos[r]. No allocation, sync or host read.
template <typename KvAttnFn>
bool mtp_feed_dense_rows(const MtpHead& mtp, MtpDraftWorkspace& ws, Tensor& emb_view, const Tensor& h_view,
                         int H, int n, int m, int rope_pos, const int* d_rope_pos, cudaStream_t stream,
                         KvAttnFn&& kv_attn) {
    const int nh = ws.num_heads;
    const int nkv = ws.num_kv_heads;
    const int hdh = ws.head_dim;
    const int dff = ws.shared_d_ff;
    const int kBlock = 256;
    int64_t nH[2] = {n, H};

    // 2 - twin pre-fc norms (emb in place, hidden into scratch)
    Tensor h_n(ws.d_b_h_norm, QType::F16, 2, nH, true);
    imp::rmsnorm(emb_view, mtp.pre_fc_norm_embedding, emb_view, 1e-6f, stream);
    imp::rmsnorm(h_view, mtp.pre_fc_norm_hidden, h_n, 1e-6f, stream);

    // 3 - row-wise concat -> d_b_fc_in [n, 2H]
    {
        int grid = ((n * 2 * H) + kBlock - 1) / kBlock;
        mtp_concat_kernel<<<grid, kBlock, 0, stream>>>(static_cast<const __half*>(ws.d_b_emb),
                                                       static_cast<const __half*>(ws.d_b_h_norm),
                                                       static_cast<__half*>(ws.d_b_fc_in), H, n);
        IMP_CUDA_CHECK_LAUNCH();
    }

    // 4 - fc: [n, 2H] -> [n, H]
    {
        int64_t in_s[2] = {n, int64_t{2} * H};
        Tensor in_v(ws.d_b_fc_in, QType::F16, 2, in_s, true);
        Tensor out_v(ws.d_b_fc_out, QType::F16, 2, nH, true);
        mtp_body_proj(ws, 0, in_v, mtp.fc, out_v, stream);
    }

    // 5 - attention block. K/V of all n rows; Q, attention, o_proj and the MLP only for the last m rows
    // (the rows whose output is read), written in place at row offset n - m.
    const int off = n - m;
    int64_t mH[2] = {m, H};
    auto rows_at = [&](void* base, int width) {
        return static_cast<void*>(static_cast<char*>(base) +
                                  (static_cast<size_t>(off) * width * sizeof(__half)));
    };
    {
        Tensor fc_v(ws.d_b_fc_out, QType::F16, 2, nH, true);
        Tensor in_v(ws.d_b_norm, QType::F16, 2, nH, true);
        imp::rmsnorm(fc_v, mtp.input_layernorm, in_v, 1e-6f, stream);
        const int q_out = static_cast<int>(mtp.q_proj.shape[0]);
        {
            int64_t out_s[2] = {m, q_out};
            Tensor in_m(rows_at(ws.d_b_norm, H), QType::F16, 2, mH, true);
            Tensor out_v(ws.d_b_q_full, QType::F16, 2, out_s, true);
            mtp_body_proj(ws, 1, in_m, mtp.q_proj, out_v, stream);
        }
        {
            int64_t out_s[2] = {n, static_cast<int64_t>(nkv) * hdh};
            Tensor k_v(ws.d_b_k, QType::F16, 2, out_s, true);
            Tensor v_v(ws.d_b_v, QType::F16, 2, out_s, true);
            mtp_body_proj(ws, 2, in_v, mtp.k_proj, k_v, stream);
            mtp_body_proj(ws, 3, in_v, mtp.v_proj, v_v, stream);
        }
        // Q extract: per-head [q | gate] -> contiguous Q rows; one 2D copy of height m*nh.
        const size_t q_src_pitch = static_cast<size_t>(mtp.attn_output_gate ? 2 * hdh : hdh) * sizeof(__half);
        if (cudaMemcpy2DAsync(ws.d_b_q_attn, static_cast<size_t>(hdh) * sizeof(__half), ws.d_b_q_full,
                              q_src_pitch, static_cast<size_t>(hdh) * sizeof(__half),
                              static_cast<size_t>(m) * nh, cudaMemcpyDeviceToDevice, stream) != cudaSuccess)
            return false;
        if (mtp.q_norm.data) {
            int64_t q_s[2] = {static_cast<int64_t>(m) * nh, hdh};
            Tensor q_v(ws.d_b_q_attn, QType::F16, 2, q_s, true);
            imp::rmsnorm(q_v, mtp.q_norm, q_v, ws.rms_norm_eps, stream, ws.arch_norm_offset);
        }
        if (mtp.k_norm.data) {
            int64_t k_s[2] = {static_cast<int64_t>(n) * nkv, hdh};
            Tensor k_v(ws.d_b_k, QType::F16, 2, k_s, true);
            imp::rmsnorm(k_v, mtp.k_norm, k_v, ws.rms_norm_eps, stream, ws.arch_norm_offset);
        }
        if (mtp.attn_rope && ws.rope_dim > 0 && ws.mrope_sec0 + ws.mrope_sec1 + ws.mrope_sec2 == ws.rope_dim / 2) {
            mtp_apply_mrope({.d_q = nullptr,
                             .n_heads = nh,
                             .d_k = ws.d_b_k,
                             .n_kv_heads = nkv,
                             .head_dim = hdh,
                             .rope_dim = ws.rope_dim,
                             .theta = ws.rope_theta,
                             .sec0 = ws.mrope_sec0,
                             .sec1 = ws.mrope_sec1,
                             .sec2 = ws.mrope_sec2,
                             .pos = rope_pos,
                             .inv_scaling = 1.0f / ws.rope_freq_scale,
                             .ext_factor = ws.yarn_ext_factor,
                             .attn_factor = ws.yarn_attn_factor,
                             .corr_dim_0 = ws.yarn_corr_dim_0,
                             .corr_dim_1 = ws.yarn_corr_dim_1,
                             .stream = stream,
                             .n_rows = n,
                             .d_row_pos = d_rope_pos});
            mtp_apply_mrope({.d_q = ws.d_b_q_attn,
                             .n_heads = nh,
                             .d_k = nullptr,
                             .n_kv_heads = nkv,
                             .head_dim = hdh,
                             .rope_dim = ws.rope_dim,
                             .theta = ws.rope_theta,
                             .sec0 = ws.mrope_sec0,
                             .sec1 = ws.mrope_sec1,
                             .sec2 = ws.mrope_sec2,
                             .pos = rope_pos + off,
                             .inv_scaling = 1.0f / ws.rope_freq_scale,
                             .ext_factor = ws.yarn_ext_factor,
                             .attn_factor = ws.yarn_attn_factor,
                             .corr_dim_0 = ws.yarn_corr_dim_0,
                             .corr_dim_1 = ws.yarn_corr_dim_1,
                             .stream = stream,
                             .n_rows = m,
                             .d_row_pos = d_rope_pos != nullptr ? d_rope_pos + off : nullptr});
        }
        std::forward<KvAttnFn>(kv_attn)();
        if (mtp.attn_output_gate) {
            int grid = ((m * nh * hdh) + kBlock - 1) / kBlock;
            mtp_gate_attn_out_kernel<<<grid, kBlock, 0, stream>>>(static_cast<__half*>(ws.d_b_attn_out),
                                                                  static_cast<const __half*>(ws.d_b_q_full),
                                                                  nh, hdh, m);
            IMP_CUDA_CHECK_LAUNCH();
        }
        // o_proj + residual into fc_out
        {
            int64_t in_s[2] = {m, static_cast<int64_t>(nh) * hdh};
            Tensor in_a(ws.d_b_attn_out, QType::F16, 2, in_s, true);
            Tensor out_v(ws.d_b_res, QType::F16, 2, mH, true);
            mtp_body_proj(ws, 4, in_a, mtp.o_proj, out_v, stream);
            int grid = ((m * H) + kBlock - 1) / kBlock;
            mtp_add_kernel<<<grid, kBlock, 0, stream>>>(static_cast<__half*>(rows_at(ws.d_b_fc_out, H)),
                                                        static_cast<const __half*>(ws.d_b_res), m * H);
            IMP_CUDA_CHECK_LAUNCH();
        }
    }

    // 6 - dense SwiGLU MLP + residual (the per-pair path's 5.B dense arm), last m rows
    {
        Tensor fc_v(rows_at(ws.d_b_fc_out, H), QType::F16, 2, mH, true);
        Tensor pn_v(ws.d_b_norm, QType::F16, 2, mH, true);
        imp::rmsnorm(fc_v, mtp.post_attention_layernorm, pn_v, 1e-6f, stream);
        int64_t ff_s[2] = {m, dff};
        Tensor gate_v(ws.d_b_gate, QType::F16, 2, ff_s, true);
        Tensor up_v(ws.d_b_up, QType::F16, 2, ff_s, true);
        Tensor act_v(ws.d_b_act, QType::F16, 2, ff_s, true);
        mtp_body_proj(ws, 5, pn_v, mtp.shared_expert_gate_proj, gate_v, stream);
        mtp_body_proj(ws, 6, pn_v, mtp.shared_expert_up_proj, up_v, stream);
        imp::swiglu(gate_v, up_v, act_v, stream);
        Tensor down_v(ws.d_b_res, QType::F16, 2, mH, true);
        mtp_body_proj(ws, 7, act_v, mtp.shared_expert_down_proj, down_v, stream);
        int grid = ((m * H) + kBlock - 1) / kBlock;
        mtp_add_shared_kernel<<<grid, kBlock, 0, stream>>>(static_cast<__half*>(rows_at(ws.d_b_fc_out, H)),
                                                           static_cast<const __half*>(ws.d_b_res), m * H);
        IMP_CUDA_CHECK_LAUNCH();
    }
    return true;
}

}  // namespace

// Batched prefill feed (dense heads): same math as mtp_draft_step at M=n_rows instead of
// n_rows M=1 passes. Reading the whole head's weights once per token made prefill
// prohibitively slow; here every GEMM runs once per batch.
bool mtp_feed_batch(const int32_t* h_tokens, const void* d_hidden_rows, int n_rows,
                    const MtpHead& mtp, const Tensor& main_tok_emb,
                    MtpDraftWorkspace& ws, int hidden_dim, cudaStream_t stream) {
    if (!mtp.loaded || n_rows <= 0 || n_rows > ws.feed_rows_cap)
        return false;
    if (h_tokens == nullptr || d_hidden_rows == nullptr || main_tok_emb.data == nullptr)
        return false;
    if (!mtp_feed_dense_supported(mtp, ws))
        return false;
    if (ws.d_k_cache == nullptr || ws.d_v_cache == nullptr || ws.max_seq_len <= 0 || n_rows > ws.max_seq_len)
        return false;

    const int H    = hidden_dim;
    const int n    = n_rows;
    const int nh   = ws.num_heads;
    const int nkv  = ws.num_kv_heads;
    const int hdh  = ws.head_dim;
    const int base = ws.mtp_pos;
    const int kBlock = 256;

    // 1 - token ids H2D + batched embedding lookup -> d_b_emb [n, H]
    if (cudaMemcpyAsync(ws.d_feed_tokens, h_tokens,
                        static_cast<size_t>(n) * sizeof(int32_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return false;
    int64_t nH[2] = {n, H};
    Tensor emb_view(ws.d_b_emb, QType::F16, 2, nH, /*on_device=*/true);
    imp::embedding_lookup(main_tok_emb, ws.d_feed_tokens, n, emb_view,
                          main_tok_emb.qtype, stream);
    Tensor h_view(const_cast<void*>(d_hidden_rows), QType::F16, 2, nH, true);

    // KV append at base..base+n, then the last row's scan (the only output mtp_feed_batch reads)
    auto kv_attn = [&] {
        {
            int grid = ((n * nkv * hdh) + kBlock - 1) / kBlock;
            mtp_kv_append_kernel<<<grid, kBlock, 0, stream>>>(static_cast<const __half*>(ws.d_b_k),
                                                              static_cast<const __half*>(ws.d_b_v),
                                                              static_cast<__half*>(ws.d_k_cache),
                                                              static_cast<__half*>(ws.d_v_cache), base, nkv,
                                                              hdh, n, ws.max_seq_len, mtp_active_hi(ws));
            IMP_CUDA_CHECK_LAUNCH();
        }
        mtp_attn_scan(ws.d_b_q_attn, ws.d_k_cache, ws.d_v_cache, ws.d_b_attn_out, /*base_ctx=*/base + n - 1,
                      1, nh, nkv, hdh, stream, ws.d_scan_part, ws.max_seq_len, mtp_active_hi(ws));
    };
    if (!mtp_feed_dense_rows(mtp, ws, emb_view, h_view, H, n, /*m=*/1, /*rope_pos=*/base,
                             /*d_rope_pos=*/nullptr, stream, kv_attn))
        return false;

    // 7 - final_norm of the LAST row -> ws.d_h_final, mirroring what the
    // per-pair loop leaves behind (the chain reads it when it continues).
    {
        int64_t one[2] = {1, H};
        Tensor last(static_cast<char*>(ws.d_b_fc_out) + (static_cast<size_t>(n - 1) * H * sizeof(__half)),
                    QType::F16, 2, one, true);
        Tensor h_final(ws.d_h_final, QType::F16, 2, one, true);
        imp::rmsnorm(last, mtp.final_norm, h_final, 1e-6f, stream);
    }

    ws.mtp_pos = base + n;
    return true;
}

namespace {
bool mtp_feed_multislot_ready(const MtpHead& mtp, const MtpDraftWorkspace& ws, int n_rows,
                              const void* d_hidden_all, const Tensor& main_tok_emb) {
    if (!mtp.loaded || n_rows <= 0 || n_rows > ws.feed_rows_cap || d_hidden_all == nullptr ||
        main_tok_emb.data == nullptr || !mtp_feed_dense_supported(mtp, ws))
        return false;
    return ws.d_k_cache_base != nullptr && ws.d_v_cache_base != nullptr && ws.d_row_slots != nullptr &&
           ws.d_b_gather != nullptr && ws.d_b_h_final != nullptr;
}
}  // namespace

bool mtp_feed_rows_multislot(const MtpFeedRowsArgs& a) {
    const auto& [h_tokens, d_hidden_all, h_src_rows, n_rows, h_slots, h_pos, mtp_p, emb_p, ws_p, hidden_dim,
                 stream, post_norm, post_norm_eps, post_norm_offset] = a;
    const MtpHead& mtp = *mtp_p;
    const Tensor& main_tok_emb = *emb_p;
    MtpDraftWorkspace& ws = *ws_p;
    int max_pos = 0;
    if (h_tokens == nullptr || h_src_rows == nullptr || h_slots == nullptr || h_pos == nullptr ||
        !mtp_feed_multislot_ready(mtp, ws, n_rows, d_hidden_all, main_tok_emb) ||
        !mtp_feed_tables_valid(ws, h_slots, h_pos, n_rows, &max_pos) ||
        !mtp_commit_slots(ws, h_slots, n_rows))
        return false;
    const size_t bytes = static_cast<size_t>(n_rows) * sizeof(int);
    if (cudaMemcpyAsync(ws.d_feed_tokens, h_tokens, bytes, cudaMemcpyDefault, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_row_slots, h_slots, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_row_pos, h_pos, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess ||
        cudaMemcpyAsync(ws.d_row_src, h_src_rows, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess)
        return false;
    return mtp_feed_rows_multislot_dev({.d_tokens = ws.d_feed_tokens,
                                        .d_hidden_all = d_hidden_all,
                                        .d_src_rows = ws.d_row_src,
                                        .n_rows = n_rows,
                                        .d_slots = ws.d_row_slots,
                                        .d_pos = ws.d_row_pos,
                                        .max_pos = max_pos,
                                        .mtp = mtp_p,
                                        .main_tok_emb = emb_p,
                                        .ws = ws_p,
                                        .hidden_dim = hidden_dim,
                                        .stream = stream,
                                        .post_norm = post_norm,
                                        .post_norm_eps = post_norm_eps,
                                        .post_norm_offset = post_norm_offset});
}

bool mtp_feed_rows_multislot_dev(const MtpFeedRowsDevArgs& a) {
    const auto& [d_tokens, d_hidden_all, d_src_rows, n_rows, d_slots, d_pos, max_pos, mtp_p, emb_p, ws_p,
                 hidden_dim, stream, post_norm, post_norm_eps, post_norm_offset] = a;
    const MtpHead& mtp = *mtp_p;
    const Tensor& main_tok_emb = *emb_p;
    MtpDraftWorkspace& ws = *ws_p;
    if (d_tokens == nullptr || d_src_rows == nullptr || d_slots == nullptr || d_pos == nullptr ||
        !mtp_feed_multislot_ready(mtp, ws, n_rows, d_hidden_all, main_tok_emb))
        return false;
    const int H = hidden_dim;
    const int n = n_rows;
    const int nh = ws.num_heads;
    const int nkv = ws.num_kv_heads;
    const int hdh = ws.head_dim;
    const int kBlock = 256;

    // 1 - gather the hidden rows, batched embedding lookup
    {
        const int64_t total = static_cast<int64_t>(n) * H;
        const int grid = static_cast<int>((total + kBlock - 1) / kBlock);
        mtp_gather_rows_kernel<<<grid, kBlock, 0, stream>>>(static_cast<const __half*>(d_hidden_all),
                                                            d_src_rows, static_cast<__half*>(ws.d_b_gather),
                                                            H, n);
        IMP_CUDA_CHECK_LAUNCH();
    }
    int64_t nH[2] = {n, H};
    Tensor emb_view(ws.d_b_emb, QType::F16, 2, nH, /*on_device=*/true);
    imp::embedding_lookup(main_tok_emb, d_tokens, n, emb_view, main_tok_emb.qtype, stream);

    // Target's final norm on the gathered rows when asked, before the pre-fc norms
    Tensor h_view(ws.d_b_gather, QType::F16, 2, nH, true);
    if (post_norm != nullptr && post_norm->data != nullptr)
        imp::rmsnorm(h_view, *post_norm, h_view, post_norm_eps, stream, post_norm_offset);

    // KV append and scan at per-row slot and position
    auto kv_attn = [&] {
        {
            int grid = ((n * nkv * hdh) + kBlock - 1) / kBlock;
            mtp_kv_append_rows_kernel<<<grid, kBlock, 0, stream>>>(
                static_cast<const __half*>(ws.d_b_k), static_cast<const __half*>(ws.d_b_v),
                static_cast<__half*>(ws.d_k_cache_base), static_cast<__half*>(ws.d_v_cache_base), d_slots,
                d_pos, static_cast<int64_t>(ws.kv_slot_elems), nkv * hdh, n, ws.max_seq_len, ws.d_slot_hi);
            IMP_CUDA_CHECK_LAUNCH();
        }
        mtp_attn_scan_slots({.q = ws.d_b_q_attn,
                             .k_base = ws.d_k_cache_base,
                             .v_base = ws.d_v_cache_base,
                             .out = ws.d_b_attn_out,
                             .d_slots = d_slots,
                             .d_pos = d_pos,
                             .slot_elems = static_cast<int64_t>(ws.kv_slot_elems),
                             .max_pos = max_pos,
                             .n_rows = n,
                             .num_heads = nh,
                             .num_kv_heads = nkv,
                             .head_dim = hdh,
                             .stream = stream,
                             .ring = ws.max_seq_len,
                             .d_hi = ws.d_slot_hi,
                             .split_part = ws.d_scan_part});
    };
    if (!mtp_feed_dense_rows(mtp, ws, emb_view, h_view, H, n, /*m=*/n, /*rope_pos=*/0, d_pos, stream,
                             kv_attn))
        return false;

    // 7 - final_norm of every row (the chain input / LM head input per row)
    {
        Tensor fc_v(ws.d_b_fc_out, QType::F16, 2, nH, true);
        Tensor hf_v(ws.d_b_h_final, QType::F16, 2, nH, true);
        imp::rmsnorm(fc_v, mtp.final_norm, hf_v, 1e-6f, stream);
    }
    return true;
}

}  // namespace imp
