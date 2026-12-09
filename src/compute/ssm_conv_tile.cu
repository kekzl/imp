// Tiled form of ssm_conv1d_prefill_f32_silu_kernel (compute/ssm.cu): a thread owns 2 adjacent channels
// over kTileT tokens and slides the window in registers, so x_in is read once (half2) instead of K times
// (scalar), and the FP32 output leaves as float2. Per output the taps sum in the same k order from 0, then
// bias, then the same SiLU: bit-identical. Separate TU because ssm.cu sits at the kernel LOC ceiling.

#include "compute/ssm.h"
#include "core/log_once.h"
#include "core/logging.h"

#include <cuda_fp16.h>

#include <cstdint>

namespace imp {

namespace {

constexpr int kThreads = 128;
constexpr int kTileT = 16;  // tokens per thread

// The original kernel's snapshot rows for one channel (rare: snap_count tokens per launch at most).
// Slab k, k * snap2_off bytes behind conv_snap, takes the window at snap_n + k rows.
__device__ __forceinline__ void conv_snap_row(const ConvTileArgs& a, const half* x_in, float* conv_snap,
                                              int token, int ch, int real_n, int snap_n, int kernel_size) {
    const int slab = token - (snap_n - 1);
    const bool later = a.snap2_off != 0 && snap_n > 0 && slab > 0 && slab < a.snap_count;
    if (conv_snap && a.conv_prev && ((slab == 0 && snap_n != real_n) || later)) {
        const int rows = token + 1;
        const float* src_state = a.conv_prev + (static_cast<int64_t>(ch) * kernel_size);
        float* snap = reinterpret_cast<float*>(reinterpret_cast<char*>(conv_snap) +
                                               (later ? slab * a.snap2_off : int64_t(0))) +
                      (static_cast<int64_t>(ch) * kernel_size);
        for (int k = 0; k < kernel_size; k++) {
            const int src_t = rows - kernel_size + k;
            snap[k] = (src_t >= 0) ? __half2float(x_in[(src_t * a.channels) + ch])
                                   : src_state[src_t + kernel_size];
        }
    }
}

// grid (channels / 2 / kThreads, ceil(n_tokens / kTileT), n_seq).
template <int K>
__global__ __launch_bounds__(kThreads) void conv1d_silu_tile_kernel(const ConvTileArgs a) {
    const int ch = 2 * static_cast<int>((blockIdx.x * kThreads) + threadIdx.x);
    if (ch >= a.channels)
        return;
    const int seq = static_cast<int>(blockIdx.z);
    float* conv_state = a.conv_state;
    const half* x_in = a.x_in;
    float* x_out = a.x_out_f32;
    float* conv_snap = a.conv_snap;
    if (a.seq_slots) {
        conv_state += static_cast<size_t>(a.seq_slots[seq]) * static_cast<size_t>(a.slot_stride);
        x_in += static_cast<size_t>(seq) * a.n_tokens * a.channels;
        x_out += static_cast<size_t>(seq) * a.n_tokens * a.channels;
        if (seq != 0)
            conv_snap = nullptr;
    }
    const int real_n = a.d_real_n ? min(a.n_tokens, __ldg(a.d_real_n)) : a.n_tokens;
    const int snap_n = (conv_snap && a.d_snap_n) ? min(a.n_tokens, __ldg(a.d_snap_n)) : 0;
    const int t0 = static_cast<int>(blockIdx.y) * kTileT;
    const int t1 = min(t0 + kTileT, a.n_tokens);

    float w0[K], w1[K];
#pragma unroll
    for (int k = 0; k < K; ++k) {
        w0[k] = __half2float(a.weight[(ch * K) + k]);
        w1[k] = __half2float(a.weight[((ch + 1) * K) + k]);
    }
    const float b0 = a.bias ? __half2float(a.bias[ch]) : 0.0f;
    const float b1 = a.bias ? __half2float(a.bias[ch + 1]) : 0.0f;

    // win[k] = input at token t0 - (K - 1) + k, the original kernel's val for that src_t.
    float v0[K], v1[K];
#pragma unroll
    for (int k = 0; k < K - 1; ++k) {
        const int src_t = t0 - (K - 1) + k;
        if (src_t >= 0) {
            const half2 x2 = *reinterpret_cast<const half2*>(x_in +
                                                             (static_cast<int64_t>(src_t) * a.channels) + ch);
            v0[k] = __low2float(x2);
            v1[k] = __high2float(x2);
        } else if (conv_state) {
            const int state_idx = src_t + K;
            v0[k] = (state_idx >= 0 && state_idx < K) ? conv_state[(ch * K) + state_idx] : 0.0f;
            v1[k] = (state_idx >= 0 && state_idx < K) ? conv_state[((ch + 1) * K) + state_idx] : 0.0f;
        } else {
            v0[k] = 0.0f;
            v1[k] = 0.0f;
        }
    }
    half2 xs[kTileT];
#pragma unroll
    for (int i = 0; i < kTileT; ++i)
        if (t0 + i < t1)
            xs[i] = *reinterpret_cast<const half2*>(x_in + (static_cast<int64_t>(t0 + i) * a.channels) + ch);
#pragma unroll
    for (int i = 0; i < kTileT; ++i) {
        const int token = t0 + i;
        if (token >= t1)
            break;
        v0[K - 1] = __low2float(xs[i]);
        v1[K - 1] = __high2float(xs[i]);
        float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
        for (int k = 0; k < K; ++k) {
            s0 += v0[k] * w0[k];
            s1 += v1[k] * w1[k];
        }
        if (a.bias) {
            s0 += b0;
            s1 += b1;
        }
        float2 o;
        o.x = s0 / (1.0f + expf(-s0));
        o.y = s1 / (1.0f + expf(-s1));
        *reinterpret_cast<float2*>(x_out + (static_cast<int64_t>(token) * a.channels) + ch) = o;
        if (conv_snap) {
            conv_snap_row(a, x_in, conv_snap, token, ch, real_n, snap_n, K);
            conv_snap_row(a, x_in, conv_snap, token, ch + 1, real_n, snap_n, K);
        }
#pragma unroll
        for (int k = 0; k < K - 1; ++k) {
            v0[k] = v0[k + 1];
            v1[k] = v1[k + 1];
        }
    }
}

// Moved verbatim from compute/ssm.cu: the shape fallback of the tiled kernel.
// Fused conv1d + SiLU + FP32 output for prefill, replacing 3 kernels (conv->SiLU->FP16-
// >FP32) with one.
// seq_slots/slot_stride (grouped verify, blockIdx.z=sequence): rows are gridDim.z groups
// of n_tokens, group z reads/commits the conv window of pool slot seq_slots[z] (stride in
// floats); nullptr = single-sequence launch (gridDim.z==1). Snapshot written from group 0
// only (every group's row 0 is the same token from the same committed window).
__global__ void ssm_conv1d_prefill_f32_silu_kernel(
    float* __restrict__ conv_state, const half* __restrict__ x_in, const half* __restrict__ weight,
    const half* __restrict__ bias, float* __restrict__ x_out_f32, int n_tokens, int channels, int kernel_size,
    const int* __restrict__ d_real_n, float* __restrict__ conv_snap, const int* __restrict__ d_snap_n,
    const float* __restrict__ conv_prev, const int* __restrict__ seq_slots = nullptr, int64_t slot_stride = 0,
    // Bytes between snap_count slabs from conv_snap on, slab k the window at snap_n + k rows; 0 = one slab.
    int64_t snap2_off = 0, int snap_count = 2) {
    int token = blockIdx.x;
    if (token >= n_tokens)
        return;
    const int seq = blockIdx.z;
    if (seq_slots) {
        conv_state += static_cast<size_t>(seq_slots[seq]) * static_cast<size_t>(slot_stride);
        x_in += static_cast<size_t>(seq) * n_tokens * channels;
        x_out_f32 += static_cast<size_t>(seq) * n_tokens * channels;
        if (seq != 0)
            conv_snap = nullptr;
    }
    const int real_n = d_real_n ? min(n_tokens, __ldg(d_real_n)) : n_tokens;
    // Second commit row for the speculative verify (see the h_state snapshot in
    // gdn.cu): the conv window as of snap_n rows. 0 disables it.
    const int snap_n = (conv_snap && d_snap_n) ? min(n_tokens, __ldg(d_snap_n)) : 0;

    // Channels split across blockIdx.y as well as threads: with the grid keyed on tokens
    // alone, a small speculative verify chunk launched few blocks and left most SMs idle
    // while each walked every channel. Tokens are independent (each reads its own window
    // from x_in, conv_state only for leading positions), and the two state commits below are
    // per channel, so widening the grid changes no result. Prefill keeps the same mapping
    // with more blocks.
    for (int ch = (blockIdx.y * blockDim.x) + threadIdx.x; ch < channels; ch += gridDim.y * blockDim.x) {
        float sum = 0.0f;
        for (int k = 0; k < kernel_size; k++) {
            int src_t = token - (kernel_size - 1) + k;
            float val;
            if (src_t >= 0) {
                val = __half2float(x_in[(static_cast<int64_t>(src_t) * channels) + ch]);
            } else if (conv_state) {
                // Chunked prefill: read trailing context from previous chunk's
                // conv_state instead of zero-padding.  conv_state[ch*K + s]
                // holds the input at global position (chunk_offset - K + s).
                int state_idx = src_t + kernel_size;  // maps to [1..K-1]
                val = (state_idx >= 0 && state_idx < kernel_size) ? conv_state[(ch * kernel_size) + state_idx]
                                                                  : 0.0f;
            } else {
                val = 0.0f;
            }
            sum += val * __half2float(weight[(ch * kernel_size) + k]);
        }
        if (bias)
            sum += __half2float(bias[ch]);

        // Fused SiLU + FP32 output
        x_out_f32[(static_cast<int64_t>(token) * channels) + ch] = sum / (1.0f + expf(-sum));

        // Conv window commit is ssm_conv1d_commit_kernel, launched after this grid. Same window
        // at snap_n rows; its leading values come from the state BEFORE this chunk and must be
        // read from the caller's pre-chunk copy, not conv_state: the commit above writes
        // conv_state from a different block and nothing orders the two. Reading the live buffer
        // here silently picks up whichever block ran first, dropping draft acceptance with no
        // error anywhere.
        const int slab = token - (snap_n - 1);
        const bool later = snap2_off != 0 && snap_n > 0 && slab > 0 && slab < snap_count;
        if (conv_snap && conv_prev && ((slab == 0 && snap_n != real_n) || later)) {
            const int rows = token + 1;  // window as of this many rows
            const float* src_state = conv_prev + (static_cast<int64_t>(ch) * kernel_size);
            float* snap = reinterpret_cast<float*>(reinterpret_cast<char*>(conv_snap) +
                                                   (later ? slab * snap2_off : int64_t(0))) +
                          (static_cast<int64_t>(ch) * kernel_size);
            for (int k = 0; k < kernel_size; k++) {
                int src_t = rows - kernel_size + k;
                snap[k] = (src_t >= 0) ? __half2float(x_in[(src_t * channels) + ch])
                                       : src_state[src_t + kernel_size];
            }
        }
    }
}

bool a_n(const void* p, uintptr_t n) { return (reinterpret_cast<uintptr_t>(p) % n) == 0; }

}  // namespace

void ssm_conv1d_silu_launch(const ConvTileArgs& a, int n_seq, cudaStream_t stream) {
    if (a.n_tokens <= 0 || n_seq <= 0)
        return;
    if (!a.rows_only && a.kernel_size == 4 && a.channels % 2 == 0 && a_n(a.x_in, 4) && a_n(a.x_out_f32, 8)) {
        const dim3 grid(static_cast<unsigned>((a.channels / 2 + kThreads - 1) / kThreads),
                        static_cast<unsigned>((a.n_tokens + kTileT - 1) / kTileT),
                        static_cast<unsigned>(n_seq));
        conv1d_silu_tile_kernel<4><<<grid, kThreads, 0, stream>>>(a);
        IMP_CUDA_CHECK_LAUNCH();
        return;
    }
    static LogOnce s_row_form;
    if (!a.rows_only && s_row_form.first())  // B-183: every local model takes the tile (K 4, even channels)
        IMP_LOG_WARN(
            "ssm conv1d: per-token row kernel (K=%d channels=%d, aligned=%d): the tiled kernel does not "
            "serve this shape",
            a.kernel_size, a.channels, static_cast<int>(a_n(a.x_in, 4) && a_n(a.x_out_f32, 8)));
    // Grid over (tokens, channel tiles, sequences): a 2-row verify chunk still fills the card.
    constexpr int kRowThreads = 256;
    const dim3 grid(a.n_tokens, (a.channels + kRowThreads - 1) / kRowThreads, n_seq);
    ssm_conv1d_prefill_f32_silu_kernel<<<grid, kRowThreads, 0, stream>>>(
        a.conv_state, a.x_in, a.weight, a.bias, a.x_out_f32, a.n_tokens, a.channels, a.kernel_size,
        a.d_real_n, a.conv_snap, a.d_snap_n, a.conv_prev, a.seq_slots, a.slot_stride, a.snap2_off,
        a.snap_count);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp
