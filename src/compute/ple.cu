// Qwen4Exp PLE kernels. See ple.h for the math.

#include "compute/ple.h"

#include <cuda_fp16.h>

#include <algorithm>

#include "core/logging.h"

namespace imp {

namespace {

constexpr int kThreads = 256;
constexpr int kMaxKernel = 8;
constexpr int kConvRowsPerBlock = 64;

__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ float block_sum_(float v) {
    __shared__ float red[kThreads / 32];
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    if ((threadIdx.x & 31) == 0)
        red[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float r = (threadIdx.x < blockDim.x / 32) ? red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1)
            r += __shfl_xor_sync(0xffffffffu, r, off);
        if (threadIdx.x == 0)
            red[0] = r;
    }
    __syncthreads();
    return red[0];
}

// One block per (row, stream): the dot needs the whole row before q's row is overwritten.
__global__ void ple_gate_value_kernel(const half* __restrict__ key, half* __restrict__ q_gv,
                                      const half* __restrict__ value, int hc, int d, float inv_sqrt_d) {
    const int row = blockIdx.x / hc;
    const int s = blockIdx.x % hc;
    const size_t base = ((static_cast<size_t>(row) * hc) + s) * d;
    float dot = 0.0f;
    for (int j = threadIdx.x; j < d; j += blockDim.x)
        dot += __half2float(key[base + j]) * __half2float(q_gv[base + j]);
    float g = block_sum_(dot) * inv_sqrt_d;
    g = copysignf(sqrtf(fmaxf(fabsf(g), 1e-6f)), g);
    const float gate = sigmoidf_(g);
    const half* vrow = value + (static_cast<size_t>(row) * d);
    for (int j = threadIdx.x; j < d; j += blockDim.x)
        q_gv[base + j] = __float2half(gate * __half2float(vrow[j]));
}

__device__ __forceinline__ size_t seq_state_off_(int64_t slot_stride, const int* slots, int s) {
    return static_cast<size_t>((slots ? static_cast<int64_t>(slots[s]) : 0) * slot_stride);
}

// Grid (channels / kThreads, ceil(n / kConvRowsPerBlock)); each thread owns one channel.
// Row t belongs to sequence s = t / rows_per_seq; its past rows start at seq_state_off_(s).
__global__ void ple_conv_add_kernel(const half* __restrict__ gv, const half* __restrict__ gvn,
                                    const half* __restrict__ w, const half* __restrict__ conv_state,
                                    int64_t slot_stride, const int* __restrict__ slots, int rows_per_seq,
                                    half* __restrict__ hidden, int channels, int n, int kernel, int dilation,
                                    int state_len) {
    const int c = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (c >= channels)
        return;
    float wk[kMaxKernel];
    for (int k = 0; k < kernel; k++)
        wk[k] = __half2float(w[(static_cast<size_t>(c) * kernel) + k]);
    const int t0 = blockIdx.y * kConvRowsPerBlock;
    const int t1 = min(n, t0 + kConvRowsPerBlock);
    for (int t = t0; t < t1; t++) {
        const int s = t / rows_per_seq;
        const int row0 = s * rows_per_seq;
        const half* st = conv_state + seq_state_off_(slot_stride, slots, s);
        float acc = 0.0f;
        for (int k = 0; k < kernel; k++) {
            const int tp = t - row0 - ((kernel - 1 - k) * dilation);
            const half x = (tp >= 0) ? gvn[(static_cast<size_t>(row0 + tp) * channels) + c]
                                     : st[(static_cast<size_t>(state_len + tp) * channels) + c];
            acc += wk[k] * __half2float(x);
        }
        const size_t i = (static_cast<size_t>(t) * channels) + c;
        const float out = __half2float(gv[i]) + (acc * sigmoidf_(acc));
        hidden[i] = __float2half(__half2float(hidden[i]) + out);
    }
}

// Grid (channels / kThreads, n_seq). One thread per (channel, sequence) reads its state_len
// new values before writing: no cross-thread hazard. d_rows (device, nullable): rows committed
// per sequence (verify chunk: real rows, or 1 for the row-0 snapshot), plus rows_add, capped at
// rows_per_seq. n_slabs > 1: slab k, k * slab_bytes behind dst_state, takes rows + k (later-row snapshots).
__global__ void ple_conv_shift_kernel(const half* __restrict__ gvn, const half* src_state, half* dst_state,
                                      int64_t slot_stride, const int* __restrict__ slots, int rows_per_seq,
                                      const int* __restrict__ d_rows, int rows_add, int channels,
                                      int state_len, int n_slabs = 1, int64_t slab_bytes = 0) {
    const int c = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (c >= channels)
        return;
    const int s = blockIdx.y;
    const int row0 = s * rows_per_seq;
    const size_t off = seq_state_off_(slot_stride, slots, s);
    const half* st = src_state + off;
    for (int k = 0; k < n_slabs; k++) {
        const int rows = d_rows ? min(rows_per_seq, max(0, __ldg(d_rows) + rows_add + k)) : rows_per_seq;
        half* out = reinterpret_cast<half*>(reinterpret_cast<char*>(dst_state) + (k * slab_bytes)) + off;
        half nv[kMaxKernel * kMaxKernel];
        for (int r = 0; r < state_len; r++) {
            const int tp = rows - state_len + r;
            nv[r] = (tp >= 0) ? gvn[(static_cast<size_t>(row0 + tp) * channels) + c]
                              : st[(static_cast<size_t>(state_len + tp) * channels) + c];
        }
        for (int r = 0; r < state_len; r++)
            out[(static_cast<size_t>(r) * channels) + c] = nv[r];
    }
}

// 4 bytes per thread: one 32-bit load, two 32-bit stores; the 256-entry table lives in smem.
__global__ void ple_fp8_lut_expand_kernel(const uint32_t* __restrict__ raw, const uint16_t* __restrict__ lut,
                                          uint2* __restrict__ out, int64_t n4) {
    __shared__ uint16_t s_lut[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x)
        s_lut[i] = lut[i];
    __syncthreads();
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = (static_cast<int64_t>(blockIdx.x) * blockDim.x) + threadIdx.x; i < n4; i += stride) {
        const uint32_t b = raw[i];
        const uint32_t lo = s_lut[b & 0xFFu] | (static_cast<uint32_t>(s_lut[(b >> 8) & 0xFFu]) << 16);
        const uint32_t hi = s_lut[(b >> 16) & 0xFFu] | (static_cast<uint32_t>(s_lut[b >> 24]) << 16);
        out[i] = make_uint2(lo, hi);
    }
}

// One block per row: thread 0 hashes (ngram_hash with t = 0) and shifts the context, then every
// thread copies 16-byte pieces of the row's n_heads table rows over PCIe.
__global__ void ple_ngram_gather_kernel(PleNGramDevice t, const int32_t* __restrict__ tokens,
                                        int32_t* __restrict__ ctx, uint8_t* __restrict__ out) {
    __shared__ int64_t s_id[kPleMaxHeads];
    const int s = static_cast<int>(blockIdx.x);
    const int c = t.ngram_size - 1;
    if (threadIdx.x == 0) {
        int32_t* row_ctx = ctx + (static_cast<ptrdiff_t>(s) * c);
        int64_t hist[kPleMaxNGram];
        for (int i = 0; i < c; i++)
            hist[i] = row_ctx[i];
        hist[c] = tokens[s];
        int64_t shifted[kPleMaxNGram];
        bool blocked = false;  // an EOS at any position in [pos-s, pos-1] ends the segment
        for (int k = 0; k < t.ngram_size; k++) {
            if (k > 0 && hist[c - k] == t.eos)
                blocked = true;
            shifted[k] = blocked ? t.eos : hist[c - k];
        }
        const int heads_per_ngram = t.n_heads / max(c, 1);  // launcher: ngram_size >= 2
        uint64_t mixed = static_cast<uint64_t>(shifted[0]) * static_cast<uint64_t>(t.multipliers[0]);
        for (int g = 2; g <= t.ngram_size; g++) {
            mixed ^= static_cast<uint64_t>(shifted[g - 1]) * static_cast<uint64_t>(t.multipliers[g - 1]);
            const auto m = static_cast<int64_t>(mixed);
            for (int h = (g - 2) * heads_per_ngram; h < (g - 1) * heads_per_ngram; h++) {
                int64_t r = m % t.vocab_sizes[h];
                if (r < 0)
                    r += t.vocab_sizes[h];
                s_id[h] = r + t.offsets[h];
            }
        }
        for (int i = 0; i + 1 < c; i++)
            row_ctx[i] = static_cast<int32_t>(hist[i + 1]);
        row_ctx[c - 1] = static_cast<int32_t>(hist[c]);
    }
    __syncthreads();
    const int row_bytes = t.n_heads * t.head_dim;
    uint8_t* dst = out + (static_cast<ptrdiff_t>(s) * row_bytes);
    for (int b = static_cast<int>(threadIdx.x) * 16; b < row_bytes; b += static_cast<int>(blockDim.x) * 16) {
        const int64_t id = s_id[b / t.head_dim];
        uint4 v = make_uint4(0, 0, 0, 0);
        if (id >= 0 && id < t.total_rows)
            v = *reinterpret_cast<const uint4*>(t.rows + (id * t.head_dim) + (b % t.head_dim));
        *reinterpret_cast<uint4*>(dst + b) = v;
    }
}

}  // namespace

void ple_ngram_gather_device(const PleNGramDevice& t, const int32_t* tokens, int32_t* ctx, int n,
                             uint8_t* out_raw, cudaStream_t stream) {
    if (n <= 0)
        return;
    IMP_CHECK(t.rows != nullptr && t.ngram_size >= 2 && t.ngram_size <= kPleMaxNGram && t.n_heads > 0 &&
                  t.n_heads <= kPleMaxHeads && t.n_heads % (t.ngram_size - 1) == 0 && t.head_dim % 16 == 0,
              "ple_ngram_gather_device: unsupported table (ngram %d, heads %d, head_dim %d)", t.ngram_size,
              t.n_heads, t.head_dim);
    ple_ngram_gather_kernel<<<n, kThreads, 0, stream>>>(t, tokens, ctx, out_raw);
    IMP_CUDA_CHECK_LAUNCH();
}

void ple_fp8_lut_expand(const uint8_t* raw, const uint16_t* lut, uint16_t* out, int64_t count,
                        cudaStream_t stream) {
    if (count <= 0)
        return;
    IMP_CHECK(count % 4 == 0, "ple_fp8_lut_expand: %lld bytes, need a multiple of 4",
              static_cast<long long>(count));
    const int64_t n4 = count / 4;
    constexpr int64_t kMaxBlocks = 1360;  // 170 SMs x 8
    const int blocks = static_cast<int>(std::min<int64_t>((n4 + kThreads - 1) / kThreads, kMaxBlocks));
    ple_fp8_lut_expand_kernel<<<blocks, kThreads, 0, stream>>>(reinterpret_cast<const uint32_t*>(raw), lut,
                                                               reinterpret_cast<uint2*>(out), n4);
    IMP_CUDA_CHECK_LAUNCH();
}

void ple_gate_value(const Tensor& key, Tensor& q_gv, const Tensor& value, int hc, int d,
                    cudaStream_t stream) {
    const int rows = static_cast<int>(q_gv.shape[0]);
    if (rows == 0)
        return;
    ple_gate_value_kernel<<<rows * hc, kThreads, 0, stream>>>(static_cast<const half*>(key.data),
                                                              static_cast<half*>(q_gv.data),
                                                              static_cast<const half*>(value.data), hc, d,
                                                              rsqrtf(static_cast<float>(d)));
    IMP_CUDA_CHECK_LAUNCH();
}

void ple_conv_add(const PleConvAddArgs& a) {
    const auto& [gv_p, gvn_p, w_p, conv_state, slot_stride, slots, n_seq, hidden_p, channels, kernel,
                 dilation, stream, snap_state, d_snap_n, d_real_n, snap2_state, snap_rows, snap_count] = a;
    const Tensor& gv = *gv_p;
    const Tensor& gvn = *gvn_p;
    const Tensor& w = *w_p;
    Tensor& hidden = *hidden_p;
    const int n = static_cast<int>(gv.shape[0]);
    const int state_len = (kernel - 1) * dilation;
    if (n == 0 || n_seq <= 0)
        return;
    if (kernel > kMaxKernel || state_len > kMaxKernel * kMaxKernel || n % n_seq != 0 || conv_state == nullptr)
        throw_runtime_error("ple_conv_add: kernel %d dilation %d rows %d sequences %d state %p not supported",
                            kernel, dilation, n, n_seq, conv_state);
    const int rows_per_seq = n / n_seq;
    const dim3 grid((channels + kThreads - 1) / kThreads, (n + kConvRowsPerBlock - 1) / kConvRowsPerBlock);
    ple_conv_add_kernel<<<grid, kThreads, 0, stream>>>(static_cast<const half*>(gv.data),
                                                       static_cast<const half*>(gvn.data),
                                                       static_cast<const half*>(w.data),
                                                       static_cast<const half*>(conv_state), slot_stride,
                                                       slots, rows_per_seq, static_cast<half*>(hidden.data),
                                                       channels, n, kernel, dilation, state_len);
    IMP_CUDA_CHECK_LAUNCH();
    const dim3 sgrid(grid.x, n_seq);
    const half* gvn_h = static_cast<const half*>(gvn.data);
    half* st = static_cast<half*>(conv_state);
    if (snap_state != nullptr && d_snap_n != nullptr && n_seq == 1) {  // before the commit overwrites st
        ple_conv_shift_kernel<<<sgrid, kThreads, 0, stream>>>(gvn_h, st, static_cast<half*>(snap_state), 0,
                                                              nullptr, rows_per_seq, d_snap_n, 0, channels,
                                                              state_len);
        IMP_CUDA_CHECK_LAUNCH();
        if (snap2_state != nullptr && snap_count > 1) {  // slab k: state after d_snap_n + k rows
            const int64_t slab_bytes = static_cast<char*>(snap2_state) - static_cast<char*>(snap_state);
            ple_conv_shift_kernel<<<sgrid, kThreads, 0, stream>>>(gvn_h, st, static_cast<half*>(snap2_state),
                                                                  0, nullptr, rows_per_seq, d_snap_n, 1,
                                                                  channels, state_len, snap_count - 1,
                                                                  slab_bytes);
            IMP_CUDA_CHECK_LAUNCH();
        }
    } else if (snap_state != nullptr && snap_rows > 0 && snap_rows < n && n_seq == 1) {
        // In-pass prefix snapshot: the commit below over snap_rows rows, into snap_state.
        ple_conv_shift_kernel<<<sgrid, kThreads, 0, stream>>>(gvn_h, st, static_cast<half*>(snap_state), 0,
                                                              nullptr, snap_rows, nullptr, 0, channels,
                                                              state_len);
        IMP_CUDA_CHECK_LAUNCH();
    }
    ple_conv_shift_kernel<<<sgrid, kThreads, 0, stream>>>(gvn_h, st, st, slot_stride, slots, rows_per_seq,
                                                          n_seq == 1 ? d_real_n : nullptr, 0, channels,
                                                          state_len);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace imp
