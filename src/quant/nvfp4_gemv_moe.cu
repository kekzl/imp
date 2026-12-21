// MoE NVFP4 GEMV kernels (per-expert decode/gate+up/swiglu) + launchers, split out of
// nvfp4_gemm.cu (kernel .cu size gate). MOVED VERBATIM: hot-path numeric code, must stay
// bit-identical. Shared device helpers + tuning constants live in nvfp4_gemm_internal.cuh.

#include "quant/nvfp4_gemm.h"
#include "quant/nvfp4_gemm_internal.cuh"
#include "quant/nvfp4_quant.h"
#include "core/pdl_launch.cuh"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace imp {

// MoE NVFP4 GEMV: per-expert decode projections. Grid: top_k*rows blocks, 128 threads;
// each block computes one row of one expert's output. FP16 input (no Q8_1
// pre-quantization).
__global__ void __launch_bounds__(kKparThreads, 12) gemv_nvfp4_moe_decode_kernel(
    const uint8_t* __restrict__ packed_data, const uint8_t* __restrict__ micro_scales,
    const float* __restrict__ tensor_scales, const int32_t* __restrict__ expert_indices,
    const half* __restrict__ x, half* __restrict__ y, int rows, int K, size_t expert_stride_packed,
    size_t expert_stride_ms, int x_stride, int blocks_per_expert, int x_group,
    const int32_t* __restrict__ entry_flags, int want) {
    const int expert_slot = blockIdx.x / blocks_per_expert;
    if (entry_flags && entry_flags[expert_slot] != want)
        return;
    const int row = blockIdx.x % blocks_per_expert;
    if (row >= rows)
        return;

    const int tid = threadIdx.x;
    const int n_mb = K / kMicroBlockSize;
    const int expert_id = expert_indices[expert_slot];

    const uint8_t* W = packed_data + ((size_t)expert_id * expert_stride_packed);
    const uint8_t* MS = micro_scales + ((size_t)expert_id * expert_stride_ms);
    float ts = tensor_scales[expert_id];
    const half* xi = x + ((size_t)(expert_slot / x_group) * x_stride);

    __shared__ SmemKpar smem;

    float acc = gemv_nvfp4_row(W + ((size_t)row * (K / 2)), MS + ((size_t)row * n_mb), ts, xi, n_mb, tid);

    float total = reduce_kpar(acc, tid, smem.warp_sums);
    if (tid == 0)
        y[((size_t)expert_slot * rows) + row] = __float2half(total);
}

// Fused gate+up MoE NVFP4 GEMV. Grid: dim3(top_k*rows,2), blockIdx.y=0->gate, y=1->up.
__global__ void __launch_bounds__(kKparThreads, 12) gemv_nvfp4_moe_gate_up_fused_kernel(
    const uint8_t* __restrict__ gate_packed, const uint8_t* __restrict__ gate_ms,
    const float* __restrict__ gate_ts, const uint8_t* __restrict__ up_packed,
    const uint8_t* __restrict__ up_ms, const float* __restrict__ up_ts,
    const int32_t* __restrict__ expert_indices, const half* __restrict__ x, half* __restrict__ y_gate,
    half* __restrict__ y_up, int rows, int K, size_t expert_stride_packed, size_t expert_stride_ms,
    int blocks_per_expert) {
    const int expert_slot = blockIdx.x / blocks_per_expert;
    const int row = blockIdx.x % blocks_per_expert;
    if (row >= rows)
        return;

    const int tid = threadIdx.x;
    const int n_mb = K / kMicroBlockSize;
    const int expert_id = expert_indices[expert_slot];
    const bool is_up = (blockIdx.y == 1);

    const uint8_t* W = is_up ? (up_packed + ((size_t)expert_id * expert_stride_packed))
                             : (gate_packed + ((size_t)expert_id * expert_stride_packed));
    const uint8_t* MS = is_up ? (up_ms + ((size_t)expert_id * expert_stride_ms))
                              : (gate_ms + ((size_t)expert_id * expert_stride_ms));
    float ts = is_up ? up_ts[expert_id] : gate_ts[expert_id];
    half* out = is_up ? y_up : y_gate;

    // x_stride = 0 (shared input for gate+up)
    const half* xi = x;

    __shared__ SmemKpar smem;

    float acc = gemv_nvfp4_row(W + ((size_t)row * (K / 2)), MS + ((size_t)row * n_mb), ts, xi, n_mb, tid);

    float total = reduce_kpar(acc, tid, smem.warp_sums);
    if (tid == 0)
        out[((size_t)expert_slot * rows) + row] = __float2half(total);
}

// Multi-row MoE NVFP4 kernels: 8 warps (256 threads), NR rows/block, truly fused gate+up
// (one block computes both dot products), dramatically reducing block count for small K
// (e.g. d_model=2048).

// Multi-row MoE gate+up, blockIdx.y split (gate=0, up=1). One warp per row; threads-per-block
// = NR*32 set by the launcher. No __launch_bounds__: per sm120 testing the override costs
// -4.5% to -20% on GEMV/attention paths (sm120-cuda-expert skill).
template <int NR>
__global__ void gemv_nvfp4_moe_gate_up_mr_kernel(
    const uint8_t* __restrict__ gate_packed, const uint8_t* __restrict__ gate_ms,
    const float* __restrict__ gate_ts, const uint8_t* __restrict__ up_packed,
    const uint8_t* __restrict__ up_ms, const float* __restrict__ up_ts,
    const int32_t* __restrict__ expert_indices, const half* __restrict__ x, half* __restrict__ y_gate,
    half* __restrict__ y_up, int rows, int K, size_t expert_stride_packed, size_t expert_stride_ms,
    int blocks_per_expert) {
    const int expert_slot = blockIdx.x / blocks_per_expert;
    const int local_block = blockIdx.x % blocks_per_expert;
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;

    const int row = (local_block * NR) + warp_id;
    if (row >= rows || warp_id >= NR)
        return;

    const int n_mb = K / kMicroBlockSize;
    const int expert_id = expert_indices[expert_slot];
    const bool is_up = (blockIdx.y == 1);

    const uint8_t* W = is_up ? (up_packed + ((size_t)expert_id * expert_stride_packed))
                             : (gate_packed + ((size_t)expert_id * expert_stride_packed));
    const uint8_t* MS = is_up ? (up_ms + ((size_t)expert_id * expert_stride_ms))
                              : (gate_ms + ((size_t)expert_id * expert_stride_ms));
    float ts = is_up ? up_ts[expert_id] : gate_ts[expert_id];
    half* out = is_up ? y_up : y_gate;

    const uint8_t* row_packed = W + ((size_t)row * (K / 2));
    const uint8_t* row_ms = MS + ((size_t)row * n_mb);

    float acc = warp_k_loop(row_packed, row_ms, ts, n_mb, lane, [&] __device__(const uint8_t* pb, int off) {
        return dot_micro_block(pb, x, off);
    });

    acc = warp_reduce(acc);
    if (lane == 0)
        out[((size_t)expert_slot * rows) + row] = __float2half(acc);
}

// Multi-row MoE NVFP4 decode rows of one block (single weight matrix, e.g., non-gated up or down):
// the code both MR decode kernels below run.
template <int NR>
__device__ __forceinline__ void moe_decode_mr_rows(
    const uint8_t* __restrict__ packed_data, const uint8_t* __restrict__ micro_scales,
    const float* __restrict__ tensor_scales, const int32_t* __restrict__ expert_indices,
    const half* __restrict__ x, half* __restrict__ y, int rows, int K, size_t expert_stride_packed,
    size_t expert_stride_ms, int x_stride, int blocks_per_expert, int x_group,
    const int32_t* __restrict__ entry_flags, int want) {
    const int expert_slot = blockIdx.x / blocks_per_expert;
    if (entry_flags && entry_flags[expert_slot] != want)
        return;
    const int local_block = blockIdx.x % blocks_per_expert;
    const int warp_id = threadIdx.x / 32;
    const int lane = threadIdx.x & 31;

    const int row = (local_block * NR) + warp_id;
    if (row >= rows || warp_id >= NR)
        return;

    const int n_mb = K / kMicroBlockSize;
    const int expert_id = expert_indices[expert_slot];

    const uint8_t* W = packed_data + ((size_t)expert_id * expert_stride_packed) + ((size_t)row * (K / 2));
    const uint8_t* MS = micro_scales + ((size_t)expert_id * expert_stride_ms) + ((size_t)row * n_mb);
    float ts = tensor_scales[expert_id];
    const half* xi = x + ((size_t)(expert_slot / x_group) * x_stride);

    float acc = warp_k_loop(W, MS, ts, n_mb, lane, [&] __device__(const uint8_t* pb, int off) {
        return dot_micro_block(pb, xi, off);
    });

    acc = warp_reduce(acc);
    if (lane == 0)
        y[((size_t)expert_slot * rows) + row] = __float2half(acc);
}

template <int NR>
__global__ void gemv_nvfp4_moe_decode_mr_kernel(const uint8_t* __restrict__ packed_data,
                                                const uint8_t* __restrict__ micro_scales,
                                                const float* __restrict__ tensor_scales,
                                                const int32_t* __restrict__ expert_indices,
                                                const half* __restrict__ x, half* __restrict__ y, int rows,
                                                int K, size_t expert_stride_packed, size_t expert_stride_ms,
                                                int x_stride, int blocks_per_expert, int x_group,
                                                const int32_t* __restrict__ entry_flags, int want) {
    moe_decode_mr_rows<NR>(packed_data, micro_scales, tensor_scales, expert_indices, x, y, rows, K,
                           expert_stride_packed, expert_stride_ms, x_stride, blocks_per_expert, x_group,
                           entry_flags, want);
}

// One matrix of a decode pair: its own weights, slot indices and output.
struct MoeDecodeMat {
    const uint8_t* packed;
    const uint8_t* ms;
    const float* ts;
    const int32_t* idx;
    half* y;
};

// Two MR decodes of one shape in one launch, blockIdx.y picks the matrix: gate and up of a host-expert
// layer sit in different slots, which the one-index gate+up kernel cannot express. Same rows code.
template <int NR>
__global__ void gemv_nvfp4_moe_decode_pair_mr_kernel(MoeDecodeMat m0, MoeDecodeMat m1,
                                                     const half* __restrict__ x, int rows, int K,
                                                     size_t expert_stride_packed, size_t expert_stride_ms,
                                                     int x_stride, int blocks_per_expert, int x_group,
                                                     const int32_t* __restrict__ entry_flags, int want) {
    const MoeDecodeMat m = blockIdx.y == 0 ? m0 : m1;
    moe_decode_mr_rows<NR>(m.packed, m.ms, m.ts, m.idx, x, m.y, rows, K, expert_stride_packed,
                           expert_stride_ms, x_stride, blocks_per_expert, x_group, entry_flags, want);
}

// ---------------------------------------------------------------------------
// MoE NVFP4 host launchers
// ---------------------------------------------------------------------------

// Multi-row dispatch: use MR kernel when K is small enough for warp-level
// reduction (n_mb <= 512, i.e., K <= 8192).
static bool use_moe_multirow(int K) { return (K / kMicroBlockSize) <= 512; }

// Rows per block (former moe.mr_nr), one of {4,8,16,32}: 2026-09-06 sweep, 16/32 lose tg128 -0.96 % /
// -5.15 %, 4 led 8/9 paired runs by less than the host's noise floor. Output bit-identical across NR.
static constexpr int kMoeMrNr = 8;
static int resolve_mr_nr() { return kMoeMrNr; }

// Dispatches a single-output MR-decode launch for the requested NR (one warp/row,
// threads-per-block = NR*32). The thread-count match keeps the
// `row = local_block*NR + warp_id; if (warp_id>=NR) return;` guard from firing, so no idle
// warps.
template <int NR>
static void launch_mr_decode(const NvFP4MoEQuantResult& w, const int32_t* expert_indices, const half* x,
                             half* y, int rows, int K, int x_stride, int top_k, cudaStream_t stream,
                             int x_group, const int32_t* entry_flags, int want) {
    int blocks_per_expert = (rows + NR - 1) / NR;
    int total_blocks = top_k * blocks_per_expert;
    pdl::launch(gemv_nvfp4_moe_decode_mr_kernel<NR>, dim3(total_blocks), dim3(NR * 32), size_t(0), stream,
                reinterpret_cast<const uint8_t*>(w.packed_data),
                reinterpret_cast<const uint8_t*>(w.micro_scales), w.tensor_scales, expert_indices, x, y, rows,
                K, w.expert_stride_packed, w.expert_stride_ms, x_stride, blocks_per_expert, x_group,
                entry_flags, want);
}

void gemv_nvfp4_moe_decode(const NvFP4MoEQuantResult& w, const int32_t* expert_indices, const half* x,
                           half* y, int rows, int K, int x_stride, int top_k, cudaStream_t stream,
                           int x_group, const int32_t* entry_flags, int want) {
    if (use_moe_multirow(K)) {
        switch (resolve_mr_nr()) {
            case 4:
                launch_mr_decode<4>(w, expert_indices, x, y, rows, K, x_stride, top_k, stream, x_group,
                                    entry_flags, want);
                break;
            case 16:
                launch_mr_decode<16>(w, expert_indices, x, y, rows, K, x_stride, top_k, stream, x_group,
                                     entry_flags, want);
                break;
            case 32:
                launch_mr_decode<32>(w, expert_indices, x, y, rows, K, x_stride, top_k, stream, x_group,
                                     entry_flags, want);
                break;
            default:
                launch_mr_decode<8>(w, expert_indices, x, y, rows, K, x_stride, top_k, stream, x_group,
                                    entry_flags, want);
                break;
        }
    } else {
        int total_blocks = top_k * rows;
        pdl::launch(gemv_nvfp4_moe_decode_kernel, dim3(total_blocks), dim3(kKparThreads), size_t(0), stream,
                    reinterpret_cast<const uint8_t*>(w.packed_data),
                    reinterpret_cast<const uint8_t*>(w.micro_scales), w.tensor_scales, expert_indices, x, y,
                    rows, K, w.expert_stride_packed, w.expert_stride_ms, x_stride, rows, x_group, entry_flags,
                    want);
    }
}

// Pair launch only below this many blocks per matrix: Qwen4-35B-A3B host experts, 512 blocks (1 stream)
// 277.0-277.3 -> 281.3-281.5 tok/s, 1536 (3 verify rows) 357.6 -> 359.5-362.5, 4096 (8 streams) loses 0.4 %.
constexpr int kMoePairMaxBlocks = 2048;

bool gemv_nvfp4_moe_decode_pair(const NvFP4MoEQuantResult& w0, const int32_t* idx0, half* y0,
                                const NvFP4MoEQuantResult& w1, const int32_t* idx1, half* y1, const half* x,
                                int rows, int K, int x_stride, int top_k, cudaStream_t stream, int x_group,
                                const int32_t* entry_flags, int want) {
    constexpr int NR = kMoeMrNr;
    const int blocks_per_expert = (rows + NR - 1) / NR;
    if (!use_moe_multirow(K) || w0.expert_stride_packed != w1.expert_stride_packed ||
        w0.expert_stride_ms != w1.expert_stride_ms || top_k * blocks_per_expert > kMoePairMaxBlocks)
        return false;
    auto mat = [](const NvFP4MoEQuantResult& w, const int32_t* idx, half* y) {
        return MoeDecodeMat{reinterpret_cast<const uint8_t*>(w.packed_data),
                            reinterpret_cast<const uint8_t*>(w.micro_scales), w.tensor_scales, idx, y};
    };
    pdl::launch(gemv_nvfp4_moe_decode_pair_mr_kernel<NR>, dim3(top_k * blocks_per_expert, 2), dim3(NR * 32),
                size_t(0), stream, mat(w0, idx0, y0), mat(w1, idx1, y1), x, rows, K, w0.expert_stride_packed,
                w0.expert_stride_ms, x_stride, blocks_per_expert, x_group, entry_flags, want);
    return true;
}

template <int NR>
static void launch_mr_gate_up(const NvFP4MoEQuantResult& gate, const NvFP4MoEQuantResult& up,
                              const int32_t* expert_indices, const half* x, half* y_gate, half* y_up,
                              int rows, int K, int top_k, cudaStream_t stream) {
    int blocks_per_expert = (rows + NR - 1) / NR;
    dim3 grid(top_k * blocks_per_expert, 2);
    pdl::launch(gemv_nvfp4_moe_gate_up_mr_kernel<NR>, grid, dim3(NR * 32), size_t(0), stream,
                reinterpret_cast<const uint8_t*>(gate.packed_data),
                reinterpret_cast<const uint8_t*>(gate.micro_scales), gate.tensor_scales,
                reinterpret_cast<const uint8_t*>(up.packed_data),
                reinterpret_cast<const uint8_t*>(up.micro_scales), up.tensor_scales, expert_indices, x,
                y_gate, y_up, rows, K, gate.expert_stride_packed, gate.expert_stride_ms,
                blocks_per_expert);
}

void gemv_nvfp4_moe_gate_up_fused(const NvFP4MoEQuantResult& gate, const NvFP4MoEQuantResult& up,
                                  const int32_t* expert_indices, const half* x, half* y_gate, half* y_up,
                                  int rows, int K, int top_k, cudaStream_t stream) {
    if (use_moe_multirow(K)) {
        switch (resolve_mr_nr()) {
            case 4:  launch_mr_gate_up<4>(gate, up, expert_indices, x, y_gate, y_up, rows, K, top_k, stream); break;
            case 16: launch_mr_gate_up<16>(gate, up, expert_indices, x, y_gate, y_up, rows, K, top_k, stream); break;
            case 32: launch_mr_gate_up<32>(gate, up, expert_indices, x, y_gate, y_up, rows, K, top_k, stream); break;
            default: launch_mr_gate_up<8>(gate, up, expert_indices, x, y_gate, y_up, rows, K, top_k, stream); break;
        }
    } else {
        dim3 grid(top_k * rows, 2);
        pdl::launch(gemv_nvfp4_moe_gate_up_fused_kernel, grid, dim3(kKparThreads), size_t(0), stream,
                    reinterpret_cast<const uint8_t*>(gate.packed_data),
                    reinterpret_cast<const uint8_t*>(gate.micro_scales), gate.tensor_scales,
                    reinterpret_cast<const uint8_t*>(up.packed_data),
                    reinterpret_cast<const uint8_t*>(up.micro_scales), up.tensor_scales, expert_indices, x,
                    y_gate, y_up, rows, K, gate.expert_stride_packed, gate.expert_stride_ms, rows);
    }
}

// (The fused SwiGLU MoE down-projection kernels were removed: the decode path
// now precomputes silu(gate)*up once via apply_expert_activation + a plain
// gemv_nvfp4_moe_decode — see executor_forward_moe_batch.cu run_moe_decode_fast.)

}  // namespace imp
