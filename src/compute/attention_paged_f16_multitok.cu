// F16 paged decode, TOK tokens/warp iteration, HPC Q heads/CTA (process_diag_paged_f16_multitok).
// A lane holds HEAD_DIM/32 contiguous elements, loads TOK rows straight from global before any
// reduction; the K row is converted once and dotted against HPC Q heads. Grid: n_kv_heads x
// (n_q_per_kv/HPC) CTAs/sequence. Softmax state is unnormalized (m,l,o), normalized once at the
// end so the cross-warp merge is unchanged. HD=64/128/256/512; sliding window + StreamingLLM sentinel
// as in the FP8 kernel; sink-token geometry stays on the cooperative kernel.
// Split-K instance (batch x heads below the CTA target): walks its block share and writes one
// (m,l,o) partial/head for the shared reduce kernel.
#include "compute/attention_paged.h"
#include "compute/attention_paged_f16_multitok.cuh"
#include "core/pdl_device.cuh"
#include "core/logging.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cfloat>

namespace imp {

namespace {

template <int HEAD_DIM, int TOK, int HPC>
__global__ void __launch_bounds__(BLOCK_THREADS) paged_attention_decode_f16_multitok_kernel(
    const half* __restrict__ Q, const half* __restrict__ K_cache, const half* __restrict__ V_cache,
    half* __restrict__ O, const int* __restrict__ block_tables, const int* __restrict__ context_lens,
    int n_heads, int n_kv_heads, int n_q_per_kv, int block_size, float scale, int max_num_blocks,
    int sliding_window, float softcap, const half* __restrict__ attn_sinks) {
    constexpr int ELEMS = HEAD_DIM / WARP_SIZE;
    static_assert(ELEMS == 2 || ELEMS == 4 || ELEMS == 8 || ELEMS == 16,
                  "HD=64 / 128 / 256 / 512 (u32 / uint2 / uint4 / 2x uint4 per lane)");

    const int batch_idx = blockIdx.x;
    const int groups_per_kv = n_q_per_kv / HPC;
    const int kv_head = blockIdx.y / groups_per_kv;
    const int head0 = (kv_head * n_q_per_kv) + ((blockIdx.y % groups_per_kv) * HPC);
    const int ctx_len = context_lens[batch_idx];
    if (ctx_len <= 0)
        return;

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int lane_offset = lane_id * ELEMS;

    float q_reg[HPC][ELEMS];
    load_q_heads<HEAD_DIM, HPC>(Q, batch_idx, n_heads, head0, lane_offset, q_reg);

    const int* bt = block_tables + ((int64_t)batch_idx * max_num_blocks);
    const int kv_block_stride = block_size * n_kv_heads * HEAD_DIM;
    const int kv_slot_stride = n_kv_heads * HEAD_DIM;

    HeadState<HEAD_DIM, HPC> st;
    st.init();

    int effective_start = 0;
    if (sliding_window > 0 && ctx_len > sliding_window)
        effective_start = ctx_len - sliding_window;
    const int first_block = effective_start / block_size;
    const int num_ctx_blocks = (ctx_len + block_size - 1) / block_size;

    // #2218 bounded: kv_head * HEAD_DIM <= kMaxHeads * 512 (static_assert above) = 2^21 (model_limits.h:24)
    const ptrdiff_t head_off = static_cast<ptrdiff_t>(kv_head * HEAD_DIM) + lane_offset;
    f16_walk_multitok<HEAD_DIM, TOK, HPC>(K_cache + head_off, V_cache + head_off, bt, first_block,
                                          num_ctx_blocks, block_size, effective_start, ctx_len,
                                          kv_block_stride, kv_slot_stride, warp_id, lane_id, q_reg, scale,
                                          softcap, st);

    pdl_trigger();  // KV walk done; the dependent o_proj may be scheduled during the reduce + O store
    st.normalise();
    extern __shared__ char smem_f16_mt[];
#pragma unroll
    for (int h = 0; h < HPC; h++) {
        __syncthreads();
        crosswarp_reduce_and_write<HEAD_DIM>(reinterpret_cast<float*>(smem_f16_mt), st.m[h], st.l[h], st.o[h],
                                             warp_id, lane_id, lane_offset, O, batch_idx, n_heads, head0 + h,
                                             attn_sinks);
    }
}

// Split-K instance: grid (batch, n_kv_heads x groups, num_splits); each CTA
// walks its share of the blocks for HPC heads and writes one partial per head
// in the layout the shared reduce kernel expects.
template <int HEAD_DIM, int TOK, int HPC>
__global__ void __launch_bounds__(BLOCK_THREADS) paged_attention_splitk_f16_multitok_kernel(
    const half* __restrict__ Q, const half* __restrict__ K_cache, const half* __restrict__ V_cache,
    float* __restrict__ partial_out, const int* __restrict__ block_tables,
    const int* __restrict__ context_lens, int n_heads, int n_kv_heads, int n_q_per_kv, int block_size,
    float scale, int max_num_blocks, int num_splits, int sliding_window, float softcap) {
    constexpr int ELEMS = HEAD_DIM / WARP_SIZE;
    static_assert(ELEMS == 2 || ELEMS == 4 || ELEMS == 8 || ELEMS == 16,
                  "HD=64 / 128 / 256 / 512 (u32 / uint2 / uint4 / 2x uint4 per lane)");

    const int batch_idx = blockIdx.x;
    const int groups_per_kv = n_q_per_kv / HPC;
    const int kv_head = blockIdx.y / groups_per_kv;
    const int head0 = (kv_head * n_q_per_kv) + ((blockIdx.y % groups_per_kv) * HPC);
    const int split_idx = blockIdx.z;
    const int ctx_len = context_lens[batch_idx];
    if (ctx_len <= 0)
        return;

    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int lane_offset = lane_id * ELEMS;

    int effective_start = 0;
    if (sliding_window > 0 && ctx_len > sliding_window)
        effective_start = ctx_len - sliding_window;
    const int first_block = effective_start / block_size;
    const int num_ctx_blocks = (ctx_len + block_size - 1) / block_size;
    const int total_blocks = num_ctx_blocks - first_block;
    const int blocks_per_split = (total_blocks + num_splits - 1) / num_splits;
    const int split_start = first_block + (split_idx * blocks_per_split);
    int split_end = split_start + blocks_per_split;
    split_end = std::min(split_end, num_ctx_blocks);
    if (split_start >= split_end) {
#pragma unroll
        for (int h = 0; h < HPC; h++)
            write_empty_split_sentinel<HEAD_DIM>(partial_out, batch_idx, n_heads, head0 + h, num_splits,
                                                 split_idx, lane_offset);
        return;
    }

    float q_reg[HPC][ELEMS];
    load_q_heads<HEAD_DIM, HPC>(Q, batch_idx, n_heads, head0, lane_offset, q_reg);

    const int* bt = block_tables + ((int64_t)batch_idx * max_num_blocks);
    const int kv_block_stride = block_size * n_kv_heads * HEAD_DIM;
    const int kv_slot_stride = n_kv_heads * HEAD_DIM;

    HeadState<HEAD_DIM, HPC> st;
    st.init();

    // #2218 bounded: kv_head * HEAD_DIM <= kMaxHeads * 512 (static_assert above) = 2^21 (model_limits.h:24)
    const ptrdiff_t head_off = static_cast<ptrdiff_t>(kv_head * HEAD_DIM) + lane_offset;
    f16_walk_multitok<HEAD_DIM, TOK, HPC>(K_cache + head_off, V_cache + head_off, bt, split_start, split_end,
                                          block_size, effective_start, ctx_len, kv_block_stride,
                                          kv_slot_stride, warp_id, lane_id, q_reg, scale, softcap, st);

    pdl_trigger();  // KV walk done; the dependent may be scheduled during the reduce + partial store
    st.normalise();
    extern __shared__ char smem_f16_sk_mt[];
#pragma unroll
    for (int h = 0; h < HPC; h++) {
        __syncthreads();
        crosswarp_reduce_splitk<HEAD_DIM>(reinterpret_cast<float*>(smem_f16_sk_mt), st.m[h], st.l[h], st.o[h],
                                          warp_id, lane_id, lane_offset, partial_out, batch_idx, n_heads,
                                          head0 + h, num_splits, split_idx);
    }
}

template <int HEAD_DIM, int HPC>
void launch_f16_multitok(const half* Q, const half* K_cache, const half* V_cache, half* O,
                         const int* block_tables, const int* context_lens, int batch_size, int n_heads,
                         int n_kv_heads, int n_q_per_kv, int block_size, float scale, int max_num_blocks,
                         int sliding_window, float softcap, const half* attn_sinks, cudaStream_t stream) {
    const size_t smem_bytes = (NUM_WARPS * sizeof(float) * 2) +
                              (static_cast<int64_t>(NUM_WARPS) * HEAD_DIM * sizeof(float));
    dim3 grid(batch_size, n_kv_heads * (n_q_per_kv / HPC));
    dim3 block(BLOCK_THREADS);
    paged_attention_decode_f16_multitok_kernel<HEAD_DIM, 4, HPC>
        <<<grid, block, smem_bytes, stream>>>(Q, K_cache, V_cache, O, block_tables, context_lens, n_heads,
                                              n_kv_heads, n_q_per_kv, block_size, scale, max_num_blocks,
                                              sliding_window, softcap, attn_sinks);
    IMP_CUDA_CHECK_LAUNCH();
}

template <int HEAD_DIM, int HPC>
void launch_f16_splitk_multitok(const half* Q, const half* K_cache, const half* V_cache, float* partial,
                                const int* block_tables, const int* context_lens, int batch_size, int n_heads,
                                int n_kv_heads, int n_q_per_kv, int block_size, float scale,
                                int max_num_blocks, int num_splits, int sliding_window, float softcap,
                                cudaStream_t stream) {
    const size_t smem_bytes = (NUM_WARPS * sizeof(float) * 2) +
                              (static_cast<int64_t>(NUM_WARPS) * HEAD_DIM * sizeof(float));
    dim3 grid(batch_size, n_kv_heads * (n_q_per_kv / HPC), num_splits);
    dim3 block(BLOCK_THREADS);
    paged_attention_splitk_f16_multitok_kernel<HEAD_DIM, 4, HPC>
        <<<grid, block, smem_bytes, stream>>>(Q, K_cache, V_cache, partial, block_tables, context_lens,
                                              n_heads, n_kv_heads, n_q_per_kv, block_size, scale,
                                              max_num_blocks, num_splits, sliding_window, softcap);
    IMP_CUDA_CHECK_LAUNCH();
}

}  // namespace

int paged_attention_f16_multitok_heads_per_cta(int head_dim, int n_q_per_kv, int requested) {
    if (head_dim != 64 && head_dim != 128 && head_dim != 256 && head_dim != 512)
        return 0;
    if (n_q_per_kv < 1 || n_q_per_kv > 16)
        return 0;
    // Heads per CTA: the largest of 4 / 2 / 1 that divides the GQA ratio, or
    // the caller's choice when it divides. HD=256 caps at 2, HD=512 at 2 (register budget).
    int hpc = requested;
    if (hpc != 1 && hpc != 2 && hpc != 4)
        hpc = 0;
    if (head_dim == 512 && hpc == 4)
        hpc = 0;
    if (hpc == 0 || n_q_per_kv % hpc != 0) {
        hpc = (n_q_per_kv % 4 == 0) ? 4 : (n_q_per_kv % 2 == 0) ? 2 : 1;
        if (head_dim >= 256 && hpc > 2)
            hpc = 2;
    }
    return hpc;
}

bool paged_attention_decode_f16_multitok_launch(const PagedDecodeArgs& a) {
    const half* Q = a.Q;
    const auto* K_cache = static_cast<const half*>(a.K_cache);
    const auto* V_cache = static_cast<const half*>(a.V_cache);
    half* O = a.O;
    const int *block_tables = a.block_tables, *context_lens = a.context_lens;
    const int batch_size = a.batch_size, n_heads = a.n_heads, n_kv_heads = a.n_kv_heads,
              head_dim = a.head_dim;
    const int block_size = a.block_size, max_num_blocks = a.max_num_blocks, sliding_window = a.sliding_window;
    const float scale = a.scale, softcap = a.softcap;
    const half* attn_sinks = a.attn_sinks;
    const int heads_per_cta = a.heads_per_cta;
    cudaStream_t stream = a.stream;
    const int n_q_per_kv = n_heads / n_kv_heads;
    const int hpc = paged_attention_f16_multitok_heads_per_cta(head_dim, n_q_per_kv, heads_per_cta);
    if (hpc == 0)
        return false;
#define LAUNCH_F16_MT(HD, HPCV)                                                                              \
    launch_f16_multitok<HD, HPCV>(Q, K_cache, V_cache, O, block_tables, context_lens, batch_size, n_heads,   \
                                  n_kv_heads, n_q_per_kv, block_size, scale, max_num_blocks, sliding_window, \
                                  softcap, attn_sinks, stream)
    if (head_dim == 64) {
        if (hpc == 4)
            LAUNCH_F16_MT(64, 4);
        else if (hpc == 2)
            LAUNCH_F16_MT(64, 2);
        else
            LAUNCH_F16_MT(64, 1);
    } else if (head_dim == 128) {
        if (hpc == 4)
            LAUNCH_F16_MT(128, 4);
        else if (hpc == 2)
            LAUNCH_F16_MT(128, 2);
        else
            LAUNCH_F16_MT(128, 1);
    } else if (head_dim == 512) {
        if (hpc == 2)
            LAUNCH_F16_MT(512, 2);
        else
            LAUNCH_F16_MT(512, 1);
    } else {
        if (hpc == 4)
            LAUNCH_F16_MT(256, 4);
        else if (hpc == 2)
            LAUNCH_F16_MT(256, 2);
        else
            LAUNCH_F16_MT(256, 1);
    }
#undef LAUNCH_F16_MT
    return true;
}

namespace {
template <int HEAD_DIM, int HPC>
int splitk_occupancy() {
    static const int occ = [] {
        const size_t smem = (NUM_WARPS * sizeof(float) * 2) +
                            (static_cast<int64_t>(NUM_WARPS) * HEAD_DIM * sizeof(float));
        int n = 0;
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &n, paged_attention_splitk_f16_multitok_kernel<HEAD_DIM, 4, HPC>, BLOCK_THREADS, smem) !=
            cudaSuccess)
            n = 0;
        return n;
    }();
    return occ;
}
}  // namespace

int paged_attention_f16_multitok_splitk_ctas_per_sm(int head_dim, int hpc) {
    switch ((head_dim * 8) + hpc) {
        case (64 * 8) + 1:
            return splitk_occupancy<64, 1>();
        case (64 * 8) + 2:
            return splitk_occupancy<64, 2>();
        case (64 * 8) + 4:
            return splitk_occupancy<64, 4>();
        case (128 * 8) + 1:
            return splitk_occupancy<128, 1>();
        case (128 * 8) + 2:
            return splitk_occupancy<128, 2>();
        case (128 * 8) + 4:
            return splitk_occupancy<128, 4>();
        case (256 * 8) + 1:
            return splitk_occupancy<256, 1>();
        case (256 * 8) + 2:
            return splitk_occupancy<256, 2>();
        case (256 * 8) + 4:
            return splitk_occupancy<256, 4>();
        case (512 * 8) + 1:
            return splitk_occupancy<512, 1>();
        case (512 * 8) + 2:
            return splitk_occupancy<512, 2>();
        default:
            return 0;
    }
}

bool paged_attention_splitk_f16_multitok_launch(const PagedDecodeArgs& a) {
    const half* Q = a.Q;
    const auto* K_cache = static_cast<const half*>(a.K_cache);
    const auto* V_cache = static_cast<const half*>(a.V_cache);
    float* partial = a.partial;
    const int *block_tables = a.block_tables, *context_lens = a.context_lens;
    const int batch_size = a.batch_size, n_heads = a.n_heads, n_kv_heads = a.n_kv_heads,
              head_dim = a.head_dim;
    const int block_size = a.block_size, max_num_blocks = a.max_num_blocks, num_splits = a.num_splits;
    const int sliding_window = a.sliding_window, heads_per_cta = a.heads_per_cta;
    const float scale = a.scale, softcap = a.softcap;
    cudaStream_t stream = a.stream;
    const int n_q_per_kv = n_heads / n_kv_heads;
    const int hpc = paged_attention_f16_multitok_heads_per_cta(head_dim, n_q_per_kv, heads_per_cta);
    if (hpc == 0 || num_splits < 1)
        return false;
#define LAUNCH_F16_SK_MT(HD, HPCV)                                                                       \
    launch_f16_splitk_multitok<HD, HPCV>(Q, K_cache, V_cache, partial, block_tables, context_lens,       \
                                         batch_size, n_heads, n_kv_heads, n_q_per_kv, block_size, scale, \
                                         max_num_blocks, num_splits, sliding_window, softcap, stream)
    if (head_dim == 64) {
        if (hpc == 4)
            LAUNCH_F16_SK_MT(64, 4);
        else if (hpc == 2)
            LAUNCH_F16_SK_MT(64, 2);
        else
            LAUNCH_F16_SK_MT(64, 1);
    } else if (head_dim == 128) {
        if (hpc == 4)
            LAUNCH_F16_SK_MT(128, 4);
        else if (hpc == 2)
            LAUNCH_F16_SK_MT(128, 2);
        else
            LAUNCH_F16_SK_MT(128, 1);
    } else if (head_dim == 512) {
        if (hpc == 2)
            LAUNCH_F16_SK_MT(512, 2);
        else
            LAUNCH_F16_SK_MT(512, 1);
    } else {
        if (hpc == 4)
            LAUNCH_F16_SK_MT(256, 4);
        else if (hpc == 2)
            LAUNCH_F16_SK_MT(256, 2);
        else
            LAUNCH_F16_SK_MT(256, 1);
    }
#undef LAUNCH_F16_SK_MT
    return true;
}

}  // namespace imp
