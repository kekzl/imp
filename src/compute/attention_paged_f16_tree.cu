// Paged decode over draft-tree rows (speculative.dspark_tree): F16 KV, head_dim 128, 4 Q heads per CTA,
// split-K with the shared reduce kernel. A row attends every slot below the tree plus its own ancestors.
#include "compute/attention_paged.h"
#include "compute/attention_paged_f16_multitok.cuh"
#include "core/logging.h"
#include "core/pdl_device.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace imp {

namespace {

template <int HEAD_DIM, int TOK, int HPC>
__global__ void __launch_bounds__(BLOCK_THREADS) paged_attention_splitk_f16_tree_kernel(
    const half* __restrict__ Q, const half* __restrict__ K_cache, const half* __restrict__ V_cache,
    float* __restrict__ partial_out, const int* __restrict__ block_tables,
    const int* __restrict__ context_lens, const int* __restrict__ tree, int n_heads, int n_kv_heads,
    int block_size, float scale, int max_num_blocks, int num_splits, int sliding_window, float softcap) {
    const int batch_idx = blockIdx.x;
    const int head0 = blockIdx.y * HPC;
    const int kv_head = head0 / (n_heads / n_kv_heads);
    const int split_idx = blockIdx.z;
    const int warp_id = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int lane_offset = lane_id * (HEAD_DIM / WARP_SIZE);

    const int ctx_len = context_lens[batch_idx];
    const int tree_base = tree[0];
    const uint32_t mask = static_cast<uint32_t>(tree[1 + batch_idx]);
    const int attended = min(ctx_len, tree_base + __popc(mask));
    const int start = (sliding_window > 0 && attended > sliding_window) ? attended - sliding_window : 0;
    const int first_block = start / block_size;
    const int num_ctx_blocks = (ctx_len + block_size - 1) / block_size;
    const int per_split = (num_ctx_blocks - first_block + num_splits - 1) / num_splits;
    const int split_start = first_block + (split_idx * per_split);
    const int split_end = min(split_start + per_split, num_ctx_blocks);
    if (split_start >= split_end) {
#pragma unroll
        for (int h = 0; h < HPC; h++)
            write_empty_split_sentinel<HEAD_DIM>(partial_out, batch_idx, n_heads, head0 + h, num_splits,
                                                 split_idx, lane_offset);
        return;
    }

    float q_reg[HPC][HEAD_DIM / WARP_SIZE];
    load_q_heads<HEAD_DIM, HPC>(Q, batch_idx, n_heads, head0, lane_offset, q_reg);
    HeadState<HEAD_DIM, HPC> st;
    st.init();
    const int kv_slot_stride = n_kv_heads * HEAD_DIM;
    const ptrdiff_t head_off = static_cast<ptrdiff_t>(kv_head * HEAD_DIM) + lane_offset;
    f16_walk_multitok<HEAD_DIM, TOK, HPC, true>(K_cache + head_off, V_cache + head_off,
                                                block_tables +
                                                    (static_cast<int64_t>(batch_idx) * max_num_blocks),
                                                split_start, split_end, block_size, start, ctx_len,
                                                static_cast<int64_t>(block_size) * kv_slot_stride,
                                                kv_slot_stride, warp_id, lane_id, q_reg, scale, softcap, st,
                                                tree_base, mask);

    pdl_trigger();  // KV walk done; the dependent may be scheduled during the reduce + partial store
    st.normalise();
    extern __shared__ char smem_f16_tree[];
#pragma unroll
    for (int h = 0; h < HPC; h++) {
        __syncthreads();
        crosswarp_reduce_splitk<HEAD_DIM>(reinterpret_cast<float*>(smem_f16_tree), st.m[h], st.l[h], st.o[h],
                                          warp_id, lane_id, lane_offset, partial_out, batch_idx, n_heads,
                                          head0 + h, num_splits, split_idx);
    }
}

}  // namespace

void paged_attention_decode_tree(const PagedDecodeTensorArgs& a) {
    constexpr int HD = 128, HPC = 4;
    const int batch = static_cast<int>(a.Q->shape[0]), n_heads = static_cast<int>(a.Q->shape[2]);
    const int n_kv_heads = static_cast<int>(a.K_cache->shape[2]);
    if (!paged_attention_tree_served(static_cast<int>(a.Q->shape[3]), n_heads, n_kv_heads) ||
        a.splitk.ptr == nullptr || a.n_sinks > 0 || a.attn_sinks != nullptr)
        throw std::runtime_error("paged_attention_decode_tree: attention shape not served");
    const int ctx_blocks = (a.max_context_len + a.block_size - 1) / a.block_size;
    static const int num_sms = kpar_n_sms();
    int splits = paged_attention_f16_multitok_split_count(
        batch * (n_heads / HPC), paged_attention_f16_multitok_splitk_ctas_per_sm(HD, HPC), num_sms,
        ctx_blocks);
    splits = paged_splitk_cap(a.splitk, batch, n_heads, HD, splits);
    auto* partial = static_cast<float*>(a.splitk.ptr);
    const size_t smem_bytes = static_cast<size_t>(NUM_WARPS) * (HD + 2) * sizeof(float);
    paged_attention_splitk_f16_tree_kernel<HD, 4, HPC>
        <<<dim3(batch, n_heads / HPC, splits), BLOCK_THREADS, smem_bytes, a.stream>>>(
            static_cast<const half*>(a.Q->data), static_cast<const half*>(a.K_cache->data),
            static_cast<const half*>(a.V_cache->data), partial, a.block_tables, a.context_lens, a.tree,
            n_heads, n_kv_heads, a.block_size, a.scale,
            a.max_blocks_per_seq > 0 ? a.max_blocks_per_seq : ctx_blocks, splits, a.sliding_window,
            a.softcap);
    IMP_CUDA_CHECK_LAUNCH();
    paged_attention_launch_reduce(partial, static_cast<half*>(a.O->data), batch, n_heads, HD, splits,
                                  a.stream, nullptr, a.q8_epi);
}

}  // namespace imp
