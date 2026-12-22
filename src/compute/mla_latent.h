#pragma once
// MLA attention over a paged latent KV: one row per token = [latent kv_lora | rope key], stored as two
// halves (K region, V region) of a KVCache with 1 KV head and head_dim (kv_lora + rope) / 2. W_UK folds
// into the query, W_UV into the output, so the result equals attention over the materialized K/V.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace imp {

struct MlaLatentShape {
    int n_heads = 0;
    int rope_dim = 0;
    int nope_dim = 0;
    int v_dim = 0;
    int kv_lora = 0;
};

// The kernels are compiled for the DeepSeek geometry: latent 512, rope 64, heads in fours.
[[nodiscard]] bool mla_latent_supported(const MlaLatentShape& s);

struct MlaLatentCacheView {
    half* k = nullptr;                  // [blocks, block_size, width / 2]
    half* v = nullptr;                  // [blocks, block_size, width / 2]
    const int* block_tables = nullptr;  // [rows, max_blocks]
    int max_blocks = 0;
    int block_size = 0;
};

// Row i goes to position positions[i] of block table row i (decode, tables_per_row) or 0 (one prompt).
//   latent [n, kv_lora]; rope_key [n, rope_stride], the first rope_dim values after RoPE
void mla_latent_write(const half* latent, const half* rope_key, int rope_stride, const int* positions, int n,
                      bool tables_per_row, const MlaLatentShape& s, const MlaLatentCacheView& c,
                      cudaStream_t stream);

struct MlaLatentDecodeArgs {
    const half* q = nullptr;     // [rows, n_heads, rope + nope]
    const half* kv_b = nullptr;  // [n_heads * (nope + v), kv_lora], per head nope rows first
    MlaLatentCacheView cache;
    const int* context_lens = nullptr;  // [rows], tokens incl. the current one
    int rows = 0;
    int max_context = 0;  // >= every context_lens entry: sizes the split
    float scale = 1.0f;
    half* out = nullptr;      // [rows, n_heads, v]
    void* scratch = nullptr;  // mla_latent_scratch_bytes(rows, max rows)
    cudaStream_t stream = nullptr;
};

[[nodiscard]] int mla_latent_splits(int rows, int max_context);
[[nodiscard]] size_t mla_latent_scratch_bytes(int rows, const MlaLatentShape& s);
void mla_latent_decode(const MlaLatentDecodeArgs& a, const MlaLatentShape& s);

}  // namespace imp
