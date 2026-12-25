#include "memory/kv_row_move.h"

#include "core/logging.h"
#include "core/tensor.h"
#include "memory/kv_cache.h"

#include <algorithm>
#include <cstddef>

namespace imp {

namespace {

constexpr int kMaxLayers = 192;        // section pointers travel as kernel parameters (4 KB limit)
constexpr size_t kStageBytes = 49152;  // shared memory of one CTA

struct KvRowMoves {
    char* section[2 * kMaxLayers];  // K, V of every layer
    int src[kKvMoveMaxRows];
    int dst[kKvMoveMaxRows];
    int n;
    int row_bytes;
};

// One CTA per section, staged in shared memory between read and write.
__global__ void kv_row_move_kernel(KvRowMoves mv) {
    extern __shared__ uint4 stage[];
    char* base = mv.section[blockIdx.x];
    const int w = mv.row_bytes / 16;
    for (int i = threadIdx.x; i < mv.n * w; i += blockDim.x) {
        const size_t off = static_cast<size_t>(mv.src[i / w]) * mv.row_bytes;
        stage[i] = reinterpret_cast<const uint4*>(base + off)[i % w];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < mv.n * w; i += blockDim.x) {
        const size_t off = static_cast<size_t>(mv.dst[i / w]) * mv.row_bytes;
        reinterpret_cast<uint4*>(base + off)[i % w] = stage[i];
    }
}

}  // namespace

bool kv_move_rows(KVCache& kv, const int* srcs, const int* dsts, int n, cudaStream_t stream) {
    if (n <= 0)
        return true;
    const size_t row_bytes = static_cast<size_t>(kv.n_kv_heads()) * kv.head_dim() * sizeof(uint16_t);
    // block_bytes: one K or V block; another size = per-layer geometry or packed rows.
    if (n > kKvMoveMaxRows || kv.n_layers() > kMaxLayers || kv.qtype() != QType::F16 ||
        kv.block_bytes() != row_bytes * kv.block_size() || row_bytes % 16 != 0 || n * row_bytes > kStageBytes)
        return false;
    KvRowMoves mv{};
    for (int l = 0; l < kv.n_layers(); ++l) {
        mv.section[l * 2UL] = static_cast<char*>(kv.k_ptr(l, 0));
        mv.section[(l * 2UL) + 1] = static_cast<char*>(kv.v_ptr(l, 0));
    }
    std::copy_n(srcs, n, mv.src);
    std::copy_n(dsts, n, mv.dst);
    mv.n = n;
    mv.row_bytes = static_cast<int>(row_bytes);
    kv_row_move_kernel<<<2 * kv.n_layers(), 256, n * row_bytes, stream>>>(mv);
    IMP_CUDA_CHECK_LAUNCH();
    return true;
}

}  // namespace imp
