#include "memory/kv_row_move.h"

#include "core/logging.h"
#include "core/tensor.h"
#include "memory/kv_cache.h"

#include <cstddef>

namespace imp {

namespace {

constexpr int kMaxLayers = 192;        // section pointers travel as kernel parameters (4 KB limit)
constexpr size_t kStageBytes = 49152;  // shared memory of one CTA

struct MoveArgs {
    char* section[2 * kMaxLayers];  // K, V of every layer, or their scales
    KvRowMoves rows[2];             // [1] = window layers
    uint8_t swa[kMaxLayers];
    int row_bytes;
};
static_assert(sizeof(MoveArgs) <= 4096);

// One CTA per section, staged in shared memory between read and write.
__global__ void kv_row_move_kernel(MoveArgs mv) {
    extern __shared__ uint4 stage[];
    char* base = mv.section[blockIdx.x];
    const KvRowMoves& m = mv.rows[mv.swa[blockIdx.x / 2]];
    const int w = mv.row_bytes / 16;
    for (int i = threadIdx.x; i < m.n * w; i += blockDim.x) {
        const size_t off = static_cast<size_t>(m.src[i / w]) * mv.row_bytes;
        stage[i] = reinterpret_cast<const uint4*>(base + off)[i % w];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < m.n * w; i += blockDim.x) {
        const size_t off = static_cast<size_t>(m.dst[i / w]) * mv.row_bytes;
        reinterpret_cast<uint4*>(base + off)[i % w] = stage[i];
    }
}

}  // namespace

bool kv_move_rows(KVCache& kv, const KvRowMoves& rows, const KvRowMoves* swa, cudaStream_t stream) {
    if (rows.n <= 0)
        return true;
    const bool nvfp4 = kv.qtype() == QType::NVFP4;
    const size_t vals = static_cast<size_t>(kv.n_kv_heads()) * kv.head_dim();
    const size_t row_bytes = nvfp4 ? vals / 2 : vals * sizeof(uint16_t);
    const size_t scale_bytes = nvfp4 ? vals / kNVFP4Group : 0;
    const size_t bs = kv.block_size();
    // block_bytes: one K or V block; another size = per-layer geometry.
    if (rows.n > kKvMoveMaxRows || kv.n_layers() > kMaxLayers || (!nvfp4 && kv.qtype() != QType::F16) ||
        kv.block_bytes() != row_bytes * bs || (nvfp4 && kv.scale_block_bytes() != scale_bytes * bs) ||
        row_bytes % 16 != 0 || scale_bytes % 16 != 0 || rows.n * row_bytes > kStageBytes ||
        kv.swa_enabled() != (swa != nullptr) || (swa != nullptr && swa->n != rows.n))
        return false;
    MoveArgs mv{};
    mv.rows[0] = rows;
    if (swa != nullptr)
        mv.rows[1] = *swa;
    for (int l = 0; l < kv.n_layers(); ++l)
        mv.swa[l] = swa != nullptr && kv.layer_is_swa(l) ? 1 : 0;
    const auto launch = [&](bool scales, size_t bytes) {
        for (int l = 0; l < kv.n_layers(); ++l) {
            mv.section[l * 2UL] = static_cast<char*>(scales ? kv.k_scale_ptr(l, 0) : kv.k_ptr(l, 0));
            mv.section[(l * 2UL) + 1] = static_cast<char*>(scales ? kv.v_scale_ptr(l, 0) : kv.v_ptr(l, 0));
        }
        mv.row_bytes = static_cast<int>(bytes);
        kv_row_move_kernel<<<2 * kv.n_layers(), 256, rows.n * bytes, stream>>>(mv);
        IMP_CUDA_CHECK_LAUNCH();
    };
    launch(/*scales=*/false, row_bytes);
    if (nvfp4)
        launch(/*scales=*/true, scale_bytes);
    return true;
}

}  // namespace imp
