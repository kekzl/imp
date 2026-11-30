#pragma once

// Looped Qwen3.8 hook kernels (model/looped_adapter.h). FP32 math on FP16 rows, FP32 adapter weights,
// as the reference computes them (vllm_looped_qwen38/layers.py, loop_guards.py). No cuBLAS, no
// allocation, no atomics: graph-capturable and deterministic.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace imp {

// Rank-down split: K is cut into slices of about this many elements; partials [splits][n][r] are summed
// in a fixed order.
inline constexpr int kLoopedKSlice = 640;
[[nodiscard]] inline int looped_k_splits(int K) { return (K + kLoopedKSlice - 1) / kLoopedKSlice; }
// FP32 scratch the hooks need for n rows: cat [n, 2d], partials [splits(2d)][n][r], t [n, r], row scale [n].
[[nodiscard]] inline size_t looped_scratch_floats(int n, int d, int r) {
    const size_t nn = static_cast<size_t>(n);
    return (nn * 2 * d) + (static_cast<size_t>(looped_k_splits(2 * d)) * nn * r) + (nn * r) + nn;
}

struct LoopedScratch {
    float* cat = nullptr;        // [n, 2d]: entry [norm_s(s) | norm_a(a)], mixer norm(m) in [n, d]
    float* partial = nullptr;    // [splits][n][r]
    float* t = nullptr;          // [n, r]
    float* row_scale = nullptr;  // [n]
};
[[nodiscard]] LoopedScratch looped_scratch_carve(float* base, int n_max, int d, int r);

// out = a + gs * (rms_match(norm_s(s), a) - a) + gm * ((cat . A^T) . B^T), cat = [norm_s(s) | norm_a(a)].
// A [r, 2d], B = entry_b transposed [r, d]; RMSNorm eps 1e-5 (mlx.nn.RMSNorm), rms_match eps 1e-6. out may
// alias neither a nor s.
struct LoopedEntryArgs {
    const half* anchor = nullptr;
    const half* s_prev = nullptr;
    const float* norm_s = nullptr;
    const float* norm_a = nullptr;
    const float* A = nullptr;
    const float* B = nullptr;
    const float* gs = nullptr;  // tanh(g_state) folded
    const float* gm = nullptr;
    int n = 0, d = 0, r = 0;
    half* out = nullptr;
};
void looped_entry(const LoopedEntryArgs& a, const LoopedScratch& s, cudaStream_t stream);

// x += dk * x + g * ((norm(m) . A^T) . B^T), in place. A [r, d], B = mix_b transposed [r, d].
struct LoopedMixerArgs {
    half* x = nullptr;
    const half* m_prev = nullptr;
    const float* norm = nullptr;
    const float* A = nullptr;
    const float* B = nullptr;
    const float* g = nullptr;
    const float* dk = nullptr;
    int n = 0, d = 0, r = 0;
};
void looped_mixer(const LoopedMixerArgs& a, const LoopedScratch& s, cudaStream_t stream);

// LoopCD-Hidden, in place on m: h = m + omega * (m - ref), then h * rms(m) / rms(h) (eps 1e-6).
void looped_cd(half* m, const half* ref, float omega, int n, int d, cudaStream_t stream);

}  // namespace imp
