#pragma once

// Online-softmax state of one fmha_sm120_fa2 thread between KV windows (Fa2Window, attention_fmha_sm120.h):
// raw register bits, word w of thread tid in launch slot c at state[(c * words + w) * NTHREADS + tid]
// (coalesced). Every window launches the same grid, so a slot keeps its Q tile.
// Bit-exact round trip: the next window resumes the very registers the last tile left.

#include "compute/attention_fmha_sm120.h"

#include <cstddef>
#include <cstdint>

namespace imp {

// m and l of the thread's two rows, then the O accumulator (f16x2 pairs under PVF16, else f32).
constexpr int fa2_state_words(int n_o, bool pvf16) { return ((pvf16 ? 2 : 4) * n_o) + 4; }

template <bool STORE>
__device__ __forceinline__ void fa2_state_word(uint32_t* p, uint32_t& r) {
    if constexpr (STORE)
        *p = r;
    else
        r = *p;
}

template <bool STORE>
__device__ __forceinline__ void fa2_state_word(uint32_t* p, float& r) {
    if constexpr (STORE)
        *p = __float_as_uint(r);
    else
        r = __uint_as_float(*p);
}

template <bool STORE, int NTHREADS, int N_O, bool PVF16>
__device__ __forceinline__ void fa2_state_io(void* state, float& mA, float& mB, float& lA, float& lB,
                                             float (&o_frag)[PVF16 ? 1 : N_O][4],
                                             uint32_t (&o_h2)[PVF16 ? N_O : 1][2]) {
    constexpr int kWords = fa2_state_words(N_O, PVF16);
    // Indexed by the launch slot, recomputed here: nothing stays live across the KV loop for it.
    const size_t cta = (static_cast<size_t>(blockIdx.y) * gridDim.x) + blockIdx.x;
    const int tid = static_cast<int>(threadIdx.x + (threadIdx.y * 32));
    constexpr ptrdiff_t kStride = NTHREADS;
    uint32_t* p = static_cast<uint32_t*>(state) + (cta * kWords * NTHREADS) + tid;
    fa2_state_word<STORE>(p, mA);
    fa2_state_word<STORE>(p + kStride, mB);
    fa2_state_word<STORE>(p + (2 * kStride), lA);
    fa2_state_word<STORE>(p + (3 * kStride), lB);
    p += 4 * kStride;
#pragma unroll
    for (int hn = 0; hn < N_O; hn++) {
        if constexpr (PVF16) {
            fa2_state_word<STORE>(p + (ptrdiff_t{hn} * 2 * kStride), o_h2[hn][0]);
            fa2_state_word<STORE>(p + (ptrdiff_t{(2 * hn) + 1} * kStride), o_h2[hn][1]);
        } else {
#pragma unroll
            for (int e = 0; e < 4; e++)
                fa2_state_word<STORE>(p + (ptrdiff_t{(4 * hn) + e} * kStride), o_frag[hn][e]);
        }
    }
}

// Fa2Window hooks of fmha_sm120_fa2_body, kept out of the body (its CCN pin 76) and called under
// if constexpr (WIN). The load runs before the sinks seed: fmha_sm120_fa2_prefill_window passes sinks to
// non-loading windows only.
template <bool WIN, int NTHREADS, int N_O, bool PVF16>
__device__ __forceinline__ void fa2_window_begin(const Fa2Window win, int bkv, int& first_tile,
                                                 int& num_tiles, float& mA, float& mB, float& lA, float& lB,
                                                 float (&o_frag)[PVF16 ? 1 : N_O][4],
                                                 uint32_t (&o_h2)[PVF16 ? N_O : 1][2]) {
    if constexpr (WIN) {
        if (win.state != nullptr) {  // this window's slice of the row's tiles
            first_tile = max(first_tile, win.kv_base / bkv);
            num_tiles = min(num_tiles, win.tile_hi);
        }
        if (win.load)  // resume the registers the previous window left
            fa2_state_io<false, NTHREADS, N_O, PVF16>(win.state, mA, mB, lA, lB, o_frag, o_h2);
    }
}

// After the KV loop: keep the raw registers for the next window (win.store).
template <bool WIN, int NTHREADS, int N_O, bool PVF16>
__device__ __forceinline__ void fa2_window_end(const Fa2Window win, float& mA, float& mB, float& lA,
                                               float& lB, float (&o_frag)[PVF16 ? 1 : N_O][4],
                                               uint32_t (&o_h2)[PVF16 ? N_O : 1][2]) {
    if constexpr (WIN) {
        if (win.store)
            fa2_state_io<true, NTHREADS, N_O, PVF16>(win.state, mA, mB, lA, lB, o_frag, o_h2);
    }
}

}  // namespace imp
