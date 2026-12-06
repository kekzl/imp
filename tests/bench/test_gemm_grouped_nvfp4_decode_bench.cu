// Timing cases of tests/test_gemm_grouped_nvfp4_decode.cu, built into test-bench (make test-bench), not into
// the default GPU run.
#include "compute/nvfp4_sfatom_quant.h"
#include "compute/gemm_grouped_nvfp4_decode.h"
#include "compute/gemm_grouped_nvfp4_tile.h"
#include "compute/quantize_fp16_nvfp4_moe_native.h"
#include "core/tensor.h"
#include "model/model_config.h"
#include "nvfp4_fp64_ref.h"
#include "compute/nvfp4_sfatom_owned.h"
#include "quant/nvfp4_owned.h"
#include "quant/nvfp4_quant.h"

#include <gtest/gtest.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#include "test_gemm_grouped_nvfp4_decode_util.cuh"

namespace imp {

// Decode routing (tokens x top-8 over mm.ne experts), weights rotated over 4 copies per projection (L2 holds
// one layer, not four). Unfused: tile gate + tile up + sfa prep + act-quantize + tile down; fused: decode
// gate_up + decode down. Per-layer us, informational.
TEST_F(GroupedNvfp4DecodeTest, Bench) {
    struct M {
        const char* name;
        int d, eff;
        MoeDecodeEpi epi;
        FFNActivation act;
        int ne;
    };
    constexpr int kCopies = 4;
    std::fprintf(stderr, "%-8s %4s %5s | %7s %7s %7s %7s %7s | %7s %7s %7s\n", "model", "tok", "rows", "gate",
                 "up", "actq", "down", "sum", "gate_up", "down", "sum");
    for (const M mm : {M{"gemma4", 2816, 704, MoeDecodeEpi::kGeglu, FFNActivation::GEGLU, 128},
                       M{"qwen3moe", 2048, 768, MoeDecodeEpi::kSwiglu, FFNActivation::SWIGLU, 128},
                       M{"qwen4", 2048, 512, MoeDecodeEpi::kSwiglu, FFNActivation::SWIGLU, 256}}) {
        Weights g, u, dn;
        g.build(mm.ne, mm.eff, mm.d, 0x10u, 0.05f, s_);
        u.build(mm.ne, mm.eff, mm.d, 0x20u, 0.05f, s_);
        dn.build(mm.ne, mm.d, mm.eff, 0x30u, 0.05f, s_);
        // kCopies slabs per projection; copy c of every projection lives at its own address.
        std::vector<void*> slabs;
        auto copies = [&](Weights& w) {
            std::vector<std::pair<void*, void*>> v;
            for (int c = 0; c < kCopies; ++c) {
                void *b = nullptr, *sf = nullptr;
                cudaMalloc(&b, w.stride * w.ne);
                cudaMalloc(&sf, w.sf_stride * w.ne);
                cudaMemcpy(b, w.b, w.stride * w.ne, cudaMemcpyDeviceToDevice);
                cudaMemcpy(sf, w.sf, w.sf_stride * w.ne, cudaMemcpyDeviceToDevice);
                slabs.push_back(b);
                slabs.push_back(sf);
                v.emplace_back(b, sf);
            }
            return v;
        };
        const auto cg = copies(g), cu = copies(u), cd = copies(dn);
        // Plain [N][K/16] scales at a fresh address, its [ne] pointer array; both freed with the slabs.
        auto raw_copy = [&](const Weights& w) {
            const size_t per = size_t(w.N) * (w.K / 16);
            void* r = nullptr;
            cudaMalloc(&r, per * w.ne);
            cudaMemcpy(r, w.raw, per * w.ne, cudaMemcpyDeviceToDevice);
            std::vector<const void*> hr(w.ne);
            for (int e = 0; e < w.ne; ++e)
                hr[e] = static_cast<const char*>(r) + (e * per);
            const void** d = nullptr;
            cudaMalloc(&d, w.ne * sizeof(void*));
            cudaMemcpy(d, hr.data(), w.ne * sizeof(void*), cudaMemcpyHostToDevice);
            slabs.push_back(r);
            slabs.push_back(static_cast<void*>(d));
            return d;
        };
        for (int tokens : {4, 16, 32, 64}) {
            Acts x;
            x.build(decode_routing(mm.ne, tokens, 8, 100 + tokens), mm.d, s_);
            const int rows = x.M_total;
            void *g16 = nullptr, *u16 = nullptr, *dpk = nullptr, *dsf = nullptr, *out = nullptr,
                 *dec = nullptr;
            int64_t* d_off2 = nullptr;
            uint8_t** d_bases = nullptr;
            const size_t act_bytes = gemm_grouped_nvfp4_decode_act_bytes(mm.ne, rows, mm.eff);
            // Unfused down input is SfAtom (128-row slabs per active expert), not the decode M16 layout:
            // sized by act_bytes the act quantize overran it and the down tile faulted, misaligned address
            // (Gemma-4, 4 tokens: 163344 B needed, 35200 held).
            size_t sfa_bytes = 16;
            for (int v : x.M_per)
                sfa_bytes += nvfp4_sfatom_size(v, mm.eff);
            cudaMalloc(&g16, size_t(rows) * mm.eff * 2);
            cudaMalloc(&u16, size_t(rows) * mm.eff * 2);
            cudaMalloc(&dpk, size_t(rows) * mm.eff / 2 + 16);
            cudaMalloc(&dsf, sfa_bytes);
            cudaMalloc(&dec, act_bytes);
            cudaMalloc(&out, size_t(rows) * mm.d * 2);
            cudaMalloc(&d_off2, (mm.ne + 1) * sizeof(int64_t));
            cudaMalloc(&d_bases, mm.ne * sizeof(void*));
            Acts down_in;  // the unfused down GEMM's A view: dpk / dsf at the prep offsets
            down_in = x;
            down_in.a = dpk;
            down_in.a_sf = dsf;
            down_in.d_sfa_off = d_off2;
            down_in.K = mm.eff;
            Acts fused_in = x;  // fused down input: dec packed + in-kernel SF offsets
            fused_in.a = dec;
            fused_in.a_sf = static_cast<char*>(dec) + gemm_grouped_nvfp4_decode_act_sf_offset(rows, mm.eff);
            fused_in.K = mm.eff;
            auto timed = [&](auto&& fn) {
                for (int i = 0; i < 3 * kCopies; ++i)
                    fn(i % kCopies);
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0);
                cudaEventCreate(&e1);
                constexpr int kIters = 40;
                cudaEventRecord(e0, s_);
                for (int i = 0; i < kIters; ++i)
                    fn(i % kCopies);
                cudaEventRecord(e1, s_);
                float ms = 0.0f;
                // A device fault fails here: cudaEventElapsedTime after a sticky error segfaults in the WSL
                // driver.
                const cudaError_t sync = cudaEventSynchronize(e1);
                if (sync != cudaSuccess)
                    ADD_FAILURE() << "kernel fault in the timed loop: " << cudaGetErrorString(sync);
                else
                    cudaEventElapsedTime(&ms, e0, e1);
                cudaEventDestroy(e0);
                cudaEventDestroy(e1);
                return 1000.0 * ms / kIters;
            };
            auto at = [&](Weights& w, const std::pair<void*, void*>& c) {
                w.set_ptrs(c.first, c.second);  // host copy: outside the timed region via the warm loop order
            };
            // Pointer arrays per copy prepared up front (set_ptrs syncs).
            std::vector<Weights> wg(kCopies, g), wu(kCopies, u), wd(kCopies, dn);
            for (int c = 0; c < kCopies; ++c) {
                for (Weights* w : {&wg[c], &wu[c], &wd[c]}) {
                    w->d_b = nullptr;
                    w->d_sf = nullptr;
                    w->d_alpha = nullptr;
                }
                at(wg[c], cg[c]);
                at(wu[c], cu[c]);
                at(wd[c], cd[c]);
                for (Weights* w : {&wg[c], &wu[c], &wd[c]})
                    w->d_raw = raw_copy(*w);  // plain-scale copy c (an expert-cache slot read in place)
            }
            const double t_g = timed([&](int c) {
                (void)gemm_grouped_nvfp4_tile(mm.ne, mm.eff, mm.d, rows, tile_args(x, wg[c], g16), s_);
            });
            const double t_u = timed([&](int c) {
                (void)gemm_grouped_nvfp4_tile(mm.ne, mm.eff, mm.d, rows, tile_args(x, wu[c], u16), s_);
            });
            const double t_a = timed([&](int) {
                compute_sfa_offsets_device(x.d_M, d_off2, mm.ne, mm.eff, s_, d_bases, dsf);
                bzero_sfa_active(dsf, d_off2, mm.ne, sfa_bytes, s_);
                fused_act_quantize_fp16_to_nvfp4_sfatom_moe(g16, u16, dpk, d_bases, x.d_off, rows, mm.eff,
                                                            mm.ne, mm.act, s_);
            });
            const double t_d = timed([&](int c) {
                (void)gemm_grouped_nvfp4_tile(mm.ne, mm.d, mm.eff, rows, tile_args(down_in, wd[c], out), s_);
            });
            const double t_gu = timed([&](int c) {
                (void)gemm_grouped_nvfp4_decode(
                    mm.ne, mm.eff, mm.d, rows, mm.epi,
                    dec_args(x, wu[c], &wg[c], dec,
                             static_cast<char*>(dec) + gemm_grouped_nvfp4_decode_act_sf_offset(rows, mm.eff),
                             false),
                    s_);
            });
            const double t_fd = timed([&](int c) {
                (void)gemm_grouped_nvfp4_decode(mm.ne, mm.d, mm.eff, rows, MoeDecodeEpi::kF16,
                                                dec_args(fused_in, wd[c], nullptr, out, nullptr, true), s_);
            });
            // The same two launches on plain scales (sfb_raw_row_bytes), as a host-expert layer read in
            // place.
            const double t_gu_raw = timed([&](int c) {
                GroupedNvfp4DecodeArgs a = dec_args(x, wu[c], &wg[c], dec,
                                                    static_cast<char*>(dec) +
                                                        gemm_grouped_nvfp4_decode_act_sf_offset(rows, mm.eff),
                                                    false);
                a.d_SFB_ptrs = wu[c].d_raw;
                a.d_SFG_ptrs = wg[c].d_raw;
                a.sfb_raw_row_bytes = mm.d / 16;
                (void)gemm_grouped_nvfp4_decode(mm.ne, mm.eff, mm.d, rows, mm.epi, a, s_);
            });
            const double t_fd_raw = timed([&](int c) {
                GroupedNvfp4DecodeArgs a = dec_args(fused_in, wd[c], nullptr, out, nullptr, true);
                a.d_SFB_ptrs = wd[c].d_raw;
                a.sfb_raw_row_bytes = mm.eff / 16;
                (void)gemm_grouped_nvfp4_decode(mm.ne, mm.d, mm.eff, rows, MoeDecodeEpi::kF16, a, s_);
            });
            ASSERT_EQ(cudaStreamSynchronize(s_), cudaSuccess);
            int active = 0;
            for (int v : x.M_per)
                active += v > 0 ? 1 : 0;
            // Weight bytes the fused kernels stream (packed FP4 + one UE4M3 per 16), active experts only.
            const double proj_b = static_cast<double>(mm.eff) * mm.d * (0.5 + (1.0 / 16));
            std::fprintf(
                stderr,
                "%-8s %4d %5d | %7.1f %7.1f %7.1f %7.1f %7.1f | %7.1f %7.1f %7.1f  (experts %d, %.0f / %.0f "
                "GB/s; plain scales %.1f / %.1f us, %.0f / %.0f GB/s)\n",
                mm.name, tokens, rows, t_g, t_u, t_a, t_d, t_g + t_u + t_a + t_d, t_gu, t_fd, t_gu + t_fd,
                active, 2 * active * proj_b / (t_gu * 1e3), active * proj_b / (t_fd * 1e3), t_gu_raw,
                t_fd_raw, 2 * active * proj_b / (t_gu_raw * 1e3), active * proj_b / (t_fd_raw * 1e3));
            for (int c = 0; c < kCopies; ++c)
                for (Weights* w : {&wg[c], &wu[c], &wd[c]}) {
                    cudaFree(static_cast<void*>(w->d_b));
                    cudaFree(static_cast<void*>(w->d_sf));
                    cudaFree(w->d_alpha);
                }
            for (void* p :
                 {g16, u16, dpk, dsf, out, dec, static_cast<void*>(d_off2), static_cast<void*>(d_bases)})
                cudaFree(p);
            x.release();
        }
        for (void* p : slabs)
            cudaFree(p);
        g.release();
        u.release();
        dn.release();
    }
}

}  // namespace imp
