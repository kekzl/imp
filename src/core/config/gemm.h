#pragma once

// One of nine RuntimeConfig sections split from core/dispatch_policy.h:
// isolates a TU that touches only this section from the other eight's churn.
// Pure move, byte-identical; dispatch_policy.h still includes all nine.

#include <cstdint>
#include <string>
#include <vector>

namespace imp::cfg {

struct GEMM {
    // MoE batch prefill via the grouped IMMA kernel (one launch over all
    // experts, gridDim.z=expert, BM=32). Covers Q8_0/Q4_K expert tensors; Q6_K
    // down_proj stays on dequant->cuBLAS. Default on; false re-enables the
    // per-expert fallback arms. Re-measure by 2026-12-01 (AUDIT_ARCH_2026 A1-2).
    bool moe_imma_prefill = true;
    // Extend the NVFP4 decode cache to ALL quantized types (Q4_K, Q3_K, etc.),
    // not just Q8_0/Q6_K/Q5_K. Trades VRAM for decode throughput on sub-8-bit
    // models. Default off.
    bool nvfp4_decode_all = false;
    // Quantize a native-precision LM head to an NVFP4 decode cache ("auto"|"on"
    // |"off", legacy bool accepted). GDN/SSM-hybrid models also get it while
    // nvfp4_lm_head_gdn = true (default, below). auto = per-row FP8 head for native
    // BF16/F16 heads, NVFP4 for small dense GGUF heads (d_model<=4096); off for larger/MoE GGUF heads.
    // "fp8" = per-row FP8 E4M3 head instead of NVFP4 (F16 or GGUF source, GDN included, #2156).
    std::string nvfp4_lm_head = "auto";
    // FP16-accumulate cuBLAS prefill GEMMs (CUBLAS_COMPUTE_16F): sm_120 runs
    // FP32-accumulate FP16 tensor cores at 1/4 rate, so 16F reaches full rate.
    // "auto" (default) enables per-arch at init: off for GEMMA3/4 (PPL cost)
    // and GPT_OSS (FP16-residual-overflow risk). Applies only to F16xF16->F16, M>1.
    std::string cublas_fp16_acc = "auto";
    // Allow NVFP4 LM head on GDN/SSM-hybrid models too (normally excluded: an
    // older NVFP4 method degraded recurrent-state coherence). Real but small
    // quality cost for a decode gain. Default on; gemm.nvfp4_lm_head=false
    // still kills the NVFP4 LM head entirely (dense + GDN).
    bool nvfp4_lm_head_gdn = true;
    // Batched-decode (n>1) LM head via one NVFP4 tensor-core GEMM (gemm_nvfp4_tile_f32, #2937)
    // instead of the FP16-activation batched-M GEMV: reads the weight once for
    // the batch, but forces NVFP4 activations on the final logits (quality/speed
    // trade). n==1 decode and the spec-verify LM head never take this path. Default on.
    bool nvfp4_lm_head_cutlass = true;
    // Plain greedy single-row decode: an NVFP4 copy of the F16 head (+273 MiB at 248320 x 2048) screens the
    // FP8 head, rows that can reach the top run it exactly: same token. Qwen4-35B-A3B-NVFP4 1 stream 306.2 ->
    // 311.0 tok/s (flat story text 302.9). Heads
    // wider than 2048 (kLmHeadScreenMaxCols) and off: the full FP8 head every step.
    bool lm_head_screen = true;
    // Batched-decode LM head at n<=32 on the small-M mxf4nvf4 kernel (FP32
    // logits, final-norm-fused activation quantize) ahead of the own
    // NVFP4 tile GEMM: avoids reading that GEMM's weight sweep below the compute
    // floor at small batch. Same W4A4 numerics as the tile GEMM. Default on.
    bool nvfp4_lm_head_smallm = true;
    // Stream-K on prompt rows (M >= 33) of the own NVFP4 tile: its k split follows M, so a prompt row
    // moves with its chunk (prefix-cache resend). "auto" = off on every model (Gemma-4-26B resend 0.179
    // nats -> 0; Qwen3-8B-NVFP4 pp512 -2.7 %, Qwen3.8-27B +0.8 %); "on" restores it. Decode rows keep it.
    std::string nvfp4_prompt_streamk = "auto";
    // FP16 x FP16 cuBLASLt prompt rows (M > 32) on the algo picked at 128 rows for every M (a row does not
    // move with its chunk, #2152 class). "auto" = pinned only under runtime.deterministic; "on" = pinned;
    // "off" = the heuristic pick per M bucket. Qwen4-35B-A3B 3789-token prefill unpinned: +7.3 %, 45k
    // PPL 4.4550 -> 4.4404.
    std::string f16_row_pin = "auto";
    // Own small-M FP8 x FP8 GEMM (src/quant/fp8_gemm_smallm.cu) instead of cuBLASLt for decode rows
    // (n > 1, never a prompt row) up to this M (0 off, max 32). Qwen3-8B-FP8 conc 16 +46 %, conc 4 +61 %.
    int fp8_smallm_max_m = 32;
    // M=1 decode rows on the same kernel (activations quantized with the checkpoint's static input
    // scale, W8A8) instead of the FP16-activation FP8 GEMV. Qwen3-8B-FP8 tg128 +4.8 %.
    bool fp8_smallm_m1 = true;
    // FP8 x FP8 activations take the checkpoint's static input_scale; false (or no input_scale): per-token
    // dynamic scales (row absmax / 448) on the own small-M / tile GEMMs, never a batch-wide absmax.
    bool fp8_static_act_scale = true;
    // Small-M activations packed to NVFP4 (A4) before the GEMM. false keeps them
    // FP16 (gemm_nvfp4_smallm, dequant+HMMA): the M=1 GEMV numerics at 2..32 rows,
    // no gate | up pair launch, no producer-fused quantize. Quality instrument (#2019).
    bool nvfp4_smallm_a4 = true;
    // Decode of dense NVFP4 layers, 1 to 32 rows: while attention runs, a side stream paces its output
    // projection and the leading gate / up rows (45 MiB) into L2. Bit-identical. Off: no side stream.
    bool dense_l2_prefetch = true;
    // Prompt rows (M>32) of NVFP4 attention projections keep FP16 activations: W4A16 decode tile
    // (gemm_nvfp4_f16_tile) instead of the NVFP4 act-quant GEMM. Flint: attention A4 adds 0.053 of the
    // 0.126 KL prefill loses to W4A16 (B-85, PERF_LOG 2026-11-18).
    bool nvfp4_prompt_a16_attn = false;
    // Prompt rows of routed NVFP4 SwiGLU experts keep FP16 activations: gather, grouped W4A16 gate/up/down
    // (gemm_grouped_nvfp4_f16_tile) instead of the grouped NVFP4 act-quant GEMM. Flint: routed A4 adds 0.065
    // of the 0.126 KL (B-85).
    bool nvfp4_prompt_a16_moe = false;
    // NVFP4 PREFILL copies of the full-precision GDN projections: M>32 rows run the own NVFP4
    // tile GEMM (W4A4) instead of the FP16 GEMM (~320 TFLOPS on sm_120, 35-40% of peak).
    // "false"/"off" none, "true"/"all" in+gate+out, or a comma list of in|gate|out.
    // M<=32 and M=1 keep FP16 / the FP8 sidecar. Measured: in pp4096 +7.7% (Qwen3.6-35B),
    // +12.3% (Qwen3.8-27B, BF16 in_proj export) for PPL (45k corpus) +0.68% / +0.32..0.56%;
    // gate +0.60%, out +1.98%, all +4.25% PPL on Qwen3.6-35B stay opt-in (roadmap Open 12).
    // Builds only for projections without FP8 decode rows while the MXFP8 route below is fp8rows (default).
    std::string nvfp4_gdn_proj_prefill = "in";
    // MXFP8 (E4M3, UE8M0 per 32) prefill copies of the same projections on the own MXFP8
    // tile GEMM (#2928): 3 mantissa bits per element against NVFP4's 1, twice the copy bytes.
    // Same vocabulary; a projection named here takes MXFP8 ahead of its NVFP4 copy. Qwen3.8-27B
    // 45k PPL: in +0.08%, gate -0.51%, out -0.18% (NVFP4 +0.32 / +0.01 / +0.47%); pp4096
    // Qwen3.6-35B in +6%, all +11.6%. Opt-in: 495 MiB (in) / 990 MiB (all) of copies on
    // Qwen3.6-35B leave its KV pool 50 blocks at stock flags (NVFP4 in, 270 MiB: 225).
    // "fp8rows": no copy, in/gate/out run this GEMM on the FP8 decode sidecar's own rows (SFB = row
    // power of two, residual per column), Phase 4b frees the F16 sources. "auto" = fp8rows
    // (Flash-Next 386 -> 422 slots/layer; Qwen3.6-35B-A3B 26496 -> 23804 MiB, PPL -1.0 %, pp2048 -4.7 %).
    // Host-resident experts: the fp8_attn_proj rows of q/k/v/o take it too (Qwen4 PPL 4.4628 -> 4.4489).
    std::string mxfp8_gdn_proj_prefill = "auto";
    // MXFP8 copies of the shared-expert gate/up/down for prompt rows (M > 32) on the same tile GEMM; the F16
    // source stays for decode. "auto" = off; "on" = copies (Qwen4-35B-A3B: 120 x 1 MiB + scales).
    std::string mxfp8_shared_ffn_prefill = "auto";
    // FP8 decode sidecar (per-row scales, M=1) of the 16-bit recurrent projections (GDN, Mamba: in, gate,
    // out). false = the 16-bit source at decode, 2x the bytes.
    bool fp8_ssm_proj = true;
    // FP8 decode sidecar for full-precision attention projections (wq/wk/wv/wo),
    // same per-row-scale mechanism as the GDN/SSM FP8 decode sidecar, decode-only (M=1).
    // "auto" = on for gpt-oss and Qwen4Exp (dense BF16 weights get no NVFP4 decode
    // cache). Other arches off pending a decode-path PPL gate (--prefill-chunk-size 1).
    std::string fp8_attn_proj = "auto";
    // Same FP8 decode sidecar for the dense full-precision FFN trio (incl. shared-expert slots), M=1 only.
    // Gemma-4-26B-A4B: decode +6.2 %, +514 MiB, top-1 99.06 % (docs/ROADMAP.md B-141). "auto" = on for
    // Gemma-4 NVFP4 checkpoints (ModelProfile::fp8_ffn_proj_auto), off elsewhere; "on" / "off" force it.
    std::string fp8_ffn_proj = "auto";
    // Int8 decode copy of the full-precision q/k/v/o, one fp16 scale per 32 values (I8B32, gemv_i8b32_f16),
    // decode rows only (M <= 16): 1.06 bytes per weight like the FP8 sidecar at a finer grid than its
    // per-row E4M3. Gemma-4-26B-A4B NVFP4: decode +13.4 %, +1125 MiB, KL 0.00097, top-1 99.33 %
    // (docs/ROADMAP.md B-137); BF16 E4B: decode +7.5 %, +562-703 MiB, KL 0.00014, top-1 99.75 %;
    // Nemotron-3-Nano NVFP4: decode +2.9 %, +66-141 MiB, KL 0.00059, top-1 99.22 %. Wins over fp8_attn_proj.
    // "auto" = on for every Gemma-4 and Nemotron-H NVFP4 (ModelProfile::i8_attn_proj_auto), else off.
    std::string i8_attn_proj = "auto";
    // The same I8B32 decode copy for the dense FFN trio (w_gate / w_up / w_down and the shared-expert slots);
    // takes them away from fp8_ffn_proj. BF16 E4B (q/k/v/o already i8): decode +41.6 %, +3334-3346 MiB, KL
    // 0.00016, top-1 99.63 %; Gemma-4-26B NVFP4 vs its FP8 FFN: top-1 98.92 %, decode -4.3 %. "auto" = on for
    // 16-bit Gemma-4 (ModelProfile::i8_ffn_proj_auto), else off; "on" / "off" force it.
    std::string i8_ffn_proj = "auto";
};

// Former GEMM keys, values measured once and never moved (keys removed 2026-11-14).
// Own NVFP4 tile GEMM from this M: pp128 Qwen3-8B 42.8-43.3 -> 34.8-35.1 ms vs CUTLASS (#2935).
inline constexpr int kNvfp4TileMinM = 1;
// cuBLASLt block-scaled NVFP4 on the own tile's refusal from this M: M=2048 -5.8..-7.7 % vs CUTLASS (#2540).
inline constexpr int kNvfp4CublasltMinM = 2048;
// Own per-tensor FP8 tile GEMM from this M: Qwen3-8B-FP8 pp4096 +0.6 %, below it cuBLASLt (own pp512 -18 %).
inline constexpr int kFp8TileMinM = 2048;
}  // namespace imp::cfg
