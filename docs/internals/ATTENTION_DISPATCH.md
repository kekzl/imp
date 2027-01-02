<!--
layer: L2
audience: kernel-devs
verified: 2026-12-05
commit: 83cc897b
-->

# Attention dispatch

Companion doc to [`ARCHITECTURE.md`](ARCHITECTURE.md): which attention kernel runs for each (phase × dtype × layer) combination.

- If this doc and the code disagree, the code wins.
- Source of truth: `src/exec/attention/attention_runner_prefill.cpp` for the gate, `src/compute/attention_dispatch.cpp` for the FMHA chain.

> **Measured coverage (2026-06-07, [`docs/archive/ROOFLINE_2026_06_07.md`](../archive/ROOFLINE_2026_06_07.md)):** on hd=128 models (Qwen3 dense/MoE: Q8_0, Q4_K_M, NVFP4) the legacy materialized cuBLAS+softmax path is **0.0% of prefill time** at pp512-pp4096. FP16-QK FA2 (#525) covers the short range, FA2 the long range (the FP8 FMHA tier was deleted 2026-11-14). Since #930/#932 hd=256 rides the FA2 port too.
>
> **This does NOT generalise to Gemma-4** (2026-08-02 audit, F-16). Its global layers are hd=512 and take `attention_cublas_prefill`, or `attention_cublas_prefill_sliced` (#1036) when the S-matrix overflows, *by design and by measurement*: both beat the SMEM-capped fused hd=512 kernel ([`docs/audit/gemma4_attn_routing_2026_07_16/PERF_LOG.md`](../audit/gemma4_attn_routing_2026_07_16/PERF_LOG.md)). On an advertised model the "legacy" path is the *default* prefill path for half the layer stack, and the 384 MiB `attn_scores` workspace is retained for it.

## Prefill - the gate

**Read the code, not a snippet.** This section used to inline the dispatch source; the variables it named (`force_cublas_attn`, `s_matrix_fits`, `prefer_fmha`) no longer all exist, and the quoted logic was wrong about Gemma-4 for six weeks. Source of truth: `src/exec/attention/attention_runner_prefill.cpp` for the outer gate (two blocks: chunked and non-chunked), `src/compute/attention_dispatch.cpp` for the FMHA chain.

The outer gate is decided **per layer**, not per model (the part the old snippet got wrong). A Gemma-4 request takes FA2 on its hd=256 SWA layers and cuBLAS on its hd=512 global layers, in the same forward pass:

| Condition (per layer) | Path |
|---|---|
| `attention.apa_eps > 0` (default on), `hd == 128`, no window, softcap or sinks, `kv_len >= attention.apa_min_kv`, `n >= 256` rows, not `runtime.deterministic` | APA (`try_apa_paged_prefill` on an FP16 cache in chunked prefill, else `try_fp4_prefill`) - FP4 pass 1, exact FP16 pass 2 over hot KV tiles |
| no learned sinks, and `hd` 64, 128 or 256 | `try_fa2_fp16qk_prefill` - FP16-QK FA2, O(n) memory, primary path |
| S-matrix fits and below the FMHA threshold | `attention_cublas_prefill` - materialized `[nh, n, ctx]` FP16 S-matrix |
| `hd == 512`, S-matrix too small for the whole chunk | `attention_cublas_prefill_sliced` (#1042) - cuBLASLt (`lt_gemm_strided_batched`, `src/compute/attention_cublas.cu`) in workspace-sized q-row slices; 3.4-3.9x faster than the fused hd=512 FMHA at Skv 8k/16k |
| otherwise | `attention_prefill_dispatch` → the FMHA chain below |

[PROV: commit=7360fbb7 date=2026-07-16 hw=RTX5090 model=none (hd=512 kernel) quant=FP16 cuda=unknown
       path=attention_cublas_prefill_sliced cmd=`test_attention_fmha_hd512.cpp` DISABLED benches
       n=unknown note=isolated kernel A/B from the #1042 PR body, not an e2e figure]

Learned sinks (gpt-oss) are pre-gated at `attention_dispatch.cpp:49 if (has_sinks) {`: they route only to the two sink-capable tiers, in code order: (1) `fmha_sm120_fa2_prefill` (gated by `attention.fmha_fa2 == "on"`), then (2) the FP16 WMMA FMHA `fmha_sm120_prefill`. If both decline the dispatch **throws** rather than falling through to a sink-blind kernel (#992).

Since #1205 the resolved path is **observable at runtime**: the engine logs one `Resolved dispatch: attn_prefill=… attn_decode=… moe_prefill=…` line after the first step that has seen both a prefill and a decode, recorded from inside the real dispatch rather than predicted.

### FMHA chain (`src/compute/attention_dispatch.cpp`, host model: `attention_dispatch_decision.h`)

Tried in order, first hit wins:

| # | Kernel | Condition | Note |
|---|---|---|---|
| 1 | `fmha_sm120_fa2_prefill` | register-resident FA2 (#477/#478, `fmha_fa2 == "on"` default), hd 64, 128 and 256 (hd=256 default on since #932; Bq=64/TWOSLOT instance) | f16-QK only (the fp8-QK FA2 and FP8 FMHA tier were deleted 2026-11-14 with `attention.fp8_fmha`: teacher-forced PPL gemma-3-12b 16.6→549, #511) |
| 2 | `fmha_sm120_prefill` | FP16 WMMA, hd%16==0 | fallback for configs FA2 declines: FA2-declined chunk continuations (`q_offset > 0`), other head dims (gemma-3 hd=256: PPL-identical to cuBLAS, 15.53 both at n=3441 incl. sliding window) |
| 3 | `flash_attention_blackwell` | WMMA 128×64 tiles, last tier | declines hd ∉ {64,96,128,256} and smem-over-limit configs (hd=256 needs ~176 KB at Br=64 vs the 99 KB sm_120 opt-in) |
| 5 | chain exhausted | - | `std::runtime_error` (#654); the old silent fallback to `flash_attention_prefill_tc` swallowed launch failures at hd=256 (smem over limit, unchecked `cudaGetLastError`) and produced garbage logits (teacher-forced PPL ~1e10), and lacked `q_offset` (chunked continuations would mask wrongly even when it launched). Reaching this tier means a config override disabled the FP16 WMMA tier or an unsupported head_dim; both error loudly now |

The MXFP4 FMHA (`attention_fmha_mxfp4_sm120.cu`, `attention.mxfp4`, REFUTED #868) was removed 2026-10-29. The previously-archived variants (`attention_fmha_sm120_cluster.cu`, `attention_fmha_mxf4nvf4_sm120.cu`, `attention_naive.cu`) are summarized in [`archive/README.md`](../archive/README.md); full source in git history.

### Chunked prefill carve-out (default for most archs)

Per-arch default `prefill_chunk_size = 2048` (512 until 2026-06-11; larger chunks halve/quarter per-chunk weight re-reads, NVFP4-MoE pp4096 +77%) for full-attention models (Qwen3, Llama, Mistral), hybrid GDN+MoE / Mamba2+MoE (Qwen3.5/3.6, Nemotron-H), and Gemma-4.

- Past chunks' K/V are read from the paged cache via `paged_kv_gather_*` and concatenated with the current chunk; the result hits the dispatch gate above with `q_offset`-aware causal masking.
- See the chunked-prefill branch of `src/exec/attention/attention_runner_prefill.cpp` and `SerialPrefill::chunk_size()` (`src/runtime/prefill/serial_prefill.cpp`).

## Decode - branch on cache_dtype

The decode dispatch (`src/exec/attention/attention_runner_decode.cpp`) is one if/else chain on the KV cache dtype. Each branch selects a **launcher**, not a kernel; each launcher picks among its own variants by batch, GQA ratio and split-K decision, so each row below is one dtype and up to four kernels (#1677 - this table named one kernel per dtype, and the FP16 row named a symbol that does not exist).

| `cache_dtype` | Launcher (`src/compute/`) | Kernels it can pick |
|---|---|---|
| FP16 | `paged_attention_decode` (`attention_paged.cu:905 void paged_attention_decode(`) | `paged_attention_decode_kernel`, `_gqa_kernel`, `_splitk_pipeline_kernel`; default at concurrency (split-K off, no sink tokens): `_decode_f16_multitok_kernel<HD,4,HPC>` in `attention_paged_f16_multitok.cu` (up to four Q heads per CTA); GQA multitok splits by `paged_attention_f16_multitok_split_count` (one wave, unsplit at a budget <= 2 splits, e.g. 16 Qwen3-8B rows); draft-tree rows (ancestor mask, HD 128): `paged_attention_decode_tree` in `attention_paged_f16_tree.cu`; verify chunk rows with one block table (`PagedDecodeTensorArgs::shared_rows`, HD 128, rows x GQA ratio > 16): `paged_attention_decode_shared_rows` in `attention_paged_shared_rows.cu`, one staged K/V walk for all rows on m16n8k16 |
| FP8 (E4M3) | `paged_attention_decode_fp8` | `_decode_fp8_kernel`, `_splitk_fp8_pipeline_kernel`; HD=64/128/256/512 GQA (`paged_fp8_decode_has_fast_kernel`): the Q-head-grouped `_decode_fp8_gqa_kernel<HD,LPR,2,HPC,2,SPLIT>` (`attention_paged_fp8_multitok_gqa.cuh`, 8 bytes per lane at 64/128/256, 16 at 512, HPC <= 2 at 512); its split-K instance when `paged_attention_f16_multitok_split_count` on its own CTAs splits with >= 8 KV blocks per split (8 splits at 4 x 1024 tokens), else unsplit without split-K (16 Qwen3-8B rows), the tile split-K (HD=128, short contexts) or the pipelined split-K; MHA without split-K: the grouped kernel at HPC 1; `_decode_fp8_multitok_kernel<HD,4>` for GQA ratios above 16; tile variants in `attention_paged_fp8_tile.cu`; HD=96 runs the scalar kernels |
| INT8 | `paged_attention_decode_int8` | `_decode_int8_kernel`, `_splitk_int8_kernel` |
| INT4 | `paged_attention_decode_int4` | `_decode_int4_kernel`, `_splitk_int4_pipeline_kernel` |
| NVFP4 | `paged_attention_decode_nvfp4` | split-K at HD 64/128/256, GQA ratio 2..8, and at HD 64/128, ratio 9..16 (two head tiles, up to 128 splits): `_splitk_nvfp4_mma_kernel<HD,HT>` (`attention_paged_nvfp4_mma.cu`); default at HD 64/128/256/512: the Q-head-grouped `_decode_nvfp4_multitok_gqa_kernel<HD,HPC,S>` and `_splitk_nvfp4_multitok_gqa_kernel<HD,HPC,S>` in `attention_paged_nvfp4_multitok_gqa.cu` when 2, 3 or 4 divides the GQA ratio (HD 64: 4 or 2, HD 512: 2), else `_decode_nvfp4_multitok_kernel<HD,S>` and `_splitk_nvfp4_multitok_kernel<HD,S>` in `attention_paged_nvfp4_multitok.cu`; scalar: `_decode_nvfp4_kernel`, `_splitk_nvfp4_kernel`; verify chunk rows as in the FP16 row |
| MXFP4 KV | `paged_attention_decode_mxfp4_kv` (`attention_paged_nvfp4.cu:580 void paged_attention_decode_mxfp4_kv(`) | the NVFP4 multitok, grouped and scalar kernels with `S = ScaleDtype::UE8M0`, same routing; no MMA route (E4M3 scale fold) |

**Not every head_dim is served.** Each launcher templates a fixed set; a miss now throws instead of leaving `O` unwritten (#1674).

| KV dtype | head_dim served |
|---|---|
| FP16 | 64/96/128/192/256/512 (192: MLA, #2374) |
| FP8 | 64/96/128/256/512 |
| INT8, INT4 | 64/96/128/256 |
| NVFP4 | 64/128/256/512 (**no 96**) |

- `paged_attention_serves_head_dim()` in `attention_paged.h` is the table; the resolver falls back to FP16 KV before init when a model's head_dim is not in it.

## MLA (Multi-head Latent Attention)

DeepSeek-V2/V3, GLM-4.7-Flash, Ling-3.0 and Kimi-Linear (`ModelProfile::AttnVariant::MLA`) take a different route.

- `attention.mla_absorb` (default on): with f16 KV, latent 512 + RoPE key 64 and FP16-served `kv_b` (`resolve_mla_latent_kv`), the KV pool stores one 576-value row per token. Decode rows run `src/compute/mla_latent.cu` over the latents, no K/V is built.
- A prefill chunk writes its latents, expands the layer's past with `kv_b` and `src/compute/mla_kv_assemble.cu` (`prefill_chunked_latent`), then goes through the gate above like a normal attention layer with the assembled shapes.
- Off or refused (logged at init): per-head K/V in the pool, both paths see assembled shapes.
- No standard RoPE on the latent path; the YaRN `mscale` ratio bug fixed 2026-07-07 lived here.

## Sliding-window mask and soft-cap

| Feature | cuBLAS path | FMHA path |
|---|---|---|
| Sliding-window mask (Gemma-4 SWA layers) | `attention_cublas_prefill`'s `sliding_window` parameter | `fmha_sm120_prefill`'s `sliding_window` argument (every FMHA variant accepts it) |
| Soft-cap / logit cap (Gemma-3/Gemma-4 feature, 0/off elsewhere) | `cfg.attn_logit_softcap` through `attention_cublas_prefill` | `softcap` threaded through every kernel |

Naive FP32 SWA path is archived ([`archive/README.md`](../archive/README.md); source in git history).

## Known wounds

- **~384 MiB cuBLAS S-matrix workspace** (default `attention.attn_scores_mib`, `alloc_attn_scores` in `src/exec/executor_workspace_buffers.cpp`). Caps maximum context length for the legacy cuBLAS fallback (FA2 is the primary path for hd 64 incl. learned sinks, hd 128 since #687 and hd 256 since #932; the S-matrix is skipped entirely at init on FA2-served configs, #2716). Phase 5 Track E (the six-variant tiled streaming softmax) was **closed**, not deferred: code removed in PR #358. Reopens only if a regression specifically attributes to the workspace cap.
