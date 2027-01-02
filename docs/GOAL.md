<!--
layer: L1
audience: operators
verified: 2026-12-22
commit: daa8422a
-->

# imp - Goal Definition

## Mission

imp is the best single-GPU **agentic** AI inference engine on NVIDIA RTX 5090 (`sm_120`): fastest, most capable backend for coding agents, tool-using assistants and reasoning loops on one workstation card. Single GPU, latency-first, not a datacenter throughput competitor to vLLM/SGLang.

Foundation, non-negotiable: **the fastest single-stream (batch=1) decode of any engine on this chip**, across every supported architecture.

Format: SafeTensors (NVFP4, FP8), one kernel set per LLM. GGUF is legacy since 2026-10-30: it loads, gets no new kernel or performance work, and the GPU gates run on SafeTensors only ([`DESIGN_DECISIONS.md`](DESIGN_DECISIONS.md)).

- Nothing agentic may erode it.
- On top of raw speed (release-bar gated, see "Agentic surface"): unbreakable tool-call/JSON contracts, long-context multi-turn loops, reasoning as a separable channel, moderate concurrency (tens of requests on one GPU), reliability under sustained load.

## Definition of "best"

Ranked, non-negotiable: anything below this bar is a bug.

- Concurrent throughput for agent fan-out is secondary: never bought by regressing single-stream decode.

| # | Metric | Bar |
|---|---|---|
| 1 | Decode tok/s at batch=1 on RTX 5090 | Primary metric. Lead vLLM on the same SafeTensors checkpoint for every shipped arch (SGLang, ExLlamaV3, MLC-LLM secondary) |
| 2 | Prefill tok/s at batch=1 | >= vLLM single-seq on every SafeTensors hero (release bars 3 and 4). MoE gap to vLLM closed and reversed: pp4096 +4 %, pp2048 +27 % (2026-06-13); Coder-30B pp512 ~19.4k vs vLLM ~18.5k (2026-07-22). Grouped-GEMM dated detail (Coder-30B-NVFP4, cold-median 5x5, 2026-05-23): pp512 17521 tok/s, pp2048 18573, tg128@512 273.24 (σ 0.09), tg128@2048 268.46 (σ 0.10); the #374 skip-gather moved pp512 14562->17521 (+20.3 %, was 1.14-1.32x behind vLLM pre-#374); vs vLLM 0.20.2 pp512 18500 = gap 1.056x snapshot, re-measured 2026-05-31/06-06 at the real ~1.4x (1.056x sat inside a 2.6x cuBLAS-restart variance band); compute near roofline, gap was prefill attention + grouped-GEMM occupancy (#558, closed, `docs/ROADMAP.md`) |
| 3 | TTFT at 512/2048/8192/32k prompt | Competitive with vLLM despite batch=1 focus |
| 4 | VRAM efficiency | Fit larger models than competitors at equal quality; 32 GB serves up to ~70B dense. 80-120B-class MoE (small active set, hot experts resident, cold host-side): a target, not yet measured |
| 5 | Quality | PPL / downstream eval parity with vLLM on the same SafeTensors checkpoint; no silent regressions for speed |

## Target hardware

RTX 5090 (`sm_120`, GB202, 32 GB GDDR7) is the hero target, every decision made for it first.

- RTX PRO 6000 Blackwell (96 GB) and the 5080/5070 Ti siblings share `sm_120`/`compute_120f` and inherit wins, lower tuning priority.
- Everything else unsupported by design; what `sm_120a` has/lacks: [`internals/ARCHITECTURE.md`](internals/ARCHITECTURE.md).

## Target models (hero set)

Leading on 5090, no exceptions (realigned 2026-06-06, #549/#550; gpt-oss-20b closed the last gap, #547/#572-#574).

- Requires staged local weights, a green degeneration battery, decode numbers in `BENCHMARKS.md`.
- A hero regressing against any competitor is a release blocker.

| Model | Quant | Why |
|---|---|---|
| Qwen4-35B-A3B | NVFP4 experts, FP8 PLE (RadixArk Modelopt) | lead hero, north-star model since 2026-12-17, README default since v0.77.0: GDN+attention+MoE, experts in host RAM, all cached on the card; prefill 27602 vs vLLM 23405 tok/s, decode 248 vs 174 ([BENCHMARKS](BENCHMARKS.md#qwen4-35b-a3b-imp-vs-vllm)); release bar 2 contests it against the `vllm/vllm-openai:qwen4` image (`VLLM_QWEN4_IMAGE`) |
| Qwen3-8B | NVFP4, FP8 | daily driver dense |
| Qwen3-14B | NVFP4 | sweet spot dense; north-star model until 2026-12-17 |
| Qwen3-Coder-30B-A3B | NVFP4 | hero MoE |
| Qwen3.8-Flash-Next | NVFP4 | 123.6 GiB GDN+MoE on one 32 GB card, experts in host RAM; no vLLM arm |
| Gemma-4 26B-A4B (text+vision) | NVFP4 | multimodal + MoE hero; tower from the SafeTensors checkpoint, 256 tokens per image ([MODELS](MODELS.md#vision)) |
| Nemotron-H | NVFP4 | hybrid Mamba2+Attn+MoE flagship |
| Qwen3.8-27B | NVFP4 | dense-GDN flagship, text + images, README pick for 24 GB cards and images |
| gpt-oss-20b | MXFP4 (official SafeTensors; only the GGUF is staged on this host) | experts converted to NVFP4 at load, Harmony channels, tg ~315-345, pp512 ~16-19k |

The GGUF forms formerly in this set (Qwen3-4B/8B Q8_0, Qwen3-14B Q6_K, Qwen3.8-27B Q4_K_M, the UD-Q4_K_M MoE files, gpt-oss MXFP4 GGUF) are legacy since 2026-10-30. Since 2026-10-31 the set is Qwen3.8 plus Qwen3 (3.0), no older Qwen generation: Qwen3.6-35B-A3B left it.

Qwen4-35B-A3B joined the set 2026-12-05 (v0.77.0).

`check-release.sh` stage `make bench-competitive (release bar 2)` runs it with `RELEASE_BAR=1`: imp and vLLM serve each SafeTensors hero from a fresh container, one stream, 300-token greedy answers, speculation off on both (imp's default column is reported, not gated); it fails any hero imp leads by < 5 %.

- A hero vLLM cannot serve on this card, or one not staged (gpt-oss-20b SafeTensors), is printed as not contested, never dropped; the gate prints `N/10 heroes contested`.
- Before 2026-08-21 enforced over 2 only (`perf_baseline.json`, `perf_baseline_north_star.json`); `docs/audit/DEBT_LEDGER_2026_08_21.md` (h).

**Extended** - validated opportunistically, not release-blocking (2026-06-06): DeepSeek-R1-Distill-7B/14B (never benched, Qwen2/LLaMA arch); DeepSeek-V2-Lite MLA (supported, #802/#803, bf16 28 GB experts host-offloaded, PPL ~3 % of HF: imp 6.43 vs 6.25, 534-tok, post 2026-07-07 YaRN fix; teacher-forced, unaffected by the EOS id fix #2378); Gemma-3 27B (12B Q4_K_M + 4B-VL staged, 27B not); Phi-4 14B (NVFP4 staged, GGUF Q6_K not); Mixtral 8x7B (chat-template test only, never staged).

## What "best on 5090" requires

Means, not ends.

| Area | Commitment |
|---|---|
| Compute | NVFP4 stays the default fast path (FP16/BF16 correctness-only). MXFP4 attention removed (#2911; REFUTED #868, +10 % NLL at 9k). FA2 prefill family carries the prefill commitment (FP8xFP8 cuBLAS prefill `NOT_SUPPORTED` on `sm_120`). Paged decode attention (FP16/FP8/INT8/INT4/NVFP4 KV) + CUDA-graph decode is the workhorse, tuned per hero head dim. Grouped-GEMM MoE prefill: gap to vLLM closed, see table above |
| Memory & latency | Paged KV cache (block 16), LRU, prefix caching: keep, extend. NVFP4 decode KV ships, expand to prefill where quality allows; TurboQuant retired 2026-05-17, CLI flags survive as deprecated aliases. CUDA graphs everywhere on decode: done, never regress. PDL: keep aggressive. No host syncs on the decode hot path, ever, CI-enforced |
| Speculation | n-gram, suffix, MTP (`speculative.mtp_k`, released on Qwen3.8-27B, opt-in on Qwen4-35B-A3B: 319.0 -> 426.5 tok/s) and the DFlash2 block drafter on Qwen4-35B-A3B (`speculative.dspark_model`, greedy 264 -> 396 tok/s; unlikely drafts cut since 2026-12-27, +15 %) and Muse-Glimmer-1.5-30B (99.4 -> 267.4 with its draft tree; 2 to 6 chats at once since 2027-01-02, 4 chats 321 -> 574; beside n-gram copies since 2027-01-02: file edits 624-644 -> 876-1952); economics per model ([`LIMITATIONS.md`](LIMITATIONS.md)) |
| Surface | OpenAI/Anthropic HTTP server first-class: chat/completions, `/v1/messages`, SSE, tool calling, logprobs, `/tokenize`. C library stable enough to embed. CLI for bench + interactive use |

## Agentic surface

Gated in the release bar.

| Surface | Commitment |
|---|---|
| Tool calling & constrained decoding | OpenAI + Anthropic wire formats; `response_format=json_schema` FSM guaranteed valid, terminating JSON (digit-run cap, #761); a broken contract under any sampler state is a release blocker |
| Reasoning channel | `reasoning_content` split from `content`, `think_budget` honoured (0 disables), gpt-oss Harmony parsed (#768) |
| Long-context loops | Prefix cache default-ON multi-turn (#763), `cache_control` pinning, auto max_seq_len to 64k (#771), `kv_cache.dtype=auto` honours FP8 hints (Qwen3, #704) |
| Concurrency, fan-out, reliability | Per-request vision/spec/sampling state, heterogeneous requests batch together (#774, #770); batched sampler + tensor-core lm_head (#745/#746/#748) moved concurrent decode 472 -> 767 tok/s @16; clean request cancel, ITL/cancel/queue metrics (#770), bounded decode bursts, fail-fast on bad input |
| Multimodal | Vision (Gemma-3/4-VL, Qwen3-VL) through the normal batched path (#774); Qwen3-VL adds dynamic resolution + DeepStack (#1163-#1180); several images per request on both towers |

## What imp is NOT

Explicit non-goals. Reasoning and reopen conditions: [`DESIGN_DECISIONS.md`](DESIGN_DECISIONS.md).

| Not | Detail |
|---|---|
| Multi-GPU engine | tensor/pipeline parallelism out of scope, single GPU only |
| Datacenter throughput engine | vLLM/SGLang own batch=64+ racks; moderate agentic concurrency (tens of sub-agents on one 5090) is in scope, never traded against single-stream latency |
| CPU engine | GPU-only forward pass; CPU-resident cold-expert exception measured and withdrawn (14.0 ms/token host vs 4.7-8.9 ms streaming to GPU, see [`DESIGN_DECISIONS.md`](DESIGN_DECISIONS.md)); 80-120B ambition ships GPU-side: expert cache, own slot pool (#1370/#1374/#1376) |
| Training framework, mobile/embedded, model zoo, research playground | inference only, workstation-class GPUs only; architectures land when they justify maintenance cost (hero list curated not exhaustive); every experimental kernel lands as default or is removed |

## Benchmarking discipline

Methodology: pp512 + tg128 at minimum, plus pp8192/tg512 @ 16k ctx; same machine, driver, CUDA version, and the same SafeTensors checkpoint for imp and vLLM (`tools/analysis/engine3_conc.sh`, `tools/analysis/mtp_vs_vllm.sh`). Every hot-path commit reports a bench delta vs `main` on >= one hero, regressions need justification; bench scripts checked in, weight checksums recorded, results committed.

## Release bar
1. All heroes pass correctness: PPL within 0.5 % of vLLM on the same SafeTensors checkpoint, documented opt-out trades excluded:

   | Flag | Default | Trade | Source |
   |---|---|---|---|
   | `gemm.nvfp4_lm_head_gdn` | ON | +2.2 % PPL for +11.4 % decode, GDN hybrids | #483 |
   | GGUF hybrids, FP8 GDN projection sidecar | ON | +1.8 % PPL for +21 % decode, Qwen3.6-35B UD-Q4_K_M; native-NVFP4 branch PPL-flat (#949) | #962 |
   | `gemm.nvfp4_lm_head` | auto = FP8 per-row head from a 16-bit head (#2166), 8-bit GGUF head (Q8_0) at source precision (#2224); `"on"` = NVFP4, `"off"` = source | FP8 vs NVFP4 PPL 45k: Qwen3-8B 11.1108 -> 10.7623, 30B-A3B 11.8443 -> 11.3476, Flash-Next 4.6493 -> 4.4873 at -4.7 / -3.0 % tg128. Fallback for FP8-ineligible heads = NVFP4 net rule: ON native BF16/F16 + small dense GGUF heads (d_model<=4096): +6-16 % decode/+2.2-3.8 % PPL. OFF larger/MoE GGUF (reverse sign, `is_dense=false` arm; `is_gdn_hybrid` escapes to ON). Gemma-4-26B-A4B priced 2026-08-21: +7.4 % decode/+9.0 % PPL (245.31->263.44 tok/s, 251.23->273.90 PPL, 6465-token corpus), losing by its own rule; gpt-oss-20b MXFP4 same day: +10.2 %/+18.2 % (413.02->455.24 tok/s, 105.86->125.12 PPL), losing worse. Gemma-4 measured 258.96 before `63df2d30`, 245.24 after (this trade, not a regression) | #982 |
   | `gemm.fp8_attn_proj` gpt-oss | auto | +12.1 % decode (349.7->392.1); decode-only GEMV (M=1), not a PPL trade by construction, an nsys-verified `--perplexity` run executes zero FP8 kernels; opt-out `"off"`, `"qo"` middle mode | #984 |

   Status 2026-11-03, first vLLM measurement ([`audit/PPL_PARITY_VLLM_2026_11_03.md`](audit/PPL_PARITY_VLLM_2026_11_03.md), `gemm.nvfp4_lm_head=off` vs pooled vLLM 0.31.0 starts): Qwen3-8B NVFP4 +0.20 %, Qwen3-8B FP8 +0.02 %, Qwen3-30B-A3B -0.24 % pass; Gemma-4-26B-A4B -1.75 % (imp lower, vLLM start-to-start spread 1.9 %).

2. Decode tok/s, speculation off, leads vLLM by >= 5 % on every SafeTensors hero vLLM serves on this card (`make bench-competitive`).
3. Prefill tok/s >= vLLM single-seq on every dense SafeTensors hero. GGUF legacy (no bar).
4. Prefill tok/s >= 70 % of vLLM single-seq on every MoE hero - exceeded: +4-27 % (2026-06-13, re-verified 07-22, Coder-30B pp512 ~19.4k). #558 closed, `docs/ROADMAP.md`.
5. No host syncs on the decode hot path (CI-enforced).
6. OpenAI and Anthropic API compliance suites green.
7. Agentic surface green (constrained-decode under degenerate sampler state, reasoning/Harmony parsing, prefix cache + long-context KV multi-turn, vision interleaves with text) and concurrency holds (tens of requests, TTFT/ITL in target, clean cancel, no single-stream regression).
8. README benchmarks updated, competitor commit hash recorded.

## North-star single number

**Qwen4-35B-A3B-NVFP4 decode tok/s, 1 stream, `imp-server` defaults plus what the model author ships (the MTP head, `speculative.mtp_k`; not a separate drafter checkpoint such as DFlash2; owner decision 2026-12-20).** Goes up over time, never down; quality gates first (`decode_gate.sh`: KL < 0.01 nats, top-1 >= 99 %), a byte cut that fails them does not ship.

- Methodology: 3 chats x 512 greedy tokens `ignore_eos`, 2 requests per chat and start, 4 alternating server starts per arm, quiet host (a KDE context switch moves it up to 5 %, [`audit/PERF_LOG.md`](audit/PERF_LOG.md)).

| When | tok/s | Note |
|---|---:|---|
| 2026-12-22 (current) | 426.5 | `speculative.mtp_k=2`; 4 starts 426.3-426.7, plain beside it 319.0-319.1, 24 of 24 replies text-equal to plain |
| 2026-12-20 | 317.4 | GDN input L2 prefetch (`gdn.l2_prefetch`) + screened FP8 LM head (`gemm.lm_head_screen`); 4 starts 317.3-317.5 vs 305.9-306.2 with both off, bit-identical |
| 2026-12-17 | 305.9 | MoE resolve: rank top-k, table loads beside it; 4 starts 305.5-306.2 vs main 298.9-299.5 in the same session, bit-identical |
| 2026-12-13 | 300.3 | hc_read L2 prefetch (#3643), 4 starts 300.2-300.4, bit-identical to 291.0 before |
| 2026-12-05 | 248.23 | v0.77.0 vs vLLM 174.35 on the same checkpoint ([BENCHMARKS](BENCHMARKS.md#qwen4-35b-a3b-imp-vs-vllm)) |

[PROV: commit=004fcf3e date=2026-12-22 hw=RTX5090 model=Qwen4-35B-A3B quant=NVFP4 cuda=13.5.1 path=server-api cmd=`imp-server --set speculative.mtp_k=2` and default config, alternating server starts n=4 note=docs/audit/PERF_LOG.md 2026-12-22]

**400 tok/s** single stream: reached 2026-12-22 with `mtp_k=2`. The next target is open (owner).

- Byte floor: 3.33 GB per step at 1628 GB/s = 2.04 ms = 490 tok/s; step p50 3303 us (#3643).
- Paths: bit-identical kernel work and the MTP verify step (mtp_k=2 400.9 tok/s over 24 held-out prompts, text equal to plain, opt-in: auto stays off on Qwen4, [`audit/PERF_LOG.md`](audit/PERF_LOG.md) 2026-12-21 and 2026-12-22; under desktop load the 3-chat number reads 397.7-405.2, plain 299.3-301.9). DFlash2 (`speculative.dspark_model`, 373.1 tok/s, #3649) is outside the number.
- Not taken: NVFP4 LM head (313.0 tok/s, top-1 97.86 %), 8-bit hyper-connection or shared-expert weights (top-1 95.0-96.7 %): fail the quality gate (owner decision 2026-12-16).

Gate: `make verify-north-star` pins it in `tests/perf_baseline_north_star.json`: `imp-cli --bench` tg128 290.04 and pp512 21928.18 tok/s (median of 5 processes x 5 reps, speculation off), 8 % band; the server number above is the headline, the CLI pin the regression gate.

[PROV: commit=6ec24123 date=2026-12-17 hw=RTX5090 model=Qwen4-35B-A3B quant=NVFP4 cuda=13.5.1 path=imp-cli-bench cmd=`scripts/gen_perf_baseline.sh /models/Qwen4-35B-A3B-NVFP4` n=5 trials x 5 reps]
