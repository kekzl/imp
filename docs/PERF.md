<!--
layer: L1
audience: operators
verified: 2026-11-28
commit: 89516523
-->

# Performance

**Single source of truth for every number about imp.** The README embeds a
generated extract; nothing else in the tree states a throughput figure
without linking here.

Methodology and admissibility:
[`internals/BENCHMARKING.md`](internals/BENCHMARKING.md). Read it before
quoting anything below; two of the figures here are routinely misread.

## Read this before the tables

[PROV: commit=2230e1c2 date=2026-08-13 hw=RTX5090 model=Qwen3-8B-Q8_0 quant=Q8_0
       cuda=13.3 path=gguf-dp4a cmd=`make verify-fast` n=6 note=six quiet runs
       across two days, used to set the gate thresholds in #1400]

**Decode on this host moves several percent between sessions, with nothing
changed.** The same tree measured 287.63 tok/s on one day and 276.92 the next at
healthy clocks; six quiet runs spanned 278.59-289.77; three processes *within*
one session agree to 0.16 %. That is why the regression gate sits at 8 % and not
at 3 %: below 8 % it was reporting the host, not the change.

**Prefill varies more than decode, and it is the MoE path that varies, not
cuBLAS.** Measured across fresh processes on one quiet host: the cuBLAS-FP16
prefill model spreads **0.6-1.2 %**, a fully resident NVFP4 MoE model
**37.6 %** in the same session; under host-resident MoE experts the same arm
varies about 15 % between two runs. cuBLAS algo selection, long blamed,
contributes **3.50 %** over nine process starts
(`docs/audit/AUDIT_ARCH_2026_07_29.md`, answer 5), inside the gate's own
threshold; a single prefill number is not a measurement, a paired,
alternating A/B is.

[PROV: commit=43e8b663 date=2026-08-14 hw=RTX5090 model=Qwen3-8B-Q8_0+Qwen3-Coder-30B-A3B-NVFP4
       quant=Q8_0+NVFP4 cuda=13.3 path=gguf-dp4a+cutlass-nvfp4
       cmd=`imp-cli --bench --bench-pp 512|4096 --bench-reps 5` n=3 processes per arm]

**A red gate is not a regression until it reproduces.** Under container load the
same build reads 4-8 % low.

## The pinned gate

The only figures re-measured on every push. `make verify-fast` runs them locally,
because CI has no GPU runner.

<!-- PERF:BEGIN -->
| metric | value | threshold |
|---|---|---|
| decode tg128 | **283.59 tok/s** | 8 % |
| prefill pp128 | 23539.4 tok/s | 8 % |
| prefill pp512 | **48138.68 tok/s** | 8 % |
| prefill pp4096 | 49105.1 tok/s | 8 % |
| peak VRAM (own) | 6140 MiB | 10 % |

[PROV: commit=c1be4366+streamk-off date=2026-11-14 hw=RTX5090 model=Qwen3-8B-NVFP4-cortecs quant=NVFP4
       cuda=13.5 path=gguf-dp4a cmd=`make verify-fast` n=5x5]
<!-- PERF:END -->

Pinned 2026-07-26, thresholds widened 2026-08-13 (#1400); median of 5 trials x 5
reps with a 15 s cooldown; `tg128` comes from the `pp512` run so the gate matches
what it measures; speculation off since #1011. Since #1214 the gate takes the
median across **three independent processes** and prints the spread.

`own_peak_mb` is peak device memory this *process* allocates after engine init.
It excludes the CUDA primary context (~1680 MiB) and any neighbour process, and
it is byte-identical across repeat runs, which is why its threshold can stay at
10 % while throughput needs 8 %.

## Why the prefill pin is lower than the 2026-07-15 one

`pp512` was 14515 before 2026-07-26, 12406.87 now. **Nothing regressed.**
Until #1061 `imp-cli --bench` left prefix caching on, so repeated bench reps
partly measured cache hits on top of prefill; one-shot runs now disable it (a
single-generation process never re-sees its own prefix); confirmed by bisect
(first differing commit `d8bc45a8`) and by forcing the old behaviour back on,
which reproduces the old band.

The single most misread number in the repo: a pre-2026-07-26 figure is a
different measurement.

## Competitive standing

Per-model numbers: [`BENCHMARKS.md`](BENCHMARKS.md). Summary, current as of
the 2026-07-12 sweep:

- MoE single-sequence prefill leads vLLM
- 8- and 32-stream serving on Qwen3.8-27B-NVFP4 leads vLLM 0.27.1 / 0.28.0 on
  one client (2026-09-02, [`BENCHMARKS.md`](BENCHMARKS.md))
- cross-engine perplexity parity has been measured, not assumed

Where imp loses is in [`LIMITATIONS.md`](LIMITATIONS.md), and it is in the README
too, on purpose.

## Serving KPIs

The serving set defined in
[`internals/BENCHMARKING.md`](internals/BENCHMARKING.md) ("Serving KPIs"):
closed loop per concurrency level, 300-token greedy completions on unique
prompts of about 35 tokens, server defaults (auto batch 32, n-gram
speculation on, FP8 KV), one warmup wave. Goodput counts requests with
TTFT <= 500 ms and TPOT <= 50 ms.

[PROV: commit=c7d7356e date=2026-09-04 hw=RTX5090 model=Qwen3-8B-NVFP4-cortecs quant=NVFP4 cuda=13.3.1 path=paged_fp8+fa2_fp16qk cmd="tools/analysis/serving_kpi.py --levels 1,8,32 --max-tokens 300" n=1]

| KPI | c=1 | c=8 | c=32 |
|---|---|---|---|
| req/s | 1.11 | 5.46 | 17.76 |
| output tok/s | 291.4 | 1413.6 | 4633.7 |
| TTFT p50 / p95 / p99 ms | 11 / 31 / 34 | 25 / 37 / 41 | 50 / 232 / 238 |
| TPOT p50 / p95 / p99 ms | 3.4 / 3.5 / 3.5 | 5.1 / 5.4 / 5.4 | 5.8 / 6.4 / 6.4 |
| ITL p50 / p95 / p99 ms | 3.3 / 4.7 / 7.2 | 4.6 / 9.2 / 16.6 | 4.7 / 10.6 / 21.7 |
| E2E p50 / p95 / p99 s | 0.94 / 1.04 / 1.06 | 1.36 / 1.64 / 1.64 | 1.62 / 1.96 / 1.97 |
| goodput req/s (SLO attainment) | 1.11 (100 %) | 5.46 (100 %) | 17.76 (100 %) |
| queue wait p50 / p95 / p99 ms | 2.5 / 4.8 / 5.0 | 3.1 / 8.7 / 9.7 | 8.0 / 45.3 / 49.1 |
| decode rows per step | 1.00 | 7.30 | 27.82 |
| power W / J per 1k output tokens | 512 / 1751 | 367 / 254 | 381 / 73 |

**GGUF batched decode reads the NVFP4 overlay (#1897).** Until #1897 every
decode step with two or more sequences on a GGUF source took the prefill
route and dequantized the whole Q8_0 source (the class of #667): about 52 ms
per step from two sequences up. Decode rows with 2..32 sequences now run the
small-M NVFP4 GEMM on the decode overlay (`smallm_weight_`,
`src/exec/gemm/gemm_router_smallm.cpp`); prompt rows keep the dequant route.
Same harness on Qwen3-8B-Q8_0 with the library reserve planned
(`vram.library_reserve_mb=6782`, the value the start measured before the
WEIGHTS ledger fix #2355; on 41b137ce it measures 1033 MiB, #2357; a cold
`docker run --rm` start plans the constant (3900 MiB until 2026-10-31) instead and reads the
spill lottery of [`LIMITATIONS.md`](LIMITATIONS.md)), 64 requests per level,
v0.36.0 image vs #1897:

[PROV: commit=5db9dc38 date=2026-09-04 hw=RTX5090 model=Qwen3-8B-Q8_0 quant=Q8_0 cuda=13.3.1 path=paged_fp8+fa2_fp16qk cmd="tools/analysis/serving_kpi.py --levels 1,8,32 --max-tokens 300 --requests-per-level 64 (server --set vram.library_reserve_mb=6782)" n=1]

| KPI | c=1 v0.36.0 / #1897 | c=8 v0.36.0 / #1897 | c=32 v0.36.0 / #1897 |
|---|---|---|---|
| output tok/s | 288.0 / 287.8 | 770.4 / 1496.1 | 2648.3 / 4715.1 |
| TPOT p50 / p99 ms | 3.4 / 3.5 both | 9.6 / 9.9 vs 5.0 / 5.3 | 10.6 / 11.2 vs 5.8 / 6.3 |
| TTFT p50 / p99 ms | 14 / 37 both | 32 / 80 vs 23 / 54 | 71 / 245 vs 100 / 238 |
| goodput req/s (SLO attainment) | 1.09 / 1.10 (100 %) | 2.92 / 5.63 (100 %) | 9.90 / 17.82 (100 %) |
| J per 1k output tokens | 1783 / 1800 | 545 / 259 | 164 / 82 |

## Batch invariance

What a request pays for being served next to 31 others, on the native NVFP4
decode path. Teacher-forced: the same 64 corpus tokens are fed to the same
engine at M=1 and at M=32, so the row under test has an identical history in
both arms and no sampling divergence can enter; row 0 is the measured
sequence, rows 1..31 carry different content at different lengths.

[PROV: commit=23262f83 date=2026-09-06 hw=RTX5090 model=Qwen3-14B-NVFP4 quant=NVFP4 cuda=13.3.1
 path=gemv_nvfp4_kpar+smallm_v2_a4 kv=fp8 cmd="make test-e2e (BatchInvarianceTest)" n=1
 note=IMP_DETERMINISTIC=1, prefix cache off, CUDA graphs off, 24-token prompt, 64 decode steps]

| arm | mean NLL | mean \|delta logprob\| | max | greedy top-1 |
|---|---|---|---|---|
| control M=1 vs M=1 | 3.440330 -> 3.440330 | 0 | 0 | 64/64 |
| re-init M=1 vs M=1 | 3.440330 -> 3.440330 | 0 | 0 | 64/64 |
| **M=1 vs M=32** | 3.440330 -> 3.488856 | 0.242 | 1.636 | **57/64** |
| M=1 vs M=32, `gemm.nvfp4_smallm=false` (key removed 2026-11-14) (CUTLASS GEMM, also W4A4) | 3.419378 -> 3.512672 | 0.261 | 1.633 | 57/64 |
| `gemm.nvfp4_smallm=false` (key removed 2026-11-14) alone, both M=1 | 3.440330 -> 3.419378 | 0.100 | 0.493 | 63/64 |

[PROV: commit=814ada2e date=2026-10-31 hw=RTX5090 model=Qwen3-14B-NVFP4 quant=NVFP4 cuda=13.4.3
 path=smallm_v2_a4 vs smallm_v2 FP16 activations cmd="test-e2e --gtest_filter=BatchInvarianceTest.NativeNvfp4DecodeSoloVsBatched" n=1
 note=A16 arm = gemm.nvfp4_smallm_a4=false + nvfp4_lm_head_smallm=false + nvfp4_lm_head_cutlass=false]

| arm (2026-10-31) | mean NLL | mean \|delta logprob\| | max | greedy top-1 |
|---|---|---|---|---|
| W4A4 M=1 vs M=32 (default) | 3.433412 -> 3.443541 | 0.235 | 1.665 | 58/64 |
| A16 config alone, both M=1 | 3.433412 -> 3.429951 | 0.090 | 0.509 | 62/64 |
| **W4A16 M=1 vs M=32** | 3.429951 -> 3.436889 | **0.021** | 0.130 | 62/64 |

[PROV: commit=006238cc date=2026-11-03 hw=RTX5090 model=Qwen3-14B-NVFP4 quant=NVFP4 cuda=13.4.3
 path=smallm_v2_a4 vs smallm_v2 FP16 activations cmd="test-e2e --gtest_filter=BatchInvarianceTest.NativeNvfp4DecodeSoloVsBatched" n=1
 note=before = 0ef06c0a (parent of #3015); #3015 (static NVFP4 act scale) moved every W4A4 arm, #3019 none (5f7291f9 = 006238cc to the last digit)]

| arm (2026-11-03) | mean NLL, before #3015 | mean NLL, main | mean \|delta logprob\| before -> main | top-1 flips of 64 before -> main |
|---|---|---|---|---|
| control M=1 vs M=1 | 3.431498 -> 3.431498 | 3.404146 -> 3.404146 | 0 -> 0 | 0 -> 0 |
| W4A4 M=1 vs M=32 (default) | 3.431498 -> 3.473618 | 3.404146 -> 3.419924 | 0.2490 -> 0.2349 | 5 -> 8 |
| A16 config alone, both M=1 | 3.431498 -> 3.445663 | 3.404146 -> 3.445663 | 0.0962 -> 0.0895 | 3 -> 1 |
| W4A16 M=1 vs M=32 | 3.445663 -> 3.447581 | 3.445663 -> 3.447581 | 0.0242 -> 0.0242 | 0 -> 0 |

The control arm is also the test's race detector: between #1954 and the
2026-09-08 fix it read 1-3 flips of 64 (a stage barrier in the small-M
pipeline completing before the prefetched weights landed, on the 544-CTA
gate|up launch of the 24-token prefill), see the roadmap ledger row
"small-M pipeline race".

What the table settles:

- **Batching is not a rounding-sized effect.** 7 of 64 greedy tokens change,
  and mean NLL rises 1.4 %. The 0.22 % figure the docs carried came from a
  2-layer FP16 synthetic harness that runs no quantized kernel.
- **`gemm.nvfp4_smallm=false` (key removed 2026-11-14) does not test the activation format.** It moves
  2..32 rows from the small-M kernel to the NVFP4 tile GEMM (CUTLASS when
  measured), which quantizes the activations too
  (`src/exec/gemm_kernel_nvfp4_sfatom.cpp:44 quantize_fp16_to_nvfp4_sfatom`):
  W4A4 in both arms, same gap (0.261 vs 0.242, 7 flips either way), about 11 %
  less aggregate throughput at 32 streams for no numerical closeness.
- **FP16 activations at 2..32 rows are `gemm.nvfp4_smallm_a4=false`**
  (`src/exec/gemm/gemm_router_dispatch.cpp:718 !ex.dispatch_policy().gemm.nvfp4_smallm_a4`), plus
  `gemm.nvfp4_lm_head_smallm=false gemm.nvfp4_lm_head_cutlass=false` for an
  NVFP4 LM head: on Qwen3.8-27B-NVFP4 the first-decode-step logit delta vs solo
  fell from 0.36-1.09 to 0.015-0.039 nats at -38 % at 32 streams
  ([closed row 13](archive/plans/2026-09-16-open-rows-closed-detail.md), #2026). On
  Qwen3-14B-NVFP4 it cuts the batch drift 0.235 -> 0.021 mean |delta logprob|
  (2026-10-31 table): the activation quantize, not the batch shape, is most
  of the gap.
- **Two identical inits agree bit for bit**, so the numbers above are the batch
  effect and not run-to-run noise. Flipping `gemm.nvfp4_smallm` (key removed 2026-11-14) did not: the
  24-token prompt (M = 24) leaves the small-M kernel for the tile GEMM, and
  solo decode moves by one greedy token in 64.

The M=1 branch declines any weight that is not in the NVFP4 decode cache, and
the small-M gate is `M <= 32`, not `2..32`, so such a weight takes the W4A4
kernel even at batch 1. A 2 % scale error planted in that kernel shifted the
M=1 NLL by 0.028, which is how the overlap was found.

## Reproducing any of this

```
make build          # the image you measure; make dev is not it
nvidia-smi          # must show no compute processes, and check `docker ps` too
make verify-fast    # ~90 s, the gate
```

On WSL2 `nvidia-smi` alone does **not** tell you the card is free: a container
can hold it without appearing there. Check `docker ps` as well.

`imp-cli --bench` sizes the engine to the bench workload, not the served regime
(`imp-server` defaults to the model's full context); a production number comes
from `imp-cli --prompt` or a server request. Healthy-host check during a run:
about 2850 MHz SM, 13801 MHz memory, ~500 W; a depressed host reads 8-15 % low
(#526), and held VRAM (`nvidia-smi --query-gpu=memory.used` against the
~1.3-1.6 GiB WSLg baseline) is ruled out before that explanation; the 2026-05
prefill and KV-dtype comparison tables live in
[`archive/PERFORMANCE_2026_05.md`](archive/PERFORMANCE_2026_05.md) as a record.

To refresh the baseline after a change that intentionally moves performance:
`scripts/gen_perf_baseline.sh`, and say so in the PR. A baseline refreshed
without that sentence is indistinguishable from a regression that was papered
over.

## MoE host offload

Only relevant when a MoE model's experts do not fit in VRAM; both GGUF and
NVFP4 experts have a working host path. NVFP4 was refused at load in #1403;
the refusal was replaced by an implementation
(`src/exec/executor_forward_moe_nvfp4_host.cu`, doc corrected in #1670;
`LIMITATIONS.md:67 23.3 tok/s against 384.0 resident` carries the measurement, 23.3 tok/s against 384.0
resident); a placement the expert cache cannot hold at all is still refused,
that part of #1403 stands.

<!-- markdownlint-disable -->
| arm | decode |
|---|---|
| experts resident | 311.24 tok/s |
| all 48 layers host-resident, LRU cache | **withdrawn, #1669** |
| staging buffer only (no cache) | 6.63 tok/s |

[PROV: commit=1e4fad60 date=2026-08-11 hw=RTX5090 model=Qwen3-30B-A3B-Q4_K_M
       quant=Q4_K_M cuda=13.3 path=moe-host-offload
       cmd=`imp-cli --bench --set moe.force_host_experts=48 --bench-reps 3` n=5
       note=warm; a cold run of the same build reads 20.99 rather than 49.60]

#1669: the withdrawn row read four different figures across this file and
`ROADMAP.md` for one measurement; the checkpoint is not on this host to
re-run.

**Warm and cold differ by 2.4x on this path**: a figure from it must say
which it is. Cache capacity is the lever: `moe.expert_cache_budget_pct` moves
the same model 10.51 to 51.86 tok/s across 5 % to 50 %. Default is `0`
(automatic: free VRAM minus the allocator headroom and a state/KV floor) since
#2069; a flat 15 % default starved a 56 GiB host-resident model, a hand-set
45 % was needed to make it usable, and the automatic split now lands above
that. On a model that genuinely does not fit, the same VRAM is what the KV
pool wants.
