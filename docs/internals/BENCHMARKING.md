<!--
layer: L2
audience: kernel-devs
verified: 2026-12-05
commit: 83cc897b
-->

# Benchmarking methodology

The one-page contract for how imp performance is measured and gated. Numbers that do not follow this are not comparable. (Narrative gotchas: `CLAUDE.md`; this is the auditable summary.)

## Headline metric

- **Decode `tg128` (tokens/s)** is the headline and the A/B signal. Stable within a session.
- **Prefill `pp512`** is reported but **not** used for A/B on its own: it varies far more than decode across process starts, and by model. Measured on one quiet host, three fresh processes per arm: **0.6-1.2 %** on the cuBLAS-FP16 prefill model (Qwen3-8B Q8_0), **37.6 %** on a fully resident NVFP4 MoE model (Qwen3-Coder-30B-A3B). cuBLAS algo re-timing, long blamed for this, measured **3.50 %** on its own over nine process starts. Treat prefill regressions as warnings; resolve them with a paired, alternating A/B rather than more reps.
- **`--bench` times only graph-replay prefills** (#2525): warmup runs 3 prefills (FP8 KV calibrates, the shape arms, then captures), and every timed rep prints `pp rep N`. Qwen3-30B-A3B-NVFP4 pp512, 10 fresh processes: 25887.89..28483.46 tok/s (10.03 %) before, 31041.61..31624.79 (1.88 %) after.
  [PROV: commit=a109d3a7 (#2554) date=2026-10-03 hw=RTX5090 model=Qwen3-30B-A3B-NVFP4 quant=NVFP4 cuda=unknown path=prefill graph replay cmd=`imp-cli --bench` pp512 n=10 processes x 8 reps note=main vs fix, numbers from the #2554 commit body]
- **Eager prefill jitter is host-side** (#2538): with `runtime.prefill_graph=false` and `runtime.prefill_ffn_graph=false` (key removed 2026-11-14), kernel sums stay 16.3..17.4 ms per rep while slow reps (39..55 ms) spend 20.75..35.27 ms in 1253 `cudaLaunchKernel` calls (p50 4.5 us with work queued, 36.9 us on an empty queue) and 2.3..3.3x longer in host code between calls; a CPU spinner alongside cut reps > 30 ms from 13/40 to 5/40. FFN graphs (default) bound it: 17.52..19.86 ms, per-run spread 4.8..12.9 % over 6 x 8 reps.

## How to measure (every run)

1. **GPU must be free**: `docker ps -q | wc -l` == 0 and `nvidia-smi` shows no compute process. A busy GPU corrupts numbers and can OOM. (`make check-gpu`.)
2. **Warm the clocks**: the GPU downclocks at idle and the first ~1 s reads low. One discarded warmup run before the measured run (imp's built-in `Warmup…` is too few iterations to cover the 1 s ramp).
3. **Single session only**: compiler/cuBLAS autotuning makes cross-session and cross-day numbers unreliable. Only compare results captured **within one run**. Decode can read 8-15 % low for a whole day (host/driver state on the WSL2 box).
4. **Reps & isolation**: `CUBLAS_WORKSPACE_CONFIG=:4096:8`, ≥3 reps (A/B claims: 3+ trials), one model per process.
5. **No cooldown waits**: the GPU is water-cooled, idles ~30 °C, never throttles. A decode drop across a sweep is a real regression or stale baseline, never heat.
6. **Sample clocks during the run** to rule out a depressed host state: `nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw`. Healthy load ≈ 2850 MHz SM / 13801 MHz mem / ~500 W. Lower mem clock or power = depressed host state, not a regression.
7. **Check the process is VRAM-resident** before reading a large decode collapse as a code regression. At ~0 MiB free, WSL2/WDDM oversubscribes into host memory and keeps returning `cudaSuccess`; bandwidth falls off a cliff (~1530 GB/s resident vs ~237 GB/s spilled). That is #1103: gpt-oss-20b decoded at 14 % of its bench rate at server defaults (55 vs 391, numbers in the issue). the VRAM audit table printed at init shows the free-VRAM figure; a successful allocation is not evidence.

## Context-dependent changes need their own A/B

The gate measures `tg128` at **`pp512`**; a change whose effect depends on context length is invisible there **by construction**.

- #1270 shipped a split-count heuristic that gained +10.0% at 32k on Qwen3-8B-Q8_0, cost **−7.30% at 32k on Qwen3-30B-A3B-NVFP4**, and passed `verify-fast` at +0.33% because the boost is inactive at pp512.
- Reverted in #1271.

```bash
scripts/bench_longctx_ab.sh <A> <B> [ctx-list] [model-list]
```

A and B are docker images or build directories. Two rules it encodes:

- **Two models minimum.** Six context lengths on one checkpoint gave a clean monotone curve with sub-0.5% spreads and was still wrong. The default pair has deliberately different GQA shapes (`n_kv_heads` 8/`g` 4 vs 4/8); that is what caught #1270. Precision is not coverage.
- **Spec-OFF.** n-gram speculation puts **14-17%** spread on short-context points, enough to hide a 1% effect and to make a −11% median look real. The script passes `speculative.ngram=false`, matching the gate.

The script refuses to run on a busy GPU, alternates the arms so host drift hits both equally, and marks any delta smaller than the larger spread as `(within spread)` rather than reporting it as a result.

### Long-context arms: four ways to measure something else

Chasing "more context at good speed" on Qwen3.8-27B-NVFP4 produced four confident numbers before it produced a true one (2026-08-29). Full ledger: [`archive/plans/2026-08-29-qwen38-long-context-posture.md`](../archive/plans/2026-08-29-qwen38-long-context-posture.md).

| Pitfall | Rule | What it cost |
|---|---|---|
| KV dtype inherited, not stated | state `kv_cache.dtype` explicitly; `kv_cache.dtype=auto` resolves NVFP4 on Qwen3.5, FP8/FP16 elsewhere - the same `--kv-fp8` halves KV bytes on most families and doubles them there | an inherited pin read as a batch-size effect for a whole sweep |
| Short context can't show a KV-dtype difference | use long-context arms; per-step KV traffic is negligible at a few hundred prompt tokens | reported "costs nothing"; real cost 16 % on real prose (11 % on synthetic filler with a fixed sentence skeleton) |
| KV block counts depend on library-reserve state | compare only within one library-reserve state; since #2436 warmup re-sizes the pool, cold and cached Qwen3.8-27B both end at 4950 blocks (2026-10-31) | `--rm` (default: 3900 MiB until 2026-10-31, 1536 until 2026-12-01, then 896 native Linux and 1536 WSL2) vs a mounted `/home/imp/.cache/imp` (measured): Qwen3-8B-Q8_0 KV ceiling 5617 vs 6606 blocks, reserve 3900 vs 1033 MiB (#2357; the earlier "716 blocks, +4389 MiB" predates the WEIGHTS ledger fix #2355) |
| Speculation makes arms diverge, then compares texts | different KV precision gives different logits; the n-gram matcher drafts from the request's own emitted tokens | same reproducer: "NVFP4 +20 %" one session, "FP8 +13 %" another, `drafted=0` on the other arm each time |
| Non-bit-deterministic forward; spec off is not enough | force equal emitted-token counts: set `max_tokens` BELOW what the task needs so both arms cut off at the same number | 3 pairs on 2026-08-30 compared counts that merely happened to match; the mismatched pair read the opposite sign; forced-length repeat: FP8 13.5 % ahead, 0.3 % spread per arm (#1817 later removed the gap itself) |
| Wrong config file loaded silently (a dev build with the repo as its working directory reads `./imp.conf`; a release image does not) | record which config file was loaded, not just the flags; imp logs `imp.conf loaded from <path>` - keep that line in the record | a stray gitignored `imp.conf` made both arms of two profiling runs the same arm: identical kernel lists to within 3 ms/row |

## The gate

- Canonical baseline: **`tests/perf_baseline.json`**, thresholds **8 % decode / 8 % prefill** and **10 % peak VRAM**. One file, **two scripts that are not interchangeable** (#1625):

| | `scripts/verify.sh` | `scripts/bench_gate.sh` |
|---|---|---|
| driven by | `make verify`, `make verify-fast`, the pre-push hook | by hand only (its caller, the dormant CI `Test` job, was removed 2026-11-25) |
| trials | 3 independent processes, median | 1 process, 3 internal reps |
| VRAM gate | yes | no |
| speculation | off | off since #1625; **was on**, so it measured a quantity the pin does not describe |

Both pass `--set speculative.ngram=false` now, which `tests/perf_baseline.json` states in its own `methodology` field.

- Until #1625 only `verify.sh` did, while the two were documented as one gate.
- A decode delta worse than -8 % **fails**; a prefill delta worse than -8 % warns (cuBLAS variance).
- Inkling-2-Mini runs its own forward (B-111) and has its own row, `.extra_models["Inkling-2-Mini"]`: `make verify-inkling` runs `scripts/inkling_perf.sh` after the serve smoke (the gate bench plus the row's `set` flags, 3 processes, median) at the row's own `thresholds`, 5 % decode and prefill (run medians 400.65-411.33 tok/s, spread 2.7 %; at 8 % a stored tg128 x 1.10 passed in 2 of 4 runs), other models keep the top-level 8 %. `verify.sh` does not read the row.
  [PROV: commit=63ebac13 (re-pin), 8cbf382b (#3377) date=2026-11-27 hw=RTX5090 model=Inkling-2-Mini quant=vendor NVFP4/MXFP8 experts, BF16 rest cuda=unknown path=lookahead on, runtime.deterministic cmd=`make verify-inkling` (`scripts/inkling_perf.sh`) n=3 processes per run note=`.extra_models["Inkling-2-Mini"]._note` in `tests/perf_baseline.json`, #3377 commit body]
- `make verify-fast` reaches the row only through its last leg (B-142, `scripts/inkling_leg.sh`): `make verify-inkling` when the diff touches Inkling, KV, BlockPool, scheduler or `src/memory/` paths, 42 s on 2026-11-27; else a `SKIP Inkling leg` line. `IMP_VERIFY_INKLING=1` forces it.

| Rule | Detail |
|---|---|
| When it runs | the pre-push hook runs the perf gate only when the diff can move it: `src/{compute,exec,quant,runtime,model}/`, any `.cu`/`.cuh`, the build definition, or a baseline file - else it keeps the correctness half (tests, peak VRAM, graphs ON/OFF, degeneration smoke) and skips the three benched processes, half the wall clock (36 s -> 18 s). `scripts/check-release.sh` always runs everything. Of the 40 commits between v0.24.0 and v0.25.0, 13 touch a measured path and 27 do not |
| Why 8 % and not 3 % | the threshold must sit above this host's own movement or it reports the box instead of the diff: within one session three independent processes agree to 0.16 %, but between sessions the same tree moves ~3.6 % with nothing changed ([`../PERF.md`](../PERF.md), with PROV); ordinary desktop use costs a few percent more, a depressed-host day 8-15 %. The old 3 % sat below all of that and failed on docs-only changes. Still catches the split-K mutation M29 (-36 %, a 4.5x margin). A red gate alone is never proof; the proof is a paired A/B against `main` |
| Paired arm: `make verify-ab` | `scripts/verify_ab.sh`, `AUDIT_ARCH_2026` H-3. The single-arm gate compares one tree against a pin measured weeks earlier, and this host moves 4-6 % between sessions (its only catches: -36 % and a miss at -7.3 % shipped/+0.33 %). Builds `origin/main` into `imp:ab-<sha>` once per sha (`scripts/ab_base_image.sh`), runs the gate bench in alternating pairs (A B, B A, A B) against `imp:test` so drift hits both arms equally; verdict is the mean paired decode delta against `thresholds.paired_decode_regression_pct`, every pair printed. Runs after `verify-fast` in the pre-push hook (`IMP_SKIP_AB=1` skips). Not a substitute for the context-dependent A/B above: measures only the pin's shape (Qwen3-8B Q8_0, pp512/tg128, chunk 0) |
| Peak VRAM gate | `scripts/verify.sh`, both `verify` and `verify-fast`: a short bench run (`own_peak=` from the VRAM audit table) vs the pinned `metrics.memory_mb.own_peak_mb` against `thresholds.vram_increase_pct`. Gates `own_peak` (this process's allocations since engine init), not device `peak_used` (also carries the CUDA primary context and any neighbour process); `own_peak` is byte-identical across repeat runs. Skip with `IMP_VERIFY_SKIP_VRAM=1` |
| Intentional perf moves | refresh with `scripts/gen_perf_baseline.sh` (cold-median: 5 trials, median per metric, re-pins `own_peak_mb` in the same run) and say so in the PR; a VRAM-moving change needs the same refresh |

## Serving KPIs

The single-stream numbers above do not describe a server under load.
`tools/analysis/serving_kpi.py` measures the serving set per concurrency
level: closed loop (C workers, each sends its next request when its previous
one finished), unique prompts per request (the prefix cache stays cold unless
that is the point, `--prompt-tokens` adds filler), one warmup wave at the
largest level first (graph captures and the clock ramp), `--max-tokens 300`
and `temperature 0` by default, `--ignore-eos` for equal token counts across
arms.

| KPI | definition | source |
|---|---|---|
| TTFT | first content delta minus request send, per request | client |
| TPOT | (last token - first token) / (output tokens - 1), per request | client |
| ITL | gap between consecutive token deltas, pooled over every token of every request; p90 and max reported beside the trio | client |
| E2E, normalized latency | request wall; E2E / output tokens | client |
| req/s, output / input / total tok/s | over the level's wall | client |
| goodput | requests with TTFT <= `--slo-ttft-ms` AND TPOT <= `--slo-tpot-ms` (defaults 500 and 50), as req/s and tok/s; attainment = their share of finished requests | client |
| queue wait | `imp_queue_time_seconds` delta across the level, quantiles interpolated like `histogram_quantile` | `/metrics` |
| rows per step, active sequences | `imp_decode_batch_rows_total / imp_decode_batch_steps_total` delta; `imp_decode_batch_last_rows` sampled four times a second | `/metrics` |
| KV utilization | `imp_kv_blocks_live / imp_kv_blocks_total`, sampled | `/metrics` |
| prefix-cache hit rate | `imp_tokens_cached_total / imp_tokens_prompt_total` delta | `/metrics` |
| speculative acceptance | `imp_spec_accepted_total / imp_spec_drafted_total` delta | `/metrics` |
| preemption | deltas of `imp_kv_pressure_rejections_total`, `imp_streaming_kv_auto_enables_total`, `imp_prefix_cache_evictions_total` | `/metrics` |
| energy | `nvidia-smi power.draw` integrated over the level: mean W and J per 1k output tokens; the mean SM clock beside it is the host-health check of rule 6 | host |

Percentiles are p50 / p95 / p99 with linear interpolation; no latency is reported as a mean.

- The rules above (free GPU, one server per arm, clocks sampled) apply unchanged.
- The level's wall includes the closed loop's tail, so keep `--requests-per-level` at least twice the concurrency (the default).
- Not reported: tok/s per GPU and cost per token, imp targets one card.
- The published table is in [`../PERF.md`](../PERF.md) ("Serving KPIs").
- `--process-workers`: one OS process per stream instead of a thread, so C streams do not stamp tokens through one GIL; the published table used threads. Unit test of the ITL math: `tests/api/test_serving_kpi_itl.py`.

```
python3 tools/analysis/serving_kpi.py --url http://127.0.0.1:8080 --levels 1,8,32 \
    --max-tokens 300 --md-out kpi.md --json kpi.json
```

### `make bench-serve` (#2202)

Wraps `serving_kpi.py` (extended with `--seed`, `--brief`; not a second client) so the sweep
runs from one command with the server in Docker.

```
make bench-serve MODEL=Qwen3-8B-Q8_0.gguf CONC="1 8 32" [PROMPT_LEN=128 OUT_LEN=128 N=64]
make bench-serve-mock                      # same harness vs tests/api/mock_server.py, no GPU
```

| Step | Detail |
|---|---|
| server | `imp-server --host 0.0.0.0 --model /models/$MODEL` in the `make` image (`$(DOCKER_IMG)`), GPU under `scripts/gpu_lock.sh`; removed on exit |
| ready | polls `/ready` until 200 (`READY_TIMEOUT_S`, default 300) |
| client | `serving_kpi.py` in `python:3.12-slim` (`--network host`), streaming, `--ignore-eos` (equal token counts), `--seed 0` (prompt set identical across runs), warmup wave at the largest level |
| output | `results/bench_serve_<sha>_<model>.json` (full `serving_kpi.py` JSON; `-dirty` suffix on a dirty tree) and a table |
| table | per concurrency: TTFT, ITL, E2E p50 / p99, output tok/s, req/s, errors |
| exit | 1 if any request errored |

Env: `PORT` (8093), `SEED` (0), `SERVER_ARGS` (extra `imp-server` flags), `KPI_ARGS` (extra `serving_kpi.py` flags), `IMG`.

- Agreement at c=1 (`scripts/accept_2202.sh`, GPU, tolerance 10 %): bench-serve decode rate (1000 / TPOT p50) against `imp-cli --bench --json` `decode_tps`, Qwen3-8B-Q8_0, prompt 512, 128 tokens, `speculative.ngram=false` on both.
- `imp-bench e2e` is not the reference: synthetic 256-dim model, no `--model`.
- The mock server writes each SSE body in one flush: its TTFT/ITL/tok/s are plumbing values, not latency.
- Unit test of the metric math: `tests/api/test_bench_serve.py`.

## Cold start

`scripts/bench_cold_start.sh` starts the imp-server container N times (`--repeats`, default 3) and prints per run, in ms:

| column | from | to |
|---|---|---|
| `run_ms` | host before `docker run` | container `State.StartedAt` |
| `to_load_ms` | `State.StartedAt` | first `Loading model:` log line (`docker logs --timestamps`) |
| `load_ms` | `Loading model:` | `/health` reports `model_loaded:true` (50 ms poll) |
| `ttft_ms` | ready | first `max_tokens=1` response returned |
| `total_ms` | host before `docker run` | first token |

- Header: image, image id, OCI revision label, repo commit; last row is the per-column median.
- The page cache is never dropped (needs root): run 1 is the coldest, the `cache` column is `fincore`'s resident share of the model files or `unknown`.
- stdout is block-buffered until the listen banner; the `Loading model:` line is released with the first engine log line, so `to_load_ms` can read late by that gap.
- `--dry-run` prints the commands; `--mock` runs `tests/api/mock_server.py` in `python:3.12-slim` on CPU to check the plumbing.

```
IMP_TEST_IMG=imp:test IMP_CS_MODEL=Qwen3.8-Flash-Next-NVFP4 bash scripts/bench_cold_start.sh --repeats 3
```

## Profiling builds

- Use the `relwithdebinfo` preset (Release optimizer + `-lineinfo`) for Nsight.
- nsys with CUDA Graphs ON hides captured kernels; profile with `--no-cuda-graphs` to see the true decode kernel mix.
