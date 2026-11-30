# Audit records

Everything here is a record: append-only, lint-exempt (`docs/audit/` prefix),
and true of the day it names. A number in a dated report is not maintained,
so re-verify before acting on it. The running findings log is the root
[`AUDIT.md`](../../AUDIT.md); verdicts on levers are
[`../ROADMAP.md`](../ROADMAP.md).

**Read [`SETTLED.md`](SETTLED.md) before forming an audit hypothesis, not while
verifying one.** The 2026-07-29 architecture audit spent most of its budget
refuting its own hypotheses; that file is the list nobody needs to re-chase.

Closed dated reports move to [`../archive/audit/`](../archive/audit/)
([index](../archive/README.md#plans-and-audit-records-moved-2026-11-15)).

| file | kind | last commit | read it when |
|---|---|---|---|
| [SETTLED.md](SETTLED.md) | live index of settled questions | 2026-09-08 | before generating any audit hypothesis |
| [AUDIT_FILESIZE.md](AUDIT_FILESIZE.md) | live, one dated section per run | 2026-07-30 | an `[allow]` entry in `tools/filesize_thresholds.toml` needs its reason, or the `File size` gate is red |
| [MUTATION_BASELINE.md](MUTATION_BASELINE.md) | live baseline, harness `tools/mutation/run.py` | 2026-09-02 | judging whether a suite catches its own mutants |
| [DEBT_LEDGER_2026_08_21.md](DEBT_LEDGER_2026_08_21.md) | dated ledger, items marked OPEN / CLOSED in place | 2026-08-21 | picking debt work. Every OPEN item carries a `path:line` verified on 2026-08-21 and a command that would prove it closed: run the command, do not trust the line number |
| [AUDIT_QWEN38_NVFP4.md](AUDIT_QWEN38_NVFP4.md) | record, dispatch "harden Qwen3.8-27B-NVFP4-vllm" 2026-09-09: regression floor, per-phase reproductions and refutations (P1-P7), open gaps | 2026-09-09 | a Qwen3.8 / hybrid-restore / think-budget / determinism claim needs its source |
| [AUDIT_ARCH_2026_07_29.md](AUDIT_ARCH_2026_07_29.md) | record, one-day read-only audit at `5474b6c2` (v0.20.2), no GPU job | 2026-08-24 | structural history. The maintained structure docs are `docs/internals/ARCHITECTURE.md` and `docs/internals/MEMORY.md` |
| [AUDIT_ARCH_2026_11_24.md](AUDIT_ARCH_2026_11_24.md) | record, one-day read-only audit at `41225f0b`, no build, no GPU job: 40 findings on 3 axes (control plane, data plane, cross-cutting), each with status and first slice; backlog rows B-98 .. B-128 | 2026-11-24 | picking structural work, or before a port touches request teardown, graph invalidation, the dense GEMM ladder or Inkling |
| [AUDIT_SURFACES_2026_11_30.md](AUDIT_SURFACES_2026_11_30.md) | record, read-only audit of HTTP API security, `tools/imp-quantize`, `src/vision`: 46 findings, 4 high, refuted lists; backlog rows B-147 .. B-161 with status | 2026-11-30 | before a sweep of those areas, or a server / quantize / vision hardening change |
| [AUDIT_UNCOVERED_2026_11_30.md](AUDIT_UNCOVERED_2026_11_30.md) | record, read-only audit of web UI import, `tokenizer_regex`, OTLP `traceparent`, imp-cli, `tools/eval`: 25 findings, 0 high; backlog rows B-162 .. B-168 with status | 2026-11-30 | before a sweep of those areas |
| [CI_PIPELINE_ANALYSIS_2026_11_27.md](CI_PIPELINE_ANALYSIS_2026_11_27.md) | record, GitHub Actions analysis (job graph, step timings, cache budget), measures M1-M12 / S1-S4, status after #3375; backlog row B-145 | 2026-11-28 | changing `.github/workflows/` or judging CI wall time |
| [ARCHMAP.md](ARCHMAP.md) | record, code-derived ownership and hot-path map (2026-06-24) | 2026-08-02 | you want the ownership/lifetime slice rather than the narrative |
| [VLLM_GAP_2026_11_02.md](VLLM_GAP_2026_11_02.md) | record, imp vs vLLM 0.31.0 on 7 SafeTensors heroes (tg128, TTFT, pp512-pp15000, conc 4/16, VRAM, n=3) + nsys decode-step classes at 16 streams | 2026-11-02 | picking the next perf lever against vLLM (MoE batched decode leads the list) |
| [PPL_PARITY_VLLM_2026_11_03.md](PPL_PARITY_VLLM_2026_11_03.md) | record, release bar 1 vs vLLM 0.31.0: PPL on identical ids, 4 SafeTensors checkpoints, vLLM start-to-start band, per-row NLL | 2026-11-03 | judging a PPL change against vLLM, or why Gemma-4 reads below vLLM |
| [qwen38_c32_serving_vram_2026_11_04/](https://github.com/kekzl/imp/tree/d53d594b/docs/audit/qwen38_c32_serving_vram_2026_11_04) | record, Qwen3.8-27B-NVFP4 default server c32 VRAM growth per phase: `breakdown.txt` (slots, spares, KV, MTP workspace, WDDM step), nsys/CUPTI windows, interposer, nvidia-smi vs `cudaMemGetInfo`, `wddm_memgetinfo_probe.cu` output | 2026-11-04 | an `imp_vram_own_bytes` jump has no allocation behind it, or a peak-VRAM A/B crosses ~24.5 GB |
| [qwen38_mtp_workspace_plan_2026_11_04/](https://github.com/kekzl/imp/tree/d53d594b/docs/audit/qwen38_mtp_workspace_plan_2026_11_04) | record, MTP draft workspace as a plan row: `breakdown.txt` (plan KV blocks, boot vs `init_complete`, audit residuals, c32 growth, main vs branch), `ab_summary.txt` (c1/c4/c32 tok/s, 3 pairs) | 2026-11-04 | the MTP head workspace changes size, or a VRAM audit shows memory after `init_complete` again |
| [fp8_lm_head_stream_2026_11_04/](https://github.com/kekzl/imp/tree/d53d594b/docs/audit/fp8_lm_head_stream_2026_11_04) | record, FP8 LM head streamed through a cp.async ring: `summary.txt` (isolated us, ncu dram %, imp-cli and server A/B), read-shape probe, refuted row-sequential sweep, verify-fast, degen + greedy byte A/B | 2026-11-04 | an FP8 head or another `mma.sync` GEMV reads below ~1650 GB/s, or a fragment-load kernel is tuned by warps |
| [qwen38_mtp_head_pass_one_h2d_2026_11_04/](https://github.com/kekzl/imp/tree/d53d594b/docs/audit/qwen38_mtp_head_pass_one_h2d_2026_11_04) | record, batched MTP head pass tables in one pinned H2D: `nsys_head_pass.txt` (per-pass wall, GPU busy / idle, API calls, idle gaps by kernel), `step_price.txt`, overlap + concurrent A/B (3 pairs), identity, gates | 2026-11-04 | the head pass gets a captured graph, or its feed launches change |
| [qwen38_mtp_head_pass_graph_2026_11_04/](https://github.com/kekzl/imp/tree/d53d594b/docs/audit/qwen38_mtp_head_pass_graph_2026_11_04) | record, batched MTP head pass replayed as a CUDA graph: `nsys_head_pass.txt` (main / pinned D2H / graph, host window, GPU idle, gaps by kernel), `step_price.txt`, overlap + concurrent A/B (3 pairs), identity with a main-vs-main control, `graph_log.txt`, gates | 2026-11-04 | the table upload moves into the graph, or the pass's kernels change |
| [PERF_LOG.md](PERF_LOG.md) | append-only log, agentic server hardening | 2026-08-11 | tracing when a serving behaviour changed |
| [docs-rewrite/](docs-rewrite/) | audit trail of the doc-layer rewrite | 2026-08-13/14 | the layer system's own evidence: [`PURGE_LOG`](docs-rewrite/PURGE_LOG.md) (every removed claim with a reason), [`OPEN_QUESTIONS`](docs-rewrite/OPEN_QUESTIONS.md) (closed 2026-09-04), [`TARGET_STRUCTURE`](docs-rewrite/TARGET_STRUCTURE.md), [`DOCS_INVENTORY`](docs-rewrite/DOCS_INVENTORY.md), [`DISPATCH_DOCS_V3`](docs-rewrite/DISPATCH_DOCS_V3.md). [`STALE.md`](docs-rewrite/STALE.md) is written only by `scripts/docs_lint.py --write-stale`; hooks and CI leave it untouched. `DOC_INVENTORY`, `CLAIM_VERIFICATION`, `ONBOARDING_RUN`, `AGENT_EVAL` removed 2026-09-13: `git show 5b5b6486:docs/audit/docs-rewrite/<file>.md` |
| [gemma4_attn_routing_2026_07_16/](gemma4_attn_routing_2026_07_16/) | record, FA2 coverage scout (read-only, no kernel launches): `PERF_LOG.md`, cited from source; `AUDIT.md` and `BUILD_LOG.md` removed 2026-09-13 | 2026-07-16 | the dispatch history behind `docs/internals/ATTENTION_DISPATCH.md` |
| `arch_2026_07_29_evidence/` | removed 2026-09-13: 41 raw censuses behind `AUDIT_ARCH_2026_07_29.md` | 2026-08-03 | a number in that audit needs its source: `git show 5b5b6486:docs/audit/arch_2026_07_29_evidence/<file>` |
| [decisions/](decisions/) | ADRs, both Accepted (2026-05-08): [0001](decisions/0001-reference-harness-pure-cpp.md), [0002](decisions/0002-header-size-cap.md) | 2026-05-08 | a decision needs its written rationale |
