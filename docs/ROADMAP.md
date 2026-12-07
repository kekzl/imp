# Roadmap

Last reviewed: 2026-12-07

Single-author, single-GPU experiment: "roadmap" means current focus, not
schedule. Shipped work is in [`CHANGELOG.md`](../CHANGELOG.md), competitive
numbers in [`BENCHMARKS.md`](BENCHMARKS.md), limitations in
[`LIMITATIONS.md`](LIMITATIONS.md), closed rows in the [archive ledgers](#closed-rows-and-archive).

| House rule | |
|---|---|
| Scope | open rows only: a row that closes (CLOSED, DONE, FIXED, REFUTED, WONTFIX) moves verbatim to the newest `archive/ROADMAP_LEDGER_*.md` in the PR that closes it |
| Row form | fact + number + decision + next step + ref, one row each, a state cell <= 600 characters |
| Investigation | goes to `docs/plans/`, the PR body or `LIMITATIONS.md`, never into a table cell; a partial slice replaces the state cell, the old text moves to the archive ledger |
| Lifecycle | rows are never deleted: closed, corrected or superseded, then moved to the archive |
| Proposing | open an issue with label `roadmap`; a row moves Now -> closed only with its acceptance met |
| Citations | `scripts/check_doc_citations.py` needs `path:N anchor`: anchor on N = ok, moved = `DRIFT` (exit 0, `--fix`), gone or ambiguous = `DEAD`, bare basename on 2 files = `AMBIGUOUS` (passes), so cite the path; [history](archive/ROADMAP_LEDGER_2026_09_28.md#house-rule-history) |

## Direction

| | |
|---|---|
| Goal | fastest local engine for AI agent workloads on consumer Blackwell |
| Workload | 20k-100k+ tokens per session, context accumulates, streams run in parallel |
| Working regime | aggregate throughput at tens of concurrent streams; batch=1 is settled |
| Foundations (2026-05) | chunked-prefill FMHA + 256 MiB S-matrix, ctx ~4-6k to 32k+ (#453), multi-request decode batching (#454), StreamingLLM auto-enable on full KV (#455) |
| Serving ground (2026-08) | warm weight cache (#956), suspend-to-RAM (#954), request-order independence (#957), gemma-3 IMA fix (#959) |

## Standing position

| axis | state | measured | ref |
|---|---|---|---|
| GDN hybrid @32 vs vLLM | AHEAD. Qwen3.8-27B 1807.9 vs 1447.8 tok/s (+24.9%, vLLM 0.27.1), 1833.8 vs 1410.7 (+30.0%, 0.28.0), @8 573.0 vs 495.8 (+15.6%), @32 x 1082-token prompts 873.4 vs 497.8 (+75.5%), 3 trials each | 2026-09-02 | [`BENCHMARKS.md`](BENCHMARKS.md#imp-vs-vllm-at-concurrency) runs 1-4 |
| dense NVFP4 @32 vs vLLM | PARITY OR AHEAD. Qwen3-14B 38-token prompts 3948.9 vs 3817.6 (+3.4%, 2026-09-03); 982-token prompts +0.2/+1.0/-0.6% (was 0.75x before #1953) | 2026-09-08 | [`BENCHMARKS_PRE_V0.44.md`](archive/BENCHMARKS_PRE_V0.44.md) runs 8-10 |
| batch=1 | 99.5 tok/s spec-off (fused M=1 GDN kernel; `gdn.m1_fused` key removed 2026-11-14) vs the ~112 tok/s roofline (14.5 GB/token at 1628 GB/s resident), was 87.4 = 78% on 2026-08-27; past it only through the MTP verify | 2026-09-10 | `CHANGELOG.md` 0.39.0, [archive](archive/ROADMAP_LEDGER_2026_09_28.md#batch1) |
| raw-speed half of [`GOAL.md`](GOAL.md) | MET: batch=1 decode +13-48% vs llama.cpp on every hero, MoE prefill leads vLLM single-seq, cross-engine PPL parity measured | 2026-07-12 | [`PERF.md`](PERF.md), [`GOAL.md`](GOAL.md) |

Method: both engines on one client (`tools/analysis/vllm_conc_ab.sh`), 3 alternating trials, same checkpoint; PROV rows in [`BENCHMARKS.md`](BENCHMARKS.md#imp-vs-vllm-at-concurrency). Superseded rows: [archive](archive/ROADMAP_LEDGER_2026_09_28.md#standing-position-rows-superseded-2026-10-01).

## Now

| # | outcome | now -> target | size | ref |
|---|---|---|---|---|
| 136 | Qwen4-35B-A3B 60k-token prompts reach vLLM's TTFT | BLOCKED 2026-12-07, owner decision: the gap is dense vs QSA. vLLM selects 2048 tokens per row; imp attends densely by default (`src/core/config/attention.h:56 bool qsa = false`, #2059: QSA PPL 4.7558 vs dense 4.6978 at 4503 tokens). 58k tokens, RTX 5090 32 GB, both NVFP4 KV: TTFT 2796-2798 vs 2456-2466 ms, FA2 1121 of 2960 ms vs vLLM QSA ~365 ms. 4 streams x 60k: E2E p50 8.0 vs 10.7 s, TTFT p99 12.05 vs 9.19 s, ITL p99 234 vs 83 ms (fairness cap lifts chunks to 8192 rows). Lever: NVFP4 QSA kernel, opt-in | L | this row |

A new row takes the next free number (137), ranked by what an agent workload notices first.

## Next

No open row. Closed rows, 125-135 included, are in the [archive ledger](archive/ROADMAP_LEDGER_2026_12_02.md).

## Later

No open row.

## Backlog ledger

Items below roadmap size (bugs, debts, kernel leads), one row per `B-nn` ID: a new item takes the next free ID (B-185), its commit names it (`[BACKLOG-B-nn]`). Closed rows: [B-55 .. B-171](archive/ROADMAP_LEDGER_2026_12_02.md#backlog-ledger-closed-rows), [B-01 .. B-82](archive/audit/BACKLOG_2026_10_18.md). Full text of a shortened row: [history](archive/ROADMAP_LEDGER_2026_12_02.md#open-backlog-rows-full-text-on-2026-12-02).

| ID | item | state | ref |
|---|---|---|---|
| B-29b | Nemotron MTP keeps per-expert FP16 originals after the restack (2434 MiB computed) | BLOCKED: no Nemotron MTP checkpoint local | root `AUDIT.md` item 6 |
| B-29c | gemma-3 Q8_0 / Q6_K mode 1 keeps a per-weight FP16 copy beside the fused one | BLOCKED: no gemma-3 Q8_0 / Q6_K local | root `AUDIT.md` item 7 |
| B-29e | dense MXFP4 GGUF keeps a linear-scale copy (6.25 % of the FP4 bytes) | BLOCKED: no dense MXFP4 GGUF local; Qwen3.5-4B-mxfp4 is GDN (FP16 fallback, 8020 MiB), gpt-oss-20b is MoE | root `AUDIT.md` item 9 |
| B-33 | MaxL1 carveout on MoE NVFP4 decode GEMVs | BLOCKED: the KPAR path runs only at K/16 > 512, no local model reaches it | [`DISPATCH_CLEANUP.md`](archive/audit/DISPATCH_CLEANUP.md) "2026-10-17 C-017 / C-018", row `open` |
| B-179 | Tool-call admission: server says enforceable, engine declines, 200 with a prompt hint (unparseable tool schema, XML-unsafe names, duplicate forced name, strict set with a loose tool on XML); strict mode decided twice; `tool_choice` parsed at 8 + 5 sites; dead `gemma_native_tool_call` parameter; Anthropic unknown `tool_choice` runs as `auto` | DONE 2026-12-07: T-3 a-c + T-7 400 at admission (#3620), strict closed zero-arg tool `{}`; T-5 one `parse_tool_choice` (unknown string 400), T-6 `gemma_native_tool_call` gone from the forced path, T-4 the engine checks the gate against the server's envelope | [`AUDIT_DEBT_2026_12_07.md`](audit/AUDIT_DEBT_2026_12_07.md) T-3 .. T-7 |
| B-180 | Responses `reasoning.effort` never sets `reasoning_effort`; the server free-form `response_format` check drops `additionalProperties` schemas and `minProperties` | DONE 2026-12-07: Responses `reasoning.effort` sets `reasoning_effort` (snapped to the template list); the server forwards every json_schema, the engine's `schema_is_free_form_object` keeps closed `{}`, value schemas and `minProperties` on the schema FSM | `AUDIT_DEBT_2026_12_07.md` R-2, R-3 |
| B-181 | `tools/imp-server/handlers_chat_core.cpp` at the 800 code-LOC hard limit: move the 380-line non-streaming response builder out | DONE 2026-12-07 (#3618): builder in `handlers_chat_nonstream.cpp`, `handlers_chat_core.cpp` 800 -> 524 code LOC | `AUDIT_DEBT_2026_12_07.md` F-1c |
| B-182 | Qwen4 cross-op handshakes without a test: `residual_holds_input_`, `hc_write_defers_`, `MoeRunner::tail_rows_`, `defer_topk_to_resolve_` | PARTIAL 2026-12-07: H-4 `can_defer_topk` (`moe_defer_topk_decision.h`, 15 vetoes) and H-2 `can_defer_hc_write` (`hc_write_defer_decision.h`, 9 vetoes) are pure predicates with CPU tests; H-3 `tail_rows_` guarded (IMP_CHECK before each new tail and on the fused post path; Flash-Next host-expert decode with the guard: 5/5 requests, no abort); open H-1 `residual_holds_input_` | `AUDIT_DEBT_2026_12_07.md` H-1 .. H-4 |
| B-183 | Superseded kernels kept as fallbacks no local model reaches (unfused hc read, `ssm_conv_tile` row kernel, Mamba2 decode conv + SiLU, GDN gated-norm block form, `group_rmsnorm_reference`): log once, then fail loud or delete | PARTIAL 2026-12-07: each of the 5 fallbacks logs one WARN per model load (`LogOnce`, shape in the line); open: a GPU sweep over the local models, then fail loud or delete | `AUDIT_DEBT_2026_12_07.md` F-1, F-4 .. F-6, F-9 |
| B-184 | Copies: Qwen4-Exp MTP `hc_read_row` vs `executor_gated_residual.cpp`; `fp8_proj` cp.async vs cluster stage loop | PARTIAL 2026-12-07: F-2 done (MTP `hc_read_row` on the fused decode kernels, Flash-Next MTP A/B 5/5 texts and 456/588 accepted drafts identical); D-1 `fp8_proj` stage loop open (needs a SASS diff, low value) | `AUDIT_DEBT_2026_12_07.md` F-2, D-1 |

## Not gaps

Continuous batching, prefix caching, per-request LoRA, embeddings, the three API dialects, `/metrics`, suspend/resume, sampler surface.

## Closed rows and archive

| closed row or section | closed or moved | archive anchor | detail record |
|---|---|---|---|
| Next 100, 127, 133; Later: all 28 rows; Backlog: 92 closed rows, B-55 .. B-171 | 2026-12-02 | [ledger](archive/ROADMAP_LEDGER_2026_12_02.md) | PR numbers in each row |
| Now 16-24, 57, 58, 69, 70, 78, 81, 83, 86, 88, 90, 96, 104-106 (all) | 2026-10-15 | [Now](archive/ROADMAP_LEDGER_2026_10_15.md#now-23-rows) | PR numbers in each row |
| Next: 42 of 43 rows (all but 100) | 2026-10-15 | [Next](archive/ROADMAP_LEDGER_2026_10_15.md#next-42-rows) | PR numbers in each row |
| Later: 15 closed or refuted rows | 2026-10-15 | [Later](archive/ROADMAP_LEDGER_2026_10_15.md#later-15-rows) | PR numbers in each row |
| Open 1, 2, 4, 7, 13, 14, 15 | 2026-09-16 | [Closed](archive/ROADMAP_LEDGER_2026_09_28.md#closed) | [`archive/plans/2026-09-16-open-rows-closed-detail.md`](archive/plans/2026-09-16-open-rows-closed-detail.md) |
| Open 12 | 2026-09-16 | [Open rows closed before the move](archive/ROADMAP_LEDGER_2026_09_28.md#open-rows-closed-before-the-move) | `gemm_cublas` pricing in [`archive/plans/2026-09-04-lever-ledger-detail.md`](archive/plans/2026-09-04-lever-ledger-detail.md), closure evidence in the row |
| Open 3 | 2026-10-01 | [Open rows closed after the move](archive/ROADMAP_LEDGER_2026_09_28.md#open-rows-closed-after-the-move) | [`archive/plans/2026-08-28-sparse-decode-attention.md`](archive/plans/2026-08-28-sparse-decode-attention.md) |
| Open 5 | 2026-10-01 | [Open rows closed after the move](archive/ROADMAP_LEDGER_2026_09_28.md#open-rows-closed-after-the-move) | [`archive/plans/2026-10-01-recurrent-state-paging-measured.md`](archive/plans/2026-10-01-recurrent-state-paging-measured.md) |
| Open 6 | 2026-10-01 | [Open rows closed after the move](archive/ROADMAP_LEDGER_2026_09_28.md#open-rows-closed-after-the-move) | [`QUANTIZATION.md`](QUANTIZATION.md), #2359 |
| Open 8 | 2026-10-01 | [Open rows closed after the move](archive/ROADMAP_LEDGER_2026_09_28.md#open-rows-closed-after-the-move) | owner decision, [`LIMITATIONS.md`](LIMITATIONS.md#model-specific-blockers), #2359 |
| Open 9 | 2026-10-01 | [Open rows closed after the move](archive/ROADMAP_LEDGER_2026_09_28.md#open-rows-closed-after-the-move) | [`API_FEATURES.md`](API_FEATURES.md#video), #2363, #2370 |
| Open 10 | 2026-10-01 | [Open rows closed after the move](archive/ROADMAP_LEDGER_2026_09_28.md#open-rows-closed-after-the-move) | [`MODELS.md`](MODELS.md#vision), #2375 .. #2389 |
| Open 11 | 2026-10-01 | [Open rows closed after the move](archive/ROADMAP_LEDGER_2026_09_28.md#open-rows-closed-after-the-move) | owner decision, AUDIT B84, B36, #2359 |
| The 2026 bar | 2026-09-28 | [The 2026 bar](archive/ROADMAP_LEDGER_2026_09_28.md#the-2026-bar-assessed-2026-08-21) | same section |
| Lever ledger | 2026-09-28 | [Lever ledger](archive/ROADMAP_LEDGER_2026_09_28.md#lever-ledger) | [`archive/plans/2026-09-04-lever-ledger-detail.md`](archive/plans/2026-09-04-lever-ledger-detail.md) (serving and kernel rows, 08-25 .. 09-04) |
| Batch=1, MTP verify on a GDN hybrid | 2026-09-28 | [Batch=1](archive/ROADMAP_LEDGER_2026_09_28.md#batch1) | same section |
| MoE host offload | 2026-09-28 | [MoE host offload](archive/ROADMAP_LEDGER_2026_09_28.md#moe-host-offload) | same section |
| First-party NVFP4 quantizer | 2026-09-28 | [NVFP4 quantizer](archive/ROADMAP_LEDGER_2026_09_28.md#first-party-nvfp4-quantizer-experimental-calibration-ships) | same section |
| Closed competitive records | 2026-09-28 | [records](archive/ROADMAP_LEDGER_2026_09_28.md#closed-competitive-records) | same section |
| Known limitations | 2026-09-28 | [Known limitations](archive/ROADMAP_LEDGER_2026_09_28.md#known-limitations) | [`LIMITATIONS.md`](LIMITATIONS.md) |
| Investigated and shelved | 2026-09-28 | [shelved](archive/ROADMAP_LEDGER_2026_09_28.md#investigated-and-shelved) | same section |
| Citations rule history (#2231, #2185) | 2026-10-01 | [House rule history](archive/ROADMAP_LEDGER_2026_09_28.md#house-rule-history) | same section |
| Standing position (2026-09-04) table | 2026-10-01 | [Standing position rows superseded 2026-10-01](archive/ROADMAP_LEDGER_2026_09_28.md#standing-position-rows-superseded-2026-10-01) | same section |
| Everything moved out on 2026-08-31 | 2026-08-31 | - | [`archive/plans/2026-08-31-roadmap-ledger-detail.md`](archive/plans/2026-08-31-roadmap-ledger-detail.md) |

Archive moves keep text verbatim, relative links re-based with `../`.
