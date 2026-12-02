# Roadmap

Last reviewed: 2026-12-02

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

No open row. A new row takes the next free number (134), ranked by what an agent workload notices first.

## Next

Proposals of 2026-11-21, none measured. Rows cited by number (46, 49, 101) are in the [archive ledger](archive/ROADMAP_LEDGER_2026_12_02.md).

| # | outcome | now -> target | size | ref |
|---|---|---|---|---|
| 125 | sampled constrained turns and budgeted think blocks get speculation | OPEN, proposed 2026-11-21, unmeasured: greedy constrained rows speculate since row 46 (mask-checked argmax); refused today: a sampled request with `json_schema` / `grammar` / `regex_pattern` / tool constraint, and every token inside the think block at the default `think_budget=0.5`. Size of the prize on one stream: Qwen3.8-27B-NVFP4-QAD 70.1 / 76.9 tok/s without MTP vs 222.3 / 232.1 with (800 tokens, greedy, unconstrained). First step: share of tokens of a real agent session decoded under either refusal | M | `src/runtime/engine_spec_ngram.cpp:183 spec_constrained_refused_`, `src/runtime/engine_spec_ngram.cpp:194 think_budget_in_block`, row 46, no issue |
| 126 | a restart, swap or idle unload keeps the prefix cache | OPEN, proposed 2026-11-21, unmeasured: KV blocks plus recurrent (GDN) snapshots of cached prefixes written to NVMe and restored on the next load of the same checkpoint; today both live in the process (host spill tier is pinned RAM). Acceptance: a 20k-token turn resent after a restart reports `cached_tokens` > 0 and answers like the unrestarted server | L | `src/runtime/engine.cpp:132 not persisted`, `src/memory/kv_cache_manager_spill.cpp:1 Host spill tier`, no issue |
| 128 | an MTP verify accepts more tokens through candidate paths | OPEN, proposed 2026-11-21, unmeasured: top-k candidates per draft position, the verify keeps the longest accepted path (row 49 names it as the next prose lever). Today Qwen3.8-27B-NVFP4-QAD accepts 55.4 % of drafts, 3.61 tok/verify. Risk: every extra row is bandwidth, 16-row verifies cost 1.65x a decode step (row 49) | L | `src/core/config/speculative.h:103 mtp_batch_verify_k_streak`, row 49, no issue |
| 129 | requests with different LoRA adapters share one batch | OPEN, proposed 2026-11-21, unmeasured: the adapter is engine-global today, a request naming another one waits for in-flight requests and is never batched with them. Acceptance: two adapters at 8 streams each within 10 % of one adapter at 16 | L | `docs/CONFIG.md:229 LoRA adapters (hot-swap)`, no issue |
| 130 | `imp-quantize --calib` is fed the workload | OPEN, proposed 2026-11-21, unmeasured: calibration statistics from agent transcripts (tool calls, JSON) instead of prose. #3190 showed JSON reacting far harder to a numerics change than prose (up to 12.18 nats at the first differing token). Acceptance: PPL on held-out agent transcripts at least 1 % below the prose-calibrated export, prose PPL within 0.5 % | S | `tools/imp-quantize/usage.cpp:26 --calib FILE`, no issue |
| 131 | pure NVFP4 exports close more of the BF16 gap by block reconstruction | OPEN, proposed 2026-11-21, unmeasured: learned rounding per block against the BF16 block output; row 101 closed the training-free levers (GPTQ, GPTAQ, rotation refuted) and names this as what is left for pure NVFP4. Gap today: Qwen3-14B +7.7 %, Qwen3.8-27B +3.7 % against BF16. Needs an optimizer in C++/CUDA | L | `docs/QUANTIZATION.md:217 9.1961`, row 101, no issue |
| 132 | `--fp8-budget` also ranks GDN projections and MoE experts | OPEN, proposed 2026-11-21, unmeasured: the mixed NVFP4 + FP8 export of row 101 picks among dense q/k/v, o, gate/up, down only; nvidia/Qwen3.8-27B-NVFP4-QAD keeps 30 GDN projections in FP8 (PPL 4.5326 vs 4.6018 all-NVFP4, decode 93.11 vs 97.65 tok/s). Acceptance: a Qwen3.8-27B export at QAD's byte budget within 0.5 % of its PPL | M | `tools/imp-quantize/fp8_keep.h:22 fp8_unit_of`, row 101, no issue |

## Later

No open row.

## Backlog ledger

Items below roadmap size (bugs, debts, kernel leads), one row per `B-nn` ID: a new item takes the next free ID (B-170), its commit names it (`[BACKLOG-B-nn]`). Closed rows: [B-55 .. B-169](archive/ROADMAP_LEDGER_2026_12_02.md#backlog-ledger-closed-rows), [B-01 .. B-82](archive/audit/BACKLOG_2026_10_18.md). Full text of a shortened row: [history](archive/ROADMAP_LEDGER_2026_12_02.md#open-backlog-rows-full-text-on-2026-12-02).

| ID | item | state | ref |
|---|---|---|---|
| B-29b | Nemotron MTP keeps per-expert FP16 originals after the restack (2434 MiB computed) | BLOCKED: no Nemotron MTP checkpoint local | root `AUDIT.md` item 6 |
| B-29c | gemma-3 Q8_0 / Q6_K mode 1 keeps a per-weight FP16 copy beside the fused one | BLOCKED: no gemma-3 Q8_0 / Q6_K local | root `AUDIT.md` item 7 |
| B-29e | dense MXFP4 GGUF keeps a linear-scale copy (6.25 % of the FP4 bytes) | BLOCKED: no dense MXFP4 GGUF local; Qwen3.5-4B-mxfp4 is GDN (FP16 fallback, 8020 MiB), gpt-oss-20b is MoE | root `AUDIT.md` item 9 |
| B-33 | MaxL1 carveout on MoE NVFP4 decode GEMVs | BLOCKED: the KPAR path runs only at K/16 > 512, no local model reaches it | [`DISPATCH_CLEANUP.md`](archive/audit/DISPATCH_CLEANUP.md) "2026-10-17 C-017 / C-018", row `open` |
| B-60 | Qwen3.8-Flash-Next tier-served decode: the PCIe gather is the largest per-token block | OPEN: 60.71 -> 63.92 tok/s after the miss gather moved beside the hit GEMVs (2026-11-28); next-layer prefetch (-18.3 %) and more VRAM for the cache REFUTED. Next: the tier arena starts empty (`acquire_filled` with a no-op fill, `src/exec/expert_cache_device_tier.cpp`), a 6 x 400-token run reads 58.75 GiB from the checkpoint into its 60.01 GiB: fill it in the background at load | [`audit/PERF_LOG.md`](audit/PERF_LOG.md) 2026-11-18, #3170 |
| B-101 | Request teardown was 11 hand-synced sequences, 4 skipped `spec_suffix_idx_.erase` | GPU run open: DONE 2026-11-25 on the CPU lane, one list of 7 id-keyed tables (`runtime/request_tables.h`) behind `Engine::cancel_request`; open: a GPU cancel run | `tests/test_request_tables.cpp`, [`audit/AUDIT_ARCH_2026_11_24.md`](audit/AUDIT_ARCH_2026_11_24.md) C-4 |
| B-102 | Server cancel freed KV and slot while `step_async_graph_resume` still ran for the request | GPU run open: DONE 2026-11-25 on the CPU lane, `Engine::cancel_request` collects all 3 lanes before KV and slot go, waits at most 128 burst steps; open: a GPU cancel run | `tests/test_request_tables.cpp`, [`audit/AUDIT_ARCH_2026_11_24.md`](audit/AUDIT_ARCH_2026_11_24.md) C-5 |
| B-103 | Lens, SAE, LoRA, control vector and phrase ban were silent no-ops on Inkling | GPU run open: DONE 2026-11-25 on the CPU lane, `EngineCapabilities` (`src/runtime/engine_capabilities.h`, 6 features), 400 `unsupported_feature` in every dialect; open: GPU runs | [`audit/AUDIT_ARCH_2026_11_24.md`](audit/AUDIT_ARCH_2026_11_24.md) C-6 |
| B-106 | Discarded `stream_.create` / `resize_workspace` failures left half-initialised objects | GPU load open: FIXED 2026-11-26 on the CPU lane (`grow_keeping_old` in `src/exec/workspace.h`, `tests/test_engine_stream_open.cpp`, mutants red); kept by design: `(void)executor.allocate_nvfp4_dequant_workspace()` | [`audit/AUDIT_ARCH_2026_11_24.md`](audit/AUDIT_ARCH_2026_11_24.md) C-11 |
| B-108 | Void GEMM wrappers logged and returned with the output unwritten | GPU acceptance open for the Inkling slice: FIXED 2026-11-26, 31 exits throw (#3288), 5 Inkling guards throw, 19 designed fallbacks warn via `IMP_FALLBACK_WARN` + `imp_fallback_total{site}`, gate `tools/check_silent_void_returns.py`; 27 of the 31 converted exits have no test | [`audit/AUDIT_ARCH_2026_11_24.md`](audit/AUDIT_ARCH_2026_11_24.md) D-1 |
| B-109 | The dense GEMM ladder has no decision model and no route-level test | PARTIAL 2026-11-27: route record done (`DensePath`, 52 exits in the `Resolved dense GEMM` line). Left: a pure `dense_gemm_decision.h` beside `moe_prefill_decision.h` and a test that it predicts the recorded exit | [`audit/AUDIT_ARCH_2026_11_24.md`](audit/AUDIT_ARCH_2026_11_24.md) D-2 |
| B-110 | StoragePlan is not the tier truth: tiers re-inferred from pointer-keyed maps | PARTIAL 2026-11-27 slice 3: Phase 4 takes tiers and payload from `WeightHandle::entries` (`src/exec/weight_tier_entries.h`), `infer_tier_from_wcache` gone, tier / payload lookups in `register_tensor` 15 -> 0. Left (design call): the 7 source-keyed maps stay keyed by the source pointer, Phases 0-3 build them before any handle exists | [`audit/AUDIT_ARCH_2026_11_24.md`](audit/AUDIT_ARCH_2026_11_24.md) D-3 |
| B-112 | LM-head route was decided in 4 places | GPU runs open: DONE 2026-11-25 on the CPU lane, one pure `lm_head_route(facts, use)` (`src/exec/lm_head_route.h`, 5 routes x 3 uses) | `tests/test_lm_head_route.cpp`, [`audit/AUDIT_ARCH_2026_11_24.md`](audit/AUDIT_ARCH_2026_11_24.md) D-5 |
| B-120 | Architecture lists outside ModelProfile | GPU load per family open: DONE 2026-11-25 on the CPU lane, 3 hand lists are columns of `kArchRegistry` (`src/model/model.cpp`). Left: the 4-arch multimodal strip in `weight_map.cpp`, `default_family_for_arch`, 5 KV / sparse default lists in `model.cpp` | [`audit/AUDIT_ARCH_2026_11_24.md`](audit/AUDIT_ARCH_2026_11_24.md) D-15 |
| B-137 | Dense weights an NVFP4 checkpoint leaves unquantized run `gemv_fp16_kernel` (`uncached_fallback`): Gemma-4-26B-A4B 47.90 % of decode kernel time, Nemotron-3-Nano-30B 9.05 % | OPEN: Gemma-4-26B-A4B q/k/v on I8B32 shipped (#3442, tg128 256.6 -> 269.2 tok/s). Left: gemma-4-E4B, Nemotron-3-Nano attention and the Gemma-4 FFN on I8B32; a W8A16 prefill GEMM reading I8B32 in place (untested) | `src/compute/dispatch_paths.cpp`, `src/compute/dispatch_record.h`, `src/exec/fp8_decode_sidecar.h` |
| B-145 | CI: the `Build` wall effect of #3375 (M1-M10, S4) is measured on 3 PR / 4 push runs only; PR `Build` end_rel before 435 s / 746 s median / p90 (n=58) | OPEN: re-run `after_3375.sh` + the `build_rows.sh` jq programs at >= 20 PR and >= 20 push runs after 2026-11-28T00:35:22Z, report the compile core with the ccache misses; next levers M12 (`-G Ninja`), S2 (header fan-in) | [`audit/CI_PIPELINE_ANALYSIS_2026_11_27.md`](audit/CI_PIPELINE_ANALYSIS_2026_11_27.md) 7.1, #3375 |
| B-154 | `imp-quantize`: the activation pre-scale (x64 / x16 / x8) is documented modelopt-safe (`act_prescale.h`), but `plan_fused_scales` runs after it for every format, so GLM `up_proj` x64 sets `gate_proj`'s tensor scale and pushes its micro-scales toward the 2^-9 clamp | OPEN: needs a PPL A/B on GLM-4.7-Flash (GPU) before any claim | AUDIT_SURFACES Q-2 |
| B-161 | Coverage of `imp-quantize` and vision paths | PARTLY 2026-11-30: `fuzz_image_decode` (#3412), imp-quantize CPU tests (#3414, #3418, #3422), `scripts/test_quantize.sh` SKIP exits 77, `test-vision` in `make verify`. Open: an mmproj test with real weights | AUDIT_SURFACES Q-16, V-12 |

## Not gaps

Continuous batching, prefix caching, per-request LoRA, embeddings, the three API dialects, `/metrics`, suspend/resume, sampler surface.

## Closed rows and archive

| closed row or section | closed or moved | archive anchor | detail record |
|---|---|---|---|
| Next 100, 127, 133; Later: all 28 rows; Backlog: 80 closed rows, B-55 .. B-169 | 2026-12-02 | [ledger](archive/ROADMAP_LEDGER_2026_12_02.md) | PR numbers in each row |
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
