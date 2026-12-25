# Roadmap

Last reviewed: 2026-12-22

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
| Working regime | single stream first ([`GOAL.md`](GOAL.md)); aggregate throughput at tens of concurrent streams second, never bought with single-stream speed |

## Standing position

| axis | state | measured | ref |
|---|---|---|---|
| single stream vs vLLM | AHEAD. Qwen4-35B-A3B-NVFP4 decode 248.23 vs 174.35 tok/s, prefill 3789 tokens 27602.0 vs 23405.1 tok/s (imp v0.77.0, speculation off, 3 starts per arm); imp alone 319.0 tok/s (2026-12-22) | 2026-12-05 | [`BENCHMARKS.md`](BENCHMARKS.md#qwen4-35b-a3b-imp-vs-vllm) |
| concurrent streams vs vLLM | AHEAD on short prompts, PARITY on long: 32 x 37 tokens 1824.0 vs 1559.1 tok/s, 32 x 16000 tokens 305.0 vs 301.6 (2 trials); imp alone c=32 1118.4 -> 3070.2 tok/s since #3637 (flex slots) | 2026-12-06 | [`BENCHMARKS.md`](BENCHMARKS.md#qwen4-35b-a3b-imp-vs-vllm) |
| speculation | MTP (`speculative.mtp_k=2`, opt-in): 1 stream 426.5 vs 319.0 tok/s plain, 24 of 24 replies text-equal to plain (#3678, 2026-12-22). DFlash2 drafter (`speculative.dspark_model`): 1 stream 373.1 vs 300.1 tok/s plain, 4 at once 695.2 vs 696.1 (#3649) | 2026-12-16 | [`LIMITATIONS.md`](LIMITATIONS.md) |

Method: fresh server per start, alternating arms, same checkpoint on both engines; PROV and raw logs in [`BENCHMARKS.md`](BENCHMARKS.md#qwen4-35b-a3b-imp-vs-vllm). Superseded rows (Qwen3.8-27B, Qwen3-14B, 2026-09): [archive](archive/ROADMAP_LEDGER_2026_12_02.md#standing-position-and-direction-rows-superseded-2026-12-17).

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

Items below roadmap size (bugs, debts, kernel leads), one row per `B-nn` ID: a new item takes the next free ID (B-229), its commit names it (`[BACKLOG-B-nn]`). Closed rows: [B-55 .. B-171](archive/ROADMAP_LEDGER_2026_12_02.md#backlog-ledger-closed-rows), [B-01 .. B-82](archive/audit/BACKLOG_2026_10_18.md). Full text of a shortened row: [history](archive/ROADMAP_LEDGER_2026_12_02.md#open-backlog-rows-full-text-on-2026-12-02).

| ID | item | state | ref |
|---|---|---|---|
| B-29b | Nemotron MTP keeps per-expert FP16 originals after the restack (2434 MiB computed) | BLOCKED: no Nemotron MTP checkpoint local | root `AUDIT.md` item 6 |
| B-29c | gemma-3 Q8_0 / Q6_K mode 1 keeps a per-weight FP16 copy beside the fused one | BLOCKED: no gemma-3 Q8_0 / Q6_K local | root `AUDIT.md` item 7 |
| B-29e | dense MXFP4 GGUF keeps a linear-scale copy (6.25 % of the FP4 bytes) | BLOCKED: no dense MXFP4 GGUF local; Qwen3.5-4B-mxfp4 is GDN (FP16 fallback, 8020 MiB), gpt-oss-20b is MoE | root `AUDIT.md` item 9 |
| B-33 | MaxL1 carveout on MoE NVFP4 decode GEMVs | BLOCKED: the KPAR path runs only at K/16 > 512, no local model reaches it | [`DISPATCH_CLEANUP.md`](archive/audit/DISPATCH_CLEANUP.md) "2026-10-17 C-017 / C-018", row `open` |
| B-186 | `MtpQwen4ExpReference.BatchedFeedWritesThePerPairKvRows` failed after the other MTP tests of one process (4.05e-03, limit 1.95e-03) | DONE 2026-12-23: an engine leaves `process_diag_cublas_fp16_acc` on, the test judged FP16-accumulate GEMMs by the FP32 rounding; it pins FP32 accumulate now: 9.02e-04 under the same filter | [`AUDIT_DEBT_2026_12_23.md`](audit/AUDIT_DEBT_2026_12_23.md) M-3 |
| B-187 | `SpecVerifier::snap_rows` away from the snapshot writers; DSpark / DFlash2 block inputs and NVFP4 embedding decode built twice | DONE | [`AUDIT_DEBT_2026_12_23.md`](audit/AUDIT_DEBT_2026_12_23.md) C-4, C-5 |
| B-188 | T2 arena planned at 2048 forward rows (hybrids) / 4096 while the executor allocates for the prefill chunk, up to 8192 with host experts: Kimi-Linear took 152 MiB of MLA scratch against 42 planned | DONE | [`AUDIT_DEBT_2026_12_23.md`](audit/AUDIT_DEBT_2026_12_23.md) P-11 |
| B-189 | the expert placement ignored the block drafter that loads after it: Qwen4-35B-A3B + DFlash2 at `max_seq_len` 8192 on 32 GB kept 313 MiB for KV and admitted no request | DONE | `drafter_reserve_bytes` in `memory/upload_reserve.h` |
| B-190 | the expert cache is sized before the SfAtom scales of the experts already on the card: Kimi-Linear with `moe.force_host_experts=8` at 16384 tokens kept 682 MiB, a 16-block KV pool, and admitted no request; the arena plan reserved a dequant workspace for the LM head, which never uses one | DONE | `resident_expert_sf_bytes` in `exec/executor_workspace_buffers.cpp`, `exec/dequant_cap.h` |
| B-191 | server rules written twice: the completions stop matcher, `n` limits (validator 1..4 against `--max-n` 8), three Anthropic error envelopes, `prediction` parsing; `max_completion_tokens` dropped on `/v1/messages` | DONE | `tests/test_server_request_limits.cpp` `OneRulePerField` |
| B-192 | exec leftovers: the mode-2 KV reserve and the SfAtom coverage test written twice, five UTF-8 encoders, 3 functions and 8 fields or constants without a reader | DONE | `mode2_kv_reserve_bytes`, `experts_all_sfatom`, `unicode::append_utf8` |
| B-193 | KV blocks held by nobody that runs: a prefill that aborts after admission kept its blocks and decode reservation for the life of the engine; idle pins (session, `cache_control`) cancelled the only running answer on a full pool and blocked a swapped request; the pin budget was a share of the startup commit, not of the grown pool; the C API refused after 8 rounds what the scheduler waits 10 s for | DONE | `Outcome::CancelSequence` on every abort, `release_idle_pins` before eviction, swap and cancel, `set_pin_budget_pct`, `Scheduler::kv_growth_awaited`; tests `AbortedPrefillReleasesItsAdmissionBlocks`, `IdlePinsGoBeforeTheContextOfALongAnswer`, `IdlePinsYieldToASwappedRequestWhenNothingRuns` |
| B-194 | `imp.conf.reference` and `imp.conf.example` set `moe.expert_cache_budget_pct = 15`, the code default is 0 (auto, 55 % on host-resident NVFP4 experts); `docs/CONFIG.md` gave `vram.kv_fraction` 0.8 instead of 1.0; 9 key descriptions behind the code | DONE | test `ConfigBindings.ReferenceFileHoldsTheDefaults`: loading the reference changes no field |
| B-195 | the sparse decode and sparse prefill attention scratch were engine-arena tenants without a term in `ExecT2Demand` (0.49 MiB at 16384 tokens), their sizes written at the take only; no check that a phase's buffers end inside the shared workspace (the #1282 class: silent overrun) | DONE | `sparse_decode_scratch`, `sparse_prefill_scratch`, `sparse_scratch`; `Workspace::check_shared_carve` in all 4 phases, silent on 10 model families |
| B-196 | a request whose answer ends before the engine's last token kept its batch slot: after a matched `stop` string the row decoded on to EOS or the context end (Qwen3-8B 26.3 s, Nemotron 14.9 s on "count to 1500", `stop` at 12), a failed SSE write leaked the same way; requests queued at a device fault waited for `--request-timeout`; a failed image or audio encode and an adapter unloaded while the request waited answered 200 with empty text; non-stream logprobs were read from vectors the worker appends to | DONE | idle 0.11 s after the match, the row ends through the normal finish; queued requests get 500 at once; 500/404 with a code; logprobs come from the worker's copies |
| B-197 | the prefix cache stored state that did not match its tokens: a stop inside an accepted MTP draft saved the recurrent state of an earlier row (Qwen3.8-27B, `mtp_k=2`: the next turn gave another number than a cold run in 10 of 24 cases); a row whose last token was collected by a pipeline drain published a KV block with an unwritten row; SWA windows keyed without the adapter salt; window blocks past the committed pool were unmapped; a second window snapshot rewrote the copy list of a queued first one | DONE | the slot is settled before the save (spare slot, or factor-row fold), 1 of 24, cache hits 24 of 24; per-row `final_forwarded`; `block_chain_key` with the salt; windowed layers commit whole; `fence_snapshot`. Tests: drain, window blocks and snapshot order are red without the fix; the stop slot and the salted key are covered as functions |
| B-198 | `KVCacheManager` kept an LRU list of live sequences, updated at 6 places per step or token, and nothing outside the unit tests evicted from it (freeing a live sequence corrupts it, #1635); `touch` after a finish could also re-add a dead id | DONE | `evict_lru`, `touch`, `lru_order_`, `lru_map_`, `KvPinSet::has_owner` and their 3 tests removed; pressure still rejects the newest (`AllocationNeverEvictsLiveSequenceUnderPressure`) |
| B-199 | Gemma-4 streamed its thought channel as the answer (non-streaming split it), `stop` matched inside the thought and left the answer empty, and `stop` was ignored in a short reply with tools (the thinking scan held it to the end) | DONE | one `ChannelSplitter` for both paths; stream equals non-stream in 6 of 6 request shapes on Gemma-4-26B-A4B; a held tail meets the stop check. Harmony streams count reasoning tokens (no checkpoint here, not run) |
| B-200 | streaming and non-streaming disagreed outside chat text: `/v1/completions` matched `stop` in the think block (empty answer) and streamed Gemma-4 channel markers; non-stream logprobs shifted by one per EOS under `ignore_eos`; `reasoning_format none` split reasoning on a stream only; streams of `/v1/messages` and `/v1/responses` lacked the `imp_spec_*` usage keys; a non-stream engine error was neither counted nor logged | DONE | `CompletionText` for both transports, `TokenEvent::pos` keys the logprobs, `account_failed_`. Open: a request timeout is an error event on the `/v1/messages` stream, a 200 with `max_tokens` without it |
| B-201 | a guidance pair (`cfg_scale`) could block all admission: the shadow reserved the pool or the last seat its owner needed; a hybrid restored another adapter's KV and recurrent state from the host tier; StreamingLLM eviction freed blocks another owner pinned and bound hashes to block -1 | DONE | `cfg_guidance.cpp` (seat and reservation of the pair, a parked shadow yields), snapshot keys carry `prefix_salt`, a chain link must name the block's own hash. A pair member is no longer swapped out: the shadow ends, its owner goes on unguided |
| B-202 | a request's schema or grammar could end or bypass the server: an `anyOf` leading back to itself overflowed the worker's stack, type lists copied their subtree per type (3x per level), a GBNF `*`/`+` ended after 126 repetitions, left recursion ran unconstrained, keywords beside `$ref`/`anyOf` were dropped | DONE | `unrunnable_reason` (cycle, <= 1024 alternatives, undeclared `required`), children move instead of copy, <= 65536 copied nodes, tail references in `GbnfGrammar::expand` take no stack level, admission compiles the grammar |
| B-203 | an encoder-only model (nomic-bert) ended the server at load and on every chat request; an exception while encoding an image or cancelling ended it too; `/ready` and `/health` read the model a swap was freeing; the shutdown drain budget bounded nothing; embeddings, rerank and decide kept running after the client left | DONE | `lease_generator_locked`, `engine_call_ok`, probes read under a lease or from atomics, `shutdown_drain_watch`, `prefill_wait.h` |
| B-204 | JSON output could hold no escape: the mask refused every token with a `\` and no quote, so a string never contained a line break, a tab or a backslash; `maxLength`, `pattern`, `enum` and keys were matched on the raw bytes, so `\"` closed the string (invalid JSON) and lengths counted bytes | DONE | `JsonEscape` in `json_escape.h`, used by both grammars; reference `nlohmann::json` in `test_json_string_escapes.cpp` |
| B-205 | a `<tool_call>` quoted inside an argument cut the call on the non-stream path (not on the stream), and a call closed with a second `<tool_call>` lost the call after it on both | DONE | `find_chatml_body_end`, one rule for `parse_tool_calls_chatml` and `StreamToolCallFilter`; `ToolCallDelimiters` in `test_tool_stream_filter.cpp` |
| B-206 | sampling fields accepted and not applied: DRY ran only beside another penalty, seeds from 2^31 up were unseeded, `top_p` 0 switched the filter off, Mirostat started at mu 0 and mode 1 did nothing, `stop` / `response_format` / `grammar` of the wrong type were skipped with 200 | DONE | `InferenceState::dry_active`, `fold_seed`, `constraint_type_message`; `SamplingFields.*`, `FillSamplingParams.*`, `RequestFields.*` |
| B-207 | Qwen4 loaded with ~29.0 GiB free or less kept 3.3 GiB of duplicate F16 weights (their 32 MiB rebuild scratch was refused at 93 MiB free) and then admitted no request | DONE | Phase 4b releases the LM head source first, scratch without the headroom check; `Qwen4PipelineParity.*`: main 3 of 9 loads stuck, now 0 of 9 at 28065-29185 MiB free |
| B-208 | broken or contradictory checkpoints loaded and answered with garbage or killed the process: truncated shard, layer without weights, unused sliding window applied, LongRoPE lists of the wrong length, fused qkv scale of another shape, self-referencing chat template, `imp-quantize` output without an index | DONE | `WeightMap::has_empty_layer`, `longrope_lists_fit`, `is_fused_qkv`, `needs_shard_index`; `SafeTensorsIncomplete.*`, `HfConfigWindowAndLongRope.*`, `JinjaTest.SelfReference*`; 34 of 34 servable local checkpoints still load |
| B-209 | conversions that lost data: a stop string inside a tool argument dropped the call (non-stream), a line starting with "Human" ended think-model replies, `/v1/responses` passed content-part tool outputs as JSON text and echoed fixed tool fields, `reasoning_content` beside content parts was dropped | DONE | `AnswerOutsideCalls`, `push_tool_output`, `implicit_stops`; `AnswerOutsideCalls.*`, `ResponsesTransform.ToolOutputParts*`, `AssistantHistory.*` |
| B-210 | GPU gates with a wrong verdict: alloc-interpose and the Qwen4 answer gate passed on a server that answered nothing; a game started mid-run turned the rows beside it red; an idle desktop above 3000 MiB failed the I2 row; `verify-ab` compared a branch behind main with the newer main; a `Dockerfile` change selected no gate | DONE | `require_served`, `stop_if_busy` (status `error`, "not measured"), `require_free_gpu.sh` in `check_alloc_interpose.sh`; `tests/test_gate_liveness.sh` (5 of 7 fail on the old scripts), `tests/test_gpu_gates.sh` |
| B-211 | prefix-cache reuse: a host-tier restore did not wait for a cancelled prefill chunk still writing the same blocks (wrong KV, kept under the prompt's hash); blocks a live request holds counted as reclaimable after a session closed; `cache_control` pinned an unfindable duplicate | DONE | `order_restores_after_compute_`, `findable_blocks_`; `KVHostSpillGpuTest.RestoreWaits*` (3 of 3 dtypes red before), `KVSessionPins.ClosedSession*`, `PinOfADuplicate*` |
| B-212 | published checkpoint layouts read or written wrongly: `hf://` skipped `tokenizer-compat/` (Qwen4 got the Kimi split and no chat template) and `1_Pooling/`; BPE with U+2581 (Llama-2, Mistral) merged left to right; DeepSeek `mscale` in `rope_parameters` and Nemotron-H `layers_block_type` ignored; `imp-quantize` compressed vision/audio projectors and ran without calibration on an empty `--calib` | DONE | `HfFetchSelect.Subfolder*`, `TokenizerNormalizer.MetaspaceBpe*`, 2 `hf_config_golden` fixtures, `QuantizePolicy.RefusesMultimodal*`, `QuantizeOptions.AnEmptyFile*` |
| B-213 | warm weight cache gave the Qwen4 MTP head wrong weights from the second start on: 3 hyper-connection modules (and all Nemotron MTP experts) shared one key, 62.7 % -> 1.2 % of the drafts accepted, then drafting switched itself off | DONE | one key per tensor, a key of two live tensors is not cached, cache version 2; `WeightUploadLogTest.KeyOfTwoLiveTensors*`; `qwen4_mtp_equal_gate.sh` wants 40 % accepted |
| B-214 | greedy text of a recurrent model depended on free VRAM at start: the batch-1 decode graph baked its attention split plan from the context where the prewarm ended, which moves with the number of recurrent slots that commit (Qwen4: 13 of 20 answers differ at 24 instead of 32 slots; the MTP gate failed once in 48 runs with the same 13) | DONE | one plan (1025 tokens) for every context up to 2048; answers at 4, 24, 32 slots and with MTP 20 of 20 equal; `DecodeGraphCtx.CapturePlanFollowsTheBucketNotTheRequest` |
| B-215 | performance pins five weeks old: a 12 % slower Inkling decode and a 16 % slower Qwen3-8B decode still passed `verify-fast`; the server throughput gate judged one 480 ms run (1747-2147 tok/s on unchanged code) | DONE | re-pinned on a939c50b (tg128 283.59 -> 311.41, Inkling 403.05 -> 437.46, server c8 1914.02 -> 2137.79); `scripts/server_tps_gate.sh` repeats a slow run up to 3 times; `gen_perf_baseline.sh` stops at once without its PPL corpus |
| B-216 | four leftovers of the template and tokenizer audit: an assistant prefill that is part of the end marker (`<`, `im`) was cut inside it, `{% set %}` in a Jinja loop leaked out of the iteration, spaces in added tokens of a byte-level BPE decoded to NUL, `num_experts_per_tok` above the expert count loaded | DONE | `ChatTemplateContinue.TextThatIsInTheEndMarker*`, `JinjaTest.SetInALoop*`, `TokenizerGPT2.AddedTokenText*`, `CheckpointLimits.MoreActive*` |
| B-217 | `scripts/verify.sh` dropped 3 of its variables at the container re-exec (`IMP_VERIFY_SKIP_QWEN4=1` still ran the Qwen4 gates); `scripts/bench_gate.sh` had no caller and skipped every SafeTensors model | DONE | the 3 are forwarded, `tests/test_gate_liveness.sh` fails on a variable that is read but not forwarded; `bench_gate.sh` removed |
| B-218 | `scripts/bench_competitive.sh` could not start vLLM beside a desktop with 2600 MiB (it asked for 92 % of the card), and `RELEASE_BAR=1` passed with 0 models compared | DONE | vLLM gets 88 % (`VLLM_GPU_UTIL`), a taken `PORT` is refused at start, the root error is printed, 0 comparisons fail (`tests/test_gate_liveness.sh`) |
| B-219 | the FP8 LM head needed a model width that is a multiple of 256: Nemotron-3-Nano (2688) and gpt-oss (2880) fell back to a 4-bit head, Nemotron PPL 45k 9.3138 against 8.8826 / 8.9286 on vLLM | DONE | widths from 256 up in steps of 64 (`fp8_head_cols_ok`): Nemotron PPL 45k 9.3138 -> 8.9414, decode path 9.2423 -> 8.8750 |
| B-220 | the FP8 decode copies of the recurrent projections (Nemotron-3-Nano: 12, Qwen4-35B-A3B: `[ssm]` part of 100) had no config key, so decode at checkpoint precision could not be measured with a released build | DONE | `gemm.fp8_ssm_proj` (default true) |
| B-221 | a compressed-tensors checkpoint that declares 16-bit activations (`input_activations: null`, Qwen3.8-27B) had its prompts read at W4A4 without a word in the log | DONE | `warn_declared_a16` (`src/model/llm_compressor_loader.cpp`), `LlmCompressorFormatDetect.DetectsCompressedTensorsFromConfigJson` |
| B-222 | adapters, control vectors and the SAE were loaded at startup and on resume while the batching worker already ran: its idle tick steps the engine when the PLE table lands (Qwen4), so 2 threads used one engine | DONE | worker parked as in `POST /admin/lora/load`: `resume_locked` (`tools/imp-server/handlers_admin.cpp`), `attach_startup_adapters` (`tools/imp-server/main.cpp`); found by reading, never seen in a run |
| B-223 | values accepted and then ignored: a `strict: true` tool under `tool_choice: auto` whose schema cannot be constrained ran unconstrained with 200; `ImpConfig.temperature`, `top_p`, `top_k`, `max_tokens` reached nothing | DONE | 400 via `unenforceable_strict_tool` (`tools/imp-server/tool_call.cpp`); `imp_default_params` (`src/api/imp_api.cpp`) is what a call without params runs with |
| B-224 | XML tool dialect (Qwen3.6, Qwen4): one non-strict tool next to a `strict: true` one left the strict one unconstrained too | DONE | `bind_loose_tools_xml` (`tools/imp-server/tool_call.cpp`); open: a non-strict tool without declared keys |
| B-226 | `server.model_swap_drain_ms` of 0 or a few ms: a `--lora` server refused to start, every `/admin/lora/*` was a 503, resume with an adapter stayed suspended with the model resident (since B-222) | DONE | `drain_park_budget_ms` (at least 1 s), `kIdleParkBudgetMs` at start-up and resume |
| B-227 | `/v1/rerank` ignored `--max-input-tokens`, `/v1/embeddings` tokenized the whole body before checking it; a second decoder embedding path no request reached | DONE | `tokens_within_limits` (`tools/imp-server/utils.cpp`), dead path deleted |
| B-228 | config words: `attention.fmha_fa2=true` or `auto`, `gemm.fp8_attn_proj=true` switched the feature off; a typo in any `auto` / `on` / `off` key set `off` while the log said the default is kept | DONE | tri-state binder in `src/runtime/config.cpp`; the FP8 KV resolver tests FA2 with the dispatcher's own rule |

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
