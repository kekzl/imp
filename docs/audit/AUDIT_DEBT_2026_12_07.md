# imp - structural-debt audit - 2026-12-07

Read-only audit of what landed since the last architecture audit ([`AUDIT_ARCH_2026_11_24.md`](AUDIT_ARCH_2026_11_24.md), tree `41225f0b`): 335 commits, 875 files under `src/` and `tools/imp-server/`, +72120 / -45055. Tree `8e7af359` (main after #3614). Two readers (data plane; control plane / HTTP server), ledger first ([`SETTLED.md`](SETTLED.md) A, B, D, E; `AUDIT_ARCH_2026_11_24.md` section 2, all FIXED), the lead re-read every site of T-2, H-1..H-4 and F-2. No GPU job; the one fix (T-2) ran the CPU lane and a mutant.

Status vocabulary as in `AUDIT_ARCH_2026_11_24.md`: CONFIRMED = lead re-read the sites; CONFIRMED-BY-READER = reader read definition and every caller; SUSPECTED = mechanism read, effect or reachability not shown.

## 1. Gates at `8e7af359`

| gate | value | note |
|---|---:|---|
| file size | 0 violations, 71 warn, 24 allowlisted | 3 TUs at exactly 800 code LOC (hard limit): `tools/imp-server/handlers_chat_core.cpp`, `tests/test_sampling.cu`, `tests/test_hf_config_loader.cpp` |
| file-size pins shrunk, not re-pinned | 15 | re-pinned with this record (`tests/test_attention_paged_oracle.cpp` -212, `src/compute/ssm.cu` -83) |
| function size | 0 violations, 39 warn | at the 500 edge: `tools/imp-quantize/main.cpp` `main` 496, `tools/imp-server/main.cpp` `run_server` 491, `stream_driver.cpp` `run_stream_loop_` 452, `handlers_chat_params.cpp` `parse_chat_request_params` 449 |
| CCN > 25 | 99 (baseline 108), 0 new, 0 grown | 17 pins shrunk, re-pinned with this record |
| class size | 0 pinned, 0 fail | |
| `ModelArch::` comparisons, exec + runtime | 2 + 8, flat | Qwen4 identifiers (`hc_*`, `gated_residual`, `ple_`, `residual_holds_input_`) 224 in 35 files -> 423 in 66: growth goes through profile traits, S-1 holds |

## 2. Control plane (`tools/imp-server/`, `src/runtime/constraint_manager.cpp`)

| ID | claim | evidence | status | first slice |
|---|---|---|---|---|
| T-1 | The "has properties" test was pasted 3x in `tool_call.cpp` with different fallbacks; the engine gate `tool_params_enforceable` is a 4th | forced paths fell back to `{}`, the strict path to the free-form schema | FIXED (#3616), was CONFIRMED | `classify_tool_params` |
| T-2 | #3611 / #3614 forced the `{}` body on every schema without `properties`: free keys with typed values, `additionalProperties: true`, `anyOf` / `$ref` roots got empty arguments | `has_props == false` -> `kNoArgsParams` | FIXED (#3616), was CONFIRMED | only a keyless schema is `{}` |
| T-3 | Server says enforceable (no 400), engine declines, client gets 200 with a prompt hint | (a) a tool schema `parse_json_schema` rejects: no admission check parses tool schemas (`constraint_validation.cpp` parses `response_format` only); (b) XML dialect with `<`, `>` or newline in a tool name or key (`json_schema.cpp` XML gate); (c) a forced name listed twice in `tools` (`out.size() != 1` clears it); (d) a strict set on XML with a non-strict tool (free-form schema, XML declines the whole set) | CONFIRMED-BY-READER | B-179: admission calls the engine's builders, null = 400 |
| T-4 | Strict optional mode is decided twice: server `json_envelope_open != nullptr`, engine `open_prefix == "<tool_call>"` | agree only because ChatML is the one JSON-envelope dialect | FIXED (B-179), was CONFIRMED-BY-READER | server decides, engine asserts |
| T-5 | Named-function name parsed at 8 sites, `"required"` at 5 | `tool_call.cpp`, `constraint_validation.cpp`, `handlers_chat_core.cpp` | FIXED (B-179), was CONFIRMED-BY-READER | one `ToolChoice {kind, name}` parsed in `handlers_chat_params.cpp` |
| T-6 | `gemma_native_tool_call` in `collect_forced_bare_args_tool` / `tool_choice_is_enforceable` cannot change a result: Gemma has no forced envelope, Llama3 / Harmony no native token | `kGemmaToolDialect.forced_envelope = nullptr` | FIXED (B-179), was CONFIRMED-BY-READER | drop the parameter |
| T-7 | Anthropic `convert_tool_choice` turns an unknown type or a non-object into `auto`; a function choice without a name runs as `auto` on all three routes | `anthropic.cpp` (dates 2026-04-23); chat answers unknown types with 400 since #3612, Responses since #3613 | CONFIRMED-BY-READER | B-179: throw `RouteUnsupported` as the tool-type check does |
| R-2 | Responses `reasoning.effort` sets only `think_budget`, never `reasoning_effort`: Harmony's effort line and template effort lists stay at their default | chat passes `reasoning_effort` verbatim, Anthropic snaps `output_config.effort` to the template's list | FIXED (B-180), was CONFIRMED-BY-READER (code) | |
| R-3 | The server's free-form `response_format` check drops schemas the engine would enforce: `additionalProperties: {schema}`, `minProperties`, `{"properties":{},"additionalProperties":false}` become "any JSON object" | server copy in `handlers_chat_params.cpp` vs engine `free_form_object` in `constraint_manager.cpp` | FIXED (B-180), was CONFIRMED-BY-READER | |
| F-1c | `handlers_chat_core.cpp` (800 code LOC) mixes request log + OTLP span, tool enforcement, a 460-line `snapshot_state_and_tokenize_`, `build_imp_request_` and the 380-line non-streaming response builder | function ranges in the reader's report | CONFIRMED-BY-READER | B-181: non-streaming builder -> `handlers_chat_nonstream.cpp` (mirrors `handlers_chat_stream.cpp`, about -300 LOC) |

Deliberate, not flagged: unknown top-level keys get a WARN and 200 (`ignored_body_keys.h`, vLLM's behavior); Anthropic `thinking.display` ignored (vLLM parity). Request parsing itself is single-sourced: both converters rewrite the body, `handlers_chat_params.cpp` is the only parser.

## 3. Data plane (`src/exec/`, `src/compute/`)

| ID | claim | evidence | status | first slice |
|---|---|---|---|---|
| H-1 | `GraphExecutor::residual_holds_input_` is a cross-op handshake: 1 setter, 4 clear sites, 5 readers in 4 components, 0 tests | `executor_gated_residual.cpp`, `executor_forward.cu`, `attention_runner.cpp`, `recurrent_mixer_ssm_gdn.cu`, `moe_runner.cu`, `moe_runner_decode_overlap.cpp`; added a9791266; `rg residual_holds_input tests` = 0 | FIXED 2026-12-08: `HcWriteLedger` (`src/exec/hc_write_ledger.h`), IMP_CHECK on every read, write and MoE-tail fold, 2 CPU tests | B-182 |
| H-2 | `hc_write_defers_` mirrors by hand every h-writer between the FFN and the next `hc_read` (layer_out_scale, PLI, next PLE, cvec, SAE, deepstack); a new writer breaks bit-equality silently | `executor_forward.cu` predicate; added 23162144; 0 tests | CONFIRMED | B-182: test listing the post-FFN hooks against the predicate |
| H-3 | `MoeRunner::tail_rows_` pending tail from `host_decode_tail`, consumed in phase 8; nothing asserts it cannot outlive a layer | `moe_runner_nvfp4_host.cu`, `moe_runner.cu`; added dc357ffc; 0 tests on the deferral | CONFIRMED | B-182 |
| H-4 | `defer_topk_to_resolve_`: a 13-term predicate in `moe_runner_decode_overlap.cpp`, no direct test | added c5e415c1 | CONFIRMED | B-182: pure predicate + CPU test, as `select_dense_path` (#3491) |
| F-1 | Unfused `hc_read_` chain kept behind 4 fused kernels; both gated-residual models (hc 4, K 8192 / 10240) pass every fused guard | `executor_gated_residual.cpp`; guards in `gated_residual.cu`, `gated_residual_prefill.cu` | CONFIRMED unreached on 8 local models (sweep 2026-12-07, 0 WARN); KEPT: WARN once, kernels exercised by GPU tests | B-183 |
| F-4, F-5, F-9 | `ssm_conv_tile.cu` row kernel, Mamba2 decode `ssm_conv1d_decode` + `silu_inplace`, GDN gated-norm block form: every local model takes the new form (conv 4, hd 128) | guards in `ssm_conv_tile.cu`, `recurrent_mixer_ssm_gdn.cu`, `gdn_gated_norm.cu` | CONFIRMED unreached on 8 local models (sweep 2026-12-07, 0 WARN); KEPT: WARN once, serves shapes outside the fused kernels | B-183 |
| F-6 | `group_rmsnorm_reference` for group sizes outside 256 / 512 / 1024 | `ssm_group_rmsnorm.cu`; Nemotron uses 512 | reachable by shape, unhit on 8 local models (sweep 2026-12-07); KEPT as test reference | B-183 |
| F-2 | The Qwen4-Exp MTP head copies the unfused hc read (`hc_read_row`, 15 statements = `executor_gated_residual.cpp`) instead of the fused decode kernels | `mtp_forward_qwen4exp.cu` | CONFIRMED | B-184: one `hc_read_rows` helper, bit-equality via `test_gated_residual_decode` |
| D-1 | `fp8_proj_cpasync_kernel` and `fp8_proj_cluster_kernel` share about 30 lines of stage loop | `gemv_fp8_rowscale_f16.cu`; cluster kernel 2f4e87d4 | FIXED 2026-12-08: `fp8_proj_ring_loop`, SASS instruction counts unchanged, sweep neutral | B-184 |

Not debt: top-k gating keeps its block form for group-limited routers and > 256 experts (a tier, added to SETTLED B); `rmsnorm_quantize_q8_1` kPer 4 / 8 / 32 covers every d_model to 32768 (no fallback kept); router-GEMV `kNI` switches fall back to the generic kernel (reachable, about 20 lines of parallel structure, low value); `moe_runner_legacy.cpp` is a rename; `hc_sub` was test-only already at `41225f0b`.

## 4. Docs

`docs/plans/README.md` listed the engine split as OPEN at step 3 (DONE 2026-12-03, `Engine` 332 -> 87, B-172) and missed the executor split (DONE, B-173): corrected with this record. `docs/ROADMAP.md` named B-177 as the next free ID while B-178 existed.
