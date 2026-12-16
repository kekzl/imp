# GraphExecutor split: from 327 member functions to about 60, and `weight_upload.cpp` in four TUs

**Status:** DONE 2026-12-03: 327 -> 52 member functions, pin deleted (#3486-#3489, #3490); B-174 DONE (#3485).

**Goal:** `GraphExecutor` (`src/exec/executor.h`) declares 327 member functions and 215 fields,
pinned in `tools/class_size_baseline.toml`. Owner rule 2026-12-02: a class over 200 functions gets
its concerns moved into their own classes. `Engine` went 332 -> 87 this way (B-172, #3469-#3480).
Each step below is one PR that lowers the pin.

**Not the goal:** rebuild time. R-080 (`docs/audit/SETTLED.md`) measured that the lever for
`executor.h` is its includers, not its layout; a component held by value keeps `executor.h`
including its header. This plan claims cohesion, not compile time.

## Prior attempt, and what is different

`SETTLED.md` records D2 (June 2026, #629-#631): `QuantPipeline` and `Workspace` came out, the runner
classes ended in a "cosmetic friend-backdoor", verdict "Do not re-attempt runner classes". #3482
added three more friend structs (`AttnLayerPass`, `FfnLayerPass`, `GdnLayerPass`) that reach into
`GraphExecutor` the same way.

| | D2 runners | this plan (the B-172 pattern) |
|---|---|---|
| state | stayed on `GraphExecutor`, runner read it as a friend | a component owns the fields only it touches; fields 4+ clusters touch reach it as `ExecServices` references |
| back-pointer | `GraphExecutor*` | none; a sibling component is a reference bound at construction (declared earlier) |
| gate | none on the coupling | `friend` declarations in `executor.h` 3 -> 0 by step 4; no `GraphExecutor` in a component header |

Owner 2026-12-03: the D2 verdict is lifted for this pattern (`SETTLED.md`); B-173 tracks it,
B-174 the `weight_upload.cpp` part.

## Clusters

Measured 2026-12-03 on `c81304fb` with `tools/analysis/class_split_map.py` (command in the
appendix). `own` = fields no other cluster touches; `iface` = methods other clusters call.

| cluster | TUs | meth | body LOC | fields | own | iface | called from |
|---|---|---|---|---|---|---|---|
| moe | `executor_forward_moe*`, `executor_moe_*` | 51 | 3403 | 22 | 2 | 6 | core 3, workspace 3 |
| gemm | `executor_gemm_*`, `_lm_head_fp8`, `_fp32_residual` | 44 | 903 | 32 | 1 | 19 | recurrent 21, moe 10, outputs 8, core 8 |
| workspace | `executor_workspace*`, `_lazy_scratch` | 30 | 1191 | 121 | 44 | 12 | core 13, gemm 12, recurrent 11, moe 10 |
| attention | `executor_attention*`, `_qsa`, `_kv_write`, `_sparse_prefill` | 30 | 778 | 39 | 21 | 6 | workspace 4, core 2 |
| outputs | `executor_sampling`, `_perplexity`, `_prompt_logprobs`, `_draft_draws` | 29 | 1006 | 43 | 13 | 1 | steering 1 |
| recurrent | `executor_gdn*`, `_ssm_gdn`, `_kda`, `_shortconv` | 23 | 838 | 21 | 1 | 2 | core 2 |
| core | `executor.cu`, `_forward.cu`, `_ffn*`, `_gated_residual` | 17 | 693 | 41 | 8 | 4 | outputs 3, workspace 2 |
| adapters | `executor_ple`, `_gemma_pli`, `_inkling`, `_looped` | 16 | 536 | 24 | 6 | 10 | core 5, workspace 4 |
| steering | `executor_logit_lens`, `_sae`, `_control_vector`, `_lora` | 14 | 322 | 26 | 13 | 4 | core 3 |
| quant | `executor_pre_dequant`, `_norm_fold` | 12 | 198 | 31 | 7 | 5 | workspace 3 |
| inline (header bodies) | `executor.h` | 60 | - | - | - | 14 | accessors and setters |

Fields by clusters touching them: 116 one, 63 two, 12 three, 20 four or more, 4 none. The 20
(`ExecServices`): `model_` 10, `norm_w_off_` 9, `hidden_` 9, `qscratch_` 8, `compute_dtype_` 8,
`registry_` 7, `lora_`, `ws_`, `max_tokens_`, `calib_`, `fp32_hidden_`, `fp32_accum_buf_` 6,
`norm_out_`, `initialized_`, `residual_` 5, `cvec_`, `sae_rows_`, `moe_`, `wcache_`, `inkling_` 4.

## Rules for every step

| rule | why |
|---|---|
| B-172 rules apply (by value, no pimpl, no virtual call, own fields move, no forwarders, folder `src/exec/<component>/`) | `docs/archive/plans/2026-12-02-engine-split.md` |
| no `friend` into `GraphExecutor`, no `GraphExecutor*` in a component | the D2 failure mode |
| GEMM routing moves first: recurrent, moe, outputs and core call it 47 times | a later component would need a back-pointer to reach it |
| `executor_attention.cpp` stays one TU with its fragments | S-32 refuted the TU split |
| acceptance: pin lowered by the measured count; `make dev-test`, `make verify-fast`, `make check-alloc-interpose` when a buffer moves, `make test-e2e`, `make test-vision`; byte A/B of server JSON vs `main` with a main-vs-main control (KV f16/fp8/int8/int4/nvfp4/mxfp4, Gemma-4-26B MoE, gemma-4-E4B, Qwen3.8-27B GDN with and without MTP, Inkling-2-Mini 2 slots, 8-request burst + json_schema) | behaviour-neutral refactor; the #3482 A/B set |
| graphs-off decode A/B (`runtime.cuda_graphs=never`, Qwen3-8B-NVFP4, 3 runs each) reported in the PR | verify-fast replays 512 of 512 decode steps from graphs and cannot see host dispatch cost |

## Steps

| # | step | moves | GraphExecutor after (estimate) | size |
|---|---|---|---|---|
| 1 | ~~gemm -> `gemm/GemmRouter`~~ DONE 2026-12-03: `gemm/gemm_router.h` (`gemm_router_{dispatch,fp8,released,smallm,lm_head,fp32_residual}.cpp`), 43 of 44 methods + `prenorm_matches_`, `verify_smallm_rows_`; fields `smallm_ws_`, `smallm_xq_` (+ bytes), `swiglu_epi_`; shared state in `exec_services.h` (`ExecServices`, 30 references); accessor `gemm_router()` (a member `gemm` hides `imp::gemm`); `lm_head_fp8_` stays (calls `inkling_take_logits_`); `layer_has_*`, `post_norm_only_`, `attn_post_norm_` as free functions in `layer_shape.h`; `check_complexity.py` passes a pin that moves class (same name and parameters, not raised) | 47 | 280 measured | M |
| 2 | ~~outputs -> `output/ExecSampler`~~ DONE 2026-12-03: `output/exec_sampler.h` (`exec_sampler_{sampling,perplexity,prompt_logprobs}.cu`, `exec_sampler_buffers.cpp`): 29 methods + sample-buffer accessors, `ensure_logits_pinned`, `lm_head_rows_`, own fields; binds `GemmRouter&`; `lm_head_fp8_`, `build_lm_head_sfatom_`, `lm_head_nvfp4_gemm_f32_` move into `GemmRouter` (the LM-head pass calls them); `finalize_logits_`, `get_logits_view`, `masked_sample_async` stay (core) | 41 | 239 measured (before step 3) | M |
| 3 | ~~steering -> `steering/ExecSteering`~~ DONE 2026-12-03: `steering/exec_steering.h` (`exec_steering_{logit_lens,lora}.cpp`, `_sae.cu`, `_control_vector.cu`): lens (whole readout, binds `ExecSampler&`), SAE, control vector, LoRA, feature tap; `lora_`, `cvec_`, `sae_rows_` stay on `GraphExecutor` (attention, FFN, GDN, GEMM read them; writable `ExecServices` references) | 14 | 224 measured (steps 2 + 3) | S |
| 4 | ~~attention -> `attention/AttentionRunner`~~ DONE 2026-12-03: `attention/attention_runner.h` (`attention_runner.cpp` stays one TU with its `_qkv`, `_decode`, `_prefill` fragments, S-32 (2026-12-04: `_decode` and `_prefill` moved to `attention_runner_attend.cpp`); `_helpers`, `_qsa`, `_kv_write`, `_sparse_prefill`): 30 methods + 8 inline, `configure_attn_workspace`, chunk capture scratch; `AttnLayerPass` a friend of the runner only; binds `RecurrentMixer&` for the m=1 q/k/v GEMVs; the norm fold became `gemm/NormFold` (attention, FFN, GDN and the LM head call it; `GemmRouter` had no room) | 46 | 156 measured (steps 4 + 5) | M |
| 5 | ~~recurrent -> `recurrent/RecurrentMixer`~~ DONE 2026-12-03: `recurrent/recurrent_mixer.h` (`recurrent_mixer_{ssm_gdn.cu,gdn_alpha_beta,kda,shortconv}.cpp`), 23 methods; `GdnLayerPass` a friend of the mixer only; `configure_ssm_workspace` runs at the two `forward_logits` call sites; `ssm_*` buffers and `gdn_ws_` stay with the workspace (step 9) | 26 | 156 measured (steps 4 + 5) | M |
| 6 | ~~moe -> `moe/MoeRunner`~~ DONE 2026-12-03, one PR with two commits (a: decode, host experts, shared-expert overlap, device expert cache; b: routing, prefill, grouped, batch, legacy): `moe/moe_runner.h` (`moe_runner{,_batch,_nvfp4_host,_decode}.cu`, `_grouped`, `_legacy`, `_decode_overlap`, `moe_router_route`); `moe_ffn_phase1_setup_` deleted (its `configure_moe_workspace` runs at the one caller); `expert_cache_`, `dev_expert_cache_` stay (free_buffers, pre-dequant, PLE staging use them) | 57 | 102 measured (step 6 alone) | L |
| 7 | ~~adapters -> `layer_extras/LayerExtras`~~ DONE 2026-12-03: `layer_extras/layer_extras.h` (`layer_extras_{ple,gemma_pli,looped}.cpp`, `_inkling.cu`); `gpli_`, `looped_`, `inkling_` stay (attention, GEMM, norm fold, steering read them, built before `LayerExtras`) | 23 | 86 measured (steps 6 + 7) | S |
| 8 | ~~quant -> `QuantPipeline`~~ DONE 2026-12-03: `pre_dequant_weights`, `regrow_expert_cache_`, `lm_head_nvfp4_view`, expert-cache sizing (4), `kv_bytes_per_token_` (`QuantPipeline` 50; `MoeRunner` had no room: 57 + 5 > 60); the norm fold had left in step 4 | 8 | 79 measured (step 8 alone) | S |
| 9 | ~~workspace~~ DONE 2026-12-03: new `workspace/WorkspacePlanner` (`configure_{ffn,moe,ssm}_workspace`, NVFP4 dequant workspace, prefill-chunk and capture facts; binds `AttentionRunner&`, `MoeRunner&`; `Workspace` is built before them), `LayerFacts facts_` (`exec/layer_shape.h`), `layer_has_*` deleted for `layer_is_*`; lifecycle `init`, `allocate_workspaces`, `allocate_auxiliary_buffers`, `free_buffers` stay | 27 | 52 measured (steps 8 + 9), pin deleted | M |

What stays: `forward`, `forward_logits`, `forward_decode_async`, `run_ffn` + `FfnLayerPass`, FFN
graphs, hidden-state capture (`hc_*`), init order, one accessor per component (8). Under the 60
threshold: the pin is deleted after step 9.

Order: GEMM first (rule above); outputs, steering and attention have 13-21 own fields and 1-6
interface methods each; MoE is the largest body (3403 LOC) and gets two slices; workspace last,
because every other cluster reads its buffers.

## `src/model/weight_upload.cpp`

DONE 2026-12-03 (#3485): code LOC 675 / 259 / 567 / 504, `[allow]` row removed; CCN 99 -> 14, 85 -> 5, 71 -> 4.

2431 lines, `[allow]` at 1895 code LOC; `Model::upload_weights_gpu` CCN 99 (pin 107),
`upload_expert_weights` 85, `upload_layer_ssm_weights` 71. `UploadCtx` already carries the shared
state, so the split is file moves plus two function splits:

| new TU | lines now | content |
|---|---|---|
| `weight_upload.cpp` | 1-564, 2004-2431 | checked malloc, batch fit, dispatch, embeddings, LM-head scales; `upload_weights_gpu` as phases under CCN 25 |
| `weight_upload_mtp.cpp` | 565-822 | MTP head, FP8 experts |
| `weight_upload_layers.cpp` | 823-1407 | GPTQ, attention, FFN, SSM layer weights |
| `weight_upload_experts.cpp` | 1408-2003 | expert placement and upload, `upload_expert_weights` under CCN 25 |

Acceptance: every TU under 800 code LOC, `[allow]` row removed; per-tensor device checksums
identical before/after on Qwen3-8B-NVFP4, Qwen3.8-27B (MTP head), Gemma-4-26B (MoE), Flash-Next
(host experts); `make verify-fast`, `make check-alloc-interpose`. Cost: three more TUs at the
~5 s per-TU floor (S-32).

## Appendix: cluster table

```
python3 tools/analysis/class_split_map.py GraphExecutor src/exec/executor.h \
  --cluster moe='executor_(forward_moe|moe_)' \
  --cluster gemm='executor_(gemm_|lm_head_fp8|fp32_residual)' \
  --cluster workspace='executor_(workspace|lazy_scratch)' \
  --cluster outputs='executor_(sampling|perplexity|prompt_logprobs|draft_draws)' \
  --cluster steering='executor_(logit_lens|sae|control_vector|lora)' \
  --cluster recurrent='executor_(gdn|ssm_gdn|kda|shortconv)' \
  --cluster attention='executor_(attention|qsa|kv_write|sparse_prefill)' \
  --cluster adapters='executor_(ple|gemma_pli|inkling|looped)' \
  --cluster quant='executor_(pre_dequant|norm_fold)' \
  --cluster core='executor(\.cu|_forward\.cu|_ffn|_gated_residual)'
```
