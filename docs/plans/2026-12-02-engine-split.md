# Engine split: from 332 member functions to under 100

**Goal:** `Engine` (`src/runtime/engine.h`) declares 332 member functions and 224 fields; the
class-size ratchet (#3467) pins it. Owner 2026-12-02: a class over 200 functions gets its concerns
moved into their own classes. Each step below is one PR (speculation: three) that lowers the pin in
`tools/class_size_baseline.toml`.

**Not the goal:** rebuild time. F-24 (`docs/audit/SETTLED.md`) measured that extraction saves no
rebuilds: 2 % of `engine.h` commits touch spec lines only, and a component held by value keeps
`engine.h` including its header. This plan claims cohesion, not compile time.

Measured 2026-12-02 on `4a2763a2` with `tools/analysis/class_split_map.py` (cluster table in the
appendix). `own` = fields no other cluster touches; `iface` = methods other clusters call.

## Clusters

| cluster | TUs | meth | body LOC | fields | own | iface | called from |
|---|---|---|---|---|---|---|---|
| speculation | `engine_spec_*` (12), `engine_dspark` | 74 | 2669 | 81 | 40 | 29 | scheduler 15, core 6, init 4, prefill 4 |
| model adapters | `engine_inkling`, `engine_qwen3vl`, `engine_audio`, `engine_embed` | 41 | 884 | 32 | 5 | 19 | init 7, prefill 7, core 3 |
| core | `engine.cpp` | 29 | 839 | 49 | 7 | 14 | init 11, scheduler 11, steering 9, prefill 9 |
| steering | `engine_cfg`, `_sae`, `_logit_lens`, `_control_vector`, `_phrase_ban`, `_prompt_logprobs` | 28 | 645 | 19 | 7 | 20 | prefill 9, scheduler 8, core 4 |
| scheduler | `engine_scheduler`, `_kv_swap`, `_metrics_snapshot` | 28 | 1814 | 67 | 20 | 11 | init 7, prefill 6, sampling 6 |
| decode graph | `engine_graph_decode`, `_decode_pipeline` | 23 | 1016 | 52 | 13 | 13 | scheduler 10, core 5, init 5 |
| init | `engine_init_resolver`, `_kv_cache_init`, `_weight_upload`, `_workspace_warmup`, `_kv_replan` | 22 | 1882 | 94 | 11 | 14 | core 14 |
| sampling / stop | `engine_sampling_stop` | 22 | 657 | 26 | 1 | 18 | prefill 18, decode graph 11, speculation 11, scheduler 9 |
| prefill | `engine_prefill`, `_prefill_ragged` | 10 | 1264 | 48 | 5 | 1 | scheduler 1 |
| inline (header bodies) | `engine.h` | 54 | - | - | - | 19 | 49 of them public accessors |

Fields by clusters touching them: 109 one, 60 two, 17 three, 34 four or more, 4 none. The 34
shared ones are the coordination state (`runtime_config_`, `model_`, `kv_manager_`, `executor_` in
all 9 clusters; `ssm_state_`, `kv_cache_raw_` in 8).

## Rules for every step

| rule | why |
|---|---|
| component held **by value** in `Engine`, no pimpl, no virtual call on the decode path | F-24: pimpl adds an indirection on the decode path for a measured 42 % ceiling of churn |
| shared state reaches a component as one `EngineServices` struct of references (the 4+-cluster fields), bound in `Engine`'s member initializer (references to the owning members) | a back-pointer to `Engine` would keep the coupling the split removes |
| the component's own fields move with it; a field 2-3 clusters touch stays on `Engine` until its last user moved | `own` column above |
| callers outside `src/runtime/` go through `engine.<component>()` accessors, no forwarding methods left on `Engine` | a forwarder keeps the count |
| acceptance: pin lowered by the measured count, `make dev-test`, `make verify-fast` inside the perf gate (8 % decode / 8 % prefill), check-degeneration battery, `make check-alloc-interpose` when a buffer moves | behaviour-neutral refactor |
| the component lives in `src/runtime/<component>/` (its header and TUs, file prefix kept: `steering/steering_cfg.cpp`), moved in its step's PR; step 2 moved after #3470 (owner 2026-12-02) | the folder is the boundary the split draws; a prefix-less name clashes (`lora/control_vector.cpp`) |

## Steps

| # | step | moves | Engine after (estimate) | size |
|---|---|---|---|---|
| 1 | ~~counter getters -> `EngineMetricsSnapshot` (14: `kv_pool_floored`, `kv_pressure_rejections`, `kv_swaps_out`, `mixed_decode_steps`, `ragged_prefill_max_seqs` + `reset_`, `kv_pool_growths`, `prefill_graphs`, `streaming_kv_auto_enables`, `streaming_kv_evicted_blocks`, `graph_repromotions`, `prefix_cache_evictions`, `decode_graph_replays`, `graph_demotion_reason`); `kv_host_spill()` has no caller: delete~~ DONE 2026-12-02 (#3469): 12 getters into fields, `ragged_prefill_max_seqs` + `reset_` stay (per-wave test reset) | 13 | 319 measured | S, 32 call sites |
| 2 | ~~steering -> `RequestSteering` (CFG, SAE, logit lens, control vector, phrase ban, prompt logprobs): 20 exported hooks collapse to per-phase calls (admit, prefill logits, tick, append, release)~~ DONE 2026-12-02 (#3470): CFG, SAE, lens, control vector, prompt logprobs into `runtime/request_steering.h` (`steering_*.cpp`), `EngineServices` holds references to the owning members; lens + SAE collect is one call; CFG admit/tick return actions (`Engine::cfg_tick_` applies them), `Engine::control_vector_set` keeps the graph re-capture. Phrase ban stays: it calls `should_stop`, think state, penalty history, KV rollback and the pipeline drain, so it moves with step 5 | 20 moved, `sae_width` (no caller) deleted, `steering()` and the `cfg_tick_()` glue added: -19 | 300 measured | M |
| 3 | model adapters -> `Qwen3VlFrontend` (21 + 5 vision accessors), `InklingRuntime` (16); audio/embed (4) join the frontend or stay. PARTIAL 2026-12-02: M-RoPE binding -> `qwen3vl/mrope_binder.h` (6 methods, 5 fields, init preallocation as `reserve`), 300 -> 294; `EngineServices` moved to `runtime/engine_services.h` (+ `rt`), one `services_` shared by the components. Image/video/audio intake -> `media/media_frontend.h` (18 methods, 8 fields, the warmup tower block as `init`; callers use `engine.media()`), 294 -> 278 measured. Inkling2 vision tower + the dispatch (`preprocess_image_qwen`, `image_tokens_of`, `has_qwen_vision`, `vision_family`, `has_vision`; 8 methods, 1 field) join `MediaFrontend` (`media/media_inkling.cpp`), 278 -> 270 measured. Open: the Inkling2 engine plumbing (limits, slots, snapshots, pool, context: 13 methods on `executor_`, `kv_manager_`, `recurrent_snapshots_`, `scheduler_`); the name `InklingRuntime` is taken (`exec/`) | 41 + 5 | ~241 | M, two PRs |
| 4 | speculation -> `SpecDecoder`, three PRs: (a) n-gram, recycle, stats, constrained, sampled; (b) MTP, head graph, DSpark, MTP batched; (c) batch verify, capture, buffers. PARTIAL 2026-12-02: (a) -> `spec/spec_decoder.h` (`spec_decoder.cpp`, `spec_stats.cpp`, `spec_constrained.cpp`, `spec_sampled.cpp`): 15 methods (model-capable gate resolved at init with explicit inputs, suffix index, re-arm, miss burst, recycle table + feed, sampled/constrained/mc refusals, constraint probe, verify-sampling arm, stats record + log), 5 fields (`spec_stats_`, `spec_suffix_idx_`, `spec_recycle_`, `spec_probe_row_`, the capable flag); callers use `engine.spec().stats()` (`spec_stats()` replaced by `spec()`): -14, 270 -> 256 measured. Stay on `Engine` until (b)/(c): `step_spec_verify_` (buffers, capture, MTP, DSpark, KV, stop), `spec_verify_gate_refusal_` / `_gates_ok_` (MTP binding, think budget), `spec_burst_launch_ok_` (decode graph, step 6), `spec_verify_abandon_` (state scratch). PARTIAL (b) 2026-12-02: MTP head, head graph, MTP batched -> `spec/mtp_drafter.h` `MtpDrafter` (held by `SpecDecoder`, `spec_.mtp()`; `spec_mtp.cpp`, `spec_mtp_workspace.cpp`, `spec_mtp_decode.cpp`, `spec_mtp_batched.cpp`, `spec_mtp_head_graph.cpp`), DSpark -> `SpecDecoder` (`spec_dspark.cpp`), `spec_ngram_enabled_` / `spec_any_drafter_enabled_` / `spec_drafter_state_` -> `SpecDecoder`: 12 fields; the per-step MTP accuracy block of `step_decode_forward` -> `MtpDrafter::track_decode`; `bv_` passed in explicitly; callers use `spec().mtp()`: -37, 245 -> 208 (256 -> 219 before step 6) measured. Stay on `Engine`: `enable_mtp_spec_decode` and `init_dspark_` glue (state scratch prewarm, batch clamp of `rt_` and the scheduler), `spec_verify_gate_refusal_` / `_gates_ok_` (think budget, `ssm_state_`; MTP read via `spec_.mtp().holds_eager`). PARTIAL (c) 2026-12-03: staging buffers, hybrid state scratch, captured verify chunk, batched-verify state -> `spec/spec_verifier.h` `SpecVerifier` (held by `SpecDecoder`, `spec_.verifier()`; `spec_verify_buffers.cpp`, `spec_verify_capture.cpp`, `spec_batch_verify.cpp`), the buffer fields as one `SpecVerifyBuffers` struct (`verifier().bufs()`); `enable_mtp_spec_decode` -> `spec().enable_mtp`, `spec_capture_fidelity` -> `spec().verifier().capture_fidelity()`, scratch prewarm, abandon and batch draft -> `SpecDecoder`; 21 methods, 34 fields; `EngineServices` + `ssm_state`: -21, 208 -> 187 measured. Stay on `Engine`, 10 methods of glue until step 5/6: the drivers `step_spec_verify_` / `step_spec_verify_batched_` (emit through `should_stop`, `track_think_state`, `finish_request`; penalty upload and history slots, stop mask, banned tokens, `fill_recurrent_state`), `spec_verify_gate_refusal_` / `_gates_ok_` and `batch_verify_refusal_` (think budget), `spec_burst_launch_ok_` and `pipeline_yields_` (decode graph pool, async runner, RR cadence), `bound_verify_adopt_slot_` (`recurrent_slot_of_`, parked loop), `recurrent_slot_for_` (phrase ban), `init_dspark_` (writes `rt_`, the scheduler) | 74 + 9 inline | ~158 | L |
| 5 | ~~sampling / stop / snapshots -> `StopAndSnapshot` service: 18 of 22 methods are called by 6 clusters, so it takes its inputs explicitly; phrase ban (8, from step 2) joins it~~ DONE 2026-12-03: `stop/stop_and_snapshot.h` (`stop_think.cpp`: stop, think state, sampling params, penalty upload; `stop_vocab.cpp`: banned list, think ids, whitespace and stop masks as `init_vocabulary`; `stop_slots.cpp`: slot allocator, admission gate, warmup trim, `fill_recurrent_state`; `stop_snapshots.cpp`: hybrid, transcript and SWA snapshots; `stop_phrase_ban.cpp`); 32 methods moved (`build_banned_token_list`, `banned_tokens_device_`, `token_is_whitespace`, `think_closer_available`, `banned_token_ids`, `recurrent_slot` included), fields: the stop vocabulary (`StopVocab`), penalty upload buffer, free slot list, SWA store + slab, phrase slabs + scratch; callers use `engine.stop_snapshot()`. `EngineServices` + `ssm_state`, `recurrent_slot_of`, `recurrent_snapshots`, `chat_template` (4+ clusters, stay on `Engine`). Engine glue: `phrase_after_append_` (pipeline drain + penalty-history resync before `phrase_rewind`), `snapshot_inputs_` (chunked prefill, C-API picture, prefill grid), `decode_append_row_` / `decode_kv_exhausted_` (finish, cancel): 187 -> 157 (208 -> 179 before 4c; `Engine::recurrent_slot_for_` and the phrase-ban copy became `StopAndSnapshot::decode_slot`) measured. Open: `Engine::recurrent_slot_for_` (`engine_spec_buffers.cpp`, step 4c) repeats the slot rule of `stop_phrase_ban.cpp` | 30 | ~128 | M |
| 6 | ~~decode graph pipeline -> `DecodeGraphRunner` (async graph loop, block-table patching, constrained pipeline)~~ PARTIAL 2026-12-02: state and device half -> `decode_graph/decode_graph_runner.h` (`decode_graph_runner.cpp`, `decode_graph_pipeline.cpp`): pipeline row/batch gates, gate log, staging, KV pre-booking + chained forward, chained-row sampling state, async-loop tables (stage, rearm refresh, adopt, release), `prepare_graph_loop`, loop gate, constrained teardown, MoE decode-cache coverage; 11 methods, fields 207 -> 193 (`bd_pipe_` + staging, `cpipe_`, async tables); `EngineServices` + `kv_manager`, `kv_cache`, `decode_batch_pool`, `offload_mgr`, `swa_sizing_active`; 256 -> 245 (270 -> 259 before 4a) measured. Open, 12 methods of Engine glue: the launches and host steps call sampling/stop (`fill_sampling_params`, `should_stop`, `track_think_state`, `think_end_due_`, `think_closer_pending_`, `upload_penalties`, `fill_recurrent_state`), core (`finish_request(_release_)`) and speculation (`mtp_carry_rows_`, `pipeline_yields_`); `async_graph_runner_` and its request/park fields are shared with speculation and the scheduler; `build_graph_config`, `banned_tokens_device_` read the stop/think vocabulary. They follow step 5. DONE 2026-12-03 (second PR): pipeline enqueue, entry, chain check, collect (`decode_graph_pipeline.cpp`), loop config, launch, rearm, harvest, abandon (`decode_graph_loop.cpp`), constrained launch and tick (`decode_graph_constrained.cpp`) -> `DecodeGraphRunner`, which binds `StopAndSnapshot&`, `MtpDrafter&`, `MropeBinder&` at construction (`stop_` now declared before `graph_`); the async-loop fields (runner, request, pending tokens, cursor, park, delivered count) -> `graph_.loop()`; finishes come back as an out-param (`resume_loop`, `step_constrained`), Engine calls `finish_request`; the init-time pool views, SWA burst cap and `experts_on_host_` reach the launches as `LaunchInputs` (`Engine::launch_inputs_`, one place for step 7 to re-point); `engine_graph_decode.cpp` deleted; runner 41 member functions; -9 +1, 157 -> 149 measured. Stay on `Engine`: `step_decode_pipeline_`, `pipeline_run_deferred_releases_`, `drain_decode_pipeline`, `abandon_decode_pipeline` (run `finish_request_release_`; the pipeline yield is spec glue), `graph_burst_holds` (test hook), `launch_inputs_`; `decode_graph_pool_` + capture high-water arrays (scheduler, spec, warmup, core, metrics) | 23 | ~113 | M |
| 7 | init resolvers -> `EngineInitPlan` (resolve phases on a plan struct; last, because it writes the fields the components above own) | 22 | ~91 | M |

Left on `Engine` after step 7: scheduler 28, prefill 10, core 29, ~25 public accessors, plus one
accessor per component (7): ~98. Under 100 but over the 60 threshold; a scheduler/prefill split is
decided after step 7 on the same map.

Order: steps 1-3 have the fewest shared fields per method and no hot-path call sites beyond hooks;
4 is the largest and gets three slices; 5-7 touch the decode step and run last.

## Appendix: cluster table

```
python3 tools/analysis/class_split_map.py Engine src/runtime/engine.h \
  --cluster speculation='engine_spec_|engine_dspark' \
  --cluster steering='engine_(cfg|sae|logit_lens|control_vector|phrase_ban|prompt_logprobs)\.' \
  --cluster init='engine_(init_resolver|kv_cache_init|weight_upload|workspace_warmup|kv_replan)\.' \
  --cluster decode_graph='engine_(graph_decode|decode_pipeline)\.' \
  --cluster prefill='engine_prefill' \
  --cluster scheduler='engine_(scheduler|kv_swap|metrics_snapshot)\.' \
  --cluster sampling_stop='engine_sampling_stop\.' \
  --cluster model_adapters='engine_(inkling|qwen3vl|audio|embed)\.' \
  --cluster core='engine\.cpp'
```

`GraphExecutor` (327, pinned) gets its own map and plan after step 2 here.
