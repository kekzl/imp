<!--
layer: L3
audience: agents
verified: 2026-12-02
commit: cbb96863
-->

# src/runtime - engine, scheduler, config, KV

Admission, continuous batching, KV allocation, CUDA-graph capture, config surface.

## Invariants

- `RuntimeConfig` (`config.h`) is the only config surface, one per engine, no process-global config. Env vars seeded in `config.cpp` only (list: root `CLAUDE.md`).
- Its 7 dispatch sections are `cfg::SectionBox` (`rc.gemm->key`, `*rc.gemm`): a TU that reads one includes `core/config/<section>.h` itself (B-123).
- Unknown `--set` key = error.
- Internal errors throw; `src/api/imp_api.cpp` translates to `ImpError`. No status returns.
- Never size from a live `cudaMemGetInfo` reading.
- A request ends through `Engine::cancel_request` (server, C API, warmup) or `finish_request`; no caller frees its KV or slot by hand. A new id-keyed table is a row in `request_tables.h`.
- A component split off `Engine` (B-172, `docs/plans/2026-12-02-engine-split.md`) lives in `<component>/`, held by value, and reads engine state through `EngineServices` (references), never an `Engine*`.

## Entry points

- `engine.cpp`: lifecycle, suspend/resume, top-level step
- `engine_scheduler.cpp`, `scheduler.cpp`: admission, continuous batching
- `engine_prefill.cpp`, `engine_prefill_ragged.cpp`: prefill; `engine_decode_pipeline.cpp`: pipelined batched decode release glue
- `engine_kv_cache_init.cpp`: KV block geometry, pool sizing
- `cuda_graph.cu`: capture and replay
- `config.h` / `config.cpp`: every key with default and rationale
- `steering/`: `RequestSteering` (CFG, SAE, lens, control vectors, LoRA, prompt logprobs); `qwen3vl/`: `MropeBinder`; `media/`: `MediaFrontend` (image, video, audio, Inkling2 tower); `spec/`: `SpecDecoder`, `MtpDrafter`, `SpecVerifier` (n-gram, MTP, DSpark, verify); `decode_graph/`: `DecodeGraphRunner` (pipeline, async loop, constrained); `stop/`: `StopAndSnapshot` (stop, think, sampling, recurrent slots, snapshots, phrase bans); `init/`: `EngineInitPlan`; `kv_pressure/`: `KvPressure` (StreamingLLM valve, KV swap); `output/`: `OutputCapture` (embeddings, scores, perplexity, encoder, constraint pool); `inkling/`: `InklingServing` (Inkling2 pool, slots, snapshots); `prefill/`: `RaggedPrefill` (ragged prefill, mixed riders); shared state: `engine_services.h`

## Test

CPU tests: `make dev-test`, new ones in `test-core`. KV, graphs, scheduling: `make verify-fast` before shipping (CI has no GPU).

## Pitfalls

- `runtime.prefill_graph` (default `true`) covers serial offset-0 prefill only, not ragged. Eager: legacy host-args MoE prefill, KV dtypes other than F16 / calibrated FP8 (`engine_prefill.cpp`). Other prefills replay only FFN/MoE from per-(layer, padded rows) graphs (always on, `exec/ffn_graph_cache.h`). Source of truth: `config.h`.
- `kv_cache.swa_snapshot_mb` below one snapshot disables prefix caching entirely (worse than 0).
- A/B on anything sized off free VRAM: pin `runtime.max_batch_size`.

## Do not touch

Generated config docs: edit the inline comments in `config.h`.

## See also

[`docs/internals/MEMORY.md`](../../docs/internals/MEMORY.md) (VRAM, ownership, lifetime), [`docs/DETERMINISM.md`](../../docs/DETERMINISM.md).
