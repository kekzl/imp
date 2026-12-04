# ARCHMAP.md — code-derived architecture, ownership & hot-path map

Derived from source on 2026-06-24 (audit pass 2), not from prose. Where docs and
code disagreed it is noted. Companion to [`docs/architecture.md`](https://github.com/kekzl/imp/blob/1e4fad60bd9b8c5da7c0489a40a6ff44cc605614/docs/architecture.md) (narrative);
this file is the ownership/lifetime/hot-path slice an auditor needs.

## Layer order (`src/`)

Intended direction, an upper layer may include a lower one:

```
api > runtime > vision = audio > exec > lora > model > compute > quant > memory > core
```

This is an order, not a DAG the tree satisfies. With one node per layer the include
graph is a single 8-node strongly connected component; only `core` (includes nothing
outside itself) and `api` (a pure source) sit outside it. File-level include cycles: zero
(AUDIT_ARCH_2026 P0, Tarjan over the resolved include graph). On 2026-09-05 there were 88
backward include lines, 64 of them four dependency-free headers that sat in `runtime/` and
`compute/` by accident; dispatch #14 moved them to `core/` (`pdl.h`, `pdl_device.cuh`,
`process_diag.h`, `graph_diag.h`) and `storage_planner` to `exec/`, which left 24 lines:
six pre-dequant TUs that read the Engine-planned `VRAMBudget` (`executor.h` forward-declares
it so a `vram_budget.h` edit rebuilds 53 TUs, not 82) and 18 ordering decisions
(`memory <-> model`, `model <-> vision`, `vision <-> runtime`,
`compute -> model -> quant -> compute`) the scout's simulation shows no move repairs.
The 24 are pinned with reasons in `tools/layering_pins.txt`, and
`tools/check_layering.py` (CI group `layering`) fails on a new backward edge, a count above
its pin, or a stale pin.

- **core** — `Buffer`, `Tensor`, `cuda_raii.h` (`CudaStream`/`CudaEvent`, move-only),
  logging + `IMP_CUDA_CHECK*` macros, `ModelProfile` (centralized arch facts).
- **memory** — three layers since #1106 (design doc: [`docs/MEMORY_ARCHITECTURE.md`](https://github.com/kekzl/imp/blob/1e4fad60bd9b8c5da7c0489a40a6ff44cc605614/docs/MEMORY_ARCHITECTURE.md),
  findings log: root `AUDIT.md`). `backend.{h,cpp}` is the code that *should* be the
  only thing talking to the driver about memory (invariant I1). In practice I1 is
  a **ratchet, not an absolute**: `tools/check_alloc_sites.py` gates against
  `tools/alloc_allowlist.txt`, which grandfathers **74 files / 492 direct
  allocation sites** outside `src/memory/` (28 in `exec/`, 25 in `compute/`, 9 in
  `runtime/`). The list only shrinks and the gate fails in both directions — a new
  allocating file AND a listed file that stopped allocating — so the mechanism is
  sound; the absolute phrasing was not (2026-08-02 audit, F-13);
  above it the tier allocators `arena` (T2 engine-persistent), `block_pool` (T3
  fixed-block, now backs `KVCache`), `scratch_stack` (T4 forward-scratch) and
  `graph_slots` (T2 slot pool for the conditional-graph loop); `span.h` encodes in
  the type system which memory a captured graph may bake an address into
  (`StableSpan` vs `DeviceSpan`, passkey-enforced); `plan.{h,cpp}` (`plan_memory`)
  plans capacity without ever querying the device, `fake_backend` is the CPU-lane
  test seam, `alloc_interpose.cpp` sits behind `IMP_ALLOC_INTERPOSE` (default OFF).
  Still live from before: `KVCache` (paged, block_size 16) + `KVCacheManager` (block
  tables, LRU, prefix cache, pinning), `vram_allocator.cu`, `layer_offload.cu`.
- **quant** — GGUF Q4_0…Q8_0/Q*_K + NVFP4/FP8/INT8 dequant & quant kernels.
- **compute** — GEMM (cuBLASLt dense, CUTLASS grouped NVFP4 MoE), FA2 attention
  (`attention_fmha_sm120`), GDN, sampling, layernorm, MoE routing.
- **exec** — `GraphExecutor` (forward pass; intrinsically forward-pass-coupled —
  prior audit settled, do NOT split into runner classes), pre-dequant phases.
- **runtime** — `Engine` + scheduler (`engine_scheduler.cpp`), CUDA-graph decode
  (`cuda_graph_capture.cpp`, `cuda_graph.cu`, `engine_graph_decode.cpp`), spec-ngram, `RuntimeConfig`.
- **api** — `imp_api.cpp` C-ABI boundary (every `ImpError` entry point runs
  under `imp::api_guard()` or an inline try/catch; nothing throws across the
  ABI). Gated by `tools/check_api_guard.py` since AUDIT_ARCH_2026 G-10, when 4
  of 23 had no catch and this line said "all".
- **tools/imp-server** — httplib server, `handlers.cpp` (~4600 LOC, OpenAI +
  Anthropic), `BatchingEngine` (the HTTP→GPU bridge).

Layer note (revised 2026-08-02, audit F-10). The `compute/quant/memory → runtime`
edges are mostly instrumentation as described (`pdl.h` 7 files, `process_diag.h`
12). **`exec → runtime` is not**: 27 files, 22 of them `runtime/config.h` (1124
LOC). `RuntimeConfig` is declared in the top layer and drives dispatch in the hot
layer, which is *why* `process_diag` exists at all — see its header comment about
leaf utilities that cannot carry a config. The durable fix is a small
`DispatchPolicy` POD in `core/`, resolved once at init; until then this is the
largest live layering inversion. (The one `core → compute` edge was removed in
#1207 by making the cuda_static_reset hooks self-registering.)

## Concurrency / async model (HTTP → GPU bridge)

```
N httplib handler threads ──submit()──▶ pending_queue_ (queue_mutex_)
                                              │
                          single BatchingEngine::worker_loop thread
                                              │ exclusive caller of
                                   Engine::step() / add_request()
                                              ▼
                                   Scheduler → GraphExecutor (GPU)
```

- The worker thread is the **sole** caller of `Engine`/`Scheduler`, so those are
  effectively single-threaded. **No mutex is held across GPU work.** `state.mtx`
  guards only short state snapshots + `submit()`. The concurrency model is sound
  and is not the bottleneck (the previously-suspected "concurrency cliff" was a
  Python-GIL harness artifact — see MEMORY).
- Cancellation: HTTP disconnect → `sink.is_writable()` false → `server_req->cancel()`;
  worker checks `is_cancelled()` between steps and at stream loop top. **Gap
  (F-A2):** the non-streaming unbounded conditional-graph burst does not re-poll
  between device-side tokens.
- `worker_loop` wraps `step()` in try/catch — a host throw cancels the batch and
  recovers; (audit) now also probes device health to fail-fast on a poisoned context.

## Decode hot path (per token, batch≥1)

```
step() ─▶ step_decode() ─▶ [spec-ngram gate?] ─▶ build batch from sched_decode_batch_
        ├─ per seq: append_block if needed  (evict_lru under pressure — F-A1 guarded)
        ├─ step_decode_forward(valid_decode)
        │     └─ GraphExecutor::forward_logits  (CUDA-graph replay; bucketed by
        │        n_sequences-1 and pow2 max_blocks_per_seq)
        ├─ sample (mask applied here for json_schema/constrained)
        └─ touch(seq) at step end  ◀── (F-A1: too late; batch protected at eviction)
```

Decode is at the HBM ceiling (~341 tok/s on 30B-MoE NVFP4); the only wall-breaker
is speculation. Steady-state decode is allocation-free — measured, since #1107:
`0 cudaMalloc, 0 cudaMallocAsync, 0 pinned-host allocations while serving`
(`IMP_ALLOC_INTERPOSE=ON`, 15 requests, dense). It was 414 when first instrumented.

## CUDA Graph ↔ allocator coupling (the highest-leverage soundness invariant)

- **Address stability holds.** The batched-decode graph captures only
  `forward_logits(state,…)`. `state.block_tables` point into `decode_batch_pool_`
  (a fixed arena allocated once, `batch.cpp:158-202`); contents are re-uploaded
  each step, pointers stay put. `state.kv_cache` is the single persistent pool
  (`kv_cache.cu:42-49`). The graph bakes stable addresses; only buffer *contents*
  change. **It does not hold everywhere else**: `AUDIT.md` B9 and B13 record live
  counter-examples in this same dimension — `residual_meta_d_buf_` allocated and
  freed every decode step with its address baked into a replayed graph (safe only
  because the pool's release threshold is `UINT64_MAX`), and six grow-on-demand
  statics that `cudaFree` an address which is a live kernel parameter in an
  instantiated graph, with no invalidation hook. That is why `span.h` distinguishes
  `StableSpan` from `DeviceSpan` instead of leaving the rule to convention.
- **Batch-size change** → per-size graph pool keyed `n_sequences-1`. **max_blocks
  growth** → pow2 buckets → `cudaGraphExecUpdate`, full reinstantiate on failure.
- **Workspace arena vs dynamic KV are separated** by lifetime: workspace/persistent
  buffers are pre-sized to `max_tokens` at init *before* KV is sized against
  remaining free VRAM. **Since #1106 the weight/decode caches are built before the
  KV pool too, and the pool takes the MEASURED residual** (`engine_kv_cache_init.cpp`)
  — sizing KV first from an *estimate* of cache demand is what left the card at 0 MiB
  free and cost ~7x decode on gpt-oss-20b (#1103, `AUDIT.md` B23). Conditional-graph
  buffers are leased from the T2 `GraphSlotPool` (`memory/graph_slots.{h,cpp}`), with
  the old alloc-once + re-upload path kept as the decline fallback;
  `d_block_tables` keeps its capacity guard. The #683/#692 position off-by-one is fixed.
- Degraded-mode per-step `cudaMalloc` paths exist (`batch.cpp` raw upload, MoE
  `owns_memory`, `force_cublas_decode`) but are all OFF the live dispatch (init-pool
  fallbacks / debug flags); they would break capture if ever taken. **This inventory
  was incomplete** — interposed measurement found **414** device allocations per 15
  served requests from paths not listed here (`CudaGraphConditionalRunner::setup`
  allocating 13 device + 4 pinned buffers per burst, the per-launch banned-token
  upload, `calibrate_fp8_scale` scratch, and first-touch growth in the speculative
  verify path). Driven to **0** across #1106/#1107; `AUDIT.md` B28/B31/B33/B35.
  Read the census from `tools/check_alloc_sites.py` and an `IMP_ALLOC_INTERPOSE=ON`
  run, not from a list in a doc.

## Ownership / lifetime

- **`Model`** — `const Model*` in the executor; const-after-load, lock-free
  shareable by `shared_ptr` across contexts. The only mutations (`const_cast` in
  `pre_dequant_phase*`) run once at `init_kv_cache`, before any request.
- **KV blocks** — owned by `KVCacheManager`/`KVCache`; a `SequenceState` *borrows*
  via the `seq_id` block table. `free_sequence` is refcount-correct, idempotent,
  keeps pinned/prefix-cached blocks alive, handles `-1` StreamingLLM sentinels, and
  is called on completion, cancellation, and error. `lru_order_` holds **only live
  sequences** (finished ones are removed) — the fact underlying F-A1/F-A1b.
- **Device resources** — `core/cuda_raii.h` wrappers are move-only; a handful of
  managers still create streams/events raw with manual dtor cleanup (pass-1 C1;
  F-A13 fixed the weight-upload one; LayerOffload/ExpertLRUCache/GreenCtx parked).

## Determinism sources (catalog)

Gated by `[runtime] deterministic`: MoE permute/scatter atomics, top-k softmax
stats, cuBLASLt split-K. Documented exceptions: CUB top-k `>128`, `typical_p` smem
atomicAdd, GDN cross-context. **Audit gap (F-A9):** NVFP4 grouped-MoE CUTLASS GEMM
does not consult the flag (whether that is observable is unverified — see report).
