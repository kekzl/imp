<!--
layer: L2
audience: kernel-devs
verified: 2026-12-17
commit: dac576ea
-->

# imp Memory Architecture

Target: `sm_120a` (RTX 5090 / GB202, 32 607 MiB) SASS only (`compute_120f` PTX opt-in, C-012). No SM80/SM90 paths.

Design: five lifetime tiers (A2) over a three-layer stack (A3), a planner that never queries the device (A4), subsystem ownership rules (A5), a CPU-only test seam (A6), seven invariants I1-I7. Site census that motivated the design, the migration steps, and the full implementation/divergence log (B0, B1-B8, D1-D16): [`docs/archive/MEMORY_CENSUS_2026.md`](../archive/MEMORY_CENSUS_2026.md).

---

## A2. Lifetime taxonomy

Five tiers. Each gets exactly one allocator whose discipline makes that tier's failure mode structurally impossible.

| Tier | Lifetime | Allocator | Failure mode prevented | Address stability |
|---|---|---|---|---|
| T1 Model-resident | model load -> unload | bump arena, freed wholesale | per-object leak | stable |
| T2 Engine-persistent | process | bump arena | per-object leak | stable |
| T3 Pooled fixed-block | request-scoped, refcounted | free-list over one slab | external fragmentation | stable |
| T4 Forward-scratch | one forward pass | none: forward intermediates live in T2 executor workspaces (`ScratchStack` removed 2026-10-16, 0 users) | - | stable |
| T5a Transient host-staging | load only | ordinary host alloc | surviving load | n/a |
| T5b Engine-persistent pinned host | process | `PinnedBuffer` / `HostRegistration` | per-object leak, asymmetric unregister | n/a |

Corrections the site census (archive A1.7) forced:

| Correction | Why |
|---|---|
| T5 splits a/b | 26 pinned-host sites are reused every decode step, so T5a's "load only" discipline could not hold them; moved to T5b |
| T5b holds the largest host buffer | Qwen4-35B-A3B: `NGramTable::start_device_copy` copies the 19.1 GiB PLE n-gram table into one mapped `PinnedBuffer` when `runtime.max_batch_size > 1` and host RAM fits it (`populate_fits`); else batched decode gathers on the host and the decode pipeline stays off |
| T1 and T2 need separate arenas | `server.model_swap` unloads/loads without a process restart: T1 releases wholesale at swap, T2 survives it |
| T3 is a group of pools, not one | KV runs two block groups (global + SWA); SSM state and recurrent snapshots are separate fixed-stride slabs. One `BlockPool` class, four instances (stride is a runtime constructor argument, not a template parameter) |

No tier holds the library reservation: not imp's memory, a **charge** the planner subtracts before distributing anything (A4). Per-request `cudaMallocAsync` traffic (`runtime/decode_graph/`, `runtime/prefill/`) is logically T4; since 2026-09-07 it is one T2 pool carved at init (`Engine::init_serving_metadata_pool_()`, `runtime/serving_metadata_layout.h`), the driver calls remaining only as the fallback for a pool that failed to allocate.

---

## A3. Layer design

| Layer | Responsibility | Not responsible for |
|---|---|---|
| L3 Handles | typed RAII ownership, stability in the type system | sizing, policy, physical acquisition |
| L2 Allocators | one per lifetime tier (A2) | talking to the driver, deciding how much |
| L1 Backend | physical acquisition, phase guard, accounting | lifetime, tiering, policy |

All in `src/memory/`; nothing above L1 calls the driver.

### A3.1 L1 Backend: VMM or `cudaMalloc`

`cudaMalloc` backend for every tier; VMM backend for the KV block pool only (`kv_cache.growable`, `src/core/config/kv_cache.h`, default **on**; `growable_initial_pct` default **25** - commits a fraction at startup, grows at admission, capped so it cannot overshoot into a WDDM spill). `KVCache` owns layout, regions and block ids; `KVPoolGrowth` (`src/memory/kv_pool_growth.h`) owns commit, the grow-ahead worker and idle release.

| Decision | Reason |
|---|---|
| No VMM elsewhere | peak minus steady state is +190/+178/+200 MiB (archive A1.3); imp allocates once at init and holds until teardown, no churn to fragment against VMM's 2 MiB granularity and lifecycle cost |
| VMM for the KV pool | the pool must be sized before the weight caches exist, from a free-VRAM reading wrong by ~3.9 GiB (archive 0, F3/F4); `cuMemAddressReserve` the maximum KV the config could want, commit 64-256 MiB chunks on demand, decommit when idle |
| WSL2/WDDM spike: GO (2026-07-29, `tools/analysis/vmm_wsl2_probe.cu`, 24/24 checks) | 24 GiB reserve costs 0 MiB physical; commit granularity 2 MiB (not 64 KiB); base address invariant across an 8-chunk grow/shrink cycle; a graph captured over a fixed VA survives +1.5 GiB growth with the same checksum three times; decommit costs ~2x commit (~2.4-2.6 ms per 256 MiB) |
| Flex recurrent slots (`long_context_slots`, `src/memory/plan.h`; lazy SSM/GDN pool only) | an auto batch whose per-slot state keeps one `max_seq_len` sequence out of the pool plans 8 slots (`kLongContextAutoBatch`) and keeps the other slots as flex slots without a charge: `SSMState::ensure_slot` commits one only from VRAM the KV pool has not grown into (headroom + the prefill K/V gather kept), a request left short of KV blocks stops new flex commits (`Scheduler::kv_starved`), free ones are decommitted (`StopAndSnapshot::reclaim_flex_slots`) and the request is not cancelled while one still runs. Qwen4-35B-A3B-NVFP4 defaults on the RTX 5090 (32 GB), 2026-12-09, 8 slots vs 8 + 24 flex: c=32 x 300 tokens 1118.4 -> 3070.2 tok/s, TTFT p50 6439 -> 66 ms; advertised `max_seq_len` 800208 -> 759792 (240 MiB less free VRAM after init for 32 slots of buffers and graphs); a 745817-token prompt beside 28 running chats waited 32.4 s for 20 flex slots, 0 cancels |
| Window KV on demand (`swa_window_blocks`, `src/memory/kv_window_growth.cpp`; growable pool, auto batch) | the plan charges the windows of 8 slots, the id space holds all 32. The admission gate (`KVCacheManager::admit_window_slot`) backs four more sequences at a time from free VRAM above the headroom; short of that it drops free and cached blocks at the end of the pool, never blocks a sequence holds, else the request waits. A request short of KV blocks takes the unused windows back (`KvSwaTables::reclaim`) |
| Not `cudaMallocAsync` as the backend | imp already pins its default pool's release threshold to `UINT64_MAX` (a de-facto arena without an arena's guarantees); its reserved-vs-used split is a recurring accounting-confusion source |
| Refused growth is not asked again per block (`cfg::kKvGrowRetryMs` = 100 ms) | a pool capped by free VRAM below its ceiling took each block of a prompt off the prefix cache after one `cudaMemGetInfo` (Gemma-4 pp8192: 334-503 readings, 22.9-36.0 ms queue; pp15000: 920, 49.6-68.6 ms); a refused growth opens a 100 ms window in which `try_grow_to` and the grow-ahead tick skip the reading; a cancel decision (`try_grow_to_now`) still reads |
| Growth off the admission path (always on for a growable pool) | a synchronous growth was the request's queue time (34.8-64.7 ms on Qwen3-8B, `docs/audit/VLLM_GAP_2026_11_02.md`); a worker thread commits the next step (max(64, 25 %, the last admitted request, Gemma-4 fresh pp8192 queue 21.0-36.3 -> 0.1 ms)) once the free list drops below it, zeroes it on its own stream, the scheduler adopts it next round; same free-VRAM cap, same ceiling |

```cpp
// src/memory/backend.h - the ONLY place in imp that calls the driver.
class Backend {
public:
    virtual ~Backend() = default;
    virtual std::expected<Region, MemError> acquire(size_t bytes, Alignment a, RegionTag tag) = 0;
    virtual void release(Region&&) = 0;
    virtual std::expected<void, MemError> commit(Region&, size_t new_bytes) = 0;   // VMM only
    virtual void decommit(Region&, size_t new_bytes) = 0;
    virtual BackendStats stats() const = 0;
};
```

`Region = {void* base; size_t committed; size_t reserved; RegionTag tag;}`: move-only, the only type holding a raw device pointer obtained from the driver.

### A3.2 L1 phase guard (I2)

`enum class AllocPhase { Loading, Planning, Serving }` (`backend.h`), process-global, monotonic. Every acquisition entry point (`acquire()`, `acquire_growable()`, `commit()`, `commit_range()`) checks it before proceeding.

| Phase | Debug build | Release build |
|---|---|---|
| Loading / Planning | allowed | allowed |
| Serving | `IMP_LOG_ERROR` + `std::abort()` | `steady_state_allocations(tag)` incremented, `IMP_LOG_WARN` once per tag, request proceeds |

One deliberate exception: `Serving` is temporarily re-entered as `Planning` during `server.model_swap`, bracketed and logged. Growth is an acquisition too (#1649: `commit`/`commit_range` are guarded the same way): before this, a growable pool committing pages under load was invisible to the phase counter, the `--wrap` interposer and `check_alloc_sites.py` alike.

### A3.3 L2 Allocators

| Class | Tier | Discipline |
|---|---|---|
| `ArenaAllocator` | T1, T2 | bump; `reset()` frees wholesale |
| `BlockPool` | T3 | free-list over one slab; stride is a runtime constructor argument |

### A3.4 L3 Handles (I3, I5)

| Type | Guarantee |
|---|---|
| `DeviceSpan<T>` | non-owning view, may point at anything, cheap and copyable |
| `StableSpan<T>` | non-owning view whose address is stable for the region's lifetime; constructible only by a tier allocator (`detail::StableKey` passkey, friended to `ArenaAllocator`/`BlockPool`); widens to `DeviceSpan` implicitly, never narrows back, no raw-pointer constructor |
| `ViewOrOwned<T>` | move-only, a `StableSpan` view of a tier slice or a `DeviceOwned` private allocation, never both (`src/memory/view_or_owned.h`); replacing or `reset()` releases a private allocation exactly once and never frees a view; the setters return true when a held address moved, the caller bumps the graph epoch; 4 users: 3 in `GraphExecutor` (NVFP4 dequant workspace, small-M workspace and activation scratch) and the static `s_h_normed` (`src/runtime/spec/spec_mtp_decode.cpp`) |
| `BlockRef` | move-only, request-scoped KV reference; `~BlockRef()` decrements exactly once; `share()` is the only way to alias (explicit inc_ref) |
| `GraphSlotLease` | move-only lease over the T2 conditional-graph-loop slot pool; releases on destruction |

No kernel launch wrapper takes a `StableSpan` today: every arena take outside `src/memory/` is kept as a `StableSpan` member or local and unwrapped with `.data()` at the launch or call site (G3 = 0 since 2026-11-25), so the type carries the stability proof up to the launch, not into the kernel; what protects a captured graph against a moved buffer is one process graph epoch (`graph_epoch()`, `src/core/graph_epoch.h`): the owner of a moved buffer bumps it, every graph runner stores it at capture and compares it before replay (one integer compare per launch), and `tools/check_graph_stability.py` counts the sites that have neither (row I3 below). Ownership tagging is runtime, not compile-time: the arena carries a `RegionTag` and a `generation()` counter, so a stale pointer surviving an engine teardown (`server.model_swap`) is caught by an assert on the generation, not by the type system.

"A block cannot outlive its request" is not compile-time enforceable in C++: `BlockRef` makes an accidental copy a compile error; a request-scoped leak shows in `BlockPool::total_refs()` (`src/memory/block_pool.h`), a double release logs in `dec_ref`.

**Platform fact behind I4's other half:** within a process, free VRAM only ever decreases.

- After a load -> generate -> free cycle every CUDA-level release succeeds (async pool trims to 0, graph memory zero) but `cudaMemGetInfo` never recovers for the process's life, WSL2/WDDM does not hand a process's peak commitment back.
- "Live blocks return to baseline" is what criterion 4 checks; "device-used returns to baseline" is not achievable here by any allocator design.
- Bandwidth, not a `cudaMalloc` probe, tells resident from spilled (~1530 GB/s resident vs ~237 GB/s spilled).
- `cudaMemGetInfo` steps ~585 MiB above `nvidia-smi` once device used crosses ~24.5 GB, with no allocation behind it (plain `cudaMalloc` loop, `tools/analysis/wddm_memgetinfo_probe.cu`). `imp_vram_own_bytes` and every free-VRAM reading carry the step; an A/B straddling it moves ~585 MiB without a code cause.
- Qwen3.8-27B-NVFP4 default server with the MTP head, c32 vs `init_complete` (+4098 MiB own): 31 recurrent slots re-committed 2480, 4 batched-verify spares 320, KV grow-ahead 312 (all in the plan), MTP workspace taken after the plan 360 (a plan row since, taken before `init_complete`: [`qwen38_mtp_workspace_plan_2026_11_04/`](https://github.com/kekzl/imp/tree/d53d594b/docs/audit/qwen38_mtp_workspace_plan_2026_11_04)), the WDDM step 585, residual 41. Serving allocates nothing else (interposer 0, CUPTI = slot commits): [`docs/audit/qwen38_c32_serving_vram_2026_11_04/`](https://github.com/kekzl/imp/tree/d53d594b/docs/audit/qwen38_c32_serving_vram_2026_11_04).

---

## A4. The planner

| Problem the old pass has (`compute_vram_budget()`, `src/runtime/vram_budget.cpp`) | Consequence |
|---|---|
| Dominant input is a live `cudaMemGetInfo`, read after weights upload, before caches build | KV pool sized against a number that still contains ~3.9 GiB of library reservation claimed later |
| Pre-dequant phases re-derive their own reserve from live free VRAM again | #1100: cache bytes counted twice against the same headroom |
| A physical `cudaMalloc` balloon held across `init_weights`, released before phase 3 | hid bytes from the KV planner instead of ordering the build correctly (deleted, archive B0 6.6) |
| Six incident-driven clamps stacked on the result | `target_blocks`, `max_fit_blocks`, `min_kv_blocks`, `kv_fraction` cap (1.0 = off since B-29f), SWA batch charge, `#1103` headroom floor (= the 4 % allocator headroom since B-29f) |

```cpp
// src/memory/plan.h - current fields, condensed
struct PlanInput {
    ModelShape model; FeatureSet features; ConcurrencyLimits limits;
    LibraryReserve library;          // pin, else measurement cache, else per-host default (plan.h)
    size_t budget_bytes;             // --vram-budget, or the device total
    size_t context_bytes;            // CUDA primary context + driver (measured, ~1679.6 MiB)
    size_t forward_scratch_bytes;    // T4 high-water: a recorded warmup, else a conservative estimate
    size_t engine_persistent_bytes;  // workspaces, cuBLASLt + own-GEMM scratch, graph buffers
};
struct MemoryPlan {
    size_t model_resident;      // T1: weights + mandatory weight caches
    size_t optional_caches;     // rest of the weight-cache demand, granted above the KV floor
    size_t engine_persistent;   // T2
    size_t forward_scratch;     // T4
    KvPlan kv;                  // blocks, bytes, below_floor (loud, not silent, on underflow)
    std::vector<PlanLine> pools;         // SWA group, SSM state, recurrent snapshots, ...
    size_t library_reserve; size_t context_reserve; size_t total() const;
    std::vector<PlanLine> lines() const;  // every line item, largest first - the VRAM audit table body
};
PlanResult plan_memory(const PlanInput& in);   // pure, deterministic, never touches the device
```

| Property `plan_memory()` has that the old pass does not |
|---|
| Never calls `cudaMemGetInfo`: only capacity input is `budget_bytes`; testable on the host with no GPU; same config gives the same plan on every boot |
| Allocation follows tier order (library reserve -> T2 -> T1 + weight caches -> T3 -> KV), computed residual, no balloon |
| Fails at load time with an itemised report (`PlanFailure::report()`: every line plus the three largest levers), never mid-generation |

`--vram-budget <mb>` (`tools/imp-cli/args.cpp`) still installs a process-wide cap via `vram_budget_install()` (`src/memory/vram_query.h`): `free' = min(free_now, budget - my_used)`, its own header calling it "best-effort hard cap, not an OS limit ... leave ~1 GiB of real headroom." `plan_memory()`'s `budget_bytes` is fed from the same distributable-VRAM probe (`runtime/plan_shadow.cpp`), so the plan's report is bounded by it even though the plan itself never calls `cudaMemGetInfo`.

---

## A5. Subsystem boundaries

| Subsystem | May hold | Must request | Must never touch |
|---|---|---|---|
| `compute/` | nothing | buffers as `StableSpan`/`DeviceSpan` parameters | any allocation API; static workspace |
| `exec/` | T2 workspace handles | workspaces from the T2 arena | driver calls; `cudaMallocAsync` |
| `model/` | T1 weight handles | the T1 arena | KV, workspaces, driver calls |
| `quant/` | T1 cache handles | the T1 arena, budgeted by the plan | live free-VRAM queries |
| `runtime/cuda_graph.*`, `runtime/decode_graph/` | graph + exec objects | `StableSpan` for everything captured | allocation inside a capture region |
| `runtime/` | the plan, the allocators, the phase | - | per-request driver allocation |
| `vision/` | T1 tower + T2 staging | T1 + T2 | KV, executor workspaces |
| `api/` | nothing device-side | - | everything |

### A5.1 Paged KV + prefix cache + pinning

A KV block has **two** refcount holders, not three (COW-fork does not exist, archive A1.6): `seq_blocks_[seq_id]` (an active sequence's positional block table) and the cached LRU (`cached_blocks_lru_`, the content-addressed prefix cache; holds a `BlockRef` per entry). `KvPinSet` (`src/memory/kv_pin_set.h`, `pinned_blocks_`/`pin_refcount_`) is an **eviction-policy overlay**, not a holder: a pinned block stays alive because the cached LRU already holds it at count 1, pinning only stops `reclaim_cached_block()` rotating past it.

**Rule: the `BlockPool` owns the memory; nobody else does.** A block returns to the free list when and only when its last `BlockRef` is destroyed.

- `free_sequence()` moves its reference into the cache or lets it drop, no "skip the free" branches.
- StreamingLLM eviction (`evict_middle_blocks()`) must keep the block-table *length* for kernel positional alignment, so `seq_blocks_` holds a `KvSeqBlocks` per sequence (`src/memory/kv_seq_blocks.h`, a `std::vector<BlockRef>`), an empty `BlockRef` the hole.
- `KVCacheManager` keeps the tables and the cached LRU; hash bindings live in `KvBindingIndex` (`src/memory/kv_binding_index.h`), SWA-group tables in `KvSwaTables` (`src/memory/kv_swa_tables.h`), neither holds a `BlockRef`.

**The KV-pressure valve counts reclaimable blocks (#1879).** Until 2026-09-03 the "pool over 90% full" check compared the free list against the blocks live sequences hold, so a pool one third full of reclaimable prefix-cache blocks read as full and every wave after the first ran eager (measured: 2387 -> 1458-1485 tok/s aggregate). Fixed by adding `num_reclaimable_cached_blocks()` to the comparison.

[PROV: commit=008df44e date=2026-09-03 hw=RTX5090 model=Llama-3.2-3B-Q8_0 quant=Q8_0 cuda=unknown
       path=gguf kv=F16 cmd=`tools/analysis/prefill_cap_conc_ab.sh` (32 streams, 1000-token prompts,
       3 waves, fresh server per arm) n=1 per arm note=numbers from the #1879 PR body]

### A5.2 CUDA graph pool

| Pool | Keyed by | Bound |
|---|---|---|
| `decode_graph_pool_[64]` | `n_sequences - 1` | `kMaxGraphPoolSize = 64`, fixed array |
| `SerialPrefill::graphs_` (`PrefillGraphCache`) | (chunk_len, blocks, KV calibration generation, recurrent slot) | one per prompt length up to `runtime.prefill_graph_prewarm` (32) plus one shared; Gemma-4 ~4.7 MiB each |
| `DecodeGraphRunner::loop().runner` | - | 1 (conditional-node loop) |
| `SpecVerifier::graphs_` | `(n_tokens, ctx_capacity, rec_slot, group rows)` | uncounted, ~1950 execs at `--max-batch 64`; cleared wholesale by `SpecVerifier::free_graphs()` |
| `mtp_head_graphs_` (`runtime/mtp_head_graph.h`) | (fed rows, requests, chain, draft draw `top_k`) | `kMtpHeadGraphMax = 384` (19-24 held on Qwen3.8-27B-NVFP4 A/B servers, own peak +20 MiB); kernel and memcpy nodes only, no graph-pool allocation |

`cudaDeviceGraphMemTrim`: measured 2026-07-29, `used=reserved=high_since_serving=0 MiB` after 12 serving requests - no captured region allocates today, so the trim calls in `cuda_graph_capture.cpp` and `cuda_graph.cu` are dead code and graph memory is not part of the residual.

### A5.3 cuBLASLt / own-GEMM workspaces

Shared from the T2 arena, sized by the plan, per-process (not per-handle, not per-stream: one compute stream plus one prefill stream).

- `src/compute/gemm.cpp`'s two statics (64 MiB workspace, 32 MiB bench scratch) moved to T2.
- The grouped-GEMM reserve was guesswork at 512 MiB against a measured 152 320 B (170 SMs x 896 B persistent-scheduler state), then 1 MiB, freeing 488 MiB on every MoE model; since #2929 the own grouped NVFP4 GEMM takes 64 KiB host-args staging (`kGroupedNvfp4StagingBytes`, `src/compute/gemm_grouped_nvfp4_tile.h`) and no workspace (per-CTA tensormaps sit in the static `__device__` array `g_maps`). The grouped decode GEMM (`src/compute/gemm_grouped_nvfp4_decode.cu`) adds a static 256 KiB `g_dec_maps` (256 CTAs x 8 slots x 128 B) and writes the down-projection NVFP4 input into the idle FP16 `moe_.expert_up` buffer (`gemm_grouped_nvfp4_decode_act_bytes` checked against its size).
- The lazy CUTLASS growth path (`cudaFree`+`cudaMalloc` at GEMM time, unsafe under graph capture) is deleted; since the CUTLASS GEMM left (2026-10-31) the NVFP4 GEMM workspace is the own tile's stream-K partials, `gemm_tile_streamk_workspace_bytes()` (SMs x 64 KiB), shape-independent.
- The FP32 LM head (`gemm_nvfp4_tile_f32`) shares that workspace; without it the tile runs data-parallel.
- A workspace exists only for a path the default dispatch runs (#2716): no cuBLAS S-matrix when FA2 serves every layer (hd 64 incl. learned sinks, 128, 256); no MoE batch dequant buffer when the own grouped NVFP4 GEMM (NVFP4/MXFP4 experts, `classify_moe_experts`) or the MoE IMMA kernel (K-quants except Q8_0) serves every expert, a decline dequants into a `vram_alloc` temporary; MMVQ scratch one row, every GGUF strategy is `m_is_one`.

### A5.4 Vision tower

Resident: loaded during `init_features()`/warmup whenever `--mmproj` is given, or always when the checkpoint carries its own tower (Qwen3-VL).

- Measured cost: +1610 MiB at `04_features` on the gemma-3-4b pair (archive A1.4).
- `runtime.vision_max_patches` (default 4096, ~1024x1024) bounds the image-token budget every encoder workspace is sized from, a hard ceiling: an oversized image is scaled down rather than refused.
- Muse Glimmer: tower 1650.6 MiB (checkpoint bytes, MXFP8 + NVFP4) + workspace 240.4 MiB at 4096 patches, planned at init, committed on the first picture (`vram.lazy_commit`).
- **Kept resident by design:** lazy loading would allocate ~1.6 GiB *while serving* on the first image (an I2 violation) and would need admission control for a memory event unrelated to request size.

### A5.5 Speculative decoding

Draft/verify staging and `SpecVerifier::graphs_` are T2, sized by the plan from `kSpecDraftK`/`ngram_k_max`/MTP depth, invalidated together. Per-request spec toggling must not resize anything: buffers are planned for the config's maximum `k` and stay unused when a request does not qualify.

MTP draft workspace (head KV slots, batched-feed scratch, carry, post-norm feed rows; on the bound verify lane the NVFP4 copy of a dense head body and its small-M scratch, Qwen3.8-27B 236.0 MiB):

- Plan row `MTP draft workspace`, priced by `mtp_workspace_bytes()` (`src/compute/mtp_workspace_bytes.h`, CPU) when `speculative.mtp_k > 0` and the head is uploaded.
- Taken inside `Engine::init` before the Serving phase (`MtpDrafter::take_planned_workspace`, `src/runtime/spec/spec_mtp_workspace.cpp`); audit pool `mtp_workspace`, and `MtpDraftWorkspace::device_bytes` must equal the row or enable logs a WARN.
- Before this row it was allocated after the plan (Qwen3.8-27B-NVFP4: +360 MiB past `init_complete`, [`docs/audit/qwen38_c32_serving_vram_2026_11_04/breakdown.txt`](https://github.com/kekzl/imp/blob/d53d594b/docs/audit/qwen38_c32_serving_vram_2026_11_04/breakdown.txt)).

### A5.6 Weight forms: one resident copy

- A second form of a weight stays only while a default path reads it: Q8_0 planes free the source, Q4_K and FP8 prefill from their own bytes, GDN prefills on its FP8 decode rows (`gemm.mxfp8_gdn_proj_prefill`), GGUF dense keeps no SfAtom.
- Per-PR numbers (#2711-#2717): root `AUDIT.md`, 2026-10-14.
- Freed bytes return only through a release-on-free pool; a planner credit lands after the weight-cache reserve or the KV ceiling falls (#2712).

---

## A6. Testability

`Backend` is the substitution seam. `FakeBackend` allocates host memory (`std::aligned_alloc`) and hands out the same `Region` type, so the allocator stack, the planner and the refcount logic run on CPU-only CI (`ctest -L unit`, no GPU runner).

| `FakeBackend` provides |
|---|
| Configurable capacity: budget-exhaustion paths testable without a 32 GiB card |
| Full allocation journal: `(seq, phase, tag, bytes, op)` per acquire/release/commit/decommit |
| Poison-on-release (`0xDE`): use-after-free becomes a deterministic data comparison, not a GPU fault |
| Injectable failure (fail the n-th acquisition): exercises rollback paths hand-written per call site otherwise |
| Growth simulation for the VMM path: commit/decommit succeed or fail on command; asserts the base address never changes |

| # | Invariant | Test shape |
|---|---|---|
| V1 | Conservation | journal replay: sum(acquired) - sum(released) == live bytes, after every op |
| V2 | No allocation in `Serving` | synthetic decode loop; journal has no acquire with `phase == Serving` |
| V3 | Arena resets free wholesale | after `reset()`, live bytes attributable to that arena == 0 |
| V4 | Block pool conservation | randomised churn; free_count + live refs == num_blocks, always |
| V5 | Refcount balance under faults | exception injected at every lifecycle point; net refcount delta == 0 |
| V7 | Plan determinism | `plan_memory` is pure: same input -> byte-identical plan, 1000 randomised configs |
| V8 | Plan sufficiency | replay a recorded real allocation journal against the plan; no tier exceeded |
| V9 | Stability under growth | VMM fake: commit/decommit across a 10x growth; `Region::base` invariant |

V8 is the migration safety net: record a journal from a real GPU run once per model config, check it in, assert the planner covers it - an under-provisioned plan is then a CI failure, not a production OOM. Acceptance criterion 8 (peak VRAM vs checked-in thresholds) gates `own_peak_mb` (`tests/perf_baseline.json`, this process's allocations since init) rather than the device total in the VRAM audit table, in `scripts/verify.sh` next to the perf gate.

---

## Invariant compliance

| ID | Invariant | Status | Target |
|---|---|---|---|
| I1 | Single acquisition point | done - no file outside `src/memory/` calls the driver about memory (`tools/alloc_allowlist.txt` empty since 2026-11-24, 60 files and 322 sites on 2026-11-23), and inside the layer plain device memory is taken and released by one file, `device_alloc_all.cpp` (mapped reservations: `vmm_backend.cpp`, pinned host: `host_pinned.cpp` and the snapshot tier); `tools/check_alloc_sites.py` gates both in CI. Typed entries on top: `Backend` regions, `VRAMAllocator` (tagged), `weights_alloc` (WEIGHTS), `device_alloc_all` (all-or-none scratch), `Buffer` | `Backend`, empty allowlist, CI gate |
| I2 | No allocation on the hot path | done - `make check-alloc-interpose` (2026-11-24, Qwen3.8-27B): 0 driver allocations while serving 20 requests at batch 4 with NVFP4 KV and the MTP chain; on the ragged-prefill / constrained path 3 calls / 0.7 MiB, once, at the first JSON request (`JsonConstrainer::init`, its tables are reused afterwards; 17 ms on that request on Qwen3-8B), pinned as the residue by decision: moving it to the start costs every start those milliseconds. Pinned host slabs of the snapshot tier are pinned ahead by a worker; the upload family (block tables, token ids, positions, M-RoPE) is one T2 pool. The gate needs a GPU, so it runs locally, not in CI: since 2026-11-26 as a row of `make verify-fast` and `make verify` (the pre-push GPU gate; `IMP_VERIFY_SKIP_INTERPOSE=1` skips it) | phase guard, counter == 0 |
| I3 | Stable addresses for graph memory | done 2026-11-25 - `StableSpan` is passkey-minted by the tier allocators (`ArenaAllocator`, `BlockPool`); 0 mint sites unwrap it to a raw pointer at once (G3, 84 before 2026-11-25: every arena take lands in a `StableSpan` member or local and unwraps at the launch; G3 is closed, a new discarded take fails the gate with no allowlist entry), 11 sites free and reallocate a buffer in place, 0 of them unguarded (G1): 7 bump the graph epoch in the same function when the address moves (small-M scratch 2, shared workspace, LoRA scratch, verify argmax scratch, verify penalty counts, released-source F16 scratch), 4 carry `// I3-not-bakeable: <reason>` (banned-token cache, NVFP4 lazy dequant buffer, MTP pre-norm row, chunk eager K/V), listed per file as G1n. All 8 graph capture sites store the process graph epoch (`core/graph_epoch.h`) at capture and refuse a replay under another one (G2 0 of 8 since 2026-11-25, 6 before); `Engine::invalidate_forward_graphs` bumps it for LoRA, control vector and a KV ceiling raise (`tools/graph_stability_allowlist.txt`, gated in CI by `tools/check_graph_stability.py`, the list only shrinks) | Every buffer a captured graph can bake is held as a `StableSpan` from mint to launch, or its owner bumps a generation that every graph runner checks before replay: G1 = 0, G2 = 0, G3 = 0 (closed). Kernel signatures stay raw: the same kernels run eagerly on request-scoped memory |
| I4 | Capacity planned, not discovered | done, with its live residue named - `plan_memory()` is pure and deterministic (byte-identical across 5 identical starts); the balloon is deleted; the KV block count is the plan's. The plan's budget input and every size chosen after the upload (expert placement, expert cache, weight-cache budgets: 8 sites) read `vram_planned_free_bytes()`: the install snapshot minus imp's own ledger (`device_alloc_live_bytes()` + `vmm_committed_live_bytes()` + the lazy pools' pending charge) minus 64 MiB the device holds beyond the books (measured 41-73 MiB after the upload on 5 models, 2026-11-24; `diagnostics.i4_probe` prints ledger against device at each site). The pre-upload resolvers size from the install snapshot `vram_free_at_install_bytes()`. 2 readings of free device memory remain outside the query layer (`tools/live_vram_query_allowlist.txt`, gated in CI, the list only shrinks) and stay: `size_kv_from_residual` and `cap_by_free_vram_` only shrink the KV pool below the plan against what another process took. Log lines and audits read through `vram_diag_mem_info`, yes/no fit guards for a size already decided through `vram_fits`; the gate counts neither. Known gap: above about 24.5 GB device-used the device reports 486-759 MiB less free than the ledger (the WDDM step, A3.4); the fit guards and the KV residual clamp see it | `plan_memory()` never queries the device; fails at load with a report |
| I5 | Unidirectional ownership | partial - KV blocks, the T2/T3 tiers and the `VramOwned` / `Cuda*` handle declarations own through move-only RAII (`Region`, `BlockRef`, `GraphSlotLease`); `DeviceOwned` (`src/memory/device_owned.h`) owns the executor buffers whose family is decided at run time (VRAMAllocator, plain or stream-ordered driver release: `MoEWorkspace`, `QuantScratch`, `Workspace`, the expert cache, the Inkling weights and state; the weight-cache entries and slabs of `WeightCaches`, `src/exec/weight_cache_entries.h`: an entry owns what it allocated and views a slab slice); `WeightOwned` / `WeightSet` (`src/memory/weight_owned.h`) own the weights family: every block of `weights_alloc` is released through `weights_free`, so the `WEIGHTS` account is uncharged by the same call (`Model::gpu_allocations_` is a `WeightSet`, freed front to back on the null stream in `~Model`; a dropped source is taken out and freed on the executor stream; upload temporaries are `WeightOwned` locals on the upload stream); with `StaticDeviceOwned` / `LeakedStatic` (`src/memory/leaked_static.h`: released by the reset hook, never by a static destructor), the kernel and quant statics; `ViewOrOwned` (`src/memory/view_or_owned.h`) holds the 4 buffers that are an arena view or a private allocation; the runtime fallbacks of a pool that is absent (async block tables, constrained pipeline, conditional runner state, prefill metadata, `GPUBatchOwned`) are a raw view plus a `DeviceOwned` that is empty on the pool path; the NVFP4 producers hand out owners (`quantize_fp16_to_nvfp4*` an `NvFP4Owned`, `quantize_packed_experts_to_nvfp4` an `NvFP4MoEOwned`, `src/quant/nvfp4_owned.h`; `convert_nvfp4_to_sfatom` a `NvFP4SfAtomOwned`, `src/compute/nvfp4_sfatom_owned.h`) whose bases `NvFP4QuantResult` and `NvFP4SfAtomWeight` are plain views without an owner flag, and `NvFP4CacheEntry` / `NvFP4SfAtomCacheEntry` are those owners; the allocating `moe_topk_gating` hands out a `MoeRoutingOwned` (`src/compute/moe_routing.h`), the gpt-oss MXFP4 converter an `NvFP4MoEOwned`, and each `mtp_dev_alloc` buffer is a `DeviceOwned` in `MtpDraftWorkspace::owned` (its `void*` members are views); 0 hand-written release sites outside `src/memory/` (`tools/owning_free_allowlist.txt`, gated in CI by `tools/check_owning_frees.py`, the list only shrinks); 0 owner-or-view flags | Every device allocation has exactly one move-only owner that releases through the allocator that produced it; raw pointers, `DeviceSpan` and `StableSpan` above L1 are non-owning views; no release call outside `src/memory/` and the owner types |
| I6 | OOM is typed and recoverable | done - plan-time refusal at load with the block arithmetic; admission-time `IMP_ERROR_CAPACITY` -> HTTP 503 `capacity_error`, distinct from a client cancel | plan-time failure at load; admission-time KV capacity: 503 `capacity_error` (`tools/imp-server/handlers_chat.cpp`); queue limits are not OOM: `--max-queued-tokens` over its cap and a full `--max-concurrent` queue answer 429 `rate_limit_error` / `overloaded_error` (`rate_limit.cpp`, `main.cpp`) |
| I7 | Capacity != occupancy | done - per-tier reserved and live served on `/metrics`, plus KV blocks and budget-vs-own; the library reserve is named and charged at the value a start measures; accounted share of device used on 2026-11-24: 99.9 % Inkling-2-Mini, 98.4 % Qwen3.8-27B, 96.6 % Qwen3-8B, 98.5 % Flint ([`docs/VRAM_AUDIT.md`](../VRAM_AUDIT.md)); `diagnostics.vram_touch_audit` reports per tag the bytes held and written, `make vram-touch-audit` gates them per model, and every audit table ends with the pinned-host sites | per-tier reserved and live, library reserve named, >=95 % accounted |

Nothing in the set was dropped.

- I3 is type-enforced at the mint (only a tier allocator makes a `StableSpan`) and runtime-enforced at replay (the graph epoch every runner compares); the gate's G1, G2 and G3 count where neither holds yet.
- I5's "a request-scoped block cannot outlive its request" is type-enforced against aliasing (`BlockRef` move-only) and refcount-sum-checked against outliving (`BlockPool::total_refs()`, A3.4), not compile-time enforced end to end.
- Dated measurements behind every "partial" and the full divergence log (D1-D16, B1-B8): [`docs/archive/MEMORY_CENSUS_2026.md`](../archive/MEMORY_CENSUS_2026.md).

---

## Open questions

| # | Question | Note |
|---|---|---|
| 1 | WSL2 VMM spike | resolved GO (A3.1); gated migration step 7 only |
| 2 | `LibraryReserve` calibration | resolved 2026-12-01: `vram.library_reserve_mb` pin, else the measurement cache, else `library_reserve_default_bytes()` (`src/memory/plan.h`): 896 MiB native Linux, 1536 MiB when `/proc/version` names WSL (`device_under_wddm()`). Native cold starts 2026-12-01: 23-87 MiB on 6 models without an MTP head, 248-252 Flash-Next, 328-330 Inkling-2-Mini, 377-404 Qwen3.8-27B (117 at `speculative.mtp_k=0`), 676-727 Looped-Qwen3.8-27B (batch 19 / 20); WSL2 2026-11-24: up to 1251 MiB (Inkling-2-Mini). Every start reports its measurement against the charge (`library_reserve_verdict`): a default above it is an INFO (warmup re-sizes the KV pool, #2436), a pin above it or any charge below it by more than max(charge / 5, 256 MiB) the `MISMATCH` WARN. After a driver or CUDA bump: cold starts (`docker run --rm`, no cache mount), read `forward window X MiB, whole-init Y MiB` |

---

## Provenance

The site census this design was measured against (archive A1) was taken 2026-07-28 on `imp:test` (`main` + the two `#1104` constrain commits + the staged `#1103` budget fix), GPU otherwise idle, healthy under load (2857-2932 MHz SM, 13801 MHz mem, 310-444 W).

- Harness: `MemAccount` via `diagnostics.vram_audit`; driver `tools/analysis/vram_audit_load.py`.
- Findings including refuted ones: `AUDIT.md`.
