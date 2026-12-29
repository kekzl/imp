# SETTLED.md — what previous passes already resolved

**Read this before generating audit hypotheses, not while verifying them.**

This file exists because the 2026-07-29 architecture audit spent most of its budget
refuting its own hypotheses. Its §15 names the cause: *"Several of these are the reason
hypotheses 1, 3, 4, 5, 7, 8, 9 and 11 came back REFUTED"* — eight of thirteen described
duplication that earlier campaigns had already collapsed. §19 names the other half:
*"Several dispatch priors were stale … 9 vs 16 architectures, C++20 vs C++23, [`src/graph/`](https://github.com/kekzl/imp/tree/6213b5ed1aa6f448dabb1553b6df4056732a6215/src/graph)
vs `src/exec/`, missing histograms that exist"* — the brief the hypotheses were generated
from carried five verifiably wrong facts about the repo.

Both are generation-stage failures. The verification stage worked; it was fed too much.

## Convention

Same as the memory subsystem's running log (root `AUDIT.md`), and for the same stated
reason: *a suspected problem that turns out to be clean is worth exactly as much as one
that is real, and stops the next pass re-chasing it.*

- **REFUTED** — tested and found not to be true.
- **CONFIRMED** — verified against the code or measured.
- **SUPERSEDED BY S-nn** — was true when written; a later entry changed the thing it
  describes. The entry stays as the record of what was believed.

The **anchor** column is the point. It names the file that makes the entry settled, and
`scripts/check-release.sh` (section 1c, CI job `Release hygiene`) fails if an anchor stops
resolving — so an entry cannot quietly become the next stale prior. If an anchor moves,
re-open the entry; do not just fix the path.

An anchor only proves the *file* still exists, never that the *claim* is still true. The
claim is covered by **section 1d**, which cross-checks this file against the status lines in
[`AUDIT_ARCH_2026_07_29.md`](AUDIT_ARCH_2026_07_29.md): every finding must carry a status,
and the set the report calls open must equal the set filed here under an "Open" heading.
It exists because this ledger went stale in the same direction three times (F-6, F-15,
F-10) — always a finding that got fixed while the ledger kept calling it open.

## How to use it

1. Read this file **before** fanning out. Generate hypotheses *against* it.
2. A candidate that contradicts an entry is not reportable until you have disproven that
   entry's **anchor**. "The code changed since then" is the claim — show it.
3. Adding an entry is part of finishing an audit. A refutation you do not record here is a
   refutation the next pass pays for again.

---

## A — Already collapsed (do not re-flag as duplication)

| # | Claim that keeps coming back | Verdict | Anchor — what makes it settled | Since |
|---|---|---|---|---|
| S-1 | Architecture dispatch is duplicated across ~8 sites | **REFUTED** | `src/model/model_profile.h` — capability traits (19 since #2458, no `is_gemma4` / `is_gpt_oss`) + one `AttnVariant`, decided once in `model_profile.cpp`; the hot path reads those, not the enum. `layer_swa_window()` (`:78`) unifies four SWA variants so mask and KV sizing cannot drift. `ModelArch::` is in 15 files, 9 of them `src/model/`; arch #17 costs 6 files. **2026-11-24: 22 files, 16 of them `src/model/`** (`rg -c 'ModelArch::' src -g '*.cpp' -g '*.h' -g '*.cu' -g '*.cuh' \| wc -l`); exec reads it 2 times, compute 0; the verdict holds ([`AUDIT_ARCH_2026_11_24.md`](AUDIT_ARCH_2026_11_24.md) section 6) | 2026-07-29 (D1) |
| S-2 | Quant dispatch is duplicated across 8 formats × 5 concerns | **REFUTED as stated** — CONFIRMED narrowly for KV dtypes only | `src/exec/gemm_kernel_registry.cpp` — an 85-LOC table replacing "~33 hand-written kernels", plus 8 `DequantTraits<>` in `src/compute/gemv_dp4a_traits.cuh`, pinned by `tests/test_gemm_kernel_registry.cpp` (40 tests of the dispatch *contract*). A new quant format on the GEMM path costs 2 files | 2026-07-29 |
| S-3 | GGUF and SafeTensors loaders duplicate tensor mapping | **REFUTED** | Name normalisation and layer indexing live once in `src/model/weight_map.cpp` + `src/model/tensor_kind_table.cpp`; the loader bodies differ only where the formats differ | 2026-07-29 |
| S-4 | The KV cache has more than one implementation | **REFUTED** | One `src/memory/kv_cache.h` / `src/memory/kv_cache.cu`, backed by one `src/memory/block_pool.h` | 2026-07-29 |
| S-5 | Execution paths multiply (eager × graph × batch × spec) | **REFUTED** | One `step()` → `step_decode()` → `step_decode_forward()` chain in `src/runtime/engine.cpp`; the variants are parameters on it, not parallel paths. **2026-11-24: the chain lives in `src/runtime/engine_scheduler.cpp`** (`rg 'Engine::step\(\)\|step_decode_forward' src/runtime/engine.cpp` = 0), and the early-return lanes in `step_impl_` are parallel paths the sentence no longer covers ([`AUDIT_ARCH_2026_11_24.md`](AUDIT_ARCH_2026_11_24.md) C-5, C-8) | 2026-07-29 |
| S-6 | Per-architecture layer primitives are re-pasted | **REFUTED** | RMSNorm, RoPE, SwiGLU and MoE top-k have one implementation each under `src/compute/`. **2026-11-24: no longer true for the drafters**: norm + RoPE is pasted in `src/exec/inkling_draft.cu` and `src/runtime/dspark_drafter.cu`, RMSNorm again in `src/compute/inkling_ops.cu` ([`AUDIT_ARCH_2026_11_24.md`](AUDIT_ARCH_2026_11_24.md) D-14). **2026-11-27: true again**: one `head_norm_rope` and one `rms_norm_rows` under `src/compute/` (B-119 #3315, #3347), bit-equal to the 3 former copies (`DrafterNorms.*Former*`) | 2026-07-29 |
| S-7 | Sampling is several overlapping chains and constrained decode bypasses part of it | **REFUTED** | `apply_constraint_mask()` at `src/exec/executor.cu:56` — nine lines called from every sampling path. **Keep the comment with the code**: it records that four copies of this chain is exactly how an unmasked path ships | 2026-07-29 |
| S-8 | The legacy materialised cuBLAS prefill is a vestige (~18 % of prefill) | **REFUTED, with one exception** | 0.0 % on hd=128/256. **Gemma-4's hd=512 global layers take it by design and by measurement** — `src/compute/attention_cublas.cu`, gated per layer at `src/exec/attention/attention_runner_prefill.cpp`. It is a deliberately retained tier, not a vestige | 2026-07-29 (F-16) |
| S-9 | Nemotron-H / SSM carries a private mini-runtime | **REFUTED for SSM**; CONFIRMED for vision | `src/compute/ssm.cu` and `src/memory/recurrent_snapshot_store.h` sit in the shared tree, not beside the model. **2026-11-24: Inkling-2-Mini is a private runtime** (9378 LOC in 44 files, own forward, weights and slot map, no `WeightRegistry` / `KVCache` use; [`AUDIT_ARCH_2026_11_24.md`](AUDIT_ARCH_2026_11_24.md) D-4, C-6). **2026-11-27: folded back** (D-4 FIXED, B-111 S1..S6 #3304..#3346: slots on the request id, K/V in the paged pool, q / k / v / o as `WeightRegistry` handles, slot state in an engine slab and the `RecurrentSnapshotStore`; C-6 FIXED #3301) | 2026-07-29 |
| S-10 | `tools/`, `tests/` and the bench CLI duplicate benchmark logic | **REFUTED for benching** — was CONFIRMED for arg parsing (27 flags, F-15), **fixed in #1209**: the shared table lives in `tools/common/args_common.cpp` | `tools/imp-bench/` has no overlap against `tests/`; the perf gate reads `tests/perf_baseline.json` through `scripts/verify.sh` only (the second script, `bench_gate.sh`, had no caller and was removed 2026-12-23); `tools/common/args_common.h` | 2026-07-29, F-15 closed 2026-08-02 |
| S-11 | NVFP4 grouped-GEMM has two competing paths | **CONFIRMED — but a designed 4-tier ladder, not a twin** | `src/exec/moe/moe_prefill_decision.h` documents the tiers; each is selected by explicit preconditions and the bottom one serves host-offloaded experts. No death date exists for it | 2026-07-29 |

## B — Deliberate specialisation (consolidating this is the classic false positive)

Named in the 07-29 audit §15.12 as D6 — the delta is per-dtype control flow in the hottest
loop, and the shared part is already factored out.

- **Top-k gating block form beside the warp form** (`src/compute/moe_topk_gating.cu`): the warp form serves `n_experts <= 256` without group limits, the block form group-limited routers (Ling, DeepSeek `moe_n_group`) and more than 256 experts; `expert_cache_route.cuh` reuses `moe_topk_block.cuh`. A tier, not a leftover (`AUDIT_DEBT_2026_12_07.md` F-3).
- **Paged-decode kernels per KV dtype** — `src/compute/attention_paged.cu`,
  `attention_paged_fp8.cu`, `attention_paged_fp8_tile.cu`, `attention_paged_int4.cu`,
  `attention_paged_int8.cu`, `attention_paged_nvfp4.cu`, `attention_paged_nvfp4_tc.cu`.
  The ~35 % token overlap is the online-softmax rescale, which
  `src/compute/attention_paged_common.cuh` already holds.
- **The `mmq_q8_imma` family** — `src/compute/mmq_q8_imma.cu`, `mmq_q8_imma_q4k.cu`,
  `mmq_q8_imma_q6k.cu`, `mmq_q8_imma_q51.cu`. Same reasoning: the delta is the dequant
  inner step.
- **GDN scans: one scalar chunkwise file, `src/compute/gdn_scan.cu`.** The tensor-core
  `gdn_scan_tc.cu` (660 lines) and `gdn_scan_chunkwise_wy_f32` had no production caller and
  were deleted 2026-11-25 ([`AUDIT_ARCH_2026_11_24.md`](AUDIT_ARCH_2026_11_24.md) D-13);
  the WY-rep form in production is `gdn_scan_chunkpar*.cu`.
- **Prefill vs decode kernels throughout** — different arithmetic intensity, by definition.
- **`src/vision/vision_encoder.cu` (SigLIP) vs `src/vision/qwen3vl_encoder.cpp`** —
  genuinely different tower architectures.
- **Domain-cohesive files that are large but not conflated** — `src/compute/gdn.cu`,
  `src/compute/sampling.cu`. Split on conflation, never on size; the metric is recompile
  blast radius (`tools/filesize_thresholds.toml`).
- **`GraphExecutor` in `src/exec/`** — intrinsically forward-pass-coupled. The D2
  runner-extraction track ENDED in a cosmetic friend-backdoor; the header split is already
  done (1188 → 584 lines). Do not re-attempt runner classes. The `compute/` files are not
  god-files either.
  2026-10-18 (R-080): the header is back at 1442 lines. Per-family state structs measured
  not worth it (4 of 47 executor.h commits in 30 days changed fields only, 42 also method
  declarations); the lever is includers: `engine.h` forward-declares (`exec/executor_fwd.h`),
  `pre_dequant_*` include `quant_pipeline.h`: one edit 125 -> 78 compiles, 68.8 -> 47.4 s.
  2026-12-03 (owner): the runner verdict is lifted for the B-172 pattern (components own their
  fields, shared state as references, no `friend`, no `GraphExecutor*`): B-173,
  `docs/archive/plans/2026-12-03-executor-split.md`. The friend-backdoor verdict stands for any other shape.

## C — Hunted and absent (07-29 §6.2 — the sweep already ran)

- No `#if 0` blocks anywhere in `src/` or `tools/`.
- No `_v2` / `_new` / `_old` symbol pairs. The suffix hunt returned only algorithm-local
  variables (`m_new`, `h_old`) and legitimate API names (`inc_ref`, `mirostat_v2`).
- Exactly one file with `legacy` in its name — `src/exec/moe/moe_runner_legacy.cpp` —
  and it is a reachable floor, not a twin.
- Zero stale-target *code*. All 24 mentions of `wgmma` / `tcgen05` / `TMEM` / `sm_100` in
  `src/` are comments stating the feature does **not** exist on sm_120a. They read like
  clutter and they are load-bearing — they stop the next reader reaching for a
  datacenter-Blackwell design.
- **A `VramOwned` type does not exist.** Past audits hallucinated it. **2026-11-24: it exists since
  #1530, `src/memory/vram_owned.h` (move-only, carries its allocator); 43 use lines in 19 files
  outside `src/memory/`.**
- **The `src/exec/executor_kernels.h` decl-only sweep ran on 2026-08-03.** Three kernels had
  a declaration and a definition and nothing else — no launch, no address-taken use, no
  test — and were removed: `add_fp16_bias_to_fp32_kernel`, `write_kv_cache_fp8_kernel`,
  `write_kv_cache_kernel`. **Every other kernel declared in that header has a caller**; do
  not re-run this sweep on it without a reason. Two of the three are worth remembering
  because they are different failure modes: the FP8 one was orphaned by `d5dd4bbd`, which
  replaced its four launch sites with one `write_kv_cache_fp8_fused_kernel`; the bias one
  was **never launched at all** — it entered the tree under the old [`src/graph/`](https://github.com/kekzl/imp/tree/6213b5ed1aa6f448dabb1553b6df4056732a6215/src/graph) path with
  no caller, gained a header declaration it never needed, and was carried through the
  file-size split #784 by three commits that each moved it without noticing.
- **`write_kv_cache_fused_kernel` is the only FP16 KV-write path, deliberately.** The
  non-fused twin is gone (above), so its absence is not a gap. Its coverage moved onto the
  fused kernel in `tests/test_kv_cache_write.cu`: multi-token writes across a block
  boundary, and the 2-D `bt[seq * max_blocks_per_seq + block_idx]` indexing every paged
  write kernel shares — the only direct assertion on that indexing in the write path.

- **The non-kernel decl-only sweep ran on 2026-08-03** (the sibling of the kernel sweep
  above: `ccg coverage` only looks at `__global__`). Ten functions were declaration +
  definition and nothing else, and were removed: the four CuTe builders
  `build_tma_a/_b/_sfa/_sfb` (superseded by `build_tma_2d_u8` in the same file — their
  removal also dropped three `cute/` includes from that TU), the four **empty-bodied**
  `// Legacy stubs` `gdn_decode/_prefill/gdn_scan_decode/_prefill` (GDN really runs through
  `gdn_scan_chunkwise_*` / `gdn_scan_fused_*`), `GraphExecutor::forward_batch`, and
  `jinja::Template::render_string`.
  **Do not re-run this sweep raw.** It starts at 530 candidates and is dominated by four
  false-positive families the graph cannot see through: self-registering hooks bound by
  macro (`*_reset_static_cuda_state` — the R-11 mechanism, and it looks deadest of all),
  C-ABI exports under `include/` whose consumers are outside the repo, device-side inline
  helpers in `.cuh` used inside kernel bodies, and templates. 530 → 201 by occurrence count
  → 27 by the decl+def signature → 10 after reading each one. The other 17 were verified in
  a second pass the same day and removed too, so **the 27 are fully resolved** — do not
  re-open them.
- **`process_diag_set_mxfp4_blockscale` was a redundant mutator, NOT a dead knob** — worth
  keeping straight, because it looked like one. `process_diag.cpp` installs the flag from
  `cfg.attention.mxfp4_blockscale` and `attention_dispatch.cpp` reads it, so the config path
  never depended on the setter. The setter is gone; the knob works.
- **Two whole modules were dead and are gone (2026-08-03):**
  - [`src/compute/gemv_ggml_compat.h`](https://github.com/kekzl/imp/blob/be6ea222557cc3cac3c6ab949593d0fa763d3910/src/compute/gemv_ggml_compat.h) + [`src/compute/gemv_ggml_compat.cu`](https://github.com/kekzl/imp/blob/be6ea222557cc3cac3c6ab949593d0fa763d3910/src/compute/gemv_ggml_compat.cu) (174 lines). Its only export had no callers, its
    kernel was launched only by that dead wrapper, and the three
    `#include "compute/gemv_ggml_compat.h"` in the MoE executors were the sole mention in
    those files.
  - [`src/core/threading.h`](https://github.com/kekzl/imp/blob/be6ea222557cc3cac3c6ab949593d0fa763d3910/src/core/threading.h) + [`src/core/threading.cpp`](https://github.com/kekzl/imp/blob/be6ea222557cc3cac3c6ab949593d0fa763d3910/src/core/threading.cpp) (88 lines) — a `ThreadPool` class that appeared nowhere
    but its own declaration and definition. `core/threading.h` was included by exactly one
    file: its own `.cpp`. (Grepping `ThreadPool` across the repo hits Python files where
    the word is coincidental — restrict to C++ globs.)

- **The debug-logging facility could not be switched on, and now can** (found and fixed
  2026-08-03). All 76 `IMP_LOG_DEBUG` sites are guarded by
  `log_get_level() <= LogLevel::DEBUG`; `g_log_level` initialises to `INFO` and its only
  writer, `log_set_level`, had no callers and no config key — so the guard never opened.
  `log_set_level` was on the decl-only removal list by signature; removing it would have
  cemented the gap and taken away the hook. Fixed with `diagnostics.log_level`, applied in
  `process_diag_install()` — the one function that runs from both tool mains *and*
  `Engine::init`, so a C-API consumer reaches it too. An unrecognised word warns and keeps
  the current level rather than falling back to `INFO`, which would have restored the same
  silent-default failure. **Measured, not assumed:** same model, same prompt, default level
  → 0 `[DEBUG]` lines, `--set diagnostics.log_level=debug` → 359 from 10 source files, both
  runs confirmed to have actually loaded the model (the first attempt compared two *failed*
  runs at 0 vs 0 because the model path was wrong — a control that proves nothing).

- **F-6 (VRAM attribution) is CLOSED — and it was closed before this ledger listed it as
  open.** The 07-29 audit measured 20-39 % of steady-state VRAM unattributed against a
  ≥95 % criterion. The memory campaign then fixed it (`AUDIT.md` B80/B81: the pool ledger
  is always on instead of gated behind `--mem-report`, and the library charge is measured
  over the whole init rather than the warmup-forward window). Re-measured 2026-08-03 on the
  three config families the audit named plus one more — dense GGUF (was 39 %), MoE (was
  20 %), and two NVFP4 dense — **all read 99.9-100.0 % accounted, residual 0-16 MiB**.
  `docs/internals/MEMORY.md` still carried the old 61-80 % table, which is where the
  stale prior came from; corrected there too. **This is the ledger's own failure mode
  caught in the act**: an entry that was true when written, describing a subsystem whose
  running log (`AUDIT.md`) recorded the fix, in a section headed "NOT settled". Reading the
  per-area log at step 0 is what stopped a day of re-measuring something already done.

**Layering: two backward edges the 07-29 audit's §11.1 table does not list, both closed
(2026-08-03).** That table is otherwise complete and its verdicts stand — `model → vision`,
`exec → runtime`, `compute → runtime`, `core → compute` are all there with reasons. Two were
missing:

- **`compute → exec`** — `src/compute/weight_dispatch.h` included `exec/weight_handle.h`
  because its three signatures take `const WeightHandle&`. One backward edge against forty
  the other way. `WeightHandle` depended on nothing but `core/`, so it moved to
  `src/core/weight_handle.h`; `WeightRegistry` stays in `exec/`, being the executor's
  container rather than something the kernels need. Edge count now **0**.
- **`quant → compute`** — `src/quant/mxfp4_gemm.h` included
  `compute/gemm_cutlass_mxfp4_sm120.h` for `CutlassMxFP4Weight`, a POD with no project
  dependencies that describes a *quantised weight layout*. Moved to
  `src/quant/mxfp4_sfatom_weight.h`, which is where it belongs by meaning as well as by
  layer. **One `quant → compute` edge remains and is NOT an include artefact:**
  `src/quant/nvfp4_gemm.cu` calls `gemm()` because the NVFP4 fallback dequantises to FP16
  and hands off to the dense GEMM. Inverting that moves a dispatch decision on a GEMM path,
  which is not a thing to do unmeasured on a repo with no GPU CI lane. Re-pinned 2026-09-05
  (AUDIT_ARCH_2026 P0-4): `rg -l 'include "compute/' src/quant` = 5 files; the four besides
  `nvfp4_gemm.cu` (`nvfp4_gemv_dense.cu`, `nvfp4_gemv_batched.cu`, `nvfp4_gemm_smallm_v2.cu`,
  `nvfp4_gemv_fused.cu`) included only `compute/pdl_device.cuh`, a device-side helper that is
  `core/` by content; it is `src/core/pdl_device.cuh` since 2026-09-06 (#1922, dispatch #14).
  `quant -> compute` is one line again (`src/quant/nvfp4_gemm.cu`), pinned at 1 in
  `tools/layering_pins.txt`. The one dispatch edge stands.

Also closed: the two `compute → model` includes §11.1 called avoidable —
`embedding.cu` and `gemm_dp4a.cu` pulled the 800-LOC `model/model_config.h` with the comment
`// QType` while using neither `ModelConfig` nor `FFNActivation`. `QType` is in
`core/qtype.h`. **9 → 7**; the remaining seven are the real ones (tokenizer for the four
constrainers, `model.h` for `encoder_forward`, `mtp_head`, `FFNActivation`).

**Checked on the same sweep and NOT findings:** god-functions by callee count — the list is
led by `forward_logits` (216), which is the forward pass this ledger already records as
intrinsically coupled; and repeated function names — the top entries are `operator=` (27
files), `init` (19), `reset` (16), i.e. noise, not copy-paste. `kv_cache_dtype` "in 4
representations" (audit Track F) could not be confirmed either way: the name barely appears
in the tree today, and reconstructing the 07-29 vocabulary was out of scope.

**Build cost, quantified (2026-08-03).** CLAUDE.md says the metric is recompile blast
radius, not line count — this is what that actually costs. Transitive header fan-in across
the 450 translation units, multiplied by commits in the last six months:

| header | TUs rebuilt | commits/6mo | cost |
|---|---:|---:|---:|
| `src/runtime/config.h` | 85 | 130 | **11050** |
| `src/runtime/engine.h` | 41 | 129 | 5289 |
| `src/exec/executor.h` | 77 | 55 | 4235 |
| `src/model/model_config.h` | 133 | 31 | 4123 |

So the two open findings **F-10 and F-24 are the #1 and #2 build-cost items in the repo** —
the audit argued them on coupling and churn, and did not have the product. `core/qtype.h`
and `core/tensor.h` have the widest fan-in (254, 248) and are nowhere near the top: they
barely change, which is what a core type should do.

**Three cheap-win hypotheses died on measurement — do not re-run them:**
- *Trim the includes and forward-declare instead.* Dead on all three top headers: 31 of 33
  `config.h` includers read real members, 22 of 24 for `engine.h`, 42 of 43 for
  `executor.h`. This confirms the audit's wording that `config.h` in `exec/` is
  **algorithmic**, not incidental — the only real fix is the deferred `DispatchPolicy`
  extraction.
- *The file-size gate must be missing the big churny `.cu`s.* No: `check_filesize.py`
  reports `violations=0`, and `weight_upload.cpp`, `executor_workspace_buffers.cpp` and
  `cuda_graph.cu` are all allowlisted with reasons (`cuda_graph.cu` gave its capture half to
  `cuda_graph_capture.cpp` on 2026-12-04, both under the hard limit, entry removed). A hand-rolled LOC grep reads ~11 %
  higher than the tool because it strips comments differently — use the tool.
- *Some `.cu` is a split candidate on cost alone.* The repo's rule is split on conflation,
  never on size, and the top of the churn×LOC ranking is allowlisted on cohesion grounds.

**`ccg coverage` is a ONE-LEVEL check, not reachability.** It asks "does this kernel have a
launcher", not "is that launcher reachable from a live root". `gemv_q4k_ggml_compat_kernel`
counted toward its 420/423 *live* precisely because its launcher existed — and the launcher
was itself dead. So "every kernel has a caller" is a weaker statement than it sounds, and an
earlier note in this file that read as "all 423 kernels are explained" was too strong.
For the real question, BFS the `calls`/`references`/`instantiates` edges from roots in
`tools/`, `tests/` and `src/api/`: 3242 `src/` functions, 688 unreached. Cluster by file
before reading anything — a file where *every* symbol is unreached is the signal; single
symbols are mostly the blind spots below.

**Blind spots that dominate the unreached set — do not re-flag these:**
`src/exec/gemm_kernel_*.cu` (the registry leaves of S-2, bound through a table),
`src/core/logging.cpp` (reached only through the `IMP_LOG_*` macros),
`src/memory/alloc_interpose.cpp` (behind `IMP_ALLOC_INTERPOSE`, default OFF),
`src/quant/turboquant_fp4.cuh` (device inline helpers), and **destructors** —
`src/vision/vision_model.cpp` looked dead and is not: it holds `~VisionModel()` and
`free_gpu()`, and implicit destructor calls are invisible to the graph.

**Method note for "is this dead" findings.** A call-graph tool reporting *no callers* is
only evidence if the tool can see calls at all. Control it against a symbol you have
already proven live before you trust the negative — for the sweep above, `codegraph callers
write_kv_cache_fp8_fused_kernel` and `… write_kv_cache_nvfp4_kernel` both correctly returned
`write_kv_cache`, which is what made the two empty answers meaningful.

**The `cuTensorMapEncodeTiled` driver bug (595.91.07 known issue: Blackwell, allocation
< 128 KB and a non-dense tensor) does not reach imp (checked 2026-10-22, CUTLASS v4.8.1).**

| Path | Why it is safe |
|---|---|
| CUTLASS dense GEMM | CuTe clears descriptor bit 21 after every encode whose first 128 KB are not contiguous (`tma_gmem_prefix_is_contiguous`, since v4.3.4); smallest allocation probed 262144 B |
| Own grouped NVFP4 GEMM (`src/compute/gemm_grouped_nvfp4_tile.cu`, CUTLASS grouped deleted 2026-10-30) | Own encode (`encode_2d`), the A map and the B template dense row-major (row stride = row bytes); the device-side `tensormap.replace` writes the global address only |

The v4.8.1 `tensormap_replace` fix (`keep_oob_fetch_window`) is in the CuTe DSL; imp builds no DSL kernel.

## C2 — File and function size: two gate blind spots, one refuted split (2026-09-05)

Full write-up with every number: [`AUDIT_FILESIZE.md`](AUDIT_FILESIZE.md), sections
2026-09-04 and 2026-09-05. What a next pass must not re-derive:

| # | Claim | Verdict | Anchor |
|---|---|---|---|
| S-30 | `check_filesize.py` reporting `violations=0` means no file is oversized | **REFUTED — it measured files, not translation units** | `tools/check_filesize.py` `scan()` now charges a `#include`d `.cu` to its includer, `--selftest` 4/4. `executor_attention.cpp` read 542 as a file and 1279 as the TU |
| S-31 | A file's `[allow]` cohesion reason covers what is inside it | **REFUTED** | `tools/check_function_size.py` — `executor_workspace_buffers.cpp` is allowlisted "(c) one concern" at 1534 code LOC and 884 of them are one body. warn 200 / hard 500, 12 bodies listed with reasons |
| S-32 | Splitting `GraphExecutor::run_attention` into three real TUs is worth doing | **REFUTED on measurement — do not re-chase** (2026-12-04: re-measured as host C++, 2-TU cut done, see below) | The `src/exec/` per-TU floor is ~5 s and header-driven (227-LOC TU = 5.5 s), so a 1279-LOC body is ~1.5 s over it; 16 of 67 commits in six months touched exactly one fragment; the phases share ~40 prologue locals so the split needs a header all four TUs include. Ceiling ~24 s per six months, and full builds pay the 5 s floor three extra times |
| S-33 | `engine.h`'s remaining cost needs the pimpl F-24 priced at a 42 % ceiling | **Not yet — the cheap fan-in half was still on the table** | `tools/imp-server/batching_engine.h` included `runtime/engine.h` for one symbol (`imp::Request`, which is in `runtime/request.h`) and reached 15 TUs through `handlers.h`. Dropping it: **49 -> 39 rebuilt TUs, 48 -> 33 s** per `engine.h` edit, x146 commits/6mo. F-24's 42 % was measured on a 1229-line `engine.h`; it is **1502** today |
| S-34 | Splitting `jinja.cpp` (2978 lines), `weight_upload.cpp` (2460), `engine_scheduler.cpp` (2079) by size | **REFUTED on measurement 2026-11-14** | Uncached compile 3.4 / 3.7 / 2.2 s each (`engine.cpp` 3.0 s), each a single domain; a split adds a per-TU floor |

**S-33, 2026-11-14: the include-only half is spent.** Per `engine.h` touch, `make dev` recompiles
**75 -> 67 TUs**, uncached **43.1 / 42.8 -> 40.3 / 40.7 s** (ccache hits: 3.5 s either way), x205
commits/6mo. `EngineConfig` moved to `runtime/engine_config.h`, `apply_rope_override` to
`runtime/rope_override.h`; 8 includes became forward declarations (`constraint_manager.h` fan-in
76 -> 9, `lora_adapter.h` 81 -> 7, `recurrent_snapshot_store.h` 70 -> 8 with
`clear_recurrent_snapshots()` out of line in `engine.cpp`, called only from `imp_context_reset`
and tests). The 67 left (35 `src/runtime/engine*.cpp`, 18 tests, 8
imp-server, 3 imp-cli, 3 C-API) each name an `Engine` member; the next cut is a code change.

**S-32, 2026-12-04: re-measured as host C++, both premises gone, a 2-TU cut done.** The TU
(`attention_runner.cpp` + the `_qkv`, `_decode`, `_prefill` fragments) compiles as host C++
(`cmake/from_nvcc_sources.cmake`), not as the nvcc TU S-32 timed: uncached `ninja -j1`
**1355 / 1340 ms** at 1362 code LOC and 119 project headers; a probe holding only its includes takes
**743-748 ms**, not the ~5 s floor S-32 assumed. The ~40 shared prologue locals S-32 charged as a
missing header are `AttnLayerPass` in `attention_runner_pass.h`. Cut: Q/K/V post-processing and
attention dispatch (`finish_kv_inputs` .. `attend_decode`, verbatim) plus the `_decode` / `_prefill`
fragments move to `attention_runner_attend.cpp`, now the only includer of
`attention_runner_internal.h` (13 file-static prefill/decode helpers); `dispatch_gemv_qkv_fused`
moves verbatim from that header to its one caller's TU, `attention_runner.cpp`. Code LOC
**1362 -> 727 + 721** (TU hard 800), `[allow]` deleted; 11 project headers per side are exclusive
(attention kernels vs quant GEMMs), 89 shared via `attention_runner_pass.h`. Rebuild **1087 / 1086 ms**
(projections) and **974 / 987 ms** (attention); a full build pays ~0.7 s more CPU, an edit on one
side saves 0.26-0.37 s. S-32's three-TU shape stays refuted: each extra TU pays the ~0.75 s floor.

**2026-11-14, `Engine::init_kv_cache` split into phases in its own TU (S-32 rule):** CCN
**187 -> 24**, body **687 -> 153** code LOC, 26 file-static helpers (largest `make_kv_cache`, CCN 17),
`engine.h` +0 lines; the file is allowlisted at 888 code LOC instead of the function at 687.

**2026-11-14, `Engine::step_spec_verify_` split into phases in its own TU (S-32 rule):** CCN
**238 -> 60**, body **624 -> 195** code LOC, 33 file-static helpers (largest `restore_hybrid_after_accept`, CCN 12),
`engine.h` +0 lines; file pinned at 803 code LOC. The allow reason "the graph-capture window forbids an early
return" was wrong: begin/end capture sit in `spec_captured_forward_` (`engine_spec_capture.cpp`). The 60 left are
gates on private Engine calls (draft sources, burst launch, hybrid bind); below 25 needs members in `engine.h`.

**Method note that decided two of these.** A grep for who "uses Engine" reported
the wrong set, the same way F-24 records it did. Deleting the include and letting
the compiler name the failures gave the true set — 8 TUs, not 15 and not 2.

## D2 — The constrainer's category pre-filter has now been wrong twice

`classify_token` in `src/compute/constrain_common.h` assigns a category, and
`schema_constrain.cu` / `json_constrain.cu` drop a token whose category misses
the phase mask **before** `token_legal` is consulted. It exists for cost: the
simulation deep-copies the frame stack per candidate over the whole vocabulary.

Twice now it has answered a question the FSM was there to answer, and both times
the symptom was output the FSM would have allowed:

- **#1197 / #1200** — every byte of a multi-byte UTF-8 sequence read as negative
  through signed `char`, so tokens carrying an umlaut lost `CAT_STRING_CHAR` and
  were masked out. Constrained output came back transliterated: "Die Bären
  hören" as "Die Baren horen".
- **#1489** — `CAT_QUOTE` keyed on `first == '"'`, so a token that carries string
  content *and* the closing quote (`."`, `n"`, `!"` — the usual spelling on a BPE
  vocabulary) got category `0x0000` and was dropped. A free string value could
  then only be closed by a token that *starts* with a quote, which is the
  exception, so the model closed with a typographic `”` and the value ran to
  `max_tokens` as invalid JSON.

**The rule, if you touch it again:** the pre-filter may only reject what
`token_legal` would also reject. When in doubt, let the token through and pay
the simulation. Both defects above cost correctness to save cycles, and both
were invisible to the property batteries because those generate documents, not
the *tokens* a real vocabulary spells them with. A third class is not unlikely.

## D — Load-bearing; a "cleanup" here is a regression

| # | Thing | Why it must survive |
|---|---|---|
| S-20 | `src/memory/span.h` — `StableSpan` vs `DeviceSpan`, passkey-enforced | Encodes in the type system which memory a captured CUDA graph may bake an address into. Turns a bug class that actually happened (`AUDIT.md` B9/B13) into a compile error. Extend it; do not weaken it. The compile error holds at the mint only: no function outside `src/memory/` takes a span yet, and `tools/check_graph_stability.py` counts the mint sites that unwrap it (87 on 2026-11-24, shrinking) |
| S-21 | `src/memory/plan.h` — `plan_memory()` | Plans capacity without ever querying the device; pure function of a plain struct, runs in the CPU-only CI lane. Retired the #1103 class (free VRAM swinging 1.6 GB between identical invocations → different plan) |
| S-22 | The `throw` in `src/compute/attention_dispatch.cpp` (#654) | "No tier accepted" is an error, not a degraded answer. It replaced a silent fallback that produced teacher-forced PPL ~1e10. Never soften it back into a fallback |
| S-23 | Zero virtual dispatch in `src/exec/` and `src/compute/` | Not one vtable call per token, layer or launch. Polymorphism is templates and traits |
| S-24 | `src/core/cuda_raii.h` | Move-only wrappers: deleted copy, `noexcept` moves, `[[nodiscard]] create()`, no exceptions in destructors |
| S-25 | `src/runtime/init/init_resolver.cpp` | ~25 log lines stating each resolved policy **and its reason**. An operator can read what the engine decided and why |
| S-26 | `tools/filesize_thresholds.toml` `[allow]` with reason strings | Manages file size instead of silencing it; the gate rejects an empty reason |
| S-27 | `tools/alloc_allowlist.txt` as a two-way ratchet | Fails on a new allocating file *and* on a listed file that stopped allocating, so the list cannot go stale in either direction |
| S-28 | Property batteries in the CPU lane | `tests/test_json_constrain_property.cpp`, `tests/test_schema_constrain_property.cpp`, `tests/test_tokenizer_robustness.cpp`, `tests/test_gguf_fault_injection.cpp` — property + fault-injection, in CI, no GPU. **"fuzzed" was wrong and is corrected (#1620):** two of the four mutate nothing, and the other two assert their generated input VALID before use. Real fuzz targets are `fuzz/`, driven in the CPU lane by `tests/test_fuzz_corpus.cpp` and under ASan by the `Sanitizers` job since 2026-08-22. |

## E — Findings that were themselves wrong (do not re-derive them)

From the 07-29 resolution log. These cost real time and the corrections matter more than
the fixes did.

- **F-16's "device sync per layer" is false.** The only `cudaDeviceSynchronize` in
  `src/compute/attention_cublas.cu` is inside `attention_cublas_prewarm()`, called once
  from `src/runtime/engine.cpp`. The prefill function contains none. The audit read one
  call site; grepping the file settles it without a profile. **2026-11-24: the symbol
  `attention_cublas_prewarm` is gone (`rg attention_cublas_prewarm src` = 0); the verdict
  holds, the file has no `cudaDeviceSynchronize`.**
- **F-17 does not reproduce.** The CUTLASS grouped GEMM genuinely never consults
  `process_diag_deterministic_gemm()` (`src/core/process_diag.h`), but the determinism
  E2E test is 3/3 green with bit-identical greedy output and perplexity.
- **F-4's count was wrong** — 3 files was actually 1 (#1206).
- **#1205's resolved-dispatch line never printed.** The call sat before the final `return`
  of `Engine::step()`, which the graphs-ON decode path never reaches (fixed in #1210). A
  gate that cannot be shown to fire has not been validated.

## F — Verify the brief before you generate from it

Every fact below was asserted by the 07-29 audit brief and was wrong. Where the brief and
the repo disagree, **the repo wins** — but only if someone checks. Each counter-check is
one command.

| Brief said | Reality | Counter-check |
|---|---|---|
| 9 architectures | **16** enumerators | count them in `src/model/model_arch.h` |
| 6 tested models | ~30 validated checkpoints | `docs/MODELS.md` |
| C++20 | **C++23** | the standard in `CMakeLists.txt` |
| [`src/graph/`](https://github.com/kekzl/imp/tree/6213b5ed1aa6f448dabb1553b6df4056732a6215/src/graph) exists | renamed to `src/exec/`; `src/lora/` exists and was unlisted | `ls src/` |
| no p50/p99 histograms | Prometheus histograms exist | `grep _bucket` in `tools/imp-server/handlers_misc.cpp` |
| `/v1/messages` streaming is synthetic | real handler plus the shared stream driver | `tools/imp-server/handlers_messages.cpp` |

## G — The six that closed last, and what each verdict rests on

**The 07-29 campaign is finished: 25 of 25 findings resolved as of 2026-08-05.** Nothing in
this section is open. It is kept because each entry carries the *measurements* behind its
verdict, and three of the six were closed by refuting their own proposed fix — a next pass
that re-derives them pays for that work twice. See
[`AUDIT_ARCH_2026_07_29.md`](AUDIT_ARCH_2026_07_29.md) for the full argument per finding.

| Finding | Verdict | Landed |
|---|---|---|
| F-3 (rest) | WON'T FIX **with a mechanism** — the chain's predicates include "did this tier work", so the model can only ever be replayed against a prefix | #1239 |
| F-5 (rest) | WON'T FIX — no GPU runner, repo-owner decision 2026-08-03; the consequence is load-bearing and stated below | #1211 (dormant) |
| F-9 | FIXED by repairing the estimator, **not** by persisting the result; R-16 REJECTED | #1228 |
| F-10 | FIXED — the nine dispatch sections lifted into `core/DispatchPolicy`; `src/exec/` includes `runtime/config.h` **zero** times. **2026-11-24: the include edge stays closed, the rebuild cost moved**: `src/core/config/*` + `core/dispatch_policy.h` take 80 of 395 commits in 30 days behind 99 including files ([`AUDIT_ARCH_2026_11_24.md`](AUDIT_ARCH_2026_11_24.md) X-4, FIXED 2026-12-02 by B-123: TUs reaching `core/config/gemm.h` 139 -> 28, `runtime/config.h` no longer includes `core/dispatch_policy.h`) | #1227 |
| F-12 | RE-SCOPED and closed — migratable consumers moved to the T2 arena; the residual is `VRAMAllocator`'s acquisition job for tiers sized *after* the upload | #1229-#1238 |
| F-24 | Proposed extraction REFUTED on churn (2 % of commits); fan-in cut instead, 33 → 23 TUs | #1233 |

**This section was headed "Open: NOT settled" for a day after the last of them landed, and
that is the third time this ledger has gone stale in the same direction** (F-6 was closed
before the file listed it as open; S-10 carried "F-15, still open" for two days after #1209).
A stale *open* entry is worse than a stale closed one: it sends the next pass to work that is
already done. `scripts/check-release.sh` section 1d now cross-checks this file against the
report's status lines so the fourth occurrence fails CI instead of costing a day.

**Where the open work actually is: [`docs/ROADMAP.md`](../ROADMAP.md), not here.**

- **F-3 (rest)** — routing replica. **This entry understated the gap until 2026-08-03**: it
  described the residual limit of the *attention* half (a tier reordered ahead of the winner
  stays invisible, because the chain short-circuits and never asks it) as if that were all
  that was left. The **MoE** half had no runtime check at all — `select_moe_prefill_path`
  had zero production callers, ten test callers, and a comment in
  `src/exec/moe/moe_runner.cu` asking for the two predicates to be kept in sync by
  hand. Found with the call graph, confirmed by grep. Both halves now replay the model
  against what the chain observed (`verify_against_moe_routing_model` in
  `src/exec/moe/moe_runner_grouped.cpp`, mirroring
  `src/compute/attention_dispatch.cpp`); the short-circuit limit above is what genuinely
  remains, for both — **and as of 2026-08-05 it is CLOSED as WON'T FIX with a mechanism, not a
  shrug.** The obvious dissolution is the one that worked twice elsewhere this week: make the
  model the single source of the order and have the dispatch *call* it, so the two cannot drift
  (`GPUBatchPool::demand_bytes` and `Qwen3VLPipeline::patch_budget` both do exactly that).
  **It does not apply here, and the code says why in its own comment.** The observations the
  verifier replays are partly **outcomes of attempting a tier**, not predicates evaluable in
  advance: `obs.smallM_available` is set at `src/exec/moe/moe_runner_grouped.cpp:678`
  *after* the down-dispatch succeeded, under the comment *"Again the outcome, not the gate: a
  smallM gate/up or down dispatch failure falls through to GROUPED below"*, and
  `obs.grouped_ready` the same way at `:705`. Filling the observation set eagerly would mean
  running every tier, which is the cost the short-circuit exists to avoid. So the model can only
  ever be replayed against a **prefix** of the chain, and a tier reordered ahead of the winner is
  invisible by construction — a property of a chain whose predicates include "did this actually
  work", not a gap to close.
  **Grep trap, third of this session:** `rg 'obs\.[a-z_]+ ='` reports three assignments and
  misses `obs.smallM_available` / `obs.smallM_under_threshold`, because `[a-z_]+` does not match
  the capital M — two of five fields read as never assigned. Same family as `-h` being `--help`
  and `-E` being `--encoding`: a pattern that returns a plausible smaller number.
  **Lesson for this ledger: an open entry that records one half of a
  symmetric problem reads as if the other half were closed.**
  **The MoE verifier is runtime-verified**, on Qwen3-30B-A3B-NVFP4-Modelopt, all three
  tiers, both directions — the real image silent and a build with
  `select_moe_prefill_path` forced to `LEGACY` firing and naming both answers, for
  `device_args`, `grouped` (`--set moe.nvfp4_device_args=false`) and `small_m`
  (`+ --set moe.nvfp4_smallM=true`). The silent run alone would not have shown this: a
  check that is never reached is silent too, which is exactly how #1205's resolved-dispatch
  line went unnoticed. The one-shot guard also holds — one error line although the tier
  fires on every layer.
- **F-5 (rest)** — GPU CI lane: **declined by the repo owner, 2026-08-03.** The job and its
  nightly trigger stay dormant in `.github/workflows/ci.yml`. Consequence: `make verify-fast`
  locally is the only thing that ever runs a CUDA kernel against correctness or perf.
- **F-9** — cuBLASLt algorithm selection unpinned. **Closed 2026-08-04 by fixing the
  estimator, not by persisting the result** (`src/compute/gemm.cpp`). The magnitude the audit
  inherited was never measured; measuring it is what redirected the fix.
  **Measured on Qwen3-1.7B, 5 fresh processes, 8 shapes** (`diagnostics.log_gemm_algo`, and
  note the path is only reachable at all from dense BF16/FP16 SafeTensors and the vision
  encoders — a Q8_0 GGUF, including the perf-gate model, never enters it):
  the instability is **entirely in near-ties**. Every shape whose best candidate is genuinely
  ahead already picked the same one every time — M=512 N=6144 K=2048 spans 0.196-0.449 ms and
  chose cand[0] in 5/5, its cost reproducing to **0.3 %**, and it chose right even in a run
  where cold clocks inflated everything ~5x. Every unstable shape had its top candidates inside
  ~5-10 %, i.e. inside the measurement's own error, so what a flip costs is bounded by how close
  the tie is. Result 4/8 shapes stable before, **7/8 after**, the eighth alternating between two
  candidates that are equal within noise *and* both 8-45 % ahead of the heuristic — so it now
  takes a gain it previously threw away. No load-time cost (alternating A/B: 60.6 s vs 61.8 s
  median) and no throughput cost (311.0 vs 308.8 tok/s).
  **R-16 (persist the algo per shape+dtype) is REJECTED, not deferred.** Selection timed each
  candidate exactly once; a cache would have frozen whatever that noisy first run chose and
  handed it to every later process, converting a per-process mispick into a permanent one — on
  top of needing invalidation against driver and cuBLAS version, for an opaque blob cuBLAS does
  not promise is portable across library versions. Anchor: the timing loop in
  `benchmark_and_select_algo`, `src/compute/gemm.cpp`.
  **Two designs were built and measured and did NOT work — do not re-try them blind:**
  (1) *k interleaved rounds, per-candidate minimum across rounds.* Assumes per-sample jitter.
  The noise is not jitter but **sustained slow windows**: a contaminated run inflates every
  candidate together (one run put all 8 candidates within 20 % where a quiet run spreads them
  over 40 %), so a minimum taken inside that window is just as wrong, and the longer selection
  window even made the previously-stable M=512 shapes flip.
  (2) *Requiring the same candidate to win every round.* Two challengers that are tied with each
  other but both clearly ahead of the heuristic split the round wins, unanimity fails, and the
  fallback keeps a base that is 8-45 % slower.
  What works is a **paired comparison inside each round** — every candidate against `base` timed
  in that same round, and it must win by `kAlgoMargin` in *every* round. Contamination scales
  both sides, so the ratio still carries signal where absolute times carry none. Plus sizing the
  timed window (`kTargetWindowMs`) instead of fixing the rep count: five reps at M=16 timed
  ~30-120 us, which is mostly launch overhead, and that is why small M was a coin flip while
  M=512 was not. **Mutation-validated**: with `base` forced to the *last* valid candidate, the
  switch fires on all four shapes with a real spread (M=512 N=6144 back to cand[0], 2.2x) and
  correctly stays put on the two where nothing is 10 % better.
  **A 3 % margin was tried first and was useless** — it sat below the residual noise. Set a
  threshold like this from the measured spread, not from what sounds tight.
- **F-10** — `src/runtime/config.h` included by 22 files in `src/exec/`. **CLOSED 2026-08-04
  (#1227): the nine sections are lifted into `src/core/dispatch_policy.h` and `src/exec/`
  includes `runtime/config.h` zero times.** Re-pinned 2026-09-05 (AUDIT_ARCH_2026 P0-1): one
  include is back, `src/exec/pre_dequant_phase1_fp16_cache.cpp` (added by #1388, reads only
  `runtime_config().gemm.fp8_ssm_proj`, which `executor.h` already serves as `DispatchPolicy`);
  removed 2026-09-06 (#1922, dispatch #14): `rg -c 'runtime/config.h' src/exec` = 0 again, and
  `tools/check_layering.py` now fails on any unpinned backward layer include, so the line
  cannot come back unnoticed. The scoping below is kept because it is what
  redirected the fix away from the audit's proposal — read it before proposing a POD
  extraction anywhere else in this repo. **Scoped by
  measurement 2026-08-03, and the audit's estimate is low by 2x.** It proposes extracting
  "the ~30 dispatch-relevant keys" into a `DispatchPolicy` POD; `src/exec/` actually reads
  **59 distinct RuntimeConfig leaves** across nine sections — gemm 15, attention 13, moe 12,
  diagnostics 7, gdn 6, generation 2, ffn 2, speculative 1, kv_cache 1 — at 91 read sites in
  21 of the 22 files. So the POD is 59 fields and every read site changes.
  **Access is per-object, not global**: `runtime_config()` in `exec/` is a member accessor
  on `GraphExecutor` (`src/exec/executor.h:422`) and `QuantPipeline`
  (`src/exec/quant_pipeline.h:86`), reached as implicit `this->`. `exec/` includes no
  `engine.h`. Anyone reading the 79 unqualified call sites as a process-global will
  mis-model the fix — there is still no process-global `RuntimeConfig`.
  **Both cheap alternatives are closed, tested:** forward-declaring instead of including
  fails because 21 of 22 files read real members and the owning classes hold the type by
  reference; and splitting `config.h` by section does not help for the same reason, even
  though **roughly half the churn (Runtime 67, Vram 19, Server 5, Rope 5 of ~194 hunks)
  lands in sections `exec/` never reads**. The saving is real but unreachable without
  changing what the owning classes hold — which is the POD extraction itself.
  Cost of leaving it: 85 TUs x 130 commits/6mo, the highest in the repo.
  **Design settled 2026-08-04, three facts the R-18 sketch does not mention:**
  (a) `engine_init_resolver.cpp` still *mutates* the config after load
  (`runtime.deterministic_gemm = true`, two sites), and `GraphExecutor` holds a
  live `const RuntimeConfig*`, not a copy — so a resolved-once POD is a semantic
  change, not only a mechanical one. It is safe **only** if filled after the
  resolvers: they run at `engine.cpp:851-856`, `set_runtime_config()` fires from
  `init_weights()` at `:972`, and nothing writes the config after that.
  (b) The cheaper shape is not the audit's 59-field POD but the **nine sections
  by value** — `gemm attention moe diagnostics gdn generation ffn speculative
  kv_cache` — which turns all 91 read sites into a prefix rename
  (`runtime_config().gemm.x` -> `dispatch_policy().gemm.x`) and removes the
  drift risk between POD and config that a hand-enumerated field list carries.
  The rename itself landed 2026-09-06 (#1922, dispatch #14, AUDIT_ARCH_2026 G-2): the
  accessor is `dispatch_policy()` on `GraphExecutor` and `QuantPipeline`, 143 sites, and
  `runtime_config()` names only `Engine`'s full `RuntimeConfig`.
  (c) Those sections are nested inside `RuntimeConfig`, so they must be lifted
  out — and that is nearly free: **exactly one** explicit `RuntimeConfig::<Section>`
  reference exists across `src/ tools/ tests/`.
  What remained was volume, not uncertainty — and that is what shipped in #1227: nine
  structs lifted into `core/`, the policy filled after the resolvers, 91 accessors
  renamed, the include dropped from 22 files. **Prediction (b) held**: sections-by-value
  made every read site a prefix rename, instead of a hand-enumerated 59-field POD that
  could drift from the config it mirrors.
- **F-12** — `src/memory/vram_allocator.cpp`: **48** live references (2026-08-05), down from
  56, 67 and the audit's 84. `src/vision/` is at **zero**.
  **RE-SCOPED 2026-08-05: the remaining 48 are mostly NOT a migration backlog, and treating them
  as one would burn a campaign on something that cannot work.** The audit frames `VRAMAllocator`
  as "a sixth allocator" coexisting with the tier design. For the consumers migrated so far that
  was right. For most of what is left it is not, and the reason is structural:
  **the engine arena is a fixed-capacity bump allocator opened in `Engine::init` BEFORE the
  weights upload, while the remaining consumers are sized from what is left AFTER it.**
  - **The KV pool cannot be an arena tenant.** `kv_cache.cu:42` sizes it
    `n_layers * max_blocks * 2 * block_bytes`, and `max_blocks` comes from the measured residual
    — that is the whole point of the #1103 fix (`AUDIT.md` B23: caches build first, KV takes the
    residual). You cannot pre-reserve a fixed arena for a quantity defined as "whatever is left".
    Same for the pre-dequant phase caches: `effective_free_vram`/`cudaMemGetInfo` appears in
    `pre_dequant_phase3_{moe,nvfp4_decode,cutlass}.cu` and `engine_kv_cache_init.cpp`, which is
    exactly the set still on the allocator.
  - **Grow-on-demand buffers cannot be arena tenants either.** `d_penalty_tokens_`
    (`engine_sampling_stop.cpp:219-223`) frees and re-allocates larger when a request needs more;
    a bump allocator has no free.
  - **`GPUBatchPool` was the one genuinely migratable consumer, and it is done (2026-08-05).**
    Its dimensions are config-derived — `blocks_per_seq = (max_seq_len + kv_bs - 1) / kv_bs` — so
    it is answerable at arena-open time, unlike everything above. I1 **473 -> 471**.
    **State the value honestly: the pool is 0.06 MiB on an 8B/4096 config**, so this bought no
    VRAM and the arena's 1/8 alignment slack (~43 MiB there) would have absorbed it regardless.
    What it bought is two fewer driver call sites and the last config-sized tenant sitting in the
    tier it belongs to. No anti-drift test was added and none is needed — unlike the vision case,
    `allocate()` calls `demand_bytes()` itself, so there is only ever one formula.
    `with_swa_tables` is a KV-init decision not known when the arena opens, so the reservation
    assumes it; guessing high costs a few hundred KiB and guessing low would exhaust the arena.
  **So the honest reading is that `VRAMAllocator`'s residual job is the acquisition path for
  tiers sized after the upload, and F-12 should be judged on that, not on driving the count to
  zero.** Do not re-open it as "48 to go". Anchors: `src/memory/kv_cache.cu`,
  `src/runtime/decode_step/decode_step_sample.cpp`, `src/runtime/batch.cpp`.
  **One prior in `AUDIT.md` B80 is out of date and cost me a wrong turn:** it says always-on pool
  bookkeeping is "what A7 step 6 is actually waiting on". That shipped — `MemAccount::note()`
  (`src/memory/mem_account.cpp:48`) is now deliberately NOT gated on `enabled_`, with the 35B KV
  collapse recorded in the comment right there. Step 6 is not blocked on it any more. Still open, but shrinking; count with the allocator's own files and comment
  lines excluded or you get 103 and read a regression that is not there — and count the type
  name alone, since adding `vram_alloc`/`vram_alloc_force` gives 104.
  **First consumer migrated 2026-08-04: the Qwen3-VL vision tower** (`qwen3vl_vision_upload.cpp`),
  which the audit named as the place the tier model was never applied. 792.2 MiB on
  Qwen3-VL-4B now comes from the T2 engine arena instead of `VRAMAllocator`.
  **The blocker that had to be solved first — and the reason to solve it the same way for the
  next consumer:** the arena opens at `engine.cpp:915`, *before* `init_weights()` and long
  before the vision warmup uploads anything, so a tenant whose bytes are only known at upload
  time cannot be charged. `qwen3vl_vision_tower_device_bytes()` answers it from shapes alone by
  walking `qwen3vl_visit_vision_tensors` — the same list the upload walks, so the reservation
  cannot drift from what is taken. Verified exact: predicted 792.2 MiB, uploaded 792.2 MiB.
  **Second increment, 2026-08-04: the pipeline and encoder scratch followed** (a further
  224.1 MiB on Qwen3-VL-4B at the default 4096-patch budget). The "`max_patches` is not known at
  arena-open time" objection this entry recorded an hour earlier was **wrong**: the budget is
  `runtime.vision_max_patches` (or 4096) rounded down to the merge unit, all config, none of it
  weights. It now lives in one place, `Qwen3VLPipeline::patch_budget()`, called by both
  `Engine::init` for sizing and the vision warmup for the actual init, so the two cannot drift.
  `src/vision/` references: **19 → 8**, repo-wide **67 → 56**.
  **The anti-drift device is the finding worth keeping.** Tower sizing could reuse the upload's
  own visitor; the scratch cannot, because the buffers are assigned to named members. So
  `demand_bytes()` duplicates the list and `taken_bytes()` accumulates what init actually took,
  and `Qwen3VLPipelineTest.ReservedBytesMatchTakenBytes` asserts they are equal. It earned its
  keep on the first run by failing: `taken_bytes()` counted only the pipeline's own 32.0 MiB and
  not the encoder's 192.1 MiB. **Mutation-validated**: dropping the FFN term from
  `Qwen3VLEncoder::demand_bytes` under-reserves by 32 MiB and the test fails.
  **Gemma's mmproj path migrated 2026-08-05 — F-12's vision line item is closed.**
  `src/vision/` now has **zero** `VRAMAllocator` references (19 at the start of this campaign),
  and the I1 allowlist loses three files outright: **482 -> 473 direct allocation sites**, with
  `vision_encoder.cu`, `vision_loader.cpp` and `vision_model.cpp` deleted from
  `tools/alloc_allowlist.txt`. What remains in `vision_pipeline.cpp` is a per-image fallback for
  when the pre-taken pixel buffer is too small — request-scoped, so it belongs to a scratch tier
  and not to T2; leaving it is deliberate.
  **The scoping note this replaces was right about the problem and wrong about the fix.** It
  proposed splitting `load_vision_gguf` into parse and upload so the arena could be sized before
  the file loads. That would have meant keeping the mmap alive across two phases and widening
  every tensor slot with its wire type and transpose flag. **The cheaper answer is to run the
  same function twice, once counting**: `VisionUpload{dry}` replaces every allocation with an
  addition, so `vision_gguf_probe()` and the real load are literally the same code path and
  cannot drift. Cost is one extra header/descriptor parse — the dry pass never touches tensor
  payloads and mmap is lazy.
  **Both anti-drift guards are mutation-validated, and they are checked inside the golden runs
  rather than in tests of their own** (`tests/test_vision_golden.cpp`): `load_vision_gguf` reports
  its raw byte total so probe-vs-actual is an exact comparison, and the encoder asserts
  `demand_bytes() == taken_bytes()`. Dropping the FFN term from `VisionEncoder::demand_bytes`
  fails the second; making the dry pass skip the transposed tensor fails the first.
  **Measured on Gemma-3-4b:** mmproj-F16 is 812 MiB on disk, and the tower plus encoder and
  pipeline workspace now come out of the arena instead of 9 raw `cudaMalloc` sites.
  **One trap worth keeping:** the first version of the arena guard compared the arena's `used()`
  against the raw byte sums and failed — the arena pads every take to 256 bytes. Compare raw
  sums to raw sums, or budget the alignment explicitly; `used()` is not the number the demand
  functions produce.

  **Ownership note:** the previous scheme documented the tower's blocks as caller-owned
  precisely because "a tower holding pointers into an allocator it does not own is a
  use-after-free the moment a teardown order puts the allocator first". The arena removes the
  per-block free entirely, so that hazard is gone rather than relocated.
  **Test trap, hit and fixed:** `Qwen3VLPipelineTest` builds its own `VRAMAllocator` and no
  arena, so all four cases failed the moment the tower became an arena tenant. Fixtures now open
  a `ScopedEngineArena` sized from `qwen3vl_vision_tower_device_bytes()` rather than a literal,
  so a changed fixture checkpoint cannot silently outgrow it. **Mutation-validated**: halving the
  fixture arena fails all four. Note these tests were *skipped*, not passing, until
  `IMP_TEST_MODEL_QWEN3VL` was set — the run that looked greenest tested nothing.
  **Second trap, found by setting that variable: `Qwen3VLPipelineTest` only runs from the source
  tree.** It loads `tests/fixtures/vision_test_64.png` by relative path and the `imp:test` image
  ships no `tests/` directory, so setting `IMP_TEST_MODEL_QWEN3VL` for an image run turns three
  silent skips into three `encode_file` failures that look like a code defect and are not. Run
  them with the repo mounted (`-v $PWD:/src -w /src ./build-dev/test-e2e`), or leave the variable
  unset for image runs — the documented full-suite recipe does the latter, which is why its
  reference state is 1 failure.

- **The memory plan is a SHADOW today — `PlanInput::features` is mostly unfilled, and that is
  not a bug.** `plan.cpp:111` sums `vision_tower_bytes` and `spec_decode_bytes` into
  `engine_persistent`, but production writes neither: `plan_shadow.cpp:29-31` fills only
  `ssm_state_bytes`, `n_swa_layers` and `swa_live_tokens`, and the only writers of
  `vision_tower_bytes` in the tree are `tests/test_memory_plan.cpp:172,279`. A field that only
  tests set looks exactly like the vacuous-pass pattern this ledger keeps recording, so it is
  worth stating plainly why it is not: `plan_shadow.cpp`'s own comment says the plan gets its
  real shape at **A7 step 6**, "where the plan runs BEFORE the upload and charges everything
  from a clean slate", and `AUDIT.md` B80 records what step 6 is waiting on (always-on pool
  bookkeeping). Until then the plan advises and does not allocate, so an unset feature field
  costs nothing at runtime. **The number that IS authoritative is the arena capacity at
  `engine.cpp:915`** — that is where a missing tenant actually under-reserves, and that is where
  the vision tower was added. Do not "fix" the plan fields in isolation and read it as closing a
  VRAM gap.
- **F-24** — `src/runtime/engine.h` god-header. **Its proposed fix is REFUTED by measurement,
  and a different lever was shipped instead (2026-08-04).**
  The audit proposes extracting the spec-decode member block into a `SpecDecodeState` struct,
  "the largest self-contained cluster". Largest by member count — **not where the churn is**.
  Of the 130 commits touching `engine.h` in six months, **3 (2 %) change spec/MTP lines only**;
  92 (71 %) do not touch spec at all. So the extraction removes ~2 % of the churn at best, and
  only if `Engine` held the struct by pointer — held by value, `engine.h` includes the new
  header and the same TUs rebuild for **zero** gain. Do not build it.
  **Churn is spread across every concern, which is the actual diagnosis:** request/sched 58
  commits, kv/cache 52, memory/vram 44, graph 40, spec/mtp 38, sampling 35, vision 11.
  `engine.h` changes because `Engine` is the coordination point for all of it, not because one
  extractable cluster is hot. **A full pimpl of the private state has a measured ceiling of
  42 %** (54 of 130 commits touch only the private section) — that is the honest number for
  anyone considering it, against an indirection on the decode path.
  **What was shipped attacks the other factor.** Cost is fan-in × churn, and fan-in was the
  cheap half: `src/api/imp_internal.h` had 17 includers and pulled `runtime/engine.h` in for all
  of them, while storing nothing but a `std::unique_ptr<imp::Engine>`. Forward-declaring
  `imp::Engine` there and moving `ImpContext_T`'s ctor/dtor out of line (the single point where
  `unique_ptr` needs the complete type) took `engine.h` from **33 to 23 rebuilt TUs, -30 %** —
  cost 4257 → 2967, better than the refuted extraction's 2 % and a fraction of the risk.
  **Method note, because a loose grep cost me a wrong answer here:** `rg 'engine\.|Engine::'`
  reported nine consumers needing the include, three of which were matches on
  `batching_engine.`. Deleting every candidate include and letting the compiler name the
  failures gave the true set — **two**. Measure fan-in with reverse BFS over the include graph;
  a forward walk with memoisation silently poisons its cache on include cycles and reported
  2 of 463 TUs.
  **2026-12-02, owner:** `Engine` gets split for cohesion, not rebuild cost (B-172,
  `docs/archive/plans/2026-12-02-engine-split.md`). The rebuild verdict above stands; the plan claims no
  compile-time gain and keeps components by value (no pimpl on the decode path).

## H — AUDIT_ARCH_2026 dispatch queue: what closed and on what evidence

The 2026-09-05 audit ([`AUDIT_ARCH_2026.md`](../archive/audit/AUDIT_ARCH_2026.md), P3) was a 15-item
dependency-ordered queue, worked as 24 dispatch rows (#1909-#1927, #1939-#1946). One row
per finding as it closed; the report's own "P5 - Dispatch log" carries the same state, and
the two must agree. Queue CLOSED 2026-09-08: every finding of the audit has a row here or
a P2 kill-list verdict; nothing is open in the queue.

| Finding | Verdict | Anchor | Landed |
|---|---|---|---|
| B-1 `logit_bias` arena slots never re-armed | FIXED — `sampling_cleanup_bias()` + a registered hook in `sampling_penalties.cu`; `SamplingTest.LogitBiasRearmsAfterStaticReset` fails without the hook (arena `used()` does not move on the second preallocate) | `src/compute/sampling_penalties.cu` `sampling_penalties_reset_static_cuda_state` | #1909 |
| B-2 lazy device statics outside the reset registry | FIXED — `sampling.cu`, `gemm_moe_fused_tc.cu`, `ffn_sparsity_probe.cu`, `spec_mtp_decode.cpp` register hooks; `mmq_q4k_imma_tile.cu`'s source-pointer-keyed weight-plane cache (same hazard `mmq_q8_imma.cu` documents) too. Gate: `tools/check_static_reset.py` (candidate = lazy static of pointer/handle/class type + an acquisition; re-arm = hook or `engine_arena().generation()`), two-way allowlist, `--selftest` 11 cases. `~Engine` now flushes the FFN probe BEFORE closing the arena it read from | `tools/check_static_reset.py`, `scripts/ci_static_gates.sh` alloc group | #1909 |
| B-3 `s_h_normed` sized from the first model's `d_model` | FIXED — T2 arena take with a capacity field and a reset hook (`spec_mtp_decode.cpp` `mtp_prenorm_scratch`); `imp.conf.example` `mtp_prenorm_h` reconciled to the code default `true` | `src/runtime/engine_scheduler.cpp` | #1909 |

| F1-1 GGUF `n_dims > 4` stack write | FIXED — `parse_tensor_infos` fails the reader on `n_dims > 4`; `GgufFaultInjection.FiveDimWordsAreRefusedAtParse` + `NDimsAboveFourIsRefused`. The plain build cannot tell the trees apart (the 5-dim tensor is refused downstream on both, after the write); the ASan lane is the oracle | `src/model/gguf_parse.cpp` | #1910 |
| F1-2 mmproj loader: no bounds check, own parser fork | FIXED — the 180-line fork of `BinaryReader` / value parser / tensor-info loop is deleted; `vision_loader.cpp` uses `gguf_loader_internal.h`, sets `data_base`/`data_limit`, refuses the file on `!gguf_tensor_in_bounds`, clamps the reserve, refuses zero/negative config dims and `block_count > kMaxModelLayers` (the fork also divided by a file-supplied `patch_size`) | `src/vision/vision_loader.cpp` | #1910 |
| F1-5 `block_count` sized arrays before the cap; `swa_layers[i]` unguarded | FIXED — `validate_declared_dimensions` right after `block_count` is read (the expert half stays where it was, still before the expert resizes); `swa_layers[i]` size-guarded. `Gemma4BlockCountAboveLimitIsRefusedBeforeSizing`, `Gemma4ShortSlidingWindowPatternIsNotOverread` | `src/model/gguf_loader.cpp` | #1910 |
| F1-7 `bos_token_id` unbounded to the embedding gather | FIXED — bos/eos outside `[0, tokens.size())` refuse the file; `SpecialTokenIdOutsideVocabIsRefused` fails with the check removed | `src/model/gguf_loader.cpp` | #1910 |
| F1-11 truncated shard: `size() - stensor_count` wraps | FIXED — the shard path got the fourth `failed()` check; no split-file fixture, so no test | `src/model/gguf_loader.cpp` | #1910 |
| F1-12 fuzz coverage 2 of 10 parsers | PARTLY — `fuzz_gguf` (`load_gguf`) and `fuzz_mmproj` (`vision_gguf_probe`, the dry pass) in `tests/test_fuzz_corpus.cpp` and the `Sanitizers` job: 8 of 10. Open: `config.json`, Jinja, SentencePiece, warm cache, LoRA | `fuzz/fuzz_gguf.cpp`, `fuzz/fuzz_mmproj.cpp` | #1910 |

| I-1 = D-3 five model-backed suites run from no target | FIXED — second container in `make test-e2e` with `IMP_TEST_MODEL`/`IMP_TEST_GGUF` = Qwen3-8B-Q8_0 (the model the lock rows name) running `GreedyLockTest.*:DegenerationTest.*:PrefixCacheE2ETest.*:TokenizerCompatTest.*:TensorKindCoverage.*`, a third for the NVFP4-cortecs lock rows. First run: 11 green, the greedy lock RED on the `17 + 25` row for both checkpoints (trajectory moved after token 3 to the continuation llama.cpp gave in the 06-04 verification; answer unchanged); rows regenerated with `IMP_LOCK_PRINT=1`, the mover is unrecorded because nothing ran the lock for 3 months. **2026-11-24: the class was open a third time and is now gated**: 15 `IMP_TEST_MODEL_*` names plus `IMP_MTP_MODEL` were set by no target, script or workflow (Inkling 17 tests in 3 files skipped green; [`AUDIT_ARCH_2026_11_24.md`](AUDIT_ARCH_2026_11_24.md) X-1). `tools/check_test_model_env.py` (`ci_static_gates.sh` `lanes`, `make check-test-model-env`) fails a model variable read under `tests/` that no non-comment line of `Makefile`, `scripts/` or a workflow sets, unless `tools/test_model_env_allowlist.txt` lists it with a reason; a stale or reasonless entry fails too. 9 of the 16 wired (3 new `make test-e2e` groups `inkling`, `mtp-identity`, `drafters`; FP8 in `batch-invariance`; Kimi parity in `make test-gpu`), 7 listed (3 without a local checkpoint, 3 without a local reference dir, 1 fixture-backed override). Not gated: the reference-dir variables (`IMP_TEST_INKLING_ORACLE`, `IMP_TEST_*_REF`), so 17 of the 19 Inkling tests still skip unless `INKLING_ORACLE=` / `INKLING_KLD=` are passed | `Makefile` `test-e2e`, `tests/refs/e2e_greedy_locks.h`, `tools/check_test_model_env.py` | #1911 |
| I-3 `make verify` red by construction | FIXED — `_LANE_FILTER` synced; `scripts/check_lane_filter_copy.sh` (`guard_lane_filter_copy`, unit lane) diffs the two literals, fails on the stale copy (mutation run) | `scripts/check_lane_filter_copy.sh` | #1911 |
| I-7 Makefile filters unguarded against "matches nothing = PASSED" | FIXED — `scripts/check_makefile_filters.sh` (`guard_makefile_filters`, unit lane) resolves every `--gtest_filter` literal against the binary the line names, 17 patterns; it found a LIVE one: `Makefile` ran `test-text --gtest_filter="*Qwen38TokenizerParity*"` for a suite in `test-e2e`, "0 tests, PASSED" on every `make test-gpu` | `scripts/check_makefile_filters.sh` | #1911 |
| I-8 `make test-gpu` sets no model env | DOCUMENTED, not changed — the target's comment states it (every macro, not every checkpoint; the battery is `make test-e2e`); adding three checkpoints to one process hits the VRAM ceiling TEST_INVENTORY section 5 records | `Makefile` `test-gpu` | #1911 |
| H-1 dependency-pin check only in advisory Lint | FIXED — `deps` group in `ci_static_gates.sh` runs `check_dep_pins.sh` offline (sed/grep over two tracked files); Lint keeps `--online` | `scripts/ci_static_gates.sh` | #1911 |
| H-4 pinned baselines executed by nothing; "CI TTFT gate" claim | DOC-FIXED — `docs/BENCHMARKS.md` and the north-star `_ttft_note` now say `make verify-north-star` only, no hook or CI; the targets stay (no new release stage: the 41-day-old pin would red on H-3 first) | `docs/BENCHMARKS.md`, `tests/perf_baseline_north_star.json` | #1911 |
| G-6 function gate stopped at the first column-0 `}` | FIXED — brace-depth walk ignoring comments and string literals (`_braces`), 2 new selftest cases (12/12); the hidden body measures 556 and is allowlisted with a reason (split deferred to dispatch #8, same tiers); no other allow entry moved | `tools/check_function_size.py` | #1911 |

| F2-1 = F1-4 request `model` field resolves any existing path | FIXED — `tools/imp-server/model_name_policy.h`: basename (looked up among `--models-dir` entries) or `org/repo` id (HF cache, `path_within` containment), every path shape refused; 9 CPU tests; real binary with a model loaded and `--models-dir`: `/models/Qwen3-8B-Q8_0.gguf` (an existing file) answers 404 `model_not_found` where it used to swap | `tools/imp-server/model_name_policy.h`, `tests/test_model_name_policy.cpp` | #1912 |
| F2-3 + E-5 `--max-concurrent` guard blocks on `state.mtx`; no readiness signal | FIXED — `unique_lock(state.mtx, kObservabilityLockTimeout)` in pre-routing, timeout -> 503; `GET /ready` 200 only when an inference request would be taken, else 503 with `no_model` / `suspended` / `swapping` / `draining` (`ServerState::swapping` spans `load_model_into_state`, read lock-free) | `tools/imp-server/main.cpp`, `tools/imp-server/handlers.cpp` `handle_ready` | #1912 |
| F2-2 no connection-level backpressure | DOCUMENTED — `limit_conn` in the DEPLOYMENT.md nginx block with the reason (both imp-side guards run after the body is read; the pool is `--max-concurrent + 8` threads) | `docs/DEPLOYMENT.md` | #1912 |
| E-6 shutdown has no reject-new phase and no drain | FIXED — `g_draining` set first in the signal handler (accepted inference requests answer 503), `shutdown_drain_watch` cancels what still runs after `server.model_swap_drain_ms` (B-203: until then the budget started only after the listener had joined every handler, so it bounded nothing); `docker-compose.yml` `stop_grace_period: 75s` | `tools/imp-server/handlers_admin.cpp`, `tools/imp-server/main.cpp`, `docker-compose.yml` | #1912, B-203 |
| D-1 a device fault that does not throw is cleared once per forward and never surfaced | FIXED - `src/core/cuda_errors.h` (class table, `cuda_clear_or_throw`, `cuda_sync_or_throw`); forward() pre-check throws on a sticky class, the three sampler syncs throw on any failure, `BatchingEngine` probes `cudaPeekAtLastError()` after every step and `submit()` refuses while faulted; non-streaming 500 `internal_error` (`engine_faulted` / `engine_step_failed`), stream `error` event, `/ready` 503 `engine_faulted`; `DeviceFaultSignalTest` (model-backed threadsafe death test) red on the mutant with the throws and the probe removed: "in-flight request finished with length" | `src/core/cuda_errors.h`, `src/exec/executor_forward.cu`, `src/exec/output/exec_sampler_sampling.cu`, `tools/imp-server/batching_engine.cpp`, `tests/test_cuda_fault_signal.cu`, `tests/test_batching_engine_fault.cu` | #1913 |
| E-1 per-request LoRA switch is prefix-cache-blind and unlocked against the decode worker | FIXED - `Request::prefix_salt` (image hash folded with the active adapter, `Engine::prefix_salt_`) read by all 5 lookup/publish sites; the finish-time publish (`engine.cpp`) gets the image-hash guard it lacked; the handler resolves the name into `Request::lora_id` and the batching worker switches at admission once `active_requests_` is empty (FIFO barrier); `LoraHotSwap.AdapterIsAPrefixCacheKeyAndAnAdmissionBarrier` red on both mutants (fold dropped: B reuses 160 tokens of A's KV; barrier dropped: `decode_batch_max` 2) | `src/runtime/engine.cpp`, `src/runtime/request.h`, `tools/imp-server/batching_engine.cpp`, `tools/imp-server/handlers_chat_core.cpp`, `tests/test_lora.cpp` | #1914 |
| F1-6 adapter dims never checked against the base model | FIXED - sign / `INT32_MAX` / saturating product, payload must equal `numel * elem` before the host copy, A/B rank must agree (`lora_adapter.cpp`); `LoraAdapter::check_dims` against `LoraDims` in `Engine::lora_load`, refused `IMP_ERROR_INVALID_MODEL`; `LoraHotSwap.AdapterShapesAreHeldAgainstTheModel` (K+64, N+128, [2^20, 2^20] over 64 bytes) + `LoraDimsTest` x3 (unit) | `src/lora/lora_adapter.cpp`, `src/lora/lora_adapter.h`, `src/runtime/engine.cpp`, `tests/test_lora_dims.cpp` | #1914 |
| E-9 roadmap overstates two serving rows | FIXED - "per-key rate limit" -> `--api-key` (one key), per-client-IP rate limit; adapter row states one-at-a-time serialization | `docs/ROADMAP.md` | #1914 |
| C-1 mid-flight KV exhaustion untyped (finish "cancelled") | FIXED - `CancelReason::KvCapacity` set at the 4 mid-flight sites (`engine_scheduler.cpp` decode append + SWA prepare, `engine_prefill.cpp` chunk allocate + SWA prepare); `ServingSignalsTest.MidDecodeKvExhaustionFinishesAsCapacity` (24-block pool, cancel mid-decode) red on the decode-site mutant: finish "cancelled" | `src/runtime/engine_scheduler.cpp`, `src/runtime/engine_prefill.cpp`, `tests/test_serving_signals.cpp` | #1915 |
| C-5 `imp_queue_time_seconds` measured worker pickup, not the scheduler queue | FIXED - `Request::t_scheduled` stamped at the scheduler's first-batch promotion, `queue_ms` closed from it by the worker; `imp_queue_waiting` / `imp_queue_running` gauges (worker-refreshed atomics); `ServingSignalsTest.QueueTimeIsTheSchedulerWaitAndTheSplitIsVisible` red on the "closed from t_submit" mutant (reads 0) | `src/runtime/scheduler.cpp`, `src/runtime/request.h`, `tools/imp-server/batching_engine.cpp`, `tools/imp-server/handlers_misc.cpp` | #1915 |
| C-6 per-request speculation counters dropped | FIXED - `add_spec_usage_` (`handlers_internal.h`) on chat / completions / stream usage, Anthropic and Responses pass-through, `imp.spec_*` span attributes; `SpecUsage` x2 + two transform tests (unit), `ServingSignalsTest.SpeculationCountersReachTheRequest` (1 verify, 64 drafted, 62 accepted) | `tools/imp-server/handlers_internal.h`, `handlers_chat_core.cpp`, `handlers_chat_stream.cpp`, `handlers_chat.cpp`, `anthropic.cpp`, `responses.cpp`, `tracing.h/.cpp`, `tests/test_spec_usage.cpp` | #1915 |
| C-9 `speculative` dropped by the Responses bridge | FIXED - bridged next to `priority`; `ResponsesTransform.TextFormatAndKnobs` asserts both | `tools/imp-server/responses.cpp`, `tests/test_responses_transform.cpp` | #1915 |
| A1-1 GEMM registry serves 10 of 19 keys, three dispatchers | DECIDED (b) + FIXED - owner decision 2026-09-05: retire, not migrate. The 9 registrations no dispatch site constructs (`{FP16,F16}` x2, `{FP16,Q4_K,false}`, FP8 x2, NVFP4 GEMV+GEMM, MXFP4 x2) and their five `gemm_kernel_*.cu` files are deleted, the FP16 pair in `gemm_kernel_registry.cpp` with them; the W8A8 FP8 copy that had drifted from the live W8A16 path is gone. `GemmKernelRegistryTest.RegistryHoldsExactlyTheProducedKeys` pins `size() == 10` and NoMatch on the 9 keys (red with one registration re-added); `GgufWrongMIsOne` had been answered by the dead Q4_K-IMMA key and now asserts NoMatch. Header comment rewritten, `entries_[32]` -> `[16]`, the dead `fp8_*` / `dequant_scratch_size` args fields dropped. Two dispatchers remain (`gemm_via_handle_` + the table it consults; S-2 unchanged) | `src/exec/gemm_kernel_registry.{h,cu}`, `tests/test_gemm_kernel_registry.cpp` (1801 -> 890 lines), `docs/internals/QUANT_PIPELINE.md` | #1916 |
| A1-2 `gemm.moe_imma_prefill` strands three MoE-prefill tiers, no death date | DECIDED keep - owner decision 2026-09-05: the three per-expert arms (~1000 LOC) stay as the `=false` fallback for a shape the IMMA kernel declines and as the A/B arm; reason and re-measure date 2026-12-01 at the flag; the stale "Scalar: disabled" comment replaced | `src/core/config/gemm.h`, `src/exec/moe/moe_runner.cu` | #1916 |
| A1-4 three dead host exports the 2026-08-03 sweep could not see | FIXED (2 of 3) - `gemm_grouped` + its static `run_expert_matmul` + the no-op `gemm_grouped_cleanup` (and its `engine.cpp` call), and `convert_nvfp4_to_mxfp4_hadamard` (with the `hadamard.h` include) deleted; `AUDIT.md` B13 citation into `gemm_cutlass_mxfp4_sm120.cu` re-pinned. `gemv_pdl_register` stayed for dispatch #11, which restored its `SET_MAXL1` half as `gemv_dp4a_set_l1_carveout()` (+8.2 % on the path it serves) and deleted the rest | `src/compute/gemm_grouped.{cu,h}`, `src/compute/gemm_cutlass_mxfp4_sm120.{cu,h}`, `src/runtime/engine.cpp` | #1916 |
| A1-5 `paged_attention_serves_head_dim` has no `MXFP4_KV` case | FIXED - shares the NVFP4 arm (64/128/256/512, no 96), so the resolver refuses `kv_cache.dtype=mxfp4` on a head_dim-96 model at init; `AttentionDispatchRules.PagedDecodeRefusesMxfp4KvAtHeadDim96` in the unit lane, red with the case removed | `src/compute/attention_paged.cu`, `tests/test_attention_dispatch_rules.cpp` | #1916 |
| A1-6 two pre-Hopper split-K arms compiled for a chip that never selects them | FIXED - `paged_attention_splitk_fp8_kernel`, `paged_attention_splitk_int4_kernel` and the `sm_ver >= 90` selectors deleted (`attention_paged_fp8.cu` -228 lines, `_int4.cu` -194); neither TU reads `get_device_sm_version` any more; `test-attention *Paged*` 54/54 | `src/compute/attention_paged_fp8.cu`, `src/compute/attention_paged_int4.cu` | #1916 |
| A1-7 resolved-dispatch dump blind at the gated MoE prefill arms | FIXED (prefill half) - `FUSED_Q6K` gets its producer; `FUSED_Q4K_DP4A` and `GEMMA4_GGML` added, named and recorded at their arms (`GEMMA4_GGML` retired with its arm in dispatch #15, G-7); `DispatchPaths.EveryEnumeratorHasAName` covers them. Still open: no `MoeDecodePath` enum, `run_moe_decode_fast` records nothing | `src/compute/dispatch_paths.{h,cpp}`, `src/exec/moe/moe_runner.cu`, `tests/test_dispatch_record.cpp` | #1916 |
| A1-8 `gemm_q4k_fused_moe_prefill` reachable only from a test | FIXED - deleted with `launch_scalar`, `gemm_qk_scalar_moe_prefill_kernel` and its test `test_gemm_q4k_fused_prefill` (file deleted in #1916) (-159 / -338 lines); `gemm_q4k.cu` keeps the live dp4a dense and MoE kernels | `src/compute/gemm_q4k.{cu,h}`, `CMakeLists.txt` | #1916 |

| G-5 `runtime.max_seq_len` outranked `--max-seq-len` | FIXED - `max_seq_len_operator_value(preset, file_key)` (`src/model/model_arch.h`, preset > 0 wins, else the key, else 0) in `init_compute_max_seq_len_`; the override is logged as an override, not as normal resolution; `RuntimeConfigTest.MaxSeqLenBindsAndYieldsToTheCliValue` red on the mutant "key wins when set" | `src/runtime/init/init_resolver.cpp`, `src/model/model_arch.h` | #1917 |
| G-4 C-API `kv_cache_dtype` unvalidated where `imp.conf` warns | FIXED - `imp_context_create` refuses the 5 non-KV `ImpDType` values and any out-of-range integer with `IMP_ERROR_INVALID_ARG` before the live-context count or the model is looked at; the 6 valid ones reach the resolver as pins (the head_dim fallback already covers a pin); `CApiContract.KvCacheDtypeOutsideTheSixIsInvalidArgBeforeTheModelIsLookedAt` red on the mutant (9 values answer `INVALID_MODEL`) | `src/api/imp_api.cpp` | #1917 |
| G-3 the C API has no first-party consumer | PARTLY - the fact stands (imp-cli and imp-server still link `src/` directly, not changed); `tests/test_c_api_contract.cpp` (unit lane) drives `ImpConfig` through `imp_context_create` with hostile values and a model-less handle, so the boundary is exercised where the two dispatch findings sat | `tests/test_c_api_contract.cpp` | #1917 |
| G-7 six writer-less `Overrides::Gemma4` flags read at 7 sites | FIXED (deleted, not wired) - no writer since #319 (`d2e905b8`) and no measurement asking for them; the 6 fields, the 7 read sites and the trees only they reached are gone: `try_run_moe_gemma4_ggml_prefill` with its lazy statics and reset hook, `ggml_mmvq_q4k_f32`, `MoePrefillOuter::GEMMA4_GGML`; the FP32 attention-output arm and `rmsnorm_fp32in_fp32_accum_to_fp16_kernel`; the FP32 expert-down plumbing (`moe_scatter_fused_residual_fp32in`, `MoEWorkspace::fp32_down_buf` and its init-time allocation); `GraphDemotionReason::Gemma4NoGraphs`. Measured cost of that scratch on `ee03cfe9`: Gemma-4-26B-A4B-it-UD-Q4_K_M at `--max-seq-len 4096` allocated `moe_fp32_down 352.0 MiB` on every load for a path that could not run. `force_mmvq` stays | `src/model/model_config.h`, `src/exec/moe/moe_runner.cu`, `src/exec/moe/moe_runner_batch.cu`, `src/exec/moe/moe_runner_prefill.cpp`, `src/exec/attention/attention_runner.cpp`, `src/exec/executor_workspace_buffers.cpp` | #1917 |
| G-8 `QType::Q8_1` producible from a GGUF with no path | FIXED - `parse_tensor_infos` refuses the file on wire type 9 (`reader.fail()`, the n_dims > 4 shape), the `gguf_type_to_qtype` arm is gone; `GgufFaultInjection.Q8_1WeightTypeIsRefusedAtParse` red on the mutant (the file loads with the tensor skipped); `LIMITATIONS.md` names it | `src/model/gguf_parse.cpp` | #1917 |
| G-10 4 of 23 `ImpError` entry points without try/catch, no mechanism | FIXED - `imp::api_guard(fn, body)` (`src/api/imp_internal.h`) wraps `imp_context_reset`, `imp_enable_mtp_spec_decode`, `imp_weights_snapshot_arm`, `imp_gpu_release`; the 19 inline blocks stay; `tools/check_api_guard.py` (`ci_static_gates.sh` group `api`: a body holds `try {` or `api_guard(`, or is a pure delegation to one that does) reads 23/23, 22/23 with the token removed from `imp_gpu_release`, selftest 10/10; `ARCHMAP.md` names the gate instead of asserting "all" | `tools/check_api_guard.py`, `src/api/imp_internal.h` | #1917 |
| G-12 `build_config` overrides JSON that every caller passed empty | FIXED (deleted) - the parameter, the 11 `overrides.value` reads and `load_model_into_state`'s `config_overrides` are gone; `resolve_max_batch_size(args, runtime_cfg)` keeps the CLI > imp.conf > auto order | `tools/imp-server/handlers.cpp`, `tools/imp-server/handlers.h` | #1917 |

| H-3 the single-arm 8 % gate sits inside the host's own spread; no red was ever a real regression | FIXED (paired arm added, single arm kept as the coarse net) - `make verify-ab` (`scripts/verify_ab.sh`) benches `origin/main` built into `imp:ab-<sha>` (`scripts/ab_base_image.sh`, worktree + the base tree's own dep pins, reused per sha) against `imp:test` in alternating pairs (A B, B A, A B), verify.sh's bench line, verdict = mean paired tg128 delta vs `thresholds.paired_decode_regression_pct` = 2; every pair printed, non-unanimous sign named. Calibration 2026-09-05 on `eb00defe` built twice: 6 gate runs x 3 pairs, paired means +0.20 / +0.05 / -0.17 / -0.05 / -0.03 / -0.13 %, single pairs -0.78..+0.48 %, absolute 292.27-295.00 vs 291.72-293.85 tok/s, 0 red. Planted regression (a second plain o_proj GEMV on every even layer in `run_attention`, output unchanged): paired -2.93 % (pairs -3.06 / -2.90 / -2.84, 3/3 negative) = FAIL, single-arm 284.17 tok/s = -1.05 % vs the pin = PASS. Seven probes before it (dp4a threads / heuristic, NVFP4 registration, `kKparWarps`, a double `gemv_nvfp4()`) moved the pair by -0.06..-0.56 % and the single arm not at all; `__launch_bounds__(kKparThreads, 16)` on the NVFP4 K-par GEMVs read +1.88 % (3/3), a lever recorded for its own PR. The pre-push hook runs it after `verify-fast` on `PERF_RE` diffs (`IMP_SKIP_AB=1` skips); rationale next to the number in the pin's `_thresholds_note` | `scripts/verify_ab.sh`, `scripts/ab_base_image.sh`, `scripts/pre-push.hook`, `tests/perf_baseline.json` | #1918 |
| H-2 the roofline check cannot observe the code that would move it | DOCUMENTED, not automated - CI has no GPU runner (declined F-5), so `roofline.yml` cannot measure; its README no longer calls `regress` a gate, `LIMITATIONS.md` names the gap, and the pre-push hook prints the newest history run and its age on `src/compute` / `src/exec` diffs with the manual step (`make roofline-measure && make roofline-regress`). Triggering the workflow on kernel paths was rejected: it would re-parse stale history and report green | `scripts/pre-push.hook`, `tools/roofline/README.md`, `docs/LIMITATIONS.md` | #1918 |
| H-9 the pin-age warning permanently on | FIXED (threshold, not re-pin) - 30 -> 90 days with the reason at the line: `scripts/repin_baselines_if_median.sh` refuses top-range days and 2026-09-05 read 291-294 against its 275-290 band, so a re-pin would have baked a top day; the between-session signal the pin cannot carry is what `verify-ab` measures. The warning text points at the paired arm | `scripts/verify.sh` | #1918 |
| J-1 ARCHITECTURE.md states one KV block size; the resolver picks two | DOC-FIXED - the "Init KV cache" cell names the auto rule (16, raised to 32 when `n_kv_heads <= 4`) and the resolver that applies it | `docs/internals/ARCHITECTURE.md`; `src/runtime/init/init_resolver.cpp` | #1919 |
| C-8 ARCHITECTURE.md says non-Gemma-4 MoE disables graph capture | DOC-FIXED - the sentence lists the `GraphDemotionReason` set and says an on-device MoE captures decode graphs like a dense model | `docs/internals/ARCHITECTURE.md`; `src/runtime/graph_eligibility.h` | #1919 |
| J-2 31 of 223 bound config keys in no example, 8 in no document | FIXED - 31 entries with the defaults and one-line rationale from the config headers; `tools/check_config_keys.py` asserts binder == example in both directions (224/224, selftest 5/5) inside the `docs` gate group | `imp.conf.example`; `tools/check_config_keys.py`; `scripts/ci_static_gates.sh` | #1919 |
| J-3 FEATURES.md citations point at unrelated code | DOC-FIXED - `src/model/model.cpp:391` (the phi3 alias row) and `Makefile:335` (`COMPARE_URL=`); the existence-only citation gate stays, a content gate is left out | `docs/FEATURES.md` | #1919 |
| J-4 the README competitive table exists nowhere else | DOC-FIXED - the 2026-08-30 six-model sweep is a `BENCHMARKS.md` section with its PROV block (the Gemma-4 row included); README keeps the extract and its pointer is true | `docs/BENCHMARKS.md` | #1919 |
| J-5 two L1 performance front doors, one historical and unindexed | FIXED - the old `performance.md` is `docs/archive/PERFORMANCE_2026_05.md` (a record, lint-excluded); its two live paragraphs (bench-mode sizing, healthy-host check) are in `PERF.md` "Reproducing any of this"; the 4 links in `MODELS.md`, `QUANTIZATION.md`, `KERNELS.md` (x2) target `PERF.md` | `docs/PERF.md`; `docs/archive/PERFORMANCE_2026_05.md` | #1919 |
| J-6 MODELS.md publishes 268 labelled "CI baseline" | DOC-FIXED - the Qwen3-8B Q8_0 row links the pin instead of restating it, and the header no longer calls the gate model "a different model" | `docs/MODELS.md` | #1919 |
| J-7 layer is self-declared, so a doc can downgrade its own provenance failures | FIXED - `_layer_for_path` in `scripts/docs_lint.py`: README L0, `docs/*.md` L1, `docs/internals/*.md` L2, `CLAUDE.md` / `AGENTS.md` L3, a mismatch is an error; `VISION_GEMMA4V_SPEC.md` moved into `docs/internals/` and indexed in `docs/README.md`; paths outside the four homes keep their declaration | `scripts/docs_lint.py`; `docs/internals/VISION_GEMMA4V_SPEC.md` | #1919 |
| J-8 the CHANGELOG form rule is not met by 19 of the last 26 entries | FIXED - `tools/check_changelog_form.py` fails any `[Unreleased]` entry over 3 lines (selftest 7/7) in the `docs` gate group; `[Unreleased]` and 0.37.0 compressed to the rule (25 + 6 entries, 0 over); 0.36.0 and older stay as written | `CHANGELOG.md`; `tools/check_changelog_form.py` | #1919 |
| J-9 the router has no row for the skill that owns the doc gate | DOC-FIXED - one `docs-layers` row | `CLAUDE.md` | #1919 |
| J-10 the router's env-var list is incomplete (`IMP_WORKER_TIMING`) | FIXED - `diagnostics.worker_timing` bound, in the example, env-seeded at load like `spec_trace` / `jump_trace` / `ppl_dump`; `batching_engine.cpp` reads the key; the router names the six seeded env vars once | `src/core/config/diagnostics.h`; `src/runtime/config.cpp`; `tools/imp-server/batching_engine.cpp` | #1919 |
| J-11 MODELS.md has no Mixtral row while README and FEATURES mark it green | DOC-FIXED - the FEATURES row names its gate (synthetic 8-expert case in `tests/test_moe_executor.cpp` + template family) and says no checkpoint row exists; no Mixtral checkpoint was run | `docs/FEATURES.md` | #1919 |
| J-12 one measurement, four copies | DOC-FIXED - README and `docs/internals/BENCHMARKING.md` link `PERF.md` (the PROV owner) instead of restating 287.63 / 276.92; the `_thresholds_note` copy in `tests/perf_baseline.json` stays (it explains the threshold to whoever re-pins) | `docs/PERF.md` | #1919 |
| A2-6 `kernel_resource_baseline.txt` contradicts the FA2 lever record | DOC-FIXED - `attention.h` names the ptxas baseline as the owner (255 regs / 96 B frame on the shipped HD=256 instance, 246 / 0 at Bkv=32, 40 B on the dense 2-CTA instance) and dates the 232 / 226 / 24 B figures to the earlier build; the lever ledger carries the same re-pin; the verdict (two CTAs fit by registers) stands | `src/core/config/attention.h`; `tools/kernel_resource_baseline.txt`; `docs/archive/plans/2026-09-04-lever-ledger-detail.md` | #1919 |
| A2-7 the smallM header names v2 and the wrong warp split | DOC-FIXED - the block says `smallM_kernel_v1`, 4 producer + 4 consumer warps, thread 0 issues the TMA loads, full / empty barriers per stage, and points at the unrelated dense `_v2` file | gemm_grouped_nvfp4_smallM.cu (deleted 2026-11-14 with moe.nvfp4_smallM) | #1919 |
| C-7 the decode-pipeline diagnostic prints `ssm_ok=1` for the hybrids it refuses | FIXED - the log expression is `!ssm_state_`, the gate it reports | `src/runtime/decode_step/decode_step_forward.cpp` | #1919 |
| D-4 LIMITATIONS names MoE atomics as the seed-divergence mechanism | DOC-FIXED - LIMITATIONS and `docs/DETERMINISM.md` name the live default-mode sources (cuBLASLt algo selection, the sampler's cross-block reductions, the FP32-compute scatter fallback) and say the default F16 fused scatter has no atomics | `docs/LIMITATIONS.md`; `docs/DETERMINISM.md` | #1919 |
| E-9 roadmap "2026 bar" overstates two serving rows | ALREADY CLOSED on `main` before this dispatch - the rate-limit row reads "per-client-IP" and the adapter row states the one-adapter-at-a-time contract (#1914 + the ledger rewrite); no edit | `docs/ROADMAP.md` | - |
| I-9 `TEST_INVENTORY.md` reads as current state | DOC-FIXED - a record header names the four superseded claims (macros 2 125 -> 2 710, hook installed, 61 -> 0 skips, `*Attention*`), the 6 `DISABLED_` tests and the regeneration command; `tests/CLAUDE.md` labels the link a record | `docs/archive/audit/TEST_INVENTORY.md`; `tests/CLAUDE.md` | #1919 |
| P0-1 = G-9 SETTLED F-10 "zero times" is stale by one dead include | RE-PINNED in F-10 (#1919), then FIXED - the include is deleted from `src/exec/pre_dequant_phase1_fp16_cache.cpp`, `rg -c 'runtime/config.h' src/exec` = 0; an `exec -> runtime/config.h` line is unpinned in `tools/layering_pins.txt` and fails `check_layering.py` | `src/exec/pre_dequant_phase1_fp16_cache.cpp` | #1919, #1922 |
| P0-4 `quant -> compute` is 5 edges, not the 1 SETTLED records | RE-PINNED in G (#1919), then FIXED - `pdl_device.cuh` is `src/core/pdl_device.cuh`; one edge left (`src/quant/nvfp4_gemm.cu`), pinned at 1 | `src/core/pdl_device.cuh` | #1919, #1922 |
| G-1 layer graph is one 8-node SCC; 64 of 88 backward lines are four dependency-free headers | FIXED as placement, the SCC stays 8 nodes as the scout's simulation said - `pdl.h`, `pdl.cpp`, `pdl_device.cuh`, `process_diag.h`, `process_diag.cpp` (accessors), `graph_diag.h` live in `src/core/`; the `RuntimeConfig` half of the snapshot is `src/runtime/process_diag_install.{h,cpp}` (6 TUs); `storage_planner.{h,cpp}` in `src/exec/`. Backward lines 88 -> 24 (6 of them the `runtime/vram_budget.h` includes that the G-2 forward-declare moved from `executor.h` into the pre-dequant TUs), `compute/quant/model/memory -> runtime` = 0, `exec -> runtime` header-level = 0. The 18 are pinned with reasons in `tools/layering_pins.txt`; `tools/check_layering.py` (CI group `layering`, pre-commit and pre-push hooks) fails on an unpinned edge, a count above its pin, or a stale pin; selftest 5/5 | `tools/check_layering.py` `tools/layering_pins.txt` | #1922 |
| G-2 `executor.h` cost 4235 -> 6320; the accessor still named `runtime_config()` | FIXED, the two priced drops and the rename - `executor.h` forward-declares `VRAMBudget` (reverse-BFS TUs for `runtime/vram_budget.h` 82 -> 53 over src+tests+tools, the 9 pre-dequant TUs that read it include it themselves), `nvfp4_sfatom_quant.h` carries an opaque `enum class FFNActivation` (`model/model_config.h` 159 -> 148 TUs); `GraphExecutor::dispatch_policy()` and `QuantPipeline::dispatch_policy()` replace `runtime_config()` at 143 sites, 0 left in `src/exec/` | `src/exec/executor.h` `src/compute/nvfp4_sfatom_quant.h` | #1922 |
| P0-2 `vision_encoder.h` includes `runtime/cuda_graph.h` | PRICED, KEPT - `CudaGraphRunner` shares `src/runtime/cuda_graph.cu` (1455 LOC, 4 of 23 member definitions) with `CudaGraphConditionalRunner`, which takes `GraphExecutor*`; `cuda_graph.h` reaches 48 TUs and `vision_encoder.h` 45 with or without the edge, so splitting the runner out buys nothing measurable. Pinned at 1 with the reason. 2026-12-04: the `.cu` was split, the header was not: `CudaGraphRunner` in host TU `src/runtime/cuda_graph_capture.cpp`, `CudaGraphConditionalRunner` in `src/runtime/cuda_graph.cu`, both still declared in `cuda_graph.h` | `tools/layering_pins.txt` | #1922 |
| P0-3 `storage_planner.h` in runtime/, consumed by exec/ | FIXED - `src/exec/storage_planner.{h,cpp}`; core/ was not an option (the .cpp reads `model/`), runtime -> exec is the intended direction for its two runtime readers | `src/exec/storage_planner.h` | #1922 |
| P0-5 `model -> exec` via `nvfp4_expert_offload.h` | KEPT, PINNED - the scout's simulation shows the move leaves the SCC unchanged; `weight_upload.cpp` applies the exec-owned offload budget rule; pinned at 1 with the reason | `tools/layering_pins.txt` | #1922 |
| `gemm_kernel_registry.h:13-20` names a flag that does not exist | ALREADY CLOSED by dispatch #8 (the header now describes the 10-key table and the retired registrations) | `src/exec/gemm_kernel_registry.h` | #1916 |
| H-7 Apache-2.0 code ships inside an MIT-labelled distribution with no Apache licence text | FIXED - `THIRD_PARTY_LICENSES.md`: the upstream `LICENSE` verbatim (201 lines) plus the source file's copyright header; upstream `thu-ml/SageAttention` is SPDX Apache-2.0 per the GitHub API, has no NOTICE file, file commit `e08749b2` (2025-09-25). Shipped in the runtime image at `/usr/share/doc/imp/` next to `LICENSE`, OCI label `MIT AND Apache-2.0`, README "License" section points at it; `check-release.sh` "license" section fails without the file, the label or the two pointers. Owner decision 2026-09-05: derivative-work reading (the file header transcribes a formula from upstream lines 245-256) | `THIRD_PARTY_LICENSES.md`; `Dockerfile`; `scripts/check-release.sh` | #1920 |
| H-8 every third-party pin is a mutable ref (attribution half) | PARTLY - the SageAttention provenance is pinned to a file commit in `THIRD_PARTY_LICENSES.md`; the pin half (SHA pins for the 4 `cmake/imp-deps.cmake` tags, the Dockerfile clones, 9 action refs) has no P3 row and stays open | `THIRD_PARTY_LICENSES.md`; `cmake/imp-deps.cmake` | #1920 |
| H-8 pin half | FIXED - each dep in `cmake/imp-deps.cmake` carries `_TAG` (the label) and `_SHA` (what is built): `FetchContent` takes the SHA as `GIT_TAG`, the Dockerfile and the sanitizer job `git fetch --depth=1 <sha>` instead of `clone --branch <tag>` (GitHub serves any reachable SHA at depth 1, verified for all four), `/deps/PINS` records url/tag/sha in the image. All 35 workflow `uses:` are 40-hex SHAs with the release as a comment; `tests/api/requirements.txt` is `==`. `check_dep_pins.sh` gained three checks: a tag pin without a SHA, an unpinned `uses:`, and `--online` asserting the tag still resolves to the pinned commit (the re-tag alarm). CMake 4.3.1 handles `GIT_SHALLOW` with a hash (measured: depth-1 checkout, 1 commit) | `cmake/imp-deps.cmake`; `scripts/check_dep_pins.sh`; `Dockerfile` | #1926 |
| H-6 two remote-code fetches in the build path have no integrity check, and one is a moving branch | FIXED, and the class with it - `cmake-4.3.1-linux-x86_64.sh` is checked against `85947732c8eb85fb...` before it runs (the hash matches Kitware's own `cmake-4.3.1-SHA-256.txt`, verified by downloading the file); `git-clang-format` comes from commit `3b5b5c1e` (llvmorg-18.1.8) instead of the `release/18.x` branch and is checksummed before `install -m 0755` on the runner that holds `GITHUB_TOKEN`; the three base images carry index digests (`nvidia/cuda:13.3.1-devel-ubuntu26.04` = `sha256:8cf42b8d...` in the Dockerfile and all five `ci.yml` `image:` lines, runtime = `sha256:71b55b93...`, `python:3.14-slim` = `sha256:cad9a2c8...`); pip installs only from hash-pinned lock files (`tests/api/requirements.txt` 12 requirements, the roofline plot lock file 11, both `pip-compile --generate-hashes` with `.in` files beside them). The container job needs a venv rather than `--break-system-packages`: pinning the transitive set means replacing Debian's own `packaging`, which pip cannot uninstall (no RECORD file). `check_dep_pins.sh` grew the three checks (image digest + one tag one digest; every download verified by a checksum that names its target, no branch refs; pip only via a lock file whose every requirement is `==` with a `--hash`), 9 planted mutants, 9 red, plus a `--selftest` over a fixture tree (10/10) in `ci_static_gates.sh deps`. apt-get stays unversioned: Ubuntu's archive keeps one version per suite, so a version pin is a build that breaks on the next rotation | `Dockerfile`; `scripts/check_dep_pins.sh`; `tests/api/requirements.txt` (the roofline lock file went with the plot command, 2026-12-29) | #1927 |
| A1-3 = A2-1 `gemv_pdl_register()` dead, the dp4a GEMV family lost its MaxL1 carveout with it | FIXED - the `SET_MAXL1` half is `gemv_dp4a_set_l1_carveout()` (the same 48 instantiations), called next to `mxfp4_gemv_set_l1_carveout()` in `GraphExecutor::init`; the `pdl::enable_kernel` half and `activation_pdl_register()` are deleted (neither family calls `pdl_wait()`). Paired A/B, Qwen3-8B-Q8_0 with `diagnostics.no_nvfp4_decode_cache=true` (the path these kernels serve; the gate model's default decode runs the NVFP4 decode cache and never launches them): tg128 145.24 / 145.44 / 145.36 -> 157.21 / 157.37 / 157.35, +8.24 / +8.20 / +8.25 % (3/3), pp512 -0.51 % | `src/compute/gemm_dp4a.cu` `gemv_dp4a_set_l1_carveout` | #1923 |
| A2-2 batched NVFP4 GEMVs instrumented, never registered | FIXED for the family production reaches - `nvfp4_gemv_batched_pdl_register()` registers `gemv_nvfp4_kpar_mb_fp32_kernel<1..4>` (the batched decode LM head behind `gemv_nvfp4_kpar_batched_fp32`, `lm_head_exec.cpp`, moved from `executor_forward.cu` 2026-12-04) with the carveout, from `nvfp4_gemv_pdl_register()`. `gemv_nvfp4_multirow_mb_kernel` and `gemv_nvfp4_kpar_mb_fp16_kernel` (behind `gemm_nvfp4_batched` / `_acc`) have no caller outside `tests/` (the smallm equivalence oracle) and stay unregistered. @32 Qwen3.8-27B-NVFP4 two-image A/B: 1901.9 / 1886.4 / 1915.8 -> 1930.3 / 1909.0 / 1912.3 tok/s (+1.49 / +1.20 / -0.18 %, mean +0.84 %, 2/3) | `src/quant/nvfp4_gemv_batched.cu` `nvfp4_gemv_batched_pdl_register` | #1923 |
| A2-5 1 of 10 paged-decode files calls `pdl_trigger()` | FIXED, measured NEUTRAL - `pdl_trigger()` after the KV walk (before the cross-warp reduce) in the 24 decode and split-K partial kernels of the other 10 files; the two split-K reduce kernels read partials up to their last line and are left alone. @32 Qwen3.8-27B-NVFP4: 1898.9 / 1932.6 / 1929.5 -> 1914.8 / 1924.8 / 1905.8 (+0.84 / -0.40 / -1.23 %, mean -0.26 %); M=1 tg128 92.34 / 92.32 / 92.29 -> 92.33 / 92.24 / 92.32 (-0.02 %). The producer half completes the contract `core/pdl.h` states; it buys nothing measurable on this model's attention tail. `DegenerationTest.GreedyDeterminism` green | `src/compute/attention_paged_f16_multitok.cu` `pdl_trigger` | #1923 |
| A2-3 single-sequence GDN scan runs the SPLIT=1 instance that spills | FIXED - the four HD=SS=128 single-sequence launchers run the batched SPLIT=2 instance (`kScanSplit128`, 256 threads, `kScanSmem128`); the four 255-register / 88-96 B-frame instances leave `tools/kernel_resource_baseline.txt`. M=1 Qwen3.8-27B-NVFP4 tg128 92.30 / 92.26 / 92.26 -> 92.41 / 92.44 / 92.37 (+0.12 / +0.20 / +0.12 %, 3/3; this model's pair noise is +-0.1 %); deterministic PPL `ppl_corpus_45k` 4.6242 -> 4.6242; `GDNScanTest.*` and `GDNModelTest.*` green | `src/compute/gdn.cu` `kScanSplit128` | #1923 |
| D-2 native-NVFP4 batched decode is W4A4 while solo is W4A16, priced as "rounding only" | MEASURED, docs corrected - `tests/test_batch_invariance.cpp` teacher-forces the same 64 corpus tokens through the same engine at M=1 and M=32 (`IMP_DETERMINISTIC=1`, prefix cache off, graphs off, Qwen3-14B-NVFP4): mean NLL 3.440330 -> 3.488856, mean \|dlogp\| 0.242, max 1.636, **7 of 64 greedy tokens flip**. Both M=1/M=1 arms (repeat and fresh re-init) read 0.000e+00, so the delta is the batch and not noise. The activation format is NOT the cause: `gemm.nvfp4_smallm=false` (W4A16 at every M) reads 0.261 and the same 7 flips, so the batch SHAPE is the term and that switch costs ~11 % throughput for nothing. Two corrections fell out: the M=1 branch declines any weight missing from the NVFP4 decode cache to a gate that reads `M <= 32` (not 2..32), so W4A4 is reachable at batch 1 — proven by a planted 2 % scale error in the smallM kernel moving the M=1 NLL by 0.028; and removing an unrelated arena tenant moves solo decode by one greedy token in 64. `DETERMINISM.md` property 2 and the LIMITATIONS entry carried the 2-layer FP16 harness's 0.22 % / "identical greedy argmax" and now carry the measured numbers | `tests/test_batch_invariance.cpp`, `docs/PERF.md` "Batch invariance" | #1924 |
| D-5 six shipped GGUF formats have no numerical reference at any level | FIXED, and one of the six was broken - fp64 references derived from `ggml-quants.c` / `ggml-common.h` for Q4_1, Q5_0, Q5_1, Q2_K, Q3_K and Q8_K join the typed dequant suite (13 formats x 4 scale modes incl. d=0, max-magnitude and NaN-scale guards), plus dp4a GEMV goldens for Q2_K and Q3_K. **Q3_K read the wrong hmask plane in BOTH its dequant kernel and its dp4a trait** (byte `i/8` bit `i%8`; ggml stores one bitplane per 32-element sub-block, i.e. byte `i%32` bit `i/32`): max rel error 4.0, max abs 1.35 = 4 scale steps on ~half the elements, and 507 of 4096 elements disagreeing on f16 overflow classification. Both paths were wrong the same way, so any dispatch-vs-direct test would have passed. `GgufDequantCoverage.EverySupportedFormatHasAReference` is two-way: it fails both on a `dequant_gpu_supported` format with no reference and on a reference for a format the loader dropped. E5M2 keeps its load-time refusal rather than a golden | `tests/test_gguf_dequant_ref.cpp` `kFormats`, `src/quant/dequant_gpu.cu` `dequant_q3k_kernel` | #1924 |
| A1-1 numerics half: the FP8 registry copy had drifted from the live W8A16 path | ALREADY CLOSED by #1916 - the retire decision deleted both FP8 registrations with the other seven unreachable keys; `gemm_kernel_registry.cpp` holds 10 entries and no FP8 key, pinned by `GemmKernelRegistryTest.RegistryHoldsExactlyTheProducedKeys`. Re-verified under dispatch #12, no change | `src/exec/gemm_kernel_registry.cpp` | #1916 |
| A2-4 FP8 paged decode without the multitok treatment at HD=256 / split-K / Q-head grouping | FIXED 2026-11-29 - the grouped kernel (unsplit and split-K) and the four-token kernel template on HD 64/128/256/512 (8 bytes per lane at 64/128/256, 16 at 512; `paged_fp8_decode_has_fast_kernel`), HD=128 SASS byte-identical. Isolated, L2-defeating ring, min of 7: Qwen3.8-Flash-Next shape (24q/2kv, hd256) at 131072 tokens batch 1 611.9 -> 148.6 us, Qwen3.8-27B (24q/4kv) 628.0 -> 172.5 us, Gemma-4 global (16q/2kv, hd512) 627.0 -> 195.5 us (`PagedFp8Decode.HeadDimSweepMicrobench`, `docs/audit/PERF_LOG.md`). HD=96 keeps the scalar kernels (3 bytes per lane) | `src/compute/attention_paged_fp8_multitok_gqa.cuh` | done |
| B-5 KV block size: inherited constant, no operator surface, no instrument | FIXED - `kv_cache.block_size` (0 = auto: 32 for `n_kv_heads <= 4`, else 16), `kv_block_size_error()` refuses anything but multiples of 16 in [16, 256] at resolve time (`KvBlockSize` x2, `RuntimeConfigTest.KvBlockSizeBindsAndDefaultsToAuto`); `imp-bench decode-attn` sweeps 16/32/64 at 4k/32k/128k; e2e A/B `tools/analysis/kv_block_size_ab.sh` 16 vs 32, spec-off tg128, 3 alternating rounds: Qwen3-8B-Q8_0 (8 KV heads) -1.80 / -0.89 / -0.01 % at 2k / 8k / 32k, Qwen3.8-27B-NVFP4 (4 KV heads, the class the 2026-03-23 rule raised to 32) -4.32 / -1.51 / -1.50 %, 32 never ahead in 18 pairs beyond 3. **Auto is 16 for every model now**; the "32 when `n_kv_heads <= 4`" rule is REFUTED (`PERF_LOG.md` 2026-09-07) | `src/core/config/kv_cache.h`, `src/memory/vram_query.h`, `src/runtime/init/init_resolver.cpp` | dispatch 18 |
| B-6 nothing verifies the KV pool is resident; both mitigations default off | FIXED - `KVCache::probe_residency()` at the end of pool creation: one timed pass of copies spanning up to 512 MiB of the pool after a 300 ms clock warm-up; `KV cache: pool copy bandwidth N GB/s` (WARN below `kKvPoolSpillGbps` = 500), `/health` `kv_pool_bandwidth_gbps`, `/metrics` `imp_kv_pool_bandwidth_gbps`. Falsifier `KVCacheTest.ResidencyProbeSeparatesDeviceFromHostResidentMemory`: 256 MiB pool 1287 GB/s, mapped pinned host memory 130-139 GB/s. Two traps recorded in `vram_query.h`: a cold single pass reads 280 GB/s on resident VRAM (floor clocks), a repeated 32 MiB slice reads 4681 (L2). The other mitigation, `kv_cache.growable`, defaulted on in #1938 | `src/memory/kv_cache.cu`, `src/memory/vram_query.cpp`, `src/runtime/engine_kv_cache_init.cpp` | dispatch 18 |
| B-7 `kExecKVBlockSize` and the split-K workspace read 16 where the executor runs the resolved block size | FIXED - `ExecShape::kv_block_size` (set from `config_.kv_block_size` at `engine.cpp`'s `exec_t2_demand` call), `executor_workspace_buffers.cpp` sizes the split-K partials from `kv_block_size_`, the constant and its `static_assert` are gone; `ExecT2Demand.SplitkReadsTheResolvedKvBlockSize`. The `streaming_kv_threshold` half was already resolved in `engine_scheduler.cpp` (only the `engine.h` comment said `kKVBlockSize`) | `src/exec/workspace_sizes.{h,cpp}`, `src/exec/executor_workspace_buffers.cpp` | dispatch 18 |
| F1-3 warm cache: `data_alloc` / `data_off` / the Tensor POD index the restore unchecked | FIXED - `weight_record_indices_ok()` (`weight_snapshot.h`) refuses `data_alloc` / `scales_alloc` outside the record's alloc table, offsets at or past the alloc, `ndim` outside [0, 4], negative shapes, a shape product that overflows int64, and tensor bytes running past the alloc; `weight_cache_load` drops the whole cache on the first bad record. `WeightRecordIndicesTest.FileSuppliedIndicesAreBoundsChecked` (11 mutations of one valid record), `WarmCacheTest.HostileAllocIndexFallsBackToColdLoad` (real cache file, `data_alloc` at byte 72 flipped to `0x7fffffff`) | `src/memory/weight_snapshot.h`, `src/memory/weight_cache_file.cpp` | dispatch 19 |
| F1-8 SentencePiece `data_ + len > end_` bypassable by pointer overflow | FIXED - `len > end_ - data_` (the gguf_loader_internal.h form) in `read_length_delim`, the fixed32/fixed64 checks the same way; `SentencePieceLoader.RejectsLengthDelimThatWrapsThePointer` (varint 2^64 - 100) | `src/model/sentencepiece_loader.cpp` | dispatch 19 |
| F1-9 Jinja evaluator: parse depth capped, evaluation unbounded | FIXED - `Evaluator::kMaxCallDepth` 256 on `call_macro` (RAII guard), `kMaxLoopIterations` 2^20 per render counted in both `render_for` branches, `range()` length checked before it is materialised (unsigned arithmetic, INT64_MIN..INT64_MAX safe); the evaluator throws `EvalBudgetExceeded`, `Template::render` returns "" and `error()` names the budget. `CheckpointLimits.RecursiveMacroIsRefusedRatherThanOverflowingTheStack`, `HugeLoopsAreRefusedRatherThanExhaustingMemory` | `src/model/jinja.cpp`, `src/model/jinja.h` | dispatch 19 |
| F1-10 `config.json` `head_dim` sizes vectors before any cap; JSON tree amplifies ~52x; `std::stod` throws | FIXED - `kMaxHeadDim` 4096, `kMaxModelDim` 2^17, `kMaxFfnDim` 2^20, `kMaxVocabSize` 2^22, `kMaxHeads` 4096 in `validate_declared_dimensions` (all three loaders); `hf_config_loader.cpp` validates right after the core dims and caps the partial-rotary `rope_dim` before the Llama-3 factor tables; `JsonParser` node budget 8M (`kMaxNodes`, constructor seam for the test) and `std::from_chars` instead of `std::stod`. `CheckpointLimits.DeclaredPerDimensionCountsAreRefusedNotSized`, `AConfigDeclaringAGiantHeadDimIsRefused`, `MalformedJsonNumbersAreParseErrorsNotExceptions`, `JsonNodeBudgetRefusesATreeThatWouldNotFit` | `src/model/model_limits.h`, `src/model/hf_config_loader.cpp`, `src/model/json_util.{h,cpp}` | dispatch 19 |
| F2-4 image decode unbounded before the resize; no image-count cap | FIXED - `STBI_MAX_DIMENSIONS 16384` ahead of the one `STB_IMAGE_IMPLEMENTATION` (refused inside `stbi_load` before the allocation); `--max-images-per-request` (default 8, 0 = off) checked in `parse_chat_request_params` before the part's bytes are read, so `/v1/messages` and `/v1/responses` inherit it; `TestPerRequestCaps.test_images_above_cap` on both API lanes | `src/vision/image_processor.cpp`, `tools/imp-server/handlers_chat_params.cpp`, `args.{h,cpp}` | dispatch 19 |
| F2-5 the #1616/#1617 caps have no test in any lane | FIXED - `tests/api/test_errors.py` `TestPerRequestCaps` x5 (`n` 1000, 20000 messages, 5000 `logit_bias` entries, 9 images, 1000 rerank documents), `nomodel`, so the real binary answers them in CI; the mock mirrors the four chat caps and skips rerank (no route) | `tests/api/test_errors.py`, `tests/api/mock_server.py` | dispatch 19 |
| F2-8 `Sanitizers` path gate lists fuzz targets, not the untrusted-input surface | FIXED - the diff-path regex adds `utils`, `handlers_chat_params`, `src/vision/image_`, `src/model/gguf_`, `sentencepiece_loader`, `jinja`, `hf_config_loader`, `weight_cache_file` | `.github/workflows/ci.yml` | dispatch 19 |
| F2-9 `/tokenize`, `/detokenize`, `count_tokens` outside `--max-input-tokens` | FIXED - `prompt_bytes_exceed_input_budget()` (`utils.h`, 16 bytes per allowed token, a bound not an estimate) ahead of every merge walk: `/tokenize`, `/v1/completions`, and the chat path (`/v1/chat/completions`, `/v1/messages`, `/v1/responses`, `count_tokens`); `/tokenize` also checks the count, `/detokenize` the array length. Off at the default 0. `--max-concurrent` stays inference-only (no GPU work on these routes), as the finding left open | `tools/imp-server/utils.h`, `handlers_misc.cpp`, `handlers_chat.cpp`, `handlers_chat_core.cpp` | dispatch 19 |
| C-4 the KV-pressure predicate that cost 40 % of decode has no test | FIXED - `kv_pressure_demotes_graphs(free, reclaimable, total)` in `graph_eligibility.h` (header-only, no CUDA), the valve in `step_decode` calls it; `GraphEligibility.KvPressureCountsReclaimableBlocksAsFree` pins the #1879 shape (0 free + 984 reclaimable of 3000 is not pressure), the boundary (299 is, 300 is not) and the empty pool; mutant "reclaimable term dropped" FAILED | `src/runtime/graph_eligibility.h`, `src/runtime/engine_scheduler.cpp` | dispatch 20 |
| C-3 the mid-run graph demotion is permanent; the trigger is transient | FIXED - `kv_pressure_repromotes_graphs(free, reclaimable, total, evicted)`: a fifth of the pool free lifts it (hysteresis over the 10 % trigger), one evicted block pins it (a sentinel in a live block table is the #948 replay class, and the evicted KV is gone). `Engine::promote_graphs_()` lifts only the mid-run reason, clears the StreamingLLM auto-arm (`set_streaming_kv(0, 0)`) first, counts `graph_repromotions()`; `streaming_kv_evicted_blocks_` counts what `evict_middle_blocks` freed. Graphs captured before the demotion stay valid: the pool grows inside its reserved range. `GraphEligibility.KvPressureLiftsAtAFifthUnlessSomethingWasEvicted` (mutant "eviction pin dropped" FAILED); `ServingSignalsTest.GraphsComeBackWhenThePressureClearsWithoutEvictions` on Qwen3-8B-Q8_0 with F16 KV pinned (the resolver picks FP8 KV for Qwen3 on its own, and the valve only arms on F16): a 35-block pool, one 400-token request trips the valve, the next request decodes with graphs back on | `src/runtime/graph_eligibility.h`, `src/runtime/engine_scheduler.cpp`, `src/runtime/engine.h` | dispatch 20 |
| C-2 aging bounds sort-order starvation, not allocator starvation | FIXED - an aged request that cannot get its blocks holds the queue for that round (`break` at the three transient-skip sites in `Scheduler::schedule`); the infeasible case still cancels with `KvCapacity`, an unaged request still yields to what fits. `SchedulerTest.AnAgedRequestHoldsTheQueueUntilItsBlocksAreFree` (4-block accounting pool, a decoding holder, a 48-token request passed by a fresh 16-token one every round until aged, then the round admits nothing and the aged one goes first when the holder finishes; mutant "hold removed" FAILED). The throughput cost of the hold on a tight pool is not measured; it is gated on the aged flag only | `src/runtime/scheduler.cpp` | dispatch 20 |
| C-10 `runtime.prefill_graph` default-on and structurally dead on quantized KV | FIXED (resolve-and-say-so) - `init_resolve_prefill_graph_()` after the KV dtype policy: on every non-F16 KV dtype the flag resolves to false with one INFO line naming the dtype; on Qwen3-8B-Q8_0 at defaults the line fires, because the resolver's "auto" picks FP8 KV for Qwen3 (the finding's falsifier, F16 being the resolved dtype, does not hold for the flagship class). The per-prompt-length recapture on F16 KV (one runner keyed by chunk_len and block count) stays as it is | `src/runtime/init/init_resolver.cpp`, `src/runtime/engine.cpp` | dispatch 20 |
| E-2 backpressure ends at the worker pool: overflow connections queue unbounded, the 429 check races its submit | FIXED - `InflightGate` (`rate_limit.h`, one atomic): the pre-routing hook enters after the queue-depth check, the post-routing hook on the same worker leaves (thread_local flag, so a request refused before entering is not counted out); `httplib::ThreadPool(workers, 0, /*mqr=*/workers)` bounds the job queue at one pool's worth, past that the connection is closed at once instead of hanging with no timer. `InflightGate.RefusesTheLimitPlusOneAndAdmitsAgainAfterLeave`, `ConcurrentEntriesNeverExceedTheLimit` (64 threads, 8 slots) in the unit lane. Left as the finding left it: the "+8" workers are not reserved for `/health` (needs a second listener) | `tools/imp-server/rate_limit.h`, `main.cpp`, `handlers.h` | dispatch 21 |
| E-3 `top_logprobs` come from the sampler-mutated logits, the comment says raw | DOCUMENTED + PINNED (the vLLM `processed_logprobs` choice) - `docs/API.md` states the distribution is the processed one (penalties, `logit_bias`, bans, constraint mask, `min_p`, `typical_p`; a masked token reads as probability 0); the `engine_internal.h` comment corrected; `tests/test_server_logprobs.py` gains a `logit_bias -100` case on the greedy first token (processed: the new greedy token is top-1 and the biased one leaves the top-k; raw would keep it at top-1 next to a different chosen token), `make test-server` | `docs/API.md`, `src/runtime/engine_internal.h`, `tests/test_server_logprobs.py` | dispatch 21 |
| E-4 tool-enabled requests pay a 256-token first-token hold with thinking off | PRICED + KNOB, not fixed - the hold cannot be released on plain text on the agent path: a tool request renders a pre-closed think block, a model that reasons anyway emits only the closer, and a streamed delta cannot be recalled once a late `</think>` proves it was reasoning (the #1894 trade). `server.agent_scan_limit` (default 256, was a constant) lets an operator set it to 8 on a model that never reasons; `docs/API.md` states the cost (8 tokens ~85 ms on Qwen3.8-27B, 256 ~2.7 s). `RuntimeConfigTest.AgentScanLimitBindsAndDefaultsTo256` | `src/runtime/config.h`, `tools/imp-server/stream_driver.cpp`, `imp.conf.example` | dispatch 21 |
| E-7 Prometheus series carry no `model`, `endpoint` or `status` labels | FIXED (endpoint + model; `status` is what `imp_requests_failed_total` / `imp_requests_rejected_total` already split) - `imp_endpoint_requests_total`, `imp_endpoint_request_duration_seconds`, `imp_endpoint_ttft_seconds`, `imp_endpoint_inter_token_seconds`, `imp_endpoint_queue_time_seconds` labelled `endpoint` over the six generation routes, every endpoint emitted at zero; `imp_model_loaded{model="..."}`; the unlabelled totals stay (the Grafana panels read them). The eight observe sites collapse into `ServerMetrics::record_completion / record_queue_wait / record_inter_token`, which is also what keeps `handlers_chat_core.cpp` and `handlers_chat.cpp` under the 800-LOC gate. `TestMetrics.test_metrics_series_carry_the_endpoint_label` on both API lanes (the mock emits the same series) | `tools/imp-server/handlers.h`, `handlers_misc.cpp`, `handlers_chat*.cpp`, `stream_driver.cpp`, `handlers_rerank.cpp` | dispatch 21 |
| E-8 the Anthropic thinking `signature` is an unkeyed hash, never verified on input | FIXED (verification; the digest stays unkeyed, no SHA-256 in tree and `docs/API.md` says so) - `anthropic_to_openai_body` refuses a prior-turn thinking block whose signature does not match its text (400 "signature does not match its text"), a block without a signature is taken as-is. `TestThinkingSignature` x2 in `tests/api/test_messages.py` (`nomodel`, the Python side recomputes the FNV-1a digest) | `tools/imp-server/anthropic.cpp`, `docs/API.md` | dispatch 21 |
| I-2 `verify-fast`'s `*Attention*` covers paged decode and no FMHA prefill fixture | FIXED (default path) - `FmhaFA2Test`, `FmhaFA2Hd256Test`, `FmhaFA2PvF16Test`, `FmhaHd512Test`, `FmhaFA2HeavyFirstTest`, `FmhaFA2Fp8ScaledTest`, `FhmaMxFP4Test` join the filter by name, ~40 s measured on the 5090 (the whole family is 170 tests in 5m19s; FmhaSm120Test 120 s, FmhaFP8Test 105 s, Dense2Cta 40 s and Hd256Bkv32 12.5 s stay out with their numbers in the script) | `scripts/verify.sh` | dispatch 22 |
| I-4 DRY, mirostat and `logit_bias` have zero tests in any lane | FIXED - `tests/test_sampling_advanced.cu` (test-compute): logit_bias moves only the listed ids and ignores out-of-range ids; DRY penalises exactly the token that extends the repeated trigram by `multiplier * base^(len - allowed)` and nothing at `allowed_length` 3, multiplier 0 or a 2-token window; mirostat v2 picks a spike and moves mu by `-eta * (0 - tau)`, stays in the vocabulary, repeats under a seed. Mutants: DRY threshold removed FAILED, mu update removed 2 FAILED | `tests/test_sampling_advanced.cu` | dispatch 22 |
| I-5 the mutation catalogue covers 8 production files | WIDENED - M57-M66 in `src/runtime` (KV-pressure trigger, its lift, the aged scheduler hold, `config.cpp` trailing garbage), `src/memory` (warm-cache `data_alloc`), `src/model` (SentencePiece wrap, Jinja call depth, JSON node budget, JSON number errors, `head_dim` ceiling); `--verify-anchors` 66/66, `--ci-only` run 10/10 KILLED. Still no anchor in `src/exec` beyond sampling, `src/compute/gdn*`, `attention_fmha*`, `src/vision`, `src/lora`, `tools/imp-quantize` | `tools/mutation/catalogue.json` | dispatch 22 |
| I-6 `imp-quantize` and `imp-bench` have no integration test | FIXED (quantize) - `make test-quantize` / `scripts/test_quantize.sh`: Qwen3-0.6B BF16 SafeTensors -> NVFP4 (modelopt) with the shipped tool in the shipped image, loaded back through `imp-cli --chat-template none --json`, must answer Paris (a named docker volume: the image's uid 1001 cannot write a host bind mount). `imp-bench` stays without a test; `scripts/validate_safetensors.py` still has no caller | `scripts/test_quantize.sh`, `Makefile` | dispatch 22 |
| F2-6 no continuous fuzzing | FIXED (advisory), after two red nights that fuzzed nothing - the `silkeh/clang:18` the job shipped with has no ninja, no nvcc for `project(... CUDA)` and a libstdc++ 12 that cannot compile the tree's C++23, so it died in configure. `fuzz-nightly` now runs `IMP_FUZZERS_CPU_ONLY=ON` (three parser targets, no CUDA) on a digest-pinned `ubuntu:26.04`, 10 min each, corpus in `actions/cache`, crashers uploaded as `fuzz-crashes`; a crasher is a warning, not a red check | `.github/workflows/ci.yml`, `cmake/imp-fuzzers-cpu.cmake` | dispatch 22, #1969 |
| F2-7 `compute-sanitizer` has never run in any automated lane | RECORDED - `docs/LIMITATIONS.md` "Gates that do not exist" names the three dead routes (`HAS_GPU_RUNNER` + `continue-on-error`, `make sanitize` on WSL2, `verify.sh`); the fix is a native-Linux GPU box | `docs/LIMITATIONS.md` | dispatch 22 |
| H-5 the `ci` preset does not mirror the CI job | FIXED - `IMP_DISABLE_120F_FALLBACK: ON` in `CMakePresets.json` `ci`; generator and ccache launchers already matched via `base` | `CMakePresets.json` | dispatch 22 |
| A1-9 the MXFP4 prefill attention family (~2550 LOC) is default-off with no ledger row | RETIRED 2026-10-29 (owner): FMHA, materialized path, `attention.mxfp4*` keys and `--mxfp4-prefill` removed with the CUTLASS MXFP4 GEMM (ROADMAP row 123). Before: RECORDED - `docs/ROADMAP.md` lever ledger, "Prefill kernels": REFUTED, opt-in only, +10 % NLL at 9k (#868, idea #846), re-measure trigger = a change to the sm_120 FP4 MMA path, otherwise the next dead-code sweep's largest item. Not retired here: the owner's call on a research family | `docs/ROADMAP.md` | dispatch 23 |
| A2-8 the M=1 `beta != 0` uncached GEMM fallback materialises the whole weight per token, silently | FIXED (observability) - one WARN per process at the dequant branch of `gemm_dispatch_uncached_fallback`, naming beta, the qtype, the weight shape and the dequantised MiB; the path itself is unchanged (it is the safety net for weights without a handle) | `src/exec/gemm/gemm_router_dispatch.cpp` | dispatch 23 |
| A2-9 `generation.lm_dequant_fp16` is a finished bisect shipped as a runtime knob | MOVED - `diagnostics.lm_dequant_fp16`, documented as a bisect (dequant -> FP16 -> cuBLAS LM head with a per-forward `cudaMallocAsync` of the whole projection) in `diagnostics.h` and `imp.conf.example` `[diagnostics]`; the `generation.*` spelling is an unknown key now. `RuntimeConfigTest.LmDequantBisectBindsUnderDiagnosticsOnly` (binds under diagnostics, `generation.lm_dequant_fp16` rejected) | `src/core/config/diagnostics.h`, `src/runtime/config.cpp`, `src/exec/lm_head_exec.cpp` (from `executor_forward.cu`, 2026-12-04), `imp.conf.example` | dispatch 23 |
| H-10 device LTO never tried on a build that pays full RDC | MEASURED, NEUTRAL - `IMP_DEVICE_LTO` (off): `code=lto_120a` per TU, `-rdc` on every CUDA target, sm_120a SASS at the device link (nvcc refuses `-dlto` next to `-gencode`; the genex needs `$<COMMA>`). imp:test vs imp:lto, Qwen3-8B-Q8_0, 5 alternating pairs: paired decode mean 0.00 % (+0.03 / -0.01 / -0.61 / +0.03 / +0.56), paired prefill -0.41 % (-0.43 / -0.87 / -0.75 / -0.25 / +0.26); the verify-fast gtest filter green on the LTO image. The hot kernels do not cross TU boundaries, so the device link has nothing to inline; the option stays off and records the trial | `CMakeLists.txt` | dispatch 23 |
| chained hybrid restores drift: a 74-turn session on the recurrent prefix cache ends on a corrupted state, and the BF16 state pool (`gdn.state_bf16`) rounding once per turn is the cause | REFUTED (2026-09-09, Qwen3.8-27B-NVFP4-vllm and Qwen3.5-4B-mxfp4, clean card, `runtime.deterministic`). (a) The restore is not lossy: 30 chained restores never drifted further from a cold prefill than a cold prefill chunked at the same boundaries - 27B 0.337 vs 0.329 relative L2 of the h state (BF16) and 0.340 vs 0.356 (FP32), 4B 0.219/0.224 and 0.213/0.217; two cold runs of the same prompt are bit-identical. (b) The state dtype does not move that number. (c) The recurrent state is CHAOTIC in the prefill chunk shape instead: on the 27B one extra boundary (chunk 2048 -> 1024) reads 0.338 and flips the greedy continuation, and the drift stays flat from 1024 down to 32 rather than growing with the chunk count - so state distance against a cold run is not a quality oracle at this length. (d) The reported turn-38 output does not reproduce at this HEAD: replaying turns 1-37 in order, turn 38 opens `The` at -0.023 with 37 chained restores on BF16, -0.112 on FP32 and -0.157 with the prefix cache off, and a 74-turn `multiturn_deep` run is 74/74 clean on both dtypes. What does reproduce is a chunk-shape coin flip at a near-tie: a COLD prefill (prefix cache off) at `runtime.prefill_chunk_size=96` opens `</think>` at -0.923 against `The` -0.043 at 2048, but chunk 64 reads `The` -0.009, so it is not monotone in the chunk size and not a property of the snapshot store | `tests/test_hybrid_restore_chain.cpp` | 2026-09-09 |
| A2-2 correction (C-018): `gemv_nvfp4_multirow_mb_kernel` / `gemv_nvfp4_kpar_mb_fp16_kernel` are "test oracles only" | WRONG ANCHOR, FIXED - they serve every speculative verify chunk (`gemm_nvfp4_batched(_acc)`, GGUF overlay M <= 33, ST-NVFP4 M <= 4, `speculative.verify_smallm=false`); now PDL-registered. Qwen3.8-27B-NVFP4-vllm, mtp_k=3, `IMP_DETERMINISTIC=1`, same md5 in every arm: PDL alone +0.2 %, MaxL1 carveout alone on kpar_mb_fp16 -5.3 % (102.31 -> 96.93 tok/s), so the NVFP4 GEMV family registers PDL without the carveout: tg128 +0.54 % (3/3 pairs), 32 streams 1933.4 -> 1961.1 (+1.4 %) | `src/quant/nvfp4_gemv_batched.cu` `nvfp4_gemv_batched_pdl_register`, `src/quant/nvfp4_gemm.cu` `NVFP4_REGISTER` | 2026-10-17 |
| D-2 correction: `gemm.nvfp4_smallm=false` is "W4A16 at every M", so "the activation format is NOT the cause" | WRONG ARM, CORRECTED - with the small-M block off, 2..32 rows take the NVFP4 tile GEMM, which quantizes the activations (CUTLASS on 2026-09-06, the own tile GEMM now): the 0.261 vs 0.242 arms were W4A4 vs W4A4 and priced the kernel, not the format. The FP16-activation switch is `gemm.nvfp4_smallm_a4=false` (plus `nvfp4_lm_head_smallm=false nvfp4_lm_head_cutlass=false` for an NVFP4 head); on Qwen3.8-27B it cut the first-step delta 0.36-1.09 -> 0.015-0.039 nats at -38 % throughput (closed row 13, #2026). The test's third arm now runs it | `src/exec/gemm_kernel_nvfp4_sfatom.cpp` `quantize_fp16_to_nvfp4_cutlass`, `src/exec/gemm/gemm_router_dispatch.cpp` `nvfp4_smallm_a4`, `tests/test_batch_invariance.cpp` | 2026-10-31 |
| `gemv_nvfp4_kpar_mb_fp16_kernel` (verify chunks) wants the #3047 four-rows-per-block recipe on Qwen3.8-27B-NVFP4 serving | REFUTED - it does not run there: 0 launches at c1 / c4 / c32 and at a 33612-token prompt (nsys graph-node trace). Captured verify chunks take the small-M kernel (`speculative.verify_smallm_captured`, #2802), batched verify has M >= 6, and MTP stops drafting past the head KV capacity 16384 (< `capture_ctx_cap` 32768), so no MTP verify chunk is eager. Control `speculative.capture=false`: 67.25 % of c1 kernel time. The lever itself is bit-identical (24/24 microbench points), M 3/4 on 17408 x 5120 and 5120 x 17408 -17..-33 %, M 1 slower; diff kept in the evidence dir. Also corrects the A2-2 row above: "every speculative verify chunk" holds only for eager ones since #2802 | `src/exec/gemm/gemm_router_dispatch.cpp` `verify_smallm`, `src/runtime/spec/spec_mtp.cpp` `kMtpKvCap`, [`qwen38_kpar_fp16_verify_share_2026_11_04` `summary.txt`](https://github.com/kekzl/imp/tree/d53d594b/docs/audit/qwen38_kpar_fp16_verify_share_2026_11_04) | 2026-11-04 |
| the bound batched MTP verify (lone request, `speculative.mtp_batch_verify_solo`) wants the single verify chunk's adaptive depth (`speculative.mtp_adaptive_k`: 1 draft after a rejection, chain head pass skipped) on Qwen3.8-27B-NVFP4 | REFUTED - a second draft after a rejection is still accepted 45-73 % (spec_trace, 8k / 20k / 80k) and a depth-1 step saves only 1.60-2.31 ms of 15.8-17.6; A/B main -> branch, 1 chat 4 prompts x 2 pairs 166.68 / 147.16 / 145.60 -> 165.04 / 143.48 / 139.50 tok/s, 6 chats c1 154.61-155.07 -> 148.07-148.38, 2 overlapping chats per stream -2.7 to -5.3 %. Fixed depth 2 stays | `src/runtime/spec_batch_verify_state.h` `mtp_bound_verify_depth`, `docs/audit/qwen38_mtp_bv_adaptive_depth_2026_11_04/README.md`, `tools/analysis/mtp_bv_depth_price.py` | 2026-11-04 |

Not done in dispatch #1, stated: the model-swap A -> B `logit_bias` bit-identity test the
queue names needs two models in one `test-e2e` process; the arena-movement test pins the
mechanism instead (mutation-validated by construction: the pre-fix code short-circuits).

## Per-area running logs

- **Memory subsystem** — root `AUDIT.md` (CONFIRMED / REFUTED / OPEN per finding, negative
  results included). Read it before sweeping `src/memory/`; design lives in
  `docs/internals/MEMORY.md`.
- **Architecture / dispatch** — this file, plus
  [`AUDIT_ARCH_2026_07_29.md`](AUDIT_ARCH_2026_07_29.md) for the evidence behind each entry.
- **File size** — [`AUDIT_FILESIZE.md`](AUDIT_FILESIZE.md), per-file rationale.
- **HTTP API security, `tools/imp-quantize`, `src/vision`** - [`AUDIT_SURFACES_2026_11_30.md`](AUDIT_SURFACES_2026_11_30.md):
  59 refuted candidates with anchors (SSRF by default, ReDoS in the constrainers, Jinja injection,
  web UI XSS, slowloris, API-key timing, GPTQ Cholesky). Read it before sweeping these areas.
