---
name: add-model-arch
description: New model architecture, porting a model family, or a model that loads but outputs wrong - "add support for <model>", loader detection, chat template, tokenizer parity, RoPE variant, "outputs garbage", "prompt-blind", "NaN logits", "does it fit in VRAM". Not kernel perf (kernel-tuning, sm120-cuda-expert), not quant formats (quant-formats).
---

# Adding a Model Architecture - imp

## First: is it a new arch at all?

Diff `config.json` against a supported sibling before estimating. Qwen3.8 shipped with zero enum members (loads as `QWEN35`); the work was tokenizer parity, template goldens, KV dtype default and MTP head (#1750). HF reference values come from `curl`, never from memory.

Start with `scripts/check_model.sh <hf-repo> [--nvfp4] [--bos]`: download, HF BF16 PPL (CPU), imp PPL, `/tokenize` ids vs HF, reasoning split, `json_object`; one table, exit 1 on a FAIL row. A checkpoint whose rows are all ok needs only its MODELS.md row (MiniCPM5-2B, LFM2.5-24B-A2B).

## Rule: the port runs on the existing engine

A new arch plugs into the shared subsystems; it never gets a runtime of its own beside them. Inkling-2-Mini shipped as a private runtime (9378 LOC in 44 files, sequence identity = first block id of a KV pool it stored no data in, no `WeightRegistry` / `KVCache` use, engine prefix cache off): #3270 broke it on main (#3272), and folding it back took audit row D-4 / B-111 slices S1-S6.

| Concern | Use | Not |
|---|---|---|
| Forward | layer steps in `GraphExecutor` (`src/exec/executor.h`), arch differences via `ModelProfile` (`src/model/model_profile.h`) | an own forward loop / executor per arch |
| Weights | `WeightRegistry` + `WeightHandle` (`src/exec/weight_handle.h`), GEMMs through the dense ladder (`gemm_via_handle_`, `src/compute/dispatch_paths.h`) | own weight structs, raw pointers, private GEMM calls |
| KV + sequences | `KVCache` (`src/memory/kv_cache.h`) on the paged `BlockPool` (`src/memory/block_pool.h`), sequence = request id from `Scheduler` (`src/runtime/scheduler.h`), engine prefix cache on | own slot map, own KV pool, identity from a block id |
| Per-sequence state (conv, GDN, rings) | engine-owned per-slot state, growth via `GrowRows` (`src/memory/grow_rows.h`) | buffers sized at init for the worst case |
| Features | `EngineCapabilities` (`src/runtime/engine_capabilities.h`) derived from the shared paths: spec/MTP, constrained decoding, phrase bans, graph capture work because the engine does them | per-arch reimplementation, or capability bits forced on |

An own subsystem only for an op the engine cannot express, named in the PR with the reason. Gate: a full `make test-e2e` and a 2-slot run (10 prompts x 300 tokens, error count) pass on the new arch with the prefix cache on.

## Integration checklist (gpt-oss #572 is the reference PR)

| Step | Where | Notes |
|---|---|---|
| 1. Enum + registry | `ModelArch` in `src/model/model_arch.h`; `parse_model_arch` (GGUF `general.architecture` in `gguf_loader.cpp`, HF `architectures`/`model_type` in `hf_config_loader.cpp`; arch-only `config.json` keys: one file in `src/model/hf_config/` + a `kHfConfigHooks` row in `arch_registry.cpp`), `model_arch_name`, `apply_arch_defaults`, sampling defaults in `src/model/model.cpp` | then `ModelProfile` (`src/model/model_profile.h/.cpp`, SSoT since #622/#623; `AttnVariant { STANDARD, GEMMA4_SWA, GPTOSS_SWA, NOPE, MLA }`). No new `cfg.arch == X` in hot paths. Add the arch to the KV-dtype lists `kv_nvfp4_default_safe`, `kv_fp8_hint_default_safe`, `kv_fp8_no_hint_default_safe` (evidence per family in `model.cpp`): a missing entry silently gets FP16 KV, which on a GDN hybrid gates context |
| 2. Loader | `src/model/tensor_kind_matcher.cpp`, `weight_map.cpp`; SafeTensors `safetensors_loader.cpp`; NVFP4 via `llm_compressor_loader.cpp` (compressed-tensors) or Modelopt (`hf_quant_config.json`) | the two NVFP4 layouts have RECIPROCAL tensor scales (quant-formats) |
| 3. Arch config | `model_config.h` + `apply_arch_defaults` | RoPE pair layout (NeoX vs GPT-J), YaRN/`rope_freq_scale`, SWA layer pattern, NoPE, sinks, softcap, norm placement, MoE router |
| 4. Chat template | family in `src/model/chat_template_families.cpp` (`ChatTemplateFamily` in `chat_template.h`), rendering in `chat_template.cpp` (+ `jinja.cpp`) | a new family needs a golden pin (`make chat-goldens`, `tests/refs/chat_template_goldens.h`, nine families since #1721, three more Jinja gaps fixed in #1701; Jinja fails SILENTLY). `reasoning_effort` must reach `ChatTemplate::apply*`/`render_jinja` + the server snapshot: identical prompt-token counts across efforts = not threaded (#1750: 67/67 before, 41/11/53 after) |
| 5. Tokenizer parity | template `tests/test_tokenizer_qwen38.cpp` (32/32 encode+decode vs HF), `tests/test_qwen38_chat_template.cpp`; harness `tools/tokenizer_parity/run.sh` (from #2159, branch `fix/tokenizer-hf-parity` until merged) | BERT-family GGUFs use SPM, not WordPiece. An HF reference built from a GGUF tokenizer can split special tokens (`<think>` -> 6 text ids instead of 151667): compare token ids before logits |
| 6. Kernels | only for genuinely new ops; check `src/exec/` + `src/compute/` first | new RoPE variants go into `src/compute/rope_yarn.cuh` (shared with MTP heads, #913) |
| 7. Verify | loads -> greedy coherent (check-degeneration) -> `imp-cli --perplexity` vs HF (within ~10-20%, often closer: gpt-oss 4.68 vs bf16 4.607, #663) -> decode/prefill sanity (benchmark-cuda) | PPL with `runtime.deterministic=true`, `speculative.mtp_k=0`, `ppl_corpus_45k.txt` (`tools/analysis/make_ppl_corpus.sh`) |
| 8. Docs | `docs/MODELS.md` row (+ `docs/BENCHMARKS.md` if hero); known gaps to `docs/LIMITATIONS.md`; perf baseline entry if gated | |

A new checkpoint is UNTRUSTED INPUT: SafeTensors/`tokenizer.json` parsers are hardened (#1660, #1694); fuzz targets under `fuzz/`; no parsing shortcuts around the bounds checks.

## Wrong-output fingerprints

| Symptom | Root-cause class | Case |
|---|---|---|
| Fluent but ignores the prompt ("prompt-blind") | RoPE pair layout: HF SafeTensors need `rope_neox=true`, GGUF pre-permutes Q/K | SafeTensors Llama/Mistral, #503 |
| Words fine, digits scrambled | position encoding (NoPE layer as RoPE or vice versa) | Nemotron-H `rope_attn_disabled`, #518 |
| Argmax always token 0 | NaN logits upstream (residual overflow, bad scale) | gpt-oss FP16 residual |
| Coherent to ~1k ctx, then garbage | YaRN/`rope_freq_scale` inverted or fused-rope path without YaRN | gpt-oss 1024x error, #572 |
| Wrong only with chunked prefill at long ctx | continuation-chunk path | #553 |
| Wrong language / valid-but-wrong tokens | weight upload / dequant layout (MoE: `weight_upload_experts.cpp` expert promotion first) | Qwen3.6-35B NVFP4, #925 |
| Garbage from token 0 (`!!!`) | silent VRAM-alloc failure in a decode fallback | MXFP4 GDN hybrids, #935 |
| Multimodal: describes a DIFFERENT picture | M-RoPE per-token (t,h,w) layout, `src/model/mrope_positions.cpp` | Qwen3-VL |
| Vision fluent but generic | tower loaded partly or embeddings never reach the sequence: `tools/analysis/vision_sight_check.py` | |
| Drift only at very long positions | YaRN float trap: `__sinf/__cosf` on an unreduced argument; long-ctx tests run `ext_factor=0` and cannot see it | #1704 |
| Coherent-ish, drifts vs HF | MLA/YaRN `rope_mscale` on the wrong base (1.261x); pin the transformers oracle (4.44.2 for MLA) | #880 |
| Draft accept collapses, output correct | MTP head RoPE differs from the target (NeoX vs YaRN) | #913 |
| CLI fine, server broken | not arch: server-api | |
| Which block diverges | `diagnostics.dump_hidden_dir` + `tools/analysis/layer_ab_diff.py` (two imp runs, or imp vs an HF dump); `dump_gdn_state_dir`, `dump_final_logits_dir` | 0 non-finite GDN states over a 46579-token prefill on Qwen3.8 |

## Known traps

- `rope_neox`: GGUF converters pre-permute Q/K; HF SafeTensors do not.
- `swa_layers` was Gemma-only hardcoded once; verify per-layer attention type on any interleaved-SWA arch.
- The fused rope+KV-write kernel must apply the same YaRN scaling as the standalone path.
- Arch control tokens (Harmony channels) must not land on the banned list; the spec-verify argmax applies the mask since #1796.
- Gemma-4: per-layer `rope_freqs` for non-SWA layers, `n_rot=hd`.
- GDN/hybrid state: BF16 storage + FP32 arithmetic is the default (`gdn.state_bf16`, #1776/#1778); FP16 state NaNs at depth; the old "must be FP32" was a layout bug.
- Multimodal checkpoints wrap the LM under `model.language_model.*` (Qwen3.5-VL, #647): strip in the loader or every tensor "is missing".
- Encoder/embedding archs are supported (nomic-bert #867, cosine 0.999 vs HF).
- VRAM arithmetic: card 32 607 MiB; CUDA primary context ~1680 MiB; library reserve is a per-model MEASURED value cached in `src/memory/library_reserve_cache.h` (#1119; `vram.library_reserve_cache`, override `vram.library_reserve_mb`); the first-run fallback is `library_reserve_default_bytes()` in `src/memory/plan.h` (896 MiB native Linux, 1536 WSL2; native cold starts 2026-12-01 measured 23-727 MiB). An MTP head adds ~0.79 GiB when `speculative.mtp_k` auto takes it. Peaks per config: `docs/internals/MEMORY.md`.
- Getting a checkpoint onto the NVFP4 path: `scripts/stage-model.sh` (download + `imp-quantize` in one command; imp fetches nothing itself).

## After it works

VRAM is an acceptance criterion, like parity and speed: `make vram-touch-audit MODEL=/models/<dir>` (per pool MiB held against MiB written, `docs/VRAM_AUDIT.md`). It fails on a pool that holds 64 MiB or more mostly unwritten without a row in `tests/vram_touch_baseline/<dir>.txt` (`UPDATE=1` writes the rows, each needs its reason). Every row that is not read-only weights gets a fix or a stated reason before the PR: per-sequence state through `GrowRows` / a growable `Region` (`src/memory/grow_rows.h`), reserved rows on the ledger of `vram_query.h`, no executor tenant the arch never runs. Inkling-2-Mini shipped holding 30967 MiB at 2 x 90112 tokens and needed #3233-#3242 to start at 24333.

New kernels for the arch: skill `kernel-tuning` sections 1-2 BEFORE writing them. Inkling-2-Mini v1 shipped reference-grade kernels at 26.36-27.94 tok/s (#3209) and needed #3210-#3222 to reach 152.3.

`make verify-fast`; a `DegenerationTest`-compatible probe prompt; think-channel archs through `tools/analysis/degen_suite.py` (think-leak); vision through `vision_sight_check.py` and `make test-vision`.
