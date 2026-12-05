<!--
layer: L2
audience: kernel-devs
verified: 2026-12-05
commit: 83cc897b
-->

# Quant / dequant pipeline

Companion doc to [`ARCHITECTURE.md`](ARCHITECTURE.md): the two parallel layers that handle
quantized weights, the boundary between them, and a concrete NVFP4 walkthrough.
User-facing format choices: [`QUANTIZATION.md`](../QUANTIZATION.md).

## Two layers, one direction

| Layer | Where | When | What |
|---|---|---|---|
| **Hot-path dequant** | `src/quant/dequant_*.cu` | Per-forward-pass, per-token | In-place dequant for kernels that take FP16/FP8 inputs and need to materialize from a Q*_K block on demand. Tiny scratch buffers, no persistent state. |
| **Init-time pre-dequant** | `src/exec/pre_dequant_phase*.cpp` | Once at `Engine::init` | Multi-phase orchestration that decides which weights live in which device tier (FP16 cache, FP8 cache, NVFP4 decode cache, MXFP4 standalone) and runs the actual format conversions. |

Both layers ultimately call kernels from `src/quant/` and `src/compute/` (`dequant_gpu`, `quantize_fp16_to_nvfp4_sfatom` in `src/compute/nvfp4_sfatom_quant.cu`, the SfAtom activation quantizer, `calibrate_and_quantize_fp8_async`, etc.). The difference is **lifetime**: hot-path dequant is per-call ephemeral; pre-dequant produces device tensors that live as long as the engine.

## Files

### `src/quant/` - kernels + hot-path orchestration
- `dequant_gptq.cu` - GPTQ-specific paths
- `dequant_gpu.cu` - small device-side dequant helpers
- `fp8_quant.cu`, `fp8_utils.cuh` - FP8 (E4M3) quant/dequant + calibration
- `nvfp4_quant.cu`, `nvfp4_gemm.cu` - NVFP4 quant + GEMM
- `mxfp4_gemm.cu` - MXFP4 dense GEMV/GEMM
- `quant_gemm.cu`, `quant_gemm.h`, `quant_types.h` - shared types + dispatch shims
- `turboquant_fp4.cuh` - UE8M0/FP4 helpers, kept for MXFP4-KV after TurboQuant was retired (PR #251)

### `src/exec/pre_dequant_*.cpp` - init-time pipeline (Phase 3 of refactor)
Pure orchestration; calls `src/quant/` kernels for the actual format work.

- `executor_pre_dequant.cpp` - `QuantPipeline::pre_dequant_weights()` (`quant_pipeline.h`) calls each phase in order (`QuantPipeline::build`); the same TU re-sizes the expert cache after Phase 4b
- `pre_dequant_internal.h` - shared helpers (`borrow_payload_from_entries`, `for_each_dense_weight`, etc.)
- `pre_dequant_phase0_nvfp4_loader.cpp` - Phase 0 + 0b: NVFP4 sidecar promotion + `StorageTier::NVFP4_LINEAR` decode-cache registration (Phase 3b adds the `StorageTier::NVFP4_SFATOM` entry the own tile GEMM reads; both tiers serve SafeTensors and GGUF-requantized weights, they differ in the scale layout). The fused-projection scale split is gated on provenance recorded by `weight_map.cpp` and asserted afterwards (`nvfp4_merged_scale_guard.h`, pure); the checkpoint's `quantization_config.ignore` partition is reconstructed and enforced in `safetensors_loader.cpp` via `model/nvfp4_module_policy.h` (also the role list `imp-quantize` writes against). A compressed-tensors W4A16 checkpoint (`input_activations: null`, never read) is served A16 at `n == 1` and W4A4 from M >= 2: the small-M kernel up to M = 32, the own NVFP4 x NVFP4 tile GEMM (`src/quant/nvfp4_gemm_tile.cu`) above.
- `pre_dequant_phase1_fp16_cache.cpp` - Phase 1: GGUF Q*_K -> FP16 device cache (used by Q4_K_M, Q5_K_M, Q6_K, Q8_0, ...)
- `pre_dequant_phase2_fp8_cache.cpp` - Phase 2: FP16 -> FP8 device tensors for the `fp8_prefill` path
- `pre_dequant_phase3_nvfp4_decode.cpp` - Phase 3: NVFP4 decode-cache quantization (the bulk, 10 helpers), split further into `pre_dequant_phase3_fp8.cpp`, `pre_dequant_phase3_sfatom.cpp` and `pre_dequant_phase3_moe.cpp` (the MoE expert stacks, where #1106 gave the `nvfp4_moe_sfatom` scale-factor slabs an owner)
- `pre_dequant_phase3c_mxfp4.cpp` - Phase 3c: standalone MXFP4 (separate from NVFP4 pipeline)
- `pre_dequant_phase3_gdn_prefill.cpp` - Phase 3d: tensor-core prefill copies of full-precision GDN projections (`gemm.nvfp4_gdn_proj_prefill`, `gemm.mxfp8_gdn_proj_prefill`)
- `pre_dequant_phase4_tensor_registry.cpp` - Phase 4: WeightMap -> role/tier registration; Phase 4b drops redundant sources
- `pre_dequant_phase4c_q8_planes.cpp` - Phase 4c: IMMA planes of dense Q8_0 weights, source freed
- `pre_dequant_fp8_lm_head.cpp` - FP8 E4M3 per-row LM head (`gemm.nvfp4_lm_head=fp8`)

## Loader enforcement (NVFP4 checkpoints)

- Compressed-tensors checkpoints declare `targets: ["Linear"]` plus an `ignore` list; the
  `config_groups` they ship set `input_activations: null` (W4A16), a field imp does not read.
- `safetensors_loader.cpp` reconstructs the `ignore` partition and logs one `NVFP4 inventory:`
  line; a Linear neither packed nor in `ignore`, or a packed Linear with no `weight_global_scale`,
  refuses to load. Modelopt checkpoints are exempt, no `ignore` list to reconstruct.
- `exclude_modules` is a hint, not a partition: `NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4` has
  46 packed Linears with no `weight_scale_2` and loads anyway.
- Fused-projection scale splits (`qkv_proj`, `gate_up_proj`) require provenance from
  `weight_map.cpp`'s tensor-name mapper; without it the repair is indistinguishable from a
  sibling that merely failed to promote.

## Producing NVFP4 outside `imp-quantize`

NVIDIA Model Optimizer is the primary external producer (user-facing usage:
[`QUANTIZATION.md`](../QUANTIZATION.md)):

```bash
pip install nvidia-modelopt
python -m modelopt.llm.ptq --model Qwen/Qwen3-8B --quant nvfp4 --output ./Qwen3-8B-nvfp4/
```

| Mode | What's quantized |
|---|---|
| `nvfp4` | all linear layers |
| `nvfp4_mlp_only` | MLP / FFN layers only |
| `nvfp4_experts_only` | MoE expert layers only |
| `nvfp4_omlp_only` | MLP + output projection |

Modelopt exports declare their layout in `hf_quant_config.json` (`--format modelopt`, read by
imp only) or, via `imp-quantize --format vllm`, `quantization_config` in `config.json` (repeated
in `recipe.yaml`, read by imp **and** vLLM); compressed-tensors stores the tensor scale as a
divisor (`1 / weight_global_scale`), Modelopt as the multiplier directly. PR #88 lit up the
SfAtom NVFP4 x NVFP4 prefill cache for Modelopt exports (Qwen3-Coder-30B, Mistral-3.2,
Qwen3.6, Gemma-4); the own tile GEMM (`src/quant/nvfp4_gemm_tile.cu`) reads that cache today, CUTLASS left the build in #2938.

## A checkpoint vLLM also loads

| Fact | Detail |
|---|---|
| Recipe | `imp-quantize --format modelopt --lm-head source` |
| What vLLM keys on | `quantization_config` in `config.json` with `quant_method: modelopt`; `imp-quantize` writes it beside `hf_quant_config.json` when one algorithm covers the checkpoint |
| Without it | vLLM 0.33.0 loaded an NVFP4 Flint as unquantized ("Unquantized MoE backend") and ran out of memory on 32 GB |
| `--act a16` | declares `quant_algo: W4A16_NVFP4` (weights only, vLLM takes its FP4 Marlin GEMM); `--act a4` (default) declares `NVFP4`; the tensors are the same. `config.json` carries `input_activations: null` under both: no `input_scale` is written, and vLLM 0.31 routes `NVFP4` with null activations to W4A16 (a declared scheme reads an `input_scale` never loaded) |
| imp | reads both declarations; NVFP4 tensors with no declaration it knows are refused (`src/model/nvfp4_undeclared.h`) |

## Calibrating a checkpoint that fits no card

`imp-cli --calibrate` needs the source on the GPU; Flint's BF16 source is 74.1 GiB. Its statistics come from a
CPU forward instead:

```bash
python3 tools/analysis/flint_hessians.py --model ./flint --text calib_corpus.txt --max-tokens 16384 \
    --out ./hess --imphes ./flint.hess            # python:3.13-slim + torch (CPU), safetensors, tokenizers
imp-quantize --model ./flint --out ./flint-nvfp4 --format modelopt --lm-head source --act a16 \
    --gptq ./flint.hess --gptq-damp 10
```

Flint, 4095 rows, W4A16 CPU reference, against BF16 (PPL 12.717), `tools/analysis/flint_quant_eval.py`:

| Checkpoint | PPL | NLL vs BF16 | KL vs BF16 | argmax agrees |
|---|---|---|---|---|
| `imp-quantize`, round-to-nearest | 13.779 | +0.080 +- 0.017 | 0.272 +- 0.013 | 79.2 % |
| `imp-quantize --gptq`, damp 0.1 | 13.973 | +0.094 +- 0.016 | 0.220 +- 0.014 | 82.6 % |
| `imp-quantize --gptq`, damp 10 | 13.393 | +0.052 +- 0.016 | 0.216 +- 0.014 | 82.2 % |
| Recursive's NVFP4 (GGUF repacked, `flint_gguf_to_modelopt.py`) | 12.861 | +0.011 +- 0.016 | 0.221 +- 0.014 | 82.2 % |

- GPTQ moves the distribution 19-21 % closer to BF16 and recovers a third of the loss at damp 10.
- Recursive's quantization keeps the loss at BF16's, so `kekzle/Flint-NVFP4` is the repack, not an imp quant.

## GEMM dispatch: the registry pattern

`src/exec/gemm_kernel_registry.{cpp,h}` is a (strategy key -> function pointer) table that
`GemmRouter::gemm_via_handle_` (`src/exec/gemm/gemm_router_dispatch.cpp`) consults at three
sites. The FP8, NVFP4 GEMV/GEMM, MXFP4 and FP16 arms stay inside `gemm_via_handle_` (the R5
migration stopped there; the 9 registrations without a dispatch site were retired in
AUDIT_ARCH_2026 dispatch #8, decision (b), `docs/audit/SETTLED.md` section H).

A new key lands together with its dispatch site; `GemmKernelRegistryTest.RegistryHoldsExactlyTheProducedKeys`
pins the count at 13. Registered tiers:

- `gemm_kernel_nvfp4_sfatom.cpp`: `{NVFP4_SFATOM, F16, M>1}`, NVFP4 prefill: own tile GEMM `gemm_nvfp4_tile` from `kNvfp4TileMinM` (1), cuBLASLt `gemm_nvfp4_cublaslt` on refusal from `kNvfp4CublasltMinM` (2048), else the dequant fallback
- `gemm_kernel_gguf.cpp`: `{FP16, <qtype>, M==1}` for Q4_K, Q5_K, Q5_1, Q8_0, Q6_K, Q4_0, Q2_K, Q3_K, IQ4_NL, IQ4_XS, IQ3_S; GGUF small-M (dp4a + mmvq + fused-gemv fallback)
- `gemm_kernel_generic_dequant.cpp`: `{FP16, NONE, M>1}`, dequant -> `gemm()` catch-all (own FP16 tile or cuBLASLt) for uncached weights

## Boundary rules

When adding a new quant format:

- If the format needs **per-call decode** during forward pass: add the kernel to `src/quant/` and a dispatch entry to `src/exec/gemm_kernel_<format>.cpp`.
- If the format needs **per-engine setup** (allocating tiered device tensors, computing a quant cache at load time): add a new `src/exec/pre_dequant_phase<N>_<name>.cpp` file and one call from `executor_pre_dequant.cpp`.
- The boundary stays clean as long as `src/quant/` stays kernels-and-helpers and `src/exec/pre_dequant_*.cpp` stays orchestration.

## Where the two layers meet at runtime

1. `Engine::init_kv_cache()` (`src/runtime/engine_kv_cache_init.cpp`) -> `executor_pre_dequant.cpp::pre_dequant_weights()` runs all phases sequentially, producing device tensors in the right tiers. **The call site is load-bearing, not incidental**: since #1106 the whole pipeline runs *before* the KV pool is sized, so the pool takes the measured residual instead of the caches being sized against an estimate (#1103, the reverse order left the card at 0 MiB free and cost ~7x decode).
2. Per-forward-pass: `gemm_kernel_registry` dispatches to the right `gemm_kernel_<format>.cpp`, which reads the pre-dequant tier or calls `src/quant/dequant_*.cu` for an on-demand decode.

Both paths share kernels in `src/quant/`. The split between `src/quant/` and `src/exec/pre_dequant_*.cpp` is **when the work happens**, not what work it is.

## NVFP4 walkthrough

Dense layers, Phase 0 through decode (`pre_dequant_phase0_nvfp4_loader.cpp`, `pre_dequant_phase3_sfatom.cpp`):

```
SafeTensors NVFP4 packed weights + scales
  -> loader (BF16 norms / router -> FP16, packed FP4 stays packed)
  -> Phase 0: register in NVFP4 decode cache (no re-quant)
  -> Phase 3b: SfAtom scale-factor layout (CUTLASS-compatible bytes) for prefill
  -> prefill: own tile GEMM gemm_nvfp4_tile via gemm_dispatch(), cuBLASLt on refusal
  -> decode:  NVFP4 GEMV (prmt register LUT, K-parallel)
```

MoE layers (Modelopt SafeTensors, per-expert; `pre_dequant_phase3_moe.cpp`):

```
SafeTensors per-expert weights
  -> cache_moe_native_nvfp4 builds one contiguous [ne, N, K_packed]
     buffer per layer per projection (D2D-memcpy from per-expert tensors)
  -> per-expert tensors freed inline (32 GiB VRAM ceiling on 35B-A3B)
  -> CUDA Graphs capture cleanly via the decode fast-path
  -> prefill: own grouped NVFP4 GEMM (gemm_grouped_nvfp4_tile.cu, moe/moe_runner_grouped.cpp)
```

Without `cache_moe_native_nvfp4` the legacy FP16 dequant + dense `gemm()` fallback (`src/exec/moe/moe_runner_legacy.cpp`) fires per
layer per token, killing CUDA Graphs and dropping decode 5-17x.

NVFP4 KV cache (`--kv-nvfp4`) supports chunked prefill since PR #149, MXFP4 KV (`--kv-mxfp4`)
since PR #249: past chunks' K/V are gathered from the paged cache via
`paged_kv_gather_nvfp4_to_fp16` (PTX `cvt.rn.f16x2.e2m1x2` inner loop + UE4M3 scale fold) and
concatenated with the current chunk before the prefill attention chain (FA2 first, `src/exec/attention/attention_runner_prefill.cpp`). Hybrid GDN+MoE /
Mamba2+MoE archs (Qwen3.5/3.6, Nemotron-H) in scope since PR #156.

TurboQuant's deprecated `--kv-turboquant{,-lite}` alias flags were removed 2026-07-07 (PR #251).
