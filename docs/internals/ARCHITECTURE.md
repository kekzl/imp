<!--
layer: L2
audience: kernel-devs
verified: 2026-12-17
commit: dac576ea
-->

# imp - Architecture

If the code and this document disagree, the code wins.

## Target architecture

**This is the one place in the repository that states what consumer Blackwell has and lacks.** Every other document links here; `docs_lint.py`'s forbidden-token check keeps it that way.

imp compiles for **`sm_120a` exclusively**, emitting raw SASS via direct gencode; GB203 (cc 12.0) loads the same SASS, a `compute_120f` PTX for cc 12.1 is opt-in (`IMP_DISABLE_120F_FALLBACK=OFF`). No portability layer, no second target.

| Absent on `sm_120a` | Where it exists | Consequence for imp |
|---|---|---|
| `tcgen05` async MMA | datacenter Blackwell (`sm_100`, B200) | the MMA always blocks the issuing warp; no producer/consumer pipeline around it |
| TMEM | `sm_100` | no tensor-memory accumulator ring; accumulators live in registers |
| `wgmma` | Hopper (`sm_90a` only, not `sm_100`) | tensor-core path is register-based `mma.sync`; the FA4-style warpgroup split is not expressible |

| Present on `sm_120a`, and used | Detail |
|---|---|
| NVFP4 block-scaled `mma.sync`, `kind::mxf4nvf4` | FlashAttention-2-style block scaling, not a B200 kernel design |
| FP8 MMA `kind::f8f6f4` | `f` family-feature suffix; used for attention scores |
| TMA bulk-tensor loads, including the producer-warp mainloops of the own NVFP4 tile GEMMs | the dense and grouped tiles load through `src/quant/nvfp4_gemm_tile_ptx.cuh:62 cp.async.bulk.tensor.2d` (`nvfp4_gemm_tile.cu`, `gemm_grouped_nvfp4_tile.cu`), emits `UTMALDG` (`tools/standalone/gemm_nvfp4_sm120a_tma.cu:120 UTMALDG on sm_120`); the CUTLASS TMA-WS cubin verified in #1543 left the build in #2938 |

Kernel designs published for B200 or Hopper do not port as-is; check which architecture a reported FP4 win was measured on. Deeper hardware notes, MMA shapes, measured ceilings: [`SM120.md`](SM120.md).

## Pipeline

```mermaid
flowchart LR
    subgraph L["1. Load - src/model/"]
        A["GGUF / SafeTensors loader"] --> B["WeightMap + Tokenizer + ModelConfig"]
    end
    subgraph I["2. Engine init - src/runtime/engine.cpp"]
        C["RuntimeConfig"] --> D["Upload weights + pre-dequant caches"]
        D --> E["Open T2 arena + graph-slot pool"]
        E --> F["Init KV cache (caches first, pool takes the residual)"]
        F --> G["Allocate workspaces"]
        G --> H["Warmup: capture decode CUDA graph"]
    end
    subgraph P["3. Prefill - Engine::step_prefill"]
        J["Per-chunk forward: RMSNorm to LM head"] --> K["Attention dispatcher"]
    end
    subgraph De["4. Decode - DecodeStep::step_decode_forward"]
        M["Replay CUDA graph"] --> N["Paged attention decode"]
        N --> O["FFN + LM head GEMV"]
        O --> Q["Penalties + sampler"]
        Q --> R["Stop check"]
        R -->|continue| M
    end
    B --> C
    H --> J
    K --> M
```

Entry points, all in `include/imp/imp.h`, dispatched via `src/api/imp_api.cpp`:

| Phase | Signature |
|---|---|
| Load | `imp_model_load(path) → ImpModel` |
| Engine init | `imp_context_create(model, ImpConfig) → ImpContext` |
| Prefill | `imp_prefill_with_params(tokens, n) → status` |
| Decode | `imp_decode_step(params) → next_token` (or streaming: `imp_generate_streaming`) |

## Source directories

One row per directory under `src/`; `tools/check_arch_map.py` fails on a directory without a row. Include direction (`tools/check_layering.py`): `api > runtime > vision = audio > exec > lora > model > compute > quant > memory > core`.

| Directory | Holds |
|---|---|
| `src/api/` | the C ABI of `include/imp/`: entry points, admission, suspend, token and vision calls |
| `src/runtime/` | `Engine`: init, scheduler, prefill and decode steps, speculation, CUDA graph capture, `RuntimeConfig` |
| `src/vision/` | image towers and projectors (SigLIP/gemma4v, Qwen3-VL, InternVL, Muse Glimmer, Inkling2 ViT) that write LM-ready embeddings |
| `src/audio/` | Gemma-4 audio input: WAV decode (`audio_wav.cpp`), log-mel features (`audio_features.cpp`), Conformer encoder on the GPU (`gemma4_audio_encoder.cpp`, `gemma4_audio_kernels.cu`), `AudioPipeline` (`audio_pipeline.cpp`) from bytes to embeddings |
| `src/exec/` | `GraphExecutor`: the forward pass per layer, attention and FFN dispatch, pre-dequant caches, workspaces; the Inkling forward and draft |
| `src/lora/` | activation-path adapters, no weight patching: PEFT LoRA deltas per projection (`lora_adapter.cpp`) and control vectors added after a layer (`control_vector.cpp`); set through `ExecSteering::set_lora` / `set_control_vector` (`GraphExecutor::steering()`) |
| `src/model/` | loaders (GGUF, SafeTensors), `WeightMap`, tokenizer, chat template, `ModelConfig`, weight upload |
| `src/compute/` | kernels that are not a weight format: attention, GEMM/GEMV, norms, RoPE, sampling, GDN, MoE routing |
| `src/quant/` | weight-format kernels and converters: NVFP4, FP8, MXFP4, GGUF dequant |
| `src/memory/` | device and host allocation: backend, T2 arena, block pool, KV cache, host tiers, the memory plan |
| `src/core/` | leaf headers every layer may include: logging, tensor, CUDA RAII, PDL, graph epoch, static-reset registry |

## Inkling path

Inkling2-Loop (`ModelArch::INKLING2`) is a private runtime inside `GraphExecutor`: the standard path embeds, norms and projects, everything between runs here.

| Part | Files | What it does |
|---|---|---|
| Branch point | `src/exec/executor_forward.cu` (`run_inkling_`), `src/exec/layer_extras/layer_extras_inkling.cu` | replaces the generic layer loop: `run_inkling_` returns 0 when the Inkling branch ran every layer |
| Forward | `src/exec/inkling_forward.{h,cpp}`, `inkling_forward_attn.cu`, `inkling_forward_moe.cpp`, `inkling_forward_spec.cpp`, `inkling_forward_batch.cpp`, `inkling_forward_snapshot.cpp`; `inkling_kv_views.h`, `inkling_checkpoints.{h,cpp}`, `inkling_lookahead.{h,cpp}`, `inkling_arena.{h,cpp}` | `InklingForward`: one kept sequence per slot; conv state and the 40 sliding rings stay in the slot, the 8 full-attention applications read and write their K/V in the paged KV pool through a per-slot copy of the request's block table (`InklingKvViews`, `kv().set_table`); conv-state checkpoints and token history in `InklingCheckpoints`, the decode lookahead's planes, stored call and draft policy in `InklingLookahead`, device buffers in `InklingArena`; a decode step of several slots is one call on slot 0's buffers (`run_peers`), each row reading its slot's state, position and table through `inkling::SeqRows` |
| Kernels | `src/compute/inkling_*.cu`, `src/compute/inkling_ops.h` | attention, MoE, gate and fused building blocks: FP32 residual stream, FP16 linear inputs and outputs |
| Draft | `src/exec/inkling_draft.{h,cu}`, `inkling_draft_head.{h,cu}`, `inkling_draft_weights.cu`, `inkling_draft_policy.h` | DSpark lookahead (`mtp.safetensors`): a small dense transformer over the target's feature rows, then a recurrent Markov head |
| Weights | `src/model/inkling_weights.{h,cpp}`, `src/model/inkling_loader_hooks.h` | the checkpoint on the device under the vendor tensor names (`model.llm.*`), read at engine init; the standard loader keeps embedding, final norm and LM head; q / k / v / o and the row block are borrowed FP16 handles in the executor's `WeightRegistry` (`src/exec/inkling_registry.h`), LoRA deltas on them in `InklingForward::delta_` |
| Vision | `src/vision/inkling_vision.{h,cu}` | ViT tower (`model.visual.*`), 2x2 patch merge into one LM token |
| Engine | `src/runtime/inkling/inkling_serving.cpp`, `src/runtime/init/init_inkling.cpp`, `src/exec/inkling_kv_layout.h` | context and slot limits (auto context `inkling_auto_context`: a bound from the install snapshot, cut to the KV plan's pool for every slot in `inkling_fit_context`); KV pool = 8 application layers + the draft's, fp16, capped at slots x max_seq_len (`inkling_pool_blocks`), growable from 2048 positions per slot; decode steps hold `kInklingKvAhead` = 7 rows of blocks past their position for the lookahead call; prefix reuse = `min(slot match, cached blocks)` on the 256-position checkpoint grid (`InklingServing::prefix_reuse_limit`) |
| Graphs | `InklingForward::decode_graph_`, the draft's `graph_` | its own captured graphs, one per row count up to `kGraphRows`, each compared against `graph_epoch()` before replay; not the engine's decode graph |
| Slot identity | `src/exec/inkling_slot_table.h` (`InklingSlotTable`), `InferenceState::h_seq_ids` | every row finds its slot by its request id (decode `h_seq_ids`, prefill `prefill_req_id`); an unbound id throws, no KV block id is read; the `inkling_slot` row of `src/runtime/request_tables.h` unbinds on finish and cancel, the slot keeps its sequence for the next prefix match. Until audit D-4 the key was the first KV block id (`docs/audit/AUDIT_ARCH_2026_11_24.md`, #3270 broke it, #3272). Gate: `scripts/inkling_smoke.sh` in `make verify-fast` |

## Components

| Component | File | Responsibility |
|---|---|---|
| GGUF loader | `src/model/gguf_loader.cpp` | `.gguf` format detection and parse |
| SafeTensors loader | `src/model/safetensors_loader.cpp` | HF directory (`config.json` + `*.safetensors`) parse |
| LLM-Compressor recipe loader | `src/model/llm_compressor_loader.cpp` | quantization recipe metadata for compressed-tensors checkpoints |
| WeightMap | `src/model/weight_map.cpp` | tensor name -> role |
| Tokenizer + chat template | `src/model/tokenizer.cpp`, `chat_template.cpp`, `jinja.cpp`, `sentencepiece_loader.cpp` | tokenization, Jinja chat templating |
| Model / ModelConfig | `src/model/model.cpp`, `src/model/model_arch.h` | parsed model object and per-arch config |
| Engine init orchestrator | `src/runtime/engine.cpp` | `Engine::init()`, delegates to 5 per-subsystem TUs (resolver, weight upload, KV cache, workspaces, scheduler) |
| Decode step | `src/runtime/decode_step/decode_step.h` (`DecodeStep`) | per-row KV and StreamingLLM valve, verify routing, graph-pool forward, sampling, delivery, pipelined release |
| Request teardown | `src/runtime/teardown/request_teardown.h` (`RequestTeardown`) | finish, mid-step cancel, the one per-request table list (C-4), `held(id)` |
| Runtime config | `src/runtime/config.cpp` | `imp.conf` + `--config` + `--set` |
| VRAM budget (live pass) | `src/runtime/vram_budget.cpp` | current sizing pass; shadowed by `src/memory/plan.cpp` (see `MEMORY.md`) |
| Weight upload | `src/model/weight_upload.cpp` + `weight_upload_layers.cpp`, `weight_upload_experts.cpp`, `weight_upload_mtp.cpp` | H2D upload, expert weights |
| Pre-dequant cache pipeline | `src/exec/executor_pre_dequant.cpp` + `pre_dequant_phase0_nvfp4_loader.cpp`, `pre_dequant_phase1_fp16_cache.cpp`, `pre_dequant_phase2_fp8_cache.cpp`, `pre_dequant_phase3_nvfp4_decode.cpp`, `pre_dequant_phase3c_mxfp4.cpp`, `pre_dequant_phase4_tensor_registry.cpp` | FP16/FP8/NVFP4/MXFP4 weight caches; `pre_dequant_phase4_tensor_registry.cpp` also does drop-source reclaim (`phase4b`); `pre_dequant_phase4c_q8_planes.cpp` pins the Q8_0 IMMA planes and frees their source (`phase4c`) |
| KV cache | `src/memory/kv_cache.cu`, `src/memory/kv_pool_growth.cpp`, `src/runtime/init/init_resolver.cpp` (`resolve_kv_block_size`) | paged block pool; `kv_block_size` 16 for every model since 2026-09-07 (`kv_cache.block_size` overrides; the retired "32 when `n_kv_heads <= 4`" rule measured a 1.5-4.3 % decode loss; #1819 is the bug class of sizing off the constant instead of the resolved value) |
| CUDA graph capture/replay | `src/runtime/cuda_graph_capture.cpp` (host: capture, PDL edges, `CudaGraphRunner`), `src/runtime/cuda_graph.cu` (conditional decode loop + its 2 kernels), `src/runtime/graph_eligibility.h` | decode graph capture; `GraphGate` (first demotion reason wins, the mid-run one lifts); demotion reasons (`GraphDemotionReason`: config `never`, calibration, streaming KV, host-resident experts, no pinned sample buffer, incomplete MoE decode cache, layer offload, Inkling own forward, KV pressure) |
| Prefill forward (dense) | `src/exec/executor_forward.cu` | per-layer RMSNorm -> attention -> FFN loop |
| Prefill forward (MoE) | `src/exec/moe/moe_runner.cu` (`MoeRunner::run_moe_ffn`), `src/exec/moe/moe_runner_*.{cpp,cu}` | MoE FFN of the same loop: routing, expert dispatch (NVFP4 decode, fused, grouped GEMM, legacy), scatter |
| Attention dispatcher | `src/exec/attention/attention_runner_prefill.cpp`, `src/exec/attention/attention_runner_decode.cpp`, `src/exec/attention/attention_runner.cpp` | per-layer prefill/decode kernel choice; full table: [`ATTENTION_DISPATCH.md`](ATTENTION_DISPATCH.md) |
| Decode FFN | `src/exec/executor_ffn.cu` | dp4a / mma.sync / NVFP4 GEMV variants |
| Sampling / penalties | `src/compute/sampling.cu`, `src/compute/sampling.h`, `src/exec/executor.cu`, `src/exec/output/exec_sampler_sampling.cu` | repeat/freq/presence/DRY penalties (params in `src/runtime/request.h`); temp/top-p/top-k/min-p/typical/mirostat via `sample_greedy`, `sample_topk_topp`, `sample_mirostat_v2`, `apply_typical_p` |
| Speculative decoding | `src/runtime/spec/spec_driver_ngram.cpp`, `src/runtime/suffix_draft.{h,cpp}`, `src/runtime/ngram_draft.h`, `src/runtime/spec/spec_mtp.cpp`, `src/compute/mtp_forward.cpp`, `src/compute/mtp_feed.cpp`, `src/compute/mtp_kernels.cu` | n-gram/suffix draft and opt-in MTP head (`speculative.hybrid` gates hybrid SSM/GDN participation); batched verify `src/runtime/spec/spec_driver_batched.cpp`, sampled verify `speculative.sampled` (`src/runtime/spec/spec_sampled.cpp`) |
| Memory subsystem | `src/memory/backend.{h,cpp}` (device), `memory/host_pinned.{h,cpp}` (host); tier allocators `arena`/`block_pool`/`graph_slots`; older still-live pieces `src/memory/vram_allocator.cpp`, `src/memory/kv_cache_manager.cpp` (with `kv_binding_index`, `kv_pin_set`, `kv_swa_tables`), `src/memory/layer_offload.cpp`, `src/memory/recurrent_snapshot_store.cpp`, `src/exec/storage_planner.cpp` | tiers, allocators, planner; canonical doc [`MEMORY.md`](MEMORY.md) |
| Kernels | `src/compute/`, `src/quant/` | attention, GEMM, RMSNorm, RoPE, SwiGLU, softmax, sampling, dequant/quant |
| Constrained decoding | `src/runtime/constraint_manager.h` (`ConstraintManager`), `src/compute/gbnf_grammar.cpp` | `JsonConstrainer`, `SchemaConstrainer`, `RegexConstrainer` (shares `RegexNfa` with JSON-Schema `pattern`), `GrammarConstrainer` (GBNF); one `apply_mask(logits, vocab, stream)` contract applied via `apply_constraint_mask` in `src/exec/executor.cu`; routed through `DecodeGraphRunner::step_constrained` (`src/runtime/decode_graph/decode_graph_constrained.cpp`) on `DecodeStep`'s `needs_constrained` flag |
| Vision | `src/vision/` | SigLIP/gemma4v (fixed token count) and Qwen3-VL (dynamic, patch-budget-sized, DeepStack taps, M-RoPE); merged embeddings replace the expanded `<\|image_pad\|>` positions before layer 0 |
| Public C API | `src/api/imp_api.cpp`, `include/imp/{imp,types,error,config}.h` | ABI-stable entry points (`CONTRIBUTING.md`) |

## Known limitations

| Limitation | Affected | Detail |
|---|---|---|
| Materialized attention path (`attention_cublas_prefill`, cuBLASLt via `gemm_lt_ex.h`) allocates ~384 MiB S-matrix workspace (`attention.attn_scores_mib`) | fallback configs only (heterogeneous per-layer shapes such as Gemma-4 hd 256/512, MLA, opted-out hd=256) | FA2 is primary for hd=64 incl. learned sinks, hd=128 (#687) and hd=256 (#932); S-matrix is skipped at init on FA2-served configs (gpt-oss -378 MiB, #2716) |
| `process_diag` is a process-wide config snapshot (`src/core/process_diag.h`) | multi-`Engine` process with different diagnostics/attention-variant settings per Engine | `RuntimeConfig` itself is per-Engine; the leaf-utility diagnostics cache is seeded once per process |

Also owned by [`docs/LIMITATIONS.md`](../LIMITATIONS.md).
