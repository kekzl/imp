<!--
layer: L1
audience: operators
verified: 2026-11-28
commit: 89516523
-->

# Supported models

The decode column is a per-model figure, not a gate; each comes from the sweep named below. The gated number CI defends (Qwen3-8B NVFP4 tg128) lives in [`PERF.md`](PERF.md); its row here links it instead of restating it.

[PROV: commit=2230e1c2 date=2026-07-12 hw=RTX5090 model=per-row quant=per-row
       cuda=13.3 path=per-row cmd=`imp-cli --bench --bench-pp 512 --bench-reps 5`
       n=5x5 note=greedy, spec off, CUDA graphs on; full detail per row in BENCHMARKS.md]

Model families with a known-working code path on `main`. Throughput numbers and methodology: [`PERF.md`](PERF.md); per-row history with commands: [`BENCHMARKS.md`](BENCHMARKS.md).

- GGUF rows are legacy since 2026-10-30 (they load, no new speedups, [`DESIGN_DECISIONS.md`](DESIGN_DECISIONS.md)): pick the SafeTensors row where one exists.
- VRAM figures are model weights only. The KV cache is sized *on top*, from what is left after the weight caches are built: it scales with free VRAM and the configured context (a dense server default lands around 4.6 GiB; a small model on an idle card takes far more). Bound it with `--set runtime.max_seq_len=N` / `kv_cache` settings; read the actual split in the VRAM audit table printed at init.
- **`--max-seq-len` is imp-cli only**: `imp-server --max-seq-len N` hits the unknown-argument branch and exits 1 (#1681).
- Anything not on this list may still load (the GGUF and SafeTensors paths cover most LLaMA-derived architectures) but is not verified end-to-end. Mixtral and Llama-4 are in the arch enum with no validated checkpoint: Mixtral's only gate is the synthetic 8-expert case in `tests/test_moe_executor.cu` plus the template-family test; Llama-4 has no dedicated gate (#1680).

## Dense transformers

| Model | Quant | VRAM | Decode `tg256` | Format |
|---|---:|---:|---:|---|
| [nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5-GGUF) | Q8_0 | 0.2 GB | embeddings (`/v1/embeddings`, HF-oracle cos ≥ 0.999), bidirectional, no KV, mean-pooled | GGUF |
| [Qwen3-Reranker-0.6B](https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF) | Q8_0 | 0.7 GB | reranking (`/v1/rerank`) | GGUF |
| [Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) | bf16 | 1.2 GB | embeddings (`/v1/embeddings`, last-token pooling, `make test-embed` cos >= 0.9999 vs HF) | SafeTensors |
| [Qwen3-Reranker-0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B) | bf16 | 1.2 GB | reranking (`/v1/rerank`, `make test-rerank` default) | SafeTensors |
| [Qwen3-4B](https://huggingface.co/unsloth/Qwen3-4B-GGUF) | Q8_0 | 4.0 GB | 236 | GGUF |
| Qwen3-4B | MXFP4 | 2.8 GB | 124 | GGUF (imp-converted) |
| [Qwen3-8B](https://huggingface.co/unsloth/Qwen3-8B-GGUF) | Q8_0 | 8.2 GB | - | GGUF |
| [Qwen3-8B](https://huggingface.co/cortecs/Qwen3-8B-NVFP4) | NVFP4 | 5.0 GB | gate pin (tg128): [`PERF.md`](PERF.md) | SafeTensors (cortecs) |
| [Qwen3-14B](https://huggingface.co/unsloth/Qwen3-14B-GGUF) | Q6_K | 12 GB | **158** | GGUF |
| [Qwen3-14B](https://huggingface.co/nvidia/Qwen3-14B-NVFP4) | NVFP4 | 10 GB | 168 | SafeTensors (nvidia) |
| [Qwen3-32B](https://huggingface.co/unsloth/Qwen3-32B-GGUF) | Q4_K_M | 19 GB | - | GGUF |
| [Phi-4-reasoning-plus](https://huggingface.co/nvidia/Phi-4-reasoning-plus-NVFP4) | NVFP4 | 9.0 GB | 157 | SafeTensors (nvidia), fused projections. Phi-4 is an alias onto the LLaMA loader path (`src/model/arch_registry.cpp:16 {GGUF, "phi3", ModelArch::LLAMA}`), not a separate loader; no dedicated gate (#1680) |
| [Gemma-4-12B](https://huggingface.co/AxionML/Gemma-4-12B-NVFP4) | NVFP4 | 11 GB | - | SafeTensors (Modelopt) - **dense** Gemma-4, `gemma4_unified` multimodal wrapper (nested `text_config`, `model.language_model.*` prefix, vision/audio embedders skipped). This export carries the embedders only: 0 `model.vision_tower.*` and no audio tower, so it serves as text even where a fuller release would see or hear ([LIMITATIONS](LIMITATIONS.md#model-specific-blockers)). FFN in NVFP4, attention BF16. |
| [Gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | bf16 | 8.65 GiB weights, 11.3 GiB device total in the `Gemma4E4BRef` test (VRAM audit at shutdown, 2026-11-01; PLE table 5.25 GiB in host RAM) | - | SafeTensors - dense Gemma-4 E-variant: per-layer inputs (PLE, `hidden_size_per_layer_input` 256) and KV sharing (layers 24..41 read layer 22 / 23, no KV blocks of their own). Text and audio ([Audio](#audio)); vision tower skipped. Greedy equals the HF fp32 reference (9 of 9 and 20 of 20 tokens, `Gemma4E4BRef`). |
| [Llama-3.2-3B-Instruct](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct-GGUF) | Q8_0 | 3.2 GB | 306 | GGUF |
| [MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B) | bf16 | 4.7 GB | - | SafeTensors - `LlamaForCausalLM`. `ppl_corpus_45k` 10.4937 vs HF BF16 10.4138, token ids identical to HF (digit-triple pre-split). Reasoning split by `<think>` (id 8, added token). |
| [Granite-4.2-8B](https://huggingface.co/ibm-granite/granite-4.2-8b) | bf16 / NVFP4 (imp-quantize) | 16 / 5.3 GB | - | SafeTensors - `GraniteForCausalLM` (#2412): `attention_multiplier` 1/128 replaces 1/sqrt(head_dim); embedding and residual multipliers fold into one embedding scale. `ppl_corpus_45k` 25.36 BF16, 27.17 NVFP4 (GENERIC route before: 1380.74). vs HF fp32: top-1 32/32 greedy positions, max abs logit diff 0.41. `logits_scaling` != 1 (Granite 3.x) is refused. |
| [Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct) | bf16 | 15 GB | - | SafeTensors - `Olmo3ForCausalLM`: post-norm-only block, QK-norm over all heads, 3 sliding (4096) + 1 full layer with YaRN x8. `ppl_corpus_45k` 18.7245 vs HF BF16 18.7333; window 16384 control 583.99 vs HF 578.95. GGUF refused. |
| [Olmo-3.1-32B-Instruct](https://huggingface.co/allenai/Olmo-3.1-32B-Instruct) | NVFP4 (imp-quantize) | 18 GB | - | SafeTensors - `Olmo3ForCausalLM`, GQA 40/8. `ppl_corpus_45k` 12.6395 vs HF BF16 12.2363. |
| [LFM2-24B-A2B](https://huggingface.co/LiquidAI/LFM2-24B-A2B) | NVFP4 (imp-quantize) | 13 GB | - | SafeTensors - `Lfm2MoeForCausalLM`: 30 short-conv + 10 GQA layers, 64 experts top-4, conv window in the SSM state pool. `ppl_corpus_45k` 19.0274 vs HF BF16 19.2367. imp-quantize folds LFM2 activation pre-scales (see LIMITATIONS). |
| [LFM2.5-24B-A2B](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B) | NVFP4 (imp-quantize) | 13 GB | - | SafeTensors - `Lfm2MoeForCausalLM`, same path as LFM2-24B-A2B. `ppl_corpus_45k` with BOS 18.7776 vs HF BF16 18.8191, token ids identical to HF (tokenizer `ignore_merges`). |
| [LFM2-8B-A1B](https://huggingface.co/LiquidAI/LFM2-8B-A1B) | bf16 / NVFP4 (imp-quantize) | 17 / 4.6 GB | - | SafeTensors - `ppl_corpus_45k` with BOS 20.2175 bf16 vs HF 20.2434; NVFP4 22.1304. |
| [North-Mini-Code-1.0](https://huggingface.co/CohereLabs/North-Mini-Code-1.0) | NVFP4 (imp-quantize) | 17 GB | - | SafeTensors - `Cohere2MoeForCausalLM`: parallel attention + MoE block, 36 sliding-window RoPE + 13 full NoPE layers, 128 experts top-8 sigmoid; tool calls in the `<|START_ACTION|>` format. PPL 11.8222 vs HF BF16 11.2088 (24000-char slice); pp512 29707.98 / tg128 347.34 tok/s. |
| [GLM-4.7-Flash](https://huggingface.co/zai-org/GLM-4.7-Flash) | NVFP4 (imp-quantize) | 18 GB | - | SafeTensors - `Glm4MoeLiteForCausalLM` on the DeepSeek MLA path (q_lora 768, kv_lora 512, head 256), 64 experts top-4 + 1 shared; tool calls in the `<arg_key>` format. PPL 10.4301 vs HF BF16 9.7618 (24000-char slice; the full corpus exceeds the default KV pool). |
| [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) | bf16 | 13.8 GiB weights, 16.6 GiB device total in the `Ling3Ref` test (VRAM audit at init, 2026-11-01) | - | SafeTensors - `BailingMoeV3ForCausalLM` (`bailing_hybrid`): 18 Kimi Delta Attention + 6 MLA layers (q_lora 256, kv_lora 512, head-wise sigmoid output gate), 128 experts top-8 + 1 shared, routing limited to 4 of 8 groups. Greedy equals the HF fp32 reference (8 of 8 tokens, chunked prefill too, `Ling3Ref`); decode runs in a CUDA graph (experts packed into one F16 slab per projection at load). |
| [Kimi-Linear-48B-A3B-Instruct](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct) | NVFP4 ([Firworks](https://huggingface.co/Firworks/Kimi-Linear-48B-A3B-Instruct-nvfp4), compressed-tensors) | 26.8 GiB checkpoint (index `total_size` 28740888840 B) | - | SafeTensors - `KimiLinearForCausalLM` (`kimi_linear`): 20 Kimi Delta Attention layers (softplus decay, rank-128 LoRA f and output gate, NVFP4 q/k/v as three GEMMs) + 7 MLA NoPE layers (kv_lora 512, no q_lora, kv_a/kv_b widened to FP16), 256 experts top-8 + 1 shared. RTX 5090: experts host-resident by default, pp512 2000 / tg128 316 tok/s; `moe.force_host_experts=8` pp512 4868 / tg128 340 tok/s (2026-11-01); no reference parity gate ([LIMITATIONS](LIMITATIONS.md#untested-code-paths)). |
| [Mistral-Small-3.1-24B](https://huggingface.co/bartowski/mistralai_Mistral-Small-3.1-24B-Instruct-2503-GGUF) | Q6_K | 19 GB | - | GGUF |
| [Devstral-Small-2-24B-Instruct-2512](https://huggingface.co/bartowski/mistralai_Devstral-Small-2-24B-Instruct-2512-GGUF) | Q4_K_M | 14 GB | - | GGUF (`mistral3`, #2411): YaRN factor 48 with mscale ratio 1.0, `llama_4_scaling_beta` 0.1 query temperature past 8192, tekken pre-tokenizer. vs llama.cpp b11347 same GGUF, dense, scored rows [C/2, C-2]: PPL 11.5692 / 7.0820 / 5.4277 at C 4096 / 16384 / 32768 (llama.cpp 11.5807 / 7.0861 / 5.4338); NIAH 16k + 32k 6/6. Sparse prefill at 4096 tokens: 7.3424 / 5.9936 at 16k / 32k. |
| [DeepSeek-R1-Distill-Qwen-7B](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-7B-GGUF) | Q8_0 | 7.6 GB | - | GGUF |
| [DeepSeek-R1-Distill-Qwen-14B](https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-14B-GGUF) | Q6_K | 12 GB | - | GGUF |
| [DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite) | bf16 | 28 GB | 29.2 (eager, tg128 at pp512, c43392b8; NVFP4 export 393.1) | SafeTensors - **MLA** (first Multi-head Latent Attention arch); latent-KV decode is opt-in; experts host-offloaded on 32 GB → graphs disabled. **Prefill runs on cuBLAS**: MLA's `head_dim` is 192 (qk_nope 128 + qk_rope 64), which neither FA2 (128/256) nor the tiled FMHA (64/96/128/256/512) serves, so chunks stay bounded by the S-matrix rather than running O(n). Quantizes to NVFP4 in-tree (29.3 → 8.9 GiB, 3.28x; PPL `ppl_corpus_45k` 9.6015 NVFP4 vs 9.0616 BF16, 2026-10-01; the 13.28 of 0.27.0 was that engine, and note this is a **base** model: it continues text rather than answering instructions). Same-corpus teacher-forced PPL within ~3% of HF bf16 (imp 6.43 vs HF 6.25 on a 534-tok corpus). PPL figures teacher-forced PPL samples nothing and appends no EOS, so the EOS id fix #2378 does not touch it. The earlier "+19.6%" figure was a cross-corpus artifact compounded by a YaRN rope-mscale bug (imp inflated the RoPE cos/sin by 1.261× where HF applies 1.0; fixed 2026-07-07). |
| [DeepSeek-Coder-V2-Lite-Instruct](https://huggingface.co/deepseek-ai/DeepSeek-Coder-V2-Lite-Instruct) | bf16 | 30 GB | - (eager) | SafeTensors - **MLA** (same `deepseek_v2` arch as V2-Lite: kv_lora_rank=512, q_lora_rank=0); experts host-offloaded on 32 GB → graphs disabled. Second MLA checkpoint, code-specialized - coherent codegen verified 2026-10-01 after the EOS id fix #2378: 3/3 Python prompts end on EOS (673 / 790 / 791 tokens) with `#` comments kept, no EOS text in the reply. |

## Hybrid (Gated DeltaNet + attention)

GDN models use FP16 prefill instead of FP8 (~8% slower than FP8 dense, but eliminates multi-turn state collapse).

- Linear-time scan vs O(n²) attention.
- Qwen3.5/Qwen3.6/Qwen3.8 GDN checkpoints below all run the same `qwen3_5` architecture code path.

| Model | Quant | VRAM | Decode `tg256` | Format |
|---|---:|---:|---:|---|
| [Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF) | Q8_0 | 4.2 GB | 222 | GGUF |
| [Qwen3.5-9B](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) | Q8_0 | 8.9 GB | 142 | GGUF |
| [Qwen3.5-27B](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF) | Q4_K_M | 16 GB | - | GGUF |
| [Qwable-3.6-27B](https://huggingface.co/Mia-AiLab/Qwable-3.6-27b) | Q4_K_M | 16 GB | ~18 | GGUF, validated dense-GDN 27B (Qwen3.6-27B fine-tune, 64 layers: 16 attn + 48 GDN). ~29 GB resident (Q4_K + NVFP4 decode cache + GDN state) → relies on the auto KV clamp to serve. Heavy trace-reasoner: give it generous `max_tokens`. |
| [Qwen3.6-27B-Text-NVFP4-MTP](https://huggingface.co/sakamakismile/Qwen3.6-27B-Text-NVFP4-MTP) | NVFP4 | 17 GB | - | SafeTensors (Modelopt), dense-GDN 27B. **Checkpoint quantizes the GDN `linear_attn` projections to NVFP4** - `ssm_in`/`ssm_out`/`gdn_gate` run native NVFP4, `gdn_alpha`/`gdn_beta` (FP16_ONLY) are dequanted to FP16 at load (#812). |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | NVFP4 | 17 GB | 90 | SafeTensors, dense-GDN 27B (64 layers: 16 attn + 48 GDN) and multimodal. The text config is field-identical to Qwen3.6-27B above. NVIDIA's mixed-precision export (FP8 attention and part of the GDN projections) runs since v0.69.1: the QAD row below. The all-NVFP4 export is the faster one: [kekzle/Qwen3.8-27B-NVFP4-vllm](https://huggingface.co/kekzle/Qwen3.8-27B-NVFP4-vllm) (`imp-quantize --format vllm`; the same directory loads here and in vLLM, verified on 0.27.1 and 0.28.0). Or quantize the BF16 release yourself (`imp-quantize`, 51.8 → 19.2 GiB). Teacher-forced PPL 4.62 on `ppl_corpus_45k.txt` against 7.55 for Qwen3.6-27B on the same corpus. The FP8 release works as a source too and is a third of the download (28.8 GiB), for 0.24% more perplexity; it does **not** run unquantized, its weights need 26 952 MiB and the upload aborts. **Give it room to think**: in a long conversation it spends its token budget on reasoning first, so `max_tokens` below ~400 can return an empty `content` (74-turn session: several empty replies at 260, 74/74 clean at 600; the same session degenerates on vLLM too). **Its embedded `mtp.*` head is taken automatically on a single-stream run** (`speculative.mtp_k=-1` auto): 95.8 -> 141.6 tok/s on a thinking prompt, 2026-08-29, and on a concurrent GDN-hybrid server too since v0.63 (default server 1 stream 96.87 -> 131.28 tok/s, c32 unchanged, [BENCHMARKS](BENCHMARKS.md#mtp-on-a-default-server-concurrent-gdn-hybrid)). A concurrent server on any other architecture declines it, says so in `/health`, and names the refusal in every affected response as well (`imp_spec_declined = "mtp_head_not_loaded"`, in `usage.completion_tokens_details` on chat, top-level `usage` on `/v1/messages`, `usage.output_tokens_details` on `/v1/responses`); `--set speculative.mtp_k=2 --set speculative.ngram=false` forces it at the server, and a single request can pick its own depth with `"speculative": {"mtp_k": N}` up to the armed one. Pinning `kv_cache.dtype=fp8` here also costs the fast decode kernels, which are head_dim-128 only against this model's 256 - the scalar path serves it and now says so at init. **Long-context posture** (2026-08-29): do not pin the KV dtype - `auto` resolves NVFP4 here (16384 B/tok against 32768 for FP8), worth +45.6% context; pinning `runtime.max_batch_size=8` frees recurrent state into the pool (222 368 pool tokens, the binding limit moves to the `max_seq_len` auto cap of 131 072). NIAH 5/5 at 126 908 tokens, and since #1817 there is no decode trade left: NVFP4 74.1 vs FP8 72.4 tok/s at 77k context (2026-08-30, forced-equal emitted tokens, 0.3% spread). Before that fix FP8 led by 13.5%, so a pin copied from an older deployment is now wrong on both axes. **NVFP4 KV capacity**: a 27B model holds 126 432 tokens of context against 86 848 for 8-bit KV; at a 77k prompt it decodes 74.3 tok/s, or 100.2 with sparse decode on [PROV: commit=3921547d date=2026-08-30 hw=RTX5090 quant=NVFP4-kv cuda=13.3 cmd=`imp-server --max-batch 8` n=3x3 note=sparse arm adds `--set attention.sparse_topk_tokens=8192`]. **Sparse decode** (`attention.sparse_topk_tokens`, default on: auto 4096 here since #2405) works on this KV dtype since #1818: at 77k it reads 100.2 tok/s against 74.3 dense. The retrieval cost was a property of the min/max corner bound, not of sparse decode: with the default mean+std page score this model is NIAH 10/10 at a 4096 budget and at 8192, against 2/10 and 7/10 for the corner bound on the same binary, wall time neutral (2026-09-12, 5 depths x 81 908 / 126 908 tokens). The older figures (8/10 at 8192, 9/10 at 32768, 5/10 at 4096) were the corner bound's (removed 2026-11-14). It holds 10/10 down to a 1024-token budget, but NIAH is retrieval only and the budget is not a speed lever here (1024 against 8192 is inside the run-to-run spread, 2026-09-12), so configure it for headroom, not for throughput. Budgets mean what they say since #1819; before it this geometry silently got 2x. Ledger: [archive/plans/2026-08-29-qwen38-long-context-posture.md](archive/plans/2026-08-29-qwen38-long-context-posture.md). See [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| [Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) | NVFP4 + FP8 | 17 GB | 93 | SafeTensors (Modelopt `MIXED_PRECISION`, quantization-aware distillation). 307 linears NVFP4, 94 FP8 (attention q/k/v/o, 30 GDN projections), `in_proj_a`/`in_proj_b` unquantized; runs from v0.69.1 (#3172); image input after v0.69.1 ([Vision](#vision)). Teacher-forced PPL 4.5326 on `ppl_corpus_45k.txt` against 4.6018 for the `-vllm` export above in the same run. Decode 93.11 tok/s against 97.65 for the all-NVFP4 export in the same session: the FP8 weights are read at 1 byte per element [PROV: commit=b44df45e date=2026-11-20 hw=RTX5090 quant=NVFP4+FP8 cuda=13.5 cmd=`imp-cli --bench --bench-pp 512 --bench-reps 5 --max-tokens 256 --set speculative.ngram=false` n=5 note=mean of 3 process starts (93.14 / 93.09 / 93.10), -vllm 2 starts; 89.51 before #3182]. **The repo ships 11 of 15 `mtp.*` tensors** (no `mtp.fc`, `mtp.norm`, `mtp.pre_fc_norm_*`): the load log names them. After v0.69.1 the head is completed from a checkpoint directory next to it whose head equals those 11 tensors byte for byte (the `-vllm` export or DaisyRose-27B-NVFP4; 1.3 s at load, 800 tokens at 222.3 and 232.1 tok/s against 70.1 and 76.9 without a head); without such a neighbour MTP stays off. `--set speculative.mtp_head=<file.safetensors>` names a head explicitly, for example the last shard of the `-vllm` export: 4 prompts x 800 tokens then run 182.49-239.43 tok/s (mean 200.5, #3176); on the two prompts also run on the `-vllm` export with its own head: 182.49 and 183.91 here against 194.52 and 187.11. `tools/analysis/degen_suite.py` with that head: 52 checks, 0 FAIL. |
| [DaisyRose-27B-NVFP4](https://huggingface.co/RadixArk/DaisyRose-27B-NVFP4) | NVFP4 + FP8 | 19 GB | 84 | SafeTensors (Modelopt `MIXED_PRECISION`), a Qwen3.8-27B finetune. 193 linears NVFP4 (the MLPs), 208 FP8 (attention and all 48 GDN layers), full 15-tensor MTP head; needs #3179 (after v0.69.1), text path verified, image input not tested. Teacher-forced PPL 4.5762 on `ppl_corpus_45k.txt` against 4.6018 for the `-vllm` export in the same run [PROV: commit=33e683e5 date=2026-11-19 hw=RTX5090 quant=NVFP4+FP8 cuda=13.5 cmd=`imp-cli --perplexity tools/analysis/ppl_corpus_45k.txt --set runtime.deterministic=true --set speculative.mtp_k=0` n=1]. Decode 83.59 tok/s against 97.65 for the all-NVFP4 export in the same session: twice the FP8 weight bytes of the QAD row above, read at 1507-1567 GB/s [PROV: commit=b44df45e date=2026-11-20 hw=RTX5090 quant=NVFP4+FP8 cuda=13.5 cmd=`imp-cli --bench --bench-pp 512 --bench-reps 5 --max-tokens 256 --set speculative.ngram=false` n=5 note=mean of 3 process starts (83.60 / 83.56 / 83.61), own peak 18982 MiB; 81.43 before #3182]. `tools/analysis/degen_suite.py`: 52 checks, 0 FAIL with the head and with `speculative.mtp_k=0`. |
| Qwen3.8-27B-UD-Q4_K_M.gguf (Unsloth) | GGUF UD | 16.5 GB | 87 | Mixed IQ4_XS / Q5_K / Q4_K / Q6_K / IQ3_S per tensor, all read in place except IQ3_S. The trailing nextn block serves as the MTP head (`speculative.mtp_k` auto on a single-stream run, +928 MiB): 1 stream 86.1 -> 95.5 tok/s, 70 % of drafts accepted. |
| Qwen3.5-27B | MXFP4 | - | - | Loads OOM on 32 GB - see [roadmap](ROADMAP.md) |

## Mixture-of-Experts

| Model | Quant | VRAM | Decode `tg256` | Format |
|---|---:|---:|---:|---|
| [Qwen3-Coder-30B-A3B](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF) | Q6_K | 24 GB | 236 | GGUF |
| [Qwen3-Coder-30B-A3B](https://huggingface.co/NVFP4/Qwen3-Coder-30B-A3B-Instruct-FP4) | NVFP4 | 16 GB | 338 | SafeTensors (Modelopt) |
| [Qwen3-30B-A3B](https://huggingface.co/nvidia/Qwen3-30B-A3B-NVFP4) | NVFP4 | 16 GB | 307 | SafeTensors (Modelopt) |
| [Flint](https://huggingface.co/kekzle/Flint-NVFP4) | NVFP4 (Recursive's quant, repacked) | 25 GB | - | SafeTensors (Modelopt, `W4A16_NVFP4`) - `FlintForCausalLM`, 39.8 B / about 2.5 B active: the Qwen3-MoE block with learned attention sinks, 35 sliding-window RoPE (window 513) + 14 full NoPE layers, dense SwiGLU on layers 0-1, 256 experts top-6 sigmoid renormalized + an ungated shared expert; tool calls in the `<tool_call>name<arg_key>` format, `<think>` per turn. PPL 13.841 on 4095 rows vs 12.861 for the same weights in the W4A16 CPU reference (`tools/analysis/flint_reference.py`) and 12.717 for BF16; pp512 23997-25368 / tg128 417.06-417.77 tok/s (#3135; 368.68-372.63 before), own peak 25007-25047 MiB (RTX 5090, 3 process starts). Context: `imp-server` without flags plans 131072 tokens and 18 concurrent sequences (32 x 500 tokens: 1975 tok/s aggregate, 474 at the former auto 2): sliding layers keep a 513-token window, prefix caching runs on 256 MiB of window snapshots; a 125789-token prompt answers and resends with 125744 tokens cached at 31595 MiB. The BF16 checkpoint (74.1 GiB) fits no 32 GB card; GGUF is refused. |
| [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | vendor quant: experts NVFP4 (20 layers) / MXFP8 (4 layers), rest BF16 | 25.4 GB at start (2 sequence slots, vision tower, draft, int8 decode projections; 24.0 GB with `--max-batch 1`, 27.1 GB with 4), plus 36 KB per context token a sequence reaches: the context K/V commit in steps of 2048 tokens (`vram.lazy_commit`, on by default; off: 27.6 GB at start). Without `runtime.max_seq_len` and `--max-batch` the context is the largest multiple of 2048 that both slots fill beside the int8 decode projections and the vision tower, from the card's VRAM (`inkling_auto_context`): 75776 on the 32 GB card (32768 before), 25.2 GB at start, 30.4 GB with both slots at 75191 tokens at once; `--max-batch` alone keeps 32768. `--set runtime.no_vision=true` leaves the tower out (1133 MiB, an image part answers 400). The int8 projections: 270.2 tok/s against 237.1 on fp16 projections | 146 (`tg128`) | SafeTensors (Modelopt) - `Inkling2LoopForConditionalGeneration`: 24 layers, layers 6-17 run 3 times (48 layer applications per token), no RoPE (distance-conditioned attention bias + one sink logit per token), short convolutions on keys, values, attention and MLP output, 128 experts top-8. Runs on its own forward (`src/exec/inkling_forward.cu`), checked against the transformers reference: residual stream within 4.1 %, last-token logits within 1.4 %, greedy 48 of 48 / 31 of 48 reference tokens on two prompts (`tests/test_inkling_parity.cu`); tokenizer 0 of 1209 and chat template 0 of 3 mismatches. Prompt pass (calls of more than 8 rows, 1024-row segments): attention as tensor-core GEMMs per KV head, experts as grouped GEMMs over expert-sorted slots, 5656 tok/s on a 3111-token prompt (510 with the row kernels) and 4801 on 29505 tokens (252); the one-token step replays as one CUDA graph, 3.85 ms after a 256-token prompt (4.10 before the attention and router kernels took compile-time counts too, 5.03 before the mix and gate kernels of these calls took their state, query and iteration counts at compile time: `src/compute/inkling_fixed.cu`, bit-equal), with the dense projections read as int8 with one fp16 scale per 32 values (`src/compute/gemv_i8b32.cu`; KLD to the transformers reference 0.00234 against 0.00229 with fp16). `imp-server` splits `<\|content_thinking\|>` into `reasoning_content` and reads `<\|content_invoke_tool_json\|>` as tool calls. A resent prompt resumes at the last 256-token conv-state checkpoint it shares with the kept sequence (29516-token prompt: first token after 6.1 s, resent after 0.10-0.25 s with `cached_tokens` 29440). Up to 4 sequences side by side (`--max-batch`, 2 by default), each with its own kept prefix. The checkpoint's DSpark draft (`mtp.safetensors`, `src/exec/inkling_draft.cu`) runs as a decode lookahead, its block as one CUDA graph (1.21 ms per draft call; `--set speculative.mtp_k=0` turns it off). Sees pictures through its 23-layer tower (`src/vision/inkling_vision.cu`, merged features within 0.24 % of the transformers reference; one token per 40 x 40 pixels, up to 2304 per picture). Calls of up to 8 rows (decode, lookahead) load each key chunk once per KV head for all rows and heads: 10 prompts of 700 tokens at temperature 0 decode at 270.7 tok/s with the lookahead and 224.0 without (267.6 before a drafted call's rows got their draft context under the call, 256.5 and 212.1 before the attention and router kernels of `inkling_attn.cu` / `inkling_ops.cu` followed, 229.0 and 177.4 before `inkling_fixed.cu`, 202.4-204.0 before the draft rows were chosen by their measured hit rate and a lookahead call's rows shared one LM-head pass; 217.6-218.5 at temperature 0.8). `reasoning_effort` takes the template's levels (`none` to `max`) or a number from 0 to 0.99. First port: `--set runtime.max_seq_len=131072 --max-batch 1` takes a 124902-token prompt in 57.4 s (24.1 GB at start, 28.6 GB with the context full; [`LIMITATIONS.md`](LIMITATIONS.md#model-specific-blockers)); GGUF is refused. |
| [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF) | Q4_K_M | 22 GB | 243 | GGUF |
| [Qwen3.6-35B-A3B](https://huggingface.co/mmangkad/Qwen3.6-35B-A3B-NVFP4) | NVFP4 | 18 GB | 320 | SafeTensors (Modelopt); 257 → 320 since the #949 FP8 SSM-projection sidecar closed the FP16 GDN tax |
| [Qwen3-Coder-Next-80B-A3B](https://huggingface.co/RedHatAI/Qwen3-Coder-Next-NVFP4) | NVFP4 | 21 GB + 36 GiB host | 252 (tg128) | SafeTensors (llm-compressor), `qwen3_next` (#2410): fused `in_proj_qkvz` / `in_proj_ba` split at load, 48 MoE layers host-resident. `ppl_corpus.txt` 6.0697 (deterministic). Decode graphs on since #2574 (66 tok/s eager) |
| [Gemma-4-26B-A4B-it](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | Q4_K_M | 14 GB | 273 (tg128) | GGUF |
| [Gemma-4-26B-A4B-it](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | Q5_K_M | 17 GB | 65 | GGUF, recommended for code-gen |
| [Gemma-4-26B-A4B-it](https://huggingface.co/nvidia/Gemma-4-26B-A4B-NVFP4) | NVFP4 | 18 GB | 219 | SafeTensors (Modelopt, 2026-11 revision): experts NVFP4, attention and dense MLP BF16; the dense MLP decodes from an FP8 copy by default (`gemm.fp8_ffn_proj`, +510.5 MiB, tg128 209 -> 219, B-141). Deterministic PPL vs the earlier llm-compressor revision (all-NVFP4, 16 GB, tg128 304 vs 210): `ppl_4k.txt` 234.30 vs 385.82, `ppl_corpus_45k_gemma4_turn.txt` 15.10 vs 17.53; decode -31 % for it. |
| [Nemotron-3-Nano-30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4) | NVFP4 | 18 GB | **386** | SafeTensors (Modelopt), Mamba2+attn+MoE. Was 148 and described as "arch-limited" until 2026-08-12: the limit was a CUDA-graph demotion for pure-SSM layers, not the architecture. Lifting it moved decode 127 → 386. |
| [Nemotron-Labs-3-Elastic-30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-3-Elastic-30B-A3B-NVFP4) | NVFP4 | 18 GB | **381** | SafeTensors (QAD), same arch as Nano; 70 → 381 with the same graph fix |
| [Nemotron-3.5-Lightning-30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4) | NVFP4+FP8 | 21 GB | **362** | SafeTensors (Modelopt **MIXED_PRECISION**), same arch as Nano at 1M context. First checkpoint here with native FP8 *weights*: 46 Mamba in/out projections FP8, 5935 expert tensors NVFP4. Measured before `gemm.fp8_native_prefill` (key removed 2026-11-14) (not re-measured here): the FP8 half got an FP16 companion at load - 1698 MiB of cache, init at 24.4 of 32.6 GB; prefill now runs FP8 x FP8 from the checkpoint bytes. Decode serves those weights from the checkpoint's own FP8 bytes - measured median +7.5% decode over 27 order-balanced pairs vs. routing decode through FP16. Its MTP head loads via `--mtp-spec-decode` (Nemotron layout) and drafts at 41% top-1 offline, matched by 39% on the serving path since the Mamba2 snapshot fix of 2026-08-20 - but a verify chunk emits only ~1.41 tokens and costs more than that, so k=1 still loses decode rate. Leave `speculative.mtp_k` at 0 here. Measured table in `docs/ROADMAP.md`. |
| [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | MXFP4 (native) | 15 GB | **391** | SafeTensors; experts converted to NVFP4 at load, learned attention sinks. Also loads the official GGUF (Q8_0- or bf16-dense + MXFP4 experts, e.g. `gpt-oss-20b-mxfp4.gguf` - the Q8_0 residual rescale was fixed in #808). Harmony chat format (analysis/final channels split into `reasoning_content`/`content`). Use temperature 1.0 - greedy loops in the analysis channel (model-intrinsic). Prefill ≈ 16-19k tok/s (measured on the CUTLASS grouped GEMM; the own grouped NVFP4 GEMM replaced it in #2898: pp4096 51906-51964 -> 53165-53342 tok/s). |

## Vision

Four multimodal families are supported, in two shapes. Gemma-3 and Gemma-4 keep their vision encoder (SigLIP) in a separate `mmproj.gguf`; Qwen3-VL and InternVL carry their tower in the checkpoint, so there is no second file and no second flag.

| Model | Quant | Format | Notes |
|---|---|---|---|
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | BF16 | SafeTensors | Tower ships with the checkpoint - no `--mmproj`. Dynamic resolution (a 1795x2397 photo becomes 972 image tokens), DeepStack taps into the LM's first layers, three-axis M-RoPE |
| [Qwen3.6-35B-A3B-NVFP4](https://huggingface.co/RedHatAI/Qwen3.6-35B-A3B-NVFP4) | NVFP4 | SafeTensors (llm-compressor) | Same tower under a different `vision_config.model_type` (`qwen3_5_moe`), 27 blocks, no DeepStack. Text weights NVFP4, tower BF16 (851.8 MiB) - the mixed precision is the checkpoint's, not a conversion. Tight: init lands at ~31.1 of 32.6 GB. The `mmangkad` Modelopt export in the text table above is a different upload and was not tested for vision |
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | NVFP4 | SafeTensors | The same tower a third time, under `vision_config.model_type` `qwen3_5`: 27 blocks, no DeepStack, the same 333 `model.visual.*` tensors and the same `image_token_id`. Only `out_hidden_size` differs (5120), which is the LM width. Tower stays BF16 (878.8 MiB): `imp-quantize` keeps `model.visual.*` at source precision, because the upload path takes F16/BF16/F32 only. [nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) spells the type `qwen3_5_vision`: 333 tensors assigned, 878.8 MiB uploaded, `vision_sight_check.py` 8/8 counts (constant answer 2/8) |
| [Qwen3.8-Flash-Next](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) | NVFP4 | SafeTensors (Modelopt) | The same tower a fourth time, under `qwen4_exp_vision`: 333 `model.visual.*` tensors in shard 9, out 2560, 856.3 MiB uploaded on the first image. `vision_sight_check.py` 8/8 counts (constant answer 2/8); a 5703-token prompt with the image after 5000 tokens of text answers about the picture |
| [InternVL3.5-2B-HF](https://huggingface.co/OpenGVLab/InternVL3_5-2B-HF) | BF16 | SafeTensors (HF layout) | `InternVLForConditionalGeneration`, LM from `text_config` (Qwen3, 28 x 2048). InternViT 24 x 1024, patch 14, pixel shuffle 0.5, 256 tokens per image at `<IMG_CONTEXT>`, 1-D positions. One 448 x 448 tile per image (`crop_to_patches` false, as `preprocessor_config.json`); the HF processor's own default tiles a large image into up to 12 crops plus a thumbnail, so fine detail on large images differs from HF. Video: one tile per frame, `Frame{i}: ` lines as HF `replace_video_token` ([API_FEATURES](API_FEATURES.md#video)). Names bus, cat and pizza in `make test-vision` |
| [Gemma-3-12B-it](https://huggingface.co/bartowski/google_gemma-3-12b-it-GGUF) | Q8_0 | GGUF | text + vision, `tg256` 129 |
| [Gemma-3-27B-it](https://huggingface.co/unsloth/gemma-3-27b-it-GGUF) | Q4_K_M | GGUF | largest Gemma-3 |
| [Gemma-4-26B-A4B-it](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | Q4_K_M | GGUF | text + vision via the gemma4v encoder (separate BF16 mmproj), `tg128` 273 - see [`internals/VISION_GEMMA4V_SPEC.md`](internals/VISION_GEMMA4V_SPEC.md) |

Several images per request are supported on this tower (repeat `--image`, or several `image_url` parts), read in prompt order.

`Qwen3VLForConditionalGeneration`, `Qwen3VLMoeForConditionalGeneration`, `Qwen3_5MoeForConditionalGeneration` and `Qwen3_5ForConditionalGeneration` are registered; the dense 4B, the Qwen3.6-35B MoE and the dense Qwen3.8-27B are validated end to end. A VL checkpoint also loads text-only: the tower is never run without an image.

`vision_config.model_type` decides, matched against the family registry (`src/vision/vision_family.cpp`): `qwen3_vl`, `qwen3_5` and `qwen3_5_moe` name the Qwen3-VL tower, `internvl_vision` the InternVL one. Exact names rather than a shape fingerprint on purpose: a checkpoint that merely *resembles* a layout must keep hitting the loud text-only path.

### What cannot see, and how you find out

The list above is exhaustive: **a multimodal SafeTensors checkpoint from any other family loads text-only.** `Gemma-4-26B-A4B-it-NVFP4` and the Qwen3.5 MoE checkpoints carry a `vision_config`, but imp's SafeTensors loader only understands the Qwen3-VL and InternVL tower layouts - for everything else it logs

```
WARN Multimodal model detected (vision_config present, model_type='…').
     imp's SafeTensors loader handles only the language head; the vision tower
     will be skipped.
```

and serves the language model alone. Gemma-4 *does* see images, but only through the GGUF + `--mmproj` pair in the table, not from its NVFP4 SafeTensors export.

Since #1198 this is visible from the client, not only the server log: a request carrying `image_url` parts the loaded model cannot use is refused with **400 `vision_unavailable`** instead of being answered from the text alone (a fluent description of a picture the model never received is indistinguishable from a real one).

```bash
# Qwen3-VL - one flag, the tower comes with the model
imp-cli --model models/Qwen3-VL-4B-Instruct/ --image photo.jpg \
        --prompt "Describe this image"

# Gemma - text model plus its mmproj
imp-cli --model gemma-3-12b-it-Q8_0.gguf --mmproj mmproj-google_gemma-3-12b-it-f16.gguf \
        --image photo.jpg --prompt "Describe this image"
```

Image tokens cost VRAM in the encoder workspace, sized by `runtime.vision_max_patches` (default 4096 ≈ 1024x1024). Larger images are scaled down to fit that budget rather than refused.

## Audio

A Gemma-4 SafeTensors checkpoint with a `gemma4_audio` `audio_config` and `model.audio_tower.*` loads the tower with the text model (no flag; `runtime.no_audio` drops it). `/v1/chat/completions` then takes OpenAI `input_audio` parts; a model without a tower answers `400 audio_unavailable`.

```json
{"type": "input_audio", "input_audio": {"data": "<base64 WAV>", "format": "wav"}}
```

| rule | value |
|---|---|
| format | `wav` only: PCM 8/16/24/32-bit or IEEE float 32/64, channels averaged to mono; `mp3` and others: `400` |
| sample rate | 16000 Hz, no resampler: other rates `400` naming the rate |
| length | 30 s per clip at most (HF truncates, imp refuses: `400`), one 20 ms frame at least; 8 parts per request |
| tokens | one per 40 ms, HF `Gemma4Processor` arithmetic (mel frames through two stride-2 convs): 2.3 s = 58 |
| prompt | one `<\|audio\|>` per clip ahead of the first user turn's text, expanded to `<boa>` + N x `<\|audio\|>` + `<eoa>`; a literal `<\|audio\|>` in the text: `400` |
| mixing | `input_audio` with `image_url` or `video` in one request: `400`; not on `/v1/messages`, `/v1/responses` or `imp-cli` |

- Front end: HF `Gemma4AudioFeatureExtractor` (128 HTK mel bins, 20 ms Hann frames every 10 ms, log(mel + 0.001)), golden vs transformers 5.22.1 within 1e-4 (`tests/test_audio_features.cpp`).
- Encoder: 12 Conformer blocks (chunked relative-position attention, light conv) + embedder into the LM width (`src/audio/`); on the card 565.9 MiB of weights (linears FP16, the rest FP32), 645.0 MiB with scratch for a 30 s clip (load log, gemma-4-E4B-it). Worst-row embedding cosine vs HF fp32 0.999976 on a 2.3 s clip, front end on the WAV samples within 4.77e-07 (`test_gemma4_audio_encoder.cu`).
- Placeholder positions take PLE token row `pad_token_id` and the encoder rows as projection input (HF `Gemma4Model.forward`).
- Clip bytes salt the prefix cache like images.
- [gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it), greedy: a 10.4 s LibriSpeech clip (`Narsil/asr_dummy` `1.flac`, 278 prompt tokens, 261 audio) transcribes to the same text as HF transformers fp32. gemma-4-E2B-it is untested (not local). Gemma-4-12B-NVFP4 has no tower; Gemma-4-26B/31B declare no audio.

## Format notes

- **GGUF** - legacy format. `Q*_K`, `Q8_0`, `Q*_0`, MXFP4 (imp-proprietary tensor type 31). Loaded directly from a single file. Most quants come from [unsloth](https://huggingface.co/unsloth) or [bartowski](https://huggingface.co/bartowski).
- **SafeTensors NVFP4 prequant** - produced by [NVIDIA Model Optimizer](https://github.com/NVIDIA/Model-Optimizer) (Modelopt) or [llm-compressor](https://github.com/vllm-project/llm-compressor). Loaded from a directory with `config.json` + sharded `*.safetensors`. The Modelopt path is more thoroughly tested; llm-compressor degenerates past ~30 tokens on several models (see [roadmap](ROADMAP.md)).

For the underlying quantization formats and when each one is used internally, see [`QUANTIZATION.md`](QUANTIZATION.md).

## Loading

```bash
# GGUF - file path
imp-cli --model models/Qwen3-8B-Q8_0.gguf --prompt "Hello"

# SafeTensors - directory path
imp-cli --model models/Qwen3-Coder-30B-A3B-FP4/ --prompt "Hello"

# Vision - Qwen3-VL carries its tower; Gemma needs an mmproj
imp-cli --model models/Qwen3-VL-4B-Instruct/ --image photo.jpg --prompt "Describe"
imp-cli --model gemma-3-12b-it-Q8_0.gguf --mmproj mmproj-google_gemma-3-12b-it-f16.gguf \
        --image photo.jpg --prompt "Describe"
```

imp does not download weights - stage them yourself via `huggingface-cli download` or `git clone`:

```bash
# Example: download a GGUF model
huggingface-cli download unsloth/Qwen3-8B-GGUF Qwen3-8B-Q8_0.gguf --local-dir models/

# Example: download an NVFP4 SafeTensors model
git clone https://huggingface.co/nvidia/Qwen3-14B-NVFP4 models/Qwen3-14B-NVFP4/
```
