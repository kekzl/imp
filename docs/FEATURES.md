<!--
layer: L1
audience: operators
verified: 2026-11-29
commit: 89516523
-->

# Feature matrix

**Single source of truth.** The README shows a generated extract; nothing else states what imp supports.

Legend:

- ✅ **verified** - code path plus a test that runs in a gate
- 🟡 **implemented** - code path, no test coverage. Every 🟡 also appears in [`LIMITATIONS.md`](LIMITATIONS.md)
- ⚪ **not implemented** - deliberately absent, with the reasoning in [`DESIGN_DECISIONS.md`](DESIGN_DECISIONS.md)

**What "verified" means here:**

- CI has no GPU runner and no GPU job (the dormant `Test` job was removed 2026-11-25): the lane that runs executes in under a second without launching a CUDA kernel.
- Current case count: `python3 tools/check_test_lanes.py --report` (a literal here was 248 low within nine days, #1673).
- For anything GPU-shaped the gate is `make verify-fast`, locally, before push. No document in this repo should claim CI tests the kernels.

## Model architectures

Which architecture maps to which code path, per-checkpoint status, VRAM and decode numbers: [`MODELS.md`](MODELS.md). Source: `src/model/model_arch.h`, `src/model/model.cpp`.

## Quantisation

Source: `src/core/qtype.h`.

GGUF formats (Q\*, IQ\*, MXFP4 from a `.gguf` file) are **legacy** since 2026-10-30: they load, the GPU gates no longer run them, new optimisation goes to SafeTensors NVFP4 / FP8 ([`DESIGN_DECISIONS.md`](DESIGN_DECISIONS.md)).

| format | status |
|---|---|
| Q4_0, Q8_0 | ✅ |
| Q4_1, Q5_0, Q5_1 | 🟡 dequant path, no gate reads a checkpoint in these (#1680) |
| Q4_K, Q5_K, Q6_K | ✅ |
| Q2_K, Q3_K, Q8_K | 🟡 dequant path, no gate reads a checkpoint in these (#1680) |
| IQ4_NL, IQ4_XS | ✅ |
| IQ3_S | 🟡 dequant path, golden-tested; Unsloth UD mixes (#2687) |
| F32, F16, BF16 | ✅ |
| NVFP4 (two-level block scaling) | ✅ the primary weight path |
| MXFP4 | ✅ gpt-oss experts, converted to NVFP4 at load |
| FP8 E4M3 | ✅ KV dtype, and native FP8 weights since v0.25.0 |
| FP8 E5M2 | 🟡 type exists, no gate |
| INT8 / INT4 KV | ✅ / see limitations |

## Serving

| feature | status | note |
|---|---|---|
| OpenAI `/v1/chat/completions`, `/v1/completions` | ✅ | |
| Anthropic `/v1/messages`, `/v1/messages/count_tokens` | ✅ | native, no shim |
| OpenAI Responses `/v1/responses` | ✅ | the dialect Codex and the Agents SDK speak |
| SSE streaming, per token, all three dialects | ✅ | one shared driver since v0.18.1 |
| `/v1/embeddings` | ✅ | `make test-embed`: Qwen3-Embedding-0.6B (SafeTensors, last-token pooling read from `1_Pooling/config.json`) against the HF golden `tests/refs/qwen3_embedding_ref.json`, and Qwen3-0.6B (mean pooling over `last_hidden_state`) against `tests/refs/qwen3_meanpool_ref.json`, cos >= 0.9999 per text |
| `/v1/rerank` (Cohere/Jina/vLLM shape) | 🟡 | the cross-check against a reference reranker is opt-in behind `COMPARE_URL=` (`Makefile:506 --compare $(COMPARE_URL)`), so the default gate does not run it (#1680) |
| `/tokenize`, `/detokenize`, `/v1/models`, `/health`, `/metrics`, `/props`, `/info` | ✅ | |
| `/admin/suspend`, `/admin/resume` | 🟡 | frees the GPU in seconds, resumes without re-reading weights. No gate exercises it (#1680) |
| model swap on request (`server.model_swap`) | 🟡 | in-flight generations drain, never cancelled. No gate exercises it (#1680) |
| prefix caching, `cache_control` per breakpoint | ✅ | on by default for the server; hybrids (GDN/SSM) snapshot the recurrent state at the prompt boundary and at the end of every reply (transcript snapshot), so a resent transcript prefills only the new message; a resent reply tokenizes with the ids the model wrote (transcript token reuse), so a non-canonical BPE split in the reply no longer breaks the chain |
| tool calling | ✅ | gated by real aider, Claude Code and OpenAI Agents SDK runs |
| constrained decoding: JSON Schema, regex, GBNF | ✅ | an uncompilable constraint is a 400, not a free-text answer |
| per-request speculative toggle | ✅ | |
| `reasoning_effort` body field | ✅ | passed to the chat template verbatim; legal values are the template's, not ours. On Qwen3.8-27B the three it accepts render three different prompts (11 / 41 / 53 prompt tokens for medium / low / xhigh on the same message) |
| auth (`--api-key`), `--metrics-require-auth` | ✅ | |
| embedded web UI at `GET /` | ✅ | one file, no build step; surfaces the usage chunk (prompt / cached / reasoning tokens, context fill), the `/v1/models` picker (swap by request), `finish_reason: length`, per-turn tok/s and TTFT; saved conversations, sampling panel, `/metrics` server tab, GPU energy per answer, logprobs view, end thinking (list: [`WEB_UI.md`](WEB_UI.md)); GPU-less dev harness in `tools/imp-server/webui/dev/` (`drive.py features`) |
| logprobs | ✅ streaming and non-streaming | `tests/test_server_logprobs.py` (in `make test-server`, not in CI): at temperature 0 the emitted token IS `top_logprobs[0]` and shares its logprob. Streaming (`handlers_chat_stream.cpp` passes `lp_chunk` to `sse_chunk`, #1588) is pinned by `tests/api/test_streaming.py::test_stream_logprob_tokens_spell_the_content` (real engine only, skips on the CI mock) |
| C library API, CLI | ✅ | |

## Engine

| feature | status | note |
|---|---|---|
| NVFP4 block-scaled `mma.sync` GEMM/GEMV | ✅ | |
| FP8 `f8f6f4` attention scores | ✅ | |
| TMA bulk-tensor loads | ✅ | `src/quant/nvfp4_gemm_tile_ptx.cuh:53 cp.async.bulk.tensor.2d`, emits UTMALDG (`tools/standalone/gemm_nvfp4_sm120a_tma.cu:120 UTMALDG on sm_120`) |
| FlashAttention-2 style prefill, hd=64, hd=128 and hd=256 | ✅ | default since #930; hd=64 at two CTAs per SM (#2656) |
| APA prefill (FP4 pass 1, exact FP16 pass 2 for hot KV tiles) | ✅ default on, hd=128 | `attention.apa_eps` 0.01 (`0` = off), `apa_min_kv` 8192; Llama-3.2-3B Q8_0 106451 tokens 6746.01 -> 4824.90 ms (#2640). Source: [kekzl/apa](https://github.com/kekzl/apa), MPL-2.0 |
| RA2 prefill (INT8 QK^T, two-term NVFP4 PV) | ✅ opt-in | `attention.ra2_prefill`; hd 64/128/256, GQA; PPL within +0.1 % on 3 models (#2628) |
| Paged KV cache | ✅ | default block `n=16`; the geometry is per-configuration |
| Growable KV pool | ✅ opt-in | `kv_cache.growable`: reserves address space for the planned pool, commits what the card can spare, grows on demand. Needs CUDA virtual memory management |
| Sparse decode attention (top-k page selection) | ✅ default on (7 arch families) | `attention.sparse_topk_tokens` (auto per arch, `0` = off): decode reads only the top-scoring KV blocks, bit-identical at ctx <= budget. Page score: the page mean plus its standard deviation (the Quest min/max corner bound was removed 2026-11-14). F16/FP8 KV; gates in [`archive/plans/2026-08-28-sparse-decode-attention.md`](archive/plans/2026-08-28-sparse-decode-attention.md) |
| CUDA graphs, decode | ✅ | gate asserts the replay counter: graphs ON serve ≥ 90 % of decode steps (512 of 512 on Qwen3-8B-NVFP4), OFF 0 |
| CUDA graphs, prefill | ✅ | default on; disabled per-model when one NVFP4 weight exceeds the dequant-workspace cap |
| continuous batching, concurrent decode | ✅ | |
| speculative decoding: n-gram, suffix, MTP | ✅ | economics differ per model, see limitations |
| Gated DeltaNet / Mamba2 hybrids | ✅ | |
| MoE host offload for GGUF experts | ✅ | see the figure in [`PERF.md`](PERF.md#moe-host-offload) |
| MoE host offload for NVFP4 experts | 🟡 | served from the expert cache; no automatic gate, see [`LIMITATIONS.md`](LIMITATIONS.md) |
| multi-GPU, tensor parallelism | ⚪ | |
| non-Blackwell GPUs, CPU inference | ⚪ | |
