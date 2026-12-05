# Qwen4-35B-A3B: imp vs vLLM, RTX 5090 32 GB, 2026-12-05

Quiet host, one RTX 5090 32 GB, checkpoint `RadixArk/Qwen4-35B-A3B-NVFP4` on both, same `client.py` (md5 e7cd28de), speculation off on both.

| Arm | Image | Prefill 3789 tok, median tok/s (3 starts) | Decode 256 tok, median tok/s |
|---|---|---:|---:|
| imp v0.77.0 | `ghcr.io/kekzl/imp:latest` = 0.77.0 (log `IMP Server 0.77.0`, tree 0ab75e2b) | 27573.1 / 27615.2 / 27602.0 | 248.17 / 248.23 / 248.28 |
| imp v0.76.0 | `ghcr.io/kekzl/imp:0.76.0` | 23043.8 / 23006.7 | 248.24 / 248.15 |
| vLLM | `vllm/vllm-openai:qwen4` (0.1.dev26393+gf247de72b) | 23384.7 / 23426.1 / 23405.1 | 174.37 / 174.35 / 174.33 |

- Prefill = prompt tokens / time to the first streamed token, 1 cold + 3 warm requests per start (unique salt, no prefix-cache hit), median of the 3 warm.
- Decode = 256 tokens with `ignore_eos`, 3 requests, median.
- imp: `srv_arm.sh IMAGE TAG` (`speculative.ngram=false`, `speculative.mtp_k=0`, everything else default). vLLM: `vllm_arm.sh TAG` (recipe flags, NVFP4 KV, prefix caching, no speculation).
- Raw per-start output: `*.perf.txt` (`vram_used_mib` = whole card, desktop included).
