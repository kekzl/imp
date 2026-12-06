# Qwen4-35B-A3B under concurrent load: imp vs vLLM, RTX 5090 32 GB, 2026-12-06

Roadmap row 135. Quiet host (1-min load 0.90-2.14), one RTX 5090 32 GB, checkpoint `RadixArk/Qwen4-35B-A3B-NVFP4` on both, speculation off on both, `ignore_eos`.

| Arm | Image |
|---|---|
| imp branch | `imp:r135-branch` (sha256 79d1a633), main e6d42c0e + the PLE device n-gram gather |
| imp main | `imp:r135-main-e6d42c0e` (sha256 ae2be78a) |
| vLLM | `vllm/vllm-openai:qwen4` (sha256 63a160da), recipe flags, NVFP4 KV, prefix caching, `--max-num-seqs N` |

Aggregate tok/s = completion tokens / wave wall, median over waves; two trials per arm, order rotated (`run.sh`, md5 ecbd3107; client `tools/analysis/conc_client.py`, md5 e564b76d).

| streams | prompt | imp branch | imp main | vLLM | branch / vLLM |
|---|---|---|---|---|---:|
| 8 | ~37 tok, 300 out | 940.5 / 938.4 | 930.7 / 931.6 | 920.2 / 920.3 | 1.02 |
| 8 | 16000 tok, 256 out | 301.2 / 299.4 | 295.1 / 297.1 | 295.5 / 295.3 | 1.01 |
| 32 | ~37 tok, 300 out | 1824.0 / 1823.4 | 1698.3 / 1731.9 | 1543.4 / 1559.1 | 1.17 |
| 32 | 16000 tok, 256 out | 305.0 / 304.3 | 305.4 / 310.6 | 301.6 / 301.0 | 1.01 |

- An earlier @8 short reading of 694.8 (imp) vs 846.4 (vLLM) ran beside a foreign CPU job (load 22-30); on the quiet host main already leads.
- The branch's server log: `ngram table: 19.1 GiB mapped pinned copy for device gathers in 2.6-17.3 s`, then `decode-pipeline: first eligible batch n=8 -> ENTERED`; main logs `decode-pipeline: not entering ... ple=1`.
- Raw per-wave lines: `run.log`.
