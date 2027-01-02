<!--
layer: L1
audience: operators
verified: 2026-12-05
commit: 83cc897b
-->

# Configuration reference

`imp.conf`, CLI flags (`imp-cli` and `imp-server`), `--json`, LoRA and the C API.

- Endpoints and request fields: [`API.md`](API.md).
- Deployment/env vars: [`DEPLOYMENT.md`](DEPLOYMENT.md).

## `imp.conf`

Sectioned TOML-subset config file (PR #72), replacing ~50 former `IMP_*` env vars. Source of truth: `src/runtime/config.h`; two files in the repo root, both gated by `tools/check_config_keys.py`:

- `imp.conf.example`: the start file, the keys most runs touch, each commented out at its default, so a copy changes nothing.
- `imp.conf.reference`: every bound key with its default and full comment.

**Loading precedence** (first non-empty wins): `--config <path>` CLI flag -> `$IMP_CONFIG` env var -> `./imp.conf` -> `~/.config/imp/imp.conf` -> embedded defaults.

**Per-run overrides** on top of the loaded config:

```bash
imp-cli --set kv_cache.dtype=fp8 --set runtime.cuda_graphs=never \
        --model X.gguf --prompt "..."
```

An unknown key in `imp.conf` is a warning (a config file may outlive the build that understood every key). **An unknown key in `--set` / `IMP_SET` is an error**, not a warning - a typo used to measure the default silently.

Keys most often touched, with defaults (`src/runtime/config.h`, `src/core/config/*.h`):

| key | default | effect |
|---|---|---|
| `runtime.max_seq_len` | `0` (auto) | KV context ceiling in tokens |
| `runtime.max_batch_size` | `0` (auto) | decode batch / KV+workspace sizing; auto takes at most 8, further requests wait |
| `runtime.think_answer_reserve` | `256` | tokens reserved for the answer after forced reasoning close |
| `runtime.think_max_tokens` | `32768` (`0`=no cap) | reasoning tokens before the engine injects `</think>`, whatever `max_tokens` is |
| `runtime.no_vision` | `false` | drop the checkpoint's Qwen3-VL tower at init: image and video parts answer 400, the tower's VRAM reservation goes to the expert cache (Qwen3.8-Flash-Next text-only) |
| `runtime.no_audio` | `false` | drop the checkpoint's Gemma-4 audio tower at init: `input_audio` parts answer 400, its weights and clip scratch stay off the card |
| `runtime.prefill_graph_prewarm` | `32` | prompts up to N tokens keep a prefill CUDA graph each, captured at startup (F16 KV): the first request of such a length replays instead of running eager. `0` = one shared runner |
| `runtime.prefill_snapshot_in_pass` | `true` | all-GDN hybrids take the prefix-cache snapshot inside the prefill forward (byte-equal state written at the boundary row) instead of splitting the prompt there (Mamba2/LFM2, KDA, looped keep the split): Qwen4-35B-A3B prefill +12 %; a resend from the snapshot is rounding-level apart from the first send and its greedy output may diverge after a few tokens, as on vLLM; `false` = split; with `gemm.f16_row_pin=on` the resend == first send token for token |
| `kv_cache.dtype` | `auto` | widest saving measured safe for the family; `auto`/`fp16`/`fp8`/`int8`/`int4`/`nvfp4`/`mxfp4`. Qwen3 dense GGUF resolves to FP16 (#2208); `fp8` restores the faster long-context decode |
| `kv_cache.growable` | `true` | pool grows at admission instead of committing the full plan at start |
| `kv_cache.growable_initial_pct` | `25` | % of the planned pool committed at startup when growable |
| `kv_cache.host_spill_mb` | `-1` | pinned host RAM (MiB) for prefix blocks the pool reclaims; a later prefix hit restores them by H2D instead of re-prefill. `-1` = auto: two thirds of the host RAM above the pin headroom (max(6 GiB, 10 %)), at most 16384, pinned in 64 MiB steps as blocks spill; `0` = off; needs prefix caching, refused with SWA layers; a spilled block carries its sparse key min/max pages; GDN hybrids restore through recurrent snapshot chains (Qwen3.8-27B-NVFP4, 8 chats x ~31k on an 8000-block pool, 16384: TTFT sum 213.1 -> 21.3 s); `/metrics` `imp_kv_host_spill_*` |
| `kv_cache.persist_dir` | `""` (off) | directory for the persistent prefix cache (roadmap row 126): engine teardown (shutdown, model swap, idle unload) writes the cached prefix blocks plus, on GDN/SSM hybrids, their recurrent snapshots to `<dir>/<model>-<path-hash>.impkv` (temp, fsync, rename, 0600); the next load of the same checkpoint restores them before `/health` is ready. Ignored (one INFO) on another checkpoint, KV layout, KV-changing key or imp binary; corrupt or truncated = WARN. Off for Inkling, MLA, SWA layers, FP8 KV unless `fp8_scale=checkpoint`; no save after a LoRA, control vector or SAE load |
| `kv_cache.persist_max_gb` | `8.0` (`0`=no cap) | cap on that file: newest snapshots with their KV chains first, then newest blocks; the restore reads the whole file at load |
| `vram.kv_fraction` (imp.conf `[vram]` section) | `1.0` | KV share of post-reserve VRAM |
| `vram.reserve_floor_pct` | `0` | free-VRAM headroom floor as % of total, clamped to [0, 50], never below the 4 % allocator headroom (`0` = that headroom alone) |
| `vram.library_reserve_cache` | `""` | file for the measured first-forward charge (empty = `$XDG_CACHE_HOME/imp/library_reserve`, else `~/.cache/imp/library_reserve`; `off` = disabled). A later start of the same model plans with it instead of the constant. In a container mount the path (the image runs as `imp`: `/home/imp/.cache/imp`) or point this key at a mounted file |
| `vram.library_reserve_mb` | `-1` (auto) | what the libraries (cuBLASLt, CUDA context growth) claim by the end of the first forward, charged before the KV pool is sized; -1 = the measurement cache, else the host default: 896 MiB on native Linux, 1536 MiB under WSL2/WDDM (`device_under_wddm`, `/proc/version`). Cold starts 2026-12-01, native: 23-87 MiB on 6 models without an MTP head, 248-404 MiB Qwen3.8-Flash-Next / Qwen3.8-27B / Inkling-2-Mini, 676-727 MiB Looped-Qwen3.8-27B (batch 19 / 20); WSL2 up to 1251 MiB (Inkling-2-Mini, 2026-11-24). A default above the measurement logs INFO and warmup re-sizes the KV pool to it (#2436); a pin above it, or any charge under it by more than max(charge / 5, 256 MiB), WARNs. Since #1109 the planner's reserve is floored at it |
| `rope.scaling` (imp.conf `[rope]` section) | `""` (off) | `yarn` \| `linear`, runtime RoPE-scaling override, mirrors the model's declared `rope_scaling` metadata |
| `rope.factor` | `1.0` | context-extension factor; raises the detected window to `factor x orig_ctx`, e.g. `4.0` stretches 32k -> 128k |
| `rope.orig_ctx` | `0` (auto) | native training context the factor applies to |
| `moe.expert_cache_budget_pct` | `0` (auto) | host-expert cache budget; only relevant when MoE experts don't fit, see [`PERF.md`](PERF.md) |
| `attention.sparse_topk_tokens` | `-1` (auto) | sparse decode token budget; auto = 4096 on qwen3, qwen3moe, qwen35, qwen36moe, nemotron_h_moe, llama, gpt_oss, else 0; `0` = off (#2405) |
| `attention.sparse_prefill_topk_tokens` | `-1` (auto) | auto = 8192 on qwen35, 16384 on qwen3 and qwen36moe, 24576 on qwen3moe and llama, else 0; `0` = off (#2406, #2529). Sparse prefill: past tokens a continuation chunk attends to (own chunk dense), one page selection per chunk (record: `archive/plans/2026-08-28-sparse-decode-attention.md`) |
| `attention.mla_absorb` | `true` | MLA models (Kimi-Linear, Ling-3.0, DeepSeek-V2, GLM-4.7-Flash): the KV pool keeps latent + RoPE key instead of per-head K/V, 7.9 KiB for 168 KiB per token on Kimi-Linear; needs f16 KV, latent 512 and RoPE key 64, else logged and off |
| `attention.apa_eps` | `0.01` | APA prefill (hd 128, causal, no window/softcap/sinks, not `runtime.deterministic`): FP4 pass 1, KV tiles whose share of the running row sum exceeds eps get an exact FP16 pass 2. `0` = off (FA2) |
| `attention.apa_min_kv` | `8192` | APA serves chunks with `kv_len >= apa_min_kv` and >= 256 rows; FA2 (RA2 when `ra2_prefill`) below. With `ra2_prefill`, 40960 is the measured split |
| `attention.apa_tile_cache` | `false` | per-layer FP4 tiles reused across prefill chunks of one request; T2 arena n_layers x 72*hd B per 64 tokens per kv head at max_seq_len (Llama-3.2-3B at 108k: 3.7 GiB) |
| `server.prefix_pin_budget_pct` | `25` | share of the KV pool (0-100) that `cache_control` / `cache_prompt` pins and `session_id` pins may hold together; over budget the oldest pin is released; `0` = no pins of either kind (StreamingLLM sink blocks stay pinned) |
| `server.session_ttl_s` | `600` | a `session_id` prefix pin is released after this many idle seconds; `0` = only `POST /v1/sessions/{id}/close`, the pin budget or a full pool release it ([API_FEATURES.md](API_FEATURES.md#agent-sessions-session_id)) |
| `server.model_swap` | `true` | a request naming another model in the directory swaps to it |
| `server.model_swap_drain_ms` | `60000` | drain budget for in-flight requests during a swap/suspend/shutdown |
| `server.otlp_endpoint` | `""` (off) | OTLP/HTTP traces URL |
| `server.otlp_service_name` | `imp-server` | OpenTelemetry service name |
| `warm_cache.enabled` | `true` | persist transformed weight uploads across restarts |
| `warm_cache.dir` | `""` (`$XDG_CACHE_HOME/imp/warm` or `~/.cache/imp/warm`) | warm weight cache directory |
| `suspend.device_reset` | `true` | `cudaDeviceReset()` on `/admin/suspend` so the process reads ~0 MiB |
| `suspend.host_ram_headroom_mb` | `2048` | host RAM the suspend snapshot must leave free |

RoPE example, serving past the model's native window:

```bash
imp-server --model model.gguf --set rope.scaling=yarn --set rope.factor=4
```

Refused (logged) for LongRoPE/llama3 per-dimension frequency tables, MLA (mscale entanglement) and NoPE models. Quality past the native window is the checkpoint's own YaRN extrapolation quality.

## CLI - `imp-cli`

Format auto-detection: a directory with `model.safetensors`/`model.safetensors.index.json` loads as SafeTensors; everything else loads as GGUF.

| flag | default | notes |
|---|---|---|
| `--model <path>` | required | GGUF file, SafeTensors directory, HF repo id (cache only), or `hf://<org>/<repo>[:<file>.gguf]` (downloads, see [Fetching from Hugging Face](#fetching-from-hugging-face)) |
| `--revision <rev>` | `main` | HF revision when `--model` is a hub repo id or `hf://` |
| `--mmproj <path>` | - | vision encoder GGUF (Gemma-3/4; Qwen3-VL carries its tower in the checkpoint) |
| `--image <path>` | - | repeatable (Qwen3-VL: several images) |
| `--gpu-layers <n>` | `-1` (all) | layers on GPU |
| `--config <path>`, `--set sec.key=val` | - | see `imp.conf` above |
| `--json` | off | one JSON document on stdout, human lines on stderr - see `--json` below |
| `--prompt <text>` / `--prompt-file <path>` | - | mutually exclusive; `--prompt-file` reads the whole file verbatim (argv is capped at ~128 KiB, ~32k tokens) |
| `--max-tokens <n>` | the context end (`--bench`: `8192` decode tokens) | max tokens to generate; `imp-server` defaults to each request's remaining context the same way |
| `--max-seq-len <n>` / `--min-kv-tokens <n>` | auto | KV context ceiling / floor in tokens |
| `--vram-budget <mb>` | `0` (uncapped) | hard per-process VRAM cap, see below |
| `--interactive` | off | interactive chat; refuses `--json` (a token stream is not one document) |
| `--stop <str>` | - | repeatable, up to 16 (more warn and are dropped); matched on the visible text, the stop string is not printed |
| `--chat-template <t>` | `auto` | `auto\|none\|chatml\|llama2\|llama3\|nemotron\|gemma\|deepseek_r1\|phi`; an unknown name exits 1 |
| `--temperature <f>` / `--top-p <f>` / `--top-k <n>` | model default | `generation_config.json`, else the arch preset (`src/model/model.cpp:220 0.6f, 0.95f, 20` on qwen3); `imp-server` resolves the same (#2462) |
| `--min-p <f>` / `--typical-p <f>` | `0.0` (off) / `1.0` (off) | |
| `--repeat-penalty <f>` / `--repeat-last-n <n>` | `1.0` (off) / `0` (all) | |
| `--frequency-penalty <f>` / `--presence-penalty <f>` | `0.0` / `0.0` | |
| `--seed <n>` | `-1` (random) | |
| `--dry-multiplier <f>` / `--dry-base <f>` / `--dry-allowed-length <n>` / `--dry-penalty-last-n <n>` | `0.0` (off) / `1.75` / `2` / `0` (all) | DRY n-gram penalty |
| `--mirostat <n>` / `--mirostat-tau <f>` / `--mirostat-eta <f>` | `0` (off, `2`=v2) / `5.0` / `0.1` | |
| `--kv-fp8` / `--kv-fp16` / `--kv-int8` / `--kv-int4` / `--kv-nvfp4` / `--kv-mxfp4` | FP16 since PR #51 | opt-in KV cache dtype; FP8 is not safe on every model (Mistral-Small-3.1 Q6_K, DeepSeek-R1, Qwen3.5-GDN Q8_0, Gemma-4 all hit a stride bug) |
| `--prefill-fp8` / `--no-fp8-prefill` | auto | FP8 E4M3 weight cache for ~2x prefill throughput / disable it (pair with `--kv-fp16 --no-nvfp4` for a full-FP16 path) |
| `--prefill-chunk-size <n>` | `0` (per-arch) | max tokens per prefill chunk |
| `--decode-nvfp4` / `--decode-nvfp4-only` / `--no-nvfp4` | auto | mode 1 additive (FP8 prefill + NVFP4 decode) / mode 2 replacement (NVFP4-only) / disable NVFP4 auto-detection |
| `--dual-path-quant` | off | FP8 attention + NVFP4 FFN |
| `--ssm-fp16` | off | FP16 SSM `h_state` (saves ~50% SSM VRAM) |
| `--no-cuda-graphs` | off | disable CUDA Graph capture for decode |
| `--prefix-caching` | off | reuse KV blocks for shared token prefixes (CLI engine) |
| `--mtp-spec-decode <k>` | off | MTP drafting, chain length k (checkpoint needs a native MTP head) |
| `--streaming-kv` / `--no-streaming-kv-auto` | off / off | enable StreamingLLM (sinks + window) / disable its auto-enable at >90% KV full |
| `--stream-sinks <n>` / `--stream-window <n>` | `4` / model's `sliding_window` | |
| `--token-trace` | off | `[tok=ID 'piece']` marker on stderr for every generated token, not just the first ten |
| `--bench` / `--bench-pp <n>` / `--bench-reps <n>` | off / `512` / `3` | synthetic benchmark mode (pp + tg tok/s) |
| `--bench-prompt-file <path>` | unset (prompt = token ids 0..pp-1) | `--bench` prompt from a text file, repeated or cut to `--bench-pp`; pins `speculative.ngram=false`. Flash-Next-NVFP4, 3 processes each: expert cache hit rate 88.6-98.7 % synthetic, 82.7-84.7 % text |
| `--bench-teacher-force` | off | with `--bench-prompt-file`: tg decode inputs are the file tokens after the prompt (`imp_set_forced_decode`), the run fails unless all tg inputs were forced; decodes per step (no pipeline, graph loop or speculation) |
| `--perplexity <file>` / `--calibrate <out>` | - | teacher-forced perplexity over a text file (deterministic eval harness, PR #481); `--calibrate` also writes activation-calibration stats (input for `imp-quantize --calib`) |
| `--perplexity-decode <n>` | off | with `--perplexity`: prefill the first n tokens, score every later token on the per-step decode route (`imp_set_forced_decode` + `imp_forced_decode_nll`); same rows as `--perplexity --set diagnostics.ppl_first=<n>` on the prefill route; the run fails unless every step was forced and scored |

KV-cache VRAM reservation: `--max-seq-len`/`--min-kv-tokens` control it; auto targets ~60% of free VRAM for KV, sized for the actual KV dtype after model-specific overrides (Gemma-4 keeps FP8 KV: `src/runtime/init/init_resolver.cpp:616 FP8 KV is safe on Gemma-4`). `--min-kv-tokens` overrides the defensive 80% cap, trading FP16 weight-cache capacity for more context - e.g. for a long-context prompt: `--min-kv-tokens 14000 --prompt "$(cat long.txt)"`.

`--vram-budget <mb>` (also `[runtime] vram_budget_mb`) hard-caps this process's VRAM: every sizing decision (weight caches, KV clamp, expert offload, workspaces, upload gates) sees a virtual GPU of that size, so multiple `imp-server` processes can share one card.

- The cap binds but is not exact: the CUDA primary context (~1.7 GiB on the reference host) and ~1.8 GiB of dequant scratch/SfAtom scale buffers/pinned staging sit outside the sizing gates.
- Measured on Qwen3-8B-Q8_0: `--vram-budget 16000` peaks at 19468 MiB, leave ~3.5 GiB of headroom between the sum of budgets and the card.
- The VRAM audit table printed at init and shutdown shows the peak against the cap and marks `[OVER BUDGET]`.
- A budget too small for one `max_seq_len` sequence is refused at init, naming the blocks available, needed and the MiB to add.

## `--json` - machine-readable output

One JSON document on stdout, every human line on stderr (#1583). Works on `imp-cli --bench`, `--perplexity`, `--prompt`, and `imp-bench`; `--interactive` refuses it.

```bash
$ imp-cli --model "$MODEL" --bench --bench-pp 128 --bench-reps 1 --max-tokens 16 --json 2>/dev/null
{"mode":"bench","model":"...","prefill_tps":5502.57,"decode_tps":438.59,"pp_tokens":128,
 "pp_ms":23.26,"tg_tokens":16,"tg_ms":36.48,"reps":1,"peak_vram_mib":11188}

$ imp-bench gemm --json 2>/dev/null
{"mode":"bench-suite","requested":1,"run":1,"wall_s":3.40,
 "benchmarks":[{"name":"gemm","measured":true,"seconds":3.399}]}
```

| mode | keys |
|---|---|
| `bench` | `prefill_tps`, `decode_tps`, `pp_tokens`, `pp_ms`, `tg_tokens`, `tg_ms`, `reps`, `peak_vram_mib` |
| `perplexity` | `perplexity`, `tokens`, `corpus`, `calibration` (when `--calibrate <out>`) |
| `generate` | `text`, `prompt_tokens`, `completion_tokens`, `prefill_tps`, `decode_tps`, `prefill_ms`, `decode_ms`, `total_ms` |
| `bench-suite` | `requested`, `run`, `wall_s`, `benchmarks[].{name,measured,seconds}` |

`text` is what stdout would have shown, not `decode(output_ids)`: hidden stop/think markers stay hidden. `imp-bench` reports per-benchmark timings, not tables; machine-readable throughput comes from `imp-cli --bench --json` (what `scripts/gen_perf_baseline.sh` reads).

## Fetching from Hugging Face

`--model hf://<org>/<repo>[:<file>.gguf]` (`imp-server` and `imp-cli`) downloads with libcurl inside the container, then loads from disk. The host needs no Python and no HF tooling.

| item | behaviour |
|---|---|
| target | HF cache layout under `HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`; the image sets `HF_HOME=/models/huggingface`, so files land in the mounted `/models` |
| selection | `:<file>` picks one `.gguf`; without it: the repo's only `.gguf`, else exit 1 with the list; a repo without `.gguf` takes top-level `*.safetensors`, `*.json`, `*.jinja`, `tokenizer.model`, `tiktoken.model`, `merges.txt`, `vocab.txt`, plus `tokenizer-compat/` (tokenizer, chat template) and `1_Pooling/config.json` |
| auth | `HF_TOKEN` sent as `Authorization: Bearer`; a gated repo without it fails before any byte is written |
| integrity | `<file>.part`, resumed with `Range` (3 retries per start, and again on the next start), LFS files checked against the sha256 from `/api/models/<repo>?blobs=true`; a mismatch deletes the part |
| second start | `refs/<rev>` plus the file present: `hf-fetch: cache hit ... no download`, no network request; delete `refs/<rev>` to pick up a newer commit |
| endpoint | `HF_ENDPOINT` (default `https://huggingface.co`), a mirror such as `https://hf-mirror.com` included; redirects are followed |
| permissions | the image user is uid 1001; a host bind mount owned by another uid needs `docker run --user $(id -u):$(id -g)` |

```bash
docker run --gpus all --user "$(id -u):$(id -g)" -v ~/models:/models -e HF_TOKEN \
  -p 127.0.0.1:8080:8080 ghcr.io/kekzl/imp:latest --model hf://Qwen/Qwen3-0.6B-GGUF
```

## Server flags (`imp-server` only, not on `imp-cli`)

Both GGUF and SafeTensors accepted; `--model` is optional (model-less start, first request naming a model under `--models-dir` loads it; unresolved names get 503). Per-request caps (`--max-n`, `--max-batch-items`, `--max-logit-bias`, `--max-images-per-request`, HTTP timeouts) and auth flags: [`DEPLOYMENT.md`](DEPLOYMENT.md#auth-and-exposure).

| flag | default | effect |
|---|---|---|
| `--host <addr>` / `--port <n>` | `127.0.0.1` / `8080` | listen address/port |
| `--max-batch <n>` | `0` (auto) | decode batch / KV+workspace sizing; auto takes at most 8, further requests wait |
| `--models-dir <path>` | - | directory to scan for `.gguf` models (auto-load on select) |
| `--lora NAME=PATH` | - | load a PEFT LoRA adapter, repeatable - see LoRA below |
| `--control-vector NAME=PATH` | - | load a control vector GGUF, repeatable - see [`API_CONTROL.md`](API_CONTROL.md#steering-with-a-control-vector) |
| `--sae DIR` | - | load a Gemma Scope 2 SAE dir for the model, see [`API_CONTROL.md`](API_CONTROL.md#reading-and-clamping-sae-features) |
| `--api-key <key>` | - | require `Authorization: Bearer <key>` |
| `--api-key-file <path>` | - | the key from a file (trailing whitespace dropped); `IMP_API_KEY` in the environment is the third source. Precedence `--api-key` > file > env; only the flag shows in `ps` |
| `--cors-origins <list>` | - (no CORS headers) | comma list of browser origins answered with `Access-Control-Allow-Origin` on an exact match (+ `Vary: Origin`); `*` = any origin. See [`DEPLOYMENT.md`](DEPLOYMENT.md#auth-and-exposure) |
| `--max-concurrent <n>` | `64` (`0`=unlimited) | max simultaneous requests |
| `--rate-limit <n>` | `0` (unlimited) | max requests/min per IP |
| `--log-requests <path>` | off | append per-request JSONL with prompt + response content + timing; a new file is created 0600, an existing one keeps its mode |
| `--responses-store-ttl <s>` | `3600` (`0`=store off) | lifetime of a `store: true` response, see [API_FEATURES.md](API_FEATURES.md#responses-store) |
| `--responses-store-max-entries <n>` | `1000` (`0`=store off) | Responses store entry cap, LRU eviction |
| `--responses-store-max-mib <n>` | `256` (`0`=store off) | Responses store byte cap, LRU eviction |
| `--reasoning-format <f>` | `deepseek` | `deepseek` or `none` - controls `<think>` channel handling |
| `--think-budget <f>` | `0.5` (`0`=off) | fraction of `max_tokens` a reasoning model may spend thinking; force-closed at `max_tokens - max(reserve, max_tokens/4)`, paired with `runtime.think_answer_reserve` |
| `--request-timeout <s>` | `1800` (`0`=unlimited) | per-request timeout, queue wait included |
| `--max-input-tokens <n>` | `0` (unlimited) | reject longer prompts with 400; also gates `/tokenize`, `/detokenize`, `/v1/messages/count_tokens`, `/v1/embeddings`, `/v1/rerank` (query + document) |
| `--max-queued-tokens <n>` | `0` (off) | 429 + `Retry-After: 1` when queued prompt tokens (admitted, not yet past prefill) + this prompt exceed `n`; server flag only, no `imp.conf` key, like `--max-concurrent`. See [API_FEATURES.md](API_FEATURES.md#admission-by-queued-prompt-tokens) |
| `--prefix-cache <path>` | off | persist the prefix cache across restarts in this one file (`kv_cache.persist_dir` names one file per model instead) |

`--vram-budget` (above) lets several `imp-server` processes share one card:

```bash
imp-server --model Qwen3-4B-Instruct-2507-Q8_0.gguf --port 8080 --vram-budget 9000 &
imp-server --model Llama-3.2-3B-Instruct-Q8_0.gguf  --port 8081 --vram-budget 8000 &
```

```bash
MODEL=$(curl -s http://localhost:8080/v1/models | jq -r '.data[0].id')
curl -s http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"max_tokens\":64}"
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8080/v1", api_key="none")
model = client.models.list().data[0].id
for chunk in client.chat.completions.create(
    model=model, messages=[{"role": "user", "content": "Hi"}],
    stream=True, max_tokens=64
):
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

## LoRA adapters (hot-swap)

PEFT adapters apply as runtime low-rank deltas on the activation path (no weight patching), so they compose with every quant tier. Load at startup, select per request:

```bash
imp-server --model base.gguf --lora style=/adapters/style --lora med=/adapters/med
```

```jsonc
{ "model": "base.gguf", "lora": "style", "messages": [...] }
// "lora" absent or "" = base model; unknown names -> 400.
```

Default (`server.lora_batch_adapters = 1`): one adapter is active at a time: a request naming a different one waits for in-flight requests, then the worker switches (decode graphs re-capture, ~100 ms); it is never batched with them.

`--set server.lora_batch_adapters=N` (N > 1, max 64; roadmap row 129, GPU unmeasured):

- Up to N loaded adapters share one batch; each row reads its own adapter through one gathered kernel pair per projection.
- A load past N is refused.
- Once an adapter is loaded, every forward (base requests included) skips the fast paths that exclude LoRA.
- Not for Inkling-2-Mini or Looped models.
- Acceptance run: `tools/analysis/multi_lora_bench.sh`.

- The prefix cache is keyed by adapter.
- v1 scope: per-layer `q/k/v/o/gate/up/down_proj` adapters on standard pre-norm archs.
- Inkling-2-Mini: `attn.wq_du`, `wk_dv`, `wv_dv`, `wo_ud` (its q/k/v/o, every loop pass); an adapter with any other lora tensor fails to load.
- Sandwich-norm o/down (Gemma) and MoE-expert targets are declined with a log.
- C API: `imp_lora_load()` / `imp_lora_set()`.

## C API

Source build only: `cmake --install` stages `libimp.a` and `include/imp/` headers. The prebuilt `ghcr.io/kekzl/imp` runtime image ships only the `imp-server`/`imp-cli`/`imp-bench` binaries (copy the static lib and headers out of the Docker `builder` stage if needed).

```c
#include <imp/imp.h>

ImpModel model;
imp_model_load("model.gguf", IMP_FORMAT_GGUF, &model);

ImpConfig cfg = imp_config_default();
ImpContext ctx;
imp_context_create(model, &cfg, &ctx);

ImpGenerateParams params = imp_generate_params_default();
params.max_tokens = 128;

char output[4096];
size_t output_len;
imp_generate(ctx, "The capital of France is", &params,
             output, sizeof(output), &output_len);
printf("%.*s\n", (int)output_len, output);

imp_context_free(ctx);
imp_model_free(model);
```

`params == NULL` runs with `cfg.temperature`, `top_p`, `top_k` and `max_tokens`; passed params win as a whole.

Token-level control: `imp_prefill` / `imp_decode_step`. Vision: `imp_set_image` (NULL clears it), `imp_add_image` for further pictures on the Qwen3-VL tower.

## Project structure

```
imp/
├── include/imp/       Public C API (imp.h, config.h, types.h, error.h)
├── src/
│   ├── core/           Tensor, Buffer, Allocator, Logging, Threading
│   ├── compute/        CUDA kernels (GEMM, attention, RoPE, LayerNorm, sampling, MoE)
│   ├── memory/         Driver backend, tier allocators, capacity planner, KV cache, SSM state
│   ├── model/          Model loading (GGUF + SafeTensors), tokenizer, weight upload
│   ├── quant/          FP8, NVFP4, INT4/INT8 dequant, quantised GEMM
│   ├── exec/           GraphExecutor (hardcoded transformer forward pass)
│   ├── runtime/        Engine, Scheduler, CUDA Graphs, PDL, RuntimeConfig
│   ├── vision/         SigLIP + Qwen3-VL encoders, preprocessing, mmproj loader
│   └── api/            C API implementation
├── tools/
│   ├── imp-cli/        CLI (interactive + single-prompt + benchmark)
│   ├── imp-server/     OpenAI + Anthropic-compatible HTTP server
│   └── imp-bench/      Standalone benchmarks
├── tests/              Google Test suite, 8 module binaries
└── third_party/stb/    stb_image (PNG decode for vision; JPEG uses libjpeg-turbo)
```
