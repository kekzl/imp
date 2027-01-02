<!--
layer: L1
audience: operators
verified: 2026-12-05
commit: 83cc897b
-->

# Deployment

Running imp as a service. [`LIMITATIONS.md`](LIMITATIONS.md) first: several
entries there are deployment decisions - one GPU holds one model, nothing is covered by an SLO.

## Compose

```yaml
services:
  imp:
    image: ghcr.io/kekzl/imp:latest
    command: ["--model", "/models/your-model.gguf", "--api-key", "${IMP_API_KEY}"]
    ports: ["127.0.0.1:8080:8080"]   # widen only together with --api-key
    volumes:
      - ./models:/models
      - imp-cache:/home/imp/.cache/imp
    deploy:
      resources:
        reservations:
          devices: [{driver: nvidia, count: all, capabilities: [gpu]}]
volumes:
  imp-cache:
```

The cache volume is not optional in a service context: without it every restart re-transforms the weights into `<model-name>-<hash>.impwcache` under `~/.cache/imp/warm` (`[warm_cache] dir` to override) again.

- Must be writable by the container user; a fresh volume owned by root silently disables the warm weight cache (on by default, `[warm_cache] enabled = false` to opt out) and the library-reserve measurement.
- Raw quant payloads are never duplicated: near-zero size for raw-served GGUF/NVFP4-prequant, ~model-size for BF16-dense.
- A stale cache (changed model file) is detected and ignored.
- Second start on Qwen3-14B-NVFP4: 7.9 s cold, 2.1 s warm.
- It also keeps the measured library reserve (v0.60.0: 16-107 MiB per model, Qwen3.8-Flash-Next ~1 GiB). Without it the plan starts from a 1536 MiB constant; warmup then re-sizes the KV pool to its own measurement (#2436), so a cold start ends at the same KV blocks (Qwen3.8-27B 4950, Flash-Next 2025). Weight caches and auto `max_batch_size` / `max_seq_len` are still resolved under the constant.
  [PROV: commit=cc0936bb date=2026-10-31 hw=RTX5090 model=12 SafeTensors models + Qwen3.8-27B/Flash-Next servers quant=NVFP4/FP8/FP16 cuda=13.4.3 path=library-reserve cmd=`imp-cli --bench` cold `--rm` + `tools/analysis/launch_server_bench.sh` without CACHE_VOL n=1 per model note=ghcr 0.60.0 (3900) and this tree (1536) end at the same KV blocks]

The repo ships two compose files, both project `imp`:

| File | Services | Command |
|---|---|---|
| `docker-compose.yml` | `imp-server` (`IMP_MODEL`, `IMP_SET`, ... from `.env`) | `docker compose up -d` |
| `docker-compose.full.yml` | includes the above + Open WebUI :3000, Prometheus :9090, Grafana :3002 | `docker compose -f docker-compose.full.yml up -d` |

Stop the full stack with the same `-f`: a bare `docker compose down` only knows `imp-server`.

## Verify the image

Release images (from the first release after #2428) carry a keyless cosign signature, an SPDX SBOM and `mode=max` SLSA provenance.

```sh
cosign verify ghcr.io/kekzl/imp:<version> \
  --certificate-identity-regexp '^https://github\.com/kekzl/imp/\.github/workflows/release-docker\.yml@refs/tags/v' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
docker buildx imagetools inspect ghcr.io/kekzl/imp:<version> --format '{{ json .SBOM }}'        # SPDX SBOM
docker buildx imagetools inspect ghcr.io/kekzl/imp:<version> --format '{{ json .Provenance }}'  # SLSA provenance
```

Exit 0 from `cosign verify` = built by `release-docker.yml` from a `v*` tag of this repo. Pin the digest it prints (`ghcr.io/kekzl/imp@sha256:...`) in production.

## Without Docker

Releases attach `imp-<version>-linux-x86_64.tar.gz` (+ `.sha256`, `.sigstore.json`): `imp-server`, `imp-cli`, `imp-quantize`, `imp-bench` with cudart, cuBLAS, glibc and its loader bundled. The host needs only the NVIDIA driver.

```sh
tar -xzf imp-<version>-linux-x86_64.tar.gz
imp-<version>-linux-x86_64/bin/imp-server --model ~/models/<model> --port 8080
cosign verify-blob imp-<version>-linux-x86_64.tar.gz --bundle imp-<version>-linux-x86_64.tar.gz.sigstore.json \
  --certificate-identity-regexp '^https://github\.com/kekzl/imp/\.github/workflows/release-docker\.yml@refs/tags/v' \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com
```

- `bin/` holds launchers that start `libexec/` with the bundled loader (`scripts/bundle_release.sh`); only `libcuda.so.1` comes from the host.
- Size: 426 MB packed (v0.59.2 tree, 42 libraries; cuBLASLt 546 MB unpacked, no cuBLAS / cuSOLVER).
- Tested: `debian:12` (glibc 2.36) and `ubuntu:22.04` resolve every library from `lib/`; `debian:12 --gpus all` serves Llama-3.2-3B Q8_0 greedy byte-identical to `imp:test` (713 bytes).
- Build it locally: `make bundle` writes `dist/`.

## Configuration

Three layers, later wins: `imp.conf` → `--config <file>` → `--set key=value`.

```bash
--set runtime.max_seq_len=32768 --set kv_cache.dtype=fp8
```

**A `--set` key that does not exist is an error, not a warning.** Deliberate:
a typo used to measure the default silently. An unknown key in `imp.conf`
stays a warning, because a config file may outlive the build that understood
every key in it.

Every key, with defaults: `src/runtime/config.h` is the source of truth; [`CONFIG.md`](CONFIG.md#impconf) is the readable version.

### From a container

The image entrypoint turns `IMP_*` environment variables into flags, so a
compose file needs no `command:`. Two of them reach the whole surface above:

| variable | becomes |
|---|---|
| `IMP_CONFIG` | `--config <path>` |
| `IMP_SET` | one `--set` per whitespace- or newline-separated `key=value` |

```yaml
environment:
  - IMP_MODEL=/models/your-model.gguf
  - IMP_SET=attention.sparse_topk_tokens=8192 kv_cache.growable=true
```

A value containing a space cannot be written in `IMP_SET`; pass that one in
`command:` instead.

The rest - `IMP_MODEL`, `IMP_HOST`, `IMP_PORT`, `IMP_API_KEY`,
`IMP_TRUSTED_PROXY`, `IMP_MODELS_DIR`, `IMP_MAX_TOKENS`, `IMP_GPU_LAYERS`,
`IMP_DEVICE`, `IMP_CHAT_TEMPLATE`, `IMP_MMPROJ`, `IMP_PREFILL_CHUNK_SIZE`,
`IMP_THINK_BUDGET`, `IMP_KV_FP8`, `IMP_KV_INT8`, `IMP_DECODE_NVFP4`,
`IMP_DECODE_NVFP4_ONLY`, `IMP_NO_NVFP4`, `IMP_NO_CUDA_GRAPHS`, `IMP_SSM_FP16`
- is one hand-written name per setting, and that list is frozen. Anything added
since arrives through `IMP_SET`.

**A pin can invert without being edited.** `IMP_KV_FP8=1` saves KV memory on
most families and costs it on one, because `auto` resolves NVFP4 where that
has been measured safe and FP8 is the wider type there - the engine says so at
startup ([`archive/plans/2026-08-29-qwen38-long-context-posture.md`](archive/plans/2026-08-29-qwen38-long-context-posture.md)).
The legacy KV names also outrank a `kv_cache.dtype` from `IMP_SET` in either
order - `--kv-fp8` sets the dtype directly - so the entrypoint warns when both are set.

The settings that most often need changing in a deployment:

| key | why you would touch it |
|---|---|
| `runtime.max_seq_len` | context ceiling. Auto-caps at 256K on Qwen3 / Qwen3-MoE / Qwen3.5-3.8 / Nemotron-H / Muse Glimmer / Flash-Next, 128K elsewhere, VRAM- and model-bounded, then clamped to what the KV pool reaches once init is done |
| `kv_cache.dtype` | `auto` takes the widest saving measured safe for the family - the model author's FP8 hint, or NVFP4. An explicit `fp8` is not always a saving: where the default is NVFP4, FP8 is the wider type |
| `runtime.max_batch_size` | 0 = auto from post-load headroom, lowered until the KV pool holds one `max_seq_len` sequence. A model with per-slot SSM/GDN state on a lazy pool plans 8 slots and serves the rest as flex slots from VRAM the KV pool has not grown into ([`MEMORY.md`](internals/MEMORY.md)); the window KV of a sliding-window model on a growable pool works the same way. Pin it for any A/B measurement |
| `server.model_swap` | default on: a request naming another model in the directory swaps to it |
| `moe.expert_cache_budget_pct` | only relevant when MoE experts do not fit; see [`PERF.md`](PERF.md) |

## Exit codes

The binaries return the C API's error taxonomy rather than a bare 1 (#1585):
a supervisor can tell a bad argument from a full GPU without parsing prose.

| code | meaning | retry? |
|---|---|---|
| 0 | success | |
| 1 | invalid argument, including a usage error | no, fix the call |
| 2 | out of memory (host) | maybe, with less concurrency |
| 3 | CUDA error | no |
| 4 | file not found | no |
| 5 | invalid model | no |
| 6 | unsupported | no |
| 7 | internal error | worth one retry |
| 8 | cancelled | n/a |
| 9 | capacity: the KV pool cannot fit this prompt | yes, shorter prompt or more VRAM |

Codes above 9 are unused; `imp-quantize` returns 1 for usage errors (was 2), same as every other invalid argument. `imp-cli`: a one-shot decode that ends in a refusal, cancel or engine error, and a `--bench` with any failed rep, exit with that code and emit no `--json` document; a run without a prompt exits 1 before the model load.

## Auth and exposure

```bash
--api-key-file /run/secrets/imp_key  # bearer auth on the inference endpoints (or IMP_API_KEY in the env)
--metrics-require-auth        # fold /metrics behind the same key
--trusted-proxy 10.0.0.5      # believe X-Forwarded-For from these peers only
--cors-origins https://a.example  # browser origins allowed cross-origin (default: none)
--allowed-hosts imp.example   # Host names accepted besides loopback and the bind address
--lora-dir /models/loras      # the only tree POST /admin/lora/load reads
```

**No default credential.** Without `--api-key` every endpoint is open to whoever can reach the port: the shipped compose file publishes on `127.0.0.1`; widening it is a two-part change, `IMP_BIND` plus `IMP_API_KEY` together (#1619).

- `docker-compose.full.yml` binds Open WebUI, Prometheus and Grafana to the same `IMP_BIND`; widening it there also takes `WEBUI_AUTH=true` and a `GRAFANA_PASSWORD` (defaults: no login, `admin/admin` plus anonymous viewer).
- `tests/test_compose_bind.sh` fails on a published port without a `127.0.0.1` default.
- Key off argv: `--api-key <key>` shows in `ps` and `/proc/<pid>/cmdline` to every local user; `--api-key-file <path>` (trailing whitespace dropped) and `IMP_API_KEY` in the environment (owner-only `/proc/<pid>/environ`) do not. Precedence `--api-key` > `--api-key-file` > `IMP_API_KEY`; the container entrypoint puts no key on argv.
- Model swap is an operator trust decision: with `server.model_swap` (default on) any client past `--api-key` that names another `--models-dir` entry drains every other request (up to `server.model_swap_drain_ms`, 60000) and swaps; two clients alternating names thrash load and unload. Clients that must not evict each other: `--set server.model_swap=false`, or a models directory holding only the served model.

**A web page cannot drive the server.** Every request passes these checks in order, the shape of Ollama's `allowedHostsMiddleware` plus its origin list (vLLM and llama.cpp server check neither Host nor Origin):

| check | refused | default |
|---|---|---|
| `Host` header | 403 unless empty, a loopback name (`localhost`, `*.localhost`, `127.0.0.0/8`, `::1`), the `--host` address, or in `--allowed-hosts` (`*` = any) | `--host` loopback: loopback names only (DNS rebinding); any other bind: every Host |
| `Origin` on POST/PUT/DELETE/PATCH | 403 unless same-origin (`Origin` authority = `Host`) or listed in `--cors-origins` | no `Origin` (curl, SDKs, Open WebUI's backend) passes |
| `Content-Type` on `/admin/*` | 415 unless `application/json` or absent | `curl -d` sends a form type: add `-H 'Content-Type: application/json'` |
| `--api-key` | 401, before `--rate-limit` and `--max-concurrent`: a wrong key takes no rate budget or in-flight slot | off |

Behind a proxy that rewrites `Host` (the nginx example below), the built-in web UI's POSTs carry the public origin: list it in `--cors-origins`. A proxy that forwards the public `Host` (`proxy_set_header Host $host`) needs that name in `--allowed-hosts` on a loopback bind.

**Runtime LoRA loads stay in one directory:** `POST /admin/lora/load` resolves `path` (relative = under the directory) inside `--lora-dir`, default the models directory, and answers 400 `lora_path_refused` otherwise; with neither set it refuses every path. The loader checks the safetensors header (per-layer `lora_A`/`lora_B` keys, declared bytes inside the file) before it reads any payload, then reads only those tensors.

**`--trusted-proxy` makes rate limiting work behind a proxy.** Without it `X-Forwarded-For` is ignored and every request from the proxy shares one bucket; with it the header is believed from those peers only - believing it from anyone else would let a client vary the header and bypass the limit (#1614); the key is the right-most `X-Forwarded-For` hop not itself a listed proxy (hops left of it are client-written), and the nginx front below appends `$remote_addr` on the same host, so pair it with `--trusted-proxy 127.0.0.1`.

Per-request work is capped independently of the rate limit (one request can ask for many units of it):

| flag | default | bounds |
|---|---|---|
| `--max-n` | 4 | `n` completions per chat request |
| `--max-batch-items` | 512 | rerank `documents`, embeddings `input` |
| `--max-logit-bias` | 1024 | `logit_bias` entries |
| `--max-images-per-request` | 8 | `image_url` parts; each is decoded at full resolution on a worker, a side is capped at 16384 px in the decoder. Also caps `video` parts |
| `--max-video-frames-per-request` | 768 | `video` frames over all parts, counted before the first frame is read or fetched |
| `--http-read-timeout` | 60 s | socket read |
| `--http-write-timeout` | 600 s | socket write, must outlast a stream |
| `--http-keep-alive-max` | 100 | requests per connection |

**CORS is off by default** (#2402): no `Access-Control-Allow-*` headers, so only same-origin pages read responses. The built-in web UI is served by imp-server itself (same origin) and needs nothing.

| `--cors-origins` | response header |
|---|---|
| unset | none |
| `https://a.example,http://localhost:3000` | `Access-Control-Allow-Origin: <Origin>` + `Vary: Origin` on an exact match, nothing otherwise |
| `*` | `Access-Control-Allow-Origin: *` (behaviour before #2402) |

The web UI opened from disk or another host (`?api=`) is cross-origin: list its origin (`null` for `file://`). imp does not do TLS; terminate TLS at a reverse proxy if reachable beyond your own network.

A minimal nginx front:

```nginx
limit_conn_zone $binary_remote_addr zone=imp_conn:1m;

location / {
    proxy_pass         http://127.0.0.1:8080;
    proxy_http_version 1.1;
    proxy_set_header   Connection "";
    proxy_set_header   X-Forwarded-For $proxy_add_x_forwarded_for;  # the peer imp keys --rate-limit on
    proxy_buffering    off;        # required: SSE must not be buffered
    proxy_read_timeout 3600s;      # a long generation is one long response
    limit_conn         imp_conn 16; # per-peer connection cap, see below
}
```

`proxy_buffering off` is the line people forget: with buffering on, streaming responses arrive in one lump at the end and every client reports TTFT equal to total latency. `limit_conn` is the connection-level backpressure imp itself does not have: `--max-concurrent`/`--rate-limit` run only after a request body is fully read, and the worker pool (`--max-concurrent + 8` threads, 60 s read timeout) can be tied up by a peer holding open connections that never finish a body - cap connections per peer at the proxy.

## Health, metrics, lifecycle

| endpoint | use |
|---|---|
| `GET /health` | liveness. Answers before a model is loaded, and 200 while suspended or mid-swap |
| `GET /ready` | readiness. 200 only when an inference request would be taken now; 503 with `code` `no_model`, `suspended`, `swapping`, `draining` or `warming` otherwise. Point an orchestrator's readiness probe here, its liveness probe at `/health` |
| `GET /metrics` | Prometheus. Latency histograms (request, TTFT, inter-token, queue), decode batch size, refusal and cancellation counters, and a memory breakdown that separates capacity from occupancy |
| `GET /v1/models` | what is loaded, and what else is in the models directory. Hidden entries (a leading `.`) are skipped. A request naming another listed model swaps to it (`server.model_swap`, default on, 2 s for Qwen3-4B Q8_0); a name not in the directory gets `404 model_not_found` |
| `POST /admin/suspend` | park the weights in host RAM (`[suspend] device_reset`, default on: also `cudaDeviceReset()` so `nvidia-smi` reads ~0 MiB) and free the GPU. Inference answers 503, `/health` reports `"suspended": true` at 200. Fails cleanly (507) when host `MemAvailable` is below snapshot size + `[suspend] host_ram_headroom_mb`. Models whose device buffers are transformed in place after upload (native MXFP4 GGUF, gpt-oss, Gemma-4 fused-expert split) are refused with 501 |
| `POST /admin/resume` | restore from RAM (no mmap re-read, no requantization), serving again in seconds. Sessions/KV do not survive; only weights stay warm |

**Shutdown** (SIGTERM/SIGINT): the listener stops, requests already accepted answer 503, `/ready` reports `draining`, and in-flight generations get `server.model_swap_drain_ms` (60 s default) to finish; what still runs then is cancelled and the client gets the text so far.

- `docker-compose.yml` sets `stop_grace_period: 75s` to cover that; a bare `docker stop` (10 s default) kills a draining server.
- While a swap or `/admin/suspend` holds the engine lock, inference answers 503 (`overloaded_error`) within 250 ms rather than parking a worker thread.

**Context-window reporting.** `/v1/models` carries vLLM's `max_model_len` and llama.cpp's `meta.n_ctx_train` (loaded model: the servable window; a model not loaded: `runtime.max_seq_len` when set, else its `max_position_embeddings` capped at 131072, which a load may lower to fit VRAM); `GET /props` returns llama.cpp's `n_ctx` (top-level and under `default_generation_settings`); `GET /info` TGI's `max_total_tokens`/`max_input_tokens`.

- All three report the smaller of the resolver's plan and the pool's clamp since #1542 (97204 vs 52256 measured on a tight Qwen3.8-27B-NVFP4 card).
- A growable pool (`kv_cache.growable`, default on) counts by its ceiling: starts at `kv_cache.growable_initial_pct` (25%) of the plan, grows at admission (measured: 875 of 13264 blocks committed, 131072 advertised). The ceiling stays the advertised figure, fixed per load as vLLM's: the grown pool moves with free VRAM, so a prompt the ceiling holds and free VRAM does not is a 503 at admission ([API errors](API.md#errors)), not a smaller `max_model_len`.
- `/health` reports both: `kv_capacity_tokens` for the commit, `kv_ceiling_blocks` for the ceiling.

### Which series answer which question

| question | series |
|---|---|
| how long did a request take | `imp_request_duration_seconds` (histogram) |
| how long until the first token | `imp_ttft_seconds`. Recorded on **both** transports since #1578; before that, streaming only, while `imp_requests_total` counted everything |
| how fast do tokens come out | `imp_inter_token_seconds`, **one observation per token** on a millisecond ladder (#1577). It used to be one per-request mean on the request-duration ladder, whose first bucket is 5 ms - at imp's own decode rates every observation landed in it, so `histogram_quantile` returned the bucket bounds rather than the data |
| is the server busy or slow | `imp_queue_time_seconds` is the admission wait, prefill excluded (#1580). A rising queue time with flat request duration is load; the reverse is the model |
| how much batching is happening | `rate(imp_decode_batch_rows_total[5m]) / rate(imp_decode_batch_steps_total[5m])`, and `imp_decode_batch_max` since start (#1580) |
| did the server break, or refuse | `imp_requests_failed_total` is 5xx, `/ready` and `/health` replies excluded. Every refusal this server is designed to make is a **4xx**, and those are `imp_requests_rejected_total` (#1579). Two series because they want different alerts |
| how much power does the card draw | `imp_gpu_power_watts` (gauge) and `imp_gpu_energy_joules_total` (counter) for CUDA device 0, via NVML (`tools/imp-server/metrics_power.cpp`, `dlopen`, absent without `libnvidia-ml.so.1`). Energy counts from server start: the driver counter minus its value then, else power integrated every 100 ms. Energy of one request = the counter difference across it, whole card |

`monitoring/grafana/dashboards/imp.json` plots the percentiles from those
histograms. The `stat` panels beside them show the last value only, which
cannot show a tail.

## Capacity planning

**Plan capacity, do not discover it.** Two platform properties make runtime
probing unreliable:

- A successful `cudaMalloc` proves nothing about free VRAM: WSL2/WDDM
  oversubscribes into host memory and returns success. Symptom is a 6.5x
  bandwidth cliff, not an error.
- Free VRAM only ever decreases within a process: the driver never returns a
  process's peak commitment, so anything sized from `cudaMemGetInfo` reads a
  moving floor.

Size the deployment from the model plus the KV pool you intend to serve; pin
`runtime.max_seq_len` rather than auto-fitting against a moving number. Tier
model and invariants: [`internals/MEMORY.md`](internals/MEMORY.md).

**Host RAM: read `RssAnon`, not `VmRSS`.** The loader maps the checkpoint and faults it in, dropping those pages again once weights are on the GPU (#1934).

- Before that it held the whole file resident: Qwen3.8-27B-NVFP4-vllm read 21.53 GiB of `VmRSS` (18.48 GiB mapping, 1.01 GiB anonymous) while `docker stats` showed 3.2 GiB, because the cgroup does not account a shared file mapping the way `ps` does.
- Weights left on host by an offload placement refault on demand and are counted again while being read.
- Host-resident NVFP4 experts that do not fit host RAM minus max(6 GiB, 10 % of total RAM) stay unpinned: the host expert tier pins `moe.host_expert_pool_mib` (0 = that remainder) as anonymous memory, holds what VRAM does not, and reads misses with O_DIRECT, outside the page cache (#2621).

## Serving more than one model

One GPU holds one model; `server.model_swap` (default on, table above) drains in-flight generations first, never cancels them, and a failed load restores the previous model.

- The requesting call pays the load, cheap on repeats via the warm weight cache.
- A swap, `/admin/suspend` and the idle unload wait until every other request, its stream body included, has finished: at most `server.model_swap_drain_ms` (60 s), then 503 with `Retry-After: 1` and the loaded model keeps serving. Requests arriving during that wait get the same 503, they do not queue.
- Strict single-model semantics: `server.model_swap=false`.
