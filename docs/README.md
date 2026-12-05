<!--
layer: L1
audience: operators
verified: 2026-12-05
commit: 83cc897b
-->

# docs

| Layer | Reader | Where |
|---|---|---|
| **L0** | first contact, knows LLMs, not CUDA | [`../README.md`](../README.md) |
| **L1** | operators: deploy, configure, diagnose | `docs/*.md` |
| **L2** | kernel work: PTX, MMA, occupancy, roofline | [`internals/`](internals/) |
| **L3** | AI agents working on the tree | `CLAUDE.md`, per directory |

Gate: `scripts/docs_lint.py` (frontmatter, links, anchors, provenance, prose rules in `tools/docs_lint.toml`, size limits in `tools/filesize_thresholds.toml`: page tokens, line length). A doc links downward; it does not repeat.

## Start here (L1)

| Doc | Answers |
|---|---|
| [`QUICKSTART.md`](QUICKSTART.md) | from nothing to an answered completion |
| [`WEB_UI.md`](WEB_UI.md) | the built-in chat UI at `GET /`, feature by feature |
| [`BUILD.md`](BUILD.md) | build the image or the binaries from source, run without Docker |
| [`HOW_IT_WORKS.md`](HOW_IT_WORKS.md) | how imp works, in six points |
| [`BIG_MODELS.md`](BIG_MODELS.md) | models larger than the card: experts in host RAM, Qwen3.8-Flash-Next |
| [`DEPLOYMENT.md`](DEPLOYMENT.md) | compose, auth, reverse proxy, health, capacity |
| [`CONFIG.md`](CONFIG.md) | `imp.conf` keys, `imp-cli` and `imp-server` flags, C API |
| [`API.md`](API.md) | HTTP endpoints, request fields, errors |
| [`API_FEATURES.md`](API_FEATURES.md) | constrained decoding, tool calling, thinking, images |
| [`CODEX.md`](CODEX.md) | Codex CLI on imp: provider config, the model catalog it needs, measured runs |
| [`API_SCORING.md`](API_SCORING.md) | `/v1/decide` and `/v1/score`: request, modes, token guards |
| [`API_CONTROL.md`](API_CONTROL.md) | `POST /v1/requests/{id}/end_thinking`: end a running request's think block |
| [`MODELS.md`](MODELS.md) | which checkpoints and quants load, and what each needs |
| [`QUANTIZATION.md`](QUANTIZATION.md) | formats, KV cache dtype, choosing a quant, `imp-quantize` |
| [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md) | symptom, cause, fix |
| [`../CONTRIBUTING.md`](../CONTRIBUTING.md) | build, test, PR rules |

## Single sources of truth

Nothing else in the tree states these; everything else links here.

| Doc | Owns |
|---|---|
| [`PERF.md`](PERF.md) | every current number and the methodology that makes one admissible |
| [`BENCHMARKS.md`](BENCHMARKS.md) | latest per-model sweep per section, each row with date, commit and command |
| [`FEATURES.md`](FEATURES.md) | what exists, with ✅ / 🟡 / ⚪ status |
| [`LIMITATIONS.md`](LIMITATIONS.md) | what does not exist, or exists untested |
| [`DESIGN_DECISIONS.md`](DESIGN_DECISIONS.md) | what is absent on purpose, with the measurement |
| [`DETERMINISM.md`](DETERMINISM.md) | reproducibility guarantees and limits |
| [`GOAL.md`](GOAL.md) | mission, hero models, release bars |

## Internals (L2)

| Doc | Content |
|---|---|
| [`internals/ARCHITECTURE.md`](internals/ARCHITECTURE.md) | component diagram and table; the statement of what `sm_120a` has and lacks |
| [`internals/SM120.md`](internals/SM120.md) | hardware notes, MMA shapes, measured ceilings |
| [`internals/KERNELS.md`](internals/KERNELS.md) | kernel catalogue |
| [`internals/ATTENTION_DISPATCH.md`](internals/ATTENTION_DISPATCH.md) | attention kernel per phase × dtype × layer |
| [`internals/MEMORY.md`](internals/MEMORY.md) | tiers, allocators, invariants I1-I7; read before anything about VRAM |
| [`internals/QUANT_PIPELINE.md`](internals/QUANT_PIPELINE.md) | quantized-weight layers, NVFP4 pipeline, GEMM dispatch |
| [`internals/BENCHMARKING.md`](internals/BENCHMARKING.md) | the measurement contract |
| [`internals/CPP23.md`](internals/CPP23.md) | C++23 in use, host/device line |
| [`internals/PROFILING.md`](internals/PROFILING.md) | nsys and ncu commands on this host |
| [`internals/VISION_GEMMA4V_SPEC.md`](internals/VISION_GEMMA4V_SPEC.md) | the Gemma-4 vision encoder, as implemented |

## Records (append-only, not linted)

| Record | Content |
|---|---|
| [`ROADMAP.md`](ROADMAP.md) | gap list with how each gap was measured or refuted |
| [`MISSION_JOURNAL.md`](MISSION_JOURNAL.md), [`VRAM_AUDIT.md`](VRAM_AUDIT.md) | dated journals |
| [`plans/`](plans/README.md) | one record per campaign, each ending in its verdict |
| [`audit/`](audit/README.md) | audit records; the index says which are live ledgers |
| [`archive/`](archive/) | superseded sweeps and investigations (`BENCHMARKS_PRE_V0.44.md`, `MEMORY_CENSUS_2026.md`, `LIMITATIONS_DETAIL_2026.md`, `QUANTIZATION_AWQ_FINDINGS.md`, `KERNELS_REFUTED_2026.md`) |
