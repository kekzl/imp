<!--
layer: L0
audience: newcomers
verified: 2026-12-05
commit: 0ab75e2b
-->

<p align="center">
  <img src="docs/logo.svg" alt="imp" width="500">
</p>

<p align="center"><b>Built for Blackwell. Nothing else.</b><br>
RTX 5050 to 5090 · RTX PRO 2000 to 6000 · one <code>docker run</code> · OpenAI and Anthropic API · built-in chat · Linux or WSL2</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/github/license/kekzl/imp?style=flat&color=blue" alt="License"></a>
  <img src="https://img.shields.io/badge/CUDA-13.5-76b900?style=flat&logo=nvidia" alt="CUDA 13.5">
  <img src="https://img.shields.io/badge/C++-23-00599C?style=flat&logo=cplusplus" alt="C++23">
</p>

**imp runs AI chat models on your own NVIDIA graphics card** (any GeForce RTX 50 or RTX PRO Blackwell). Chat apps and coding agents talk to it the way they talk to ChatGPT or Claude, but nothing leaves your machine. It is built for this one card generation only, and that is why it is fast. One container, nothing else to install, MIT license.

<p align="center"><img src="docs/assets/demo.gif" width="760" alt="terminal: the 123.6 GiB Qwen3.8-Flash-Next streams an answer on one 32 GB RTX 5090, with tokens per second"></p>

## How fast

| Qwen4-35B-A3B on one RTX 5090, tokens/s | **imp** 0.77.0 | vLLM |
| --- | ---: | ---: |
| reading a 3789-token prompt | **27602** | 23405 |
| writing the answer, one user | **248** | 174 |

<!-- [PROV: commit=0ab75e2b date=2026-12-05 hw=RTX5090 model=Qwen4-35B-A3B quant=NVFP4 (RadixArk/Qwen4-35B-A3B-NVFP4 on both) cuda=13.5.0 path=server-api
       cmd=`docs/audit/qwen4_vllm_2026_12_05/srv_arm.sh` + `vllm_arm.sh` n=3 server starts x 3 requests note=median of the 3 start medians, quiet host; speculation off on both; vLLM image vllm/vllm-openai:qwen4 0.1.dev26393+gf247de72b; harness_md5=e7cd28de; docs/audit/qwen4_vllm_2026_12_05/README.md] -->

Both engines read the same model file. A token is about ¾ of a word, so 248 tokens/s is roughly 185 words per second; the prompt speed decides how long the first word takes. Every model, method and raw log: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md).

**Many users at once:** Qwen3.8-27B serves 32 users at **1974.8** tokens/s in total, vLLM 0.31.0 at 1380.1.
<!-- [PROV: commit=ed4422b7 date=2026-10-31 hw=RTX5090 model=Qwen3.8-27B quant=NVFP4 (Qwen3.8-27B-NVFP4-vllm on both) cuda=13.4.3 path=server-api
       cmd=`tools/analysis/engine3_conc.sh` n=3 trials x 3 waves note=imp v0.60.0 tree 0937bac4; harness_md5=5525cd20; https://github.com/kekzl/imp/tree/d53d594b/docs/audit/launch_2026_10_31] -->

**Bigger than the card:** the 123.6 GiB Qwen3.8-Flash-Next answers at **91.8 tokens/s** on a 32 GB card, its experts in host RAM ([how](docs/BIG_MODELS.md)).
<!-- [PROV: commit=ed4422b7 date=2026-10-31 hw=RTX5090 model=Qwen3.8-Flash-Next-NVFP4 quant=NVFP4 cuda=13.4.3 path=host-resident-experts cmd=`CACHE_VOL=imp-launch-cache tools/analysis/launch_server_bench.sh` n=3 server starts x 6 prompts note=harness_md5=7ade1eb1; https://github.com/kekzl/imp/blob/d53d594b/docs/audit/launch_2026_10_31/fn.txt] -->

## Quickstart (Docker)

**You need:** an RTX 50 or RTX PRO Blackwell card, Linux or Windows with WSL2, Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). No CUDA toolkit, no Python.

**Qwen4-35B-A3B**, the default: a 32 GB card, ~18 GiB free RAM (its experts live in host memory and are staged onto the card), 44 GiB of disk.

```bash
git clone https://github.com/kekzl/imp && cd imp
scripts/stage-model.sh RadixArk/Qwen4-35B-A3B-NVFP4 ~/models/Qwen4-35B-A3B-NVFP4   # 1. download the model, 43.7 GiB
docker run --gpus all -v ~/models:/models -v imp-cache:/home/imp/.cache/imp \
  -p 127.0.0.1:8080:8080 ghcr.io/kekzl/imp:latest --model /models/Qwen4-35B-A3B-NVFP4   # 2. start
```

When the log says `Server listening`, open <http://localhost:8080> and chat.
<!-- [PROV: commit=0ab75e2b date=2026-12-05 hw=RTX5090 model=Qwen4-35B-A3B-NVFP4 quant=NVFP4 cuda=13.5.0 path=server-api cmd=`docs/audit/qwen4_vllm_2026_12_05/srv_arm.sh ghcr.io/kekzl/imp:latest v77q-r1` n=1 server start note=host RAM: 17280 MiB experts + 970 MiB token embedding pinned, 19.1 GiB n-gram table via page cache; 43.7 GiB = du -sb of the checkpoint] -->

**Qwen3.8-27B** for a 24 GB card, reads images too:

```bash
scripts/stage-model.sh kekzle/Qwen3.8-27B-NVFP4-vllm ~/models/Qwen3.8-27B-NVFP4-vllm   # 19.2 GiB
docker run --gpus all -v ~/models:/models -v imp-cache:/home/imp/.cache/imp \
  -p 127.0.0.1:8080:8080 ghcr.io/kekzl/imp:latest --model /models/Qwen3.8-27B-NVFP4-vllm
```

On an RTX 5090 it answers at **96.3 tokens/s** and uses 19.7 GiB of the card.
<!-- [PROV: commit=ed4422b7 date=2026-10-31 hw=RTX5090 model=Qwen3.8-27B-NVFP4-vllm quant=NVFP4 cuda=13.4.3 path=server-api cmd=`CACHE_VOL=imp-launch-cache tools/analysis/launch_server_bench.sh` n=5 server starts x 6 prompts note=max_batch_size auto 32, no speculation; VRAM = card peak minus idle (21359 - 1233 MiB); https://github.com/kekzl/imp/blob/d53d594b/docs/audit/launch_2026_10_31/q27.txt] -->

Step by step, what the log should say, other models: [`docs/QUICKSTART.md`](docs/QUICKSTART.md). Build the image yourself or run without Docker: [`docs/BUILD.md`](docs/BUILD.md).

## Which model?

| You want | Take |
| --- | --- |
| **not sure**, or coding agents, on a 32 GB card | **Qwen4-35B-A3B** (the first example above) |
| images, or a 24 GB card | **Qwen3.8-27B** |
| fast answers on a 12-16 GB card | **Qwen3-8B** |
| code and agents on a 24 GB card | **Qwen3-Coder-30B-A3B** |
| the biggest, with ~67 GiB free RAM | **Qwen3.8-Flash-Next**, 123.6 GiB ([how](docs/BIG_MODELS.md)) |

imp is built for models in **SafeTensors** format (NVFP4 or FP8). Which models work and how big they are: [`docs/MODELS.md`](docs/MODELS.md). Which card holds what: [`docs/QUICKSTART.md`](docs/QUICKSTART.md#which-card).

## Using it

- **In the browser:** <http://localhost:8080>, a built-in chat with saved conversations and live speed.<br><img src="docs/webui.png" width="720" alt="the built-in web UI: Qwen4-35B-A3B answering with a table and code">
- **Your apps and coding agents** (Claude Code, Codex, any OpenAI app): set the base URL to **`http://localhost:8080/v1`**.
- **Tool calls, JSON output, thinking models, streaming:** [`docs/API.md`](docs/API.md).
- **Something went wrong?** [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md), or open an issue with the server log.

## What imp is not

- **Not for other hardware:** one GPU, NVIDIA Blackwell only. No multi-GPU, no CPU, no AMD: use [vLLM](https://github.com/vllm-project/vllm) for those.
- **Not always ahead:** vLLM is faster on Qwen3-14B with 32 users at once sending long prompts (~1000 tokens each: -4.2 %, 2026-10-31, [`BENCHMARKS.md`](docs/BENCHMARKS.md)); with short prompts imp leads (+7.2 %).
<!-- [PROV: commit=e08db9d2 date=2026-10-31 hw=RTX5090 model=Qwen3-14B-NVFP4 quant=NVFP4 cuda=13.4.3 path=server-api cmd=`tools/analysis/vllm_conc_ab.sh` CONC=32 PLEN=1000/0 n=3 trials x 3 waves note=vLLM 0.31.0, BENCHMARKS runs 11 and 13] --> Every known gap: [`docs/LIMITATIONS.md`](docs/LIMITATIONS.md).
- **Not a company product:** one maintainer, tested on one RTX 5090; issues are welcome, answers are not guaranteed.

## More

| I want to … | Read |
|---|---|
| know how it works | [`docs/HOW_IT_WORKS.md`](docs/HOW_IT_WORKS.md) |
| run it behind a proxy, with an API key | [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md) |
| see every setting | [`docs/CONFIG.md`](docs/CONFIG.md) |
| build from source | [`docs/BUILD.md`](docs/BUILD.md) |
| contribute | [`CONTRIBUTING.md`](CONTRIBUTING.md) |
| browse all docs | [`docs/README.md`](docs/README.md) |

Every line of imp was written by an AI coding agent (Claude Code); the audit trail is in [`docs/audit/`](docs/audit/).

## License

MIT, see [`LICENSE`](LICENSE). One kernel file is adapted from Apache-2.0 code (SageAttention); the APA prefill (`src/compute/apa/`) is [kekzl/apa](https://github.com/kekzl/apa) under MPL-2.0. Notices: [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md), shipped in the image at `/usr/share/doc/imp/`.

## Author

Built by [Raph](https://github.com/kekzl), who also runs [AImeric](https://aimeric.de/?utm_source=github): online training on AI literacy, cyber security and data protection for companies (in German).
