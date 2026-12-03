#!/usr/bin/env python3
"""Random-init PEFT LoRA adapter for a base model, for throughput and batching tests (roadmap row 129).

Writes <out>/adapter_config.json and <out>/adapter_model.safetensors (PEFT layout:
base_model.model.model.layers.N.{self_attn,mlp}.<proj>.lora_{A,B}.weight, A [r, K], B [N, r], F16)
with the widths read from the base model's config.json. Unlike PEFT init (B = 0) both factors are
random, so the delta is non-zero and two seeds give two different adapters. Stdlib only: run it in a
container with `python -I`, never on the host.

  python3 -I make_random_lora.py --config /models/Qwen3-8B/config.json --out /adapters/a1 --rank 16 --seed 1
"""

import argparse
import json
import math
import random
import struct
import sys
from pathlib import Path

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def widths(cfg: dict) -> dict:
    """(K, N) per target projection from a HF config (text_config for multimodal wrappers)."""
    c = cfg.get("text_config", cfg)
    d = c["hidden_size"]
    heads = c["num_attention_heads"]
    kv = c.get("num_key_value_heads", heads)
    hd = c.get("head_dim") or d // heads
    ff = c["intermediate_size"]
    return {
        "q_proj": (d, heads * hd),
        "k_proj": (d, kv * hd),
        "v_proj": (d, kv * hd),
        "o_proj": (heads * hd, d),
        "gate_proj": (d, ff),
        "up_proj": (d, ff),
        "down_proj": (ff, d),
    }


def f16_bytes(rng: random.Random, n: int, std: float) -> bytes:
    return struct.pack(f"<{n}e", *(rng.gauss(0.0, std) for _ in range(n)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True, help="base model config.json")
    ap.add_argument("--out", required=True, help="adapter directory to write")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--b-std", type=float, default=0.01, help="std of B; A is N(0, 1/sqrt(K))")
    ap.add_argument("--layers", type=int, default=0, help="0 = every layer of the base model")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    c = cfg.get("text_config", cfg)
    n_layers = args.layers or c["num_hidden_layers"]
    w = widths(cfg)
    r = args.rank
    rng = random.Random(args.seed)

    header: dict = {"__metadata__": {"format": "pt"}}
    blobs = []
    off = 0
    for layer in range(n_layers):
        for proj in TARGETS:
            k, n = w[proj]
            mod = "self_attn" if proj in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            base = f"base_model.model.model.layers.{layer}.{mod}.{proj}"
            for name, shape, std in (("lora_A", (r, k), 1.0 / math.sqrt(k)), ("lora_B", (n, r), args.b_std)):
                data = f16_bytes(rng, shape[0] * shape[1], std)
                header[f"{base}.{name}.weight"] = {
                    "dtype": "F16",
                    "shape": list(shape),
                    "data_offsets": [off, off + len(data)],
                }
                blobs.append(data)
                off += len(data)

    hjson = json.dumps(header, separators=(",", ":")).encode()
    hjson += b" " * ((8 - len(hjson) % 8) % 8)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "adapter_model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for b in blobs:
            f.write(b)
    (out / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "r": r,
                "lora_alpha": args.alpha,
                "lora_dropout": 0.0,
                "use_rslora": False,
                "bias": "none",
                "target_modules": list(TARGETS),
                "base_model_name_or_path": str(Path(args.config).parent),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"{out}: {n_layers} layers x {len(TARGETS)} projections, r={r}, {off} payload bytes, seed {args.seed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
