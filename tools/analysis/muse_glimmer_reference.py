#!/usr/bin/env python3
"""CPU reference forward of Muse Glimmer 1.5 (text), after HF transformers modeling_muse_glimmer.py: FP32 math,
weights dequantized per tensor from the ModelOpt NVFP4 checkpoint (flint_raw_weights.py), one layer in RAM at a time.

Usage: muse_glimmer_reference.py --model DIR (--text FILE | --ids FILE) [--max-tokens N] [--bos] [--out DIR]
                                 [--dump-layers] [--mlp-a4] [--greedy N]
--mlp-a4 rounds the MLP inputs to NVFP4 (the checkpoint declares its MLP W4A4, everything else W4A16).
--greedy N continues the prompt by N argmax tokens (full recompute per token).
Prints PPL over rows [0, n-2] (row i predicts token i+1) and writes nll.txt, ids.txt, top1.txt, last_logits.pt to --out.
Runs in a CPU container with torch, safetensors, tokenizers, numpy.
"""
import argparse
import json
import math
import pathlib
import re
import time

import torch

import flint_reference as fr
from flint_raw_weights import RawWeights

torch.set_grad_enabled(False)
LM = "model.language_model."


def centered_norm(x, w, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w)


def plain_norm(x, eps):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def attention(cfg, W, l, x, pos):
    p = f"{LM}layers.{l}.self_attn."
    nh, nkv, hd, t = cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"], x.shape[0]
    eps = cfg["rms_norm_eps"]
    q = plain_norm((x @ W.get(p + "q_proj.weight").T).view(t, nh, hd), eps) * cfg["qk_scale_factor"]
    k = plain_norm((x @ W.get(p + "k_proj.weight").T).view(t, nkv, hd), eps)
    v = (x @ W.get(p + "v_proj.weight").T).view(t, nkv, hd)
    theta = cfg["layer_rope_theta"][l]
    if theta:
        q, k = fr.rope(q, pos, theta), fr.rope(k, pos, theta)
    k, v = k.repeat_interleave(nh // nkv, dim=1), v.repeat_interleave(nh // nkv, dim=1)
    qi, ki = pos[:, None], pos[None, :]
    mask = ki > qi
    if cfg["layer_types"][l] == "sliding_attention":
        mask = mask | ((qi - ki) >= cfg["sliding_window"])
    out = torch.empty(t, nh, hd)
    for h in range(nh):
        s = (q[:, h] @ k[:, h].T) * hd ** -0.5
        out[:, h] = torch.softmax(s.masked_fill(mask, float("-inf")), -1) @ v[:, h]
    out = out.reshape(t, nh * hd) * torch.sigmoid(x @ W.get(p + "gate_proj.weight").T)
    return out @ W.get(p + "o_proj.weight").T


def forward(cfg, W, ids, dump=None, verbose=True):
    eps, post = cfg["rms_norm_eps"], cfg["post_norm_eps"]
    h = plain_norm(W.get(LM + "embed_tokens.weight")[ids], eps)
    pos = torch.arange(len(ids))
    for l in range(cfg["num_hidden_layers"]):
        t0, p = time.time(), f"{LM}layers.{l}."
        a = attention(cfg, W, l, centered_norm(h, W.get(p + "input_layernorm.weight"), eps), pos)
        h = h + centered_norm(a, W.get(p + "post_attention_layernorm.weight"), post)
        x = centered_norm(h, W.get(p + "pre_feedforward_layernorm.weight"), eps)
        m = fr.swiglu(x, W.get(p + "mlp.gate_proj.weight"), W.get(p + "mlp.up_proj.weight"),
                      W.get(p + "mlp.down_proj.weight"), a4_site=f"{l}.mlp")
        h = h + centered_norm(m, W.get(p + "post_feedforward_layernorm.weight"), post)
        if dump is not None:
            torch.save(h.to(torch.float16), dump / f"layer_{l:02d}.pt")
        if verbose:
            print(f"layer {l:2d} {cfg['layer_types'][l][:7]} rms {h.pow(2).mean().sqrt():.4f} "
                  f"max {h.abs().max():.1f} {time.time() - t0:.1f}s", flush=True)
    h = plain_norm(h, eps) * W.get(LM + "norm.weight")
    cap = cfg["final_logit_softcapping"]
    return cap * torch.tanh(h @ W.get("lm_head.weight").T * cfg["output_multiplier"] / cap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text")
    ap.add_argument("--ids")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--out", default="")
    ap.add_argument("--bos", action="store_true")
    ap.add_argument("--dump-layers", action="store_true")
    ap.add_argument("--mlp-a4", action="store_true")
    ap.add_argument("--greedy", type=int, default=0)
    a = ap.parse_args()
    fr.A4 = re.compile(r"\.mlp\.") if a.mlp_a4 else None
    root = pathlib.Path(a.model)
    cfg = json.loads((root / "config.json").read_text())["text_config"]
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    ids = ([int(x) for x in pathlib.Path(a.ids).read_text().split()] if a.ids
           else tok.encode(pathlib.Path(a.text).read_text(), add_special_tokens=False).ids)
    if a.bos:
        ids = [200000] + ids
    ids = ids[: a.max_tokens]
    out = pathlib.Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
        (out / "ids.txt").write_text(" ".join(map(str, ids)))
    W = RawWeights(a.model)
    logits = forward(cfg, W, torch.tensor(ids), out if a.dump_layers else None)
    if len(ids) > 1:
        logp = torch.log_softmax(logits[:-1].to(torch.float64), -1)
        tgt = torch.tensor(ids[1:])
        nll = -logp.gather(1, tgt[:, None])[:, 0]
        top1 = logits[:-1].argmax(-1)
        print(f"tokens {len(ids)} rows {len(nll)} mean NLL {nll.mean():.6f} PPL {math.exp(nll.mean()):.4f} "
              f"top1 acc {(top1 == tgt).float().mean():.4f}")
        if out:
            (out / "nll.txt").write_text("\n".join(f"{x:.6f}" for x in nll.tolist()))
            (out / "top1.txt").write_text(" ".join(map(str, top1.tolist())))
            torch.save(logits[-1], out / "last_logits.pt")
    v, i = logits[-1].topk(5)
    print("next", [(int(t), tok.decode([int(t)]), round(float(s), 3)) for s, t in zip(v, i)])
    gen = []
    for _ in range(a.greedy):
        gen.append(int(logits[-1].argmax()))
        print("greedy", gen[-1], repr(tok.decode(gen, skip_special_tokens=False)), flush=True)
        logits = forward(cfg, W, torch.tensor(ids + gen), verbose=False)


if __name__ == "__main__":
    main()
