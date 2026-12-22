#!/usr/bin/env python3
"""CPU FP32 reference of the Muse Glimmer 1.5 vision tower: picture -> LM-ready embeddings, weights dequantized
from the ModelOpt checkpoint (MXFP8 q/k/v/proj/fc2, NVFP4 fc1, BF16 rest). Written after vLLM main
muse_glimmer.py; use_ij_pos_encoding (1.5) samples the position table row-major, which transformers
main does not read yet (huggingface/transformers PR 52262).

Usage: muse_vision_reference.py --model DIR --out DIR [--crop WxH+X+Y] [--check-hf] [--stages] IMAGE...
Writes <stem>.png (the decoded picture), <stem>_resized.png (after Pillow's Lanczos) and <stem>_embeds.f16
[tokens, 6656] per image, what tests/test_muse_vision.cpp reads (IMP_TEST_MUSE_VISION_REF_DIR).
tests/fixtures/muse_vision/strip*: --crop 700x90+20+20 of docs/webui.png, renamed. --stages prints rms / max per stage.
--check-hf runs the same weights and pixels through transformers' MuseGlimmerVisionModel with the row-major
table sampling and prints relL2 and the worst row cosine between the two.
Runs in a CPU container with torch, torchvision, transformers, safetensors, pillow.
"""
import argparse
import itertools
import json
import math
import pathlib
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

torch.set_grad_enabled(False)
VT = "model.vision_tower."


class Weights:
    def __init__(self, model):
        self.dir = pathlib.Path(model)
        self.map = json.loads((self.dir / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {}

    def raw(self, name):
        shard = self.map[name]
        if shard not in self.files:
            self.files[shard] = safe_open(self.dir / shard, "pt")
        return self.files[shard].get_tensor(name)

    def get(self, name):
        w = self.raw(name)
        if name + "_scale_inv" in self.map:  # MXFP8: E4M3 x 2^(e - 127), one exponent byte per 32 values
            s = torch.exp2(self.raw(name + "_scale_inv").float() - 127.0)
            return w.float() * s.repeat_interleave(32, dim=1)
        if name + "_scale_2" in self.map:  # NVFP4: E2M1 (even element low nibble) x E4M3 per 16 x tensor scale
            lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])
            q = torch.stack([w & 15, w >> 4], dim=-1).reshape(w.shape[0], -1).long()
            s = self.raw(name + "_scale").float() * self.raw(name + "_scale_2").float()
            return lut[q] * s.repeat_interleave(16, dim=1)
        return w.float()


def smart_resize(height, width, cell, max_tokens):
    h, w = height / cell, width / cell
    ratio = w / h
    if h * w > max_tokens:
        h = (max_tokens / ratio) ** 0.5
        w = h * ratio
    cand = set(itertools.product([math.floor(h), math.ceil(h)], [math.floor(w), math.ceil(w)]))
    cand = [c for c in cand if c[0] >= 1 and c[1] >= 1 and c[0] * c[1] <= max_tokens]
    if not cand:
        cand = [(max(1, round(h)), max(1, round(w)))]
    gh, gw = min(cand, key=lambda g: abs(g[0] / g[1] - height / width))
    return gh * cell, gw * cell


def patchify(img, vc, ip):
    """[patches, T*C*P*P] in raster order, (temporal, channel, row, col) inside a patch."""
    P, T = vc["patch_size"], vc["patch_temporal"]
    H, W = smart_resize(img.height, img.width, P * vc["merge_size"], ip["max_image_tokens"])
    resized = img.resize((W, H), Image.LANCZOS)
    x = torch.from_numpy(np.asarray(resized, dtype=np.float32)).permute(2, 0, 1)
    x = (x / 255.0 - 0.5) / 0.5
    gh, gw = H // P, W // P
    x = x.view(3, gh, P, gw, P).permute(1, 3, 0, 2, 4).reshape(gh * gw, 1, -1)
    return x.expand(-1, T, -1).reshape(gh * gw, -1), gh, gw, resized


def position_rows(table, gh, gw, side):
    """grid_sample(align_corners=False, padding zeros) of the side x side table at the gh x gw patch centres."""
    def axis(n):
        src = (torch.arange(n, dtype=torch.float32) + 0.5) * (side / n) - 0.5
        lo = torch.floor(src)
        m = torch.zeros(n, side)
        for tap, wt in ((lo, 1 - (src - lo)), (lo + 1, src - lo)):
            ok = (tap >= 0) & (tap < side)
            m[torch.arange(n)[ok], tap[ok].long()] += wt[ok]
        return m
    return torch.einsum("hr,wc,rcd->hwd", axis(gh), axis(gw), table.view(side, side, -1)).reshape(gh * gw, -1)


def rope(x, row, col, theta):
    d = x.shape[-1] // 2
    inv = theta ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)
    ang = torch.cat([(col + 1)[:, None] * inv, (row + 1)[:, None] * inv], -1)[:, None, :]  # column first, 1-based
    a, b = x[..., :d], x[..., d:]
    return torch.cat([a * ang.cos() - b * ang.sin(), b * ang.cos() + a * ang.sin()], -1)


def forward(cfg, W, px, gh, gw, stages=False, layers=None):
    vc = cfg["vision_config"]
    n, H, nh, side = gh * gw, vc["hidden_size"], vc["num_attention_heads"], vc["pos_emb_height"]
    row = torch.arange(n) // gw
    col = torch.arange(n) % gw
    win = (row // side) * (gw // side + 1) + col // side
    groups = [torch.nonzero(win == w).flatten() for w in torch.unique(win)]
    ln = lambda x, p: F.layer_norm(x, (H,), W.get(p + ".weight"), W.get(p + ".bias"), vc["layer_norm_eps"])
    lin = lambda x, p: x @ W.get(p + ".weight").T + W.get(p + ".bias")

    def note(tag, x):
        if stages:
            print(f"{tag:12s} rms {x.pow(2).mean().sqrt():10.4f} max {x.abs().max():10.2f}", flush=True)

    x = px @ W.get(VT + "patch_embedder.patch_embedding.weight").T
    x = x + position_rows(W.get(VT + "patch_embedder.position_embedding_table.weight"), gh, gw, side)
    x = ln(x, VT + "ln_pre")
    note("ln_pre", x)
    for l in range(vc["num_hidden_layers"] if layers is None else layers):
        p = f"{VT}layers.{l}."
        y = ln(x, p + "norm1")
        q, k, v = (lin(y, f"{p}attn.{s}_proj").view(n, nh, -1) for s in "qkv")
        theta = vc["rope_parameters"]["rope_theta"]
        q, k = rope(q, row.float(), col.float(), theta), rope(k, row.float(), col.float(), theta)
        o = torch.empty_like(q)
        for g in groups if vc["layer_types"][l] == "window_attention" else [torch.arange(n)]:
            a = F.scaled_dot_product_attention(q[g].transpose(0, 1), k[g].transpose(0, 1), v[g].transpose(0, 1))
            o[g] = a.transpose(0, 1)
        x = x + lin(o.reshape(n, H), p + "attn.proj")
        f = F.gelu(lin(ln(x, p + "norm2"), p + "mlp.fc1"))
        x = x + lin(f, p + "mlp.fc2")
        note(f"layer {l}", x)
        note(f"  fc1 {l}", f)
    x = ln(x, VT + "ln_post")
    m = vc["merge_size"]
    idx = torch.arange(n).view(gh // m, m, gw // m, m).permute(0, 2, 1, 3).reshape(-1)
    x = x[idx].view(-1, m * m, H).permute(0, 2, 1).reshape(-1, H * m * m)  # channel major, then the m x m block
    x = F.gelu(x @ W.get("model.vision_adapter.fc1.weight").T)
    x = F.gelu(x @ W.get("model.vision_adapter.fc2.weight").T)
    note("adapter", x)
    x = x @ W.get("model.vision_projection.weight").T
    note("projection", x)
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg["text_config"]["rms_norm_eps"])


def compare(a, b):
    cos = F.cosine_similarity(a, b, dim=-1)
    return f"relL2 {(a - b).norm() / b.norm():.3e} worst row cos {cos.min():.6f} mean {cos.mean():.6f}"


def check_hf(cfg, W, px, gh, gw, ours):
    from transformers.models.muse_glimmer import modeling_muse_glimmer as mg
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerVisionConfig
    vc = {k: v for k, v in cfg["vision_config"].items() if k != "rope_parameters"}
    vc["rope_parameters"] = {"rope_type": "axial", "rope_theta": 10000.0}
    c = MuseGlimmerVisionConfig(**vc)
    c._attn_implementation = "sdpa"
    tower = mg.MuseGlimmerVisionModel(c).float()
    names = [k for k, _ in tower.named_parameters()]
    tower.load_state_dict({k: W.get(VT + k) for k in names}, strict=True)
    orig = mg.get_vision_interpolation_indices_and_weights
    if cfg["vision_config"].get("use_ij_pos_encoding"):
        # 5.20.2 passes (t, h, w), later versions (t, w, h) for 1.0: 1.5 samples (t, h, w)
        mg.get_vision_interpolation_indices_and_weights = (
            lambda g, **kw: orig(torch.tensor([[1, gh, gw]]), **kw))
    x = tower(px, torch.tensor([[1, gh, gw]])).last_hidden_state
    mg.get_vision_interpolation_indices_and_weights = orig
    for f in ("fc1", "fc2"):
        x = F.gelu(x @ W.get(f"model.vision_adapter.{f}.weight").T)
    x = x @ W.get("model.vision_projection.weight").T
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + cfg["text_config"]["rms_norm_eps"])
    print("  vs transformers:", compare(ours, x), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--crop")
    ap.add_argument("--check-hf", action="store_true")
    ap.add_argument("--stages", action="store_true")
    ap.add_argument("images", nargs="+", type=pathlib.Path)
    a = ap.parse_args()
    cfg = json.loads((pathlib.Path(a.model) / "config.json").read_text())
    ip = json.loads((pathlib.Path(a.model) / "processor_config.json").read_text())["image_processor"]
    a.out.mkdir(parents=True, exist_ok=True)
    W = Weights(a.model)
    for path in a.images:
        t0 = time.time()
        img = Image.open(path).convert("RGB")
        if a.crop:
            w, h, x, y = map(int, a.crop.replace("x", "+").split("+"))
            img = img.crop((x, y, x + w, y + h))
        px, gh, gw, resized = patchify(img, cfg["vision_config"], ip)
        emb = forward(cfg, W, px, gh, gw, a.stages)
        print(f"{path.name}: {img.width}x{img.height} -> {gh}x{gw} patches, {emb.shape[0]} tokens, "
              f"{time.time() - t0:.0f} s", flush=True)
        img.save(a.out / f"{path.stem}.png", optimize=True)
        resized.save(a.out / f"{path.stem}_resized.png", optimize=True)
        emb.to(torch.float16).numpy().tofile(a.out / f"{path.stem}_embeds.f16")
        if a.check_hf:
            check_hf(cfg, W, px, gh, gw, emb)


if __name__ == "__main__":
    main()
