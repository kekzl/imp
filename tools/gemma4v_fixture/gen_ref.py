#!/usr/bin/env python3
# Gemma-4 vision references for tests/test_gemma4v_vision.cpp: HF Gemma4ImageProcessor, Gemma4VisionModel and
# Gemma4MultimodalEmbedder in fp32 on CPU from the checkpoint's BF16 tower (transformers 5.22.1, torch CPU).
# Container only (tools/gemma4v_fixture/run_ref.sh). Also writes the synthetic fixture images.
#   gen_ref.py <model_dir> <out_dir> [--images-only] [--keep-aspect] [extra.jpg ...]
# Writes <stem>.png (768 x 768 synthetic scenes, and `wide`, 1024 x 576, which the processor resizes to
# 1056 x 576: 264 soft tokens), <stem>_embeds.f16 [tokens, lm_width], refs.txt (tokens and patch grid).
# --keep-aspect: an extra photo keeps its size (the processor picks its grid); else centre square, 768.
import json
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from safetensors import safe_open

model_dir, out_dir = sys.argv[1], sys.argv[2]
images_only = "--images-only" in sys.argv[3:]
keep_aspect = "--keep-aspect" in sys.argv[3:]
extra = [a for a in sys.argv[3:] if not a.startswith("--")]
os.makedirs(out_dir, exist_ok=True)
S = 768


def scene(stem, draw_fn, size=(S, S)):
    img = Image.new("RGB", size, (255, 255, 255))
    draw_fn(ImageDraw.Draw(img))
    path = os.path.join(out_dir, stem + ".png")
    img.save(path)
    return path


def colors(d):
    d.rectangle([0, 0, S // 2 - 1, S // 2 - 1], fill=(220, 20, 20))
    d.rectangle([S // 2, 0, S - 1, S // 2 - 1], fill=(20, 170, 40))
    d.rectangle([0, S // 2, S // 2 - 1, S - 1], fill=(30, 60, 220))
    d.rectangle([S // 2, S // 2, S - 1, S - 1], fill=(240, 220, 20))


def count(d):
    for cx, cy in ((150, 160), (400, 120), (620, 250), (230, 520), (560, 600)):
        d.ellipse([cx - 60, cy - 60, cx + 60, cy + 60], fill=(0, 0, 0))


def text(d):
    font = ImageFont.load_default(size=150)
    d.text((70, 300), "HELLO 42", fill=(0, 0, 0), font=font)


def shapes(d):
    d.rectangle([80, 80, 320, 320], fill=(220, 20, 20))
    d.ellipse([440, 80, 690, 330], fill=(30, 60, 220))
    d.polygon([(200, 440), (80, 690), (320, 690)], fill=(20, 170, 40))


def wide(d):  # 1024 x 576, left to right: red square, green circle, blue triangle
    d.rectangle([90, 168, 330, 408], fill=(220, 20, 20))
    d.ellipse([392, 168, 632, 408], fill=(20, 170, 40))
    d.polygon([(814, 168), (694, 408), (934, 408)], fill=(30, 60, 220))


paths = [scene("colors", colors), scene("count", count), scene("text", text), scene("shapes", shapes),
         scene("wide", wide, (1024, 576))]
for src in extra:  # a photo: centre square, PIL bicubic to 768 (the processor leaves 768 x 768 untouched)
    im = Image.open(src).convert("RGB")
    if not keep_aspect:
        side = min(im.size)
        left, top = (im.size[0] - side) // 2, (im.size[1] - side) // 2
        im = im.crop((left, top, left + side, top + side)).resize((S, S), Image.BICUBIC)
    p = os.path.join(out_dir, os.path.splitext(os.path.basename(src))[0] + ".png")
    im.save(p)
    paths.append(p)
if images_only:
    sys.exit(0)

from transformers.models.gemma4.configuration_gemma4 import Gemma4Config  # noqa: E402
from transformers.models.gemma4.image_processing_pil_gemma4 import Gemma4ImageProcessorPil  # noqa: E402
from transformers.models.gemma4.modeling_gemma4 import Gemma4MultimodalEmbedder, Gemma4VisionModel  # noqa: E402

cfg = Gemma4Config.from_pretrained(model_dir)
vc = cfg.vision_config
if vc.rope_parameters and vc.rope_parameters.get("rope_type") != "axial":
    print("rope_type", vc.rope_parameters.get("rope_type"), "-> axial (HF Gemma4VisionRotaryEmbedding)")
    vc.rope_parameters["rope_type"] = "axial"
vc._attn_implementation = "eager"
tower = Gemma4VisionModel(vc).float().eval()
embed = Gemma4MultimodalEmbedder(vc, cfg.text_config).float().eval()

index = os.path.join(model_dir, "model.safetensors.index.json")
shards = sorted(set(json.load(open(index))["weight_map"].values())) if os.path.exists(index) else ["model.safetensors"]
tw, ew = {}, {}
for shard in shards:
    with safe_open(os.path.join(model_dir, shard), "pt") as f:
        for k in f.keys():
            if k.startswith("model.vision_tower."):
                tw[k[len("model.vision_tower."):]] = f.get_tensor(k).float()
            elif k.startswith("model.embed_vision."):
                ew[k[len("model.embed_vision."):]] = f.get_tensor(k).float()
print("tower", tower.load_state_dict(tw, strict=False))
print("embed", embed.load_state_dict(ew, strict=False))

proc_cfg = json.load(open(os.path.join(model_dir, "processor_config.json")))["image_processor"]
proc_cfg = {k: v for k, v in proc_cfg.items() if k not in ("image_processor_type",)}
proc = Gemma4ImageProcessorPil(**proc_cfg)

lines = []
for p in paths:
    stem = os.path.splitext(os.path.basename(p))[0]
    feats = proc([Image.open(p).convert("RGB")], return_tensors="pt")
    pv, pos = feats["pixel_values"].float(), feats["image_position_ids"]
    with torch.no_grad():
        out = tower(pixel_values=pv, pixel_position_ids=pos).last_hidden_state
        emb = embed(out)
    emb = emb.reshape(-1, emb.shape[-1]).numpy().astype(np.float32)
    emb.astype(np.float16).tofile(os.path.join(out_dir, stem + "_embeds.f16"))
    n = int(feats["num_soft_tokens_per_image"][0])
    gw, gh = int(pos[0, :, 0].max()) + 1, int(pos[0, :, 1].max()) + 1  # padding rows are -1
    lines.append(f"{stem} tokens={n} grid={gh}x{gw} rows={emb.shape[0]} width={emb.shape[1]} "
                 f"absmax={np.abs(emb).max():.4f}")
    print(lines[-1], flush=True)
open(os.path.join(out_dir, "refs.txt"), "w").write("\n".join(lines) + "\n")
