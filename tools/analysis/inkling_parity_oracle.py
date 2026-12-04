#!/usr/bin/env python3
"""Reference dumps for tests/test_inkling_parity.cpp (INKLING_ORACLE, IMP_TEST_INKLING_ORACLE).

transformers' Inkling2-Loop on the CPU (BF16; NVFP4 / MXFP8 experts dequantized on load by transformers'
inkling2_loop conversion). Per prompt (sky, paris): <name>_prompt.json {"ids"}, <name>_hidden.npy fp32
[n_apps + 1 = 49, T, H] (output_hidden_states), <name>_logits_last.npy fp32 [unpadded vocab],
<name>_greedy.json {"ids", "margins"}: 48 greedy tokens and the top-1 minus top-2 logit of each step.
2026-11-29: 37 s load, ~1 s per forward, refuses a load with missing / mismatched keys.

Vision (InklingVisionParity): two seeded synthetic pictures, a = 200 x 320 (h x w, 5 x 8 tokens of
40 px) and b = 173 x 291 (sides not multiples of 40, padded to 5 x 8). vis_<n>_rgb.npy fp32 [h, w, 3]
holds the 0..255 bytes the test feeds InklingVision::encode; vis_<n>_features.npy fp32 [rows * cols,
2304] is the vision tower + merger (pooler_output) run in fp32 on the Inkling2ImageProcessor pixels,
raster token order. The script asserts the processor pixels equal encode()'s staging (x / 127.5 - 1,
pad -1 on the 0..255 scale). Vision weights are BF16 in the checkpoint, so the fp32 cast is exact.

  python3 -I inkling_parity_oracle.py <checkpoint dir> <out dir> [--vision-only]

Image: python 3.12, torch CPU, transformers main (5.25.0.dev0), HF_HUB_OFFLINE=1.
"""
import sys, os, json, time
import numpy as np, torch
import transformers
from transformers import AutoModelForMultimodalLM, AutoProcessor

mid, out = sys.argv[1], sys.argv[2]
vision_only = "--vision-only" in sys.argv[3:]
os.makedirs(out, exist_ok=True)
PROMPTS = {
    "sky": "Why is the sky blue? Answer in two sentences.",
    "paris": "What is the capital of France? Explain briefly how it became the capital.",
}
GREEDY = 48
# name -> (height, width, seed); b is not a multiple of the 40-pixel token cell on either side.
IMAGES = {"a": (200, 320, 1), "b": (173, 291, 2)}
print("transformers", transformers.__version__, "torch", torch.__version__, flush=True)
proc = AutoProcessor.from_pretrained(mid)
tok = proc.tokenizer
t0 = time.time()
model, info = AutoModelForMultimodalLM.from_pretrained(mid, dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                                       output_loading_info=True)
bad = {k: v for k, v in info.items() if v}
if bad:
    sys.exit(f"load incomplete: { {k: sorted(v)[:5] for k, v in bad.items()} }")
model.eval()
print("loaded in", round(time.time() - t0, 1), "s", flush=True)
cfg = json.load(open(os.path.join(mid, "config.json")))
tc = cfg.get("text_config", cfg)
vocab = tc.get("unpadded_vocab_size", tc["vocab_size"])
for name, text in ({} if vision_only else PROMPTS).items():
    ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True, tokenize=True)
    if isinstance(ids, dict) or hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    ids = [int(i) for i in ids]
    json.dump({"ids": ids}, open(f"{out}/{name}_prompt.json", "w"))
    with torch.no_grad():
        o = model(input_ids=torch.tensor([ids]), output_hidden_states=True)
    hid = torch.stack([h[0].float() for h in o.hidden_states]).numpy()
    np.save(f"{out}/{name}_hidden.npy", hid)
    np.save(f"{out}/{name}_logits_last.npy", o.logits[0, -1, :vocab].float().numpy())
    with torch.no_grad():
        g = model.generate(input_ids=torch.tensor([ids]), max_new_tokens=GREEDY, min_new_tokens=GREEDY,
                           do_sample=False, output_scores=True, return_dict_in_generate=True)
    greedy = [int(i) for i in g.sequences[0, len(ids):]]
    margins = []
    for s in g.scores:
        top = s[0, :vocab].float().topk(2).values
        margins.append(round(float(top[0] - top[1]), 4))
    json.dump({"ids": greedy, "margins": margins}, open(f"{out}/{name}_greedy.json", "w"))
    print(name, "T", len(ids), "hidden", hid.shape, "min margin", min(margins), repr(tok.decode(greedy)), flush=True)


def synthetic_image(h, w, seed):
    """Gradient background, 6 flat rectangles, +-12 noise: uint8 [h, w, 3]."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([255 * xx / w, 255 * yy / h, 255 * (1 - xx / w) * (yy / h)], axis=-1)
    for _ in range(6):
        y0, x0 = int(rng.integers(0, h - 8)), int(rng.integers(0, w - 8))
        y1, x1 = int(rng.integers(y0 + 8, h + 1)), int(rng.integers(x0 + 8, w + 1))
        img[y0:y1, x0:x1] = rng.integers(0, 256, 3)
    img += rng.integers(-12, 13, (h, w, 3))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def encode_staging(rgb, cell):
    """InklingVision::encode pixels: [rows * cols, cell, cell, 3], x / 127.5 - 1, pad -1 on 0..255."""
    h, w, _ = rgb.shape
    rows, cols = -(-h // cell), -(-w // cell)
    px = np.full((rows * cell, cols * cell, 3), -1.0, np.float32)
    px[:h, :w] = rgb
    px = px / 127.5 - 1.0
    px = px.reshape(rows, cell, cols, cell, 3).transpose(0, 2, 1, 3, 4)
    return px.reshape(-1, cell, cell, 3), rows, cols


tower = model.model.vision_tower.float()
cell = proc.image_processor.size["height"]
for name, (h, w, seed) in IMAGES.items():
    rgb = synthetic_image(h, w, seed)
    enc = proc.image_processor(images=[rgb], return_tensors="pt")
    want, rows, cols = encode_staging(rgb, cell)
    pv, thw = enc["pixel_values"].float(), enc["image_grid_thw"]
    if thw.tolist() != [[1, rows, cols]] or tuple(pv.shape) != want.shape:
        sys.exit(f"vis_{name}: processor grid {thw.tolist()} {tuple(pv.shape)} != encode {rows} x {cols}")
    dpx = float((pv - torch.from_numpy(want)).abs().max())
    if dpx > 1e-6:
        sys.exit(f"vis_{name}: processor pixels differ from encode staging by {dpx}")
    with torch.no_grad():
        feats = tower(pixel_values=pv, image_grid_thw=thw).pooler_output.float().numpy()
    np.save(f"{out}/vis_{name}_rgb.npy", rgb.astype(np.float32))
    np.save(f"{out}/vis_{name}_features.npy", np.ascontiguousarray(feats))
    print(f"vis_{name}", "rgb", rgb.shape, "tokens", rows, "x", cols, "features", feats.shape,
          "pixel diff", dpx, flush=True)
