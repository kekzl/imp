#!/usr/bin/env python3
# HF fp32 CPU reference for Gemma-4 requests with a picture and / or an audio clip (B-176): the prompt comes
# from the checkpoint's own AutoProcessor.apply_chat_template on one user turn holding the parts in request
# order, then the text (what mixed_e2e.sh sends imp-server), so the reference checks imp's template route end
# to end. Gemma4ForConditionalGeneration fp32 on the processor's tensors. Container only (run_hf_ref.sh), no
# GPU. transformers 5.22.1, torch CPU.
#   hf_mixed_ref.py <model_dir> <image.png> <clip.wav> <out_dir> <max_new_tokens> <tag>=<parts>=<text>...
# <parts>: the media parts in order, i = the picture, a = the clip ("ia", "ai", "a"). Writes out_dir/hf_<tag>.json:
# prompt_tokens, image/audio token counts, first-token top-5 (id, logprob, text), greedy ids and text.
import json
import os
import sys
import wave

sys.path.insert(0, "/pip/site")  # run with python -I: the pip volume is not on PYTHONPATH

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoProcessor  # noqa: E402
from transformers.models.gemma4.image_processing_pil_gemma4 import Gemma4ImageProcessorPil  # noqa: E402
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration  # noqa: E402

model_dir, image_path, wav_path, out_dir = sys.argv[1:5]
max_new = int(sys.argv[5])
cases = [a.split("=", 2) for a in sys.argv[6:]]
if not cases or any(len(c) != 3 or set(c[1]) - {"i", "a"} for c in cases):
    sys.exit("cases: <tag>=<parts of i/a>=<text>")
torch.manual_seed(0)


def read_wav_pcm16(path):
    # imp's WAV front end for PCM16: samples / 32768, mono, 16 kHz (mixed_e2e.sh writes this form).
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1 or w.getframerate() != 16000:
            sys.exit(f"{path}: need PCM16 mono 16 kHz, got {w.getsampwidth() * 8} bit {w.getnchannels()} ch "
                     f"{w.getframerate()} Hz")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


proc = AutoProcessor.from_pretrained(model_dir)
# The PIL image processor, as tools/gemma4v_fixture/gen_ref.py (imp's resize follows it, not torchvision's).
img_cfg = json.load(open(os.path.join(model_dir, "processor_config.json")))["image_processor"]
proc.image_processor = Gemma4ImageProcessorPil(**{k: v for k, v in img_cfg.items() if k != "image_processor_type"})
tok = proc.tokenizer
picture = Image.open(image_path).convert("RGB")
clip = read_wav_pcm16(wav_path)
model = Gemma4ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32).eval()

for tag, parts, text in cases:
    content = [{"type": "image", "image": picture} if p == "i" else {"type": "audio", "audio": clip} for p in parts]
    msgs = [{"role": "user", "content": content + [{"type": "text", "text": text}]}]
    inputs = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                      return_tensors="pt")
    ids = inputs["input_ids"][0].tolist()
    for k in ("pixel_values", "input_features"):
        if k in inputs:
            inputs[k] = inputs[k].float()
    n_img = ids.count(proc.image_token_id)
    n_aud = ids.count(proc.audio_token_id)
    print(f"{tag}: prompt {len(ids)} tokens, image {n_img}, audio {n_aud}", flush=True)
    with torch.no_grad():
        lp = torch.log_softmax(model(**inputs).logits[0, -1].float(), dim=-1)
        top = torch.topk(lp, 5)
        gen = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    new_ids = gen[0, len(ids):].tolist()
    out = {
        "parts": parts,
        "text": text,
        "prompt_tokens": len(ids),
        "image_tokens": n_img,
        "audio_tokens": n_aud,
        "top5": [{"id": int(i), "logprob": float(v), "text": tok.decode([int(i)])}
                 for v, i in zip(top.values, top.indices)],
        "greedy_ids": new_ids,
        "greedy_text": tok.decode(new_ids, skip_special_tokens=True),
    }
    json.dump(out, open(os.path.join(out_dir, f"hf_{tag}.json"), "w"), indent=1)
    print(json.dumps(out["top5"]), flush=True)
    print(f"{tag} greedy:", out["greedy_text"], flush=True)
