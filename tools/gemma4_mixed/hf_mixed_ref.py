#!/usr/bin/env python3
# HF fp32 CPU reference for one Gemma-4 request with a picture and an audio clip (B-176):
# Gemma4ForConditionalGeneration on the prompt imp-server renders (ChatTemplate::apply_with_image + the
# audio placeholders: <bos><|turn>user\n <|image> img x N <image|> \n<|audio|>{text}<turn|>\n<|turn>model\n,
# the audio placeholder expanded to <boa> aud x M <eoa>), so token ids match and logits compare.
# Container only (run_hf_ref.sh), no GPU. transformers 5.22.1, torch CPU.
#   hf_mixed_ref.py <model_dir> <image.png> <clip.wav> <text> <out.json> [max_new_tokens]
# Writes prompt_tokens, image/audio token counts, first-token top-5 (id, logprob, text), greedy text.
import json
import os
import sys
import wave

sys.path.insert(0, "/pip/site")  # run with python -I: the pip volume is not on PYTHONPATH

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402
from transformers.models.gemma4.configuration_gemma4 import Gemma4Config  # noqa: E402
from transformers.models.gemma4.feature_extraction_gemma4 import Gemma4AudioFeatureExtractor  # noqa: E402
from transformers.models.gemma4.image_processing_pil_gemma4 import Gemma4ImageProcessorPil  # noqa: E402
from transformers.models.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration  # noqa: E402

model_dir, image_path, wav_path, text, out_path = sys.argv[1:6]
max_new = int(sys.argv[6]) if len(sys.argv) > 6 else 48
torch.manual_seed(0)


def read_wav_pcm16(path):
    # imp's WAV front end for PCM16: samples / 32768, mono, 16 kHz (mixed_e2e.sh writes this form).
    with wave.open(path, "rb") as w:
        if w.getsampwidth() != 2 or w.getnchannels() != 1 or w.getframerate() != 16000:
            sys.exit(f"{path}: need PCM16 mono 16 kHz, got {w.getsampwidth() * 8} bit {w.getnchannels()} ch "
                     f"{w.getframerate()} Hz")
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


def audio_soft_tokens(mask):
    # HF Gemma4Processor.replace_audio_token: the mask through two stride-2 convs.
    t = len(mask)
    for _ in range(2):
        t_out = (t + 2 - 3) // 2 + 1
        mask = mask[::2][:t_out]
        t = len(mask)
    return int(mask.sum())


proc_all = json.load(open(os.path.join(model_dir, "processor_config.json")))
img_cfg = {k: v for k, v in proc_all["image_processor"].items() if k != "image_processor_type"}
fe_cfg = {k: v for k, v in proc_all.get("feature_extractor", {}).items() if k != "feature_extractor_type"}
img = Gemma4ImageProcessorPil(**img_cfg)([Image.open(image_path).convert("RGB")], return_tensors="pt")
fe = Gemma4AudioFeatureExtractor(**fe_cfg)([read_wav_pcm16(wav_path)], return_tensors="pt")
n_img = int(img["num_soft_tokens_per_image"][0])
n_aud = audio_soft_tokens(fe["input_features_mask"][0].numpy())

cfg = Gemma4Config.from_pretrained(model_dir)
tc = cfg.text_config
print("use_bidirectional_attention", getattr(tc, "use_bidirectional_attention", None), flush=True)
tok = AutoTokenizer.from_pretrained(model_dir)


def tid(s):
    i = tok.convert_tokens_to_ids(s)
    if i is None or i == tok.unk_token_id:
        sys.exit(f"tokenizer has no {s}")
    return i


def enc(s):
    return tok.encode(s, add_special_tokens=False)


turn, turn_end = tid("<|turn>"), tid("<turn|>")
boi, img_id, eoi = tid("<|image>"), tid("<|image|>"), tid("<image|>")
boa, aud_id, eoa = tid("<|audio>"), tid("<|audio|>"), tid("<audio|>")
if (img_id, aud_id, boa, eoa) != (cfg.image_token_id, cfg.audio_token_id, cfg.boa_token_id, cfg.eoa_token_id):
    sys.exit("token ids disagree with config.json")

body = []
for t in enc("\n<|audio|>" + text):  # imp: tok.encode("\n" + content), content = audio pad + text
    body += [boa] + [aud_id] * n_aud + [eoa] if t == aud_id else [t]
ids = ([tok.bos_token_id, turn] + enc("user\n") + [boi] + [img_id] * n_img + [eoi] + body + [turn_end] + enc("\n") +
       [turn] + enc("model\n"))
print(f"prompt {len(ids)} tokens, image {n_img}, audio {n_aud}", flush=True)

model = Gemma4ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32).eval()
inputs = {
    "input_ids": torch.tensor([ids]),
    "attention_mask": torch.ones(1, len(ids), dtype=torch.long),
    "pixel_values": img["pixel_values"].float(),
    "image_position_ids": img["image_position_ids"],
    "input_features": fe["input_features"].float(),
    "input_features_mask": fe["input_features_mask"],
}
with torch.no_grad():
    logits = model(**inputs).logits[0, -1].float()
    lp = torch.log_softmax(logits, dim=-1)
    top = torch.topk(lp, 5)
    gen = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
new_ids = gen[0, len(ids):].tolist()
out = {
    "prompt_tokens": len(ids),
    "image_tokens": n_img,
    "audio_tokens": n_aud,
    "top5": [{"id": int(i), "logprob": float(v), "text": tok.decode([int(i)])} for v, i in zip(top.values, top.indices)],
    "greedy_ids": new_ids,
    "greedy_text": tok.decode(new_ids, skip_special_tokens=True),
}
json.dump(out, open(out_path, "w"), indent=1)
print(json.dumps(out["top5"]), flush=True)
print("greedy:", out["greedy_text"], flush=True)
