#!/usr/bin/env python3
"""Generate tests/fixtures/gemma4_mixed_prompt.json: HF Gemma4Processor prompts with pictures and audio
clips at their place in their message (B-176).

Each case is one chat (OpenAI-style messages, `{"type": "image"}` / `{"type": "audio"}` parts) rendered by
AutoProcessor.apply_chat_template(tokenize=True, enable_thinking=False) on gemma-4-E4B-it: the template
writes <|image|> / <|audio|> at each part and trims every text part; the processor expands <|image|> to
<|image> + 256 x <|image|> + <image|> (square picture) and <|audio|> to <|audio> + n x <|audio|> + <audio|>
(n from the clip length, HF Gemma4Processor.replace_audio_token). Stored per case: the text with the
pictures expanded and one <|audio|> per clip (what the server's template render produces before its
token-level audio expansion), the audio token count per clip, and the processor's token ids.

Regenerate (no GPU, network for pip):
  docker run --rm -v /srv/models/gemma-4-E4B-it:/m:ro -v $PWD/tests:/t -w /t python:3.12-slim \
    sh -c 'pip install -q transformers==5.22.1 jinja2 tokenizers pillow torch --extra-index-url \
    https://download.pytorch.org/whl/cpu && python -I /t/refs/gen_gemma4_mixed_prompt.py /m /t/fixtures'
"""
import json
import math
import os
import sys

import numpy as np
import transformers
from PIL import Image
from transformers import AutoProcessor

MODEL = sys.argv[1]
OUT = os.path.join(sys.argv[2], "gemma4_mixed_prompt.json")

# Every clip: a 1.0 s 440 Hz tone at 16 kHz (the token count depends on the length only).
CLIP_SAMPLES = 16000

CASES = [
    {
        # Text, picture, clip, text in one user turn: both media at their place, the whitespace beside
        # them trimmed as the template trims every text part.
        "name": "text_image_audio_text",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "  Look at this "}, {"type": "image"},
                                         {"type": "audio"}, {"type": "text", "text": " then answer.\n"}]},
        ],
    },
    {
        # The clip ahead of the picture, no text: prompt order, not kind order.
        "name": "audio_image",
        "messages": [{"role": "user", "content": [{"type": "audio"}, {"type": "image"}]}],
    },
    {
        # Audio alone in the SECOND user turn between text parts: the clip stays in its turn (the old
        # layout prepended it to the first user turn).
        "name": "audio_second_turn",
        "messages": [
            {"role": "system", "content": "You are a careful assistant."},
            {"role": "user", "content": "Hello, can you hear clips?"},
            {"role": "assistant", "content": "Yes, send one."},
            {"role": "user", "content": [{"type": "text", "text": "Listen: "}, {"type": "audio"},
                                         {"type": "text", "text": "What is said?"}]},
        ],
    },
    {
        # The parity layout of MODELS.md#audio: one clip ahead of the text (unchanged by B-176).
        "name": "audio_then_text",
        "messages": [{"role": "user", "content": [{"type": "audio"},
                                                  {"type": "text", "text": "Transcribe the audio."}]}],
    },
]


def clip(n):
    t = np.arange(n, dtype=np.float64) / 16000.0
    return (0.3 * np.sin(2 * math.pi * 440.0 * t)).astype(np.float32)


def main():
    proc = AutoProcessor.from_pretrained(MODEL)
    tok = proc.tokenizer
    img = Image.new("RGB", (64, 64), (220, 30, 30))
    out_cases = []
    for c in CASES:
        msgs = json.loads(json.dumps(c["messages"]))
        for m in msgs:
            if isinstance(m["content"], list):
                for p in m["content"]:
                    if p["type"] == "image":
                        p["image"] = img
                    elif p["type"] == "audio":
                        p["audio"] = clip(CLIP_SAMPLES)
        kw = {"enable_thinking": False}
        text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
        enc = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, **kw)
        ids = enc["input_ids"]
        ids = ids[0] if isinstance(ids[0], list) else ids
        ids = [int(i) for i in ids]
        n_img = text.count(proc.image_token)
        n_soft = ids.count(proc.image_token_id)
        per_image = n_soft // n_img if n_img else 0
        assert n_img == 0 or n_soft == n_img * per_image, (n_img, n_soft)
        # Audio rows per clip: the runs of the audio token between <|audio> and <audio|>, in order.
        boa_id = tok.convert_tokens_to_ids(proc.boa_token)
        audio_tokens, run = [], None
        for i in ids:
            if i == boa_id:
                run = 0
            elif i == proc.audio_token_id and run is not None:
                run += 1
            elif run is not None:
                audio_tokens.append(run)
                run = None
        assert len(audio_tokens) == text.count(proc.audio_token), (audio_tokens, text.count(proc.audio_token))
        with_pads = text.replace(proc.image_token, proc.boi_token + proc.image_token * per_image + proc.eoi_token)
        expanded, rest = "", with_pads
        for n in audio_tokens:
            at = rest.index(proc.audio_token)
            expanded += rest[:at] + proc.boa_token + proc.audio_token * n + proc.eoa_token
            rest = rest[at + len(proc.audio_token):]
        expanded += rest
        again = tok(expanded, add_special_tokens=False)["input_ids"]
        assert again == ids, "expanded text does not tokenize to the processor ids"
        out_cases.append({"name": c["name"], "messages": c["messages"], "per_image": per_image,
                          "audio_tokens": audio_tokens, "text": with_pads, "ids": ids})
        print(c["name"], "tokens", len(ids), "images", n_img, "per_image", per_image, "audio", audio_tokens)
    with open(os.path.join(MODEL, "chat_template.jinja")) as f:
        template = f.read()
    fx = {"source": "gemma-4-E4B-it (local /srv/models), AutoProcessor.apply_chat_template, enable_thinking=False",
          "transformers": transformers.__version__,
          "special": {"boi": proc.boi_token, "image": proc.image_token, "eoi": proc.eoi_token,
                      "boa": proc.boa_token, "audio": proc.audio_token, "eoa": proc.eoa_token,
                      "boi_id": tok.convert_tokens_to_ids(proc.boi_token), "image_id": proc.image_token_id,
                      "eoi_id": tok.convert_tokens_to_ids(proc.eoi_token), "boa_id": boa_id,
                      "audio_id": proc.audio_token_id, "eoa_id": tok.convert_tokens_to_ids(proc.eoa_token),
                      "bos": tok.bos_token, "eos": tok.eos_token},
          "template": template, "cases": out_cases}
    with open(OUT, "w") as f:
        json.dump(fx, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
