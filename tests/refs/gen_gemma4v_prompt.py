#!/usr/bin/env python3
"""Generate tests/fixtures/gemma4v_prompt.json: HF Gemma4Processor prompts with pictures (B-177)
and the enable_thinking switch both ways, with and without tools (B-178).

Each case is one chat (OpenAI-style messages, `{"type": "image"}` parts) rendered by
AutoProcessor.apply_chat_template(tokenize=True) on gemma-4-E4B-it: the model's own Jinja
template puts <|image|> at each image part, the processor expands it to
<|image> + 256 x <|image|> + <image|> (a square picture: HF keeps the aspect ratio, 256 soft
tokens for any square). Stored: the template, the expanded prompt text and its token ids.

Regenerate (no GPU, network for pip):
  docker run --rm -v /srv/models/gemma-4-E4B-it:/m:ro -v $PWD/tests:/t -w /t python:3.12-slim \
    sh -c 'pip install -q transformers==5.22.1 jinja2 tokenizers pillow torch --extra-index-url \
    https://download.pytorch.org/whl/cpu && python -I /t/refs/gen_gemma4v_prompt.py /m /t/fixtures'
"""
import json
import os
import sys

import transformers
from PIL import Image
from transformers import AutoProcessor

MODEL = sys.argv[1]
OUT = os.path.join(sys.argv[2], "gemma4v_prompt.json")

TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string", "description": "City name"}},
            "required": ["city"],
        },
    },
}]

CASES = [
    {
        # B-177 acceptance shape: system, a text turn, the picture in the SECOND user turn,
        # tools declared, thinking on (all three were a 400 on the mmproj prompt).
        "name": "image_second_turn_tools_thinking",
        "messages": [
            {"role": "system", "content": "You are a careful assistant."},
            {"role": "user", "content": "Hello, can you see pictures?"},
            {"role": "assistant", "content": "Yes, send one."},
            {"role": "user", "content": [{"type": "image"},
                                         {"type": "text", "text": "What color is this square?"}]},
        ],
        "tools": TOOLS,
        "enable_thinking": True,
    },
    {
        # Two pictures between text parts: the template trims every text part, so the
        # whitespace next to a picture goes.
        "name": "two_images_between_text",
        "messages": [
            {"role": "user", "content": [{"type": "text", "text": "  Compare  "}, {"type": "image"},
                                         {"type": "text", "text": " and "}, {"type": "image"},
                                         {"type": "text", "text": "which is red?\n"}]},
        ],
        "tools": None,
        "enable_thinking": False,
    },
    {
        # B-178: the first case with thinking off. imp rendered it as thinking on (377 tokens both).
        "name": "image_second_turn_tools_no_thinking",
        "messages": [
            {"role": "system", "content": "You are a careful assistant."},
            {"role": "user", "content": "Hello, can you see pictures?"},
            {"role": "assistant", "content": "Yes, send one."},
            {"role": "user", "content": [{"type": "image"},
                                         {"type": "text", "text": "What color is this square?"}]},
        ],
        "tools": TOOLS,
        "enable_thinking": False,
    },
    {
        # B-178: a text request without tools asking for thinking (the template default is off).
        "name": "text_thinking",
        "messages": [{"role": "user", "content": "Why is the sky blue?"}],
        "tools": None,
        "enable_thinking": True,
    },
]


def main():
    proc = AutoProcessor.from_pretrained(MODEL)
    tok = proc.tokenizer
    img = Image.new("RGB", (64, 64), (220, 30, 30))
    path = "/tmp/gemma4v_square.png"
    img.save(path)
    out_cases = []
    for c in CASES:
        msgs = json.loads(json.dumps(c["messages"]))
        for m in msgs:
            if isinstance(m["content"], list):
                for p in m["content"]:
                    if p["type"] == "image":
                        p["path"] = path
        kw = {"enable_thinking": c["enable_thinking"]}
        if c["tools"]:
            kw["tools"] = c["tools"]
        text = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
        enc = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                       return_dict=True, **kw)
        ids = enc["input_ids"]
        ids = ids[0] if isinstance(ids[0], list) else ids
        ids = [int(i) for i in ids]
        n_img = text.count(proc.image_token)
        n_soft = ids.count(proc.image_token_id)
        assert n_soft == 0 if n_img == 0 else n_soft % n_img == 0, (n_img, n_soft)
        per_image = n_soft // n_img if n_img else 0
        expanded = text.replace(proc.image_token,
                                proc.boi_token + proc.image_token * per_image + proc.eoi_token)
        again = tok(expanded, add_special_tokens=False)["input_ids"]
        assert again == ids, "expanded text does not tokenize to the processor ids"
        out_cases.append({"name": c["name"], "messages": c["messages"], "tools": c["tools"],
                          "enable_thinking": c["enable_thinking"], "per_image": per_image,
                          "text": expanded, "ids": ids})
        print(c["name"], "tokens", len(ids), "images", n_img, "per_image", per_image)
    with open(os.path.join(MODEL, "chat_template.jinja")) as f:
        template = f.read()
    fx = {"source": "gemma-4-E4B-it (local /srv/models), AutoProcessor.apply_chat_template",
          "transformers": transformers.__version__,
          "special": {"boi": proc.boi_token, "image": proc.image_token, "eoi": proc.eoi_token,
                      "boi_id": tok.convert_tokens_to_ids(proc.boi_token),
                      "image_id": proc.image_token_id,
                      "eoi_id": tok.convert_tokens_to_ids(proc.eoi_token),
                      "bos": tok.bos_token, "eos": tok.eos_token},
          "template": template, "cases": out_cases}
    with open(OUT, "w") as f:
        json.dump(fx, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
