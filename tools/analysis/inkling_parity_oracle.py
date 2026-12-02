#!/usr/bin/env python3
"""Reference dumps for tests/test_inkling_parity.cpp (INKLING_ORACLE, IMP_TEST_INKLING_ORACLE).

transformers' Inkling2-Loop on the CPU (BF16; NVFP4 / MXFP8 experts dequantized on load by transformers'
inkling2_loop conversion). Per prompt (sky, paris): <name>_prompt.json {"ids"}, <name>_hidden.npy fp32
[n_apps + 1 = 49, T, H] (output_hidden_states), <name>_logits_last.npy fp32 [unpadded vocab],
<name>_greedy.json {"ids", "margins"}: 48 greedy tokens and the top-1 minus top-2 logit of each step.
2026-11-29: 37 s load, ~1 s per forward, refuses a load with missing / mismatched keys.

  python3 -I inkling_parity_oracle.py <checkpoint dir> <out dir>

Image: python 3.12, torch CPU, transformers main (5.25.0.dev0), HF_HUB_OFFLINE=1.
"""
import sys, os, json, time
import numpy as np, torch
import transformers
from transformers import AutoModelForMultimodalLM, AutoProcessor

mid, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
PROMPTS = {
    "sky": "Why is the sky blue? Answer in two sentences.",
    "paris": "What is the capital of France? Explain briefly how it became the capital.",
}
GREEDY = 48
print("transformers", transformers.__version__, "torch", torch.__version__, flush=True)
tok = AutoProcessor.from_pretrained(mid).tokenizer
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
for name, text in PROMPTS.items():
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
