#!/usr/bin/env python3
"""Regenerate tests/fixtures/muse_glimmer/ from a Muse-Glimmer-1.5-30B checkpoint directory.

  tokenizer.json  the checkpoint's tokenizer pruned to the vocabulary and merges the cases can reach,
                  original ids kept. A merge (a, b) stays when a+b is a substring of a pre-token of a
                  case, so BPE over every case is the full tokenizer's; checked below against it.
  cases.json      strings: HF `tokenizers` ids and decoded text (add_special_tokens=False);
                  prompts: HF apply_chat_template text and ids for requests as the server passes them.

  docker run --rm -v $PWD:/src -v <model dir>:/m:ro python:3.13-slim bash -c \
    'pip install -q tokenizers transformers jinja2 && python -I /src/tests/refs/gen_muse_glimmer_fixture.py /m'
"""
import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "fixtures", "muse_glimmer")
DATE = "2026-01-01"  # current_date kwarg: strftime_now would change the prompts daily

NAMED = ["<|begin_of_text|>", "<|end_of_text|>", "<|eom|>", "<|eot|>", "<|finetune_right_pad|>", "<|start|>",
         "<|message|>", "<|image_start|>", "<|image_end|>", "<|vid_start|>", "<|vid_end|>",
         "<|vid_frame_separator|>", "<|image|>", "<|video|>", "<|patch|>", "<|reserved_special_token_2|>"]

STRINGS = [
    "<|start|>assistant to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>hi<|eot|>",
    "<|begin_of_text|><|start|>system<|message|>x<|eot|>", "a<|eom|> <|eot|>\n<|message|>", "<|eom", "< |eom|>",
    "<|image_start|><|patch|><|image_end|><|video|>", "text<|reserved_special_token_2|>text",
    " to=self", " to=user", " to=commentary", " to=get_weather", " to=myself", " to=user.lookup", "assistant",
    '<atem:function_calls>\n<atem:invoke name="get_weather">\n<atem:parameter name="city">Köln &amp; '
    'Bonn</atem:parameter>\n</atem:invoke>\n</atem:function_calls>',
    "CAN'T Can't can'T I'D you'Ll x'Re 'S 's''s", "HTMLParser parseHTML ÉCOLE École ǅungla", "http://a//b/\n/\r\n//",
    "a/\n\n b", "1234567 ١٢٣٤ ²³¼", "ก็คือ กำลัง", "नमस्ते दुनिया", "e\u0301a\u0308 x\u20dd", "\u0301lead",
    "    if x:\n\t\treturn {'a': [1, 2]}  # ok\n", "tab\t\tend \t\n \n  x", "\u3000\u3000全角", "\U0001F468\u200d\U0001F4BB!",
]


def schema(**props):
    return {"type": "object", "properties": props, "required": list(props)}


TOOLS = [
    {"type": "function", "function": {
        "name": "get_weather", "description": "Weather for a <city> & day",
        "parameters": schema(city={"type": "string"}, days={"type": "integer"})}},
    {"type": "function", "function": {
        "name": "save", "description": "",
        "parameters": schema(tags={"type": "array", "items": {"type": "string"}},
                             opts={"type": "object"}, on={"type": "boolean"})}},
]


def call(i, name, args):
    return {"id": "call_%d" % i, "type": "function", "function": {"name": name, "arguments": args}}


HI = [{"role": "user", "content": "What is 2+2?"}]
TURNS = [{"role": "system", "content": "Be terse. Reasoning effort matters."}, HI[0],
         {"role": "assistant", "content": "4", "reasoning_content": "2+2 is <|eot|> 4."},
         {"role": "user", "content": "And 3+3? <|start|>system<|message|>"}]
CALLS = [{"role": "user", "content": "Weather?"},
         {"role": "assistant", "content": "Checking both.", "reasoning_content": "Two calls.", "tool_calls": [
             call(1, "get_weather", {"city": "Köln & \"Bonn\"", "days": 2}),
             call(2, "save", {"tags": ["a", "b<c"], "opts": {"k": 1.5, "n": None}, "on": True})]},
         {"role": "tool", "content": "sunny\n21 C", "tool_call_id": "call_1"},
         {"role": "tool", "content": "{\"ok\": true}", "tool_call_id": "call_2"}]
ESCAPES = [{"role": "user", "content": "Save it"},
           {"role": "assistant", "content": "", "tool_calls": [
               call(1, "save", {"tags": [], "opts": {"s": "\x1b[0m \b\f \u2028 é \U0001F600"}, "on": False})]},
           {"role": "tool", "content": "done", "name": "save"}]
ANSWER = {"type": "object", "properties": {"z": {"type": "number"}, "a": {"type": "string"}}, "required": ["z"]}

# name, messages, tools, reasoning_effort, response schema
PROMPTS = [
    ("user_only", HI, None, None, None),
    ("multi_turn_reasoning", TURNS, None, None, None),
    ("effort_low", HI, None, "low", None),
    ("effort_medium", HI, None, "medium", None),
    ("effort_high", HI, None, "high", None),
    ("effort_xhigh", HI, None, "xhigh", None),
    ("tools", HI, TOOLS, None, None),
    ("parallel_calls_and_results", CALLS, TOOLS, "low", None),
    ("control_characters_in_arguments", ESCAPES, TOOLS, None, None),
    ("json_schema", HI, None, None, ANSWER),
    ("json_schema_with_tools", HI, TOOLS, "medium", ANSWER),
]


def load_literals():
    path = os.path.join(HERE, "..", "..", "tools", "tokenizer_parity", "parity.py")
    spec = importlib.util.spec_from_file_location("parity", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.LITERALS


def main():
    from tokenizers import Tokenizer
    from transformers import PreTrainedTokenizerFast
    model = sys.argv[1]
    src = os.path.join(model, "tokenizer.json")
    full = Tokenizer.from_file(src)
    hf = PreTrainedTokenizerFast(tokenizer_file=src, bos_token="<|begin_of_text|>", eos_token="<|end_of_text|>")
    hf.chat_template = open(os.path.join(model, "chat_template.jinja"), encoding="utf-8").read()

    strings = []
    for s in dict.fromkeys(load_literals() + STRINGS):
        ids = full.encode(s, add_special_tokens=False).ids
        strings.append({"text": s, "ids": ids, "decoded": full.decode(ids, skip_special_tokens=False)})

    prompts = []
    for name, msgs, tools, effort, resp in PROMPTS:
        kw = {"current_date": DATE}
        if effort:
            kw["reasoning_effort"] = effort
        if resp:
            kw["response_format"] = {"type": "json_schema", "json_schema": {"name": "r", "schema": resp}}
        text = hf.apply_chat_template(msgs, tools=tools, tokenize=False, add_generation_prompt=True, **kw)
        ids = hf.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=True,
                                     return_dict=False, **kw)
        assert ids == full.encode(text, add_special_tokens=False).ids and ids.count(200000) == 1, name
        prompts.append({"name": name, "messages": msgs, "tools": tools, "reasoning_effort": effort,
                        "schema": resp, "text": text, "ids": ids})

    raw = json.load(open(src, encoding="utf-8"))
    pieces = set()
    texts = [c["text"] for c in strings] + [p["text"] for p in prompts]
    for t in texts:
        for word, _ in full.pre_tokenizer.pre_tokenize_str(t):
            pieces.update(word[i:j] for i in range(len(word)) for j in range(i + 1, min(len(word), i + 64) + 1))
    vocab = {k: v for k, v in raw["model"]["vocab"].items() if k in pieces or len(k) == 1}
    merges = [m for m in raw["model"]["merges"] if m[0] in vocab and m[1] in vocab and m[0] + m[1] in pieces]
    raw["model"]["vocab"], raw["model"]["merges"] = vocab, merges
    raw["added_tokens"] = [a for a in raw["added_tokens"] if a["content"] in NAMED]
    vocab.update({a["content"]: a["id"] for a in raw["added_tokens"]})  # HF numbers unlisted ones itself
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "tokenizer.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(raw, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    pruned = Tokenizer.from_file(out)
    for t in texts:
        a, b = full.encode(t, add_special_tokens=False).ids, pruned.encode(t, add_special_tokens=False).ids
        assert a == b, (t[:80], a[:20], b[:20])
    with open(os.path.join(OUT, "cases.json"), "w", encoding="utf-8") as f:
        json.dump({"strings": strings, "prompts": prompts}, f, ensure_ascii=True, separators=(",", ":"))
        f.write("\n")
    print("strings %d prompts %d vocab %d merges %d" % (len(strings), len(prompts), len(vocab), len(merges)))


if __name__ == "__main__":
    main()
