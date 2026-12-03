#!/usr/bin/env python3
"""Agent-transcript calibration and held-out PPL corpora for imp-quantize --calib (roadmap row 130).

Reads recorded agent sessions (Anthropic block format, the files agent_turn_replay.py replays:
`{"messages": [{role, content: [text | thinking | tool_use | tool_result]}]}`) and renders them
the way the model reads them: Qwen3.8 ChatML with <think>, XML tool calls
(<tool_call><function=..><parameter=..>) and <tool_response> blocks (--format qwen-xml), or the
Hermes JSON tool calls of Qwen3 / Qwen3.5 (--format hermes-json).

Split by task, not by session: a session belongs to the group named by its first path component
under the root (familiar-swebench `logs/<instance>/...` -> the SWE-bench instance), and a group is
held out when sha256(group)[0] % --heldout-mod == 0, so adding sessions never moves an old group.
Each side takes a window of whole messages from every group's rendered text, after its first user
message (the task prompt, one shared instruction template; --keep-task-prompt keeps it), until
its share of --calib-chars / --heldout-chars is used.

Outputs are not checked in: they quote repository code and issue text of the recorded tasks.
Stdlib only, run it in a container (`docker run --rm -v ...:ro python:3.13-slim python -I ...`).

Usage:
  make_agent_corpus.py --root DIR --calib-out FILE --heldout-out FILE
                       [--format qwen-xml|hermes-json] [--calib-chars 150000]
                       [--heldout-chars 45000] [--heldout-mod 5] [--max-result-chars 4000]
                       [--keep-task-prompt]
"""
import argparse
import hashlib
import json
import pathlib
import sys


def text_of(content):
    if isinstance(content, str):
        return content
    out = []
    for b in content or []:
        if isinstance(b, dict) and b.get("type") == "text":
            out.append(b.get("text", ""))
        elif isinstance(b, str):
            out.append(b)
    return "\n".join(out)


def render_call(name, args, fmt):
    if fmt == "hermes-json":
        return '<tool_call>\n' + json.dumps({"name": name, "arguments": args}, ensure_ascii=False) + '\n</tool_call>'
    s = "<tool_call>\n<function=" + name + ">\n"
    for k, v in (args or {}).items():
        v = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        s += "<parameter=" + k + ">\n" + v + "\n</parameter>\n"
    return s + "</function>\n</tool_call>"


def render_message(m, fmt, max_result):
    """One message as ChatML; '' for an empty one."""
    role, content = m.get("role"), m.get("content")
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else (content or [])
    if role == "user":
        results = [b for b in blocks if b.get("type") == "tool_result"]
        if results:
            s = "<|im_start|>user"
            for b in results:
                r = text_of(b.get("content"))
                s += "\n<tool_response>\n" + r[:max_result] + "\n</tool_response>"
            return s + "<|im_end|>\n"
        t = text_of(blocks).strip()
        return "<|im_start|>user\n" + t + "<|im_end|>\n" if t else ""
    if role != "assistant":
        return ""
    think = "\n".join(b.get("thinking", "") for b in blocks if b.get("type") == "thinking").strip()
    text = "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
    calls = [render_call(b.get("name", ""), b.get("input", {}), fmt) for b in blocks if b.get("type") == "tool_use"]
    body = text
    for i, c in enumerate(calls):
        body += ("\n\n" if body and i == 0 else ("\n" if i else "")) + c
    return "<|im_start|>assistant\n<think>\n" + think + "\n</think>\n\n" + body + "<|im_end|>\n"


def window(messages, budget):
    out, used = [], 0
    for s in messages:
        if used + len(s) > budget:
            break
        out.append(s)
        used += len(s)
    return "".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, type=pathlib.Path)
    ap.add_argument("--calib-out", required=True, type=pathlib.Path)
    ap.add_argument("--heldout-out", required=True, type=pathlib.Path)
    ap.add_argument("--format", choices=["qwen-xml", "hermes-json"], default="qwen-xml")
    ap.add_argument("--calib-chars", type=int, default=150000)
    ap.add_argument("--heldout-chars", type=int, default=45000)
    ap.add_argument("--heldout-mod", type=int, default=5)
    ap.add_argument("--max-result-chars", type=int, default=4000)
    ap.add_argument("--keep-task-prompt", action="store_true")
    a = ap.parse_args()

    groups = {}
    for f in sorted(a.root.rglob("*.json")):
        rel = f.relative_to(a.root)
        if len(rel.parts) < 2:
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(d, dict) or not isinstance(d.get("messages"), list):
            continue
        msgs = [render_message(m, a.format, a.max_result_chars) for m in d["messages"] if isinstance(m, dict)]
        first = d["messages"][0] if d["messages"] else None
        if not a.keep_task_prompt and msgs and isinstance(first, dict) and first.get("role") == "user":
            msgs = msgs[1:]
        groups.setdefault(rel.parts[0], []).extend(s for s in msgs if s)
    if not groups:
        sys.exit("no session file with a messages list under " + str(a.root))

    held = sorted(g for g in groups if hashlib.sha256(g.encode()).digest()[0] % a.heldout_mod == 0)
    calib = sorted(g for g in groups if g not in held)
    if not held or not calib:
        sys.exit(f"split left a side empty ({len(calib)} calib, {len(held)} held-out groups)")
    for side, names, chars, out in (("calib", calib, a.calib_chars, a.calib_out),
                                    ("heldout", held, a.heldout_chars, a.heldout_out)):
        per = chars // len(names)
        text = "".join(window(groups[g], per) for g in names)
        out.write_text(text, encoding="utf-8")
        digest = hashlib.sha256(text.encode()).hexdigest()
        print(f"{side}: {len(names)} groups, {per} chars each max, wrote {len(text)} chars to {out} sha256 {digest}")
        print(f"  groups: {','.join(names)}")


if __name__ == "__main__":
    main()
