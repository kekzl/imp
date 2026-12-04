#!/usr/bin/env python3
"""NIAH retrieval-quality bench for KV cache dtypes.

Runs KV-cache configs × contexts × depths × seeds on Qwen3-8B FP8 (SafeTensors),
comparing FP16 / FP8 / NVFP4 / MXFP4-KV. Reports per-(config, ctx) accuracy.

Per-prompt invocation: spawns `docker run imp:test imp-cli ... --prompt-file <P>
--max-tokens <--max-gen-tokens> --temperature 0 --seed 42`. Scores by substring match on
"dolores park" in the generated text (case-insensitive). The needle and
question are fixed.

A run that exits non-zero or times out is FAILED, not a miss: it scores nothing, the summary
counts it per cell, no verdict is drawn over a cell with failures, and the script exits 1.

Prompt size: the haystack is sized by the real token count from an imp-server `/tokenize`
(`--tokenize-url`, a model with --model's tokenizer loaded; CPU only), to within
SIZE_TOLERANCE_TOKENS below the --ctx label. Each result records `prompt_tokens`.

Usage:
  tools/eval/niah/niah_bench.py [--model PATH] [--out DIR] [--smoke] [--tokenize-url URL] \\
      [--config NAME ...] [--ctx N ...] [--depth PCT ...] [--seed N ...]

Note: TurboQuant (tq_qjl_on / tq_qjl_off) configs were removed in Phase 5
(2026-05-17) when TurboQuant was retired.
"""

from __future__ import annotations

import argparse
import dataclasses
import itertools
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

NEEDLE = (
    "The best thing to do in San Francisco is eat a sandwich and "
    "sit in Dolores Park on a sunny day."
)
QUESTION = (
    "\n\nBased only on the text above, answer concisely: what is the "
    "best thing to do in San Francisco?\n\nAnswer:"
)
ANSWER_KEY = "dolores park"  # lowercase substring used by the scorer

CONFIGS = {
    # name           CLI flags                              extra env
    "fp16":         (["--kv-fp16"],                          {}),
    "fp8":          (["--kv-fp8"],                           {}),
    "nvfp4":        (["--kv-nvfp4"],                         {}),
    "mxfp4_kv":     (["--kv-mxfp4"],                         {}),
    # Sparse decode attention (attention.sparse_topk_tokens): retrieval must survive top-k page
    # selection. ngram=false in BOTH arms: prompt-lookup would draft the answer from the needle and
    # verify with FULL attention (spec verify bypasses the sparse path), masking a broken selection.
    "fp8_ng":       (["--kv-fp8", "--set", "speculative.ngram=false"], {}),
    "fp8_sparse4k": (["--kv-fp8", "--set", "speculative.ngram=false",
                      "--set", "attention.sparse_topk_tokens=4096"], {}),
    "fp8_sparse2k": (["--kv-fp8", "--set", "speculative.ngram=false",
                      "--set", "attention.sparse_topk_tokens=2048"], {}),
    # Speculation ON (defaults): verify chunks ride the sparse table too -
    # this arm tests retrieval THROUGH the sparse verify path.
    "fp8_sparse4k_spec": (["--kv-fp8", "--set", "attention.sparse_topk_tokens=4096"], {}),
    # tq_qjl_on / tq_qjl_off removed: TurboQuant retired Phase 5 (2026-05-17)
}
DEFAULT_CTX     = [4096, 16384]
DEFAULT_DEPTHS  = [0.0, 0.25, 0.50, 0.75, 0.95]
DEFAULT_SEEDS   = [0, 1, 2]
DEFAULT_MODEL   = "/m/Qwen3-8B-FP8"  # path inside container; SafeTensors (test models are not GGUF)
DEFAULT_OUT     = str(Path(tempfile.gettempdir()) / "niah_bench")  # sample_results/ is a committed reference
DEFAULT_HOST_MODELS_DIR = str(Path.home() / "models")
DOCKER_IMAGE    = "imp:test"
DEFAULT_TOKENIZE_URL = "http://127.0.0.1:8080/tokenize"
# First sizing guess only. 4 chars/token put 14949-15078 Qwen3-8B tokens in the 16384 cell (E-3).
CHARS_PER_TOKEN_GUESS = 4
SIZE_TOLERANCE_TOKENS = 16  # a sized prompt holds [ctx - 16, ctx] real tokens
# Qwen3-8B is a reasoning model — it emits <think>...</think> before the
# final answer, typically 100-200 tokens of "thinking" preamble. 384 gives
# enough headroom for the reasoning preamble plus a complete answer.
MAX_GEN_TOKENS  = 384
PER_PROMPT_TIMEOUT_S = 90


@dataclasses.dataclass
class Prompt:
    config: str
    ctx_tokens: int
    depth_pct: float
    seed: int
    text: str
    prompt_tokens: int  # real count from the tokenizer, <= ctx_tokens


@dataclasses.dataclass
class Result:
    config: str
    ctx_tokens: int
    depth_pct: float
    seed: int
    prompt_tokens: int
    generated: str
    score: int | None          # 0 or 1; None = the run failed (non-zero exit or timeout)
    wall_s: float
    returncode: int


def build_filler_corpus(path: Path, target_chars: int) -> str:
    """Read filler.txt and cycle/truncate to target_chars."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    if len(raw) >= target_chars:
        return raw[:target_chars]
    return (raw * ((target_chars // len(raw)) + 2))[:target_chars]


def build_prompt(filler: str, ctx_tokens: int, depth_pct: float, seed: int, body_chars: int) -> str:
    """NIAH prompt with body_chars of filler: needle at depth_pct of the body, question appended.

    `seed` rotates the filler start (offset from ctx_tokens, so a longer body extends a shorter one).
    """
    if body_chars <= 0:
        raise ValueError(f"ctx_tokens={ctx_tokens} too small for needle+question")
    nominal = ctx_tokens * CHARS_PER_TOKEN_GUESS - len(NEEDLE) - len(QUESTION)
    offset = (seed * (max(nominal, 0) // 7)) % len(filler) if filler else 0
    body = (filler[offset:] + filler[:offset])[:body_chars]
    depth_chars = int(body_chars * depth_pct)
    return body[:depth_chars] + "\n\n" + NEEDLE + "\n\n" + body[depth_chars:] + QUESTION


def size_prompt(filler: str, ctx_tokens: int, depth_pct: float, seed: int,
                count_tokens: Callable[[str], int],
                tolerance: int = SIZE_TOLERANCE_TOKENS) -> tuple[str, int]:
    """Largest prompt with <= ctx_tokens real tokens, searched on the body length in chars.

    Returns (text, real token count). Stops once the count is within `tolerance` of ctx_tokens.
    """
    def measure(chars: int) -> tuple[str, int]:
        text = build_prompt(filler, ctx_tokens, depth_pct, seed, chars)
        return text, count_tokens(text)

    fixed = len(NEEDLE) + len(QUESTION) + 4
    guess = ctx_tokens * CHARS_PER_TOKEN_GUESS - fixed
    best: tuple[str, int] | None = None
    lo, hi = 0, None  # lo: longest body that fits (0 = none yet), hi: shortest body over budget
    for _ in range(64):
        guess = max(guess, 1)
        text, n = measure(guess)
        if n <= ctx_tokens:
            lo, best = guess, (text, n)
            if ctx_tokens - n <= tolerance:
                break
        else:
            hi = guess
        if hi is not None and hi - lo <= 1:
            break
        # Proportional step on the measured chars/token, kept inside (lo, hi); bisect when stuck.
        nxt = max(int(guess * ctx_tokens / max(n, 1)), 1)
        if hi is not None and not lo < nxt < hi:
            nxt = (lo + hi) // 2
        if nxt == guess:
            nxt = guess + 1 if n <= ctx_tokens else guess - 1
        guess = nxt
    if best is None:
        raise ValueError(f"ctx_tokens={ctx_tokens} too small for needle+question")
    return best


def server_token_counter(url: str, timeout_s: float = 60.0) -> Callable[[str], int]:
    """Token counter backed by imp-server POST /tokenize ({"content": text} -> {"tokens": [...]})."""
    def count(text: str) -> int:
        req = urllib.request.Request(
            url, data=json.dumps({"content": text}).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return len(json.loads(resp.read())["tokens"])
        except (urllib.error.URLError, OSError, ValueError, KeyError) as e:
            raise SystemExit(
                f"niah_bench: cannot count prompt tokens via {url} ({e}). The haystack is sized by "
                "the real token count: start an imp-server whose model shares --model's tokenizer "
                "(e.g. `myos imp start <model>`; /tokenize runs on the CPU) or pass --tokenize-url."
            ) from e
    return count


def run_prompt(prompt: Prompt, model_path: str, host_models_dir: str) -> Result:
    flags, env_extra = CONFIGS[prompt.config]
    docker_env = []
    for k, v in env_extra.items():
        docker_env += ["-e", f"{k}={v}"]
    # The prompt travels as a FILE, not an argv: a single exec argument is
    # capped at ~128 KiB (MAX_ARG_STRLEN), which a 32k-token context exceeds.
    # World-readable dir+file so the container user can traverse /tmp into it.
    pdir = Path(tempfile.mkdtemp(prefix="niah_prompt_"))
    pdir.chmod(0o755)
    pfile = pdir / "prompt.txt"
    pfile.write_text(prompt.text, encoding="utf-8")
    pfile.chmod(0o644)
    cmd = [
        "docker", "run", "--rm", "--gpus", "all",
        "-v", f"{host_models_dir}:/m",
        "-v", f"{pdir}:/pf:ro",
        *docker_env,
        DOCKER_IMAGE,
        "imp-cli",
        "--model", model_path,
        *flags,
        "--prompt-file", "/pf/prompt.txt",
        "--max-tokens", str(MAX_GEN_TOKENS),
        "--temperature", "0",
        "--seed", "42",
        "--max-seq-len", str(prompt.ctx_tokens + MAX_GEN_TOKENS + 256),
    ]
    t0 = time.time()
    try:
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=PER_PROMPT_TIMEOUT_S, check=False,
                errors="replace",  # MXFP4-KV degenerate output can emit invalid UTF-8 bytes
            )
        finally:
            shutil.rmtree(pdir, ignore_errors=True)
        wall = time.time() - t0
        # imp-cli --prompt mode does NOT echo the prompt to stdout, only the generation, and hides
        # <think> tokens: a needle stated only inside the think block scores 0. A failed run
        # (model missing, OOM, refused) is not a retrieval miss: score None.
        if proc.returncode != 0:
            score = None
        else:
            score = 1 if ANSWER_KEY in proc.stdout.lower() else 0
        # For the JSON record's human-readable generated field, keep the
        # tail of stdout (last ~2 KB) so reviewers can spot-check; of stderr when the run failed.
        gen = (proc.stdout if score is not None else proc.stderr)[-2048:].strip()
        return Result(
            config=prompt.config, ctx_tokens=prompt.ctx_tokens,
            depth_pct=prompt.depth_pct, seed=prompt.seed, prompt_tokens=prompt.prompt_tokens,
            generated=gen, score=score, wall_s=wall,
            returncode=proc.returncode,
        )
    except subprocess.TimeoutExpired:
        return Result(
            config=prompt.config, ctx_tokens=prompt.ctx_tokens,
            depth_pct=prompt.depth_pct, seed=prompt.seed, prompt_tokens=prompt.prompt_tokens,
            generated="<TIMEOUT>", score=None, wall_s=time.time() - t0,
            returncode=-1,
        )


def write_summary(results: list[Result], out_path: Path) -> None:
    """Emit a markdown table: rows = configs, cols = ctx lengths, cells = accuracy %."""
    by_cell: dict[tuple[str, int], list[int | None]] = {}
    for r in results:
        by_cell.setdefault((r.config, r.ctx_tokens), []).append(r.score)
    configs = sorted({r.config for r in results}, key=lambda c: list(CONFIGS).index(c))
    ctxs    = sorted({r.ctx_tokens for r in results})
    n_failed = sum(r.score is None for r in results)
    lines = ["# NIAH Phase 2 results", "",
             "Cells = pass-rate over the depth × seed runs that completed; failed runs counted apart.", ""]
    real = {c: [r.prompt_tokens for r in results if r.ctx_tokens == c] for c in ctxs}
    lines += ["Prompt tokens (real, min-max per label): "
              + ", ".join(f"{c}: {min(real[c])}-{max(real[c])}" for c in ctxs), ""]
    head = "| Config | " + " | ".join(f"{c} tokens" for c in ctxs) + " |"
    sep  = "|---|" + "|".join("---:" for _ in ctxs) + "|"
    lines += [head, sep]
    for cfg in configs:
        cells = []
        for ctx in ctxs:
            scores = by_cell.get((cfg, ctx), [])
            done = [s for s in scores if s is not None]
            failed = len(scores) - len(done)
            cell = f"{100*sum(done)/len(done):.1f}%" if done else "—"
            cells.append(cell + (f" ({failed} failed)" if failed else ""))
        lines.append(f"| {cfg} | " + " | ".join(cells) + " |")
    if n_failed:
        lines += ["", f"**{n_failed} of {len(results)} runs FAILED** (non-zero exit or timeout): "
                      "see `generated` in niah_results.json."]

    def cell_pct(cfg: str, ctx: int) -> float:
        ss = by_cell.get((cfg, ctx), [])
        return 100 * sum(ss) / len(ss) if ss else float("nan")

    def cell_complete(cfg: str, ctx: int) -> bool:
        ss = by_cell.get((cfg, ctx), [])
        return bool(ss) and all(s is not None for s in ss)

    # Slice 3 re-run: with the real MXFP4-KV kernel shipped in PR #249, the
    # Key quality question: nvfp4 vs mxfp4_kv (does UE8M0 vs E4M3 scale
    # encoding affect retrieval quality?). TurboQuant configs removed Phase 5.
    # No verdict over a cell with a failed run: all-failed cells used to compare 0 % vs 0 % as PASS.
    verdict_cells = [("nvfp4", 16384), ("mxfp4_kv", 16384)]
    if all(c in by_cell for c in verdict_cells) and not all(cell_complete(*c) for c in verdict_cells):
        lines += ["", "## Path A verdict (16K context, nvfp4 vs mxfp4_kv)",
                  "", "No verdict: a run in these cells failed."]
    elif 16384 in ctxs and all(c in by_cell for c in verdict_cells):
        nvfp4_pct    = cell_pct("nvfp4",    16384)
        mxfp4_kv_pct = cell_pct("mxfp4_kv", 16384)
        delta_pp = mxfp4_kv_pct - nvfp4_pct
        if abs(delta_pp) <= 5:
            verdict = "✅ **PASS** — Path A green-light (Δ within ±5 pp)"
        elif abs(delta_pp) <= 10:
            verdict = "🟡 **PASS WITH CAVEAT** — investigate per-depth pattern (Δ 5-10 pp)"
        else:
            verdict = "❌ **FAIL** — Path A refuted (Δ > 10 pp; UE8M0 scale encoding regresses retrieval)"
        lines += [
            "",
            "## Path A verdict (16K context, nvfp4 vs mxfp4_kv)",
            f"- nvfp4:    {nvfp4_pct:.1f}%",
            f"- mxfp4_kv: {mxfp4_kv_pct:.1f}%",
            f"- Δ = {delta_pp:+.1f} pp",
            "",
            verdict,
        ]

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    global MAX_GEN_TOKENS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--host-models-dir", default=DEFAULT_HOST_MODELS_DIR)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--filler", default="tools/eval/niah/data/filler.txt")
    ap.add_argument("--tokenize-url", default=DEFAULT_TOKENIZE_URL,
                    help="imp-server /tokenize that sizes each prompt to --ctx real tokens; its "
                         "model must share --model's tokenizer (default %(default)s)")
    ap.add_argument("--config", action="append", default=None,
                    help=f"Config(s) to run (default: all of {list(CONFIGS)})")
    ap.add_argument("--ctx", type=int, action="append", default=None)
    ap.add_argument("--depth", type=float, action="append", default=None)
    ap.add_argument("--seed", type=int, action="append", default=None)
    ap.add_argument("--smoke", action="store_true",
                    help="Run 1 prompt (mxfp4_kv, 4K, depth=0.5, seed=0)")
    ap.add_argument("--max-gen-tokens", type=int, default=MAX_GEN_TOKENS,
                    help="Generation budget per prompt (default 384). Qwen3 spends think "
                         "AND answer from it; a cell that exhausts it prints no answer and "
                         "scores 0 even when the needle was retrieved - raise to 768 to "
                         "separate retrieval failures from budget exhaustion.")
    args = ap.parse_args()
    MAX_GEN_TOKENS = args.max_gen_tokens

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    filler = build_filler_corpus(Path(args.filler), target_chars=200_000)
    count_tokens = server_token_counter(args.tokenize_url)
    sized: dict[tuple[int, float, int], tuple[str, int]] = {}  # the text does not depend on config

    def make(c: str, ct: int, d: float, s: int) -> Prompt:
        if (ct, d, s) not in sized:
            sized[(ct, d, s)] = size_prompt(filler, ct, d, s, count_tokens)
        text, n = sized[(ct, d, s)]
        return Prompt(config=c, ctx_tokens=ct, depth_pct=d, seed=s, text=text, prompt_tokens=n)

    if args.smoke:
        prompts = [make("mxfp4_kv", 4096, 0.5, 0)]
    else:
        configs = args.config or list(CONFIGS)
        ctxs    = args.ctx    or DEFAULT_CTX
        depths  = args.depth  or DEFAULT_DEPTHS
        seeds   = args.seed   or DEFAULT_SEEDS
        prompts = [make(c, ct, d, s) for c, ct, d, s in itertools.product(configs, ctxs, depths, seeds)]

    print(f"NIAH bench: {len(prompts)} prompts; output → {out_dir}", file=sys.stderr)
    results: list[Result] = []
    for i, p in enumerate(prompts, 1):
        r = run_prompt(p, args.model, args.host_models_dir)
        results.append(r)
        print(f"[{i:3d}/{len(prompts)}] {p.config:12s} ctx={p.ctx_tokens:>5d} "
              f"real={p.prompt_tokens:>5d} "
              f"depth={p.depth_pct:.2f} seed={p.seed} → "
              f"{'RUN FAILED' if r.score is None else 'PASS' if r.score else 'FAIL'} "
              f"({r.wall_s:.1f}s rc={r.returncode})", file=sys.stderr)

    (out_dir / "niah_results.json").write_text(
        json.dumps([dataclasses.asdict(r) for r in results], indent=2),
        encoding="utf-8",
    )
    write_summary(results, out_dir / "niah_summary.md")
    print(f"Wrote {out_dir}/niah_results.json and niah_summary.md", file=sys.stderr)
    n_failed = sum(r.score is None for r in results)
    if n_failed:
        print(f"niah_bench: {n_failed} of {len(results)} runs failed (non-zero exit or timeout)",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
