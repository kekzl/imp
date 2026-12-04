#!/usr/bin/env python3
"""niah_bench.py against a stub `docker` on PATH (AUDIT_UNCOVERED E-1): no GPU, no image.

A failed imp-cli run must fail the bench (exit 1, no verdict), not score as a retrieval miss:
with every run at rc 4 the old script wrote "PASS, Path A green-light" and exited 0.
E-3: prompts are sized by a real token count (here a fake /tokenize, words + punctuation), not
4 chars/token, which put 14949-15078 Qwen3-8B tokens in the 16384 cell.
Run: python3 tools/eval/niah/niah_bench_test.py (scripts/ci_static_gates.sh, entrypoint group).
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BENCH = REPO / "tools" / "eval" / "niah" / "niah_bench.py"
FILLER = REPO / "tools" / "eval" / "niah" / "data" / "filler.txt"
sys.path.insert(0, str(BENCH.parent))
import niah_bench  # noqa: E402


def fake_count(text: str) -> int:
    """Non-linear in chars like BPE: ~5 chars per token on the filler, not 4."""
    return len(re.findall(r"\w+|[^\w\s]", text))


class FakeTokenize(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802 (http.server API)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        out = json.dumps({"tokens": [0] * fake_count(body["content"])}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args: object) -> None:
        pass


def start_fake_server() -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), FakeTokenize)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/tokenize"

# rc 4 = imp-cli's exit code for a model path that does not resolve (#1585). FAIL_ARG picks the
# config that fails; "all" fails every run.
STUB = """#!/bin/sh
if [ "$FAIL_ARG" = all ]; then echo "Failed to resolve model: /m/x" >&2; exit 4; fi
case " $* " in
  *" $FAIL_ARG "*) echo "Failed to resolve model: /m/x" >&2; exit 4 ;;
esac
echo "Sit in Dolores Park."
"""


def run_bench_proc(fail_arg: str, tokenize_url: str, out: Path, tmp: str) -> subprocess.CompletedProcess:
    stub = Path(tmp) / "docker"
    stub.write_text(STUB, encoding="utf-8")
    stub.chmod(0o755)
    env = dict(os.environ, PATH=f"{tmp}:{os.environ.get('PATH', '')}", FAIL_ARG=fail_arg)
    return subprocess.run(
        [sys.executable, str(BENCH), "--config", "nvfp4", "--config", "mxfp4_kv",
         "--ctx", "16384", "--depth", "0.5", "--seed", "0", "--out", str(out),
         "--tokenize-url", tokenize_url],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=120, check=False)


def run_bench(fail_arg: str) -> tuple[int, str, list[dict]]:
    srv, url = start_fake_server()
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            proc = run_bench_proc(fail_arg, url, out, tmp)
            summary = (out / "niah_summary.md").read_text(encoding="utf-8")
            results = json.loads((out / "niah_results.json").read_text(encoding="utf-8"))
            return proc.returncode, summary, results
    finally:
        srv.shutdown()
        srv.server_close()


class SizePromptTest(unittest.TestCase):
    """E-3: the prompt holds [ctx - tolerance, ctx] real tokens under a non-4-chars tokenizer."""

    def test_sized_prompt_hits_the_label(self) -> None:
        filler = niah_bench.build_filler_corpus(FILLER, target_chars=200_000)
        tol = niah_bench.SIZE_TOLERANCE_TOKENS
        for ctx in (512, 4096, 16384, 32768):
            for depth, seed in ((0.0, 0), (0.5, 1), (0.95, 2)):
                text, n = niah_bench.size_prompt(filler, ctx, depth, seed, fake_count)
                self.assertEqual(n, fake_count(text))
                self.assertLessEqual(n, ctx, (ctx, depth, seed))
                self.assertGreaterEqual(n, ctx - tol, (ctx, depth, seed))
                self.assertIn(niah_bench.NEEDLE, text)
                self.assertTrue(text.endswith(niah_bench.QUESTION))

    def test_ctx_too_small_raises(self) -> None:
        with self.assertRaises(ValueError):
            niah_bench.size_prompt("filler text " * 100, 8, 0.5, 0, fake_count)


class NiahBenchExitTest(unittest.TestCase):
    def test_tokenize_unreachable_fails_before_any_run(self) -> None:
        srv, url = start_fake_server()
        srv.shutdown()
        srv.server_close()  # the port now refuses
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            proc = run_bench_proc("no-such-flag", url, out, tmp)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("cannot count prompt tokens", proc.stderr)
            self.assertFalse((out / "niah_results.json").exists())

    def test_results_record_real_prompt_tokens(self) -> None:
        rc, summary, results = run_bench("no-such-flag")
        self.assertEqual(rc, 0)
        tol = niah_bench.SIZE_TOLERANCE_TOKENS
        for r in results:
            self.assertGreaterEqual(r["prompt_tokens"], 16384 - tol)
            self.assertLessEqual(r["prompt_tokens"], 16384)
        n = results[0]["prompt_tokens"]
        self.assertIn(f"Prompt tokens (real, min-max per label): 16384: {n}-{n}", summary)

    def test_every_run_failed_exits_1_without_verdict(self) -> None:
        rc, summary, results = run_bench("all")
        self.assertEqual(rc, 1)
        self.assertNotIn("PASS", summary)
        self.assertIn("No verdict", summary)
        self.assertIn("2 of 2 runs FAILED", summary)
        self.assertEqual([r["score"] for r in results], [None, None])
        self.assertTrue(all(r["returncode"] == 4 for r in results))

    def test_one_failed_arm_is_not_a_quality_regression(self) -> None:
        rc, summary, results = run_bench("--kv-mxfp4")
        self.assertEqual(rc, 1)
        self.assertNotIn("FAIL** — Path A refuted", summary)
        self.assertIn("No verdict", summary)
        self.assertEqual(sorted(str(r["score"]) for r in results), ["1", "None"])

    def test_clean_runs_exit_0_with_verdict(self) -> None:
        rc, summary, results = run_bench("no-such-flag")
        self.assertEqual(rc, 0)
        self.assertIn("**PASS**", summary)
        self.assertEqual([r["score"] for r in results], [1, 1])


if __name__ == "__main__":
    # Quiet on success: the gate prints its own ok line.
    buf = io.StringIO()
    prog = unittest.main(exit=False, testRunner=unittest.TextTestRunner(stream=buf))
    if not prog.result.wasSuccessful():
        sys.stderr.write(buf.getvalue())
    sys.exit(0 if prog.result.wasSuccessful() else 1)
