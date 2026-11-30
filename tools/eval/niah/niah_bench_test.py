#!/usr/bin/env python3
"""niah_bench.py against a stub `docker` on PATH (AUDIT_UNCOVERED E-1): no GPU, no image.

A failed imp-cli run must fail the bench (exit 1, no verdict), not score as a retrieval miss:
with every run at rc 4 the old script wrote "PASS, Path A green-light" and exited 0.
Run: python3 tools/eval/niah/niah_bench_test.py (scripts/ci_static_gates.sh, entrypoint group).
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
BENCH = REPO / "tools" / "eval" / "niah" / "niah_bench.py"

# rc 4 = imp-cli's exit code for a model path that does not resolve (#1585). FAIL_ARG picks the
# config that fails; "all" fails every run.
STUB = """#!/bin/sh
if [ "$FAIL_ARG" = all ]; then echo "Failed to resolve model: /m/x" >&2; exit 4; fi
case " $* " in
  *" $FAIL_ARG "*) echo "Failed to resolve model: /m/x" >&2; exit 4 ;;
esac
echo "Sit in Dolores Park."
"""


def run_bench(fail_arg: str) -> tuple[int, str, list[dict]]:
    with tempfile.TemporaryDirectory() as tmp:
        stub = Path(tmp) / "docker"
        stub.write_text(STUB, encoding="utf-8")
        stub.chmod(0o755)
        out = Path(tmp) / "out"
        env = dict(os.environ, PATH=f"{tmp}:{os.environ.get('PATH', '')}", FAIL_ARG=fail_arg)
        proc = subprocess.run(
            [sys.executable, str(BENCH), "--config", "nvfp4", "--config", "mxfp4_kv",
             "--ctx", "16384", "--depth", "0.5", "--seed", "0", "--out", str(out)],
            cwd=REPO, env=env, capture_output=True, text=True, timeout=120, check=False)
        summary = (out / "niah_summary.md").read_text(encoding="utf-8")
        results = json.loads((out / "niah_results.json").read_text(encoding="utf-8"))
        return proc.returncode, summary, results


class NiahBenchExitTest(unittest.TestCase):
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
