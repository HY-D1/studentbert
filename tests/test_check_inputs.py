from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from tools import check_inputs as ci

TOOL = Path(__file__).resolve().parents[1] / "tools" / "check_inputs.py"


def test_ties_and_duplicates() -> None:
    with tempfile.TemporaryDirectory() as t:
        pairs = Path(t) / "pairs.tsv"
        head = "target\test_seed\tfrozen_rank_a\tfrozen_rank_b\thscore_a\thscore_b\n"
        body = "x\t1\t1\t2\t0.5\t0.5\nx\t2\t1\t2\t0.6\t0.5\ny\t1\t2\t3\t0.4\t0.4\n"
        pairs.write_text(head + body)
        assert ci.top_ties(pairs) == [("x", "1")], "a tie below rank 1 does not count"
        js = Path(t) / "s.jsonl"
        rows = [{"task": "a", "model": "m", "seconds": 1.0}, {"task": "a", "model": "m",
                "seconds": 1.0}, {"task": "b", "model": "m", "seconds": 1.0},
                {"task": "b", "model": "m", "seconds": 2.0}, {"task": "c", "model": "m",
                "seconds": 3.0}]
        js.write_text("\n".join(json.dumps(r) for r in rows))
        assert ci.duplicates(js, ("task", "model"), ("seconds",)) == (2, 1)
        assert ci.duplicates(js, ("task", "model"), ("seconds",), {"task": "c"}) == (0, 0)
        kt = Path(t) / "kt.jsonl"
        md = {"n_students_requested": 3000}
        rec = [{"estimator": "hscore", "target": "x", "seed": 1, "candidate": "a.pt",
                "score": s, "metadata": dict(md, **extra)}
               for s, extra in ((0.1, {}), (0.1, {}), (0.2, {}), (0.3, {"score_split": "val"}))]
        kt.write_text("\n".join(json.dumps(r) for r in rec))
        assert ci.kt_duplicates([kt]) == (1, 1), "a val-split score is a different key"
        kt2 = Path(t) / "kt2.jsonl"
        kt2.write_text(json.dumps(dict(rec[0], score=0.15)))
        got = ci.kt_conflicts([kt, kt2])
        assert [(f, n) for f, n, _ in got] == [(("kt.jsonl", "kt2.jsonl"), 1)], got
        assert abs(got[0][2] - 0.1) < 1e-12


def test_exit_code_is_1_only_when_a_check_fails() -> None:
    with tempfile.TemporaryDirectory() as d:
        t = Path(d)
        head = "target\test_seed\tfrozen_rank_a\tfrozen_rank_b\thscore_a\thscore_b\n"
        (t / "pairs.tsv").write_text(head + "x\t1\t1\t2\t0.6\t0.5\n")
        nlp = {"estimator": "hscore", "task": "a", "pooling": "cls", "seed": 1, "model": "m"}
        (t / "nlp.jsonl").write_text(json.dumps(nlp))
        (t / "qt.jsonl").write_text(json.dumps({"estimator": "e", "task": "a", "seed": 1,
                                                "model": "m", "score": 0.1}))
        (t / "log.jsonl").write_text(json.dumps({"task": "a", "model": "m", "seconds": 1.0}))
        args = [sys.executable, str(TOOL), "--pairs", "pairs.tsv", "--nlp-scores", "nlp.jsonl",
                "--qt-scores", "qt.jsonl", "--qt-extract-log", "log.jsonl"]
        r = subprocess.run(args, cwd=t, capture_output=True, text=True, timeout=30)
        assert r.returncode == 0 and "ABORT" not in r.stderr, (r.stdout, r.stderr)
        (t / "pairs.tsv").write_text(head + "x\t1\t1\t2\t0.5\t0.5\n")
        r = subprocess.run(args, cwd=t, capture_output=True, text=True, timeout=30)
        assert r.returncode == 1 and "ABORT: 1 check(s)" in r.stderr, (r.stdout, r.stderr)
        assert "tie at rank 1: 1" in r.stdout, "the report is still printed"
        (t / "pairs.tsv").write_text(head + "x\t1\t1\t2\t0.6\t0.5\n")
        (t / "qt.jsonl").write_text(2 * (json.dumps({"estimator": "e", "task": "a", "seed": 1,
                                                     "model": "m", "score": 0.1}) + "\n"))
        r = subprocess.run(args, cwd=t, capture_output=True, text=True, timeout=30)
        assert r.returncode == 0 and "duplicate keys 1, with differing values 0" in r.stdout, (
            r.stdout, r.stderr)
        (t / "qt.jsonl").write_text("\n".join(json.dumps({"estimator": "e", "task": "a",
                                                          "seed": 1, "model": "m", "score": v})
                                              for v in (0.1, 0.2)) + "\n")
        r = subprocess.run(args, cwd=t, capture_output=True, text=True, timeout=30)
        assert r.returncode == 1 and "with differing values 1" in r.stdout, (r.stdout, r.stderr)


def main() -> None:
    tests = [test_ties_and_duplicates, test_exit_code_is_1_only_when_a_check_fails]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
