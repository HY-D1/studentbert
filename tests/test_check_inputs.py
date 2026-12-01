from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from tools import check_inputs as ci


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


def main() -> None:
    try:
        test_ties_and_duplicates()
        print("ok   test_ties_and_duplicates\n1 passed, 0 failed")
    except Exception as e:  # noqa: BLE001
        print(f"FAIL test_ties_and_duplicates: {e!r}\n0 passed, 1 failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
