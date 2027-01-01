from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
from pathlib import Path

import test_qt_model_level as fx

from analysis import paperC_pca_logme as pl
from analysis import qt_model_level as ml


def aborts(fn, *args) -> str:
    try:
        fn(*args)
    except SystemExit as e:
        return str(e)
    raise AssertionError("no abort")


def test_scores_reproduce_the_recorded_rows() -> None:
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        d = Path(tmp)
        fx.build(d)
        ml.main(["--quicktune", str(d / "qt"), "--features", str(d / "features"), "--scores",
                 str(d / "scores.jsonl"), "--extract-log", str(d / "log.jsonl"), "--out",
                 str(d / "ml")])
        args = ["--quicktune", str(d / "qt"), "--features", str(d / "features"),
                "--extract-log", str(d / "log.jsonl"), "--recorded", str(d / "ml.tsv"), "--out",
                str(d / "o.jsonl")]
        assert "md5" in aborts(pl.main, args)
        pl.main([*args, "--no-pin"])
        rows = [json.loads(x) for x in (d / "o.jsonl").read_text().splitlines()]
        want = ml.pca_scores(d / "features", {f"T{t}": ["a", "b", "d"] for t in range(3)})
        assert len(rows) == 27 and {r["dim"] for r in rows} == {64, 128}
        for r in rows:
            assert r["score"] == want[("logme", r["task"], r["seed"], r["model"])]
            assert r["estimator"] == "logme_pca128" and r["seconds"] > 0 and r["n"] == 200
        assert "exists" in aborts(pl.main, [*args, "--no-pin"])
        rec = list(csv.DictReader((d / "ml.tsv").read_text().splitlines(), delimiter="\t"))
        for r in rec:
            r["regret"] = repr(float(r["regret"]) + 1e-6)
        with (d / "ml.tsv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rec[0]), delimiter="\t", lineterminator="\n")
            w.writeheader()
            w.writerows(rec)
        args[-1] = str(d / "o2.jsonl")
        assert "recorded" in aborts(pl.main, [*args, "--no-pin"])
        assert not (d / "o2.jsonl").exists()


def main() -> None:
    try:
        test_scores_reproduce_the_recorded_rows()
    except (Exception, SystemExit) as e:
        print(f"FAIL test_scores_reproduce_the_recorded_rows: {e!r}\n0 passed, 1 failed")
        sys.exit(1)
    print("ok   test_scores_reproduce_the_recorded_rows\n1 passed, 0 failed")


if __name__ == "__main__":
    main()
