from __future__ import annotations

import contextlib
import csv
import io
import random
import statistics as st
import sys
import tempfile
from pathlib import Path

import test_paperC_split_eval as fx

from analysis import paperC_halving_split as hs
from analysis import paperC_split_eval as pse
from analysis import prior_informed_halving as pih
from analysis import regret_compute as rc


def test_ratio_moves_only_the_informed_compute() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        _, qt = fx.load_qt(Path(tmp))
        models = qt.eligible(4)
        built = qt.corrected(models, 0)
        one, four = (qt.decisions(models, "plain", built, q) for q in (1.0, 4.0))
        moved = hs.at_ratio(one, hs.configs(one, 5), 4.0)
        for got, want in zip(moved, hs.configs(four, 5), strict=True):
            assert hs.name(got) == hs.name(want) and got["regret"] == want["regret"]
            assert abs(got["compute_gpu_h"] - want["compute_gpu_h"]) < 1e-9, hs.name(got)


def test_side_of_an_interval() -> None:
    assert [hs.side(x) for x in ((-2, -1), (-1, 0), (0, 1), (1, 2))] == [
        "below zero", "includes zero", "includes zero", "above zero"]


def test_whole_run() -> None:
    boot, splits = rc.BOOT, pse.SPLITS
    rc.BOOT, pse.SPLITS = 50, (1, 2)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fx.make_kt(d, random.Random(1))
            root, qt = fx.load_qt(d)
            sb = rc.studentbert(d / "curves.tsv", d / "pairs.tsv", [d / "t2.jsonl"])
            old, _ = rc.quicktune(root, d / "qs.jsonl", d / "ext.jsonl")
            rec = []
            for b, ds in (("studentbert", sb), ("quicktune", old)):
                orders = pih.random_orders(ds, 10)
                for v in pih.VARIANTS:
                    for eta in (2, 3):
                        for lab, _ in pih.schedules(b, len(ds[0].cands), eta):
                            res = [pih.run_variant(x, v, lab, eta, orders[x.key]) for x in ds]
                            rec.append({"benchmark": b, "variant": v, "factor": eta, "rungs": lab,
                                        "regret": repr(float(sum(r for r, _, _ in res) / len(ds))),
                                        "compute_gpu_h": repr(
                                            st.mean(s for _, s, _ in res) / 3600)})
            fx.write_tsv(d / "halving.tsv", rec)
            left = qt.eligible(4)
            held = pse.held_out(sb, d / "early.tsv")
            new = {s: qt.decisions(left, s, qt.corrected(left, 0)) for s in hs.SCORES}
            fx.write_tsv(d / "split.tsv", [
                {"benchmark": b, "variant": "main", **r} for b, ds in
                (("studentbert", held), ("quicktune", new["shrunk"]))
                for r in pse.evaluate(b, {"shrunk": ds}, False, 10)])
            a = hs.parser().parse_args([
                "--out", str(d / "o"), "--trajectories", str(d / "curves.tsv"), "--pairs",
                str(d / "pairs.tsv"), "--early", str(d / "early.tsv"), "--recorded-split",
                str(d / "split.tsv"), "--recorded-halving", str(d / "halving.tsv"),
                "--quicktune", "memory", "--qt-scores", str(d / "qs.jsonl"), "--qt-extract-log",
                str(d / "ext.jsonl"), "--task2", str(d / "t2.jsonl"), "--orders", "10"])
            a.quicktune = root
            assert "md5" in fx.aborts(hs.run, a), "the pins hold without --no-pin"
            a.no_pin = True
            with contextlib.redirect_stdout(io.StringIO()):
                hs.run(a)
            rows = list(csv.DictReader((d / "o.tsv").read_text().splitlines(), delimiter="\t"))
            assert len(rows) == 4 * 36
            for r in rows:
                if r["variant"] != "I3" or r["schedule"] != "start 1" or r["factor"] != "2":
                    continue
                ds = held if r["benchmark"] == "studentbert" else new[r["score"]]
                res = [pih.halving(x, rc.geometric(1, 2, len(x.cands), x.epochs), 2, x.order,
                                   protect=x.pick) for x in ds]
                assert abs(float(r["regret"]) - st.mean(
                    x.regret(c) for x, (c, _) in zip(ds, res, strict=True))) < 1e-12
                want = st.mean(s + x.static_s for x, (_, s) in zip(ds, res, strict=True)) / 3600
                assert abs(float(r["compute_gpu_h"]) - want) < 1e-12, "scoring is charged"
            text = (d / "o_report.md").read_text()
            assert "nan" not in text and text.count("Regret at matched compute") == 4
            lines = text.splitlines()
            ratio = [x for x in lines if x.startswith("| plain H-score | 8 |")]
            assert len(ratio) == 5
            assert all(sum(map(int, x.split("|")[4:7])) == 6 for x in ratio)
            assert sum("/2 |" in x for x in lines) == 3 * 30
            assert "exists" in fx.aborts(hs.run, a)
            a.out = d / "o2"
            good = (d / "split.tsv").read_text()
            bad = hs.read(d / "split.tsv")
            for r in bad:
                if r["benchmark"] == "studentbert":
                    r["compute_gpu_h"] = repr(float(r["compute_gpu_h"]) + 1e-6)
            fx.write_tsv(d / "split.tsv", bad)
            assert "corrected 12.27" in fx.aborts(hs.run, a)
            (d / "split.tsv").write_text(good)
            rec[-1]["regret"] = repr(float(rec[-1]["regret"]) + 1e-6)
            fx.write_tsv(d / "halving.tsv", rec)
            assert "recorded" in fx.aborts(hs.run, a)
    finally:
        rc.BOOT, pse.SPLITS = boot, splits


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except (Exception, SystemExit) as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
