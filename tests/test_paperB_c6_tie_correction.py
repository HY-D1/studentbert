from __future__ import annotations

import contextlib
import io
import sys
import tempfile
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

from analysis import paperB_c6_posthoc as ph
from analysis import paperB_c6_tie_correction as tc
from analysis import paperB_c6_vision as cv
from tests import test_paperB_c6_vision as fx

VIT, CNX = (k[2] for k in tc.CASES)
T1 = {(VIT, 1e-5): {1: (1699, 3384), 2: (1701, 3391), 42: (1700, 3385)},
      (VIT, 3e-5): {1: (1700, 3386), 2: (1699, 3389), 42: (1701, 3388)},
      (CNX, 1e-5): {1: (1694, 3382), 2: (1698, 3388), 42: (1702, 3386)},
      (CNX, 3e-5): {1: (1696, 3388), 2: (1699, 3390), 42: (1699, 3390)}}


def quiet(fn, *a):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a)


def runs_of(model: str, worst: int = 1690) -> dict:
    runs = {}
    for lr in cv.LRS["hetero"]:
        for s in cv.SEEDS:
            v, t = T1.get((model, lr), {}).get(s, (worst, 3300))
            runs[("bloodmnist", model, lr, s)] = {"val": 100.0 * v / 1712, "n_val": 1712,
                                                  "test": 100.0 * t / 3421}
    return runs


def test_exact_ties_take_the_smaller_rate() -> None:
    for m, total in ((VIT, 10160), (CNX, 10156)):
        runs = runs_of(m)
        old = cv.gold_cell(runs, "bloodmnist", m, "hetero")
        new = tc.gold_cell(runs, "bloodmnist", m, "hetero")
        assert old["lr"] == 3e-5 and not old["edge"], old
        assert new["lr"] == 1e-5 and new["edge"], new
        assert new["val"] == old["val"]
        assert abs(new["mean"] - 100 * total / 3 / 3421) < 1e-9
        assert new[42] == runs[("bloodmnist", m, 1e-5, 42)]["test"]


def test_one_image_more_is_not_a_tie() -> None:
    runs = runs_of(VIT)
    runs[("bloodmnist", VIT, 3e-5, 2)]["val"] = 100.0 * 1700 / 1712
    assert tc.gold_cell(runs, "bloodmnist", VIT, "hetero")["lr"] == 3e-5


def test_impossible_counts_stop() -> None:
    assert tc.count(100.0 * 1699 / 1712, 1712, "x") == 1699
    assert "not a whole number" in fx.aborts(tc.count, 99.2, 1712, "x")
    runs = runs_of(VIT)
    runs[("bloodmnist", VIT, 1e-4, 1)]["n_val"] = 1711
    assert "number of validation images" in fx.aborts(tc.gold_cell, runs, "bloodmnist", VIT, "hetero")


def test_only_the_two_cases_may_change() -> None:
    def row(lr: str, k: int) -> dict:
        v = 100.0 * k / 3421
        return {"lr": lr, "gold_mean": repr(v), **{f"gold_seed{s}": repr(v) for s in cv.SEEDS}}

    other = ("hetero", "bloodmnist", "a")
    old = {**{k: row("3e-05", 3390 + i) for i, k in enumerate(tc.CASES)}, other: row("1e-05", 3300)}
    new = {**{k: row("1e-05", 3380 + i) for i, k in enumerate(tc.CASES)}, other: row("1e-05", 3300)}
    frozen = {("hetero", "bloodmnist"): {k[2]: {"n_test": 3421} for k in new}}
    assert tc.check_gold(old, new, frozen)[other] == (9900, 10263)
    assert "expected" in fx.aborts(tc.check_gold, old, {**new, other: row("1e-05", 3301)}, frozen)
    assert "expected" in fx.aborts(tc.check_gold, old, old, frozen)
    broken = {**row("1e-05", 3380), "gold_mean": "98.8"}
    first = next(iter(tc.CASES))
    clash = {**new, other: row("1e-05", 3380)}
    assert "equal test totals" in fx.aborts(tc.check_gold, {**old, other: clash[other]},
                                            {**clash, first: broken}, frozen)


def test_changes_pairs_lines_under_their_heading() -> None:
    old = ["# T", f"- in: {'a' * 32}", "- Command: x", "## One", "| k | v |", "|---|---|",
           "| a | 1 |", "| b | 2 |", "", "- note 5"]
    new = ["# T", f"- in: {'b' * 32}", "- Command: y", "## One", "| k | v |", "|---|---|",
           "| a | 1 |", "| b | 3 |", "", "- note 6"]
    rows, n = tc.changes(old, new)
    assert n == 8 and rows == [("One", "| k | v |", "| b | 2 |", "| b | 3 |"),
                               ("One", "", "- note 5", "- note 6")], rows
    text = tc.show(rows)
    assert "| version | k | v |" in text and "|---|---|---|" in text, text
    assert "| recorded | b | 2 |" in text and "| corrected | b | 3 |" in text
    assert "- recorded: note 5" in text and "- corrected: note 6" in text
    assert tc.changes(old, old) == ([], 8)
    assert "other lines" in fx.aborts(tc.changes, old, new[:-1])


def test_main_changes_only_what_uses_the_two_golds() -> None:
    with tempfile.TemporaryDirectory() as tmp, patch.object(fx, "N", 107):
        d, rec = Path(tmp), Path(tmp) / "recorded"
        runs, frozen, pub = fx.build(d)
        mean = {p: sum(100.0 * float(k) / 107 for k in p) / 3 for p in permutations((90, 93, 97))}
        low, high = min(mean, key=mean.get), max(mean, key=mean.get)
        assert mean[low] < mean[high]
        for _, t, m in tc.CASES:
            for lr, val, test in ((1e-5, low, 50), (3e-5, high, 80), (1e-4, (80, 80, 80), 20)):
                for s, v in zip(cv.SEEDS, val, strict=True):
                    fx.write_run(runs, t, m, "hetero", lr, s, v, test + s % 3)
        quiet(cv.main, ["--runs", str(runs), "--frozen", str(frozen), "--published", str(pub),
                        "--out", str(rec / "paperB_c6_vision"), "--no-pin"])
        quiet(ph.main, ["--gold", str(rec / tc.GOLD[0]), "--frozen", str(frozen), "--out",
                        str(rec / "paperB_c6_posthoc_report.md"), "--no-pin"])
        seen = {}

        def stub(name: str, flag: str):
            def run(argv: list[str]) -> None:
                gold = Path(argv[argv.index(flag) + 1])
                seen[name] = (cv.md5(gold), tc.c7.C6_GOLD_MD5, tc.sn.PINNED["c6_gold"],
                              tc.c7.C6_TABLE_MD5, tc.sn.PINNED["c6_table"], ph.GOLD_MD5)
                stem = Path(argv[argv.index("--out") + 1])
                stem.with_name(stem.name + "_report.md").write_text(f"# {name}\nsame\n")
            return run

        for name in ("paperB_c7_estimators", "paperB_stats_new"):
            (rec / f"{name}_report.md").write_text(f"# {name}\nsame\n")
        argv = ["--runs", str(runs), "--frozen", str(frozen), "--published", str(pub),
                "--c7-scores", "x", "--lead-logs", "x", "--c4-values", "x", "--c4-rankings", "x",
                "--c5-runs", "x", "--c5-targets", "x", "--recorded", str(rec), "--out",
                str(d / "new"), "--no-pin"]
        before = (ph.GOLD_MD5, tc.c7.C6_GOLD_MD5, dict(tc.sn.PINNED), cv.gold_cell)
        with (patch.object(tc.c7, "main", stub("paperB_c7_estimators", "--gold")),
              patch.object(tc.sn, "main", stub("paperB_stats_new", "--c6-gold"))):
            quiet(tc.main, argv)
        assert before == (ph.GOLD_MD5, tc.c7.C6_GOLD_MD5, dict(tc.sn.PINNED), cv.gold_cell)
        g, t = cv.md5(d / "new" / tc.GOLD[0]), cv.md5(d / "new" / "paperB_c6_vision.tsv")
        assert seen["paperB_c7_estimators"] == seen["paperB_stats_new"] == (g, g, g, t, t, g), seen
        text = (d / "new" / "correction.md").read_text()
        assert "## Section 14.15: 0 of 2 lines change" in text
        rows = [x for x in text.splitlines() if x.startswith(("| recorded", "| corrected"))]
        assert rows and all("bloodmnist" in x for x in rows), rows
        assert any("1e-05" in x and "of 12" in x for x in rows), rows
        assert "exists" in fx.aborts(tc.main, argv)
        assert "expected" in fx.aborts(tc.main, [*argv[:-2], str(d / "pinned")])


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"ok   {t.__name__}")
        except (AssertionError, SystemExit, Exception) as e:
            failed += 1
            print(f"FAIL {t.__name__}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
