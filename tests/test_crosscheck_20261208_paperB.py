from __future__ import annotations

import contextlib
import hashlib
import io
import random
import sys
import tempfile
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction as F
from pathlib import Path

from analysis import crosscheck_20261208_paperB as x
from analysis import paperB_stats as pb


def aborts(fn, *a, **k) -> str:
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            fn(*a, **k)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def test_tie_detector() -> None:
    assert x.is_tie(F(4055, 1000), 2)
    assert x.is_tie(F(163, 200), 2)
    assert x.is_tie(F(-5825, 1000), 2)
    assert x.is_tie(F(1, 2), 0)
    assert not x.is_tie(F(4054, 1000), 2)
    assert not x.is_tie(F(81, 100), 2)
    assert not x.is_tie(F(1, 3), 2)
    assert not x.is_tie(F(4055, 1000), 3)
    assert not x.is_tie(F(4.055), 2)


def test_rounding_rule() -> None:
    assert x.rnd(F(4055, 1000), 2) == "4.06"
    assert x.rnd(F(-5825, 1000), 2, True) == "-5.83"
    assert x.rnd(F(2035, 1000), 2) == "2.04"
    assert x.rnd(F(1725, 1000), 2, True) == "+1.73"
    assert x.rnd(F(-1, 1000), 2, True) == "+0.00"
    assert x.rnd(F(0), 4) == "0.0000"
    assert x.rnd(F(1, 3), 6) == "0.333333"
    assert x.rnd(F(2, 3), 2) == "0.67"
    assert x.rnd(F(-2, 3), 12, True) == "-0.666666666667"
    rng = random.Random(1)
    for _ in range(500):
        n = rng.randint(-10 ** 6, 10 ** 6)
        k = rng.randint(0, 5)
        v = F(n, 10 ** k)
        want = Decimal(n).scaleb(-k).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        want = abs(want) if want == 0 else want
        assert x.rnd(v, 2) == str(want), (v, x.rnd(v, 2), want)


def test_float_print_differs_from_rule() -> None:
    stored = 4.054999999999994
    assert f"{stored:.2f}" == "4.05" and pb.q(stored, "0.01") == "4.05"
    assert x.rnd(F(4055, 1000), 2) == "4.06"


def test_tie_row() -> None:
    r = x.tie_row("PB-6", "14.4", "t", "row", "col", F(-5825, 1000), -5.824999999999999,
                  "-5.82", "-5.82", sign=True)
    assert r["rule"] == "-5.83" and r["printed"] == "-5.82"
    assert "not an exact tie" in aborts(x.tie_row, "PB-6", "14.4", "t", "row", "col",
                                        F(5824, 1000), 5.824, "5.82", "5.82")
    assert "RESULTS.md" in aborts(x.tie_row, "PB-6", "14.4", "t", "row", "col",
                                  F(5825, 1000), 5.825, "5.83", "5.82")
    assert "exact" in aborts(x.tie_row, "PB-6", "14.4", "t", "row", "col", F(5825, 1000), 5.9,
                             "5.82", "5.82")
    assert "already follows" in aborts(x.tie_row, "PB-6", "14.4", "t", "row", "col",
                                       F(5825, 1000), 5.825, "5.83", "5.83")


def test_auroc_exact() -> None:
    recs = [{"y": 1, "s": 0.3}, {"y": 1, "s": 0.1}, {"y": 0, "s": 0.1}, {"y": 0, "s": -0.2}]
    assert x.auroc_exact(recs, "s") == F(7, 8)


def test_leave_one_out() -> None:
    recs = [{"group": "a", "v": F(1)}, {"group": "a", "v": F(3)}, {"group": "b", "v": F(2)},
            {"group": "c", "v": F(7, 2)}]
    vals = x.loo(recs, "v", pb.m_mean)
    assert vals == {"a": F(11, 4), "b": F(5, 2), "c": F(2)}
    assert x.extreme(vals, "lower") == ("c", F(2))
    assert x.extreme(vals, "upper") == ("a", F(11, 4))


def test_count_negatives() -> None:
    ev = {("t", "src:a"): "negative", ("t", "src:b"): "spans zero", ("t", "scratch"): ""}
    bd = {("t", "src:a"): "negative", ("t", "src:b"): "negative", ("t", "scratch"): ""}
    rows = [{"estimator": "e", "view": "pretrained", "target": "t", "choice": c,
             "negative_choice": n} for c, n in (("src:a", "True"), ("src:b", "False"),
                                                ("scratch", "False"))]
    assert x.count_negatives(rows, ev, bd) == {("e", "pretrained"): [3, 1, 1, 2]}
    rows[1]["negative_choice"] = "True"
    assert "stored negative picks" in aborts(x.count_negatives, rows, ev, bd)
    rows[1]["negative_choice"] = "yes"
    assert "negative_choice" in aborts(x.count_negatives, rows, ev, bd)


def test_overwrite_refusal() -> None:
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "report.md"
        out.write_text("old\n")
        msg = aborts(x.main, ["--code-root", d, "--task4-root", d, "--frozen-root", d,
                              "--out", str(out)])
        assert "exists" in msg
        assert out.read_text() == "old\n"


def test_pin_mismatch_aborts() -> None:
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "executions.tsv"
        f.write_text("x\n")
        h = hashlib.md5(b"x\n").hexdigest()
        assert "md5" in aborts(x.check_pins, [("code root executions.tsv", f, "0" * 32)], False)
        assert x.check_pins([("code root executions.tsv", f, "0" * 32)], True) == [
            f"code root executions.tsv {h}"]
        assert x.check_pins([("code root executions.tsv", f, h)], False) == [
            f"code root executions.tsv {h}"]
        assert "missing input" in aborts(x.check_pins, [("gone", Path(d) / "gone", h)], True)


def test_main_aborts_on_pinned_input() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for (r, rel), _ in x.PINNED.items():
            p = root / r / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("synthetic\n")
        msg = aborts(x.main, ["--code-root", str(root / "code"), "--task4-root",
                              str(root / "task4"), "--frozen-root", str(root / "frozen"),
                              "--out", str(root / "r.md")])
        assert "md5" in msg and "expected" in msg
        assert not (root / "r.md").exists()


def test_tree_digest() -> None:
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        pairs = root / "pairs.tsv"
        pairs.write_text("task\tpooling\tseed\tpick\talternative\n"
                         "rte\tcls\t3\torg/m1\tm2\nrte\tcls\t3\torg/m1\tm3\n")
        rel = x.tree_files(pairs)
        assert rel == ["rte/m2_cls_s3.json", "rte/m3_cls_s3.json", "rte/org__m1_cls_s3.json"]
        assert "missing early fine-tune file" in aborts(x.tree_md5, root, rel)
        for r in rel:
            (root / r).parent.mkdir(exist_ok=True)
            (root / r).write_text(r)
        h = x.tree_md5(root, rel)
        assert h == x.tree_md5(root, list(rel))
        (root / rel[0]).write_text("changed")
        assert x.tree_md5(root, rel) != h


def test_modules_pinned() -> None:
    lines = x.check_modules()
    assert len(lines) == len(x.MODULES)


TESTS = [test_tie_detector, test_rounding_rule, test_float_print_differs_from_rule,
         test_tie_row, test_auroc_exact, test_leave_one_out, test_count_negatives,
         test_overwrite_refusal, test_pin_mismatch_aborts, test_main_aborts_on_pinned_input,
         test_tree_digest, test_modules_pinned]


def main() -> None:
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f"ok   {t.__name__}")
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(TESTS) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
