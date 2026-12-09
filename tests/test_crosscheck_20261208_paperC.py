from __future__ import annotations

import contextlib
import io
import random
import sys
import tempfile
from fractions import Fraction as F
from pathlib import Path

from analysis import crosscheck_20261208_paperC as cc
from analysis import regret_compute as rc


def decision(cluster: str, key: str, curves: dict, outcome: dict, hs: dict) -> rc.Decision:
    costs = {c: [10.0 * (e + 1) for e in range(len(v))] for c, v in curves.items()}
    return rc.Decision("studentbert", cluster, key, outcome, hs, curves, costs, 4.0,
                       lambda d, a, b, k: 0.001)


def aborts(fn, *args) -> str:
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err):
            fn(*args)
    except SystemExit as e:
        return str(e.code)
    raise AssertionError("expected an abort")


def test_tie_detector() -> None:
    assert cc.is_tie(F(181, 200), 2)
    assert cc.is_tie(F(-119, 40), 2)
    assert cc.is_tie(F(131, 20), 1)
    assert not cc.is_tie(F(1459, 2000), 2)
    assert not cc.is_tie(F(0.9049999999999983), 2)
    assert not cc.is_tie(F(1, 4), 2)


def test_rounding_once_half_away() -> None:
    assert cc.dec(F(181, 200), 2) == "0.91"
    assert cc.dec(F(-31, 200), 2) == "-0.16"
    assert cc.dec(F(189, 8), 2) == "23.63"
    assert cc.dec(F(0.9049999999999983), 2) == "0.90"
    assert f"{23.625:.2f}" == "23.62"
    assert cc.dec(F(1, 3), 9) == "0.333333333"


def test_decimal_input() -> None:
    assert cc.decimal_input(93.15) == F(9315, 100)
    assert "ABORT" in aborts(cc.decimal_input, 0.1234)


def test_two_tie_break_orders() -> None:
    curves = {"b": [0.70, 0.80], "a": [0.75, 0.80], "c": [0.60, 0.79]}
    outcome = {"a": 0.70, "b": 0.72, "c": 0.71}
    hs = {"b": 3.0, "a": 2.0, "c": 1.0}
    d = decision("t0", "t0/1", curves, outcome, hs)
    r = cc.pc1_rows([d])[0]
    assert r["tied"] == ["a", "b"]
    assert r["pick_h"] == "b" and r["reg_h"] == 0
    assert r["pick_n"] == "a" and r["reg_n"] == F(0.72) - F(0.70)


def test_exact_boot_matches_float_boot() -> None:
    rng = random.Random(3)
    ds, vals = [], []
    for t in range(5):
        for s in range(4):
            ds.append(decision(f"t{t}", f"t{t}/{s}", {"a": [0.5]}, {"a": 0.5}, {"a": 1.0}))
            vals.append(F(rng.randint(-300, 900), 100))
    lo, hi = cc.exact_boot_ci(ds, vals)
    flo, fhi = rc.boot_ci(ds, [float(v) for v in vals])
    assert abs(float(lo) - flo) < 1e-12 and abs(float(hi) - fhi) < 1e-12
    assert lo <= hi


def test_cell_checks() -> None:
    c = cc.cell("X", "s", "r", "c", 2, "0.90", 0.9049999999999983, "0.90", F(181, 200))
    assert c["rule"] == "0.91"
    assert "not an exact tie" in aborts(cc.cell, "X", "s", "r", "c", 2, "0.73", 0.7295, "0.73",
                                        F(1459, 2000))
    assert "formatter" in aborts(cc.cell, "X", "s", "r", "c", 2, "0.91", 0.905, "0.90",
                                 F(181, 200))


def test_pin_mismatch_aborts() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "x.tsv"
        p.write_text("a\tb\n1\t2\n")
        good = cc.md5(p)
        assert cc.check_inputs({"x": p}, {"x": ("x.tsv", good)}, False) == [f"x.tsv {good}"]
        msg = aborts(cc.check_inputs, {"x": p}, {"x": ("x.tsv", "0" * 32)}, False)
        assert msg.startswith("ABORT") and "expected" in msg
        assert cc.check_inputs({"x": p}, {"x": ("x.tsv", "0" * 32)}, True) == [f"x.tsv {good}"]
        assert aborts(cc.check_modules, Path(tmp), {"x.tsv": "0" * 32}).startswith("ABORT")


def test_refuses_to_overwrite() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "report.md"
        out.write_text("keep\n")
        msg = aborts(cc.main, ["--code-root", tmp, "--task4-root", tmp, "--quicktune-root", tmp,
                               "--out", str(out), "--no-pin"])
        assert "already exists" in msg
        assert out.read_text() == "keep\n"


def main() -> None:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:
            failed += 1
            print(f"FAIL {t.__name__}: {e!r}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
